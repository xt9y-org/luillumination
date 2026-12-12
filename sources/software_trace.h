#pragma once

#include "sources/software_scene.h"

namespace research
{
    // Offset by a few representable FP32 positions along the surface normal.
    // The small-coordinate branch avoids cancellation near the origin.
    static lcompute::Float3 offset_ray(lcompute::Float3 point, lcompute::Float3 normal)
    {
        using namespace lcompute;
        Float3 result = point;
        for (uint32_t a = 0; a < 3; ++a)
        {
            Float p = point[a], n = normal[a];
            if_(abs(p) < .03125f, [&] {
                result[a] = p + n * 1.5258789e-5f;
            }).else_([&] {
                Int delta = cast<int>(n * 16.f);
                Int bits = as<int>(p);
                if_(p < 0.f, [&] { bits -= delta; }).else_([&] { bits += delta; });
                result[a] = as<float>(bits);
            });
        }
        return result;
    }

    static lcompute::Float edge_difference(lcompute::Float a, lcompute::Float b,
        lcompute::Float c, lcompute::Float d)
    {
        using namespace lcompute;
        Float cd = c * d;
        return fma(a, b, -cd) + fma(-c, d, cd);
    }

    static auto trace_software(SoftwareScene &scene, lcompute::Float3 origin,
        lcompute::Float3 direction, lcompute::Float far_t, bool any_hit,
        lcompute::Bool profile, lcompute::UInt &path_rays, lcompute::UInt &shadow_rays,
        lcompute::UInt &box_tests, lcompute::UInt &triangle_tests)
    {
        using namespace lcompute;
        auto &tris = scene.vertices;
        auto &boxes = scene.boxes;
        auto &children = scene.children;
        auto &parents = scene.parents;

        Float best = far_t;
        UInt hit = 0xffffffffu;
        if_(profile, [&] {
            if (any_hit) shadow_rays += 1u;
            else path_rays += 1u;
        });

        Bool3 parallel = abs(direction) < make_float3(1e-20f);
        Float3 inverse = make_float3(0.f);
        for (uint32_t a = 0; a < 3; ++a)
            if_(!parallel[a], [&] { inverse[a] = 1.f / direction[a]; });

        // Permute the dominant ray axis onto Z, then shear into ray space.
        // All triangle tests use original shared vertex coordinates.
        UInt kz = 0u;
        if_(abs(direction.y) > abs(direction.x), [&] { kz = 1u; });
        if_(abs(direction.z) > abs(direction[kz]), [&] { kz = 2u; });
        UInt kx = (kz + 1u) % 3u, ky = (kx + 1u) % 3u;
        if_(direction[kz] < 0.f, [&] {
            UInt swap = kx; kx = ky; ky = swap;
        });
        Float sx = direction[kx] / direction[kz];
        Float sy = direction[ky] / direction[kz];
        Float sz = 1.f / direction[kz];

        auto project = [&](Float3 v) {
            Float z = v[kz];
            return make_float3(v[kx] - sx * z, v[ky] - sy * z, z * sz);
        };

        auto test_leaf = [&](UInt ref) {
            UInt first = ref & SoftwareScene::first_mask;
            UInt count = (ref >> 24u) & 127u;
            for (auto i : dynamic_range(first, first + count))
            {
                if_(profile, [&] { triangle_tests += 1u; });
                auto a = project(tris->read(i * 3u).xyz() - origin);
                auto b = project(tris->read(i * 3u + 1u).xyz() - origin);
                auto c = project(tris->read(i * 3u + 2u).xyz() - origin);
                Float u = edge_difference(c.x, b.y, c.y, b.x);
                Float v = edge_difference(a.x, c.y, a.y, c.x);
                Float w = edge_difference(b.x, a.y, b.y, a.x);
                Bool mixed = ((u < 0.f) | (v < 0.f) | (w < 0.f)) &
                    ((u > 0.f) | (v > 0.f) | (w > 0.f));
                Float det = u + v + w;
                if_(!mixed & (det != 0.f), [&] {
                    Float scaled_t = u * a.z + v * b.z + w * c.z;
                    Float sign = 1.f;
                    if_(det < 0.f, [&] { sign = -1.f; });
                    if_((scaled_t * sign > 0.f) &
                        (scaled_t * sign < best * abs(det)), [&] {
                        best = scaled_t / det;
                        hit = i;
                        if (any_hit) break_();
                    });
                });
            }
        };

        auto child_near = [&](UInt4 child, Float3 base, Float3 extent) {
            if_(profile & (child.w != SoftwareScene::invalid), [&] { box_tests += 1u; });
            Float near_t = 0.f, end_t = best;
            Bool valid = child.w != SoftwareScene::invalid;
            for (uint32_t a = 0; a < 3; ++a)
            {
                UInt bits = child[a];
                Float lo = base[a] + extent[a] * (cast<float>(bits & 65535u) / 65535.f);
                Float hi = base[a] + extent[a] * (cast<float>(bits >> 16u) / 65535.f);
                // Outward quantization plus a roundoff guard on decode.
                Float pad = max(1e-8f, (abs(base[a]) + abs(extent[a])) * 4.76837158e-7f);
                lo -= pad; hi += pad;
                if_(parallel[a], [&] {
                    valid = valid & (origin[a] >= lo) & (origin[a] <= hi);
                }).else_([&] {
                    Float t0 = (lo - origin[a]) * inverse[a];
                    Float t1 = (hi - origin[a]) * inverse[a];
                    near_t = max(near_t, min(t0, t1));
                    end_t = min(end_t, max(t0, t1));
                });
            }
            if_(!valid | (near_t > end_t), [&] { near_t = 1e30f; });
            return near_t;
        };

        // Near-first wide traversal. Defer the remaining children in a
        // bounded local stack; overflow restarts with parent-linked DFS.
        ArrayVar<uint32_t, 24> stack;
        ArrayVar<float, 24> distances;
        UInt sp = 0u, ref = 0u;
        Bool overflow = false;
        loop([&] {
            if_(ref == SoftwareScene::invalid, [&] { break_(); });
            if_((ref & SoftwareScene::leaf_bit) != 0u, [&] {
                test_leaf(ref);
                ref = SoftwareScene::invalid;
            }).else_([&] {
                auto base = boxes->read(ref * 2u).xyz();
                auto extent = boxes->read(ref * 2u + 1u).xyz();
                UInt nearest = SoftwareScene::invalid;
                Float near_t = 1e30f;
                for (auto j : dynamic_range(8u))
                {
                    auto child = children->read(ref * 8u + j);
                    Float t = child_near(child, base, extent);
                    if_(t < 1e30f, [&] {
                        UInt pending = child.w;
                        Float distance = t;
                        if_(t < near_t, [&] {
                            pending = nearest; distance = near_t;
                            nearest = child.w; near_t = t;
                        });
                        if_(pending != SoftwareScene::invalid, [&] {
                            if_(sp < 24u, [&] {
                                stack[sp] = pending;
                                distances[sp] = distance;
                                sp += 1u;
                            }).else_([&] { overflow = true; });
                        });
                    });
                }
                ref = nearest;
            });
            if (any_hit)
                if_(hit != SoftwareScene::invalid, [&] { break_(); });
            if_(overflow, [&] { break_(); });
            if_(ref == SoftwareScene::invalid, [&] {
                loop([&] {
                    if_(sp == 0u, [&] { break_(); });
                    sp -= 1u;
                    if_(distances[sp] <= best, [&] {
                        ref = stack[sp]; break_();
                    });
                });
            });
        });

        if_(overflow & ((hit == SoftwareScene::invalid) | Bool(!any_hit)), [&] {
            UInt group = 0u, slot = 0u;
            loop([&] {
                if_(group == SoftwareScene::invalid, [&] { break_(); });
                if_(slot >= 8u, [&] {
                    auto p = parents->read(group);
                    group = p.x; slot = p.y + 1u;
                }).else_([&] {
                    auto child = children->read(group * 8u + slot);
                    auto base = boxes->read(group * 2u).xyz();
                    auto extent = boxes->read(group * 2u + 1u).xyz();
                    Float t = child_near(child, base, extent);
                    slot += 1u;
                    if_(t < 1e30f, [&] {
                        if_((child.w & SoftwareScene::leaf_bit) != 0u, [&] {
                            test_leaf(child.w);
                        }).else_([&] { group = child.w; slot = 0u; });
                    });
                });
                if (any_hit)
                    if_(hit != SoftwareScene::invalid, [&] { break_(); });
            });
        });
        return std::pair{best, hit};
    
    }
}
