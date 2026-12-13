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
        lcompute::UInt &box_tests, lcompute::UInt &triangle_tests,
        lcompute::UInt candidate = 0xffffffffu,
        lcompute::Buffer<uint32_t> *primary_cache = nullptr,
        lcompute::UInt cache_offset = 0u, lcompute::Bool primary = false)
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

        Float3 ax = make_float3(cast<float>(kx == 0u), cast<float>(kx == 1u), cast<float>(kx == 2u));
        Float3 ay = make_float3(cast<float>(ky == 0u), cast<float>(ky == 1u), cast<float>(ky == 2u));
        Float3 az = make_float3(cast<float>(kz == 0u), cast<float>(kz == 1u), cast<float>(kz == 2u));
        auto project = [&](Float3 v) {
            Float z = dot(v, az);
            return make_float3(dot(v, ax) - sx * z, dot(v, ay) - sy * z, z * sz);
        };

        auto test_triangle = [&](UInt i) {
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
                    if (!any_hit) best = scaled_t / det;
                    hit = i;
                });
            });

        };

        auto test_leaf = [&](UInt ref) {
            UInt first = ref & SoftwareScene::first_mask;
            UInt count = (ref >> 24u) & 127u;
            for (auto i : dynamic_range(first, first + count))
            {
                test_triangle(i);
                if (any_hit)
                    if_(hit != SoftwareScene::invalid, [&] { break_(); });
            }
        };

        // A previous sample may supply a triangle hint. A shadow hit is
        // sufficient to terminate; closest-hit hints only tighten the interval.
        if_(candidate != SoftwareScene::invalid, [&] {
            test_leaf(SoftwareScene::leaf_bit | (1u << 24u) | candidate);
        });

        // Four children are evaluated together, with no per-child loop or
        // dynamic local arrays. A packed mask trail stores pending siblings.
        const auto lane_bits = make_uint4(1u, 2u, 4u, 8u);
        Float3 safe_inverse = select(inverse, make_float3(0.f), parallel);
        UInt group = 0u, pending = 15u, depth = 0u;
        if (primary_cache != nullptr && !any_hit)
        {
            if_(primary, [&] {
                UInt count = (*primary_cache)->read(cache_offset);
                if_(count != SoftwareScene::invalid, [&] {
                    for (auto i : dynamic_range(count))
                        test_triangle((*primary_cache)->read(cache_offset + 1u + i));
                    // A complete conservative list replaces root traversal.
                    group = SoftwareScene::invalid;
                });
            });
        }
        UInt trail0 = 0u, trail1 = 0u, trail2 = 0u;
        loop([&] {
            if_(group == SoftwareScene::invalid, [&] { break_(); });
            if (any_hit)
                if_(hit != SoftwareScene::invalid, [&] { break_(); });
            if_(pending == 0u, [&] {
                auto p = parents->read(group);
                group = p.x;
                if_(group != SoftwareScene::invalid, [&] {
                    depth -= 1u;
                    if_(depth < 24u, [&] {
                        pending = trail0 & 15u;
                        trail0 = (trail0 >> 4u) | (trail1 << 28u);
                        trail1 = (trail1 >> 4u) | (trail2 << 28u);
                        trail2 >>= 4u;
                    }).else_([&] {
                        // Deep trees use ordered parent-linked traversal below
                        // the packed trail; no dropped work or restart.
                        pending = 15u & ~((1u << (p.y + 1u)) - 1u);
                    });
                });
            }).else_([&] {
                auto base = boxes->read(group * 2u).xyz();
                auto extent = boxes->read(group * 2u + 1u).xyz();
                auto refs = children->read(group * 4u + 3u);
                // LuisaCompute supports bitwise operations on integer vectors,
                // but not on Bool4. Keep each active lane as a 0/1 uint.
                auto lane_mask = [](Bool4 condition) {
                    return select(make_uint4(0u), make_uint4(1u), condition);
                };
                UInt4 tested = lane_mask(refs != make_uint4(SoftwareScene::invalid)) &
                    lane_mask((make_uint4(pending) & lane_bits) != make_uint4(0u));
                UInt4 valid = tested;
                Float4 near_t = make_float4(0.f), end_t = make_float4(best);
                for (uint32_t axis = 0; axis < 3; ++axis)
                {
                    auto bits = children->read(group * 4u + axis);
                    Float scale = extent[axis] * (1.f / 65535.f);
                    Float pad = max(1e-8f, (abs(base[axis]) + abs(extent[axis])) * 4.76837158e-7f);
                    auto lo = make_float4(base[axis] - pad) + cast<float4>(bits & make_uint4(65535u)) * scale;
                    auto hi = make_float4(base[axis] + pad) + cast<float4>(bits >> 16u) * scale;
                    auto t0 = (lo - origin[axis]) * safe_inverse[axis];
                    auto t1 = (hi - origin[axis]) * safe_inverse[axis];
                    UInt4 slab_valid = lane_mask(lo <= make_float4(origin[axis])) &
                        lane_mask(hi >= make_float4(origin[axis]));
                    valid &= select(make_uint4(1u), slab_valid, make_bool4(parallel[axis]));
                    near_t = max(near_t, select(min(t0, t1), make_float4(0.f), make_bool4(parallel[axis])));
                    end_t = min(end_t, select(max(t0, t1), make_float4(best), make_bool4(parallel[axis])));
                }
                valid &= lane_mask(near_t <= end_t);
                if_(profile, [&] {
                    box_tests += tested.x + tested.y + tested.z + tested.w;
                });
                pending = valid.x | (valid.y << 1u) | (valid.z << 2u) | (valid.w << 3u);
                // Process leaf siblings from the current register-resident
                // node before loading it again. Descending saves only the mask.
                loop([&] {
                    if_(pending == 0u, [&] { break_(); });
                    UInt slot = 0u;
                    if_(depth < 24u, [&] {
                        auto t = select(make_float4(1e30f), near_t,
                            ((make_uint4(pending) & lane_bits) != make_uint4(0u)));
                        Float nearest = min(min(t.x, t.y), min(t.z, t.w));
                        slot = select(3u, 2u, t.z == nearest);
                        slot = select(slot, 1u, t.y == nearest);
                        slot = select(slot, 0u, t.x == nearest);
                    }).else_([&] {
                        slot = select(3u, 2u, (pending & 4u) != 0u);
                        slot = select(slot, 1u, (pending & 2u) != 0u);
                        slot = select(slot, 0u, (pending & 1u) != 0u);
                    });
                    UInt ref = refs[slot];
                    pending &= ~(1u << slot);
                    if_((ref & SoftwareScene::leaf_bit) != 0u, [&] {
                        test_leaf(ref);
                        if (any_hit)
                            if_(hit != SoftwareScene::invalid, [&] { break_(); });
                        auto live = near_t <= make_float4(best);
                        UInt mask = cast<uint32_t>(live.x) | (cast<uint32_t>(live.y) << 1u) |
                            (cast<uint32_t>(live.z) << 2u) | (cast<uint32_t>(live.w) << 3u);
                        pending &= mask;
                    }).else_([&] {
                        if_(depth < 24u, [&] {
                            trail2 = (trail2 << 4u) | (trail1 >> 28u);
                            trail1 = (trail1 << 4u) | (trail0 >> 28u);
                            trail0 = (trail0 << 4u) | pending;
                        });
                        depth += 1u;
                        group = ref;
                        pending = 15u;
                        break_();
                    });
                });
            });
        });
        return std::pair{best, hit};
    
    }
}
