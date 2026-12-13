#pragma once

#include "sources/software_trace.h"

namespace research
{
    // Four independent rays share node and triangle loads. The mask is
    // conservative per ray, not a cone approximation. Overflow restarts
    // scalar traversal for unfinished rays, so no work can be lost.
    static auto trace_packet4(SoftwareScene &scene,
        const std::array<lcompute::Float3, 4> &o,
        const std::array<lcompute::Float3, 4> &d,
        lcompute::Float4 limit, lcompute::UInt active, bool any_hit,
        lcompute::Bool profile, lcompute::UInt4 &box_tests, lcompute::UInt4 &triangle_tests)
    {
        using namespace lcompute;
        Float4 best = limit;
        UInt4 hit = make_uint4(SoftwareScene::invalid);
        UInt live = active;
        std::array<Float3, 4> inv{make_float3(0.f), make_float3(0.f), make_float3(0.f), make_float3(0.f)};
        std::array<Float3, 4> ax{make_float3(0.f), make_float3(0.f), make_float3(0.f), make_float3(0.f)};
        std::array<Float3, 4> ay = ax, az = ax;
        Float4 sx = make_float4(0.f), sy = make_float4(0.f), sz = make_float4(0.f);
        for (uint32_t lane = 0u; lane < 4u; ++lane)
        {
            for (uint32_t a = 0u; a < 3u; ++a)
                if_(abs(d[lane][a]) >= 1e-20f, [&] { inv[lane][a] = 1.f / d[lane][a]; });
            UInt kz = 0u;
            if_(abs(d[lane].y) > abs(d[lane].x), [&] { kz = 1u; });
            if_(abs(d[lane].z) > abs(d[lane][kz]), [&] { kz = 2u; });
            UInt kx = (kz + 1u) % 3u, ky = (kx + 1u) % 3u;
            if_(d[lane][kz] < 0.f, [&] { UInt temp = kx; kx = ky; ky = temp; });
            sx[lane] = d[lane][kx] / d[lane][kz];
            sy[lane] = d[lane][ky] / d[lane][kz];
            sz[lane] = 1.f / d[lane][kz];
            ax[lane] = make_float3(cast<float>(kx == 0u), cast<float>(kx == 1u), cast<float>(kx == 2u));
            ay[lane] = make_float3(cast<float>(ky == 0u), cast<float>(ky == 1u), cast<float>(ky == 2u));
            az[lane] = make_float3(cast<float>(kz == 0u), cast<float>(kz == 1u), cast<float>(kz == 2u));
        }
        auto test_triangle = [&](UInt id, UInt mask) {
            auto tri = scene.triangle(id);
            for (uint32_t lane = 0u; lane < 4u; ++lane)
                if_((mask & live & (1u << lane)) != 0u, [&] {
                    if_(profile, [&] { triangle_tests[lane] += 1u; });
                    auto project = [&](Float3 p) {
                        auto v = p - o[lane];
                        Float z = dot(v, az[lane]);
                        return make_float3(dot(v, ax[lane]) - sx[lane] * z,
                            dot(v, ay[lane]) - sy[lane] * z, z * sz[lane]);
                    };
                    auto a = project(tri.a), b = project(tri.b), c = project(tri.c);
                    Float u = edge_difference(c.x, b.y, c.y, b.x);
                    Float v = edge_difference(a.x, c.y, a.y, c.x);
                    Float w = edge_difference(b.x, a.y, b.y, a.x);
                    Bool mixed = ((u < 0.f) | (v < 0.f) | (w < 0.f)) &
                        ((u > 0.f) | (v > 0.f) | (w > 0.f));
                    Float det = u + v + w;
                    if_(!mixed & (det != 0.f), [&] {
                        Float t = u * a.z + v * b.z + w * c.z;
                        Float sign = select(1.f, -1.f, det < 0.f);
                        if_((t * sign > 0.f) & (t * sign < best[lane] * abs(det)), [&] {
                            hit[lane] = id;
                            if (any_hit) live &= ~(1u << lane);
                            else best[lane] = t / det;
                        });
                    });
                });
        };

        ArrayVar<uint32_t, 32> refs, masks;
        UInt sp = 1u;
        refs[0] = 0u; masks[0] = active;
        Bool overflow = false;
        loop([&] {
            if_((sp == 0u) | (live == 0u) | overflow, [&] { break_(); });
            sp -= 1u;
            UInt ref = refs[sp], mask = masks[sp] & live;
            if_(mask != 0u, [&] {
                if_((ref & SoftwareScene::leaf_bit) != 0u, [&] {
                    UInt first = ref & SoftwareScene::first_mask;
                    UInt count = (ref >> 24u) & 127u;
                    for (auto i : dynamic_range(first, first + count))
                    {
                        test_triangle(i, mask);
                        if_((mask & live) == 0u, [&] { break_(); });
                    }
                }).else_([&] {
                    auto base = scene.boxes->read(ref * 2u).xyz();
                    auto scale = scene.boxes->read(ref * 2u + 1u).xyz();
                    auto qx = scene.children->read(ref * 4u);
                    auto qy = scene.children->read(ref * 4u + 1u);
                    auto qz = scene.children->read(ref * 4u + 2u);
                    auto child = scene.children->read(ref * 4u + 3u);
                    for (uint32_t slot = 0u; slot < 4u; ++slot)
                    {
                        if_(child[slot] != SoftwareScene::invalid, [&] {
                            Float3 lo = make_float3(0.f), hi = make_float3(0.f);
                            for (uint32_t a = 0u; a < 3u; ++a)
                            {
                                UInt bits = a == 0u ? qx[slot] : (a == 1u ? qy[slot] : qz[slot]);
                                lo[a] = base[a] + cast<float>(bits & 65535u) * scale[a];
                                hi[a] = base[a] + cast<float>(bits >> 16u) * scale[a];
                            }
                            UInt next = 0u;
                            for (uint32_t lane = 0u; lane < 4u; ++lane)
                                if_((mask & (1u << lane)) != 0u, [&] {
                                    if_(profile, [&] { box_tests[lane] += 1u; });
                                    Float near_t = 0.f, far_t = best[lane];
                                    Bool valid = true;
                                    for (uint32_t a = 0u; a < 3u; ++a)
                                    {
                                        if_(abs(d[lane][a]) < 1e-20f, [&] {
                                            valid = valid & (o[lane][a] >= lo[a]) & (o[lane][a] <= hi[a]);
                                        }).else_([&] {
                                            Float t0 = (lo[a] - o[lane][a]) * inv[lane][a];
                                            Float t1 = (hi[a] - o[lane][a]) * inv[lane][a];
                                            near_t = max(near_t, min(t0, t1));
                                            far_t = min(far_t, max(t0, t1));
                                        });
                                    }
                                    if_(valid & (near_t <= far_t), [&] { next |= 1u << lane; });
                                });
                            if_(next != 0u, [&] {
                                if_(sp == 32u, [&] { overflow = true; }).else_([&] {
                                    refs[sp] = child[slot]; masks[sp] = next; sp += 1u;
                                });
                            });
                        });
                    }
                });
            });
        });
        if_(overflow, [&] {
            for (uint32_t lane = 0u; lane < 4u; ++lane)
                if_((live & (1u << lane)) != 0u, [&] {
                    UInt paths = 0u, shadows = 0u, boxes = 0u, triangles = 0u;
                    auto [t, id] = trace_software(scene, o[lane], d[lane], best[lane], any_hit,
                        profile, paths, shadows, boxes, triangles, SoftwareScene::invalid,
                        nullptr, 0u, Bool(false), false, false, true);
                    box_tests[lane] += boxes; triangle_tests[lane] += triangles;
                    if_(id != SoftwareScene::invalid, [&] { best[lane] = t; hit[lane] = id; });
                });
        });
        return std::pair{best, hit};
    }
}
