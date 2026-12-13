#pragma once

#include "sources/software_trace.h"

namespace research
{
    // Geometry-only primary beam cache. A list is used only if the entire
    // conservative traversal completed within its fixed memory/work budget.
    // No radiance, sampled visibility, or previous-frame colors are stored.
    static constexpr uint32_t primary_capacity = 48u;
    static constexpr uint32_t primary_stride = primary_capacity + 1u;

    static auto primary_cache_shader(lcompute::Device &gpu, SoftwareScene &scene,
        lcompute::Buffer<uint32_t> &cache)
    {
        using namespace lcompute;
        auto &boxes = scene.boxes;
        auto &children = scene.children;
        auto &parents = scene.parents;
        auto &vertices = scene.vertices;
        return gpu.compile<2>([&](Float3 camera, Float3 forward, Float3 right,
            Float3 up, Float tan_fov, UInt width, UInt height, UInt tile) {
            set_block_size(8u, 8u, 1u);
            auto xy = dispatch_id().xy();
            UInt offset = (xy.y * dispatch_size().x + xy.x) * primary_stride;
            Float inv_h = 1.f / cast<float>(height);
            // Match the exact pixel jitter domain, with a small angular guard.
            Float x0 = (2.f * cast<float>(xy.x * tile) - cast<float>(width)) * inv_h * tan_fov - 1e-5f;
            Float x1 = (2.f * cast<float>(min((xy.x + 1u) * tile, width)) - cast<float>(width)) * inv_h * tan_fov + 1e-5f;
            Float y0 = (cast<float>(height) - 2.f * cast<float>(min((xy.y + 1u) * tile, height))) * inv_h * tan_fov - 1e-5f;
            Float y1 = (cast<float>(height) - 2.f * cast<float>(xy.y * tile)) * inv_h * tan_fov + 1e-5f;
            Float3 left = right - x0 * forward, right_plane = x1 * forward - right;
            Float3 bottom = up - y0 * forward, top = y1 * forward - up;

            // If one opaque triangle covers all four expanded beam corners,
            // it provides a conservative forward-depth bound for the beam.
            // Otherwise use an unbounded beam (and fall back on overflow).
            Float3 center_ray = forward + .5f * (x0 + x1) * right + .5f * (y0 + y1) * up;
            UInt nr = 0u, sr = 0u, bt = 0u, tt = 0u;
            auto [center_t, center_id] = trace_software(scene, camera, center_ray, 1e30f,
                false, Bool(false), nr, sr, bt, tt);
            Float far_depth = 1e30f;
            if_(center_id != SoftwareScene::invalid, [&] {
                auto a = vertices->read(center_id * 3u).xyz();
                auto b = vertices->read(center_id * 3u + 1u).xyz();
                auto c = vertices->read(center_id * 3u + 2u).xyz();
                auto e1 = b - a, e2 = c - a, origin = camera - a;
                auto q = cross(origin, e1);
                Bool covers = true;
                Float max_depth = 0.f;
                for (uint32_t corner = 0; corner < 4u; ++corner)
                {
                    Float3 d = forward + ((corner & 1u) ? x1 : x0) * right +
                        ((corner & 2u) ? y1 : y0) * up;
                    auto p = cross(d, e2);
                    Float det = dot(e1, p);
                    Float det_limit = max(1e-20f, length(e1) * length(p) * 1e-5f);
                    if_(abs(det) <= det_limit, [&] { covers = false; })
                        .else_([&] {
                            Float inv = 1.f / det;
                            Float u = dot(origin, p) * inv, v = dot(d, q) * inv;
                            Float t = dot(e2, q) * inv;
                            // Reject near-edge and grazing cases rather than
                            // relying on uncertain floating-point coverage.
                            covers = covers & (u > .02f) & (v > .02f) &
                                (u + v < .98f) & (t > 0.f) & (t < 1e20f);
                            max_depth = max(max_depth, t * dot(forward, d));
                        });
                }
                if_(covers, [&] {
                    far_depth = max_depth + .002f * (1.f + max_depth + length(camera));
                });
            });

            auto intersects = [&](Float3 lo, Float3 hi) {
                Float3 half = .5f * (hi - lo);
                Float3 center = lo + half - camera;
                Float guard = .0001f * (1.f + length(camera) + length(center) + length(half));
                auto inside = [&](Float3 plane) {
                    return dot(center, plane) + dot(half, abs(plane)) >= -guard * length(plane);
                };
                Float depth = dot(center, forward), radius = dot(half, abs(forward));
                return inside(left) & inside(right_plane) & inside(bottom) & inside(top) &
                    (depth + radius >= -guard) & (depth - radius <= far_depth + guard);
            };

            UInt group = 0u, slot = 0u, count = 0u, visits = 0u;
            Bool complete = true;
            loop([&] {
                if_(group == SoftwareScene::invalid, [&] { break_(); });
                visits += 1u;
                if_(visits > 4096u, [&] { complete = false; break_(); });
                if_(slot >= 4u, [&] {
                    auto parent = parents->read(group);
                    group = parent.x; slot = parent.y + 1u;
                }).else_([&] {
                    auto refs = children->read(group * 4u + 3u);
                    UInt ref = refs[slot];
                    if_(ref == SoftwareScene::invalid, [&] { slot += 1u; })
                        .else_([&] {
                            auto base = boxes->read(group * 2u).xyz();
                            auto extent = boxes->read(group * 2u + 1u).xyz();
                            Float3 lo = make_float3(0.f), hi = make_float3(0.f);
                            for (uint32_t axis = 0u; axis < 3u; ++axis)
                            {
                                UInt bits = children->read(group * 4u + axis)[slot];
                                Float scale = extent[axis] * (1.f / 65535.f);
                                Float pad = max(1e-8f, (abs(base[axis]) + abs(extent[axis])) * 4.76837158e-7f);
                                lo[axis] = base[axis] + cast<float>(bits & 65535u) * scale - pad;
                                hi[axis] = base[axis] + cast<float>(bits >> 16u) * scale + pad;
                            }
                            slot += 1u;
                            if_(intersects(lo, hi), [&] {
                                if_((ref & SoftwareScene::leaf_bit) != 0u, [&] {
                                    UInt first = ref & SoftwareScene::first_mask;
                                    UInt n = (ref >> 24u) & 127u;
                                    for (auto i : dynamic_range(first, first + n))
                                    {
                                        auto a = vertices->read(i * 3u).xyz();
                                        auto b = vertices->read(i * 3u + 1u).xyz();
                                        auto c = vertices->read(i * 3u + 2u).xyz();
                                        if_(intersects(min(a, min(b, c)), max(a, max(b, c))), [&] {
                                            if_(count >= primary_capacity, [&] {
                                                complete = false;
                                                break_();
                                            });
                                            cache->write(offset + 1u + count, i);
                                            count += 1u;
                                        });
                                    }
                                }).else_([&] {
                                    group = ref; slot = 0u;
                                });
                            });
                        });
                });
                if_(!complete, [&] { break_(); });
            });
            cache->write(offset, select(SoftwareScene::invalid, count, complete));
        });
    }
}
