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
        lcompute::UInt cache_offset = 0u, lcompute::Bool primary = false, bool compact = false, bool voxel = false, bool force_flat = false)
    {
        using namespace lcompute;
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
            auto vertices = scene.triangle(i);
            auto a = project(vertices.a - origin);
            auto b = project(vertices.b - origin);
            auto c = project(vertices.c - origin);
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
        if (any_hit)
            if_(hit != SoftwareScene::invalid, [&] { group = SoftwareScene::invalid; });

        if (scene.instance_bvh.ready && !compact && !voxel && !force_flat)
        {
            auto &ib = scene.instance_bvh;
            // Keep the ray and final triangle tests in world space. Transform
            // each shared local node's interval rather than risk inverse-ray
            // rounding errors at thin geometry or singular instance transforms.
            auto intersects = [&](Float3 lo, Float3 hi) {
                if_(profile, [&] { box_tests += 1u; });
                Float near_t = 0.f, end_t = best;
                Bool valid = true;
                for (uint32_t a = 0u; a < 3u; ++a)
                {
                    if_((abs(lo[a]) < 1e30f) & (abs(hi[a]) < 1e30f), [&] {
                        Float pad = max(1e-7f, (abs(lo[a]) + abs(hi[a]) + abs(origin[a])) * 3.814697265625e-6f);
                        Float l = lo[a] - pad, h = hi[a] + pad;
                        if_(direction[a] == 0.f, [&] {
                            valid = valid & (origin[a] >= l) & (origin[a] <= h);
                        }).else_([&] {
                            // Very small directions and overflowing products
                            // cannot safely narrow this conservative interval.
                            if_(!parallel[a], [&] {
                                Float t0 = (l - origin[a]) * safe_inverse[a];
                                Float t1 = (h - origin[a]) * safe_inverse[a];
                                if_((abs(t0) < 1e30f) & (abs(t1) < 1e30f), [&] {
                                    Float guard = max(abs(t0), abs(t1)) * 3.814697265625e-6f;
                                    near_t = max(near_t, min(t0, t1) - guard);
                                    end_t = min(end_t, max(t0, t1) + guard);
                                });
                            });
                        });
                    });
                }
                return valid & (near_t <= end_t);
            };
            if_(group != SoftwareScene::invalid, [&] {
                UInt top = 0u;
                loop([&] {
                    if_(top >= ib.tlas_end, [&] { break_(); });
                    if (any_hit) if_(hit != SoftwareScene::invalid, [&] { break_(); });
                    auto m = ib.nodes->read(top);
                    auto lo = ib.bounds->read(top * 2u).xyz();
                    auto hi = ib.bounds->read(top * 2u + 1u).xyz();
                    if_(!intersects(lo, hi), [&] { top = m.x; })
                        .else_([&] {
                            if_(m.z == 0u, [&] { top += 1u; })
                                .else_([&] {
                                    for (auto k : dynamic_range(m.z))
                                    {
                                        UInt instance = ib.leaves->read(m.y + k);
                                        auto info = ib.instances->read(instance);
                                        auto r0 = ib.transforms->read(instance * 3u);
                                        auto r1 = ib.transforms->read(instance * 3u + 1u);
                                        auto r2 = ib.transforms->read(instance * 3u + 2u);
                                        UInt node = info.x;
                                        loop([&] {
                                            if_(node >= info.y, [&] { break_(); });
                                            if (any_hit) if_(hit != SoftwareScene::invalid, [&] { break_(); });
                                            auto n = ib.nodes->read(node);
                                            auto a = ib.bounds->read(node * 2u).xyz();
                                            auto b = ib.bounds->read(node * 2u + 1u).xyz();
                                            Float3 world_lo = make_float3(0.f), world_hi = make_float3(0.f);
                                            for (uint32_t axis = 0u; axis < 3u; ++axis)
                                            {
                                                auto &row = axis == 0u ? r0 : (axis == 1u ? r1 : r2);
                                                auto pa = a * row.xyz(), pb = b * row.xyz();
                                                auto mn = min(pa, pb), mx = max(pa, pb);
                                                auto magnitude = max(abs(pa), abs(pb));
                                                Float error = max(1e-7f, (magnitude.x + magnitude.y +
                                                    magnitude.z + abs(row.w)) * 7.62939453125e-6f);
                                                world_lo[axis] = mn.x + mn.y + mn.z + row.w - error;
                                                world_hi[axis] = mx.x + mx.y + mx.z + row.w + error;
                                            }
                                            if_(!intersects(world_lo, world_hi), [&] { node = n.x; })
                                                .else_([&] {
                                                    if_(n.z == 0u, [&] { node += 1u; })
                                                        .else_([&] {
                                                            for (auto j : dynamic_range(n.z))
                                                            {
                                                                UInt local = ib.leaves->read(n.y + j);
                                                                UInt id = ib.mapping->read(info.z + local);
                                                                if_(id != SoftwareScene::invalid, [&] { test_triangle(id); });
                                                                if (any_hit)
                                                                    if_(hit != SoftwareScene::invalid, [&] { break_(); });
                                                            }
                                                            node = n.x;
                                                        });
                                                });
                                        });
                                        if (any_hit) if_(hit != SoftwareScene::invalid, [&] { break_(); });
                                    }
                                    top = m.x;
                                });
                        });
                });
                group = SoftwareScene::invalid;
            });
        }
        if (voxel && scene.voxel_ready)
        {
            // Exact DDA through bounded cell lists. Crowded cells, unstable
            // ray origins or exhausted traversal budget restart BVH traversal.
            constexpr uint32_t dim = SoftwareScene::voxel_dim;
            const auto &lo = scene.voxel_origin;
            const auto &step = scene.voxel_step;
            Float3 go = (origin - make_float3(lo[0], lo[1], lo[2])) /
                make_float3(step[0], step[1], step[2]);
            Float3 gd = direction / make_float3(step[0], step[1], step[2]);
            if_(group != SoftwareScene::invalid, [&] {
                Bool safe = max(abs(go.x), max(abs(go.y), abs(go.z))) < 1024.f;
                if_(safe, [&] {
                    Float entry = 0.f, exit = best;
                    Float3 inv = make_float3(0.f);
                    Bool inside = true;
                    for (uint32_t a = 0u; a < 3u; ++a)
                    {
                        if_(abs(gd[a]) < 1e-20f, [&] {
                            inside = inside & (go[a] >= 0.f) & (go[a] <= float(dim));
                        }).else_([&] {
                            inv[a] = 1.f / gd[a];
                            Float t0 = -go[a] * inv[a];
                            Float t1 = (float(dim) - go[a]) * inv[a];
                            entry = max(entry, min(t0, t1));
                            exit = min(exit, max(t0, t1));
                        });
                    }
                    if_(!inside | (entry > exit), [&] {
                        group = SoftwareScene::invalid;
                    }).else_([&] {
                        Float3 at = go + gd * entry;
                        Bool reliable = (min(at.x, min(at.y, at.z)) >= -.001f) &
                            (max(at.x, max(at.y, at.z)) <= float(dim) + .001f);
                        if_(reliable, [&] {
                            Int3 cell = make_int3(0), stride = make_int3(0);
                            Float3 next = make_float3(1e30f), delta = make_float3(1e30f);
                            for (uint32_t a = 0u; a < 3u; ++a)
                            {
                                cell[a] = clamp(cast<int>(floor(at[a])), 0, int(dim) - 1);
                                if_(abs(gd[a]) >= 1e-20f, [&] {
                                    stride[a] = select(-1, 1, gd[a] > 0.f);
                                    Float boundary = cast<float>(cell[a] + select(0, 1, gd[a] > 0.f));
                                    next[a] = max(entry, (boundary - go[a]) * inv[a]);
                                    delta[a] = abs(inv[a]);
                                });
                            }
                            Bool complete = false;
                            UInt previous_brick = SoftwareScene::invalid, empty_distance = 0u;
                            for (auto iter : dynamic_range(3u * dim + 8u))
                            {
                                if (scene.distance_skip)
                                {
                                    constexpr int bs = int(SoftwareScene::brick_size), bd = int(SoftwareScene::brick_dim);
                                    Int3 brick = make_int3(cell.x / bs, cell.y / bs, cell.z / bs);
                                    UInt brick_id = cast<uint32_t>(brick.x + brick.y * bd + brick.z * bd * bd);
                                    if_(brick_id != previous_brick, [&] {
                                        empty_distance = scene.brick_distance->read(brick_id);
                                        previous_brick = brick_id;
                                    });
                                    if_(empty_distance > 0u, [&] {
                                        Int radius = cast<int>(empty_distance) - 1;
                                        Int3 low = max((brick - radius) * bs, make_int3(0));
                                        Int3 high = min((brick + radius + 1) * bs - 1, make_int3(int(dim) - 1));
                                        Int3 crossings = make_int3(0);
                                        Float3 boundary = make_float3(1e30f);
                                        for (uint32_t a = 0u; a < 3u; ++a)
                                        {
                                            if_(stride[a] != 0, [&] {
                                                crossings[a] = select(cell[a] - low[a] + 1,
                                                    high[a] - cell[a] + 1, stride[a] > 0);
                                                boundary[a] = next[a] + cast<float>(crossings[a] - 1) * delta[a];
                                            });
                                        }
                                        UInt axis = 0u;
                                        if_(boundary.y < boundary.x, [&] { axis = 1u; });
                                        if_(boundary.z < boundary[axis], [&] { axis = 2u; });
                                        Float end = boundary[axis];
                                        Float guard = max(abs(end) * 4e-6f, 1e-7f);
                                        if_((best < end - guard) | (exit < end - guard), [&] {
                                            complete = true; break_();
                                        });
                                        Bool safe_skip = (stride[axis] != 0) & (end < 1e29f);
                                        Int3 advance = make_int3(0);
                                        for (uint32_t a = 0u; a < 3u; ++a)
                                        {
                                            if_(axis == a, [&] { advance[a] = crossings[a]; })
                                                .else_([&] {
                                                    if_(stride[a] != 0, [&] {
                                                        Float q = (end - next[a]) / delta[a];
                                                        // If the exit intersects a fine-cell edge
                                                        // within numerical uncertainty, use DDA.
                                                        Float tolerance = min(.25f, max(1e-4f,
                                                            guard / delta[a]));
                                                        if_(abs(q - floor(q + .5f)) <= tolerance, [&] {
                                                            safe_skip = false;
                                                        });
                                                        advance[a] = cast<int>(clamp(floor(q) + 1.f, 0.f, float(dim)));
                                                        if_(advance[a] >= crossings[a], [&] { safe_skip = false; });
                                                    });
                                                });
                                        }
                                        if_(safe_skip, [&] {
                                            cell += stride * advance;
                                            if_((cell[axis] < 0) | (cell[axis] >= int(dim)), [&] {
                                                complete = true; break_();
                                            });
                                            for (uint32_t a = 0u; a < 3u; ++a)
                                                next[a] += cast<float>(advance[a]) * delta[a];
                                            continue_();
                                        });
                                    });
                                }
                                UInt index = cast<uint32_t>(cell.x + cell.y * int(dim) + cell.z * int(dim * dim));
                                UInt offset = index * SoftwareScene::voxel_stride;
                                UInt count = scene.voxel_cells->read(offset);
                                if_(count == SoftwareScene::invalid, [&] { break_(); });
                                for (auto j : dynamic_range(count))
                                {
                                    test_triangle(scene.voxel_cells->read(offset + 1u + j));
                                    if (any_hit)
                                        if_(hit != SoftwareScene::invalid, [&] { break_(); });
                                }
                                if (any_hit)
                                    if_(hit != SoftwareScene::invalid, [&] { complete = true; break_(); });
                                UInt axis = 0u;
                                if_(next.y < next.x, [&] { axis = 1u; });
                                if_(next.z < next[axis], [&] { axis = 2u; });
                                Float boundary = next[axis];
                                // The grid lists overlap shared boundaries. Do
                                // not terminate on a numerically ambiguous tie.
                                Float guard = max(abs(boundary) * 2e-6f, 1e-7f);
                                if_((best < boundary - guard) | (exit < boundary - guard), [&] {
                                    complete = true; break_();
                                });
                                if_(stride[axis] == 0, [&] { break_(); });
                                cell[axis] += stride[axis];
                                if_((cell[axis] < 0) | (cell[axis] >= int(dim)), [&] {
                                    complete = true; break_();
                                });
                                next[axis] += delta[axis];
                            }
                            if_(complete, [&] { group = SoftwareScene::invalid; });
                        });
                    });
                });
            });
        }
        if (compact)
        {
            // Retain pending hit masks instead of returning to a node and
            // repeating its slab tests. Overflow restarts the proven BVH4
            // traversal with the closest distance already found.
            ArrayVar<uint32_t, 16> stack;
            UInt sp = 0u, node = group, mask = 0u;
            Bool enter = true, overflow = false, reload = true;
            UInt octant = select(0u, 1u, direction.x < 0.f) |
                select(0u, 2u, direction.y < 0.f) | select(0u, 4u, direction.z < 0.f);
            auto permute = [&](UInt value) {
                UInt result = value;
                if_((octant & 1u) != 0u, [&] {
                    result = ((result & 0x55u) << 1u) | ((result & 0xaau) >> 1u);
                });
                if_((octant & 2u) != 0u, [&] {
                    result = ((result & 0x33u) << 2u) | ((result & 0xccu) >> 2u);
                });
                if_((octant & 4u) != 0u, [&] {
                    result = ((result & 0x0fu) << 4u) | ((result & 0xf0u) >> 4u);
                });
                return result;
            };
            UInt4 meta = make_uint4(0u);
            UInt leaf_order = 0u;
            const auto shifts = make_uint4(0u, 8u, 16u, 24u);
            auto lane_mask = [](Bool4 v) { return select(make_uint4(0u), make_uint4(1u), v); };
            loop([&] {
                if_(node == SoftwareScene::invalid, [&] { break_(); });
                if (any_hit) if_(hit != SoftwareScene::invalid, [&] { break_(); });
                if_(reload, [&] {
                    meta = scene.compact_nodes->read(node * 5u + 1u);
                    if (any_hit)
                    {
                        UInt leaves = 0u;
                        for (uint32_t j = 0u; j < 8u; ++j)
                        {
                            UInt word = j < 4u ? meta.z : meta.w;
                            UInt code = (word >> ((j & 3u) * 8u)) & 255u;
                            leaves |= select(0u, 1u << j, (code != 0u) & ((code & 128u) == 0u));
                        }
                        leaf_order = permute(leaves);
                    }
                    reload = false;
                });
                if_(enter, [&] {
                    auto header = scene.compact_nodes->read(node * 5u);
                    Float3 base = make_float3(as<float>(header.x), as<float>(header.y), as<float>(header.z));
                    UInt4 qx = scene.compact_nodes->read(node * 5u + 2u);
                    UInt4 qy = scene.compact_nodes->read(node * 5u + 3u);
                    UInt4 qz = scene.compact_nodes->read(node * 5u + 4u);
                    mask = 0u;
                    for (uint32_t half = 0u; half < 2u; ++half)
                    {
                        UInt word = half == 0u ? meta.z : meta.w;
                        UInt4 codes = (make_uint4(word) >> shifts) & make_uint4(255u);
                        UInt4 valid = lane_mask(codes != make_uint4(0u));
                        if_(profile, [&] { box_tests += valid.x + valid.y + valid.z + valid.w; });
                        Float4 near_t = make_float4(0.f), end_t = make_float4(best);
                        for (uint32_t a = 0u; a < 3u; ++a)
                        {
                            auto &q = a == 0u ? qx : (a == 1u ? qy : qz);
                            UInt low = half == 0u ? q.x : q.y;
                            UInt high = half == 0u ? q.z : q.w;
                            Float scale = as<float>(((header.w >> (a * 8u)) & 255u) << 23u);
                            auto lo = make_float4(base[a]) + cast<float4>((make_uint4(low) >> shifts) & make_uint4(255u)) * scale;
                            auto hi = make_float4(base[a]) + cast<float4>((make_uint4(high) >> shifts) & make_uint4(255u)) * scale;
                            if_(parallel[a], [&] {
                                valid &= lane_mask(lo <= make_float4(origin[a])) & lane_mask(hi >= make_float4(origin[a]));
                            }).else_([&] {
                                auto t0 = (lo - origin[a]) * safe_inverse[a];
                                auto t1 = (hi - origin[a]) * safe_inverse[a];
                                near_t = max(near_t, min(t0, t1));
                                end_t = min(end_t, max(t0, t1));
                            });
                        }
                        valid &= lane_mask(near_t <= end_t);
                        UInt bits = valid.x | (valid.y << 1u) | (valid.z << 2u) | (valid.w << 3u);
                        mask |= bits << (half * 4u);
                    }
                    mask = permute(mask);
                    enter = false;
                });
                if_(mask == 0u, [&] {
                    if_(sp == 0u, [&] { node = SoftwareScene::invalid; })
                        .else_([&] {
                            sp -= 1u;
                            UInt entry = stack[sp];
                            node = entry >> 8u; mask = entry & 255u;
                            reload = true;
                        });
                }).else_([&] {
                    UInt candidates = mask;
                    if (any_hit)
                        if_((mask & leaf_order) != 0u, [&] { candidates = mask & leaf_order; });
                    UInt ordered_slot = ctz(candidates);
                    mask &= ~(1u << ordered_slot);
                    UInt slot = ordered_slot ^ octant;
                    UInt word = select(meta.z, meta.w, slot >= 4u);
                    UInt code = (word >> ((slot & 3u) * 8u)) & 255u;
                    if_((code & 128u) != 0u, [&] {
                        if_(mask != 0u, [&] {
                            if_(sp == 16u, [&] { overflow = true; })
                                .else_([&] {
                                    stack[sp] = (node << 8u) | mask;
                                    sp += 1u;
                                });
                        });
                        node = meta.x + (code & 127u) - 1u;
                        enter = true; reload = true;
                    }).else_([&] {
                        test_leaf(scene.compact_leaves->read(meta.y + code - 1u));
                    });
                });
                if_(overflow, [&] { break_(); });
            });
            if_(!overflow, [&] { group = SoftwareScene::invalid; });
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
                auto scale = boxes->read(group * 2u + 1u).xyz();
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
                    auto lo = make_float4(base[axis]) + cast<float4>(bits & make_uint4(65535u)) * scale[axis];
                    auto hi = make_float4(base[axis]) + cast<float4>(bits >> 16u) * scale[axis];
                    if_(parallel[axis], [&] {
                        valid &= lane_mask(lo <= make_float4(origin[axis])) &
                            lane_mask(hi >= make_float4(origin[axis]));
                    }).else_([&] {
                        auto t0 = (lo - origin[axis]) * safe_inverse[axis];
                        auto t1 = (hi - origin[axis]) * safe_inverse[axis];
                        near_t = max(near_t, min(t0, t1));
                        end_t = min(end_t, max(t0, t1));
                    });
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
