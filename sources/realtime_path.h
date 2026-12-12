#pragma once

#include "sources/software_scene.h"

namespace research
{
    // Matched diffuse estimator with specialized closest-hit and any-hit queries.
    static auto realtime_path_shader(lcompute::Device &gpu, SoftwareScene &scene)
    {
        using namespace lcompute;

        auto &tris = scene.vertices;
        auto &boxes = scene.boxes;
        auto &children = scene.children;
        auto &parents = scene.parents;
        auto &materials = scene.materials;
        auto &normals = scene.normals;
        auto &lights = scene.light_alias;
        auto &probability = scene.light_probability;
        const uint32_t nl = scene.light_count;

        return gpu.compile<2>([&](ImageFloat mean, Float3 camera, Float3 forward,
            Float3 right, Float3 up, Float tan_fov, UInt spp, UInt seed,
            UInt max_depth, Float environment) {

            const auto xy = dispatch_id().xy();
            const auto size = dispatch_size().xy();

            UInt state = 0u;

            auto rng = [&]() {
                state = state * 747796405u + 2891336453u;
                UInt word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
                word = (word >> 22u) ^ word;

                return cast<float>(word >> 8u) * (1.f / 16777216.f);
            };

            auto trace = [&](Float3 origin, Float3 direction, Float far_t, bool any_hit) {
                Float best = far_t;
                UInt hit = 0xffffffffu;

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
                        auto a = project(tris->read(i * 3u).xyz() - origin);
                        auto b = project(tris->read(i * 3u + 1u).xyz() - origin);
                        auto c = project(tris->read(i * 3u + 2u).xyz() - origin);
                        Float u = c.x * b.y - c.y * b.x;
                        Float v = a.x * c.y - a.y * c.x;
                        Float w = b.x * a.y - b.y * a.x;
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
            };

            auto power = [](Float a, Float b) {
                return a * a / max(a * a + b * b, 1e-30f);
            };

            Float3 sum = make_float3(0.f);
            for (auto sample : dynamic_range(spp))
            {
                state = (xy.x + xy.y * size.x + 1u) ^ ((sample + 1u) * 0x9e3779b9u) ^ seed;
                Float jitter_x = rng(), jitter_y = rng();
                Float sx = (2.f * (cast<float>(xy.x) + jitter_x) / cast<float>(size.x) - 1.f) *
                    cast<float>(size.x) / cast<float>(size.y);
                Float sy = 1.f - 2.f * (cast<float>(xy.y) + jitter_y) / cast<float>(size.y);

                Float3 origin = camera;
                Float3 dir = normalize(forward + tan_fov * (sx * right + sy * up));
                Float3 throughput = make_float3(1.f);
                Float3 radiance = make_float3(0.f);

                Float3 previous_point = camera;
                Float previous_pdf = 0.f;

                for (auto bounce : dynamic_range(max_depth))
                {
                    auto [t, id] = trace(origin, dir, 1e30f, false);

                    if_(id == 0xffffffffu, [&] {
                        radiance += throughput * environment;
                        break_();
                    });

                    auto normal_area = normals->read(id);
                    auto color = materials->read(id * 2u).xyz();
                    auto emission = materials->read(id * 2u + 1u).xyz();

                    Float3 point = origin + dir * t;
                    Float3 n = normal_area.xyz();

                    if_(dot(n, dir) > 0.f, [&] { n = -n; });

                    Float eps = max(1e-5f, 1e-7f * max(abs(point.x), max(abs(point.y), abs(point.z))));
                    Float weight = 1.f;

                    // MIS on light hits.
                    if (nl > 0)
                    {
                        if_((bounce > 0u) & (dot(emission, make_float3(1.f)) > 0.f), [&] {
                            auto delta = point - previous_point;
                            Float area = normal_area.w;
                            Float pdf = probability->read(id) * dot(delta, delta) /
                                (area * max(abs(dot(n, dir)), 1e-12f));

                            weight = power(previous_pdf, pdf);
                        });
                    }

                    radiance += throughput * emission * weight;
                    if_(max(color.x, max(color.y, color.z)) <= 0.f, [&] { break_(); });

                    // Next-event estimation and power-heuristic MIS.
                    if (nl > 0)
                    {
                        Float choice = rng() * float(nl);
                        UInt column = min(cast<uint32_t>(choice), nl - 1u);
                        auto entry = lights->read(column * 2u);
                        UInt light_id = entry.x;
                        if_(rng() >= cast<float>(entry.y) * (1.f / 16777216.f), [&] {
                            light_id = lights->read(column * 2u + 1u).x;
                        });
                        auto la = tris->read(light_id * 3u).xyz();
                        auto le1 = tris->read(light_id * 3u + 1u).xyz() - la;
                        auto le2 = tris->read(light_id * 3u + 2u).xyz() - la;
                        auto le = materials->read(light_id * 2u + 1u).xyz();
                        auto light_normal_area = normals->read(light_id);

                        Float a = sqrt(rng()), b = rng();
                        auto lp = la + le1 * (a * (1.f - b)) + le2 * (a * b);
                        auto delta = lp - point;
                        Float dist2 = dot(delta, delta);
                        Float dist = sqrt(dist2);
                        Float3 ldir = delta / max(dist, 1e-12f);

                        Float cos_s = max(0.f, dot(n, ldir));
                        Float cos_l = abs(dot(light_normal_area.xyz(), -ldir));
                        Float area = light_normal_area.w;

                        if_((cos_s > 0.f) & (cos_l > 1e-8f) & (dist > 2.f * eps), [&] {
                            Float pdf = probability->read(light_id) * dist2 / (area * cos_l);
                            Float bsdf = cos_s * .31830988618f;

                            auto shadow_o = point + n * eps;
                            auto shadow_delta = lp - shadow_o;
                            Float shadow_dist = length(shadow_delta);
                            auto [st, blocker] = trace(
                                shadow_o, shadow_delta / max(shadow_dist, 1e-12f),
                                max(shadow_dist - eps, 0.f), true
                            );

                            if_(blocker == 0xffffffffu, [&] {
                                // At the last bounce there is no competing BSDF light sample.
                                Float mis = 1.f;

                                if_(bounce + 1u < max_depth, [&] {
                                    mis = power(pdf, bsdf);
                                });

                                radiance += throughput * color * le * (bsdf * mis / max(pdf, 1e-30f));
                            });
                        });
                    }

                    if_(bounce + 1u >= max_depth, [&] { break_(); });

                    throughput *= color;

                    // Roulette is applied after NEE; surviving paths carry inverse survival weight.
                    Float survival = 1.f;

                    if_(bounce >= 3u, [&] {
                        survival = clamp(max(throughput.x, max(throughput.y, throughput.z)), .05f, .95f);
                        if_(rng() >= survival, [&] { break_(); });
                        throughput /= survival;
                    });

                    Float r = sqrt(rng()), phi = 6.28318530718f * rng();
                    Float3 axis = make_float3(0.f, 1.f, 0.f);

                    if_(abs(n.y) > .9f, [&] { axis = make_float3(1.f, 0.f, 0.f); });

                    auto tangent = normalize(cross(axis, n));
                    auto bitangent = cross(n, tangent);

                    dir = normalize(tangent * (r * cos(phi)) + bitangent * (r * sin(phi)) +
                        n * sqrt(max(0.f, 1.f - r * r)));

                    // MIS uses the conditional direction PDF. Roulette is independent of direction.
                    previous_pdf = max(dot(n, dir), 0.f) * .31830988618f;
                    previous_point = point;
                    origin = point + n * eps;
                }

                sum += radiance;
            }
            mean.write(xy, make_float4(sum / max(cast<float>(spp), 1.f), 1.f));
        });
    }

}
