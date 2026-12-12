#pragma once

#include "sources/reference.h"

namespace research
{
    // Matched diffuse estimator with specialized closest-hit and any-hit queries.
    static auto realtime_path_shader(lcompute::Device &gpu, GpuScene &scene)
    {
        using namespace lcompute;

        auto &tris = scene.triangles;
        auto &boxes = scene.bounds;
        auto &nodes = scene.nodes;
        auto &lights = scene.lights;
        const uint32_t nn = scene.node_count, nl = scene.light_count;

        return gpu.compile<2>([&](ImageFloat mean, Float3 camera, Float3 forward,
            Float3 right, Float3 up, Float tan_fov, UInt spp, UInt seed,
            UInt max_depth, Float environment) {

            const auto xy = dispatch_id().xy();
            const auto size = dispatch_size().xy();

            UInt state = xy.x + xy.y * size.x + 1u;
            state ^= (spp + 1u) * 0x9e3779b9u ^ seed;

            auto rng = [&]() {
                state = state * 747796405u + 2891336453u;
                UInt word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
                word = (word >> 22u) ^ word;

                return cast<float>(word >> 8u) * (1.f / 16777216.f);
            };

            auto trace = [&](Float3 origin, Float3 direction, Float far_t, bool any_hit) {
                Float best = far_t;
                UInt hit = 0xffffffffu;
                UInt node = 0u;

                // Compute the inverse direction once per ray, not once per node.
                Bool3 parallel = abs(direction) < make_float3(1e-20f);
                Float3 inverse = make_float3(0.f);
                for (uint32_t a = 0; a < 3; ++a)
                    if_(!parallel[a], [&] { inverse[a] = 1.f / direction[a]; });

                loop([&] {
                    if_(node >= nn, [&] { break_(); });

                    auto meta = nodes->read(node);
                    auto lo = boxes->read(node * 2u).xyz();
                    auto hi = boxes->read(node * 2u + 1u).xyz();

                    Float near_t = 0.f;
                    Float end_t = best;
                    Bool valid = true;

                    for (uint32_t a = 0; a < 3; ++a)
                    {
                        if_(parallel[a], [&] {
                            valid = valid & (origin[a] >= lo[a]) & (origin[a] <= hi[a]);
                        }).else_([&] {
                            Float a0 = (lo[a] - origin[a]) * inverse[a];
                            Float a1 = (hi[a] - origin[a]) * inverse[a];

                            near_t = max(near_t, min(a0, a1));
                            end_t = min(end_t, max(a0, a1));
                        });
                    }

                    if_(valid & (near_t <= end_t), [&] {
                        if_(meta.z == 0u, [&] {
                            node += 1u;
                        }).else_([&] {
                            for (auto i : dynamic_range(meta.y, meta.y + meta.z))
                            {
                                auto a = tris->read(i * 5u).xyz();
                                auto e1 = tris->read(i * 5u + 1u).xyz();
                                auto e2 = tris->read(i * 5u + 2u).xyz();
                                auto p = cross(direction, e2);
                                Float det = dot(e1, p);

                                if_(abs(det) > 1e-12f, [&] {
                                    Float inv = 1.f / det;
                                    auto q0 = origin - a;
                                    Float u = dot(q0, p) * inv;
                                    auto q = cross(q0, e1);
                                    Float v = dot(direction, q) * inv;
                                    Float t = dot(e2, q) * inv;

                                    if_((u >= 0.f) & (v >= 0.f) & (u + v <= 1.f) &
                                        (t > 0.f) & (t < best), [&] {
                                        best = t;
                                        hit = i;
                                        if (any_hit) break_();
                                    });
                                });
                            }

                            node = meta.x;
                        });
                    }).else_([&] {
                        node = meta.x;
                    });
                    if (any_hit)
                        if_(hit != 0xffffffffu, [&] { break_(); });
                });

                return std::pair{best, hit};
            };

            auto power = [](Float a, Float b) {
                return a * a / max(a * a + b * b, 1e-30f);
            };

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

                auto e1 = tris->read(id * 5u + 1u).xyz();
                auto e2 = tris->read(id * 5u + 2u).xyz();
                auto color = tris->read(id * 5u + 3u).xyz();
                auto emission = tris->read(id * 5u + 4u).xyz();

                Float3 point = origin + dir * t;
                Float3 n = normalize(cross(e1, e2));

                if_(dot(n, dir) > 0.f, [&] { n = -n; });

                Float eps = max(1e-5f, 1e-7f * max(abs(point.x), max(abs(point.y), abs(point.z))));
                Float weight = 1.f;

                // MIS on light hits.
                if (nl > 0)
                {
                    if_((bounce > 0u) & (dot(emission, make_float3(1.f)) > 0.f), [&] {
                        auto delta = point - previous_point;
                        Float area = .5f * length(cross(e1, e2));
                        Float pdf = dot(delta, delta) /
                            (float(nl) * area * max(abs(dot(n, dir)), 1e-12f));

                        weight = power(previous_pdf, pdf);
                    });
                }

                radiance += throughput * emission * weight;
                if_(max(color.x, max(color.y, color.z)) <= 0.f, [&] { break_(); });

                // Next-event estimation and power-heuristic MIS.
                if (nl > 0)
                {
                    UInt light_id = lights->read(min(cast<uint32_t>(rng() * float(nl)), nl - 1u));
                    auto la = tris->read(light_id * 5u).xyz();
                    auto le1 = tris->read(light_id * 5u + 1u).xyz();
                    auto le2 = tris->read(light_id * 5u + 2u).xyz();
                    auto le = tris->read(light_id * 5u + 4u).xyz();

                    Float a = sqrt(rng()), b = rng();
                    auto lp = la + le1 * (a * (1.f - b)) + le2 * (a * b);
                    auto delta = lp - point;
                    Float dist2 = dot(delta, delta);
                    Float dist = sqrt(dist2);
                    Float3 ldir = delta / max(dist, 1e-12f);

                    Float cos_s = max(0.f, dot(n, ldir));
                    Float cos_l = abs(dot(normalize(cross(le1, le2)), -ldir));
                    Float area = .5f * length(cross(le1, le2));

                    if_((cos_s > 0.f) & (cos_l > 1e-8f) & (dist > 2.f * eps), [&] {
                        Float pdf = dist2 / (float(nl) * area * cos_l);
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

            if_(spp == 0u, [&] {
                mean.write(xy, make_float4(radiance, 1.f));
            }).else_([&] {
                auto old = mean.read(xy).xyz();
                mean.write(xy, make_float4(old + (radiance - old) / cast<float>(spp + 1u), 1.f));
            });
        });
    }

}
