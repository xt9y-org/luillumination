#pragma once

#include "sources/software_trace.h"
#include "sources/path_denoise.h"

namespace research
{
    // Matched diffuse estimator with specialized closest-hit and any-hit queries.
    static auto realtime_path_shader(lcompute::Device &gpu, SoftwareScene &scene, PathBuffers &buffers, bool denoise)
    {
        using namespace lcompute;

        auto &tris = scene.vertices;
        auto &materials = scene.materials;
        auto &normals = scene.normals;
        auto &lights = scene.light_alias;
        auto &probability = scene.light_probability;
        auto &directions = scene.directions;
        const uint32_t nl = scene.light_count;
        auto &counters = buffers.counters;
        auto &guide_position = buffers.position;
        auto &guide_normal = buffers.normal;
        auto &guide_albedo = buffers.albedo;
        auto &direct_out = buffers.direct[0];
        auto &indirect_out = buffers.indirect[0];
        auto &primary_out = buffers.primary;

        return gpu.compile<2>([&](ImageFloat mean, Float3 camera, Float3 forward,
            Float3 right, Float3 up, Float tan_fov, UInt spp, UInt seed,
            UInt max_depth, Float environment, Bool profile) {

            const auto xy = dispatch_id().xy();
            const auto size = dispatch_size().xy();

            UInt pixel_seed = sample_hash(xy.x + xy.y * size.x) ^ seed;
            UInt path_rays = 0u, shadow_rays = 0u, box_tests = 0u, triangle_tests = 0u;

            auto trace = [&](Float3 origin, Float3 direction, Float far_t, bool any_hit) {
                return trace_software(scene, origin, direction, far_t, any_hit,
                    profile, path_rays, shadow_rays, box_tests, triangle_tests);
            };

            auto power = [](Float a, Float b) {
                return a * a / max(a * a + b * b, 1e-30f);
            };

            Float3 sum = make_float3(0.f);
            Float3 sum_primary = make_float3(0.f), sum_direct = make_float3(0.f), sum_indirect = make_float3(0.f);
            Float direct_mean = 0.f, direct_m2 = 0.f, indirect_mean = 0.f, indirect_m2 = 0.f;
            Float3 center_point = make_float3(0.f), center_normal = make_float3(0.f), center_albedo = make_float3(0.f);
            Float center_depth = 0.f, footprint = 0.f;
            Bool stable = false;
            if (denoise)
            {
                Float sx = (2.f * (cast<float>(xy.x) + .5f) / cast<float>(size.x) - 1.f) *
                    cast<float>(size.x) / cast<float>(size.y);
                Float sy = 1.f - 2.f * (cast<float>(xy.y) + .5f) / cast<float>(size.y);
                Float3 dir = normalize(forward + tan_fov * (sx * right + sy * up));
                auto [t, id] = trace(camera, dir, 1e30f, false);
                if_(id != SoftwareScene::invalid, [&] {
                    stable = true;
                    center_point = camera + dir * t;
                    center_normal = normals->read(id).xyz();
                    if_(dot(center_normal, dir) > 0.f, [&] { center_normal = -center_normal; });
                    center_depth = t;
                    center_albedo = materials->read(id * 2u).xyz();
                    footprint = max(1e-5f, t * 2.f * tan_fov / cast<float>(size.y));
                });
            }
            for (auto sample : dynamic_range(spp))
            {
                auto rng = [&](UInt dimension) {
                    return sample_dimension(directions, sample, dimension, pixel_seed);
                };
                Float jitter_x = rng(0u), jitter_y = rng(1u);
                Float sx = (2.f * (cast<float>(xy.x) + jitter_x) / cast<float>(size.x) - 1.f) *
                    cast<float>(size.x) / cast<float>(size.y);
                Float sy = 1.f - 2.f * (cast<float>(xy.y) + jitter_y) / cast<float>(size.y);

                Float3 origin = camera;
                Float3 dir = normalize(forward + tan_fov * (sx * right + sy * up));
                Float3 throughput = make_float3(1.f);
                Float3 radiance = make_float3(0.f);
                Float3 direct = make_float3(0.f), indirect = make_float3(0.f), primary = make_float3(0.f);
                auto add_light = [&](Float3 value, UInt bounce, bool nee) {
                    radiance += value;
                    if (denoise)
                    {
                        if (nee)
                        {
                            if_(bounce == 0u, [&] { direct += value; })
                                .else_([&] { indirect += value; });
                        }
                        else
                        {
                            if_(bounce == 0u, [&] { primary += value; })
                                .else_([&] {
                                    if_(bounce == 1u, [&] { direct += value; })
                                        .else_([&] { indirect += value; });
                                });
                        }
                    }
                };

                Float3 previous_point = camera;
                Float previous_pdf = 0.f;

                for (auto bounce : dynamic_range(max_depth))
                {
                    UInt dimension = 2u + bounce * 7u;
                    auto [t, id] = trace(origin, dir, 1e30f, false);

                    if_(id == 0xffffffffu, [&] {
                        add_light(throughput * environment, bounce, false);
                        if (denoise) if_(bounce == 0u, [&] { stable = false; });
                        break_();
                    });

                    auto normal_area = normals->read(id);
                    auto color = materials->read(id * 2u).xyz();
                    auto emission = materials->read(id * 2u + 1u).xyz();

                    Float3 point = origin + dir * t;
                    Float3 n = normal_area.xyz();

                    if_(dot(n, dir) > 0.f, [&] { n = -n; });
                    if (denoise)
                    {
                        if_(bounce == 0u, [&] {
                            auto diff = abs(color - center_albedo);
                            Float plane = abs(dot(center_normal, point - center_point));
                            stable = stable & (dot(n, center_normal) > .98f) &
                                (plane <= footprint * .25f) &
                                (max(diff.x, max(diff.y, diff.z)) <= .001f);
                        });
                    }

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

                    add_light(throughput * emission * weight, bounce, false);
                    if_(max(color.x, max(color.y, color.z)) <= 0.f, [&] { break_(); });

                    // Next-event estimation and power-heuristic MIS.
                    if (nl > 0)
                    {
                        Float choice = rng(dimension) * float(nl);
                        UInt column = min(cast<uint32_t>(choice), nl - 1u);
                        auto entry = lights->read(column * 2u);
                        UInt light_id = entry.x;
                        if_(rng(dimension + 1u) >= cast<float>(entry.y) * (1.f / 16777216.f), [&] {
                            light_id = lights->read(column * 2u + 1u).x;
                        });
                        auto la = tris->read(light_id * 3u).xyz();
                        auto le1 = tris->read(light_id * 3u + 1u).xyz() - la;
                        auto le2 = tris->read(light_id * 3u + 2u).xyz() - la;
                        auto le = materials->read(light_id * 2u + 1u).xyz();
                        auto light_normal_area = normals->read(light_id);

                        Float a = sqrt(rng(dimension + 2u)), b = rng(dimension + 3u);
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

                                add_light(throughput * color * le * (bsdf * mis / max(pdf, 1e-30f)), bounce, true);
                            });
                        });
                    }

                    if_(bounce + 1u >= max_depth, [&] { break_(); });

                    throughput *= color;

                    // Roulette is applied after NEE; surviving paths carry inverse survival weight.
                    Float survival = 1.f;

                    if_(bounce >= 3u, [&] {
                        survival = clamp(max(throughput.x, max(throughput.y, throughput.z)), .05f, .95f);
                        if_(rng(dimension + 4u) >= survival, [&] { break_(); });
                        throughput /= survival;
                    });

                    Float r = sqrt(rng(dimension + 5u)), phi = 6.28318530718f * rng(dimension + 6u);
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
                if (denoise)
                {
                    auto albedo = max(center_albedo, make_float3(.001f));
                    auto d = direct / albedo, i = indirect / albedo;
                    sum_primary += primary;
                    sum_direct += d; sum_indirect += i;
                    const auto lum = make_float3(.2126f, .7152f, .0722f);
                    Float ld = dot(d, lum), li = dot(i, lum);
                    Float delta_d = ld - direct_mean, delta_i = li - indirect_mean;
                    direct_mean += delta_d / cast<float>(sample + 1u);
                    indirect_mean += delta_i / cast<float>(sample + 1u);
                    direct_m2 += delta_d * (ld - direct_mean);
                    indirect_m2 += delta_i * (li - indirect_mean);
                }
            }
            Float samples = max(cast<float>(spp), 1.f);
            mean.write(xy, make_float4(sum / samples, 1.f));
            if (denoise)
            {
                Float denom = samples * max(samples - 1.f, 1.f);
                Float valid = 0.f;
                if_(stable, [&] { valid = 1.f; });
                guide_position->write(xy, make_float4(center_point, valid));
                guide_normal->write(xy, make_float4(center_normal, center_depth));
                guide_albedo->write(xy, make_float4(center_albedo, 1.f));
                primary_out->write(xy, make_float4(sum_primary / samples, 1.f));
                direct_out->write(xy, make_float4(sum_direct / samples, max(direct_m2 / denom, 0.f)));
                indirect_out->write(xy, make_float4(sum_indirect / samples, max(indirect_m2 / denom, 0.f)));
            }
            if_(profile, [&] {
                counters->write(xy.y * size.x + xy.x,
                    make_uint4(path_rays, shadow_rays, box_tests, triangle_tests));
            });
        });
    }

}
