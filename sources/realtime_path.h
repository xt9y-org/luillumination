#pragma once

#include "sources/software_trace.h"
#include "sources/light_sampling.h"
#include "sources/emitter_sampling.h"
#include "sources/path_denoise.h"

namespace research
{
    // Matched diffuse estimator with specialized closest-hit and any-hit queries.
    static auto realtime_path_shader(lcompute::Device &gpu, SoftwareScene &scene, PathBuffers &buffers, bool denoise)
    {
        using namespace lcompute;

        auto &materials = scene.materials;
        auto &material_ids = scene.material_ids;
        auto &normals = scene.normals;
        auto &directions = scene.directions;
        const uint32_t nl = scene.light_count;
        auto &guide_position = buffers.position;
        auto &guide_normal = buffers.normal;
        auto &guide_albedo = buffers.albedo;
        auto &direct_out = buffers.direct[0];
        auto &indirect_out = buffers.indirect[0];
        auto &primary_out = buffers.primary;

        return gpu.compile<2>([&](ImageFloat mean, Float3 camera, Float3 forward,
            Float3 right, Float3 up, Float tan_fov, UInt spp, UInt seed,
            UInt max_depth, Float environment, Bool profile, Bool hierarchical, Bool adaptive, Bool solid, Bool env_nee, BufferUInt4 counters) {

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
                    center_albedo = materials->read(material_ids->read(id) * 2u).xyz();
                    footprint = max(1e-5f, t * 2.f * tan_fov / cast<float>(size.y));
                });
            }
            UInt pilot_count = 0u, final_count = spp, total_count = spp;
            Float pilot_mean = 0.f, pilot_m2 = 0.f;
            if_(adaptive & (spp >= 8u), [&] {
                pilot_count = 4u;
                final_count = spp - pilot_count;
            });
            for (auto work : dynamic_range(spp))
            {
                if_(work >= total_count, [&] { break_(); });
                Bool pilot = work < pilot_count;
                UInt sample = work;
                UInt sample_seed = pixel_seed;
                if_(pilot, [&] { sample_seed = sample_hash(pixel_seed ^ 0xb5297a4du); })
                    .else_([&] { sample = work - pilot_count; });
                auto rng = [&](UInt dimension) {
                    return sample_dimension(directions, sample, dimension, sample_seed);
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
                    UInt dimension = 2u + bounce * 9u;
                    auto [t, id] = trace(origin, dir, 1e30f, false);

                    if_(id == 0xffffffffu, [&] {
                        Float mis = 1.f;
                        if_(env_nee & (bounce > 0u), [&] { mis = .5f; });
                        add_light(throughput * environment * mis, bounce, false);
                        if (denoise) if_(bounce == 0u, [&] { stable = false; });
                        break_();
                    });

                    auto normal_area = normals->read(id);
                    UInt material = material_ids->read(id) * 2u;
                    auto color = materials->read(material).xyz();
                    auto emission = materials->read(material + 1u).xyz();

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
                            Float pdf = light_selection_pdf(scene, id, previous_point, hierarchical) *
                                emitter_pdf(scene, id, previous_point, point, solid);

                            weight = power(previous_pdf, pdf);
                        });
                    }

                    add_light(throughput * emission * weight, bounce, false);
                    if_(max(color.x, max(color.y, color.z)) <= 0.f, [&] { break_(); });

                    // Next-event estimation and power-heuristic MIS.
                    if (nl > 0)
                    {
                        auto [light_id, selection_pdf] = select_light(scene, point,
                            rng(dimension), rng(dimension + 1u), hierarchical);
                        auto le = materials->read(material_ids->read(light_id) * 2u + 1u).xyz();
                        auto light_normal_area = normals->read(light_id);
                        auto [lp, directional_pdf] = sample_emitter(scene, light_id, point,
                            rng(dimension + 2u), rng(dimension + 3u), solid);
                        auto delta = lp - point;
                        Float dist2 = dot(delta, delta);
                        Float dist = sqrt(dist2);
                        Float3 ldir = delta / max(dist, 1e-12f);

                        Float cos_s = max(0.f, dot(n, ldir));
                        Float cos_l = abs(dot(light_normal_area.xyz(), -ldir));

                        if_((cos_s > 0.f) & (cos_l > 1e-8f) & (dist > 2.f * eps), [&] {
                            Float pdf = selection_pdf * directional_pdf;
                            Float bsdf = cos_s * .31830988618f;

                            auto shadow_o = offset_ray(point, n);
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

                    // Constant environment: an independent cosine-weighted
                    // NEE sample competes with the BSDF escape sample. Skip at
                    // the terminal interaction to match reference depth semantics.
                    if_(env_nee & (environment > 0.f) & (bounce + 1u < max_depth), [&] {
                        auto ed = sample_cosine(n, rng(dimension + 7u), rng(dimension + 8u));
                        auto [et, blocker] = trace(offset_ray(point, n), ed, 1e30f, true);
                        if_(blocker == SoftwareScene::invalid, [&] {
                            add_light(throughput * color * environment * .5f, bounce, true);
                        });
                    });

                    if_(bounce + 1u >= max_depth, [&] { break_(); });

                    throughput *= color;

                    // Roulette is applied after NEE; surviving paths carry inverse survival weight.
                    Float survival = 1.f;

                    if_(bounce >= 3u, [&] {
                        survival = clamp(max(throughput.x, max(throughput.y, throughput.z)), .05f, .95f);
                        if_(rng(dimension + 4u) >= survival, [&] { break_(); });
                        throughput /= survival;
                    });

                    dir = sample_cosine(n, rng(dimension + 5u), rng(dimension + 6u));

                    // MIS uses the conditional direction PDF. Roulette is independent of direction.
                    previous_pdf = max(dot(n, dir), 0.f) * .31830988618f;
                    previous_point = point;
                    origin = offset_ray(point, n);
                }

                if_(pilot, [&] {
                    Float value = dot(radiance, make_float3(.2126f, .7152f, .0722f));
                    Float delta = value - pilot_mean;
                    pilot_mean += delta / cast<float>(work + 1u);
                    pilot_m2 += delta * (value - pilot_mean);
                    if_(work + 1u == pilot_count, [&] {
                        Float variation = sqrt(max(pilot_m2 / 3.f, 0.f)) / max(abs(pilot_mean), .01f);
                        // Dark pilots may have missed rare emitters: retain the
                        // full budget there. Pilot paths never enter the mean.
                        if_(pilot_mean > .01f, [&] {
                            if_(variation < .15f, [&] {
                                final_count = max(4u, final_count / 3u);
                            }).else_([&] {
                                if_(variation < .5f, [&] {
                                    final_count = max(4u, final_count * 2u / 3u);
                                });
                            });
                        });
                        total_count = pilot_count + final_count;
                    });
                }).else_([&] {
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
                });
            }
            Float samples = max(cast<float>(final_count), 1.f);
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
                counters.write(xy.y * size.x + xy.x,
                    make_uint4(path_rays, shadow_rays, box_tests, triangle_tests));
            });
        });
    }

}
