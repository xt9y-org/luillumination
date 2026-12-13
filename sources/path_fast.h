#pragma once

#include "sources/primary_cache.h"
#include "sources/light_sampling.h"
#include "sources/emitter_sampling.h"

namespace research
{
    // Common three-interaction raw estimator. No reconstruction, adaptive
    // sampling, environment NEE or solid-angle branches in the hot kernel.
    static auto fast_path_shader(lcompute::Device &gpu, SoftwareScene &scene,
        lcompute::Buffer<uint32_t> &primary_cache, bool profile)
    {
        using namespace lcompute;
        auto &normals = scene.normals;
        auto &materials = scene.materials;
        auto &material_ids = scene.material_ids;
        auto &vertices = scene.vertices;
        auto &directions = scene.directions;
        const uint32_t nl = scene.light_count;

        return gpu.compile<2>([&](ImageFloat output, BufferFloat4 partial,
            Float3 camera, Float3 forward, Float3 right, Float3 up, Float tan_fov,
            UInt spp, UInt groups, UInt seed, Float environment, Bool spatial_lights,
            UInt tile, Bool cache_enabled, BufferUInt4 counters) {
            set_block_size(8u, 8u, 1u);
            auto launch = dispatch_id().xy();
            UInt width = dispatch_size().x / groups;
            UInt height = dispatch_size().y;
            UInt group = launch.x / width;
            auto xy = make_uint2(launch.x % width, launch.y);
            UInt pixel = xy.y * width + xy.x;
            UInt tile_width = (width + tile - 1u) / tile;
            UInt cache_offset = ((xy.y / tile) * tile_width + xy.x / tile) * primary_stride;
            UInt local_count = spp / groups;
            UInt start = group * local_count;
            UInt pixel_seed = sample_hash(pixel) ^ seed;
            Float inv_width = 1.f / cast<float>(width);
            Float inv_height = 1.f / cast<float>(height);
            Float aspect = cast<float>(width) * inv_height;
            Float3 sum = make_float3(0.f);
            UInt primary_hint = SoftwareScene::invalid;
            UInt shadow0 = SoftwareScene::invalid, shadow1 = SoftwareScene::invalid, shadow2 = SoftwareScene::invalid;

            UInt path_rays = 0u, shadow_rays = 0u, box_tests = 0u, triangle_tests = 0u;
            auto trace = [&](Float3 origin, Float3 direction, Float far_t, bool any_hit, UInt candidate, Bool primary) {
                return trace_software(scene, origin, direction, far_t, any_hit, Bool(profile),
                    path_rays, shadow_rays, box_tests, triangle_tests, candidate,
                    &primary_cache, cache_offset, primary & cache_enabled);
            };
            auto power = [](Float a, Float b) {
                Float m = max(max(a, b), 1e-20f);
                Float x = a / m, y = b / m;
                return x * x / max(x * x + y * y, 1e-30f);
            };

            for (auto k : dynamic_range(local_count))
            {
                UInt sample = start + k;
                auto rng = [&](UInt dim) {
                    return sample_dimension(directions, sample, dim, pixel_seed);
                };
                Float sx = (2.f * (cast<float>(xy.x) + rng(0u)) * inv_width - 1.f) * aspect;
                Float sy = 1.f - 2.f * (cast<float>(xy.y) + rng(1u)) * inv_height;
                Float3 origin = camera;
                Float3 dir = normalize(forward + tan_fov * (sx * right + sy * up));
                Float3 beta = make_float3(1.f), L = make_float3(0.f);
                Float3 previous_point = camera;
                Float previous_pdf = 0.f;

                for (auto bounce : dynamic_range(3u))
                {
                    UInt dim = 2u + bounce * 9u;
                    UInt candidate = select(SoftwareScene::invalid, primary_hint, bounce == 0u);
                    auto [t, id] = trace(origin, dir, 1e30f, false, candidate, bounce == 0u);
                    if_(bounce == 0u, [&] { primary_hint = id; });
                    if_(id == SoftwareScene::invalid, [&] {
                        L += beta * environment;
                        break_();
                    });

                    auto na = normals->read(id);
                    UInt material = material_ids->read(id) * 2u;
                    auto color = materials->read(material).xyz();
                    auto emission = materials->read(material + 1u).xyz();
                    Float3 point = origin + dir * t;
                    Float3 n = na.xyz();
                    if_(dot(n, dir) > 0.f, [&] { n = -n; });
                    Float3 next_origin = offset_ray(point, n);
                    Float eps = max(1e-5f, 1e-7f * max(abs(point.x), max(abs(point.y), abs(point.z))));

                    if_(dot(emission, make_float3(1.f)) > 0.f, [&] {
                        Float mis = 1.f;
                        if (nl > 0u)
                        {
                            if_(bounce != 0u, [&] {
                                auto delta = point - previous_point;
                                Float dist2 = dot(delta, delta);
                                Float cosine = abs(dot(na.xyz(), delta / max(sqrt(dist2), 1e-12f)));
                                Float pdf = light_selection_pdf(scene, id, previous_point, spatial_lights) *
                                    dist2 / max(na.w * cosine, 1e-30f);
                                mis = power(previous_pdf, pdf);
                            });
                        }
                        L += beta * emission * mis;
                    });
                    beta *= color;
                    if_(max(beta.x, max(beta.y, beta.z)) <= 0.f, [&] { break_(); });

                    if (nl > 0u)
                    {
                        auto [light, selection_pdf] = select_light(scene, point,
                            rng(dim), rng(dim + 1u), spatial_lights);
                        auto a = vertices->read(light * 3u).xyz();
                        auto b = vertices->read(light * 3u + 1u).xyz();
                        auto c = vertices->read(light * 3u + 2u).xyz();
                        Float r = sqrt(rng(dim + 2u)), v = rng(dim + 3u);
                        Float3 lp = a + (b - a) * (r * (1.f - v)) + (c - a) * (r * v);
                        auto delta = lp - point;
                        Float dist2 = dot(delta, delta), dist = sqrt(dist2);
                        auto ldir = delta / max(dist, 1e-12f);
                        Float cos_s = dot(n, ldir);
                        // Back-facing light samples need no material or shadow query.
                        if_((cos_s > 0.f) & (dist > 2.f * eps), [&] {
                            auto ln = normals->read(light);
                            Float cos_l = abs(dot(ln.xyz(), ldir));
                            if_(cos_l > 1e-8f, [&] {
                                Float pdf = selection_pdf * dist2 / max(ln.w * cos_l, 1e-30f);
                                auto sd = lp - next_origin;
                                Float distance = length(sd);
                                UInt hint = select(shadow2, shadow1, bounce == 1u);
                                hint = select(hint, shadow0, bounce == 0u);
                                auto [st, blocker] = trace(next_origin, sd,
                                    max(1.f - eps / max(distance, 1e-12f), 0.f), true, hint, Bool(false));
                                if_(blocker != SoftwareScene::invalid, [&] {
                                    if_(bounce == 0u, [&] { shadow0 = blocker; })
                                        .else_([&] {
                                            if_(bounce == 1u, [&] { shadow1 = blocker; })
                                                .else_([&] { shadow2 = blocker; });
                                        });
                                });
                                if_(blocker == SoftwareScene::invalid, [&] {
                                    auto le = materials->read(material_ids->read(light) * 2u + 1u).xyz();
                                    Float bsdf = cos_s * .31830988618f, mis = 1.f;
                                    if_(bounce < 2u, [&] { mis = power(pdf, bsdf); });
                                    L += beta * le * (bsdf * mis / max(pdf, 1e-30f));
                                });
                            });
                        });
                    }

                    if_(bounce == 2u, [&] { break_(); });
                    dir = sample_cosine(n, rng(dim + 5u), rng(dim + 6u));
                    previous_pdf = max(dot(n, dir), 0.f) * .31830988618f;
                    previous_point = point;
                    origin = next_origin;
                }

                sum += L;
            }
            if (profile) counters.write(group * width * height + pixel,
                make_uint4(path_rays, shadow_rays, box_tests, triangle_tests));
            auto result = make_float4(sum / cast<float>(local_count), 1.f);
            if_(groups == 1u, [&] { output.write(xy, result); })
                .else_([&] { partial.write(group * width * height + pixel, result); });
        });
    }

    static auto resolve_fast_path_shader(lcompute::Device &gpu)
    {
        using namespace lcompute;
        return gpu.compile<2>([](ImageFloat output, BufferFloat4 partial, UInt groups) {
            auto xy = dispatch_id().xy();
            auto size = dispatch_size().xy();
            UInt pixel = xy.y * size.x + xy.x, stride = size.x * size.y;
            Float3 sum = make_float3(0.f);
            for (auto i : dynamic_range(groups))
                sum += partial.read(i * stride + pixel).xyz();
            output.write(xy, make_float4(sum / cast<float>(groups), 1.f));
        });
    }
}
