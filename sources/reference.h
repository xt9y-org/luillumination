#pragma once

#include "sources/research_scene.h"
#include <luisa/luisa-compute.h>
#include <luisa/dsl/syntax.h>
#include <utility>
#include <tuple>

namespace research
{
    namespace lcompute = luisa::compute;

    struct GpuScene {
        lcompute::Buffer<luisa::float4> triangles, bounds;
        lcompute::Buffer<luisa::uint4> nodes;
        lcompute::Buffer<uint32_t> lights;
        lcompute::Buffer<luisa::float3> vertices;
        lcompute::Buffer<lcompute::Triangle> indices;
        lcompute::Mesh mesh;
        lcompute::Accel accel;
        bool native_rt = false;
        uint32_t node_count{}, light_count{};
        size_t bytes{};

        GpuScene(lcompute::Device &gpu, lcompute::Stream &stream,
            const Geometry &geometry, bool native)
            : native_rt(native)
        {
            std::vector<luisa::float4> t, b;
            std::vector<luisa::uint4> n;

            auto pack = [](V v, float w = 0.f) {
                return luisa::make_float4(v[0], v[1], v[2], w);
            };

            t.reserve(geometry.triangles.size() * (native_rt ? 2 : 5));

            for (const auto &triangle : geometry.triangles)
            {
                if (!native_rt)
                {
                    t.push_back(pack(triangle.a));
                    t.push_back(pack(sub(triangle.b, triangle.a)));
                    t.push_back(pack(sub(triangle.c, triangle.a)));
                }
                t.push_back(pack(triangle.color));
                t.push_back(pack(triangle.emission));
            }

            if (!native_rt)
            {
                for (const auto &node : geometry.nodes)
                {
                    b.push_back(pack(node.lo));
                    b.push_back(pack(node.hi));
                    n.push_back(luisa::make_uint4(node.escape, node.first, node.count, 0u));
                }
            }

            node_count = static_cast<uint32_t>(n.size());
            light_count = static_cast<uint32_t>(geometry.lights.size());

            auto light_ids = geometry.lights;
            if (light_ids.empty()) light_ids.push_back(0);

            triangles = gpu.create_buffer<luisa::float4>(t.size());
            lights = gpu.create_buffer<uint32_t>(light_ids.size());

            bytes = t.size() * sizeof(t[0]) + b.size() * sizeof(b[0]) +
                n.size() * sizeof(n[0]) + light_ids.size() * sizeof(uint32_t);

            stream << triangles.copy_from(t.data()) << lights.copy_from(light_ids.data());

            if (native_rt)
            {
                // Preserve BVH-sorted primitive IDs: the native primitive ID
                // indexes exactly the same material and emitter buffers.
                std::vector<luisa::float3> v;
                std::vector<lcompute::Triangle> ix;
                v.reserve(geometry.triangles.size() * 3);
                ix.reserve(geometry.triangles.size());

                auto vertex = [](V p) { return luisa::make_float3(p[0], p[1], p[2]); };

                for (const auto &triangle : geometry.triangles)
                {
                    const uint32_t first = static_cast<uint32_t>(v.size());
                    v.push_back(vertex(triangle.a));
                    v.push_back(vertex(triangle.b));
                    v.push_back(vertex(triangle.c));
                    ix.push_back({first, first + 1u, first + 2u});
                }

                vertices = gpu.create_buffer<luisa::float3>(v.size());
                indices = gpu.create_buffer<lcompute::Triangle>(ix.size());
                bytes += v.size() * sizeof(v[0]) + ix.size() * sizeof(ix[0]);

                stream << vertices.copy_from(v.data()) << indices.copy_from(ix.data())
                    << lcompute::synchronize();

                mesh = gpu.create_mesh(vertices, indices);
                accel = gpu.create_accel();
                accel.emplace_back(mesh);
                stream << mesh.build() << accel.build() << lcompute::synchronize();
            }
            else
            {
                bounds = gpu.create_buffer<luisa::float4>(b.size());
                nodes = gpu.create_buffer<luisa::uint4>(n.size());
                stream << bounds.copy_from(b.data()) << nodes.copy_from(n.data())
                    << lcompute::synchronize();
            }
        }
    };

    // Shared full-path sample in primary sample space. The caller owns the RNG seed.
    // The reference and experiment use the same transport, but never share history.
    static lcompute::Float3 sample_path(
        const GpuScene &scene, lcompute::UInt2 xy, lcompute::UInt2 size,
        lcompute::Float3 camera, lcompute::Float3 forward, lcompute::Float3 right,
        lcompute::Float3 up, lcompute::Float tan_fov, lcompute::UInt initial_state,
        lcompute::UInt max_depth, lcompute::Float environment)
    {
        using namespace lcompute;

        auto &tris = scene.triangles;
        auto &boxes = scene.bounds;
        auto &nodes = scene.nodes;
        auto &lights = scene.lights;
        const uint32_t nn = scene.node_count, nl = scene.light_count;

        auto read_geometry = [&](UInt id) -> std::tuple<Float3, Float3, Float3> {
            if (scene.native_rt)
            {
                Float3 a = scene.vertices->read(id * 3u);
                Float3 b = scene.vertices->read(id * 3u + 1u);
                Float3 c = scene.vertices->read(id * 3u + 2u);
                return {a, b - a, c - a};
            }

            return {tris->read(id * 5u).xyz(), tris->read(id * 5u + 1u).xyz(),
                tris->read(id * 5u + 2u).xyz()};
        };

        auto read_color = [&](UInt id) -> Float3 {
            if (scene.native_rt) return tris->read(id * 2u).xyz();
            return tris->read(id * 5u + 3u).xyz();
        };

        auto read_emission = [&](UInt id) -> Float3 {
            if (scene.native_rt) return tris->read(id * 2u + 1u).xyz();
            return tris->read(id * 5u + 4u).xyz();
        };

        UInt state = initial_state;
        auto rng = [&]() {
            state = state * 747796405u + 2891336453u;
            UInt word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
            word = (word >> 22u) ^ word;

            return cast<float>(word >> 8u) * (1.f / 16777216.f);
        };

        auto trace = [&](Float3 origin, Float3 direction, Float far_t, bool any_hit = false) {
            Float best = far_t;
            UInt hit = 0xffffffffu;

            if (scene.native_rt)
            {
                auto ray = make_ray(origin, direction, 0.f, far_t);

                if (any_hit)
                {
                    if_(scene.accel->intersect_any(ray, {}), [&] { hit = 0u; });
                }
                else
                {
                    auto result = scene.accel->intersect(ray, {});
                    if_(!result->miss(), [&] {
                        hit = result.prim;
                        best = result.committed_ray_t;
                    });
                }

                return std::pair{best, hit};
            }

            // Precompute reciprocal direction once, rather than doing six
            // divisions per visited node. Parallel axes retain the exact test.
            Float3 reciprocal = make_float3(0.f);
            for (uint32_t a = 0; a < 3; ++a)
            {
                if_(abs(direction[a]) >= 1e-20f, [&] {
                    reciprocal[a] = 1.f / direction[a];
                });
            }

            UInt node = 0u;

            loop([&] {
                if_(node >= nn, [&] { break_(); });
                if (any_hit)
                    if_(hit != 0xffffffffu, [&] { break_(); });

                auto meta = nodes->read(node);
                auto lo = boxes->read(node * 2u).xyz();
                auto hi = boxes->read(node * 2u + 1u).xyz();

                Float near_t = 0.f;
                Float end_t = best;
                Bool valid = true;

                for (uint32_t a = 0; a < 3; ++a)
                {
                    if_(abs(direction[a]) < 1e-20f, [&] {
                        valid = valid & (origin[a] >= lo[a]) & (origin[a] <= hi[a]);
                    }).else_([&] {
                        Float a0 = (lo[a] - origin[a]) * reciprocal[a];
                        Float a1 = (hi[a] - origin[a]) * reciprocal[a];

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
                                });
                                if (any_hit)
                                    if_(hit != 0xffffffffu, [&] { break_(); });
                            });
                        }

                        node = meta.x;
                    });
                }).else_([&] {
                    node = meta.x;
                });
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
            auto [t, id] = trace(origin, dir, 1e30f);

            if_(id == 0xffffffffu, [&] {
                radiance += throughput * environment;
                break_();
            });

            auto [a, e1, e2] = read_geometry(id);
            auto color = read_color(id);
            auto emission = read_emission(id);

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
                auto [la, le1, le2] = read_geometry(light_id);
                auto le = read_emission(light_id);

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

        return radiance;
    }

    static auto reference_shader(lcompute::Device &gpu, const GpuScene &scene)
    {
        using namespace lcompute;

        return gpu.compile<2>([&](ImageFloat mean, Float3 camera, Float3 forward,
            Float3 right, Float3 up, Float tan_fov, UInt spp, UInt seed,
            UInt max_depth, Float environment) {

            const auto xy = dispatch_id().xy();
            const auto size = dispatch_size().xy();

            UInt state = xy.x + xy.y * size.x + 1u;
            state ^= (spp + 1u) * 0x9e3779b9u ^ seed;

            Float3 radiance = sample_path(scene, xy, size, camera, forward,
                right, up, tan_fov, state, max_depth, environment);

            if_(spp == 0u, [&] {
                mean.write(xy, make_float4(radiance, 1.f));
            }).else_([&] {
                auto old = mean.read(xy).xyz();
                mean.write(xy, make_float4(old + (radiance - old) / cast<float>(spp + 1u), 1.f));
            });
        });
    }

    static void display(lcompute::ImageFloat &output, lcompute::ImageFloat &source, lcompute::Float exposure)
    {
        using namespace lcompute;
        auto xy = dispatch_id().xy();
        Float3 rgb = max(source.read(xy).xyz() * exp2(exposure), make_float3(0.f));
        rgb = rgb / (1.f + rgb);

        output.write(xy, make_float4(pow(rgb, make_float3(1.f / 2.2f)), 1.f));
    }

    static void error(lcompute::ImageFloat &output, lcompute::ImageFloat &reference,
        lcompute::ImageFloat &candidate, lcompute::Float gain)
    {
        using namespace lcompute;
        auto xy = dispatch_id().xy();
        auto d = abs(reference.read(xy).xyz() - candidate.read(xy).xyz());
        Float e = clamp(max(d.x, max(d.y, d.z)) * gain, 0.f, 1.f);

        output.write(xy, make_float4(e, e * e, 0.f, 1.f));
    }
}
