#pragma once

#include "sources/research_scene.h"
#include "sources/sampling.h"
#include "sources/bsdf.h"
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
        lcompute::Buffer<luisa::float4> lights;
        lcompute::Buffer<luisa::float3> vertices;
        lcompute::Buffer<lcompute::Triangle> indices;
        lcompute::Mesh mesh;
        lcompute::Accel accel;
        bool native_rt = false;
        bool unified_transport = true;
        bool geometric_shifts = false;
        uint32_t node_count{}, light_count{};
        size_t bytes{};

        GpuScene(lcompute::Device &gpu, lcompute::Stream &stream,
            const Geometry &geometry, bool native, bool unified, bool geometric)
            : native_rt(native), unified_transport(unified), geometric_shifts(geometric)
        {
            std::vector<luisa::float4> t, b;
            std::vector<luisa::uint4> n;

            auto pack = [](V v, float w = 0.f) {
                return luisa::make_float4(v[0], v[1], v[2], w);
            };

            std::vector<double> weights;
            weights.reserve(geometry.lights.size());

            for (uint32_t id : geometry.lights)
            {
                const auto &triangle = geometry.triangles[id];
                auto normal = cross(sub(triangle.b, triangle.a), sub(triangle.c, triangle.a));
                double area = .5 * std::sqrt(double(dot(normal, normal)));
                double energy = dot(triangle.emission, {.2126f, .7152f, .0722f});
                weights.push_back(area * energy);
            }

            auto alias = light_alias(weights);
            std::vector<luisa::float4> light_data;
            light_data.reserve(std::max<size_t>(1, alias.size()));

            for (size_t i = 0; i < alias.size(); ++i)
            {
                const auto &entry = alias[i];
                light_data.push_back(luisa::make_float4(
                    float(geometry.lights[i]), float(geometry.lights[entry.alias]),
                    entry.threshold, entry.probability));
            }

            if (light_data.empty()) light_data.push_back(luisa::make_float4(0.f));

            t.reserve(geometry.triangles.size() * (native_rt ? 2 : 5));
            size_t emitter = 0;

            for (const auto &triangle : geometry.triangles)
            {
                if (!native_rt)
                {
                    t.push_back(pack(triangle.a));
                    t.push_back(pack(sub(triangle.b, triangle.a)));
                    t.push_back(pack(sub(triangle.c, triangle.a)));
                }
                // Two 12-bit UNORM parameters in a numeric FP32 payload;
                // every packed integer is exactly representable.
                uint32_t metal = uint32_t(triangle.metallic * 4095.f + .5f);
                uint32_t rough = uint32_t(triangle.roughness * 4095.f + .5f);
                t.push_back(pack(triangle.color, float(metal | (rough << 12u))));
                const size_t id = size_t(&triangle - geometry.triangles.data());
                float probability = 0.f;
                if (emitter < geometry.lights.size() && geometry.lights[emitter] == id)
                    probability = alias[emitter++].probability;
                t.push_back(pack(triangle.emission, probability));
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

            triangles = gpu.create_buffer<luisa::float4>(t.size());
            lights = gpu.create_buffer<luisa::float4>(light_data.size());

            bytes = t.size() * sizeof(t[0]) + b.size() * sizeof(b[0]) +
                n.size() * sizeof(n[0]) + light_data.size() * sizeof(light_data[0]);

            stream << triangles.copy_from(t.data()) << lights.copy_from(light_data.data());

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

    namespace transport
    {
        using namespace lcompute;

        static std::tuple<Float3, Float3, Float3> read_geometry(const GpuScene &scene, UInt id)
        {
            auto &tris = scene.triangles;
            if (scene.native_rt)
            {
                Float3 a = scene.vertices->read(id * 3u);
                Float3 b = scene.vertices->read(id * 3u + 1u);
                Float3 c = scene.vertices->read(id * 3u + 2u);
                return {a, b - a, c - a};
            }

            return {tris->read(id * 5u).xyz(), tris->read(id * 5u + 1u).xyz(),
                tris->read(id * 5u + 2u).xyz()};
        }

        static Float3 read_color(const GpuScene &scene, UInt id)
        {
            auto &tris = scene.triangles;
            if (scene.native_rt) return tris->read(id * 2u).xyz();
            return tris->read(id * 5u + 3u).xyz();
        }

        static bsdf::Material read_material(const GpuScene &scene, UInt id)
        {
            if (scene.native_rt) return bsdf::material(scene.triangles->read(id * 2u));
            return bsdf::material(scene.triangles->read(id * 5u + 3u));
        }

        static Float4 read_light(const GpuScene &scene, UInt id)
        {
            auto &tris = scene.triangles;
            if (scene.native_rt) return tris->read(id * 2u + 1u);
            return tris->read(id * 5u + 4u);
        }

        static std::pair<Float, UInt> trace(const GpuScene &scene, Float3 origin,
            Float3 direction, Float far_t, bool any_hit = false)
        {
            auto &tris = scene.triangles;
            auto &boxes = scene.bounds;
            auto &nodes = scene.nodes;
            const uint32_t nn = scene.node_count;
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
        }

        static UInt sample_light(const GpuScene &scene, Float column, Float coin)
        {
            auto entry = scene.lights->read(min(cast<uint32_t>(column * float(scene.light_count)),
                scene.light_count - 1u));
            return cast<uint32_t>(select(entry.y, entry.x, coin < entry.z));
        }

        static Float power(Float a, Float b)
        {
            return a * a / max(a * a + b * b, 1e-30f);
        }

        static Float epsilon(Float3 p)
        {
            return max(1e-5f, 1e-7f * max(abs(p.x), max(abs(p.y), abs(p.z))));
        }

        // Direct-light contribution in the global emitter-area sampling domain.
        // Includes the same NEE MIS weight used by the independent path tracer.
        static Float3 direct(const GpuScene &scene, Float3 point, Float3 normal,
            Float3 color, UInt light_id, Float2 uv, Bool competing_bsdf, bool visibility = true)
        {
            auto [la, e1, e2] = read_geometry(scene, light_id);
            auto light = read_light(scene, light_id);
            Float a = sqrt(uv.x);
            Float3 lp = la + e1 * (a * (1.f - uv.y)) + e2 * (a * uv.y);
            Float3 delta = lp - point;
            Float dist2 = dot(delta, delta);
            Float dist = sqrt(dist2);
            Float3 direction = delta / max(dist, 1e-12f);
            Float cos_s = max(0.f, dot(normal, direction));
            Float cos_l = abs(dot(normalize(cross(e1, e2)), -direction));
            Float area = .5f * length(cross(e1, e2));
            Float eps = epsilon(point);
            Float3 contribution = make_float3(0.f);

            if_((cos_s > 0.f) & (cos_l > 1e-8f) & (dist > 2.f * eps), [&] {
                Float pdf = light.w * dist2 / max(area * cos_l, 1e-30f);
                Float bsdf = cos_s * .31830988618f;
                Float mis = select(1.f, power(pdf, bsdf), competing_bsdf);
                contribution = color * light.xyz() * (bsdf * mis / max(pdf, 1e-30f));

                if (visibility)
                {
                    Float3 origin = point + normal * eps;
                    Float3 shadow_delta = lp - origin;
                    Float shadow_dist = length(shadow_delta);
                    auto [t, blocker] = trace(scene, origin, shadow_delta / max(shadow_dist, 1e-12f),
                        max(shadow_dist - eps, 0.f), true);

                    if_(blocker != 0xffffffffu, [&] {
                        contribution = make_float3(0.f);
                    });
                }
            });

            return contribution;
        }
    }

    struct PrimarySurface {
        lcompute::Float3 position = lcompute::make_float3(0.f);
        lcompute::UInt id = 0xffffffffu;
    };

    // Optional diffuse path suffix, independent of the first receiver's
    // albedo and incoming-direction MIS at the second vertex.
    struct PathSuffix {
        lcompute::Float3 position = lcompute::make_float3(0.f);
        lcompute::UInt id = 0xffffffffu;
        lcompute::Float3 radiance = lcompute::make_float3(0.f);
    };

    // Shared full-path sample in primary sample space. The caller owns the RNG seed.
    // The reference and experiment use the same transport, but never share history.
    static lcompute::Float3 sample_path(
        const GpuScene &scene, lcompute::UInt2 xy, lcompute::UInt2 size,
        lcompute::Float3 camera, lcompute::Float3 forward, lcompute::Float3 right,
        lcompute::Float3 up, lcompute::Float tan_fov, lcompute::UInt initial_state,
        lcompute::UInt max_depth, lcompute::Float environment, PrimarySurface *primary = nullptr,
        PathSuffix *suffix = nullptr)
    {
        using namespace lcompute;

        using namespace transport;
        const uint32_t nl = scene.light_count;

        UInt state = initial_state;
        auto rng = [&]() {
            state = state * 747796405u + 2891336453u;
            UInt word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
            word = (word >> 22u) ^ word;

            return cast<float>(word >> 8u) * (1.f / 16777216.f);
        };

        Float jitter_x = rng(), jitter_y = rng();
        Float sx = (2.f * (cast<float>(xy.x) + jitter_x) / cast<float>(size.x) - 1.f) *
            cast<float>(size.x) / cast<float>(size.y);
        Float sy = 1.f - 2.f * (cast<float>(xy.y) + jitter_y) / cast<float>(size.y);

        Float3 origin = camera;
        Float3 dir = normalize(forward + tan_fov * (sx * right + sy * up));
        Float3 throughput = make_float3(1.f);
        Float3 radiance = make_float3(0.f);
        Float3 first_emission = make_float3(0.f);
        Float3 first_color = make_float3(1.f);
        Float3 second_emission = make_float3(0.f);

        Float3 previous_point = camera;
        Float previous_pdf = 0.f;

        for (auto bounce : dynamic_range(max_depth))
        {
            auto [t, id] = trace(scene, origin, dir, 1e30f);

            if_(id == 0xffffffffu, [&] {
                radiance += throughput * environment;
                break_();
            });

            auto [a, e1, e2] = read_geometry(scene, id);
            auto color = read_color(scene, id);
            auto light = read_light(scene, id);
            auto emission = light.xyz();

            Float3 point = origin + dir * t;
            if (primary)
                if_(bounce == 0u, [&] {
                    primary->position = point;
                    primary->id = id;
                });
            Float3 n = normalize(cross(e1, e2));

            if_(dot(n, dir) > 0.f, [&] { n = -n; });

            Float eps = epsilon(point);
            Float weight = 1.f;

            // MIS on light hits.
            if (nl > 0)
            {
                if_((bounce > 0u) & (dot(emission, make_float3(1.f)) > 0.f), [&] {
                    auto delta = point - previous_point;
                    Float area = .5f * length(cross(e1, e2));
                    Float pdf = light.w * dot(delta, delta) /
                        max(area * abs(dot(n, dir)), 1e-30f);

                    weight = power(previous_pdf, pdf);
                });
            }

            if (suffix)
            {
                if_(bounce == 0u, [&] {
                    first_emission = emission;
                    first_color = color;
                }).else_([&] {
                    if_(bounce == 1u, [&] {
                        suffix->position = point;
                        suffix->id = id;
                        second_emission = emission * weight;
                    }).else_([&] {
                        radiance += throughput * emission * weight;
                    });
                });
            }
            else
                radiance += throughput * emission * weight;
            if_(max(color.x, max(color.y, color.z)) <= 0.f, [&] { break_(); });

            // The hybrid experiment supplies its own first-bounce NEE.
            // Keep the remaining path estimator and all MIS terms unchanged.
            if (nl > 0)
            {
                auto nee = [&] {
                    Float column = rng(), coin = rng();
                    UInt light_id = sample_light(scene, column, coin);
                    Float u = rng(), v = rng();
                    radiance += throughput * direct(scene, point, n, color, light_id,
                        make_float2(u, v), bounce + 1u < max_depth);
                };

                if (primary)
                    if_(bounce != 0u, nee);
                else
                    nee();
            }

            if_(bounce + 1u >= max_depth, [&] { break_(); });

            if (suffix)
                if_(bounce != 0u, [&] { throughput *= color; });
            else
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

        if (suffix)
        {
            suffix->radiance = radiance;
            return first_emission + first_color * (second_emission + radiance);
        }

        return radiance;
    }

    // Random-access dimensions keep the light endpoint invariant when the
    // preceding path changes. The same seed reconnects NEE at every depth,
    // with an exact primary-space replay fallback if the event changes.
    static lcompute::Float path_random(lcompute::UInt seed, lcompute::UInt dimension)
    {
        using namespace lcompute;
        UInt x = seed + (dimension + 1u) * 0x9e3779b9u;
        x ^= x >> 16u;
        x *= 0x7feb352du;
        x ^= x >> 15u;
        x *= 0x846ca68bu;
        x ^= x >> 16u;
        return cast<float>(x >> 8u) * (1.f / 16777216.f);
    }

    static PrimarySurface camera_surface(const GpuScene &scene,
        lcompute::UInt2 xy, lcompute::UInt2 size, lcompute::Float3 camera,
        lcompute::Float3 forward, lcompute::Float3 right, lcompute::Float3 up,
        lcompute::Float tan_fov, lcompute::UInt jitter_seed)
    {
        using namespace lcompute;
        Float jx = path_random(jitter_seed, 0u), jy = path_random(jitter_seed, 1u);
        Float sx = (2.f * (cast<float>(xy.x) + jx) - cast<float>(size.x)) / cast<float>(size.y);
        Float sy = 1.f - 2.f * (cast<float>(xy.y) + jy) / cast<float>(size.y);
        Float3 direction = normalize(forward + tan_fov * (sx * right + sy * up));
        auto [t, id] = transport::trace(scene, camera, direction, 1e30f);
        PrimarySurface result;
        result.id = id;
        if_(id != 0xffffffffu, [&] { result.position = camera + direction * t; });
        return result;
    }

    // The reference sums the path contributions. For the unified experiment,
    // a local RIS selects one terminal event from ALL contributions evaluated
    // along the same continuation. This removes stochastic early termination
    // on occluded NEE samples while keeping a replayable single-event record.
    struct PathEvent {
        lcompute::UInt depth = 0u;
        lcompute::UInt kind = 0u; // 0: null, 1: environment, 2: emission, 3: NEE
        lcompute::Float3 position = lcompute::make_float3(0.f);
        lcompute::UInt primitive = 0xffffffffu;
    };

    // The chosen scattering depth and its two continuous primary dimensions
    // are explicit, so a connection can invert them without mutating the seed.
    struct PathShift {
        lcompute::UInt depth = 0xffffffffu;
        lcompute::Float2 uv = lcompute::make_float2(0.f);
        lcompute::Float3 position = lcompute::make_float3(0.f);
        lcompute::UInt primitive = 0xffffffffu;
        lcompute::Float density = 0.f;
    };

    static PathShift initial_shift(lcompute::UInt seed, lcompute::UInt auxiliary,
        lcompute::UInt max_depth)
    {
        using namespace lcompute;
        PathShift result;
        if_(max_depth > 1u, [&] {
            result.depth = min(cast<uint32_t>(path_random(seed, 0xfffffffeu) *
                cast<float>(max_depth - 1u)), max_depth - 2u);
        });
        result.uv = make_float2(path_random(auxiliary, 0u), path_random(auxiliary, 1u));
        return result;
    }

    static lcompute::Float3 sample_material_path(
        const GpuScene &scene, lcompute::UInt2 xy, lcompute::UInt2 size,
        lcompute::Float3 camera, lcompute::Float3 forward, lcompute::Float3 right,
        lcompute::Float3 up, lcompute::Float tan_fov, lcompute::UInt initial_state,
        lcompute::UInt max_depth, lcompute::Float environment,
        PathEvent *event = nullptr, const PrimarySurface *fixed_primary = nullptr,
        PathShift *shift = nullptr, const PathShift *source_shift = nullptr,
        bool stop_at_connection = false)
    {
        using namespace lcompute;
        using namespace transport;

        Float jx = path_random(initial_state, 0u), jy = path_random(initial_state, 1u);
        Float sx = (2.f * (cast<float>(xy.x) + jx) - cast<float>(size.x)) / cast<float>(size.y);
        Float sy = 1.f - 2.f * (cast<float>(xy.y) + jy) / cast<float>(size.y);
        Float3 origin = camera;
        Float3 direction = normalize(forward + tan_fov * (sx * right + sy * up));
        if (fixed_primary)
            if_(fixed_primary->id != 0xffffffffu, [&] {
                direction = normalize(fixed_primary->position - camera);
            });

        Float3 throughput = make_float3(1.f);
        Float3 radiance = make_float3(0.f);
        Float event_sum = 0.f;
        Float selected_target = 0.f;

        auto contribute = [&](Float3 value, UInt kind, UInt depth, Float3 position,
            UInt primitive, Float coin) {
            if (event)
            {
                Float target = dot(max(value, make_float3(0.f)),
                    make_float3(.2126f, .7152f, .0722f));
                Float total = event_sum + target;
                if_((target > 0.f) & (coin * total < target), [&] {
                    radiance = value;
                    selected_target = target;
                    event->kind = kind;
                    event->depth = depth;
                    event->position = position;
                    event->primitive = primitive;
                });
                event_sum = total;
            }
            else
                radiance += value;
        };

        Float3 previous_point = camera;
        Float previous_pdf = 0.f;
        Float shift_pdf = 0.f;
        if (shift)
        {
            shift->density = 0.f;
            shift->primitive = 0xffffffffu;
            shift->position = make_float3(0.f);
        }

        for (auto depth : dynamic_range(max_depth))
        {
            UInt dimension = 2u + depth * 9u;
            Float t = 0.f;
            UInt id = 0xffffffffu;

            auto intersect = [&] {
                auto [distance, primitive] = trace(scene, origin, direction, 1e30f);
                t = distance;
                id = primitive;
            };

            if (fixed_primary)
                if_(depth == 0u, [&] {
                    id = fixed_primary->id;
                    t = length(fixed_primary->position - camera);
                }).else_(intersect);
            else
                intersect();

            if_(id == 0xffffffffu, [&] {
                contribute(throughput * environment, 1u, depth, make_float3(0.f),
                    0xffffffffu, path_random(initial_state, dimension));
                break_();
            });

            Float3 point = origin + direction * t;
            if (fixed_primary)
                if_(depth == 0u, [&] { point = fixed_primary->position; });

            auto [a, e1, e2] = read_geometry(scene, id);
            Float3 n = normalize(cross(e1, e2));
            if_(dot(n, direction) > 0.f, [&] { n = -n; });
            Float3 wo = -direction;

            if (shift)
            {
                if_((shift->depth != 0xffffffffu) & (depth == shift->depth + 1u), [&] {
                    Float distance2 = t * t;
                    Float density = shift_pdf * abs(dot(n, direction)) / max(distance2, 1e-30f);
                    Float primary_radius = max(2.f * length(point - camera) * tan_fov /
                        cast<float>(size.y), 1e-4f);
                    Bool valid = (t > 4.f * epsilon(previous_point)) &
                        (density > 1e-20f) & (density * 16.f * primary_radius * primary_radius <= 1.f) &
                        (shift->uv.x > 1e-6f) & (shift->uv.x < 1.f - 1e-6f);

                    if (source_shift)
                    {
                        // Require the actual traced hit to be the requested
                        // endpoint. A blocked or numerically unstable shift has
                        // no support and must not enter the shifted proposal.
                        Float tolerance = max(8.f * epsilon(point), 2e-5f * t);
                        valid = valid & (id == source_shift->primitive) &
                            (length(point - source_shift->position) <= tolerance);
                    }

                    if_(valid, [&] {
                        shift->position = point;
                        shift->primitive = id;
                        shift->density = density;
                    });

                    if (stop_at_connection)
                        break_();
                    else if (source_shift)
                        if_(!valid, [&] { break_(); });
                });
            }

            auto material = read_material(scene, id);
            auto light = read_light(scene, id);

            Float emission_mis = 1.f;
            if_((depth > 0u) & (light.w > 0.f), [&] {
                Float3 delta = point - previous_point;
                Float area = .5f * length(cross(e1, e2));
                Float pdf = light.w * dot(delta, delta) / max(area * abs(dot(n, direction)), 1e-30f);
                emission_mis = power(previous_pdf, pdf);
            });

            Bool last = depth + 1u >= max_depth;
            Float3 light_position = make_float3(0.f);
            UInt light_primitive = 0xffffffffu;
            auto nee = [&]() {
                Float3 value = make_float3(0.f);
                if (scene.light_count)
                {
                    Float column = path_random(initial_state, dimension + 1u);
                    Float coin = path_random(initial_state, dimension + 2u);
                    UInt light_id = sample_light(scene, column, coin);
                    auto [la, le1, le2] = read_geometry(scene, light_id);
                    auto emitter = read_light(scene, light_id);
                    Float u = sqrt(path_random(initial_state, dimension + 3u));
                    Float v = path_random(initial_state, dimension + 4u);
                    Float3 lp = la + le1 * (u * (1.f - v)) + le2 * (u * v);
                    Float3 delta = lp - point;
                    Float dist2 = dot(delta, delta);
                    Float dist = sqrt(dist2);
                    Float3 wi = delta / max(dist, 1e-12f);
                    Float cos_l = abs(dot(normalize(cross(le1, le2)), -wi));
                    Float area = .5f * length(cross(le1, le2));
                    Float eps = epsilon(point);
                    auto e = bsdf::evaluate(material, n, wo, wi);
                    if_((e.pdf > 0.f) & (cos_l > 1e-8f) & (dist > 2.f * eps), [&] {
                        Float pdf = emitter.w * dist2 / max(area * cos_l, 1e-30f);
                        Float3 shadow_origin = point + n * eps;
                        Float3 shadow_delta = lp - shadow_origin;
                        Float shadow_distance = length(shadow_delta);
                        auto [st, blocker] = trace(scene, shadow_origin,
                            shadow_delta / max(shadow_distance, 1e-12f),
                            max(shadow_distance - eps, 0.f), true);
                        if_(blocker == 0xffffffffu, [&] {
                            value = emitter.xyz() * e.value *
                                (select(power(pdf, e.pdf), 1.f, last) / max(pdf, 1e-30f));
                        });
                    });
                    if (event)
                    {
                        light_position = lp;
                        light_primitive = light_id;
                    }
                }
                return value;
            };

            // The reverse shift needs only scattering and the connection
            // density. NEE and event selection cannot influence its prefix.
            if (!stop_at_connection)
            {
                contribute(throughput * light.xyz() * emission_mis, 2u, depth,
                    point, id, path_random(initial_state, dimension));

                if (scene.light_count)
                {
                    Float3 value = throughput * nee();
                    contribute(value, 3u, depth, light_position, light_primitive,
                        path_random(initial_state, dimension + 0x40000000u));
                }
            }

            if_(last, [&] { break_(); });

            Float choice = path_random(initial_state, dimension + 5u);
            Float u = path_random(initial_state, dimension + 6u);
            Float v = path_random(initial_state, dimension + 7u);

            if (shift)
            {
                if_(depth == shift->depth, [&] {
                    if (source_shift)
                    {
                        Float3 delta = source_shift->position - (point + n * epsilon(point));
                        Float distance = length(delta);
                        auto inverse = bsdf::invert(material, n, wo,
                            delta / max(distance, 1e-12f), choice);
                        if_(!inverse.valid | (distance <= 4.f * epsilon(point)), [&] { break_(); });
                        shift->uv = inverse.uv;
                    }
                    u = shift->uv.x;
                    v = shift->uv.y;
                });
            }

            auto sample = bsdf::sample(material, n, wo, choice, u, v);
            if (shift)
                if_(depth == shift->depth, [&] {
                    shift_pdf = bsdf::conditional_pdf(material, n, wo, sample.direction, choice);
                });
            if_(sample.pdf <= 0.f, [&] { break_(); });
            throughput *= sample.weight;
            if_(max(throughput.x, max(throughput.y, throughput.z)) <= 0.f, [&] { break_(); });

            // Both estimators use identical continuation roulette. A light
            // sample with zero visibility never terminates the continuation.
            if_(depth >= 3u, [&] {
                Float survival = clamp(max(throughput.x, max(throughput.y, throughput.z)), .05f, .95f);
                if_(path_random(initial_state, dimension + 8u) >= survival, [&] { break_(); });
                throughput /= survival;
            });

            direction = sample.direction;
            previous_pdf = sample.pdf;
            previous_point = point;
            origin = point + n * epsilon(point);
        }

        if (event)
            return radiance * (event_sum / max(selected_target, 1e-30f));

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

            Float3 radiance = make_float3(0.f);
            if (scene.unified_transport)
                radiance = sample_material_path(scene, xy, size, camera, forward,
                    right, up, tan_fov, state, max_depth, environment);
            else
                radiance = sample_path(scene, xy, size, camera, forward,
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
