#pragma once

#include "sources/surface_probes.h"
#include "sources/packet_trace.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

namespace research
{
    // Same immutable ray batch for all backends. Generation, readbacks and
    // comparison are outside the timed interval. No shading or presentation.
    static void benchmark_queries(lcompute::Device &gpu, lcompute::Stream &stream,
        SoftwareScene &scene, luisa::uint2 size, luisa::float3 camera,
        luisa::float3 forward, luisa::float3 right, luisa::float3 up, float fov,
        uint32_t repeats, uint32_t count, uint32_t kind_filter)
    {
        using namespace lcompute;
        auto origins = gpu.create_buffer<luisa::float4>(count);
        auto directions = gpu.create_buffer<luisa::float4>(count);
        auto result = gpu.create_buffer<luisa::uint4>(count);
        std::vector<luisa::uint4> baseline(count), readback(count);
        std::vector<luisa::float4> input_origins(count);
        auto generate = gpu.compile<1>([&](UInt kind, Float3 eye, Float3 f, Float3 r, Float3 u, Float angle) {
            UInt i = dispatch_id().x;
            UInt pixel = i % (size.x * size.y), sample = (i / (size.x * size.y)) & 63u;
            UInt seed = sample_hash(i ^ 0x85ebca6bu);
            auto rng = [&](UInt dim) { return sample_dimension(scene.directions, sample, dim, seed); };
            Float sx = (2.f * (cast<float>(pixel % size.x) + rng(0u)) - float(size.x)) / float(size.y);
            Float sy = 1.f - 2.f * (cast<float>(pixel / size.x) + rng(1u)) / float(size.y);
            Float3 o = eye, d = normalize(f + angle * (sx * r + sy * u));
            Float limit = 1e30f;
            Bool valid = true;
            if_(kind != 0u, [&] {
                UInt p = 0u, s = 0u, b = 0u, q = 0u;
                auto [t, id] = trace_software(scene, o, d, limit, false, Bool(false),
                    p, s, b, q, SoftwareScene::invalid, nullptr, 0u, Bool(false), false, false, true);
                valid = id != SoftwareScene::invalid;
                if_(valid, [&] {
                    Float3 p = o + d * t, n = scene.normals->read(id).xyz();
                    if_(dot(n, d) > 0.f, [&] { n = -n; });
                    o = offset_ray(p, n);
                    if_(kind == 1u, [&] {
                        d = sample_cosine(n, rng(2u), rng(3u));
                    }).else_([&] {
                        if (scene.light_count)
                        {
                            auto [light, pdf] = select_light(scene, p, rng(2u), rng(3u), Bool(true));
                            auto tri = scene.triangle(light);
                            Float a = sqrt(rng(4u)), b = rng(5u);
                            Float3 target = tri.a + (tri.b - tri.a) * (a * (1.f - b)) + (tri.c - tri.a) * (a * b);
                            d = target - o;
                            Float distance = length(d);
                            Float eps = max(1e-5f, 1e-7f * max(abs(p.x), max(abs(p.y), abs(p.z))));
                            valid = (dot(n, d) > 0.f) & (distance > 2.f * eps) & (pdf > 0.f);
                            limit = max(1.f - eps / max(distance, 1e-12f), 0.f);
                        }
                        else valid = false;
                    });
                });
            });
            origins->write(i, make_float4(o, select(0.f, 1.f, valid)));
            directions->write(i, make_float4(d, limit));
        });

        const char *names[] = {"primary", "diffuse", "shadow"};
        const char *backends[] = {"bvh4", "bvh8", "voxel4", "voxel8", "instance", "packet4"};
        std::printf("[ray-bench] %u rays/batch | packed=%u | voxel=%u | distance-skip=%u\n",
            count, unsigned(scene.packed_vertices), unsigned(scene.voxel_ready), unsigned(scene.distance_skip));
        if (scene.instance_bvh.ready)
            std::printf("[ray-bench] shared BLAS=%u instances=%u extra=%.2f MiB\n",
                scene.instance_bvh.mesh_count, scene.instance_bvh.instance_count,
                scene.instance_bvh.bytes / 1048576.0);
        for (uint32_t kind = 0u; kind < 3u; ++kind)
        {
            if (kind_filter < 3u && kind != kind_filter) continue;
            stream << generate(kind, camera, forward, right, up, fov).dispatch(count)
                << origins.copy_to(input_origins.data()) << synchronize();
            uint32_t valid_count = 0u;
            for (const auto &o : input_origins) if (o.w > .5f) ++valid_count;
            if (!valid_count) { std::printf("[ray-bench] %s: no valid rays\n", names[kind]); continue; }
            for (uint32_t backend = 0u; backend < 6u; ++backend)
            {
                bool instance = backend == 4u, packet = backend == 5u;
                bool shadow = kind == 2u, compact = backend < 4u && (backend & 1u) != 0u,
                    voxel = backend >= 2u && backend < 4u;
                uint32_t dispatch_count = packet ? (count + 3u) / 4u : count;
                if (voxel && !scene.voxel_ready) continue;
                if (instance && !scene.instance_bvh.ready) continue;
                auto query = gpu.compile<1>([&](Bool profile) {
                    UInt i = dispatch_id().x;
                    if (packet)
                    {
                        std::array<Float3, 4> o{make_float3(0.f), make_float3(0.f), make_float3(0.f), make_float3(0.f)};
                        std::array<Float3, 4> d{make_float3(0.f, 0.f, 1.f), make_float3(0.f, 0.f, 1.f),
                            make_float3(0.f, 0.f, 1.f), make_float3(0.f, 0.f, 1.f)};
                        Float4 limit = make_float4(0.f);
                        UInt active = 0u;
                        for (uint32_t lane = 0u; lane < 4u; ++lane)
                        {
                            UInt index = i * 4u + lane;
                            if_(index < count, [&] {
                                auto ray_o = origins->read(index), ray_d = directions->read(index);
                                if_(ray_o.w > .5f, [&] {
                                    o[lane] = ray_o.xyz(); d[lane] = ray_d.xyz();
                                    limit[lane] = ray_d.w; active |= 1u << lane;
                                });
                            });
                        }
                        UInt4 boxes = make_uint4(0u), triangles = make_uint4(0u);
                        auto [t, hit] = trace_packet4(scene, o, d, limit, active, shadow, profile, boxes, triangles);
                        for (uint32_t lane = 0u; lane < 4u; ++lane)
                            if_(i * 4u + lane < count, [&] {
                                result->write(i * 4u + lane, make_uint4(hit[lane],
                                    as<uint32_t>(t[lane]), boxes[lane], triangles[lane]));
                            });
                        return;
                    }
                    auto o = origins->read(i), d = directions->read(i);
                    UInt hit = SoftwareScene::invalid, boxes = 0u, triangles = 0u, paths = 0u, shadows = 0u;
                    Float t = d.w;
                    if_(o.w > .5f, [&] {
                        auto [distance, id] = trace_software(scene, o.xyz(), d.xyz(), d.w,
                            shadow, profile, paths, shadows, boxes, triangles,
                            SoftwareScene::invalid, nullptr, 0u, Bool(false), compact, voxel, !instance);
                        hit = id; t = distance;
                    });
                    result->write(i, make_uint4(hit, as<uint32_t>(t), boxes, triangles));
                });
                stream << query(false).dispatch(dispatch_count) << synchronize();
                std::vector<double> times;
                times.reserve(repeats);
                for (uint32_t k = 0u; k < repeats; ++k)
                {
                    auto start = std::chrono::steady_clock::now();
                    stream << query(false).dispatch(dispatch_count) << synchronize();
                    times.push_back(std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - start).count());
                }
                // Independent instrumented pass. Preserve timed results for
                // correctness comparison, rather than comparing counters.
                stream << result.copy_to(readback.data()) << synchronize();
                if (backend == 0u) baseline = readback;
                uint64_t mismatch = 0u, id_difference = 0u;
                for (uint32_t i = 0u; i < count; ++i)
                {
                    bool a = baseline[i].x != SoftwareScene::invalid;
                    bool b = readback[i].x != SoftwareScene::invalid;
                    if (a != b) { ++mismatch; continue; }
                    if (a && b && !shadow)
                    {
                        float x, y;
                        std::memcpy(&x, &baseline[i].y, sizeof(float));
                        std::memcpy(&y, &readback[i].y, sizeof(float));
                        if (!std::isfinite(x) || !std::isfinite(y) ||
                            std::abs(x - y) > std::max(1e-5f, std::abs(x) * 1e-5f)) ++mismatch;
                        if (baseline[i].x != readback[i].x) ++id_difference;
                    }
                }
                stream << query(true).dispatch(dispatch_count) << result.copy_to(readback.data()) << synchronize();
                uint64_t boxes = 0u, triangles = 0u;
                for (const auto &v : readback) { boxes += v.z; triangles += v.w; }
                double total = 0.;
                for (double t : times) total += t;
                std::sort(times.begin(), times.end());
                double mean = total / times.size();
                std::printf("[ray-bench] %-7s %-7s mean=%.3f ms p95=%.3f ms queries=%u throughput=%.2f Mrays/s boxes=%llu tris=%llu mismatches=%llu id-differences=%llu\n",
                    names[kind], backends[backend], mean, times[(times.size() * 95u + 99u) / 100u - 1u],
                    valid_count, valid_count / (1000. * mean), (unsigned long long)boxes, (unsigned long long)triangles,
                    (unsigned long long)mismatch, (unsigned long long)id_difference);
                std::fflush(stdout);
            }
        }
    }
}
