#pragma once

#include "sources/software_trace.h"
#include "sources/packet_trace.h"
#include "sources/light_sampling.h"
#include "sources/emitter_sampling.h"
#include "sources/path_denoise.h"
#include <luisa/runtime/command_list.h>

namespace research
{
    // Bounded software wavefront candidate. Each live path owns a unique slot;
    // compact queues carry only slot indices, so no floating-point atomics are
    // needed for radiance. All scheduling is GPU-side except batch/bounce dispatch.
    class PathWavefront
    {
        static constexpr uint32_t capacity = 262144u;
        static constexpr uint32_t sort_bins = 512u;
        using F4 = luisa::float4;
        using U4 = luisa::uint4;
        using Image = lcompute::Image<float>;
        using UBuffer = lcompute::Buffer<uint32_t>;

        lcompute::Buffer<F4> origin, direction, throughput, radiance, previous;
        lcompute::Buffer<F4> shadow_origin, shadow_direction, shadow_value, environment_direction, environment_value;
        lcompute::Buffer<U4> stats;
        UBuffer queues[2], shadows, counts;
        UBuffer sorted, histogram, offsets, sort_entries;
        bool compact_mode, voxel_mode, fused_mode, dense_mode, packet_mode, persistent_mode;
        lcompute::Shader1D<UBuffer, uint32_t> histogram_shadows;

        using Generate = lcompute::Shader1D<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
            luisa::float3, luisa::float3, luisa::float3, luisa::float3, float, bool>;
        using Reset = lcompute::Shader1D<uint32_t, uint32_t>;
        using Shade = lcompute::Shader1D<UBuffer, UBuffer, uint32_t, uint32_t, uint32_t,
            uint32_t, uint32_t, uint32_t, float, bool, bool, bool, bool>;
        using Shadow = lcompute::Shader1D<UBuffer, bool, bool>;
        using Resolve = lcompute::Shader1D<Image, uint32_t, uint32_t, uint32_t, bool, lcompute::Buffer<U4>>;

        Generate generate;
        Reset reset;
        Shade shade;
        Shadow shadow;
        lcompute::Shader1D<UBuffer, bool> packet_shadow;
        Resolve resolve;
        lcompute::Shader1D<> clear_histogram, prefix;
        lcompute::Shader1D<UBuffer, uint32_t> histogram_paths, scatter_paths;

    public:
        PathWavefront(lcompute::Device &gpu, SoftwareScene &scene, bool compact, bool voxel, bool fused, bool dense, bool packet, bool persistent)
            : compact_mode(compact), voxel_mode(voxel), fused_mode(fused || dense), dense_mode(dense),
              packet_mode(packet && !fused && !dense && !compact && !voxel), persistent_mode(persistent && !dense)
        {
            using namespace lcompute;
            fused = fused || dense;
            auto f4 = [&] { return gpu.create_buffer<F4>(capacity); };
            auto u32 = [&] { return gpu.create_buffer<uint32_t>(capacity); };
            origin = f4(); direction = f4(); throughput = f4(); radiance = f4(); previous = f4();
            auto optional = [&] { return gpu.create_buffer<F4>(fused ? 1u : capacity); };
            shadow_origin = optional(); shadow_direction = optional(); shadow_value = optional();
            environment_direction = optional(); environment_value = optional();
            stats = gpu.create_buffer<U4>(capacity);
            queues[0] = gpu.create_buffer<uint32_t>(dense ? 1u : capacity);
            queues[1] = gpu.create_buffer<uint32_t>(dense ? 1u : capacity);
            shadows = gpu.create_buffer<uint32_t>(fused ? 1u : capacity);
            counts = gpu.create_buffer<uint32_t>(4u);
            sorted = gpu.create_buffer<uint32_t>(dense ? 1u : capacity);
            sort_entries = gpu.create_buffer<uint32_t>(dense ? 1u : capacity);
            histogram = gpu.create_buffer<uint32_t>(sort_bins);
            offsets = gpu.create_buffer<uint32_t>(sort_bins);

            auto &directions = scene.directions;
            auto &normals = scene.normals;
            auto &materials = scene.materials;
        auto &material_ids = scene.material_ids;
            const uint32_t nl = scene.light_count;

            generate = gpu.compile<1>([&](UInt base, UInt width, UInt height, UInt spp, UInt seed,
                Float3 camera, Float3 forward, Float3 right, Float3 up, Float tan_fov, Bool profile) {
                UInt slot = dispatch_id().x;
                UInt pixel = base + slot / spp;
                UInt sample = slot % spp;
                UInt pixel_seed = sample_hash(pixel) ^ seed;
                Float jx = sample_dimension(directions, sample, 0u, pixel_seed);
                Float jy = sample_dimension(directions, sample, 1u, pixel_seed);
                Float sx = (2.f * (cast<float>(pixel % width) + jx) / cast<float>(width) - 1.f) *
                    cast<float>(width) / cast<float>(height);
                Float sy = 1.f - 2.f * (cast<float>(pixel / width) + jy) / cast<float>(height);
                Float3 d = normalize(forward + tan_fov * (sx * right + sy * up));
                origin->write(slot, make_float4(camera, 0.f));
                direction->write(slot, make_float4(d, 0.f));
                throughput->write(slot, make_float4(1.f));
                radiance->write(slot, make_float4(0.f));
                previous->write(slot, make_float4(camera, 0.f));
                if (!dense) queues[0]->write(slot, slot);
                if_(profile, [&] { stats->write(slot, make_uint4(0u)); });
            });

            reset = gpu.compile<1>([&](UInt slot, UInt count) {
                counts->write(slot, count);
                counts->write(2u, 0u);
                counts->write(3u, 0u);
            });

            shade = gpu.compile<1>([&](BufferUInt active, BufferUInt next, UInt active_count,
                UInt base, UInt spp, UInt seed, UInt bounce, UInt max_depth, Float environment, Bool profile, Bool hierarchical, Bool solid, Bool env_nee) {
                auto process = [&](UInt index) {
                Bool live = false;
                if (dense) live = throughput->read(index).w > 0.f;
                else live = index < counts->read(active_count);
                if_(live, [&] {
                    UInt slot = index;
                    if (!dense) slot = active.read(index);
                    UInt pixel = base + slot / spp;
                    UInt sample = slot % spp;
                    UInt pixel_seed = sample_hash(pixel) ^ seed;
                    UInt dim = 2u + bounce * 9u;
                    auto rng = [&](UInt d) { return sample_dimension(directions, sample, d, pixel_seed); };
                    auto power = [](Float a, Float b) { return a * a / max(a * a + b * b, 1e-30f); };
                    Float3 o = origin->read(slot).xyz();
                    Float3 d = direction->read(slot).xyz();
                    Float3 beta = throughput->read(slot).xyz();
                    if (dense) throughput->write(slot, make_float4(0.f));
                    Float3 L = radiance->read(slot).xyz();
                    auto prev = previous->read(slot);
                    Bool pending = false;
                    if (!fused)
                        if_(env_nee, [&] {
                            shadow_direction->write(slot, make_float4(0.f, 0.f, 0.f, -1.f));
                            environment_direction->write(slot, make_float4(0.f));
                        });
                    UInt4 counter = make_uint4(0u);
                    if_(profile, [&] { counter = stats->read(slot); });
                    UInt path_count = counter.x, shadow_count = counter.y;
                    UInt boxes = counter.z, triangles = counter.w;
                    auto [t, id] = trace_software(scene, o, d, 1e30f, false, profile,
                        path_count, shadow_count, boxes, triangles, SoftwareScene::invalid,
                        nullptr, 0u, Bool(false), compact, voxel);
                    if_(id == SoftwareScene::invalid, [&] {
                        Float mis = 1.f;
                        if_(env_nee & (bounce > 0u), [&] { mis = .5f; });
                        L += beta * environment * mis;
                    }).else_([&] {
                        auto na = normals->read(id);
                        UInt material = material_ids->read(id) * 2u;
                        auto color = materials->read(material).xyz();
                        auto emission = materials->read(material + 1u).xyz();
                        Float3 point = o + d * t, n = na.xyz();
                        if_(dot(n, d) > 0.f, [&] { n = -n; });
                        Float eps = max(1e-5f, 1e-7f * max(abs(point.x), max(abs(point.y), abs(point.z))));
                        Float weight = 1.f;
                        if (nl > 0)
                        {
                            if_((bounce > 0u) & (dot(emission, make_float3(1.f)) > 0.f), [&] {
                                Float pdf = light_selection_pdf(scene, id, prev.xyz(), hierarchical) *
                                    emitter_pdf(scene, id, prev.xyz(), point, solid);
                                weight = power(prev.w, pdf);
                            });
                        }
                        L += beta * emission * weight;
                        if_(max(color.x, max(color.y, color.z)) > 0.f, [&] {
                            if (nl > 0)
                            {
                                auto [light, selection_pdf] = select_light(scene, point,
                                    rng(dim), rng(dim + 1u), hierarchical);
                                auto le = materials->read(material_ids->read(light) * 2u + 1u).xyz();
                                auto normal_area = normals->read(light);
                                auto [lp, directional_pdf] = sample_emitter(scene, light, point,
                                    rng(dim + 2u), rng(dim + 3u), solid);
                                auto delta = lp - point;
                                Float dist2 = dot(delta, delta), dist = sqrt(dist2);
                                auto ldir = delta / max(dist, 1e-12f);
                                Float cs = max(dot(n, ldir), 0.f);
                                Float cl = abs(dot(normal_area.xyz(), -ldir));
                                if_((cs > 0.f) & (cl > 1e-8f) & (dist > 2.f * eps), [&] {
                                    Float pdf = selection_pdf * directional_pdf;
                                    Float bsdf = cs * .31830988618f, mis = 1.f;
                                    if_(bounce + 1u < max_depth, [&] { mis = power(pdf, bsdf); });
                                    auto so = offset_ray(point, n);
                                    auto sd = lp - so;
                                    Float distance = length(sd);
                                    Float limit = max(1.f - eps / max(distance, 1e-12f), 0.f);
                                    Float3 contribution = beta * color * le * (bsdf * mis / max(pdf, 1e-30f));
                                    if (fused)
                                    {
                                        auto [st, blocker] = trace_software(scene, so, sd, limit, true, profile,
                                            path_count, shadow_count, boxes, triangles, SoftwareScene::invalid,
                                            nullptr, 0u, Bool(false), compact, voxel);
                                        if_(blocker == SoftwareScene::invalid, [&] { L += contribution; });
                                    }
                                    else
                                    {
                                        shadow_origin->write(slot, make_float4(so, 0.f));
                                        shadow_direction->write(slot, make_float4(sd, limit));
                                        shadow_value->write(slot, make_float4(contribution, 0.f));
                                        pending = true;
                                    }
                                });
                            }

                            if_(env_nee & (environment > 0.f) & (bounce + 1u < max_depth), [&] {
                                auto ed = sample_cosine(n, rng(dim + 7u), rng(dim + 8u));
                                if (fused)
                                {
                                    auto [st, blocker] = trace_software(scene, offset_ray(point, n), ed, 1e30f,
                                        true, profile, path_count, shadow_count, boxes, triangles,
                                        SoftwareScene::invalid, nullptr, 0u, Bool(false), compact, voxel);
                                    if_(blocker == SoftwareScene::invalid, [&] { L += beta * color * environment * .5f; });
                                }
                                else
                                {
                                    shadow_origin->write(slot, make_float4(offset_ray(point, n), 0.f));
                                    environment_direction->write(slot, make_float4(ed, 1.f));
                                    environment_value->write(slot, make_float4(beta * color * environment * .5f, 0.f));
                                    pending = true;
                                }
                            });

                            if_(bounce + 1u < max_depth, [&] {
                                beta *= color;
                                Bool survive = true;
                                if_(bounce >= 3u, [&] {
                                    Float p = clamp(max(beta.x, max(beta.y, beta.z)), .05f, .95f);
                                    survive = rng(dim + 4u) < p;
                                    beta /= p;
                                });
                                if_(survive, [&] {
                                    Float3 nd = sample_cosine(n, rng(dim + 5u), rng(dim + 6u));
                                    origin->write(slot, make_float4(offset_ray(point, n), 0.f));
                                    direction->write(slot, make_float4(nd, 0.f));
                                    throughput->write(slot, make_float4(beta, dense ? 1.f : 0.f));
                                    previous->write(slot, make_float4(point, max(dot(n, nd), 0.f) * .31830988618f));
                                    if (!dense)
                                    {
                                        UInt queue_index = counts->atomic(active_count ^ 1u).fetch_add(1u);
                                        next.write(queue_index, slot);
                                    }
                                });
                            });
                        });
                    });
                    if (!fused)
                        if_(pending, [&] {
                            UInt queue_index = counts->atomic(2u).fetch_add(1u);
                            shadows->write(queue_index, slot);
                        });
                    radiance->write(slot, make_float4(L, 0.f));
                    if_(profile, [&] { stats->write(slot, make_uint4(path_count, shadow_count, boxes, triangles)); });
                });
                };
                if (persistent_mode)
                {
                    // Workers claim small batches from the GPU-produced live
                    // queue. No host readback or grid-wide barrier is needed.
                    UInt count = counts->read(active_count);
                    loop([&] {
                        UInt start = counts->atomic(3u).fetch_add(4u);
                        if_(start >= count, [&] { break_(); });
                        for (auto k : dynamic_range(min(4u, count - start)))
                            process(start + k);
                    });
                }
                else process(dispatch_id().x);
            });

            if (!fused) shadow = gpu.compile<1>([&](BufferUInt queue, Bool profile, Bool env_nee) {
                UInt index = dispatch_id().x;
                if_(index < counts->read(2u), [&] {
                    UInt slot = queue.read(index);
                    auto d = shadow_direction->read(slot);
                    UInt4 counter = make_uint4(0u);
                    if_(profile, [&] { counter = stats->read(slot); });
                    UInt path_count = counter.x, shadow_count = counter.y;
                    UInt boxes = counter.z, triangles = counter.w;
                    Float4 L = radiance->read(slot);
                    auto so = shadow_origin->read(slot).xyz();
                    if_(!env_nee | (d.w >= 0.f), [&] {
                        auto [t, blocker] = trace_software(scene, so, d.xyz(),
                            d.w, true, profile, path_count, shadow_count, boxes, triangles,
                            SoftwareScene::invalid, nullptr, 0u, Bool(false), compact, voxel);
                        if_(blocker == SoftwareScene::invalid, [&] {
                            L += shadow_value->read(slot);
                        });
                    });
                    if_(env_nee, [&] {
                        auto ed = environment_direction->read(slot);
                        if_(ed.w > 0.f, [&] {
                            auto [t, blocker] = trace_software(scene, so, ed.xyz(),
                                1e30f, true, profile, path_count, shadow_count, boxes, triangles,
                                SoftwareScene::invalid, nullptr, 0u, Bool(false), compact, voxel);
                            if_(blocker == SoftwareScene::invalid, [&] {
                                L += environment_value->read(slot);
                            });
                        });
                    });
                    radiance->write(slot, L);
                    if_(profile, [&] { stats->write(slot, make_uint4(path_count, shadow_count, boxes, triangles)); });
                });
            });

            if (packet_mode) packet_shadow = gpu.compile<1>([&](BufferUInt queue, Bool profile) {
                UInt index = dispatch_id().x * 4u;
                UInt count = counts->read(2u), active = 0u;
                UInt4 slots = make_uint4(0u);
                Float4 limit = make_float4(0.f);
                std::array<Float3, 4> o{make_float3(0.f), make_float3(0.f), make_float3(0.f), make_float3(0.f)};
                std::array<Float3, 4> d{make_float3(0.f, 0.f, 1.f), make_float3(0.f, 0.f, 1.f),
                    make_float3(0.f, 0.f, 1.f), make_float3(0.f, 0.f, 1.f)};
                if_(index < count, [&] {
                    for (uint32_t lane = 0u; lane < 4u; ++lane)
                        if_(index + lane < count, [&] {
                            UInt slot = queue.read(index + lane);
                            slots[lane] = slot;
                            o[lane] = shadow_origin->read(slot).xyz();
                            auto ray = shadow_direction->read(slot);
                            d[lane] = ray.xyz(); limit[lane] = ray.w; active |= 1u << lane;
                        });
                    UInt4 boxes = make_uint4(0u), triangles = make_uint4(0u);
                    auto [t, blockers] = trace_packet4(scene, o, d, limit, active, true, profile, boxes, triangles);
                    for (uint32_t lane = 0u; lane < 4u; ++lane)
                        if_((active & (1u << lane)) != 0u, [&] {
                            UInt slot = slots[lane];
                            if_(blockers[lane] == SoftwareScene::invalid, [&] {
                                radiance->write(slot, radiance->read(slot) + shadow_value->read(slot));
                            });
                            if_(profile, [&] {
                                auto s = stats->read(slot);
                                stats->write(slot, s + make_uint4(0u, 1u, boxes[lane], triangles[lane]));
                            });
                        });
                });
            });

            // Coarse 4x4x4 origin cells and eight direction octants. Counting
            // sort uses bounded GPU buffers and never reads queue sizes on CPU.
            if (!dense) {
            clear_histogram = gpu.compile<1>([&] {
                histogram->write(dispatch_id().x, 0u);
            });
            histogram_paths = gpu.compile<1>([&](BufferUInt queue, UInt count_slot) {
                UInt index = dispatch_id().x;
                if_(index < counts->read(count_slot), [&] {
                    UInt slot = queue.read(index);
                    auto o = origin->read(slot).xyz();
                    auto d = direction->read(slot).xyz();
                    auto base = scene.boxes->read(0u).xyz();
                    auto extent = scene.boxes->read(1u).xyz() * 65535.f;
                    auto f = clamp((o - base) / max(extent, make_float3(1e-6f)),
                        make_float3(0.f), make_float3(.999999f)) * 4.f;
                    UInt key = (cast<uint32_t>(f.x) | (cast<uint32_t>(f.y) << 2u) |
                        (cast<uint32_t>(f.z) << 4u)) << 3u;
                    if_(d.x < 0.f, [&] { key |= 1u; });
                    if_(d.y < 0.f, [&] { key |= 2u; });
                    if_(d.z < 0.f, [&] { key |= 4u; });
                    UInt rank = histogram->atomic(key).fetch_add(1u);
                    sort_entries->write(index, (key << 19u) | rank);
                });
            });
            if (!fused) histogram_shadows = gpu.compile<1>([&](BufferUInt queue, UInt count_slot) {
                UInt index = dispatch_id().x;
                if_(index < counts->read(count_slot), [&] {
                    UInt slot = queue.read(index);
                    auto o = shadow_origin->read(slot).xyz();
                    auto sd = shadow_direction->read(slot);
                    Float3 d = sd.xyz();
                    if_(sd.w < 0.f, [&] { d = environment_direction->read(slot).xyz(); });
                    auto base = scene.boxes->read(0u).xyz();
                    auto extent = scene.boxes->read(1u).xyz() * 65535.f;
                    auto f = clamp((o - base) / max(extent, make_float3(1e-6f)),
                        make_float3(0.f), make_float3(.999999f)) * 4.f;
                    UInt key = (cast<uint32_t>(f.x) | (cast<uint32_t>(f.y) << 2u) |
                        (cast<uint32_t>(f.z) << 4u)) << 3u;
                    if_(d.x < 0.f, [&] { key |= 1u; });
                    if_(d.y < 0.f, [&] { key |= 2u; });
                    if_(d.z < 0.f, [&] { key |= 4u; });
                    UInt rank = histogram->atomic(key).fetch_add(1u);
                    sort_entries->write(index, (key << 19u) | rank);
                });
            });
            prefix = gpu.compile<1>([&] {
                UInt sum = 0u;
                for (auto i : dynamic_range(sort_bins))
                {
                    offsets->write(i, sum);
                    sum += histogram->read(i);
                }
            });
            scatter_paths = gpu.compile<1>([&](BufferUInt queue, UInt count_slot) {
                UInt index = dispatch_id().x;
                if_(index < counts->read(count_slot), [&] {
                    UInt entry = sort_entries->read(index);
                    UInt target = offsets->read(entry >> 19u) + (entry & 0x7ffffu);
                    sorted->write(target, queue.read(index));
                });
            });

            }

            resolve = gpu.compile<1>([&](ImageFloat output, UInt base, UInt width, UInt spp, Bool profile, BufferUInt4 pixel_counters) {
                UInt pixel = dispatch_id().x;
                Float3 sum = make_float3(0.f);
                UInt4 counter = make_uint4(0u);
                for (auto sample : dynamic_range(spp))
                {
                    UInt slot = pixel * spp + sample;
                    sum += radiance->read(slot).xyz();
                    if_(profile, [&] { counter += stats->read(slot); });
                }
                UInt target = base + pixel;
                output.write(make_uint2(target % width, target / width),
                    make_float4(sum / cast<float>(spp), 1.f));
                if_(profile, [&] { pixel_counters.write(target, counter); });
            });
        }

        bool compact() const { return compact_mode; }
        bool voxel() const { return voxel_mode; }
        bool fused() const { return fused_mode; }
        bool dense() const { return dense_mode; }
        bool packet() const { return packet_mode; }
        bool persistent() const { return persistent_mode; }
        size_t working_bytes() const
        {
            return size_t(capacity) * (sizeof(F4) * 5 + sizeof(U4)) +
                (dense_mode ? 1u : capacity) * sizeof(uint32_t) * 4 +
                (fused_mode ? 1u : capacity) * (sizeof(F4) * 5 + sizeof(uint32_t)) +
                (4 + 2 * sort_bins) * sizeof(uint32_t);
        }

        void render(lcompute::Stream &stream, Image &output, luisa::float3 camera,
            luisa::float3 forward, luisa::float3 right, luisa::float3 up, float tan_fov,
            uint32_t spp, uint32_t seed, uint32_t max_depth, float environment, bool profile, bool hierarchical, bool reorder, bool solid, bool env_nee, lcompute::Buffer<U4> &pixel_counters)
        {
            auto size = output.size();
            uint32_t total = size.x * size.y;
            uint32_t batch = capacity / spp;
            reorder = reorder && !dense_mode;
            auto commands = lcompute::CommandList::create();
            for (uint32_t base = 0; base < total; base += batch)
            {
                uint32_t pixels = std::min(batch, total - base), paths = pixels * spp;
                commands << generate(base, size.x, size.y, spp, seed, camera, forward, right, up, tan_fov, profile).dispatch(paths);
                if (!dense_mode) commands << reset(0u, paths).dispatch(1u);
                for (uint32_t bounce = 0; bounce < max_depth; ++bounce)
                {
                    uint32_t in = bounce & 1u, out = in ^ 1u;
                    auto &active = reorder && bounce > 0u ? sorted : queues[in];
                    if (!dense_mode) commands << reset(out, 0u).dispatch(1u);
                    commands << shade(active, queues[out], in, base, spp, seed, bounce, max_depth, environment, profile, hierarchical, solid, env_nee).dispatch(persistent_mode ? std::min(paths, 16384u) : paths);
                    if (!fused_mode)
                    {
                        if (reorder)
                        {
                            commands << clear_histogram().dispatch(sort_bins)
                                << histogram_shadows(shadows, 2u).dispatch(paths)
                                << prefix().dispatch(1u)
                                << scatter_paths(shadows, 2u).dispatch(paths);
                        }
                        if (packet_mode && !env_nee)
                            commands << packet_shadow(reorder ? sorted : shadows, profile).dispatch((paths + 3u) / 4u);
                        else commands << shadow(reorder ? sorted : shadows, profile, env_nee).dispatch(paths);
                    }
                    if (reorder && bounce + 1u < max_depth)
                    {
                        commands << clear_histogram().dispatch(sort_bins)
                            << histogram_paths(queues[out], out).dispatch(paths)
                            << prefix().dispatch(1u)
                            << scatter_paths(queues[out], out).dispatch(paths);
                    }
                }
                commands << resolve(output, base, size.x, spp, profile, pixel_counters).dispatch(pixels);
            }
            stream << commands.commit();
        }
    };
}
