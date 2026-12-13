#pragma once

#include "sources/realtime_path.h"
#include "sources/path_fast.h"
#include "sources/path_wavefront.h"
#include "sources/surface_probes.h"
#include "sources/path_split.h"
#include "sources/path_deferred.h"
#include <memory>
#include <vector>

namespace research
{
    struct Frame {
        luisa::float3 position, forward, right, up;
        float tan_half_fov, environment;
        uint64_t revision;
        uint32_t frame, seed, max_depth, samples_per_frame;
        bool denoise, profile_rays, wavefront, hierarchical_lights, adaptive, reorder, solid_angle, environment_nee, profile_time, fast_raw, primary_beams;
        uint32_t group_limit;
        bool surface_probes, probe_reconstruct;
        uint32_t probe_spacing, direct_spp;
        bool split_path;
        uint32_t split_spp;
        uint32_t split_stage = 3u;
        bool deferred = false, radiance_cache = false;
        uint32_t deferred_direct = 2u, deferred_indirect = 2u;
        bool compact_bvh = false, raster_primary = false, voxel_dda = false;
        uint32_t direct_proposals = 4u;
        bool normal_lights = false;
        bool fused_wavefront = false, dense_wavefront = false;
        bool deferred_adaptive = false, packet_shadows = false, persistent_wavefront = false;
        uint32_t deferred_coverage = 1u;
        bool far_cones = false;
        uint64_t cache_epoch = 0u;
    };

    // Each experiment owns its resources and writes a complete linear HDR image.
    // The host supplies the common scene and camera. Never read the reference.
    class Experiment
    {
    public:
        virtual ~Experiment() = default;
        virtual const char *name() const = 0;
        virtual uint32_t samples() const { return 0; }
        virtual std::array<uint64_t, 4> ray_counts() const { return {}; }
        virtual size_t working_bytes() const { return 0; }
        virtual std::array<double, 4> pass_times() const { return {}; }
        virtual uint32_t sample_groups() const { return 1u; }
        virtual double cache_time() const { return 0.; }
        virtual uint32_t cache_tile_size() const { return 0u; }
        virtual std::array<uint64_t, 2> radiance_cache_counts() const { return {}; }

        virtual bool render(
            lcompute::Stream &stream, const Frame &frame, lcompute::Image<float> &output
        ) = 0;
    };

    class RealtimePathTracer final : public Experiment
    {
        using Shader = decltype(realtime_path_shader(
            std::declval<lcompute::Device &>(), std::declval<SoftwareScene &>(),
            std::declval<PathBuffers &>(), false
        ));
        using Filter = decltype(spatial_filter_shader(
            std::declval<lcompute::Device &>(), std::declval<PathBuffers &>()
        ));
        using Compose = decltype(compose_path_shader(
            std::declval<lcompute::Device &>(), std::declval<PathBuffers &>()
        ));

        lcompute::Device &gpu;
        SoftwareScene &scene;
        PathBuffers buffers;
        using Fast = decltype(fast_path_shader(std::declval<lcompute::Device &>(),
            std::declval<SoftwareScene &>(), std::declval<lcompute::Buffer<uint32_t> &>(), false));
        using Cache = decltype(primary_cache_shader(std::declval<lcompute::Device &>(),
            std::declval<SoftwareScene &>(), std::declval<lcompute::Buffer<uint32_t> &>()));
        using ResolveFast = decltype(resolve_fast_path_shader(std::declval<lcompute::Device &>()));
        Fast fast, fast_profile;
        using Split = decltype(split_path_shader(std::declval<lcompute::Device &>(), std::declval<SoftwareScene &>(),
            std::declval<lcompute::Buffer<uint32_t> &>(), false));
        Split split, split_profile;
        bool split_ready = false, split_profile_ready = false;
        bool split_compact = false, split_voxel = false;
        ResolveFast resolve_fast;
        Cache build_cache;
        lcompute::Buffer<uint32_t> primary_cache;
        uint32_t tile_size = 4u, tile_width = 0u, tile_height = 0u;
        uint64_t cache_revision = std::numeric_limits<uint64_t>::max();
        double cache_ms = 0.;
        bool fast_profile_ready = false;
        lcompute::Buffer<luisa::float4> partial;
        size_t partial_capacity = 0;
        uint32_t active_groups = 1u;
        bool general_ready = false;
        Shader shader, guided_shader;
        Filter filter;
        Compose compose;
        std::unique_ptr<PathWavefront> queued;
        std::unique_ptr<SurfaceProbes> probes;
        std::unique_ptr<DeferredPath> deferred;
        bool guides_ready = false;
        uint32_t spp = 0;
        size_t pixels;
        std::vector<luisa::uint4> readback;
        std::array<uint64_t, 4> counts{};
        std::array<uint64_t, 2> cache_counts{};
        std::array<double, 4> times{};

    public:
        RealtimePathTracer(lcompute::Device &device, SoftwareScene &geometry, luisa::uint2 resolution)
            : gpu(device), scene(geometry), buffers(gpu),
              pixels(size_t(resolution.x) * resolution.y)
        {
            constexpr size_t cache_budget = 32u * 1024u * 1024u;
            for (;;)
            {
                tile_width = (resolution.x + tile_size - 1u) / tile_size;
                tile_height = (resolution.y + tile_size - 1u) / tile_size;
                if (size_t(tile_width) * tile_height * primary_stride * sizeof(uint32_t) <= cache_budget)
                    break;
                tile_size *= 2u;
            }
            primary_cache = gpu.create_buffer<uint32_t>(size_t(tile_width) * tile_height * primary_stride);
            build_cache = primary_cache_shader(gpu, scene, primary_cache);
            fast = fast_path_shader(gpu, scene, primary_cache, false);
            resolve_fast = resolve_fast_path_shader(gpu);
        }

        const char *name() const override { return "Path tracing"; }
        uint32_t samples() const override { return spp; }
        std::array<uint64_t, 4> ray_counts() const override { return counts; }
        std::array<double, 4> pass_times() const override { return times; }
        uint32_t sample_groups() const override { return active_groups; }
        double cache_time() const override { return cache_ms; }
        uint32_t cache_tile_size() const override { return tile_size; }
        std::array<uint64_t, 2> radiance_cache_counts() const override { return cache_counts; }
        size_t working_bytes() const override
        {
            return (guides_ready ? pixels * sizeof(luisa::float4) * 9 : 0u) +
                buffers.counter_capacity * sizeof(luisa::uint4) + partial_capacity * sizeof(luisa::float4) +
                size_t(tile_width) * tile_height * primary_stride * sizeof(uint32_t) +
                (queued ? queued->working_bytes() : 0u) + (probes ? probes->bytes() : 0u) + (deferred ? deferred->bytes() : 0u);
        }

        bool render(lcompute::Stream &stream, const Frame &frame,
            lcompute::Image<float> &output) override
        {
            // Each dispatch writes an independent frame from local sample sums.
            spp = std::clamp(frame.samples_per_frame, 1u, 64u);
            uint32_t seed = frame.seed ^ ((frame.frame + 1u) * 0x85ebca6bu);
            bool use_probes = frame.surface_probes && frame.max_depth == 3u;
            bool use_deferred = frame.deferred && frame.max_depth == 3u && !use_probes &&
                !frame.wavefront && !frame.denoise && !frame.adaptive && !frame.solid_angle &&
                !frame.environment_nee;
            bool use_split = !use_deferred && frame.split_path && frame.max_depth == 3u && !use_probes &&
                !frame.wavefront && !frame.denoise && !frame.adaptive && !frame.solid_angle &&
                !frame.environment_nee;
            if (use_split) spp = std::clamp(std::min(frame.split_spp, spp), 1u, 64u);
            bool denoise = frame.denoise && !frame.wavefront && !use_probes;
            size_t counter_count = pixels;
            if (frame.profile_rays && !use_probes && !use_deferred) buffers.allocate_counters(gpu, pixels);
            cache_counts = {};
            cache_ms = 0.;
            // Allocate and compile optional modes once, on explicit activation.
            if (denoise && !guides_ready)
            {
                buffers.allocate_guides(gpu, output.size());
                guided_shader = realtime_path_shader(gpu, scene, buffers, true);
                filter = spatial_filter_shader(gpu, buffers);
                compose = compose_path_shader(gpu, buffers);
                guides_ready = true;
            }

            times = {};
            auto pass_start = std::chrono::steady_clock::now();
            auto finish_pass = [&](size_t pass) {
                if (!frame.profile_time) return;
                stream.synchronize();
                auto end = std::chrono::steady_clock::now();
                times[pass] = std::chrono::duration<double, std::milli>(end - pass_start).count();
                pass_start = end;
            };
            active_groups = 1u;
            bool use_fast = frame.fast_raw && frame.max_depth == 3u && !frame.wavefront &&
                !denoise && !frame.adaptive && !frame.solid_angle && !frame.environment_nee;
            if (use_deferred)
            {
                if (!deferred || deferred->compact() != frame.compact_bvh || deferred->voxel() != frame.voxel_dda ||
                    deferred->cache_enabled() != frame.radiance_cache || deferred->raster_enabled() != frame.raster_primary ||
                    deferred->coverage() != std::clamp(frame.deferred_coverage, 1u, 4u) || deferred->cones() != frame.far_cones)
                {
                    if (deferred) stream.synchronize();
                    deferred = std::make_unique<DeferredPath>(gpu, scene, output.size(), primary_cache, frame.compact_bvh, frame.voxel_dda,
                        frame.radiance_cache, frame.raster_primary, std::clamp(frame.deferred_coverage, 1u, 4u), frame.far_cones);
                }
                spp = std::clamp(std::min(frame.deferred_indirect, spp), 1u, 16u);
                if (frame.primary_beams && cache_revision != frame.revision)
                {
                    if (frame.profile_time) stream.synchronize();
                    auto start = std::chrono::steady_clock::now();
                    stream << build_cache(frame.position, frame.forward, frame.right, frame.up,
                        frame.tan_half_fov, output.size().x, output.size().y, tile_size, luisa::make_uint2(0u), tile_width).dispatch(tile_width, tile_height);
                    cache_revision = frame.revision;
                    if (frame.profile_time)
                    {
                        stream.synchronize();
                        cache_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - start).count();
                    }
                }
                deferred->render(stream, output, frame.position, frame.forward, frame.right, frame.up,
                    frame.tan_half_fov, seed, frame.environment, frame.hierarchical_lights, tile_size,
                    frame.primary_beams, std::clamp(std::min(frame.deferred_direct, frame.samples_per_frame), 1u, 16u), spp,
                    frame.radiance_cache, frame.profile_time, frame.raster_primary, frame.revision, frame.profile_rays,
                    std::clamp(frame.direct_proposals, 1u, 4u), frame.normal_lights, frame.deferred_adaptive, frame.cache_epoch);
                times = deferred->timings;
                cache_counts = deferred->hit_miss;
                counts = {};
                return true;
            }
            if (use_probes)
            {
                uint32_t spacing = std::clamp(frame.probe_spacing, 2u, 16u);
                if (!probes || probes->step() != spacing)
                {
                    if (probes) stream.synchronize();
                    probes = std::make_unique<SurfaceProbes>(gpu, scene, output.size(), spacing);
                }
                probes->render(stream, output, frame.position, frame.forward, frame.right,
                    frame.up, frame.tan_half_fov, spp, seed, frame.environment,
                    frame.hierarchical_lights, std::clamp(frame.direct_spp, 1u, 16u), frame.probe_reconstruct);
            }
            else if (use_split || use_fast)
            {
                constexpr size_t budget = 32u * 1024u * 1024u;
                for (uint32_t group : {16u, 8u, 4u, 2u})
                    if (group <= frame.group_limit && spp >= group && spp % group == 0u &&
                        pixels * group * sizeof(luisa::float4) <= budget)
                    { active_groups = group; break; }
                size_t needed = active_groups == 1u ? 1u : pixels * active_groups;
                if (needed > partial_capacity)
                {
                    partial = gpu.create_buffer<luisa::float4>(needed);
                    partial_capacity = needed;
                }
                auto size = output.size();
                if (frame.primary_beams && cache_revision != frame.revision)
                {
                    if (frame.profile_time) stream.synchronize();
                    auto start = std::chrono::steady_clock::now();
                    stream << build_cache(frame.position, frame.forward, frame.right, frame.up,
                        frame.tan_half_fov, size.x, size.y, tile_size, luisa::make_uint2(0u), tile_width).dispatch(tile_width, tile_height);
                    cache_revision = frame.revision;
                    if (frame.profile_time)
                    {
                        stream.synchronize();
                        auto end = std::chrono::steady_clock::now();
                        cache_ms = std::chrono::duration<double, std::milli>(end - start).count();
                        pass_start = end;
                    }
                }
                if (frame.profile_rays)
                {
                    counter_count = pixels * active_groups;
                    buffers.allocate_counters(gpu, counter_count);
                    if (!use_split && !fast_profile_ready)
                    {
                        fast_profile = fast_path_shader(gpu, scene, primary_cache, true);
                        fast_profile_ready = true;
                    }
                }
                if (use_split)
                {
                    if (split_compact != frame.compact_bvh || split_voxel != frame.voxel_dda)
                    {
                        stream.synchronize();
                        split_ready = split_profile_ready = false;
                        split_compact = frame.compact_bvh;
                        split_voxel = frame.voxel_dda;
                    }
                    if (!split_ready && !frame.profile_rays)
                    {
                        split = split_path_shader(gpu, scene, primary_cache, false, split_compact, split_voxel);
                        split_ready = true;
                    }
                    if (!split_profile_ready && frame.profile_rays)
                    {
                        split_profile = split_path_shader(gpu, scene, primary_cache, true, split_compact, split_voxel);
                        split_profile_ready = true;
                    }
                    auto &kernel = frame.profile_rays ? split_profile : split;
                    stream << kernel(output, partial, frame.position, frame.forward, frame.right,
                        frame.up, frame.tan_half_fov, spp, active_groups, seed,
                        frame.environment, frame.hierarchical_lights, frame.split_stage, tile_size,
                        frame.primary_beams, buffers.counters, std::clamp(frame.direct_proposals, 1u, 4u),
                        frame.normal_lights, size, luisa::make_uint2(0u)).dispatch(size.x * active_groups, size.y);
                }
                else
                {
                    auto &kernel = frame.profile_rays ? fast_profile : fast;
                    stream << kernel(output, partial, frame.position, frame.forward, frame.right,
                        frame.up, frame.tan_half_fov, spp, active_groups, seed,
                        frame.environment, frame.hierarchical_lights, tile_size,
                        frame.primary_beams, buffers.counters).dispatch(size.x * active_groups, size.y);
                }
                if (active_groups > 1u)
                    stream << resolve_fast(output, partial, active_groups).dispatch(size);
            }
            else if (frame.wavefront)
            {
                if (!queued || queued->compact() != frame.compact_bvh ||
                    queued->voxel() != frame.voxel_dda || queued->fused() != (frame.fused_wavefront || frame.dense_wavefront) ||
                    queued->dense() != frame.dense_wavefront || queued->packet() !=
                        (frame.packet_shadows && !frame.fused_wavefront && !frame.dense_wavefront && !frame.compact_bvh && !frame.voxel_dda) ||
                    queued->persistent() != (frame.persistent_wavefront && !frame.dense_wavefront))
                {
                    if (queued) stream.synchronize();
                    queued = std::make_unique<PathWavefront>(gpu, scene,
                        frame.compact_bvh, frame.voxel_dda, frame.fused_wavefront, frame.dense_wavefront, frame.packet_shadows, frame.persistent_wavefront);
                }
                queued->render(stream, output, frame.position, frame.forward, frame.right, frame.up,
                    frame.tan_half_fov, spp, seed, frame.max_depth, frame.environment,
                    frame.profile_rays, frame.hierarchical_lights, frame.reorder,
                    frame.solid_angle, frame.environment_nee, buffers.counters);
            }
            else
            {
                if (!denoise && !general_ready)
                {
                    shader = realtime_path_shader(gpu, scene, buffers, false);
                    general_ready = true;
                }
                auto &trace = denoise ? guided_shader : shader;
                auto &raw = denoise ? buffers.raw : output;
                stream << trace(raw, frame.position, frame.forward, frame.right,
                    frame.up, frame.tan_half_fov, spp, seed, frame.max_depth,
                    frame.environment, frame.profile_rays, frame.hierarchical_lights, frame.adaptive,
                    frame.solid_angle, frame.environment_nee, buffers.counters).dispatch(output.size());
            }

            finish_pass(0);
            if (denoise)
            {
                float pixel_angle = 2.f * frame.tan_half_fov / float(output.size().y);
                stream << filter(buffers.direct[0], buffers.indirect[0],
                    buffers.direct[1], buffers.indirect[1], 0u, pixel_angle).dispatch(output.size());
                for (uint32_t i = 0; i < 3u; ++i)
                    stream << filter(buffers.direct[(i + 1u) & 1u], buffers.indirect[(i + 1u) & 1u],
                        buffers.direct[i & 1u], buffers.indirect[i & 1u],
                        1u << i, pixel_angle).dispatch(output.size());

                finish_pass(1);
                stream << compose(output, buffers.direct[0], buffers.indirect[0]).dispatch(output.size());
                finish_pass(2);
            }

            counts = {};
            if (frame.profile_rays && !use_probes)
            {
                // Copy only the live range, even if an earlier mode grew the buffer.
                readback.resize(counter_count);
                stream << buffers.counters.view(0u, counter_count).copy_to(readback.data()) << lcompute::synchronize();
                for (const auto &v : readback)
                {
                    counts[0] += v.x; counts[1] += v.y;
                    counts[2] += v.z; counts[3] += v.w;
                }
            }
            finish_pass(3);
            return true;
        }
    };

    static std::vector<std::unique_ptr<Experiment>> make_experiments(
        lcompute::Device &gpu, SoftwareScene &scene, luisa::uint2 resolution)
    {
        std::vector<std::unique_ptr<Experiment>> result;
        result.push_back(std::make_unique<RealtimePathTracer>(gpu, scene, resolution));
        return result;
    }
}
