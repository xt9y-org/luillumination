#pragma once

#include "sources/realtime_path.h"
#include "sources/path_fast.h"
#include "sources/path_wavefront.h"
#include <memory>
#include <vector>

namespace research
{
    struct Frame {
        luisa::float3 position, forward, right, up;
        float tan_half_fov, environment;
        uint64_t revision;
        uint32_t frame, seed, max_depth, samples_per_frame;
        bool denoise, profile_rays, wavefront, hierarchical_lights, adaptive, reorder, solid_angle, environment_nee, profile_time, fast_raw;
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
        using Fast = decltype(fast_path_shader(std::declval<lcompute::Device &>(), std::declval<SoftwareScene &>()));
        using ResolveFast = decltype(resolve_fast_path_shader(std::declval<lcompute::Device &>()));
        Fast fast;
        ResolveFast resolve_fast;
        lcompute::Buffer<luisa::float4> partial;
        size_t partial_capacity = 0;
        uint32_t active_groups = 1u;
        bool general_ready = false;
        Shader shader, guided_shader;
        Filter filter;
        Compose compose;
        std::unique_ptr<PathWavefront> queued;
        bool guides_ready = false;
        uint32_t spp = 0;
        size_t pixels;
        std::vector<luisa::uint4> readback;
        std::array<uint64_t, 4> counts{};
        std::array<double, 4> times{};

    public:
        RealtimePathTracer(lcompute::Device &device, SoftwareScene &geometry, luisa::uint2 resolution)
            : gpu(device), scene(geometry), buffers(gpu),
              fast(fast_path_shader(gpu, scene)), resolve_fast(resolve_fast_path_shader(gpu)),
              pixels(size_t(resolution.x) * resolution.y) {}

        const char *name() const override { return "Path tracing"; }
        uint32_t samples() const override { return spp; }
        std::array<uint64_t, 4> ray_counts() const override { return counts; }
        std::array<double, 4> pass_times() const override { return times; }
        uint32_t sample_groups() const override { return active_groups; }
        size_t working_bytes() const override
        {
            return (guides_ready ? pixels * sizeof(luisa::float4) * 9 : 0u) +
                buffers.counter_capacity * sizeof(luisa::uint4) + partial_capacity * sizeof(luisa::float4) +
                (queued ? queued->working_bytes() : 0u);
        }

        bool render(lcompute::Stream &stream, const Frame &frame,
            lcompute::Image<float> &output) override
        {
            // Each dispatch writes an independent frame from local sample sums.
            spp = std::clamp(frame.samples_per_frame, 1u, 64u);
            uint32_t seed = frame.seed ^ ((frame.frame + 1u) * 0x85ebca6bu);
            bool denoise = frame.denoise && !frame.wavefront;
            if (frame.profile_rays) buffers.allocate_counters(gpu, pixels);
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
                !denoise && !frame.adaptive && !frame.profile_rays && !frame.solid_angle && !frame.environment_nee;
            if (use_fast)
            {
                constexpr size_t budget = 32u * 1024u * 1024u;
                for (uint32_t group : {4u, 2u})
                    if (spp >= group * 2u && spp % group == 0u &&
                        pixels * group * sizeof(luisa::float4) <= budget)
                    { active_groups = group; break; }
                size_t needed = active_groups == 1u ? 1u : pixels * active_groups;
                if (needed > partial_capacity)
                {
                    partial = gpu.create_buffer<luisa::float4>(needed);
                    partial_capacity = needed;
                }
                auto size = output.size();
                stream << fast(output, partial, frame.position, frame.forward, frame.right,
                    frame.up, frame.tan_half_fov, spp, active_groups, seed,
                    frame.environment, frame.hierarchical_lights).dispatch(size.x * active_groups, size.y);
                if (active_groups > 1u)
                    stream << resolve_fast(output, partial, active_groups).dispatch(size);
            }
            else if (frame.wavefront)
            {
                if (!queued) queued = std::make_unique<PathWavefront>(gpu, scene);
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
            if (frame.profile_rays)
            {
                readback.resize(pixels);
                stream << buffers.counters.copy_to(readback.data()) << lcompute::synchronize();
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
