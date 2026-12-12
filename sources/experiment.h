#pragma once

#include "sources/realtime_path.h"
#include <memory>
#include <vector>

namespace research
{
    struct Frame {
        luisa::float3 position, forward, right, up;
        float tan_half_fov, environment;
        uint64_t revision;
        uint32_t frame, seed, max_depth, samples_per_frame;
        bool denoise, profile_rays;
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

        PathBuffers buffers;
        Shader shader, guided_shader;
        Filter filter;
        Compose compose;
        uint32_t spp = 0;
        size_t pixels;
        std::vector<luisa::uint4> readback;
        std::array<uint64_t, 4> counts{};

    public:
        RealtimePathTracer(lcompute::Device &gpu, SoftwareScene &scene, luisa::uint2 resolution)
            : buffers(gpu, resolution), shader(realtime_path_shader(gpu, scene, buffers, false)),
              guided_shader(realtime_path_shader(gpu, scene, buffers, true)),
              filter(spatial_filter_shader(gpu, buffers)), compose(compose_path_shader(gpu, buffers)),
              pixels(size_t(resolution.x) * resolution.y) {}

        const char *name() const override { return "Path tracing"; }
        uint32_t samples() const override { return spp; }
        std::array<uint64_t, 4> ray_counts() const override { return counts; }
        size_t working_bytes() const override { return pixels * sizeof(luisa::float4) * 9 + pixels * sizeof(luisa::uint4); }

        bool render(lcompute::Stream &stream, const Frame &frame,
            lcompute::Image<float> &output) override
        {
            // Each dispatch writes an independent frame from local sample sums.
            spp = std::clamp(frame.samples_per_frame, 1u, 64u);
            uint32_t seed = frame.seed ^ ((frame.frame + 1u) * 0x85ebca6bu);
            auto &trace = frame.denoise ? guided_shader : shader;
            auto &raw = frame.denoise ? buffers.raw : output;

            stream << trace(raw, frame.position, frame.forward, frame.right,
                frame.up, frame.tan_half_fov, spp, seed, frame.max_depth,
                frame.environment, frame.profile_rays).dispatch(output.size());

            if (frame.denoise)
            {
                float pixel_angle = 2.f * frame.tan_half_fov / float(output.size().y);
                for (uint32_t i = 0; i < 3u; ++i)
                    stream << filter(buffers.direct[i & 1u], buffers.indirect[i & 1u],
                        buffers.direct[(i + 1u) & 1u], buffers.indirect[(i + 1u) & 1u],
                        1u << i, pixel_angle).dispatch(output.size());

                stream << compose(output, buffers.direct[1], buffers.indirect[1]).dispatch(output.size());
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
