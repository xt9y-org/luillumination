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
    };

    // Each experiment owns its history and writes a complete linear HDR image.
    // The host supplies the common scene and camera. Never read the reference.
    class Experiment
    {
    public:
        virtual ~Experiment() = default;
        virtual const char *name() const = 0;
        virtual uint32_t samples() const { return 0; }

        virtual bool render(
            lcompute::Stream &stream, const Frame &frame, lcompute::Image<float> &output
        ) = 0;
    };

    class RealtimePathTracer final : public Experiment
    {
        using Shader = decltype(realtime_path_shader(
            std::declval<lcompute::Device &>(), std::declval<GpuScene &>()
        ));

        Shader shader;
        uint32_t spp = 0;

    public:
        RealtimePathTracer(lcompute::Device &gpu, GpuScene &scene)
            : shader(realtime_path_shader(gpu, scene)) {}

        const char *name() const override { return "Path tracing"; }
        uint32_t samples() const override { return spp; }

        bool render(lcompute::Stream &stream, const Frame &frame,
            lcompute::Image<float> &output) override
        {
            // Sample zero overwrites the previous frame. Only samples in this
            // batch contribute to the output, even when the camera is stationary.
            spp = frame.samples_per_frame;
            uint32_t seed = frame.seed ^ ((frame.frame + 1u) * 0x85ebca6bu);

            auto commands = stream.command_buffer();
            for (uint32_t i = 0; i < spp; ++i)
                commands << shader(output, frame.position, frame.forward, frame.right,
                    frame.up, frame.tan_half_fov, i, seed, frame.max_depth,
                    frame.environment).dispatch(output.size());
            commands << lcompute::commit();
            return true;
        }
    };

    static std::vector<std::unique_ptr<Experiment>> make_experiments(
        lcompute::Device &gpu, GpuScene &scene, luisa::uint2)
    {
        std::vector<std::unique_ptr<Experiment>> result;
        result.push_back(std::make_unique<RealtimePathTracer>(gpu, scene));
        return result;
    }
}
