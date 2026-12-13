#pragma once

#include "sources/reference.h"
#include <nanite.h>
#include <memory>
#include <vector>

namespace research
{
    struct Frame {
        luisa::float3 position, forward, right, up;
        float tan_half_fov, environment;
        uint64_t revision;
        uint32_t frame, seed, max_depth;
        bool raster = true;
        uint32_t sky_samples = 4u, light_samples = 4u, view_mode = 0u;
    };

    class Experiment
    {
    public:
        virtual ~Experiment() = default;
        virtual const char *name() const = 0;
        virtual bool render(lcompute::Stream &stream,const Frame &frame,lcompute::Image<float> &output) = 0;
    };
}

#include "sources/direct_lighting.h"

namespace research
{
    static std::vector<std::unique_ptr<Experiment>> make_experiments(
        lcompute::Device &gpu,const GpuScene &scene,luisa::uint2 resolution)
    {
        std::vector<std::unique_ptr<Experiment>> experiments;
        experiments.push_back(std::make_unique<DirectLighting>(gpu,scene,resolution));
        return experiments;
    }
}
