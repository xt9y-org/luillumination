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
        bool material_colors=true;
        float reflectivity=.673f;
        luisa::float3 initial_probe{};
        bool sun_enabled=true,sky_enabled=true;
        luisa::float3 sun_color=luisa::make_float3(1.f),sky_color=luisa::make_float3(1.f);
        float sun_strength=2.f,sun_azimuth=35.f,sun_elevation=65.f;
        uint64_t lighting_revision=0u;
    };

    class Experiment
    {
    public:
        virtual ~Experiment() = default;
        virtual const char *name() const = 0;
        virtual bool render(lcompute::Stream &stream,const Frame &frame,lcompute::Image<float> &output) = 0;
    };
}

#include "sources/cubemap_reflections.h"

namespace research
{
    static std::vector<std::unique_ptr<Experiment>> make_experiments(
        lcompute::Device &gpu,const GpuScene &scene,luisa::uint2 resolution)
    {
        std::vector<std::unique_ptr<Experiment>> experiments;
        experiments.push_back(std::make_unique<CubemapReflections>(gpu,scene,resolution));
        return experiments;
    }
}
