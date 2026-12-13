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
        float reflectivity = 0.f;
        bool raster = false;
        bool raster_capture = false;
        float sun = 2.f;
        float reflection_roughness = .15f;
        bool parallax = true;
        uint32_t reflection_mode = 0u, reflection_slot = 0u;
        uint32_t capture_serial = 0u, remove_serial = 0u;
        luisa::float3 box_min{}, box_max{};
    };

    struct Visibility {
        lcompute::Buffer<uint32_t> *depth{}, *id{}, *table{};
        lcompute::Buffer<luisa::uint4> *clusters{}, *info{}, *pool{};
        lcompute::Buffer<luisa::float4> *transforms{}, *colors{};
    };

    // Each experiment owns its history and writes a complete linear HDR image.
    // The host supplies the common scene and camera. Never read the reference.
    class Experiment
    {
    public:
        virtual ~Experiment() = default;
        virtual const char *name() const = 0;
        virtual void set_visibility(const Visibility &) {}
        virtual void set_capture(nanite_renderer *, const Visibility &) {}
        virtual uint32_t ready_probes() const { return 0u; }
        virtual uint32_t capacity_probes() const { return 0u; }
        virtual bool raster_probes() const { return false; }
        virtual bool baking() const { return false; }
        virtual luisa::float3 probe_position(uint32_t) const { return {}; }

        virtual bool render(
            lcompute::Stream &stream, const Frame &frame, lcompute::Image<float> &output
        ) = 0;
    };

}

#include "sources/probe_gi.h"

namespace research
{
    static std::vector<std::unique_ptr<Experiment>> make_experiments(
        lcompute::Device &gpu, const GpuScene &scene, luisa::uint2 resolution)
    {
        std::vector<std::unique_ptr<Experiment>> experiments;
        experiments.push_back(std::make_unique<CubemapReflections>(gpu, scene, resolution));
        return experiments;
    }
}
