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
        bool raster_capture=true,material_colors=true,parallax=true,lit_capture=true;
        bool roughness_override=true,reflectivity_override=true,assign_all=false;
        float reflection_roughness=.35f,reflectivity=.35f;
        uint32_t reflection_mode=0u,reflection_slot=0u,mesh_id=0u;
        uint32_t capture_serial=0u,remove_serial=0u,assignment_serial=0u,rebake_serial=0u;
        luisa::float3 box_min{},box_max{},initial_probe{},initial_box_min{},initial_box_max{};
    };

    class Experiment
    {
    public:
        virtual ~Experiment() = default;
        virtual const char *name() const = 0;
        virtual uint32_t ready_probes() const{return 0u;}
        virtual uint32_t capacity_probes() const{return 0u;}
        virtual uint32_t ready_shadow_maps() const{return 0u;}
        virtual uint32_t total_shadow_maps() const{return 0u;}
        virtual bool raster_probes() const{return false;}
        virtual bool baking() const{return false;}
        virtual luisa::float3 probe_position(uint32_t) const{return {};}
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
