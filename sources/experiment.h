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
        bool raster_capture = true;
        bool material_colors = false;
        float reflection_roughness = .15f;
        bool parallax = true;
        uint32_t reflection_mode = 0u, reflection_slot = 0u;
        uint32_t capture_serial = 0u, remove_serial = 0u;
        luisa::float3 box_min{}, box_max{};
        bool roughness_override = false;
        uint32_t mesh_id = 0u, assignment_serial = 0u, rebake_serial = 0u;
        bool assign_all = false;
        luisa::float3 initial_probe{};
        float light_environment = .3f;
        float gi_intensity = 1.f;
        uint32_t gi_bounces = 3u;
        float bake_budget_ms = 3.f;
        bool bake_paused = false, profile_stages = false;
        bool auto_coverage = true;
        uint32_t coverage_count = 0u;
        std::array<luisa::float3,3> coverage_origins{};
        bool trace_uncovered=true;
    };

    // Each experiment owns its history and writes a complete linear HDR image.
    // The host supplies the common scene and camera. Never read the reference.
    struct EnergyStats {
        double direct_mean{}, indirect_mean{}, direct_peak{}, indirect_peak{};
        double transport_peak{}, transport_bound{};
        uint32_t bound_violations{};
        uint32_t samples{},invalid{};
    };
    class Experiment
    {
    public:
        virtual ~Experiment() = default;
        virtual const char *name() const = 0;
        virtual uint32_t ready_probes() const { return 0u; }
        virtual uint32_t capacity_probes() const { return 0u; }
        virtual bool raster_probes() const { return false; }
        virtual bool baking() const { return false; }
        virtual uint32_t ready_gi() const { return 0u; }
        virtual bool ready_direct() const { return false; }
        virtual float bake_progress() const { return 1.f; }
        virtual uint32_t active_probe() const { return 0u; }
        virtual bool measure_energy(lcompute::Stream &, uint32_t, EnergyStats &) { return false; }
        virtual const char *bake_stage() const { return "Idle"; }
        virtual uint32_t timing_count() const { return 0u; }
        virtual const char *timing_name(uint32_t) const { return ""; }
        virtual double timing_ms(uint32_t) const { return 0.0; }
        virtual luisa::float3 probe_position(uint32_t) const { return {}; }

        virtual bool render(
            lcompute::Stream &stream, const Frame &frame, lcompute::Image<float> &output
        ) = 0;
    };

}

#include "sources/cubemap_reflections.h"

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
