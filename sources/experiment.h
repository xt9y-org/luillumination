#pragma once

#include "sources/reference.h"
#include <memory>
#include <vector>

namespace research
{
    struct Frame {
        luisa::float3 position, forward, right, up;
        float tan_half_fov, environment;
        uint64_t revision;
        uint32_t frame, seed, max_depth;
    };

    // Each experiment owns its history and writes a complete linear HDR image.
    // The host supplies the common scene and camera. Never read the reference.
    class Experiment
    {
    public:
        virtual ~Experiment() = default;
        virtual const char *name() const = 0;
        virtual void bake_progress() const {}
        virtual bool motion_preview_active() const noexcept{return false;}
        // Zero means the host must refresh the display on every frame.
        virtual uint64_t output_revision() const{return 0u;}

        virtual bool render(
            lcompute::Stream &stream, const Frame &frame, lcompute::Image<float> &output
        ) = 0;
    };

}

#include "sources/reflections.h"

namespace research
{
    class ReflectionExperiment final : public Experiment {
        const reflections::Settings &_settings;
        reflections::Renderer _renderer;
        uint64_t _output_revision=0u;
    public:
        ReflectionExperiment(lcompute::Device &gpu,lcompute::Stream &stream,const GpuScene &scene,
            const Geometry &geometry,luisa::uint2 resolution,const reflections::Settings &settings,luisa::float3 probe_origin)
            : _settings(settings),_renderer(gpu,stream,scene,geometry,resolution,probe_origin){}

        const char *name() const override{return "Direct lighting + parallax reflections";}
        void bake_progress() const override{_renderer.bake_progress(_settings);}
        bool motion_preview_active() const noexcept override{return _renderer.preview_active();}
        uint64_t output_revision() const override{return _output_revision;}

        bool render(lcompute::Stream &stream,const Frame &frame,lcompute::Image<float> &output) override
        {
            if(_renderer.render(stream,{frame.position,frame.forward,frame.right,frame.up,frame.tan_half_fov},
                _settings,output,true))++_output_revision;
            return true;
        }
    };

    static std::vector<std::unique_ptr<Experiment>> make_experiments(
        lcompute::Device &gpu,lcompute::Stream &stream,const GpuScene &scene,const Geometry &geometry,
        luisa::uint2 resolution,const reflections::Settings &settings,luisa::float3 probe_origin)
    {
        std::vector<std::unique_ptr<Experiment>> experiments;
        experiments.push_back(std::make_unique<ReflectionExperiment>(gpu,stream,scene,geometry,resolution,settings,probe_origin));
        return experiments;
    }
}
