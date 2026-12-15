#pragma once

#include "sources/reflections.h"

namespace research
{
    struct Frame {
        luisa::float3 position, forward, right, up;
        float tan_half_fov, environment;
        uint32_t seed, max_depth;
    };

    class ReflectionExperiment {
        const reflections::Settings &_settings;
        reflections::Renderer _renderer;
        uint64_t _output_revision=0u;
    public:
        ReflectionExperiment(lcompute::Device &gpu,lcompute::Stream &stream,const GpuScene &scene,
            const Geometry &geometry,luisa::uint2 resolution,const reflections::Settings &settings,luisa::float3 probe_origin)
            : _settings(settings),_renderer(gpu,stream,scene,geometry,resolution,probe_origin){}

        void bake_progress() const{_renderer.bake_progress(_settings);}
        bool motion_preview_active() const noexcept{return _renderer.preview_active();}
        uint64_t output_revision() const{return _output_revision;}

        void render(lcompute::Stream &stream,const Frame &frame,lcompute::Image<float> &output)
        {
            if(_renderer.render(stream,{frame.position,frame.forward,frame.right,frame.up,frame.tan_half_fov},
                _settings,output,true))++_output_revision;
        }
    };
}
