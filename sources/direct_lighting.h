#pragma once

#include <luisa/backends/ext/native_shader_ext.h>

namespace research
{
    // Direct-only diffuse lighting. The environment and emissive triangles
    // are the original scene sources. No indirect paths or cached lighting.
    static lcompute::Float radical_inverse(lcompute::UInt bits)
    {
        using namespace lcompute;
        bits=(bits<<16u)|(bits>>16u);
        bits=((bits&0x55555555u)<<1u)|((bits&0xaaaaaaaau)>>1u);
        bits=((bits&0x33333333u)<<2u)|((bits&0xccccccccu)>>2u);
        bits=((bits&0x0f0f0f0fu)<<4u)|((bits&0xf0f0f0f0u)>>4u);
        bits=((bits&0x00ff00ffu)<<8u)|((bits&0xff00ff00u)>>8u);
        return cast<float>(bits)*2.3283064365386963e-10f;
    }

    static lcompute::Float3 direct_lighting(const GpuScene &scene,lcompute::UInt id,
        lcompute::Float3 p,lcompute::Float3 n,lcompute::Float environment,
        lcompute::UInt sky_samples,lcompute::UInt light_samples)
    {
        using namespace lcompute;
        constexpr float pi=3.14159265359f;
        auto color=base_color(scene,id,p);
        auto emission=scene.triangles->read(id*5u+4u).xyz();
        Float eps=max(1e-5f,1e-7f*max(abs(p.x),max(abs(p.y),abs(p.z))));
        auto origin=p+n*eps;
        Float3 incident=make_float3(0.f);
        // Fixed cosine-weighted quadrature. A ray hitting any surface
        // contributes no sky light. No continuation beyond that surface.
        if_((sky_samples>0u)&(environment>0.f),[&]{
            Float3 axis=make_float3(0.f,1.f,0.f);
            if_(abs(n.y)>.9f,[&]{axis=make_float3(1.f,0.f,0.f);});
            auto tangent=normalize(cross(axis,n)),bitangent=cross(n,tangent);
            Float visible=0.f;
            for(auto i:dynamic_range(sky_samples)){
                Float u=(cast<float>(i)+.5f)/cast<float>(sky_samples);
                Float phi=2.f*pi*radical_inverse(i);
                Float r=sqrt(u);
                auto d=normalize(tangent*(r*cos(phi))+bitangent*(r*sin(phi))+n*sqrt(1.f-u));
                auto hit=reference_trace(scene,origin,d,1e30f,true);
                visible+=ite(hit.second==0xffffffffu,1.f,0.f);
            }
            incident+=make_float3(environment*visible/cast<float>(sky_samples));
        });
        // Power-weighted area-light sampling with exact shadow rays.
        if(scene.light_count>0u){
            Float3 sum=make_float3(0.f);
            for(auto i:dynamic_range(light_samples)){
                Float u=(cast<float>(i)+.5f)/max(cast<float>(light_samples),1.f);
                UInt lo=0u,hi=scene.light_count-1u;
                loop([&]{
                    if_(lo>=hi,[&]{break_();});
                    UInt mid=lo+(hi-lo)/2u;
                    if_(u<scene.light_cdf->read(mid),[&]{hi=mid;}).else_([&]{lo=mid+1u;});
                });
                Float previous=0.f;
                if_(lo>0u,[&]{previous=scene.light_cdf->read(lo-1u);});
                Float probability=max(scene.light_cdf->read(lo)-previous,1e-30f);
                UInt light_id=scene.lights->read(lo);
                auto a=scene.triangles->read(light_id*5u).xyz();
                auto e1=scene.triangles->read(light_id*5u+1u).xyz();
                auto e2=scene.triangles->read(light_id*5u+2u).xyz();
                auto le=scene.triangles->read(light_id*5u+4u).xyz();
                auto cross_e=cross(e1,e2);
                Float area=.5f*length(cross_e);
                Float b=sqrt(radical_inverse(i^0x9e3779b9u));
                Float c=radical_inverse(i^0x85ebca6bu);
                auto lp=a+e1*(b*(1.f-c))+e2*(b*c);
                auto delta=lp-p;
                Float distance2=dot(delta,delta),distance=sqrt(distance2);
                auto l=delta/max(distance,1e-12f);
                Float receiver=max(dot(n,l),0.f);
                Float emitter=abs(dot(cross_e/max(2.f*area,1e-20f),-l));
                if_((light_id!=id)&(area>1e-12f)&(distance>2.f*eps)&(receiver>0.f)&(emitter>0.f),[&]{
                    auto shadow=lp-origin;Float len=length(shadow);
                    auto hit=reference_trace(scene,origin,shadow/max(len,1e-12f),max(len-eps,0.f),true);
                    if_(hit.second==0xffffffffu,[&]{
                        sum+=le*(receiver*emitter*area/(pi*max(distance2*probability,1e-30f)));
                    });
                });
            }
            incident+=sum/max(cast<float>(light_samples),1.f);
        }
        return safe_radiance(emission+color*incident,make_float3(0.f));
    }

    class DirectLighting final : public Experiment
    {
        using F3=luisa::float3;
        using U=uint32_t;
        using Image=lcompute::Image<float>;
        using MainShader=lcompute::Shader2D<Image,F3,F3,F3,F3,float,float,U,U,U>;
        static constexpr U INVALID=0xffffffffu;
        lcompute::Device &_gpu;
        const GpuScene &_scene;
        MainShader _main,_raster;
        lcompute::Image<U> _primary_visibility;
        lcompute::DepthBuffer _primary_depth;
        std::unique_ptr<lcompute::NativeRasterShader> _static_raster;

        struct RasterCamera {
            float eye[4], forward[4], right[4], up[4];
        };

        void init_raster(luisa::uint2 resolution)
        {
            using namespace lcompute;
            auto ext = _gpu.extension<NativeShaderExt>();
            if (!ext) return;
            constexpr char vertex[] = R"(
#version 450
layout(push_constant) uniform Camera {
    vec4 eye;
    vec4 forward;
    vec4 right;
    vec4 up;
} camera;
layout(set=0, binding=0, std430) readonly buffer Triangles { vec4 values[]; } triangles;
layout(location=0) flat out uint triangle_id;
layout(location=1) out float camera_z;
void main() {
    uint index = uint(gl_VertexIndex);
    // The background is written by the same graphics pass as the geometry.
    // Do not depend on preservation of a compute-cleared attachment.
    if (index < 3u) {
        const vec2 corners[3] = vec2[3](vec2(-1,-1), vec2(3,-1), vec2(-1,3));
        triangle_id = 0xffffffffu;
        camera_z = 1e30;
        gl_Position = vec4(corners[index], camera.forward.w > 0.0 ? 0.999999 : 0.00000000001, 1.0);
        return;
    }
    uint id = (index - 3u) / 3u;
    uint corner = (index - 3u) % 3u;
    vec3 p = triangles.values[id * 5u].xyz;
    if (corner != 0u) p += triangles.values[id * 5u + corner].xyz;
    vec3 d = p - camera.eye.xyz;
    float z = dot(d, camera.forward.xyz);
    camera_z = z;
    triangle_id = id;
    if (camera.forward.w > 0.0)
        gl_Position = vec4(dot(d, camera.right.xyz) / camera.right.w,
            -dot(d, camera.up.xyz) / camera.up.w, z / camera.forward.w, 1.0);
    else
        gl_Position = vec4(dot(d, camera.right.xyz) / camera.right.w,
            -dot(d, camera.up.xyz) / camera.up.w, 0.0001, z);
    // Reverse-Z perspective: near maps to one, infinity to zero.
    if (camera.forward.w <= 0.0) gl_Position.z = camera.eye.w;
}
)";
            constexpr char pixel[] = R"(
#version 450
layout(push_constant) uniform Camera {
    vec4 eye;
    vec4 forward;
    vec4 right;
    vec4 up;
} camera;
layout(location=0) flat in uint triangle_id;
layout(location=1) in float camera_z;
layout(location=0) out uvec2 visibility;
void main() { visibility = uvec2(triangle_id, floatBitsToUint(camera_z)); }
)";
            NativeRasterShaderCompileInfo info;
            info.vertex.language = NativeShaderLanguage::GLSL;
            info.vertex.source = vertex;
            info.vertex.entry_point = "main";
            info.vertex.push_constant_size = sizeof(RasterCamera);
            info.pixel.language = NativeShaderLanguage::GLSL;
            info.pixel.source = pixel;
            info.pixel.entry_point = "main";
            info.pixel.push_constant_size = sizeof(RasterCamera);
            auto compiled = ext->compile_raster(info);
            if (!compiled.ok()) return;
            auto metadata = ext->load_raster(compiled);
            if (!metadata.valid()) return;
            _static_raster = std::make_unique<NativeRasterShader>(*ext, std::move(metadata));
            _primary_visibility = _gpu.create_image<uint32_t>(PixelStorage::INT2, resolution, 1u, false, true);
            _primary_depth = _gpu.create_depth_buffer(DepthFormat::D32, resolution);
        }

        void draw(lcompute::Stream &stream, lcompute::Image<uint32_t> &visibility,
            lcompute::DepthBuffer &depth, F3 eye, F3 forward, F3 right, F3 up,
            float tan_fov, float near_plane, U width, U height, float ortho_range = 0.f)
        {
            using namespace lcompute;
            RasterCamera camera{
                {eye.x, eye.y, eye.z, near_plane},
                {forward.x, forward.y, forward.z, ortho_range},
                {right.x, right.y, right.z, tan_fov * float(width) / float(height)},
                {up.x, up.y, up.z, tan_fov}
            };
            stream << depth.clear(ortho_range > 0.f ? 1.f : 0.f);
            auto launcher = _static_raster->launcher();
            auto bindings = _static_raster->bindings();
            for (U i = 0; i < bindings.size(); ++i)
            {
                if (bindings[i].kind != NativeShaderResourceKind::StructuredBuffer ||
                    bindings[i].register_index != 0u)
                    throw std::runtime_error("Unexpected static raster binding");
                launcher.add_buffer_by_index(i, _scene.triangles.view(), Usage::READ);
            }
            launcher.add_uniform(camera);
            luisa::vector<RasterMesh> geometry;
            geometry.emplace_back(luisa::span<VertexBufferView const>{},
                U(_scene.triangles.size() / 5u * 3u + 3u), 1u, 0u);
            MeshFormat format;
            RasterState state{
                .cull_mode = CullMode::None,
                .depth_state = DepthState{true, ortho_range > 0.f ? Comparison::Less : Comparison::Greater, true}
            };
            stream << std::move(launcher).draw(std::move(geometry), format,
                Viewport{0u, 0u, width, height}, state, &depth, visibility.view());
        }

        // Validate attachment IDs and reconstruct distance from the actual
        // triangle plane. Depth from the attachment is only a consistency check.
        std::pair<lcompute::Float,lcompute::UInt> resolved_hit(lcompute::UInt id, lcompute::Float stored,
            lcompute::Float3 origin, lcompute::Float3 dir, bool recover = true)
        {
            using namespace lcompute;
            UInt result = INVALID;
            Float distance = 1e30f;
            if_((id < U(_scene.triangles.size() / 5u)) & finite_scalar(stored) & (stored > 0.f), [&] {
                auto a = _scene.triangles->read(id * 5u).xyz();
                auto e1 = _scene.triangles->read(id * 5u + 1u).xyz();
                auto e2 = _scene.triangles->read(id * 5u + 2u).xyz();
                auto q = cross(dir, e2);
                Float det = dot(e1, q);
                if_(abs(det) > 1e-20f, [&] {
                    auto delta = origin - a;
                    auto cross_delta = cross(delta, e1);
                    Float u = dot(delta, q) / det;
                    Float v = dot(dir, cross_delta) / det;
                    Float t = dot(e2, cross_delta) / det;
                    Float tolerance = max(1e-4f, abs(stored) * .002f);
                    if_((u >= -.002f) & (v >= -.002f) & (u + v <= 1.002f) &
                        (t > 0.f) & finite_scalar(t) & (abs(t - stored) <= tolerance), [&] {
                        result = id; distance = t;
                    });
                });
            });
            // A bad non-background record is not a sky pixel: recover the
            // exact surface without accessing any out-of-range triangle.
            if (recover)
            {
                if_((result == INVALID) & (id != INVALID), [&] {
                    auto exact = reference_trace(_scene, origin, dir, 1e30f);
                    distance = exact.first; result = exact.second;
                });
            }
            else
            {
                // The raster owns visibility. If plane reconstruction fails,
                // the interpolated forward depth still supplies a bounded hit.
                if_((result == INVALID) & (id < U(_scene.triangles.size() / 5u)) &
                    finite_scalar(stored) & (stored > 0.f) & (stored < 1e29f), [&] {
                    result = id; distance = stored;
                });
            }
            return std::pair{distance, result};
        }


        MainShader make_main(const lcompute::Image<U> *visibility)
        {
            using namespace lcompute;
            return _gpu.compile<2>([&,visibility](ImageFloat output,Float3 eye,Float3 forward,Float3 right,Float3 up,
                Float tan_fov,Float environment,UInt sky_samples,UInt light_samples,UInt mode){
                auto xy=dispatch_id().xy(),size=dispatch_size().xy();
                Float sx=(2.f*(cast<float>(xy.x)+.5f)/cast<float>(size.x)-1.f)*cast<float>(size.x)/cast<float>(size.y);
                Float sy=1.f-2.f*(cast<float>(xy.y)+.5f)/cast<float>(size.y);
                auto d=normalize(forward+tan_fov*(sx*right+sy*up));
                Float t=1e30f;UInt id=INVALID;
                if(visibility){
                    auto v=(*visibility)->read(xy);
                    auto hit=resolved_hit(v.x,as<float>(v.y)/max(dot(d,forward),1e-6f),eye,d,true);
                    t=hit.first;id=hit.second;
                }else{
                    auto hit=reference_trace(_scene,eye,d,1e30f);
                    t=hit.first;id=hit.second;
                }
                Float3 rgb=ite(mode==0u,make_float3(environment),make_float3(0.f));
                if_(id!=INVALID,[&]{
                    auto p=eye+d*t;
                    Float3 n=normalize(cross(_scene.triangles->read(id*5u+1u).xyz(),_scene.triangles->read(id*5u+2u).xyz()));
                    if_(dot(n,d)>0.f,[&]{n=-n;});
                    if_(mode==0u,[&]{
                        rgb=direct_lighting(_scene,id,p,n,environment,sky_samples,light_samples);
                    }).else_([&]{
                        rgb=ite(mode==1u,base_color(_scene,id,p),n*.5f+.5f);
                    });
                });
                output.write(xy,make_float4(safe_radiance(rgb,make_float3(0.f)),1.f));
            });
        }

    public:
        DirectLighting(lcompute::Device &gpu,const GpuScene &scene,luisa::uint2 resolution)
            :_gpu(gpu),_scene(scene)
        {
            init_raster(resolution);
            _main=make_main(nullptr);
            if(_static_raster)_raster=make_main(&_primary_visibility);
        }

        const char *name() const override { return "Direct lighting"; }

        bool render(lcompute::Stream &stream,const Frame &frame,Image &output) override
        {
            bool raster=frame.raster&&bool(_static_raster)&&bool(_raster);
            if(raster){
                auto size=output.size();
                draw(stream,_primary_visibility,_primary_depth,frame.position,frame.forward,
                    frame.right,frame.up,frame.tan_half_fov,.0001f,size.x,size.y);
            }
            auto &shader=raster?_raster:_main;
            stream<<shader(output,frame.position,frame.forward,frame.right,frame.up,frame.tan_half_fov,
                frame.environment,frame.sky_samples,frame.light_samples,frame.view_mode).dispatch(output.size());
            return true;
        }
    };
}
