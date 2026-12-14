#pragma once

#include "sources/reference.h"
#include <luisa/backends/ext/native_shader_ext.h>
#include <imgui.h>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <optional>

namespace research::reflections
{
    // Public API: no experiment history, reference image or application state.
    struct Settings {
        bool model_materials=false;
        float reflectivity=.673f;
        bool sun_enabled=true,sky_enabled=true;
        std::array<float,3> sun_color{1.f,1.f,1.f},sky_color{1.f,1.f,1.f};
        float sun_strength=2.f,sun_azimuth=35.f,sun_elevation=65.f;
        float environment=.3f;

        bool operator==(const Settings &) const=default;
    };

    struct View {
        luisa::float3 position,forward,right,up;
        float tan_half_fov;
    };

    // Optional ImGui adapter; the renderer itself only consumes Settings.
    inline bool edit_settings(Settings &s)
    {
        bool changed=ImGui::Checkbox("Sun",&s.sun_enabled);
        changed|=ImGui::ColorEdit3("Sun color",s.sun_color.data());
        changed|=ImGui::SliderFloat("Sun strength",&s.sun_strength,0.f,20.f);
        changed|=ImGui::SliderFloat("Sun azimuth",&s.sun_azimuth,0.f,360.f);
        changed|=ImGui::SliderFloat("Sun elevation",&s.sun_elevation,0.f,90.f);
        changed|=ImGui::Checkbox("Sky environment",&s.sky_enabled);
        changed|=ImGui::ColorEdit3("Sky color",s.sky_color.data());
        changed|=ImGui::SliderFloat("Environment radiance",&s.environment,0.f,4.f);
        changed|=ImGui::SliderFloat("Reflectivity",&s.reflectivity,0.f,1.f);
        int material=s.model_materials?0:1;
        if(ImGui::Combo("Materials",&material,"Model materials\0Random materials\0")){
            s.model_materials=material==0;
            changed=true;
        }
        return changed;
    }

    namespace detail
    {
        namespace probes
        {
            using namespace lcompute;
            static constexpr uint32_t SIDE = 256u;
            static constexpr uint32_t INVALID = 0xffffffffu;
            static constexpr float PI = 3.14159265359f;

            static auto direction(UInt face,Float u,Float v)
            {
                Float3 d=make_float3(1.f,-v,-u);
                if_(face==1u,[&]{d=make_float3(-1.f,-v,u);});
                if_(face==2u,[&]{d=make_float3(u,1.f,v);});
                if_(face==3u,[&]{d=make_float3(u,-1.f,-v);});
                if_(face==4u,[&]{d=make_float3(u,-v,1.f);});
                if_(face==5u,[&]{d=make_float3(-u,-v,-1.f);});
                return normalize(d);
            }

            static auto coordinates(Float3 d)
            {
                Float3 a = abs(d);
                UInt f = 0u;
                Float2 uv = make_float2(-d.z, -d.y) / max(a.x, 1e-20f);
                if_((a.x >= a.y) & (a.x >= a.z), [&] {
                    if_(d.x < 0.f, [&] { f = 1u; uv.x = -uv.x; });
                }).else_([&] {
                    if_(a.y >= a.z, [&] {
                        f = 2u;
                        uv = make_float2(d.x, d.z) / max(a.y, 1e-20f);
                        if_(d.y < 0.f, [&] { f = 3u; uv.y = -uv.y; });
                    }).else_([&] {
                        f = 4u;
                        uv = make_float2(d.x, -d.y) / max(a.z, 1e-20f);
                        if_(d.z < 0.f, [&] { f = 5u; uv.x = -uv.x; });
                    });
                });
                return std::pair{f, uv};
            }

            static auto radical_inverse(UInt bits)
            {
                bits = (bits << 16u) | (bits >> 16u);
                bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xaaaaaaaau) >> 1u);
                bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xccccccccu) >> 2u);
                bits = ((bits & 0x0f0f0f0fu) << 4u) | ((bits & 0xf0f0f0f0u) >> 4u);
                bits = ((bits & 0x00ff00ffu) << 8u) | ((bits & 0xff00ff00u) >> 8u);
                return cast<float>(bits) * 2.3283064365386963e-10f;
            }

            static Float3 fresnel(Float3 f0,Float cosine)
            {
                Float x=1.f-clamp(cosine,0.f,1.f),x2=x*x;
                return f0+(1.f-f0)*(x2*x2*x);
            }

            static auto normal(const GpuScene &scene, UInt id, Float3 dir, Float3 p)
            {
                Float3 n = normalize(cross(scene.field(id,1u).xyz(),
                    scene.field(id,2u).xyz()));
                auto a = scene.field(id,0u).xyz();
                auto e1 = scene.field(id,1u).xyz(), e2 = scene.field(id,2u).xyz();
                auto g = cross(e1,e2);
                Float den = max(dot(g,g),1e-20f);
                Float u = clamp(dot(cross(p-a,e2),g)/den,0.f,1.f);
                Float v = clamp(dot(cross(e1,p-a),g)/den,0.f,1.f-u);
                auto decode = [&](UInt k) {
                    UInt q = scene.corner_normals->read(id*3u+k);
                    return make_float3(cast<float>(q&1023u),cast<float>((q>>10u)&1023u),cast<float>((q>>20u)&1023u))*(2.f/1023.f)-1.f;
                };
                auto smooth = decode(UInt(0u))*(1.f-u-v)+decode(UInt(1u))*u+decode(UInt(2u))*v;
                // Orient shading and geometric normals together, rather than
                // flipping the smooth normal independently at grazing angles.
                if_(dot(smooth,smooth)>1e-8f,[&]{
                    auto sn=normalize(smooth);
                    if_(dot(sn,n)<0.f,[&]{sn=-sn;});
                    if_(dot(n,dir)>0.f,[&]{sn=-sn;});
                    n=sn;
                }).else_([&]{if_(dot(n,dir)>0.f,[&]{n=-n;});});
                return n;
            }
        }

        class DirectLighting
        {
            using F3=luisa::float3;
            using F4=luisa::float4;
            using U=uint32_t;
            const GpuScene &_scene;
            lcompute::Buffer<float> _depth,_sun_depth;
            lcompute::Buffer<F4> _params,_settings;
            lcompute::Buffer<luisa::float2> _sky;
            lcompute::Buffer<U> _valid;
            lcompute::Shader1D<U> _copy;
            lcompute::Shader1D<> _copy_sun;
            lcompute::Shader1D<U,U> _mark;
            lcompute::Shader1D<F4,F4,F4,F4,F4> _set;
            lcompute::Shader1D<U> _bake_sky;
            std::vector<F4> _data;
            U _next=0u,_sky_next=0u;
            std::optional<Settings> _previous;
            bool _initialized=false,_sun_ready=false;
            bool _need_sun=true,_need_sky=true;
            float _azimuth=-1000.f,_elevation=-1000.f;
            F3 _sun_f{},_sun_r{},_sun_u{};

            static lcompute::Float3 constant(F3 p)
            {return lcompute::make_float3(p.x,p.y,p.z);}
            static F4 pack(F3 p){return luisa::make_float4(p.x,p.y,p.z,0.f);}

            float radius() const
            {
                auto d=_scene.scene_max-_scene.scene_min;
                return std::max(.505f*std::sqrt(d.x*d.x+d.y*d.y+d.z*d.z),.1f);
            }
            float bias() const{return std::max(.0001f,radius()*1e-5f);}
            F3 center() const{return (_scene.scene_min+_scene.scene_max)*.5f;}

            void sun_basis(float azimuth,float elevation)
            {
                constexpr float rad=3.14159265359f/180.f;
                float a=azimuth*rad,e=elevation*rad;
                _sun_f=luisa::make_float3(-std::cos(e)*std::cos(a),-std::sin(e),-std::cos(e)*std::sin(a));
                _sun_r=luisa::make_float3(-std::sin(a),0.f,std::cos(a));
                auto f=_sun_f,r=_sun_r;
                _sun_u=luisa::make_float3(f.y*r.z-f.z*r.y,f.z*r.x-f.x*r.z,f.x*r.y-f.y*r.x);
            }

            lcompute::Float sun_visibility(lcompute::Float3 p,lcompute::Float3 gn)
            {
                using namespace lcompute;
                auto f=_settings->read(2u).xyz(),r=_settings->read(3u).xyz(),u=_settings->read(4u).xyz();
                auto v=p-constant(center())+f*(2.f*radius());
                auto uv=make_float2(dot(v,r),-dot(v,u))/radius();
                auto pixel=(uv*.5f+.5f)*float(SUN_SIDE)-.5f;
                auto cell=floor(pixel+.5f);
                Float depth=dot(v,f),den=dot(gn,f);
                Float2 slopes=make_float2(0.f);
                if_(abs(den)>.02f,[&]{
                    slopes=make_float2(-dot(gn,r),dot(gn,u))*(2.f*radius()/float(SUN_SIDE))/den;
                });
                Float value=0.f,weights=0.f;
                // Small tent PCF with receiver-plane depth correction.
                for(auto k:dynamic_range(9u)){
                    Int x=cast<int>(cell.x)+cast<int>(k%3u)-1;
                    Int y=cast<int>(cell.y)+cast<int>(k/3u)-1;
                    auto delta=make_float2(cast<float>(x),cast<float>(y))-pixel;
                    Float w=max(0.f,1.5f-abs(delta.x))*max(0.f,1.5f-abs(delta.y));
                    // Clamp only texture addressing, never extrapolate from a
                    // border texel when the receiver is outside the shadow view.
                    Float visible=1.f;
                    if_((x>=0)&(y>=0)&(x<int(SUN_SIDE))&(y<int(SUN_SIDE)),[&]{
                        Float stored=_sun_depth->read(cast<U>(y)*SUN_SIDE+cast<U>(x));
                        visible=ite(depth+dot(delta,slopes)<=stored+bias()*3.f,1.f,0.f);
                    });
                    value+=visible*w;weights+=w;
                }
                return value/max(weights,1e-6f);
            }

            lcompute::Float sky_sample_value(lcompute::UInt sample,lcompute::Bool front)
            {
                using namespace lcompute;
                auto q=_sky->read(sample);
                return ite(front,q.x,q.y);
            }

            lcompute::Float sky_visibility(lcompute::UInt id,lcompute::Float3 p,lcompute::Float3 gn)
            {
                using namespace lcompute;
                auto desc=_scene.sky_receivers->read(id);
                auto a=_scene.field(id,0u).xyz();
                auto e1=_scene.field(id,1u).xyz();
                auto e2=_scene.field(id,2u).xyz();
                auto g=cross(e1,e2);
                Bool front=dot(g,gn)>=0.f;
                Float value=0.f;
                if_(desc.y==0u,[&]{value=sky_sample_value(desc.x,front);})
                    .else_([&]{
                        Float den=max(dot(g,g),1e-20f);
                        Float u=clamp(dot(cross(p-a,e2),g)/den,0.f,1.f);
                        Float v=clamp(dot(cross(e1,p-a),g)/den,0.f,1.f-u);
                        Float2 q=make_float2(u,clamp(v/max(1.f-u,1e-6f),0.f,1.f))*cast<float>(desc.y);
                        auto cell=floor(q),frac=q-cell;
                        UInt x=min(cast<U>(cell.x),desc.y),y=min(cast<U>(cell.y),desc.y);
                        for(U k=0;k<4u;++k){
                            UInt ix=min(x+(k&1u),desc.y),iy=min(y+(k>>1u),desc.y);
                            UInt sample=_scene.sky_indices->read(desc.x+iy*(desc.y+1u)+ix);
                            Float w=(k&1u?frac.x:1.f-frac.x)*(k&2u?frac.y:1.f-frac.y);
                            value+=sky_sample_value(sample,front)*w;
                        }
                    });
                return clamp(value,0.f,1.f);
            }

            lcompute::Float source_visibility(lcompute::Float3 source,lcompute::Float3 p,
                lcompute::Float3 gn,lcompute::UInt index)
            {
                using namespace lcompute;
                using namespace probes;
                auto v=p+gn*bias()-source;
                Float len=length(v),result=0.f;
                if_(len>bias(),[&]{
                    auto [face,uv]=coordinates(v/len);
                    auto pixel=(uv*.5f+.5f)*float(SIDE)-.5f;
                    auto cell=floor(pixel),frac=pixel-cell;
                    for(U k=0;k<4u;++k){
                        Int x=cast<int>(cell.x)+int(k&1u),y=cast<int>(cell.y)+int(k>>1u);
                        UInt ix=cast<U>(clamp(x,0,int(SIDE-1u))),iy=cast<U>(clamp(y,0,int(SIDE-1u)));
                        auto ray=direction(face,(cast<float>(ix)+.5f)*2.f/float(SIDE)-1.f,
                            (cast<float>(iy)+.5f)*2.f/float(SIDE)-1.f);
                        Float den=dot(ray,gn),expected=len;
                        if_(abs(den)>.02f,[&]{expected=max(0.f,dot(v,gn)/den);});
                        Float stored=_depth->read((index*6u+face)*SIDE*SIDE+iy*SIDE+ix);
                        Float w=(k&1u?frac.x:1.f-frac.x)*(k&2u?frac.y:1.f-frac.y);
                        result+=ite(expected<=stored+max(bias()*4.f,len*.0005f),1.f,0.f)*w;
                    }
                });
                return result;
            }


        public:
            static constexpr U SIDE=512u,SUN_SIDE=2048u,SKY_SPP=64u;
            explicit DirectLighting(const GpuScene &scene):_scene(scene){}
            static F3 face_axis(U face,U axis)
            {
                static constexpr float basis[6][3][3]={
                    {{1,0,0},{0,0,-1},{0,1,0}},{{-1,0,0},{0,0,1},{0,1,0}},
                    {{0,1,0},{1,0,0},{0,0,-1}},{{0,-1,0},{1,0,0},{0,0,1}},
                    {{0,0,1},{1,0,0},{0,1,0}},{{0,0,-1},{-1,0,0},{0,1,0}}
                };
                return luisa::make_float3(basis[face][axis][0],basis[face][axis][1],basis[face][axis][2]);
            }

            void init(lcompute::Device &gpu,const lcompute::Image<U> &raster,const lcompute::Image<U> &sun_raster)
            {
                using namespace lcompute;
                _depth=gpu.create_buffer<float>(std::max(size_t(1),size_t(_scene.direct_count)*6u*SIDE*SIDE));
                _sun_depth=gpu.create_buffer<float>(SUN_SIDE*SUN_SIDE);
                _valid=gpu.create_buffer<U>(3u);
                _sky=gpu.create_buffer<luisa::float2>(std::max(_scene.sky_count,1u));
                _data.resize(std::max(_scene.direct_count*3u,1u));
                for(U k=0;k<_scene.direct_count;++k){
                    const auto &v=_scene.direct[k];U i=k*3u;
                    _data[i]=pack(v.position);_data[i+1u]=pack(v.normal);
                    _data[i+2u]=luisa::make_float4(v.flux.x,v.flux.y,v.flux.z,v.area);
                }
                _params=gpu.create_buffer<F4>(_data.size());
                _settings=gpu.create_buffer<F4>(5u);
                _mark=gpu.compile<1>([&](UInt i,UInt v){_valid->write(i,v);});
                _set=gpu.compile<1>([&](Float4 sun,Float4 sky,Float4 f,Float4 r,Float4 u){
                    _settings->write(0u,sun);_settings->write(1u,sky);
                    _settings->write(2u,f);_settings->write(3u,r);_settings->write(4u,u);
                });
                {
                    _copy=gpu.compile<1>([&,raster=&raster](UInt map){
                        UInt i=dispatch_id().x;
                        auto q=(*raster)->read(make_uint2(i%SIDE,i/SIDE));
                        Float z=1e30f;
                        if_(q.x!=0xffffffffu,[&]{
                            Float u=(cast<float>(i%SIDE)+.5f)*2.f/float(SIDE)-1.f;
                            Float v=(cast<float>(i/SIDE)+.5f)*2.f/float(SIDE)-1.f;
                            z=as<float>(q.y)*sqrt(1.f+u*u+v*v);
                        });
                        _depth->write(map*SIDE*SIDE+i,z);
                    });
                    _copy_sun=gpu.compile<1>([&,sun_raster=&sun_raster]{
                        UInt i=dispatch_id().x;
                        auto q=(*sun_raster)->read(make_uint2(i%SUN_SIDE,i/SUN_SIDE));
                        _sun_depth->write(i,ite(q.x!=0xffffffffu,as<float>(q.y),1e30f));
                    });
                }
                // Cosine-weighted hemisphere visibility. The same escape test as
                // the reference tracer, but terminated at the very first hit.
                // No emissive contribution or bounced radiance is ever stored.
                _bake_sky=gpu.compile<1>([&](UInt start){
                    UInt i=start+dispatch_id().x;
                    auto p=_scene.sky_points->read(i*2u).xyz();
                    auto gn=_scene.sky_points->read(i*2u+1u).xyz();
                    Float eps=max(1e-5f,1e-7f*max(abs(p.x),max(abs(p.y),abs(p.z))));
                    Float2 result=make_float2(0.f);
                    for(auto side:dynamic_range(2u)){
                        auto n=ite(side==0u,gn,-gn);
                        Float3 axis=make_float3(0.f,1.f,0.f);
                        if_(abs(n.y)>.9f,[&]{axis=make_float3(1.f,0.f,0.f);});
                        auto t=normalize(cross(axis,n)),b=cross(n,t);
                        Float visible=0.f;
                        for(auto k:dynamic_range(SKY_SPP)){
                            // Concentrate quadrature near the hemisphere normal,
                            // with the Jacobian 2*s preserving the cosine integral.
                            // Narrow overhead openings receive sub-degree samples.
                            Float s=(cast<float>(k)+.5f)/float(SKY_SPP);
                            Float u=s*s,phi=2.f*probes::PI*probes::radical_inverse(k);
                            auto d=normalize(t*(s*cos(phi))+b*(s*sin(phi))+n*sqrt(1.f-u));
                            auto hit=reference_trace(_scene,p+n*eps,d,1e30f,true);
                            visible+=ite(hit.second==0xffffffffu,2.f*s,0.f);
                        }
                        if_(side==0u,[&]{result.x=visible/float(SKY_SPP);})
                            .else_([&]{result.y=visible/float(SKY_SPP);});
                    }
                    _sky->write(i,result);
                });
            }

            template<typename Draw>
            void update(lcompute::Stream &stream,const Settings &settings,Draw draw)
            {
                _need_sun=settings.sun_enabled&&settings.sun_strength>0.f;
                _need_sky=settings.sky_enabled&&settings.environment>0.f;
                if(!_initialized){
                    stream<<_params.copy_from(_data.data())<<_mark(0u,0u).dispatch(1u)
                        <<_mark(1u,U(_scene.sky_count==0u)).dispatch(1u)
                        <<_mark(2u,U(_scene.direct_count==0u)).dispatch(1u);
                    _initialized=true;
                }
                if(settings.sun_azimuth!=_azimuth||settings.sun_elevation!=_elevation){
                    _azimuth=settings.sun_azimuth;_elevation=settings.sun_elevation;
                    sun_basis(_azimuth,_elevation);
                    _sun_ready=false;
                    stream<<_mark(0u,0u).dispatch(1u);
                }
                if(!_previous||*_previous!=settings){
                    _previous=settings;
                    auto color=[](const std::array<float,3> &v){return luisa::make_float3(v[0],v[1],v[2]);};
                    stream<<_set(pack(color(settings.sun_color)*(settings.sun_enabled?settings.sun_strength:0.f)),
                        pack(color(settings.sky_color)*(settings.sky_enabled?settings.environment:0.f)),
                        pack(_sun_f),pack(_sun_r),pack(_sun_u)).dispatch(1u);
                }
                if(_need_sun&&!_sun_ready){
                    auto eye=center()-_sun_f*(2.f*radius());
                    draw(eye,_sun_f,_sun_r,_sun_u,radius(),4.f*radius(),true);
                    stream<<_copy_sun().dispatch(SUN_SIDE*SUN_SIDE);
                    _sun_ready=true;
                    if(_sun_ready)stream<<_mark(0u,1u).dispatch(1u);
                    return;
                }
                if(_next<6u*_scene.direct_count){
                    U map=_next++,face=map%6u;
                    auto f=face_axis(face,0u),r=face_axis(face,1u),u=face_axis(face,2u);
                    auto eye=_scene.direct[map/6u].position;
                    draw(eye,f,r,u,1.f,0.f,false);stream<<_copy(map).dispatch(SIDE*SIDE);
                    if(_next==6u*_scene.direct_count)stream<<_mark(2u,1u).dispatch(1u);
                    return;
                }
                if(_need_sky&&_sky_next<_scene.sky_count){
                    U count=std::min(512u,_scene.sky_count-_sky_next);
                    stream<<_bake_sky(_sky_next).dispatch(count);
                    _sky_next+=count;
                    if(_sky_next==_scene.sky_count)stream<<_mark(1u,1u).dispatch(1u);
                }
            }

            lcompute::Float3 environment(){return _settings->read(1u).xyz();}

            // All values are incident irradiance / pi, ready for multiplication
            // by the receiver's diffuse albedo. Sun strength is normal irradiance.
            lcompute::Float3 irradiance(lcompute::UInt id,lcompute::Float3 p,lcompute::Float3 n,
                lcompute::Float3 gn)
            {
                using namespace lcompute;
                Float3 incoming=make_float3(0.f);
                auto sun=_settings->read(0u).xyz(),sky=_settings->read(1u).xyz();
                if_((_valid->read(0u)!=0u)&(dot(sun,sun)>0.f),[&]{
                    auto l=-_settings->read(2u).xyz();
                    Float cosine=max(dot(n,l),0.f);
                    if_((cosine>0.f)&(dot(gn,l)>0.f),[&]{
                        incoming+=sun*(cosine*sun_visibility(p,gn)/probes::PI);
                    });
                });
                if_((_valid->read(1u)!=0u)&(dot(sky,sky)>0.f),[&]{
                    if(_scene.sky_count>0u)incoming+=sky*sky_visibility(id,p,gn);
                });
                if_(_valid->read(2u)!=0u,[&]{
                    for(auto k:dynamic_range(_scene.direct_count)){
                        UInt i=k*3u;
                        auto source=_params->read(i).xyz(),sn=_params->read(i+1u).xyz();
                        auto flux=_params->read(i+2u);
                        auto d=source-p;
                        Float d2=dot(d,d);
                        auto l=d/sqrt(max(d2,1e-12f));
                        Float c=max(dot(n,l),0.f),e=abs(dot(sn,-l));
                        if_((d2>bias()*bias())&(c>0.f)&(dot(gn,l)>0.f)&(e>0.f),[&]{
                            incoming+=flux.xyz()*(c*e*source_visibility(source,p,gn,k)/
                                (probes::PI*max(d2+flux.w/probes::PI,bias()*bias())));
                        });
                    }
                });
                return safe_radiance(incoming,make_float3(0.f));
            }
        };

        class ReflectionGeometry
        {
            using U=uint32_t;
            static constexpr U SIDE=probes::SIDE;
            static constexpr U BASE=6u*SIDE*SIDE;
            static constexpr U INVALID=probes::INVALID;
            const GpuScene &_scene;
            lcompute::Buffer<U> _ids;
            lcompute::Shader1D<U> _capture;

        public:
            explicit ReflectionGeometry(const GpuScene &scene):_scene(scene){}

            void init(lcompute::Device &gpu,const lcompute::Image<U> &visibility)
            {
                using namespace lcompute;
                _ids=gpu.create_buffer<U>(BASE);
                _capture=gpu.compile<1>([&,visibility=&visibility](UInt face){
                    UInt i=dispatch_id().x;
                    auto q=(*visibility)->read(make_uint2(i%SIDE,i/SIDE));
                    Float t=as<float>(q.y);
                    Bool valid=(q.x<_scene.triangle_count)&finite_scalar(t)&(t>0.f)&(t<1e29f);
                    _ids->write(face*SIDE*SIDE+i,ite(valid,q.x,INVALID));
                });
            }

            void capture(lcompute::Stream &stream,U face)
            {
                stream<<_capture(face).dispatch(SIDE*SIDE);
            }

            lcompute::UInt hint(lcompute::Float3 d)
            {
                using namespace lcompute;using namespace probes;
                auto [face,uv]=coordinates(d);
                auto cell=clamp(floor((uv*.5f+.5f)*float(SIDE)),make_float2(0.f),make_float2(float(SIDE-1u)));
                return _ids->read(face*SIDE*SIDE+cast<U>(cell.y)*SIDE+cast<U>(cell.x));
            }

            // Closest-hit query on the existing scene BVH. A captured triangle
            // is only a distance hint; it never replaces the occlusion query.
            // Precompute reciprocal direction and watertight ray-space transform
            // once per ray, instead of dividing at each box / triangle.
            auto trace_exact(lcompute::UInt receiver,lcompute::UInt candidate_id,
                lcompute::Float3 origin,lcompute::Float3 direction)
            {
                using namespace lcompute;
                Float best=1e30f;UInt hit=INVALID;
                Bool3 parallel=abs(direction)<make_float3(1e-20f);
                Float3 inverse=make_float3(0.f);
                for(U a=0u;a<3u;++a)if_(!parallel[a],[&]{inverse[a]=1.f/direction[a];});
                UInt kz=0u;
                if_(abs(direction.y)>abs(direction.x),[&]{kz=1u;});
                if_(abs(direction.z)>abs(direction[kz]),[&]{kz=2u;});
                UInt kx=(kz+1u)%3u,ky=(kx+1u)%3u;
                if_(direction[kz]<0.f,[&]{UInt q=kx;kx=ky;ky=q;});
                Float sx=direction[kx]/direction[kz],sy=direction[ky]/direction[kz],sz=1.f/direction[kz];
                auto project=[&](Float3 p){
                    Float z=p[kz];return make_float3(p[kx]-sx*z,p[ky]-sy*z,z*sz);
                };
                auto edge=[](Float a,Float b,Float c,Float d){
                    Float cd=c*d;return fma(a,b,-cd)+fma(-c,d,cd);
                };
                auto test=[&](UInt id){
                    if_((id!=receiver)&(id<U(_scene.triangle_count)),[&]{
                        auto vertices=_scene.vertices(id);
                        auto a=project(vertices.a-origin),b=project(vertices.b-origin),c=project(vertices.c-origin);
                        Float u=edge(c.x,b.y,c.y,b.x),v=edge(a.x,c.y,a.y,c.x),w=edge(b.x,a.y,b.y,a.x);
                        Bool mixed=((u<0.f)|(v<0.f)|(w<0.f))&((u>0.f)|(v>0.f)|(w>0.f));
                        Float det=u+v+w;
                        if_(!mixed&(det!=0.f),[&]{
                            Float scaled=u*a.z+v*b.z+w*c.z;
                            Float sign=ite(det<0.f,-1.f,1.f);
                            if_((scaled*sign>0.f)&(scaled*sign<best*abs(det)),[&]{best=scaled/det;hit=id;});
                        });
                    });
                };
                if_(candidate_id!=INVALID,[&]{test(candidate_id);});
                // Four child slabs evaluated in parallel; BVH8 contains two
                // such blocks. Near-first ordering tightens the closest interval
                // before visiting distant siblings.
                ArrayVar<uint32_t,32> stack;
                ArrayVar<float,32> stack_near;
                ArrayVar<uint32_t,8> refs;
                ArrayVar<float,8> distances;
                UInt sp=0u,group=0u;
                Bool overflow=false;
                const U width=_scene.wide_width,stride=2u+3u*(width/4u);
                loop([&]{
                    if_((group==INVALID)|overflow,[&]{break_();});
                    if_((group&GpuScene::wide_leaf)!=0u,[&]{
                        UInt first=group&0x00ffffffu,count=(group>>24u)&127u;
                        for(auto i:dynamic_range(first,first+count))test(i);
                    }).else_([&]{
                        UInt address=group*stride;
                        auto b=_scene.wide_nodes->read(address);
                        auto d=_scene.wide_nodes->read(address+1u);
                        auto base=make_float3(as<float>(b.x),as<float>(b.y),as<float>(b.z));
                        auto step=make_float3(as<float>(d.x),as<float>(d.y),as<float>(d.z));
                        for(U k=0;k<width/4u;++k){
                            auto ref=_scene.wide_nodes->read(address+2u+k*3u);
                            auto ql=_scene.wide_nodes->read(address+3u+k*3u);
                            auto qh=_scene.wide_nodes->read(address+4u+k*3u);
                            Float4 near_t=make_float4(0.f),far_t=make_float4(best);
                            Bool4 valid=ref!=make_uint4(INVALID);
                            for(U a=0;a<3u;++a){
                                Float4 lo=base[a]+step[a]*cast<float4>((ql>>(8u*a))&make_uint4(255u));
                                Float4 hi=base[a]+step[a]*cast<float4>((qh>>(8u*a))&make_uint4(255u));
                                Float4 pad=max(make_float4(1e-6f),(abs(lo)+abs(hi)+abs(origin[a]))*4e-7f);
                                lo-=pad;hi+=pad;
                                if_(parallel[a],[&]{
                                    if_(direction[a]==0.f,[&]{
                                        auto lower=make_float4(origin[a])>=lo;
                                        auto upper=make_float4(origin[a])<=hi;
                                        for(U j=0;j<4u;++j)valid[j]=valid[j]&lower[j]&upper[j];
                                    });
                                }).else_([&]{
                                    Float4 x=(lo-origin[a])*inverse[a],y=(hi-origin[a])*inverse[a];
                                    Float4 guard=max(abs(x),abs(y))*4e-7f;
                                    near_t=max(near_t,min(x,y)-guard);far_t=min(far_t,max(x,y)+guard);
                                });
                            }
                            auto interval=near_t<=far_t;
                            for(U j=0;j<4u;++j){
                                refs[k*4u+j]=ref[j];distances[k*4u+j]=ite(valid[j]&interval[j],near_t[j],1e30f);
                            }
                        }
                        // Push farthest first so the nearest pending child is
                        // popped first. No distances need to be recomputed.
                        for(auto k:dynamic_range(width)){
                            UInt farthest=0u;Float distance=-1.f;
                            for(U j=0;j<width;++j){
                                Float t=distances[j];
                                if_((t<1e29f)&(t>distance),[&]{distance=t;farthest=j;});
                            }
                            if_(distance<0.f,[&]{break_();});
                            if_(sp>=32u,[&]{overflow=true;break_();});
                            stack[sp]=refs[farthest];stack_near[sp]=distance;sp+=1u;
                            distances[farthest]=1e30f;
                        }
                    });
                    group=INVALID;
                    loop([&]{
                        if_(sp==0u,[&]{break_();});
                        sp-=1u;
                        if_(stack_near[sp]<=best,[&]{group=stack[sp];break_();});
                    });
                });
                // Pathological overlap may overflow the short local stack.
                // Restart the complete binary traversal with the existing hit
                // distance, never drop unvisited geometry.
                if_(overflow,[&]{
                    UInt node=0u;
                    loop([&]{
                        if_(node>=_scene.node_count,[&]{break_();});
                        auto lo=_scene.bounds->read(node*2u).xyz(),hi=_scene.bounds->read(node*2u+1u).xyz();
                        auto meta=_scene.nodes->read(node);
                        Float near_t=0.f,far_t=best;Bool valid=true;
                        for(U a=0u;a<3u;++a){
                            Float pad=max(1e-6f,(abs(lo[a])+abs(hi[a])+abs(origin[a]))*4e-7f);
                            Float l=lo[a]-pad,h=hi[a]+pad;
                            if_(parallel[a],[&]{
                                // Exact zero outside the slab is a miss. For tiny
                                // nonzero directions leave the interval conservative.
                                if_(direction[a]==0.f,[&]{valid=valid&(origin[a]>=l)&(origin[a]<=h);});
                            }).else_([&]{
                                Float x=(l-origin[a])*inverse[a],y=(h-origin[a])*inverse[a];
                                Float guard=max(abs(x),abs(y))*4e-7f;
                                near_t=max(near_t,min(x,y)-guard);far_t=min(far_t,max(x,y)+guard);
                            });
                        }
                        if_(valid&(near_t<=far_t),[&]{
                            if_(meta.z==0u,[&]{node+=1u;}).else_([&]{
                                for(auto id:dynamic_range(meta.y,meta.y+meta.z))test(id);
                                node=meta.x;
                            });
                        }).else_([&]{node=meta.x;});
                    });
                });
                return std::pair{best,hit};
            }

        };

    }

    class Renderer
    {
    private:
        using F3=luisa::float3;
        using U=uint32_t;
        using Image=lcompute::Image<float>;
        using MainShader=lcompute::Shader2D<Image,F3,F3,F3,F3,float,float,U>;
        using TraceShader=lcompute::Shader2D<F3,F3,F3,F3,F3,float,U>;

        lcompute::Device &_gpu;
        const GpuScene &_scene;
        detail::DirectLighting _lighting;
        detail::ReflectionGeometry _reflection_geometry;
        MainShader _raster;
        TraceShader _trace_raster;
        lcompute::Buffer<luisa::uint2> _reflection_hits;
        lcompute::Image<U> _primary_visibility,_cube_visibility,_shadow_visibility,_sun_visibility;
        lcompute::DepthBuffer _primary_depth,_cube_depth,_shadow_depth,_sun_depth;
        std::unique_ptr<lcompute::NativeRasterShader> _static_raster;
        U _face=0u;
        F3 _probe_origin;

        // The proxy box and capture location are independent. The ray is
        // intersected in world space; no camera-centred movement or depth warping.
        lcompute::Float3 box_direction(lcompute::Float3 origin,lcompute::Float3 p,lcompute::Float3 r)
        {
            using namespace lcompute;
            using namespace detail::probes;
            auto lo=make_float3(_scene.scene_min.x-.001f,_scene.scene_min.y-.001f,_scene.scene_min.z-.001f);
            auto hi=make_float3(_scene.scene_max.x+.001f,_scene.scene_max.y+.001f,_scene.scene_max.z+.001f);
            Float3 d = r;
            {
                // Slab intersection also handles the small influence margin
                // outside the actual proxy and exactly axis-aligned rays.
                Float enter = -1e30f, exit = 1e30f;
                Bool hit = true;
                for (U a = 0u; a < 3u; ++a)
                {
                    if_(abs(r[a]) > 1e-7f, [&] {
                        Float t0 = (lo[a] - p[a]) / r[a];
                        Float t1 = (hi[a] - p[a]) / r[a];
                        enter = max(enter, min(t0, t1));
                        exit = min(exit, max(t0, t1));
                    }).else_([&] {
                        hit = hit & (p[a] >= lo[a]) & (p[a] <= hi[a]);
                    });
                }
                Float t = ite(enter > 1e-6f, enter, exit);
                auto v = p + r * max(t, 0.f) - origin;
                if_(hit & (exit >= max(enter, 0.f)) & (t < 1e29f) &
                    (dot(v, v) > 1e-12f), [&] { d = normalize(v); });
            }
            return d;
        }

        // Same unlit hash palette as the Nanite preview, using stable source
        // mesh IDs instead of transient cluster IDs. No lighting terms.
        auto geometry_color(lcompute::UInt id, lcompute::Float3 p, lcompute::UInt materials)
        {
            using namespace lcompute;
            UInt hash = _scene.mesh(id) * 0x9e3779b9u + 1u;
            hash ^= hash >> 16u;
            hash *= 0x7feb352du;
            hash ^= hash >> 15u;
            Float3 rgb = make_float3(cast<float>(hash & 255u),
                cast<float>((hash >> 8u) & 255u), cast<float>((hash >> 16u) & 255u)) / 255.f * .8f + .2f;
            if_(materials != 0u, [&] { rgb = base_color(_scene, id, p); });
            return rgb;
        }

        // Shade the exact reflected surface directly, without recursive transport.
        lcompute::Float3 hit_radiance(lcompute::UInt id,lcompute::Float3 p,
            lcompute::Float3 ray,lcompute::UInt materials)
        {
            using namespace lcompute;
            Float3 result=geometry_color(id,p,materials);
            {
                auto n=detail::probes::normal(_scene,id,ray,p);
                Float3 gn=normalize(cross(_scene.field(id,1u).xyz(),
                    _scene.field(id,2u).xyz()));
                if_(dot(gn,ray)>0.f,[&]{gn=-gn;});
                result*=_lighting.irradiance(id,p,n,gn);
            }
            return safe_radiance(result+_scene.field(id,4u).xyz(),
                make_float3(0.f));
        }

        static lcompute::Float3 reflection_normal(lcompute::Float3 n,lcompute::Float3 gn,lcompute::Float3 d)
        {
            using namespace lcompute;
            auto r=d-2.f*dot(d,n)*n;
            return ite((dot(n,-d)<=1e-5f)|(dot(r,gn)<=0.f),gn,n);
        }

        auto trace_sample(lcompute::UInt triangle,lcompute::Float3 p,lcompute::Float3 origin,
            lcompute::Float3 l,lcompute::Float3 probe,lcompute::UInt ready)
        {
            using namespace lcompute;using namespace detail::probes;
            UInt candidate=INVALID;
            if_(ready!=0u,[&]{candidate=_reflection_geometry.hint(box_direction(probe,p,l));});
            return _reflection_geometry.trace_exact(triangle,candidate,origin,l);
        }

        // Raster owns the primary hit. The perspective-correct camera-space
        // depth attachment already describes that hit; do not intersect the
        // same triangle again just to reconstruct its position.
        auto primary_hit(lcompute::UInt2 xy,lcompute::Float3 d,lcompute::Float3 forward)
        {
            using namespace lcompute;using namespace detail::probes;
            auto q=_primary_visibility->read(xy);
            Float t=as<float>(q.y)/max(dot(d,forward),1e-6f);
            Bool valid=(q.x<U(_scene.triangle_count))&finite_scalar(t)&(t>0.f)&(t<1e29f);
            return std::pair{ite(valid,t,1e30f),ite(valid,q.x,INVALID)};
        }

        TraceShader make_trace()
        {
            using namespace lcompute;using namespace detail::probes;
            return _gpu.compile<2>([&](Float3 eye,Float3 forward,Float3 right,Float3 up,Float3 probe,
                Float tan_fov,UInt ready){
                auto xy=dispatch_id().xy(),size=dispatch_size().xy();
                UInt pixel=xy.y*size.x+xy.x;
                auto uv=(make_float2(cast<float>(xy.x),cast<float>(xy.y))+.5f)/
                    make_float2(cast<float>(size.x),cast<float>(size.y));
                auto d=normalize(forward+tan_fov*((2.f*uv.x-1.f)*cast<float>(size.x)/cast<float>(size.y)*right+
                    (1.f-2.f*uv.y)*up));
                auto [t,id]=primary_hit(xy,d,forward);
                UInt hit=INVALID;Float dist=1e30f;
                if_(id!=INVALID,[&]{
                    auto p=eye+d*t;
                    Float3 gn=normalize(cross(_scene.field(id,1u).xyz(),_scene.field(id,2u).xyz()));
                    if_(dot(gn,d)>0.f,[&]{gn=-gn;});
                    auto n=reflection_normal(normal(_scene,id,d,p),gn,d);
                    auto l=normalize(2.f*dot(-d,n)*n+d);
                    if_((dot(n,l)>0.f)&(dot(gn,l)>0.f),[&]{
                        Float eps=max(1e-5f,1e-6f*max(abs(p.x),max(abs(p.y),abs(p.z))));
                        auto result=trace_sample(id,p,p+gn*eps,l,probe,ready);
                        dist=result.first;hit=result.second;
                    });
                });
                _reflection_hits->write(pixel,make_uint2(hit,as<U>(dist)));
            });
        }

        struct RasterCamera {
            float eye[4], forward[4], right[4], up[4];
        };

        void init_raster(luisa::uint2 resolution)
        {
            using namespace lcompute;
            auto ext = _gpu.extension<NativeShaderExt>();
            if (!ext) throw std::runtime_error("Native raster extension is required");
            constexpr char vertex[] = R"(
#version 450
layout(push_constant) uniform Camera {
    vec4 eye;
    vec4 forward;
    vec4 right;
    vec4 up;
} camera;
layout(set=0, binding=0, std430) readonly buffer Positions { vec4 values[]; } positions;
layout(set=0, binding=1, std430) readonly buffer TriangleIndices { uvec2 values[]; } triangle_indices;
layout(set=0, binding=2, std430) readonly buffer VertexBlocks { uint values[]; } vertex_blocks;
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
    uint q = triangle_indices.values[id].x;
    uint vi = vertex_blocks.values[id / 64u] + ((q >> (corner * 8u)) & 255u);
    vec3 p = positions.values[vi].xyz;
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
            if (!compiled.ok()) throw std::runtime_error("Reflection raster shader compilation failed");
            auto metadata = ext->load_raster(compiled);
            if (!metadata.valid()) throw std::runtime_error("Reflection raster shader load failed");
            _static_raster = std::make_unique<NativeRasterShader>(*ext, std::move(metadata));
            _primary_visibility = _gpu.create_image<uint32_t>(PixelStorage::INT2, resolution, 1u, false, true);
            _cube_visibility = _gpu.create_image<uint32_t>(PixelStorage::INT2,
                luisa::make_uint2(detail::probes::SIDE), 1u, false, true);
            _primary_depth = _gpu.create_depth_buffer(DepthFormat::D32, resolution);
            _cube_depth = _gpu.create_depth_buffer(DepthFormat::D32, luisa::make_uint2(detail::probes::SIDE));
            _shadow_visibility=_gpu.create_image<U>(PixelStorage::INT2,luisa::make_uint2(detail::DirectLighting::SIDE),1u,false,true);
            _shadow_depth=_gpu.create_depth_buffer(DepthFormat::D32,luisa::make_uint2(detail::DirectLighting::SIDE));
            _sun_visibility=_gpu.create_image<U>(PixelStorage::INT2,luisa::make_uint2(detail::DirectLighting::SUN_SIDE),1u,false,true);
            _sun_depth=_gpu.create_depth_buffer(DepthFormat::D32,luisa::make_uint2(detail::DirectLighting::SUN_SIDE));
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
                if(bindings[i].kind!=NativeShaderResourceKind::StructuredBuffer)
                    throw std::runtime_error("Unexpected static raster binding");
                switch(bindings[i].register_index){
                    case 0u:launcher.add_buffer_by_index(i,_scene.positions.view(),Usage::READ);break;
                    case 1u:launcher.add_buffer_by_index(i,_scene.triangle_indices.view(),Usage::READ);break;
                    case 2u:launcher.add_buffer_by_index(i,_scene.vertex_blocks.view(),Usage::READ);break;
                    default:throw std::runtime_error("Unexpected static raster buffer");
                }
            }
            launcher.add_uniform(camera);
            luisa::vector<RasterMesh> geometry;
            geometry.emplace_back(luisa::span<VertexBufferView const>{},
                U(_scene.triangle_count * 3u + 3u), 1u, 0u);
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
        void raster_capture(lcompute::Stream &stream,F3 p,U face)
        {
            static constexpr float forward[6][3] = {
                {1,0,0}, {-1,0,0}, {0,1,0}, {0,-1,0}, {0,0,1}, {0,0,-1}
            };
            static constexpr float right[6][3] = {
                {0,0,-1}, {0,0,1}, {1,0,0}, {1,0,0}, {1,0,0}, {-1,0,0}
            };
            static constexpr float up[6][3] = {
                {0,1,0}, {0,1,0}, {0,0,-1}, {0,0,1}, {0,1,0}, {0,1,0}
            };
            auto f = luisa::make_float3(forward[face][0], forward[face][1], forward[face][2]);
            auto r = luisa::make_float3(right[face][0], right[face][1], right[face][2]);
            auto u = luisa::make_float3(up[face][0], up[face][1], up[face][2]);
            draw(stream, _cube_visibility, _cube_depth, p, f, r, u,
                1.f, .0001f, detail::probes::SIDE, detail::probes::SIDE);
            _reflection_geometry.capture(stream,face);
        }

        MainShader make_main()
        {
            using namespace lcompute;using namespace detail::probes;
            return _gpu.compile<2>([&](ImageFloat output,Float3 eye,Float3 forward,Float3 right,Float3 up,
                Float tan_fov,Float mirror,UInt materials){
                auto xy=dispatch_id().xy(),size=dispatch_size().xy();
                auto uv=(make_float2(cast<float>(xy.x),cast<float>(xy.y))+.5f)/
                    make_float2(cast<float>(size.x),cast<float>(size.y));
                auto d=normalize(forward+tan_fov*((2.f*uv.x-1.f)*cast<float>(size.x)/cast<float>(size.y)*right+
                    (1.f-2.f*uv.y)*up));
                Float3 sky=_lighting.environment(),rgb=sky;
                auto [t,id]=primary_hit(xy,d,forward);
                if_(id!=INVALID,[&]{
                    auto p=eye+d*t;
                    auto n=normal(_scene,id,d,p);
                    Float3 gn=normalize(cross(_scene.field(id,1u).xyz(),_scene.field(id,2u).xyz()));
                    if_(dot(gn,d)>0.f,[&]{gn=-gn;});
                    auto albedo=geometry_color(id,p,materials);
                    auto direct=albedo*_lighting.irradiance(id,p,n,gn);
                    auto emission=_scene.field(id,4u).xyz();
                    rgb=direct+emission;
                    if_(mirror>0.f,[&]{
                        n=reflection_normal(n,gn,d);
                        auto l=normalize(2.f*dot(-d,n)*n+d);
                        auto f=fresnel(make_float3(mirror),dot(n,-d));
                        Float3 reflected=make_float3(0.f);
                        if_((dot(n,l)>0.f)&(dot(gn,l)>0.f),[&]{
                            auto q=_reflection_hits->read(xy.y*size.x+xy.x);
                            reflected=sky;
                            if_(q.x!=INVALID,[&]{
                                Float eps=max(1e-5f,1e-6f*max(abs(p.x),max(abs(p.y),abs(p.z))));
                                reflected=hit_radiance(q.x,p+gn*eps+l*as<float>(q.y),l,materials);
                            });
                        });
                        rgb=emission+direct*(1.f-f)+reflected*f;
                    });
                });
                output.write(xy,make_float4(safe_radiance(rgb,sky),1.f));
            });
        }

    public:
        Renderer(lcompute::Device &gpu,const GpuScene &scene,luisa::uint2 resolution,F3 probe_origin)
            : _gpu(gpu),_scene(scene),_lighting(scene),_reflection_geometry(scene),_probe_origin(probe_origin)
        {
            _reflection_hits=gpu.create_buffer<luisa::uint2>(size_t(resolution.x)*resolution.y);
            init_raster(resolution);
            _lighting.init(gpu,_shadow_visibility,_sun_visibility);
            _reflection_geometry.init(gpu,_cube_visibility);
            _raster=make_main();_trace_raster=make_trace();
        }

        Renderer(lcompute::Device &gpu,const GpuScene &scene,luisa::uint2 resolution)
            : Renderer(gpu,scene,resolution,(scene.scene_min+scene.scene_max)*.5f){}

        void render(lcompute::Stream &stream,const View &view,const Settings &settings,Image &output)
        {
            _lighting.update(stream,settings,[&](F3 eye,F3 f,F3 r,F3 u,float extent,float ortho,bool sun){
                auto &visibility=sun?_sun_visibility:_shadow_visibility;
                auto &depth=sun?_sun_depth:_shadow_depth;
                U side=sun?detail::DirectLighting::SUN_SIDE:detail::DirectLighting::SIDE;
                draw(stream,visibility,depth,eye,f,r,u,extent,.0001f,side,side,ortho);
            });
            if(_face<6u){
                raster_capture(stream,_probe_origin,_face);
                ++_face;
            }
            auto size=output.size();
            draw(stream,_primary_visibility,_primary_depth,view.position,view.forward,view.right,view.up,
                view.tan_half_fov,.0001f,size.x,size.y);
            if(settings.reflectivity>0.f)
                stream<<_trace_raster(view.position,view.forward,view.right,view.up,_probe_origin,
                    view.tan_half_fov,U(_face==6u)).dispatch(size);
            stream<<_raster(output,view.position,view.forward,view.right,view.up,
                view.tan_half_fov,settings.reflectivity,U(settings.model_materials)).dispatch(size);
        }
    };

}
