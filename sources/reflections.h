#pragma once

#include "sources/reference.h"
#include <luisa/backends/ext/native_shader_ext.h>
#include <luisa/runtime/event.h>
#include <imgui.h>
#include <array>
#include <algorithm>
#include <vector>
#include <bit>
#include <cstdlib>
#include <cstdio>
#include <unordered_map>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <optional>
#include <chrono>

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
        // Reflection ray spacing only; primary visibility and lighting stay full resolution.
        uint32_t motion_reflection_step=0u; // auto; 1, 2, 4, 8 select fixed modes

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
        int motion=s.motion_reflection_step==0u?0:s.motion_reflection_step==1u?1:
            s.motion_reflection_step==2u?2:s.motion_reflection_step==4u?3:4;
        if(ImGui::Combo("Moving reflections",&motion,"Auto (60 FPS target)\0Exact full resolution\0Balanced 2x2\0Fast 4x4\0Maximum speed 8x8\0")){
            static constexpr uint32_t steps[]={0u,1u,2u,4u,8u};
            s.motion_reflection_step=steps[motion];
            changed=true;
        }
        if(ImGui::IsItemHovered())ImGui::SetTooltip("Only while moving. Exact full-resolution reflections resume after settling.");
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

            // Project the face's direction basis onto the receiver normal
            // once, rather than rebuilding the face basis for every PCF tap.
            static Float3 plane_basis(UInt face,Float3 n)
            {
                Float3 result=make_float3(n.x,-n.z,-n.y);
                if_(face==1u,[&]{result=make_float3(-n.x,n.z,-n.y);});
                if_(face==2u,[&]{result=make_float3(n.y,n.x,n.z);});
                if_(face==3u,[&]{result=make_float3(-n.y,n.x,-n.z);});
                if_(face==4u,[&]{result=make_float3(n.z,n.x,-n.y);});
                if_(face==5u,[&]{result=make_float3(-n.z,-n.x,-n.y);});
                return result;
            }

            static auto coordinates(Float3 d)
            {
                Float3 a = abs(d);
                UInt f = 0u;
                Float2 uv=make_float2(0.f);
                if_((a.x >= a.y) & (a.x >= a.z), [&] {
                    uv=make_float2(-d.z,-d.y)/max(a.x,1e-20f);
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

            struct Surface {
                Float3 normal,geometric;
                Float u,v,area2;
                Bool front;
                UInt mesh;
            };

            static Surface surface(const GpuScene &scene,UInt id,Float3 dir,Float3 p,Bool need_smooth)
            {
                auto info=scene.triangle_indices->read(id);
                UInt base=scene.vertex_blocks->read(id/GpuScene::vertex_block_size),q=info.x;
                auto a=scene.positions->read(base+(q&255u)).xyz();
                auto e1=scene.positions->read(base+((q>>8u)&255u)).xyz()-a;
                auto e2=scene.positions->read(base+((q>>16u)&255u)).xyz()-a;
                auto g=cross(e1,e2);
                Float area2=dot(g,g),den=max(area2,1e-20f);
                Float3 gn=normalize(g);
                Bool front=dot(gn,dir)<=0.f;
                auto delta=p-a;
                Float u=clamp(dot(cross(delta,e2),g)/den,0.f,1.f);
                Float v=clamp(dot(cross(e1,delta),g)/den,0.f,1.f-u);
                Float3 n=gn;
                if_(need_smooth,[&]{
                    auto decode=[&](UInt k){
                        UInt q=scene.corner_normals->read(id*3u+k);
                        return make_float3(cast<float>(q&1023u),cast<float>((q>>10u)&1023u),
                            cast<float>((q>>20u)&1023u))*(2.f/1023.f)-1.f;
                    };
                    auto smooth=decode(UInt(0u))*(1.f-u-v)+decode(UInt(1u))*u+decode(UInt(2u))*v;
                    if_(dot(smooth,smooth)>1e-8f,[&]{
                        n=normalize(smooth);
                        if_(dot(n,gn)<0.f,[&]{n=-n;});
                    });
                });
                if_(!front,[&]{n=-n;gn=-gn;});
                return {n,gn,u,v,area2,front,info.y};
            }

        }

        // Reflection-only scene resources. Construct once from the same ordered
        // CPU triangles used to upload GpuScene; no duplicated triangle buffers.
        struct SceneData {
            lcompute::Buffer<luisa::uint4> wide_nodes;
            uint32_t wide_count=0u,wide_width=8u;
            static constexpr uint32_t wide_invalid=0xffffffffu,wide_leaf=0x80000000u;
            size_t bytes{};
            float extent{};
            // Fixed power-stratified quadrature of the original emissive triangles.
            // RGB flux includes the inverse triangle probability and sample count.
            static constexpr uint32_t direct_samples = 4u;
            struct DirectSample { luisa::float3 position{}, normal{}, flux{}; float area{}; };
            std::array<DirectSample,direct_samples> direct{};
            uint32_t direct_count=0u;

            // Static receiver sampling for direct environment visibility only.
            lcompute::Buffer<luisa::uint2> sky_receivers;
            lcompute::Buffer<uint32_t> sky_indices;
            lcompute::Buffer<luisa::float4> sky_points;
            uint32_t sky_count=0u;

            void build_sky_receivers(lcompute::Device &gpu,lcompute::Stream &stream,const Geometry &geometry)
            {
                // Small triangles share nearby, similarly oriented surface samples.
                // Large triangles get a subdivided barycentric lattice, so a floor
                // is never assigned a single constant visibility value.
                using Key=std::array<int64_t,8>;
                struct Hash {
                    size_t operator()(const Key &k) const noexcept {
                        size_t h=0;
                        for(auto v:k)h^=std::hash<int64_t>{}(v)+size_t(0x9e3779b9u)+(h<<6u)+(h>>2u);
                        return h;
                    }
                };
                using U=uint32_t;
                std::vector<luisa::uint2> receivers;
                std::vector<U> indices;
                std::vector<luisa::float4> points;
                float spacing=std::max(extent/160.f,.015f);
                constexpr U target=262144u;
                for(U attempt=0;attempt<5u;++attempt){
                    receivers.clear();indices.clear();points.clear();
                    receivers.reserve(geometry.triangles.size());
                    std::unordered_map<Key,U,Hash> samples;
                    samples.reserve(target);
                    const float cell=spacing*.5f,plane=std::max(spacing*.04f,1e-5f);
                    auto sample=[&](V p,V n,U mesh,const std::array<int64_t,3> &normal_key){
                        V q=sub(p,geometry.lo);
                        // Position and plane quantization are distinct: parallel
                        // opposing surfaces or nearby thin walls should not merge.
                        Key key={int64_t(std::floor(q[0]/cell)),int64_t(std::floor(q[1]/cell)),
                            int64_t(std::floor(q[2]/cell)),normal_key[0],normal_key[1],normal_key[2],
                            int64_t(std::round(dot(q,n)/plane)),int64_t(mesh)};
                        U id=U(points.size()/2u);
                        auto [it,inserted]=samples.try_emplace(key,id);
                        if(!inserted)return it->second;
                        points.push_back(luisa::make_float4(p[0],p[1],p[2],0.f));
                        points.push_back(luisa::make_float4(n[0],n[1],n[2],0.f));
                        return id;
                    };
                    bool retry=false;
                    for(const auto &t:geometry.triangles){
                        auto e1=sub(t.b,t.a),e2=sub(t.c,t.a),e3=sub(t.c,t.b);
                        auto g=cross(e1,e2);
                        float len=std::sqrt(dot(g,g));
                        V n=len>1e-20f?scale(g,1.f/len):V{0.f,1.f,0.f};
                        const auto center=t.center();
                        const std::array<int64_t,3> normal_key{
                            int64_t(std::round(n[0]*8.f)),int64_t(std::round(n[1]*8.f)),
                            int64_t(std::round(n[2]*8.f))};
                        float edge=std::sqrt(std::max({dot(e1,e1),dot(e2,e2),dot(e3,e3)}));
                        U grid=edge<=spacing?0u:U(std::clamp(std::ceil(edge/spacing),2.f,48.f));
                        if(grid==0u){
                            receivers.push_back(luisa::make_uint2(sample(center,n,t.mesh_id,normal_key),0u));
                        }else{
                            receivers.push_back(luisa::make_uint2(U(indices.size()),grid));
                            for(U y=0;y<=grid;++y)for(U x=0;x<=grid;++x){
                                float u=float(x)/float(grid),v=float(y)/float(grid)*(1.f-u);
                                auto p=add(t.a,add(scale(e1,u),scale(e2,v)));
                                // Keep edge samples on the originating triangle.
                                p=add(scale(p,.999f),scale(center,.001f));
                                indices.push_back(sample(p,n,t.mesh_id,normal_key));
                            }
                        }
                        if(attempt<4u&&points.size()/2u>target){retry=true;break;}
                    }
                    if(!retry)break;
                    spacing*=1.6f;
                }
                sky_count=U(points.size()/2u);
                if(receivers.empty())receivers.push_back(luisa::make_uint2(0u));
                if(indices.empty())indices.push_back(0u);
                if(points.empty())points.resize(2u);
                sky_receivers=gpu.create_buffer<luisa::uint2>(receivers.size());
                sky_indices=gpu.create_buffer<U>(indices.size());
                sky_points=gpu.create_buffer<luisa::float4>(points.size());
                stream<<sky_receivers.copy_from(receivers.data())<<sky_indices.copy_from(indices.data())
                    <<sky_points.copy_from(points.data())<<lcompute::synchronize();
                bytes+=receivers.size()*sizeof(receivers[0])+indices.size()*sizeof(indices[0])+points.size()*sizeof(points[0]);
                std::fprintf(stderr,"[sky] %u surface samples | spacing %.3f | %zu lattice references\n",
                    sky_count,spacing,indices.size());
            }

            // Collapse the SAH tree into quantized BVH4 or BVH8 groups.
            // Triangle IDs are unchanged: raster, reference and probes share them.
            void build_wide(lcompute::Device &gpu,lcompute::Stream &stream,const Geometry &geometry)
            {
                using U=uint32_t;
                if(const char *v=std::getenv("LUILLUMINATION_BVH_WIDTH"))
                    wide_width=(*v=='4')?4u:8u;
                U stride=2u+3u*(wide_width/4u);
                std::vector<luisa::uint4> words;
                auto bits=[](float v){return std::bit_cast<U>(v);};
                auto area=[](const Node &n){
                    auto d=sub(n.hi,n.lo);return double(d[0])*d[1]+double(d[1])*d[2]+double(d[2])*d[0];
                };
                auto emit=[&](auto &&self,U root)->U{
                    U group=U(words.size()/stride);
                    words.resize(words.size()+stride,luisa::make_uint4(0u));
                    std::array<U,8> frontier{};
                    U count=1u;frontier[0]=root;
                    while(count<wide_width){
                        U choice=wide_invalid;double best=-1.;
                        for(U k=0;k<count;++k){
                            const auto &n=geometry.nodes[frontier[k]];
                            if(!n.count&&area(n)>best){choice=k;best=area(n);}
                        }
                        if(choice==wide_invalid)break;
                        U left=frontier[choice]+1u,right=geometry.nodes[left].escape;
                        for(U k=count;k>choice+1u;--k)frontier[k]=frontier[k-1u];
                        frontier[choice]=left;frontier[choice+1u]=right;++count;
                    }
                    const auto &parent=geometry.nodes[root];
                    V base{},step{};
                    for(U a=0;a<3;++a){
                        double pad=std::max(1e-7,(std::abs(double(parent.lo[a]))+std::abs(double(parent.hi[a])))*2e-6);
                        base[a]=std::nextafter(float(double(parent.lo[a])-pad),-INFINITY);
                        step[a]=std::nextafter(float((double(parent.hi[a])+pad-double(base[a]))/255.),INFINITY);
                    }
                    size_t address=size_t(group)*stride;
                    // The previously unused fourth words identify the corresponding
                    // original binary subtree. No additional storage or hierarchy.
                    words[address]=luisa::make_uint4(bits(base[0]),bits(base[1]),bits(base[2]),root);
                    words[address+1u]=luisa::make_uint4(bits(step[0]),bits(step[1]),bits(step[2]),parent.escape);
                    for(U k=0;k<wide_width;++k){
                        U ref=wide_invalid,ql=0u,qh=0u;
                        if(k<count){
                            const auto &n=geometry.nodes[frontier[k]];
                            for(U a=0;a<3;++a){
                                double x=(double(n.lo[a])-base[a])/step[a],y=(double(n.hi[a])-base[a])/step[a];
                                ql|=U(std::clamp(std::floor(x)-1.,0.,255.))<<(8u*a);
                                qh|=U(std::clamp(std::ceil(y)+1.,0.,255.))<<(8u*a);
                            }
                            ref=n.count?(wide_leaf|(n.count<<24u)|n.first):self(self,frontier[k]);
                        }
                        U block=2u+(k/4u)*3u,lane=k%4u;
                        words[address+block][lane]=ref;
                        words[address+block+1u][lane]=ql;
                        words[address+block+2u][lane]=qh;
                    }
                    return group;
                };
                emit(emit,0u);
                wide_count=U(words.size()/stride);
                wide_nodes=gpu.create_buffer<luisa::uint4>(words.size());
                stream<<wide_nodes.copy_from(words.data())<<lcompute::synchronize();
                bytes+=words.size()*sizeof(words[0]);
                std::fprintf(stderr,"[reflection BVH%u] %u groups | %.2f MiB quantized bounds\n",
                    wide_width,wide_count,double(words.size()*sizeof(words[0]))/1048576.);
            }

            void build_direct(const Geometry &geometry)
            {
                const auto &light_ids=geometry.lights;
                std::vector<float> cdf;
                double sum=0.0;
                for(uint32_t id: light_ids){
                    const auto &t=geometry.triangles[id];
                    auto n=cross(sub(t.b,t.a),sub(t.c,t.a));
                    double area=.5*std::sqrt(double(dot(n,n)));
                    sum+=area*double(.2126f*t.emission[0]+.7152f*t.emission[1]+.0722f*t.emission[2]);
                    cdf.push_back(float(sum));
                }
                if(sum>0.0){for(auto &v:cdf)v=float(double(v)/sum);cdf.back()=1.f;}
                if(sum>0.0 && !light_ids.empty()){
                    direct_count=0u;
                    for(uint32_t k=0;k<direct_samples;++k){
                        float u=(float(k)+.5f)/float(direct_samples);
                        size_t j=std::min(size_t(std::upper_bound(cdf.begin(),cdf.end(),u)-cdf.begin()),light_ids.size()-1u);
                        const auto &t=geometry.triangles[light_ids[j]];
                        auto e1=sub(t.b,t.a),e2=sub(t.c,t.a),gn=cross(e1,e2);
                        float twice_area=std::sqrt(dot(gn,gn));
                        float probability=cdf[j]-(j?cdf[j-1u]:0.f);
                        if(twice_area<=1e-12f||probability<=0.f)continue;
                        float a=std::sqrt((float(k)+.5f)/float(direct_samples));
                        float b=float((k*3u+1u)%direct_samples+.5f)/float(direct_samples);
                        auto p=add(t.a,add(scale(e1,a*(1.f-b)),scale(e2,a*b)));
                        auto n=scale(gn,1.f/twice_area);
                        auto flux=scale(t.emission,.5f*twice_area/(probability*float(direct_samples)));
                        direct[direct_count++]={luisa::make_float3(p[0],p[1],p[2]),luisa::make_float3(n[0],n[1],n[2]),
                            luisa::make_float3(flux[0],flux[1],flux[2]),.5f*twice_area/(probability*float(direct_samples))};
                    }
                }
            }

            SceneData(lcompute::Device &gpu,lcompute::Stream &stream,const GpuScene &scene,const Geometry &geometry)
                : extent(scene.extent)
            {
                build_wide(gpu,stream,geometry);
                build_sky_receivers(gpu,stream,geometry);
                build_direct(geometry);
            }
        };

        class DirectLighting
        {
            using F3=luisa::float3;
            using F4=luisa::float4;
            using U=uint32_t;
            const GpuScene &_scene;
            const SceneData &_acceleration;
            lcompute::Image<float> _depth;
            const lcompute::Image<U> *_sun_raster=nullptr;
            lcompute::Buffer<luisa::float2> _sky;
            lcompute::Shader1D<U> _copy;
            lcompute::Shader1D<> _prepare_sky_pattern;
            lcompute::Buffer<F4> _sky_pattern;
            lcompute::Shader1D<U> _prepare_sky_receivers;
            lcompute::Buffer<F4> _sky_receiver_frames;
            lcompute::Shader1D<> _bake_sky;
            lcompute::Shader1D<U> _reduce_sky;
            lcompute::Buffer<float> _sky_ray_results;
            U _next=0u,_sky_next=0u;
            bool _sun_ready=false;
            bool _pattern_ready=false;
            float _azimuth=-1000.f,_elevation=-1000.f;
            F3 _sun_f{},_sun_r{},_sun_u{};

            static lcompute::Float3 constant(F3 p)
            {return lcompute::make_float3(p.x,p.y,p.z);}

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

            lcompute::Float sun_visibility(lcompute::Float3 p,lcompute::Float3 gn,
                lcompute::Float3 f,lcompute::Float3 r,lcompute::Float3 u)
            {
                using namespace lcompute;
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
                Int cx=cast<int>(cell.x),cy=cast<int>(cell.y);
                auto offset=cell-pixel;
                auto compare=[&](Int x,Int y,Float dx,Float dy){
                    auto q=(*_sun_raster)->read(make_uint2(cast<U>(x),cast<U>(y)));
                    Float stored=ite(q.x!=0xffffffffu,as<float>(q.y),1e30f);
                    return ite(depth+dot(make_float2(dx,dy),slopes)<=stored+bias()*3.f,1.f,0.f);
                };
                // The normal case is wholly inside the shadow map. Perform the
                // same nine receiver-plane-corrected comparisons without nine
                // divergent address/weight tests. The boundary path preserves
                // the previous outside-map-visible behavior.
                Bool interior=(cx>=1)&(cy>=1)&(cx<int(SUN_SIDE)-1)&(cy<int(SUN_SIDE)-1);
                if_(interior,[&]{
                    Float3 dx=make_float3(offset.x-1.f,offset.x,offset.x+1.f);
                    auto wx=max(make_float3(0.f),1.5f-abs(dx));
                    for(auto j:dynamic_range(3u)){
                        Int y=cy+cast<int>(j)-1;
                        Float dy=offset.y+cast<float>(j)-1.f;
                        Float wy=max(0.f,1.5f-abs(dy));
                        for(U i=0u;i<3u;++i){
                            Float w=wx[i]*wy;
                            value+=compare(cx+int(i)-1,y,dx[i],dy)*w;
                            weights+=w;
                        }
                    }
                }).else_([&]{
                    for(auto j:dynamic_range(3u)){
                        Int y=cy+cast<int>(j)-1;
                        Float dy=offset.y+cast<float>(j)-1.f;
                        Float wy=max(0.f,1.5f-abs(dy));
                        for(auto i:dynamic_range(3u)){
                            Int x=cx+cast<int>(i)-1;
                            Float dx=offset.x+cast<float>(i)-1.f;
                            Float w=max(0.f,1.5f-abs(dx))*wy;
                            Float visible=1.f;
                            if_((w>0.f)&(x>=0)&(y>=0)&(x<int(SUN_SIDE))&(y<int(SUN_SIDE)),[&]{
                                visible=compare(x,y,dx,dy);
                            });
                            value+=visible*w;weights+=w;
                        }
                    }
                });
                return value/max(weights,1e-6f);
            }

            lcompute::Float sky_sample_value(lcompute::UInt sample,lcompute::Bool front)
            {
                using namespace lcompute;
                auto q=_sky->read(sample);
                return ite(front,q.x,q.y);
            }

            lcompute::Float sky_visibility(lcompute::UInt id,const probes::Surface &surface)
            {
                using namespace lcompute;
                auto desc=_acceleration.sky_receivers->read(id);
                auto front=surface.front;
                Float value=0.f;
                if_(desc.y==0u,[&]{value=sky_sample_value(desc.x,front);})
                    .else_([&]{
                        auto u=surface.u,v=surface.v;
                        Float2 q=make_float2(u,clamp(v/max(1.f-u,1e-6f),0.f,1.f))*cast<float>(desc.y);
                        auto cell=floor(q),frac=q-cell;
                        UInt x=min(cast<U>(cell.x),desc.y),y=min(cast<U>(cell.y),desc.y);
                        for(U k=0;k<4u;++k){
                            UInt ix=min(x+(k&1u),desc.y),iy=min(y+(k>>1u),desc.y);
                            Float w=(k&1u?frac.x:1.f-frac.x)*(k&2u?frac.y:1.f-frac.y);
                            if_(w>0.f,[&]{
                                UInt sample=_acceleration.sky_indices->read(desc.x+iy*(desc.y+1u)+ix);
                                value+=sky_sample_value(sample,front)*w;
                            });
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
                    auto [face,uv]=coordinates(v);
                    auto pixel=(uv*.5f+.5f)*float(SIDE)-.5f;
                    auto cell=floor(pixel),frac=pixel-cell;
                    auto basis=plane_basis(face,gn);
                    Float plane=dot(v,gn);
                    Float tolerance=max(bias()*4.f,len*.0005f);
                    UInt atlas_x=face*SIDE,atlas_y=index*SIDE;
                    for(U k=0;k<4u;++k){
                        Int x=cast<int>(cell.x)+int(k&1u),y=cast<int>(cell.y)+int(k>>1u);
                        UInt ix=cast<U>(clamp(x,0,int(SIDE-1u))),iy=cast<U>(clamp(y,0,int(SIDE-1u)));
                        Float w=(k&1u?frac.x:1.f-frac.x)*(k&2u?frac.y:1.f-frac.y);
                        if_(w>0.f,[&]{
                            Float stored=_depth->read(make_uint2(atlas_x+ix,atlas_y+iy)).x;
                            // The largest possible plane correction uses |den|>.02.
                            // Empty texels cannot occlude any finite expected depth
                            // within this conservative bound.
                            if_((stored==1e30f)&(max(len,abs(plane)*50.f)<1e29f),[&]{
                                result+=w;
                            }).else_([&]{
                                Float u=(cast<float>(ix)+.5f)*2.f/float(SIDE)-1.f;
                                Float wv=(cast<float>(iy)+.5f)*2.f/float(SIDE)-1.f;
                                Float den=(basis.x+basis.y*u+basis.z*wv)/sqrt(1.f+u*u+wv*wv);
                                Float expected=len;
                                if_(abs(den)>.02f,[&]{expected=max(0.f,plane/den);});
                                result+=ite(expected<=stored+tolerance,1.f,0.f)*w;
                            });
                        });
                    }
                });
                return result;
            }


        public:
            static constexpr U SIDE=512u,SUN_SIDE=2048u,SKY_SPP=64u,SKY_BATCH=128u,SKY_MOVING_BATCH=64u;
            DirectLighting(const GpuScene &scene,const SceneData &acceleration):_scene(scene),_acceleration(acceleration){}
            static F3 face_axis(U face,U axis)
            {
                static constexpr float basis[6][3][3]={
                    {{1,0,0},{0,0,-1},{0,1,0}},{{-1,0,0},{0,0,1},{0,1,0}},
                    {{0,1,0},{1,0,0},{0,0,-1}},{{0,-1,0},{1,0,0},{0,0,1}},
                    {{0,0,1},{1,0,0},{0,1,0}},{{0,0,-1},{-1,0,0},{0,1,0}}
                };
                return luisa::make_float3(basis[face][axis][0],basis[face][axis][1],basis[face][axis][2]);
            }

            void init(lcompute::Device &gpu,lcompute::Stream &stream,const lcompute::Image<U> &raster,const lcompute::Image<U> &sun_raster)
            {
                using namespace lcompute;
                // Store the unchanged FP32 shadow samples in a spatial atlas.
                // Four adjacent PCF reads use image locality, and the fused
                // shader no longer consumes a storage-buffer descriptor here.
                _depth=gpu.create_image<float>(PixelStorage::FLOAT1,
                    luisa::make_uint2(_acceleration.direct_count?6u*SIDE:1u,
                        std::max(_acceleration.direct_count*SIDE,1u)));
                _sun_raster=&sun_raster;
                _sky=gpu.create_buffer<luisa::float2>(std::max(_acceleration.sky_count,1u));
                _sky_ray_results=gpu.create_buffer<float>(SKY_BATCH*2u*SKY_SPP);
                _sky_pattern=gpu.create_buffer<F4>(SKY_SPP);
                _sky_receiver_frames=gpu.create_buffer<F4>(SKY_BATCH*4u);
                _prepare_sky_pattern=gpu.compile<1>([&]{
                    UInt k=dispatch_id().x;
                    Float s=(cast<float>(k)+.5f)/float(SKY_SPP);
                    Float u=s*s,phi=2.f*probes::PI*probes::radical_inverse(k);
                    _sky_pattern->write(k,make_float4(s*cos(phi),s*sin(phi),sqrt(1.f-u),2.f*s));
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
                        _depth->write(make_uint2((map%6u)*SIDE+i%SIDE,(map/6u)*SIDE+i/SIDE),make_float4(z,0.f,0.f,0.f));
                    });
                }
                // Cosine-weighted hemisphere visibility. The same escape test as
                // the reference tracer, but terminated at the very first hit.
                // No emissive contribution or bounced radiance is ever stored.
                // One invocation per ray, instead of serializing 128
                // independent traversals inside each receiver invocation.
                // Every receiver shares one frame across both hemispheres.
                // Reversing the normal reverses the tangent, but not the bitangent.
                _prepare_sky_receivers=gpu.compile<1>([&](UInt start){
                    UInt i=dispatch_id().x,source=(start+i)*2u;
                    auto p=_acceleration.sky_points->read(source).xyz();
                    auto gn=_acceleration.sky_points->read(source+1u).xyz();
                    Float eps=max(1e-5f,1e-7f*max(abs(p.x),max(abs(p.y),abs(p.z))));
                    Float3 axis=make_float3(0.f,1.f,0.f);
                    if_(abs(gn.y)>.9f,[&]{axis=make_float3(1.f,0.f,0.f);});
                    auto tangent=normalize(cross(axis,gn));
                    auto bitangent=cross(gn,tangent);
                    auto front_origin=p+gn*eps,back_origin=p-gn*eps;
                    _sky_receiver_frames->write(i*4u,make_float4(front_origin,back_origin.x));
                    _sky_receiver_frames->write(i*4u+1u,make_float4(gn,back_origin.y));
                    _sky_receiver_frames->write(i*4u+2u,make_float4(tangent,back_origin.z));
                    _sky_receiver_frames->write(i*4u+3u,make_float4(bitangent,0.f));
                });
                _bake_sky=gpu.compile<1>([&]{
                    UInt index=dispatch_id().x;
                    UInt i=index/(2u*SKY_SPP);
                    UInt side=(index/SKY_SPP)%2u,k=index%SKY_SPP;
                    auto position=_sky_receiver_frames->read(i*4u);
                    auto normal=_sky_receiver_frames->read(i*4u+1u);
                    auto tangent=_sky_receiver_frames->read(i*4u+2u);
                    auto b=_sky_receiver_frames->read(i*4u+3u).xyz();
                    auto origin=ite(side==0u,position.xyz(),make_float3(position.w,normal.w,tangent.w));
                    auto n=ite(side==0u,normal.xyz(),-normal.xyz());
                    auto t=ite(side==0u,tangent.xyz(),-tangent.xyz());
                    auto sample=_sky_pattern->read(k);
                    auto d=normalize(t*sample.x+b*sample.y+n*sample.z);
                    auto hit=reference_trace(_scene,origin,d,1e30f,true);
                    _sky_ray_results->write(index,ite(hit.second==0xffffffffu,sample.w,0.f));
                });
                // Keep the original sample weights and summation order.
                _reduce_sky=gpu.compile<1>([&](UInt start){
                    UInt i=dispatch_id().x,base=i*2u*SKY_SPP;
                    Float front=0.f,back=0.f;
                    for(auto k:dynamic_range(SKY_SPP)){
                        front+=_sky_ray_results->read(base+k);
                        back+=_sky_ray_results->read(base+SKY_SPP+k);
                    }
                    _sky->write(start+i,make_float2(front,back)/float(SKY_SPP));
                });
            }

            static bool active_color(const std::array<float,3> &color)
            {
                return color[0]!=0.f||color[1]!=0.f||color[2]!=0.f;
            }
            static bool needs_sun(const Settings &s)
            {
                return s.sun_enabled&&s.sun_strength>0.f&&active_color(s.sun_color);
            }
            static bool needs_sky(const Settings &s)
            {
                return s.sky_enabled&&s.environment>0.f&&active_color(s.sky_color);
            }
            bool pending(const Settings &s) const
            {
                return (needs_sun(s)&&(!_sun_ready||s.sun_azimuth!=_azimuth||s.sun_elevation!=_elevation))||
                    _next<6u*_acceleration.direct_count||
                    (needs_sky(s)&&_sky_next<_acceleration.sky_count);
            }

            template<typename Draw>
            bool update(lcompute::Stream &stream,const Settings &settings,Draw draw,bool bake,bool moving)
            {
                const bool need_sun=needs_sun(settings),need_sky=needs_sky(settings);
                if(settings.sun_azimuth!=_azimuth||settings.sun_elevation!=_elevation){
                    _azimuth=settings.sun_azimuth;_elevation=settings.sun_elevation;
                    sun_basis(_azimuth,_elevation);
                    _sun_ready=false;
                }
                // The caller already compares Settings for cached output.
                // This function reports only newly published bake data.
                if(!bake)return false;
                if(need_sun&&!_sun_ready){
                    auto eye=center()-_sun_f*(2.f*radius());
                    draw(eye,_sun_f,_sun_r,_sun_u,radius(),4.f*radius(),true);
                    _sun_ready=true;
                    return true;
                }
                if(_next<6u*_acceleration.direct_count){
                    U map=_next++,face=map%6u;
                    auto f=face_axis(face,0u),r=face_axis(face,1u),u=face_axis(face,2u);
                    auto eye=_acceleration.direct[map/6u].position;
                    draw(eye,f,r,u,1.f,0.f,false);stream<<_copy(map).dispatch(SIDE*SIDE);
                    return _next==6u*_acceleration.direct_count;
                }
                if(need_sky&&_sky_next<_acceleration.sky_count){
                    if(!_pattern_ready){
                        stream<<_prepare_sky_pattern().dispatch(SKY_SPP);
                        _pattern_ready=true;
                    }
                    U count=std::min(moving?SKY_MOVING_BATCH:SKY_BATCH,_acceleration.sky_count-_sky_next);
                    stream<<_prepare_sky_receivers(_sky_next).dispatch(count)
                        <<_bake_sky().dispatch(count*2u*SKY_SPP)
                        <<_reduce_sky(_sky_next).dispatch(count);
                    _sky_next+=count;
                    return _sky_next==_acceleration.sky_count;
                }
                return false;
            }

            U submitted_shadow_faces() const{return _next;}
            U total_shadow_faces() const{return 6u*_acceleration.direct_count;}
            U submitted_sky_receivers() const{return _sky_next;}
            U total_sky_receivers() const{return _acceleration.sky_count;}

            // The same ordered stream writes the baked maps before shading.
            // Their publication state and light parameters are dispatch uniforms,
            // not per-pixel storage-buffer reads or separate update kernels.
            struct Uniforms {
                F3 sun,sky,f,r,u;
                U valid;
            };
            Uniforms uniforms(const Settings &settings) const
            {
                auto color=[](const std::array<float,3> &v){return luisa::make_float3(v[0],v[1],v[2]);};
                auto sun=color(settings.sun_color)*(settings.sun_enabled?settings.sun_strength:0.f);
                auto sky=color(settings.sky_color)*(settings.sky_enabled?settings.environment:0.f);
                auto nonzero=[](F3 c){return c.x!=0.f||c.y!=0.f||c.z!=0.f;};
                U valid=(_sun_ready&&nonzero(sun)?1u:0u)|
                    (_acceleration.sky_count&&_sky_next==_acceleration.sky_count&&nonzero(sky)?2u:0u)|
                    (_acceleration.direct_count&&_next==6u*_acceleration.direct_count?4u:0u);
                return {sun,sky,_sun_f,_sun_r,_sun_u,valid};
            }

            struct State {
                lcompute::Float3 sun,sky,f,r,u;
                lcompute::Bool sun_valid,sky_valid,emit_valid;
            };

            static State state(lcompute::Float3 sun,lcompute::Float3 sky,
                lcompute::Float3 f,lcompute::Float3 r,lcompute::Float3 u,lcompute::UInt valid)
            {
                return {sun,sky,f,r,u,(valid&1u)!=0u,(valid&2u)!=0u,(valid&4u)!=0u};
            }

            // All values are incident irradiance / pi, ready for multiplication
            // by the receiver's diffuse albedo. Sun strength is normal irradiance.
            static lcompute::Bool has_light(const State &lights)
            {
                return lights.sun_valid|lights.sky_valid|lights.emit_valid;
            }

            lcompute::Float3 irradiance(lcompute::UInt id,lcompute::Float3 p,
                const probes::Surface &surface,const State &lights)
            {
                using namespace lcompute;
                auto n=surface.normal,gn=surface.geometric;
                Float3 incoming=make_float3(0.f);
                if_(lights.sun_valid,[&]{
                    auto l=-lights.f;
                    Float cosine=max(dot(n,l),0.f);
                    if_((cosine>0.f)&(dot(gn,l)>0.f),[&]{
                        incoming+=lights.sun*(cosine*sun_visibility(p,gn,lights.f,lights.r,lights.u)/probes::PI);
                    });
                });
                if(_acceleration.sky_count)if_(lights.sky_valid,[&]{
                    incoming+=lights.sky*sky_visibility(id,surface);
                });
                if(_acceleration.direct_count)if_(lights.emit_valid,[&]{
                    for(auto k:dynamic_range(_acceleration.direct_count)){
                        // Only four immutable power-stratified sources exist.
                        // Select literal values, not three dependent buffer reads.
                        Float3 source=constant(_acceleration.direct[0].position);
                        Float3 sn=constant(_acceleration.direct[0].normal);
                        Float3 flux=constant(_acceleration.direct[0].flux);
                        Float area=_acceleration.direct[0].area;
                        for(U j=1u;j<_acceleration.direct_count;++j){
                            const auto &v=_acceleration.direct[j];
                            if_(k==j,[&]{
                                source=constant(v.position);sn=constant(v.normal);
                                flux=constant(v.flux);area=v.area;
                            });
                        }
                        auto d=source-p;
                        Float d2=dot(d,d);
                        Float nd=dot(n,d),gd=dot(gn,d);
                        if_((d2>bias()*bias())&(nd>0.f)&(gd>0.f),[&]{
                            Float sd=abs(dot(sn,d));
                            if_(sd>0.f,[&]{
                                Float visibility=source_visibility(source,p,gn,k);
                                if_(visibility>0.f,[&]{
                                    Float inv=1.f/sqrt(max(d2,1e-12f));
                                    Float c=nd*inv,e=sd*inv;
                                    incoming+=flux*(c*e*visibility/
                                        (probes::PI*max(d2+area/probes::PI,bias()*bias())));
                                });
                            });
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
            static constexpr U INVALID=probes::INVALID;
            const GpuScene &_scene;
            const SceneData &_acceleration;
            lcompute::Image<U> _ids;
            lcompute::Shader1D<U> _capture;

        public:
            ReflectionGeometry(const GpuScene &scene,const SceneData &acceleration):_scene(scene),_acceleration(acceleration){}

            void init(lcompute::Device &gpu,const lcompute::Image<U> &visibility)
            {
                using namespace lcompute;
                _ids=gpu.create_image<U>(PixelStorage::INT1,luisa::make_uint2(SIDE*6u,SIDE));
                _capture=gpu.compile<1>([&,visibility=&visibility](UInt face){
                    UInt i=dispatch_id().x;
                    auto q=(*visibility)->read(make_uint2(i%SIDE,i/SIDE));
                    Float t=as<float>(q.y);
                    Bool valid=(q.x<_scene.triangle_count)&finite_scalar(t)&(t>0.f)&(t<1e29f);
                    _ids->write(make_uint2(face*SIDE+i%SIDE,i/SIDE),make_uint4(ite(valid,q.x,INVALID),0u,0u,0u));
                });
            }

            void capture(lcompute::Stream &stream,U face)
            {
                stream<<_capture(face).dispatch(SIDE*SIDE);
            }

            lcompute::UInt hint(lcompute::Float3 d,lcompute::UInt ready_faces)
            {
                using namespace lcompute;using namespace probes;
                auto [face,uv]=coordinates(d);
                UInt id=INVALID;
                if_(face<ready_faces,[&]{
                    auto cell=clamp(floor((uv*.5f+.5f)*float(SIDE)),make_float2(0.f),make_float2(float(SIDE-1u)));
                    id=_ids->read(make_uint2(face*SIDE+cast<U>(cell.x),cast<U>(cell.y))).x;
                });
                return id;
            }

            // Closest-hit query on the existing scene BVH. A captured triangle
            // is only a distance hint; it never replaces the occlusion query.
            // Precompute reciprocal direction and watertight ray-space transform
            // once per ray, instead of dividing at each box / triangle.
            template<typename Hint>
            auto trace_exact(lcompute::UInt receiver,lcompute::UInt previous_id,
                lcompute::Float3 origin,lcompute::Float3 direction,Hint hint)
            {
                using namespace lcompute;
                Float best=1e30f;UInt hit=INVALID;
                Bool3 parallel=abs(direction)<make_float3(1e-20f);
                Float3 inverse=make_float3(0.f);
                for(U a=0u;a<3u;++a)if_(!parallel[a],[&]{inverse[a]=1.f/direction[a];});
                UInt kz=0u;
                if_(abs(direction.y)>abs(direction.x),[&]{kz=1u;});
                if_(abs(direction.z)>abs(direction[kz]),[&]{kz=2u;});
                UInt kx=ite(kz==2u,0u,kz+1u),ky=ite(kz==0u,2u,kz-1u);
                if_(direction[kz]<0.f,[&]{UInt q=kx;kx=ky;ky=q;});
                Float sx=direction[kx]/direction[kz],sy=direction[ky]/direction[kz],sz=1.f/direction[kz];
                auto project=[&](Float3 p){
                    Float z=p[kz];return make_float3(p[kx]-sx*z,p[ky]-sy*z,z*sz);
                };
                auto edge=[](Float a,Float b,Float c,Float d){
                    Float cd=c*d;return fma(a,b,-cd)+fma(-c,d,cd);
                };
                // The leaf's triangle IDs are contiguous in the existing
                // compressed vertex layout. Hoist the dependent block-base read.
                auto test_with_base=[&](UInt id,UInt base){
                    if_((id!=receiver)&(id<U(_scene.triangle_count)),[&]{
                        UInt q=_scene.triangle_indices->read(id).x;
                        auto a=project(_scene.positions->read(base+(q&255u)).xyz()-origin);
                        auto b=project(_scene.positions->read(base+((q>>8u)&255u)).xyz()-origin);
                        auto c=project(_scene.positions->read(base+((q>>16u)&255u)).xyz()-origin);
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
                auto test=[&](UInt id){
                    if_((id!=receiver)&(id<U(_scene.triangle_count)),[&]{
                        test_with_base(id,_scene.vertex_blocks->read(id/GpuScene::vertex_block_size));
                    });
                };
                // A previous-frame ID is only a candidate, never an accepted
                // visibility result. If it misses, use the geometry cubemap.
                if_(previous_id!=INVALID,[&]{test(previous_id);});
                if_(hit==INVALID,[&]{
                    auto candidate_id=hint();
                    if_((candidate_id!=INVALID)&(candidate_id!=previous_id),[&]{test(candidate_id);});
                });
                // This triangle was already tested against this exact ray.
                // Its distance has already tightened best; revisiting it cannot improve it.
                UInt tested_hit=hit;
                auto test_leaf=[&](UInt first,UInt count){
                    UInt block=first/GpuScene::vertex_block_size;
                    UInt base=_scene.vertex_blocks->read(block),other=base;
                    // Current source BVH leaves contain at most four triangles.
                    // Handle a block boundary without repeating reads per triangle.
                    UInt end=first+count;
                    if_((end-1u)/GpuScene::vertex_block_size!=block,[&]{
                        other=_scene.vertex_blocks->read((end-1u)/GpuScene::vertex_block_size);
                    });
                    for(auto id:dynamic_range(first,end))if_(id!=tested_hit,[&]{
                        test_with_base(id,ite(id/GpuScene::vertex_block_size==block,base,other));
                    });
                };
                // A short per-ray stack reduces local-memory pressure. If a
                // particular group would exceed it, finish just that original
                // binary subtree and resume the already-pending siblings.
                auto finish_subtree=[&](UInt root,UInt stop){
                    UInt node=root;
                    loop([&]{
                        if_(node>=stop,[&]{break_();});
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
                                test_leaf(meta.y,meta.z);
                                node=meta.x;
                            });
                        }).else_([&]{node=meta.x;});
                    });
                };
                // Four child slabs evaluated in parallel; BVH8 contains two
                // such blocks. Near-first ordering tightens the closest interval
                // before visiting distant siblings.
                // Store each pending child and its distance together. A pop
                // now performs one indexed local-memory access, not two.
                constexpr U STACK_CAPACITY=12u;
                ArrayVar<luisa::uint2,STACK_CAPACITY> stack;
                // These slots have compile-time indices. Keep them as scalar
                // DSL locals, rather than dynamically addressable arrays.
                std::array<UInt,8> refs;
                std::array<Float,8> distances;
                UInt sp=0u,group=0u;
                const U width=_acceleration.wide_width,stride=2u+3u*(width/4u);
                loop([&]{
                    if_(group==INVALID,[&]{break_();});
                    UInt next=INVALID;
                    if_((group&SceneData::wide_leaf)!=0u,[&]{
                        UInt first=group&0x00ffffffu,count=(group>>24u)&127u;
                        test_leaf(first,count);
                    }).else_([&]{
                        UInt address=group*stride;
                        UInt child_count=0u,first_live=INVALID;
                        Float first_live_t=1e30f,last_live_t=1e30f;
                        auto b=_acceleration.wide_nodes->read(address);
                        auto d=_acceleration.wide_nodes->read(address+1u);
                        auto base=make_float3(as<float>(b.x),as<float>(b.y),as<float>(b.z));
                        auto step=make_float3(as<float>(d.x),as<float>(d.y),as<float>(d.z));
                        // One conservative rounding envelope per node axis,
                        // shared by all four/eight quantized child bounds.
                        // Since each child lies in [base,base+255*step], these
                        // scalar bounds are never smaller than its old guards.
                        auto extent_hi=base+step*255.f;
                        auto pad=max(make_float3(1e-6f),(2.f*max(abs(base),abs(extent_hi))+abs(origin))*4.1e-7f);
                        auto guard=max(abs((base-pad-origin)*inverse),
                            abs((extent_hi+pad-origin)*inverse))*4.1e-7f;
                        for(U k=0;k<width/4u;++k){
                            auto ref=_acceleration.wide_nodes->read(address+2u+k*3u);
                            auto ql=_acceleration.wide_nodes->read(address+3u+k*3u);
                            auto qh=_acceleration.wide_nodes->read(address+4u+k*3u);
                            Float4 near_t=make_float4(0.f),far_t=make_float4(best);
                            Bool4 valid=ref!=make_uint4(INVALID);
                            for(U a=0;a<3u;++a){
                                Float4 lo=base[a]+step[a]*cast<float4>((ql>>(8u*a))&make_uint4(255u));
                                Float4 hi=base[a]+step[a]*cast<float4>((qh>>(8u*a))&make_uint4(255u));
                                lo-=pad[a];hi+=pad[a];
                                if_(parallel[a],[&]{
                                    if_(direction[a]==0.f,[&]{
                                        auto lower=make_float4(origin[a])>=lo;
                                        auto upper=make_float4(origin[a])<=hi;
                                        for(U j=0;j<4u;++j)valid[j]=valid[j]&lower[j]&upper[j];
                                    });
                                }).else_([&]{
                                    Float4 x=(lo-origin[a])*inverse[a],y=(hi-origin[a])*inverse[a];
                                    near_t=max(near_t,min(x,y)-guard[a]);far_t=min(far_t,max(x,y)+guard[a]);
                                });
                            }
                            auto interval=near_t<=far_t;
                            for(U j=0;j<4u;++j){
                                auto live=valid[j]&interval[j]&(near_t[j]<1e29f);
                                refs[k*4u+j]=ref[j];
                                distances[k*4u+j]=ite(live,near_t[j],1e30f);
                                Bool first=live&(child_count==0u);
                                first_live=ite(first,ref[j],first_live);
                                first_live_t=ite(first,near_t[j],first_live_t);
                                next=ite(live,ref[j],next);
                                last_live_t=ite(live,near_t[j],last_live_t);
                                child_count+=ite(live,1u,0u);
                            }
                        }
                        // One live child needs neither sorting nor a stack
                        // round trip. Multiple children use a fixed compare-
                        // exchange network, rather than repeated linear scans.
                        if_((child_count>1u)&(sp+child_count-1u>STACK_CAPACITY),[&]{
                            finish_subtree(b.w,d.w);
                            next=INVALID;
                        }).else_([&]{if_(child_count==2u,[&]{
                            // Both live children are already known from the
                            // slab scan. No second scan or sorting network.
                            Bool second_nearer=last_live_t<first_live_t;
                            UInt farther=ite(second_nearer,first_live,next);
                            Float farther_t=max(first_live_t,last_live_t);
                            next=ite(second_nearer,next,first_live);
                            stack[sp]=make_uint2(farther,as<U>(farther_t));sp+=1u;
                        }).else_([&]{if_(child_count>2u,[&]{
                            auto compare_exchange=[&](U i,U j){
                                Float a=distances[i],b=distances[j];
                                UInt left=refs[i],right=refs[j];
                                Bool swap=a>b;
                                distances[i]=ite(swap,b,a);distances[j]=ite(swap,a,b);
                                refs[i]=ite(swap,right,left);refs[j]=ite(swap,left,right);
                            };
                            if(width==4u){
                                compare_exchange(0u,1u);compare_exchange(2u,3u);
                                compare_exchange(0u,2u);compare_exchange(1u,3u);
                                compare_exchange(1u,2u);
                            }else{
                                constexpr U network[19][2]={
                                    {0,2},{1,3},{4,6},{5,7},{0,4},{1,5},{2,6},{3,7},
                                    {0,1},{2,3},{4,5},{6,7},{2,4},{3,5},{1,4},{3,6},
                                    {1,2},{3,4},{5,6}
                                };
                                for(const auto &pair:network)compare_exchange(pair[0],pair[1]);
                            }
                            // The nearest child is visited directly. Push only
                            // the other live children in reverse distance order.
                            next=refs[0u];
                            for(U j=width-1u;j>0u;--j){
                                Float t=distances[j];
                                if_(t<1e29f,[&]{
                                    stack[sp]=make_uint2(refs[j],as<U>(t));sp+=1u;
                                });
                            }
                        });});});
                    });
                    group=next;
                    if_(group==INVALID,[&]{
                        loop([&]{
                            if_(sp==0u,[&]{break_();});
                            sp-=1u;
                            auto entry=stack[sp];
                            if_(as<float>(entry.y)<=best,[&]{group=entry.x;break_();});
                        });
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
        using HitImage=lcompute::Image<U>;
        using MainShader=lcompute::Shader2D<Image,HitImage,F3,F3,F3,F3,float,U,F3,F3,F3,F3,F3,U>;
        using TraceShader=lcompute::Shader2D<HitImage,HitImage,F3,F3,F3,F3,F3,U,U,F3,F3,F3,F3,U>;
        using MovingShader=lcompute::Shader2D<Image,HitImage,HitImage,F3,F3,F3,F3,F3,U,U,F3,F3,F3,F3,float,U,F3,F3,F3,F3,F3,U>;
        using PreviewTrace=lcompute::Shader2D<Image,HitImage,HitImage,F3,F3,F3,F3,F3,U,U,U,F3,F3,F3,F3,U,F3,F3,F3,F3,F3,U>;
        using PreviewResolve=lcompute::Shader2D<Image,Image,HitImage,F3,F3,F3,F3,F3,U,U,float,U,F3,F3,F3,F3,F3,U>;

        lcompute::Device &_gpu;
        const GpuScene &_scene;
        detail::SceneData _acceleration;
        detail::DirectLighting _lighting;
        detail::ReflectionGeometry _reflection_geometry;
        MainShader _raster;
        TraceShader _trace_raster;
        MovingShader _moving_raster;
        PreviewTrace _preview_trace;
        PreviewResolve _preview_resolve;
        std::array<HitImage,2> _preview_hits;
        Image _preview_color;
        U _preview_index=0u,_preview_step=4u;
        std::optional<View> _preview_view;
        bool _preview_active=false;
        lcompute::Event _background_done;
        bool _background_inflight=false;
        U _refine_row=0u;
        static constexpr auto MOTION_QUIET=std::chrono::milliseconds(160);
        std::chrono::steady_clock::time_point _last_motion=std::chrono::steady_clock::now();
        std::chrono::steady_clock::time_point _last_render{};
        bool _last_frame_moving=false;
        float _moving_ms=0.f;
        U _adaptive_step=4u,_slow_frames=0u,_fast_frames=0u;
        U _submitted_triangles=0u,_submitted_spans=0u;
        mutable bool _profile_requested=false;
        struct MotionProfile {
            float raster=0.f,trace=0.f,resolve=0.f;
            U step=1u;
            bool valid=false,fused=false;
        } _profile_sample;

        // Only consecutive moving frames influence the controller. The much
        // cheaper cached stationary frames must never inflate its FPS estimate.
        void update_motion_rate(bool moving,bool automatic,std::chrono::steady_clock::time_point now)
        {
            if(moving&&_last_frame_moving&&_last_render.time_since_epoch().count()){
                const float dt=std::clamp(std::chrono::duration<float,std::milli>(now-_last_render).count(),.01f,250.f);
                _moving_ms=_moving_ms>0.f?_moving_ms*.85f+dt*.15f:dt;
                if(automatic){
                    if(_moving_ms>18.5f){++_slow_frames;_fast_frames=0u;}
                    else if(_moving_ms<11.5f){++_fast_frames;_slow_frames=0u;}
                    else {_slow_frames=0u;_fast_frames=0u;}
                    if(_slow_frames>=6u&&_adaptive_step<8u){
                        _adaptive_step*=2u;_slow_frames=0u;_fast_frames=0u;
                    }else if(_fast_frames>=24u&&_adaptive_step>2u){
                        _adaptive_step/=2u;_slow_frames=0u;_fast_frames=0u;
                    }
                }
            }else if(moving){
                _moving_ms=0.f;_slow_frames=0u;_fast_frames=0u;
            }
            _last_render=now;_last_frame_moving=moving;
        }
        bool _fuse_moving=true;
        U _trace_group_y=8u;
        std::array<HitImage,2> _reflection_hits;
        U _hit_index=0u;
        std::optional<View> _hit_view;
        lcompute::Buffer<luisa::float4> _primary_surface_cache;
        bool _cache_primary_surface=false;
        lcompute::Buffer<float> _srgb_lut;
        lcompute::Shader1D<> _prepare_srgb;
        lcompute::Image<U> _primary_visibility,_cube_visibility,_shadow_visibility,_sun_visibility;
        lcompute::DepthBuffer _primary_depth,_cube_depth,_shadow_depth,_sun_depth;
        std::unique_ptr<lcompute::NativeRasterShader> _static_raster;
        // Native raster commands retain the MeshFormat pointer until execution.
        lcompute::MeshFormat _mesh_format;
        U _face=0u;
        F3 _probe_origin;
        // A flat view of existing CPU BVH subtrees, not a second hierarchy.
        struct RasterRange {F3 lo,hi;U first,end;double extent;};
        struct RasterSpan {U first,end;};
        struct RasterGap {U size;size_t index;};
        std::vector<RasterRange> _raster_ranges;
        std::vector<RasterSpan> _raster_spans;
        std::vector<RasterGap> _raster_gaps;
        std::vector<uint8_t> _raster_merge;
        std::optional<View> _visibility_view;
        bool _reflection_valid=false;
        bool _reflection_history=false;
        bool _capture_turn=false;
        bool _bake_deferred=false;
        U _still_frames=0u;
        std::optional<Settings> _shaded_settings;
        const Image *_shaded_output=nullptr;

        static bool same_view(const View &a,const View &b)
        {
            auto same=[](F3 x,F3 y){return x.x==y.x&&x.y==y.y&&x.z==y.z;};
            return same(a.position,b.position)&&same(a.forward,b.forward)&&same(a.right,b.right)&&
                same(a.up,b.up)&&a.tan_half_fov==b.tan_half_fov;
        }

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
                    (dot(v, v) > 1e-12f), [&] { d = v; });
            }
            return d;
        }

        // Same unlit hash palette as the Nanite preview, using stable source
        // mesh IDs instead of transient cluster IDs. No lighting terms.
        auto geometry_color(lcompute::UInt id,const detail::probes::Surface &surface,lcompute::UInt materials)
        {
            using namespace lcompute;
            Float3 rgb=make_float3(0.f);
            if_(materials!=0u,[&]{
                rgb=base_color_uv(_scene,id,surface.u,surface.v,surface.area2,
                    _scene.texture_count?&_srgb_lut:nullptr);
            }).else_([&]{
                UInt hash=surface.mesh*0x9e3779b9u+1u;
                hash^=hash>>16u;hash*=0x7feb352du;hash^=hash>>15u;
                rgb=make_float3(cast<float>(hash&255u),cast<float>((hash>>8u)&255u),
                    cast<float>((hash>>16u)&255u))/255.f*.8f+.2f;
            });
            return rgb;
        }

        // Lighting is nonnegative and finite after irradiance sanitization.
        // A zero contribution needs no material or texture reads.
        lcompute::Float3 diffuse_radiance(lcompute::UInt id,lcompute::Float3 p,
            const detail::probes::Surface &surface,lcompute::UInt materials,
            const detail::DirectLighting::State &lights)
        {
            using namespace lcompute;
            auto incoming=_lighting.irradiance(id,p,surface,lights);
            Float3 result=make_float3(0.f);
            if_((incoming.x>0.f)|(incoming.y>0.f)|(incoming.z>0.f),[&]{
                result=geometry_color(id,surface,materials)*incoming;
            });
            return result;
        }

        // Shade the exact reflected surface directly, without recursive transport.
        lcompute::Float3 hit_radiance(lcompute::UInt id,lcompute::Float3 p,
            lcompute::Float3 ray,lcompute::UInt materials,const detail::DirectLighting::State &lights)
        {
            using namespace lcompute;
            Float3 result=_scene.field(id,4u).xyz();
            if_(detail::DirectLighting::has_light(lights),[&]{
                auto surface=detail::probes::surface(_scene,id,ray,p,lights.sun_valid|lights.emit_valid);
                result+=diffuse_radiance(id,p,surface,materials,lights);
            });
            return safe_radiance(result,make_float3(0.f));
        }

        static lcompute::Float3 reflection_normal(lcompute::Float3 n,lcompute::Float3 gn,lcompute::Float3 d)
        {
            using namespace lcompute;
            auto r=d-2.f*dot(d,n)*n;
            return ite((dot(n,-d)<=1e-5f)|(dot(r,gn)<=0.f),gn,n);
        }

        auto trace_sample(lcompute::UInt triangle,lcompute::Float3 p,lcompute::Float3 origin,
            lcompute::Float3 l,lcompute::Float3 probe,lcompute::UInt ready,lcompute::UInt previous)
        {
            using namespace lcompute;using namespace detail::probes;
            return _reflection_geometry.trace_exact(triangle,previous,origin,l,[&]{
                UInt candidate=INVALID;
                if_(ready!=0u,[&]{candidate=_reflection_geometry.hint(box_direction(probe,p,l),ready);});
                return candidate;
            });
        }

        // Raster owns the primary hit. The perspective-correct camera-space
        // depth attachment already describes that hit; do not intersect the
        // same triangle again just to reconstruct its position.
        static lcompute::Float3 camera_ray(lcompute::UInt2 xy,lcompute::UInt2 size,
            lcompute::Float3 forward,lcompute::Float3 right,lcompute::Float3 up)
        {
            using namespace lcompute;
            auto uv=(make_float2(cast<float>(xy.x),cast<float>(xy.y))+.5f)/
                make_float2(cast<float>(size.x),cast<float>(size.y));
            return normalize(forward+(2.f*uv.x-1.f)*right+(1.f-2.f*uv.y)*up);
        }

        static lcompute::Float primary_distance(lcompute::UInt2 q,lcompute::Float3 d,lcompute::Float3 forward)
        {
            using namespace lcompute;
            return as<float>(q.y)/max(dot(d,forward),1e-6f);
        }

        lcompute::Bool valid_primary(lcompute::UInt2 q)
        {
            using namespace lcompute;
            Float z=as<float>(q.y);
            return (q.x<U(_scene.triangle_count))&finite_scalar(z)&(z>0.f);
        }

        // Full-precision transient raster surface data. Both the exact trace and
        // lighting require the same primary normal, geometric normal, barycentrics
        // and material identity. Keep them once instead of refetching static mesh
        // vertices and decoding corner normals in two consecutive compute passes.
        void store_primary_surface(lcompute::UInt pixel,const detail::probes::Surface &surface)
        {
            using namespace lcompute;
            UInt base=pixel*3u;
            _primary_surface_cache->write(base,make_float4(surface.normal,surface.u));
            _primary_surface_cache->write(base+1u,make_float4(surface.geometric,surface.v));
            _primary_surface_cache->write(base+2u,make_float4(surface.area2,
                cast<float>(surface.mesh&65535u),ite(surface.front,1.f,0.f),
                cast<float>(surface.mesh>>16u)));
        }

        detail::probes::Surface load_primary_surface(lcompute::UInt pixel)
        {
            using namespace lcompute;
            UInt base=pixel*3u;
            auto n=_primary_surface_cache->read(base);
            auto gn=_primary_surface_cache->read(base+1u);
            auto meta=_primary_surface_cache->read(base+2u);
            return {n.xyz(),gn.xyz(),n.w,gn.w,meta.x,meta.z!=0.f,
                cast<U>(meta.y)|(cast<U>(meta.w)<<16u)};
        }

        lcompute::UInt reproject_hint(lcompute::ImageUInt &previous_hits,lcompute::UInt2 xy,lcompute::UInt2 size,
            lcompute::Float3 p,lcompute::UInt history,lcompute::Float3 old_eye,lcompute::Float3 old_forward,
            lcompute::Float3 old_right,lcompute::Float3 old_up)
        {
            using namespace lcompute;using namespace detail::probes;
            UInt previous=INVALID;
            // Reproject the current world-space receiver into the last
            // traced camera, not the last screen coordinate. The candidate
            // is intersection-tested and the full exact search still runs.
            if_(history!=0u,[&]{
                auto delta=p-old_eye;
                Float z=dot(delta,old_forward);
                if_(z>1e-6f,[&]{
                    auto uv=make_float2(dot(delta,old_right)/z,
                        -dot(delta,old_up)/z)*.5f+.5f;
                    if_((uv.x>=0.f)&(uv.y>=0.f)&(uv.x<1.f)&(uv.y<1.f),[&]{
                        auto old_xy=make_uint2(cast<U>(uv.x*cast<float>(size.x)),
                            cast<U>(uv.y*cast<float>(size.y)));
                        old_xy=min(old_xy,size-1u);
                        previous=previous_hits.read(old_xy/history).x;
                    });
                });
                if_(previous==INVALID,[&]{previous=previous_hits.read(xy/history).x;});
            });
            return previous;
        }

        TraceShader make_trace()
        {
            using namespace lcompute;using namespace detail::probes;
            const auto full=_primary_visibility.size();
            return _gpu.compile<2>([&,full](ImageUInt previous_hits,ImageUInt current_hits,
                Float3 eye,Float3 forward,Float3 right,Float3 up,Float3 probe,
                UInt ready,UInt history,Float3 old_eye,Float3 old_forward,Float3 old_right,Float3 old_up,UInt row_offset){
                set_block_size(8u,_trace_group_y);
                auto xy=dispatch_id().xy()+make_uint2(0u,row_offset);
                auto size=make_uint2(full.x,full.y);
                auto q=_primary_visibility->read(xy).xy();
                UInt hit=INVALID;Float dist=1e30f;
                if_(valid_primary(q),[&]{
                    auto d=camera_ray(xy,size,forward,right,up);
                    auto t=primary_distance(q,d,forward);
                    UInt id=q.x;
                    if_(finite_scalar(t)&(t>0.f)&(t<1e29f),[&]{
                        auto p=eye+d*t;
                        auto surface=detail::probes::surface(_scene,id,d,p,Bool(true));
                        if(_cache_primary_surface)store_primary_surface(xy.y*size.x+xy.x,surface);
                        auto gn=surface.geometric;
                        auto n=reflection_normal(surface.normal,gn,d);
                        auto l=normalize(2.f*dot(-d,n)*n+d);
                        if_((dot(n,l)>0.f)&(dot(gn,l)>0.f),[&]{
                            Float eps=max(1e-5f,1e-6f*max(abs(p.x),max(abs(p.y),abs(p.z))));
                            auto result=trace_sample(id,p,p+gn*eps,l,probe,ready,
                                reproject_hint(previous_hits,xy,size,p,history,old_eye,old_forward,old_right,old_up));
                            dist=result.first;hit=result.second;
                        });
                    });
                });
                current_hits.write(xy,make_uint4(hit,as<U>(dist),0u,0u));
            });
        }

        struct RasterCamera {
            float eye[4], forward[4], right[4], up[4];
        };

        void init_raster(luisa::uint2 resolution,const Geometry &geometry)
        {
            using namespace lcompute;
            // Each existing subtree covers a contiguous range in the exact
            // source triangle ordering. Retain a coarse cut, avoiding a full
            // CPU copy of the binary hierarchy or per-triangle culling.
            const U target_triangles=_scene.triangle_count>=1000000u?2048u:1024u;
            const auto &nodes=geometry.nodes;
            const U total=U(geometry.triangles.size());
            for(U i=0u;i<nodes.size();){
                const auto &node=nodes[i];
                const U end=node.escape<nodes.size()?nodes[node.escape].first:total;
                if(node.count||end-node.first<=target_triangles){
                    const double extent=std::max(std::abs(double(node.lo[0])),std::abs(double(node.hi[0])))+
                        std::max(std::abs(double(node.lo[1])),std::abs(double(node.hi[1])))+
                        std::max(std::abs(double(node.lo[2])),std::abs(double(node.hi[2])));
                    _raster_ranges.push_back({luisa::make_float3(node.lo[0],node.lo[1],node.lo[2]),
                        luisa::make_float3(node.hi[0],node.hi[1],node.hi[2]),node.first,end,extent});
                    i=node.escape;
                }else ++i;
            }
            _raster_spans.reserve(_raster_ranges.size());
            _raster_gaps.reserve(_raster_ranges.size());
            _raster_merge.reserve(_raster_ranges.size());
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
    // Projection reciprocals are constant for the entire draw.
    vec2 xy = vec2(dot(d, camera.right.xyz) * camera.right.w,
        -dot(d, camera.up.xyz) * camera.up.w);
    if (camera.forward.w > 0.0)
        gl_Position = vec4(xy, z * camera.forward.w, 1.0);
    else
        gl_Position = vec4(xy, camera.eye.w, z);
}
)";
            constexpr char pixel[] = R"(
#version 450
layout(early_fragment_tests) in;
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

        // Conservative primary-frustum test. The four side planes match
        // the native perspective shader. A double-precision support-point
        // test and a rounding guard retain geometry touching a clip plane.
        void visible_geometry(luisa::vector<lcompute::RasterMesh> &draws,
            F3 eye,F3 f,F3 r,F3 u,float inv_x,float inv_y,float near_plane,bool primary)
        {
            using namespace lcompute;
            const auto p0=f+r*inv_x,p1=f-r*inv_x,p2=f+u*inv_y,p3=f-u*inv_y;
            const std::array<F3,5> normals{p0,p1,p2,p3,f};
            const std::array<double,5> constants{0.,0.,0.,0.,-double(near_plane)};
            const double scale=1.+std::abs(double(inv_x))+std::abs(double(inv_y));
            const double eye_extent=std::abs(double(eye.x))+std::abs(double(eye.y))+std::abs(double(eye.z));
            struct Plane {double x,y,z,d;bool px,py,pz;};
            std::array<Plane,5> planes{};
            for(U k=0;k<5u;++k){
                const auto n=normals[k];
                planes[k]={double(n.x),double(n.y),double(n.z),
                    constants[k]-double(n.x)*eye.x-double(n.y)*eye.y-double(n.z)*eye.z,
                    n.x>=0.f,n.y>=0.f,n.z>=0.f};
            }
            auto outside=[&](const RasterRange &range){
                const double extent=range.extent+eye_extent;
                const double guard=1e-5*(1.+extent*scale);
                for(const auto &n:planes){
                    const double x=n.x*double(n.px?range.hi.x:range.lo.x);
                    const double y=n.y*double(n.py?range.hi.y:range.lo.y);
                    const double z=n.z*double(n.pz?range.hi.z:range.lo.z);
                    if(x+y+z+n.d<-guard)return true;
                }
                return false;
            };
            // Keep the fullscreen background primitive and original triangle
            // IDs. Coalesce nearby visible ranges to bound CPU draw overhead.
            auto &spans=_raster_spans;
            spans.clear();
            for(const auto &range:_raster_ranges){
                if(outside(range))continue;
                if(!spans.empty()&&range.first<=spans.back().end+128u)
                    spans.back().end=range.end;
                else spans.push_back({range.first,range.end});
            }
            // Bound draw-call overhead by filling the smallest rejected gaps
            // first. This can only submit extra geometry, never remove it.
            const size_t max_spans=_scene.triangle_count>=1000000u?128u:64u;
            if(spans.size()>max_spans){
                auto &gaps=_raster_gaps;
                gaps.clear();
                for(size_t i=1u;i<spans.size();++i)
                    gaps.push_back({spans[i].first-spans[i-1u].end,i});
                const size_t merge_count=spans.size()-max_spans;
                std::nth_element(gaps.begin(),gaps.begin()+merge_count,gaps.end(),
                    [](const RasterGap &a,const RasterGap &b){return a.size<b.size;});
                auto &merge=_raster_merge;
                merge.assign(spans.size(),0u);
                for(size_t i=0u;i<merge_count;++i)merge[gaps[i].index]=true;
                size_t write=0u;
                for(size_t i=1u;i<spans.size();++i){
                    if(merge[i])spans[write].end=spans[i].end;
                    else spans[++write]=spans[i];
                }
                spans.resize(write+1u);
            }
            if(primary){_submitted_triangles=0u;_submitted_spans=U(spans.size());}
            draws.reserve(spans.size()+1u);
            draws.emplace_back(luisa::span<VertexBufferView const>{},3u,1u,0u);
            for(const auto &span:spans){
                if(primary)_submitted_triangles+=span.end-span.first;
                draws.emplace_back(luisa::span<VertexBufferView const>{},
                    (span.end-span.first)*3u,1u,0u,int(span.first*3u+3u));
            }
        }

        void draw(lcompute::Stream &stream, lcompute::Image<uint32_t> &visibility,
            lcompute::DepthBuffer &depth, F3 eye, F3 forward, F3 right, F3 up,
            float tan_fov, float near_plane, U width, U height, float ortho_range = 0.f)
        {
            using namespace lcompute;
            RasterCamera camera{
                {eye.x, eye.y, eye.z, near_plane},
                {forward.x, forward.y, forward.z, ortho_range>0.f?1.f/ortho_range:0.f},
                {right.x, right.y, right.z, 1.f/(tan_fov*float(width)/float(height))},
                {up.x, up.y, up.z, 1.f/tan_fov}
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
            if(ortho_range==0.f)
                visible_geometry(geometry,eye,forward,right,up,camera.right[3],camera.up[3],near_plane,
                    &visibility==&_primary_visibility);
            else
                geometry.emplace_back(luisa::span<VertexBufferView const>{},
                    U(_scene.triangle_count * 3u + 3u),1u,0u);
            RasterState state{
                .cull_mode = CullMode::None,
                .depth_state = DepthState{true, ortho_range > 0.f ? Comparison::Less : Comparison::Greater, true}
            };
            stream << std::move(launcher).draw(std::move(geometry), _mesh_format,
                Viewport{0u, 0u, width, height}, state, &depth, visibility.view());
        }

        // Capture visible triangle IDs for the exact reflection distance hint.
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

        // Both paths share the same shading and closest-hit equations. Only
        // the moving kernel evaluates the ray instead of loading cached hits.
        template<bool Trace,bool Preview=false,typename Hit>
        void shade_pixel(lcompute::ImageFloat &output,lcompute::Float3 eye,lcompute::Float3 forward,
            lcompute::Float3 right,lcompute::Float3 up,lcompute::Float mirror,lcompute::UInt materials,
            lcompute::Float3 sun,lcompute::Float3 sky,lcompute::Float3 light_f,lcompute::Float3 light_r,
            lcompute::Float3 light_u,lcompute::UInt light_valid,Hit hit_for_ray)
        {
            using namespace lcompute;using namespace detail::probes;
            auto xy=dispatch_id().xy(),size=dispatch_size().xy();
            Float3 rgb=sky;
            auto q=_primary_visibility->read(xy).xy();
            if_(valid_primary(q),[&]{
                auto d=camera_ray(xy,size,forward,right,up);
                auto t=primary_distance(q,d,forward);
                UInt id=q.x;
                if_(finite_scalar(t)&(t>0.f)&(t<1e29f),[&]{
                    auto emission=_scene.field(id,4u).xyz();
                    rgb=emission;
                    if_((mirror>0.f)|(light_valid!=0u),[&]{
                        auto p=eye+d*t;
                        auto lights=detail::DirectLighting::state(sun,sky,light_f,light_r,light_u,light_valid);
                        detail::probes::Surface surface{
                            make_float3(0.f),make_float3(0.f),Float(0.f),Float(0.f),
                            Float(0.f),Bool(false),UInt(0u)};
                        if(!Trace&&_cache_primary_surface){
                            if_(mirror>0.f,[&]{
                                surface=load_primary_surface(xy.y*size.x+xy.x);
                            }).else_([&]{
                                surface=detail::probes::surface(_scene,id,d,p,lights.sun_valid|lights.emit_valid);
                            });
                        }else{
                            surface=detail::probes::surface(_scene,id,d,p,(mirror>0.f)|lights.sun_valid|lights.emit_valid);
                        }
                        auto n=surface.normal,gn=surface.geometric;
                        Float3 reflected=make_float3(0.f);
                        Float f=0.f;
                        if_(mirror>0.f,[&]{
                            n=reflection_normal(n,gn,d);
                            auto l=normalize(2.f*dot(-d,n)*n+d);
                            Float x=1.f-clamp(dot(n,-d),0.f,1.f),x2=x*x;
                            f=mirror+(1.f-mirror)*(x2*x2*x);
                            if_((dot(n,l)>0.f)&(dot(gn,l)>0.f),[&]{
                                Float eps=max(1e-5f,1e-6f*max(abs(p.x),max(abs(p.y),abs(p.z))));
                                if constexpr(Preview){
                                    reflected=hit_for_ray(xy,size,id,p,gn,l,eps,surface);
                                }else{
                                    auto q=hit_for_ray(xy,size,id,p,gn,l,eps);
                                    reflected=sky;
                                    if_(q.x!=INVALID,[&]{
                                        reflected=hit_radiance(q.x,p+gn*eps+l*as<float>(q.y),l,materials,lights);
                                    });
                                }
                            });
                        });
                        Float3 direct=make_float3(0.f);
                        // At unit reflectivity the existing Fresnel term is exactly
                        // one: primary diffuse illumination cannot contribute.
                        if_((mirror!=1.f)&detail::DirectLighting::has_light(lights),[&]{
                            direct=diffuse_radiance(id,p,surface,materials,lights);
                        });
                        rgb=direct+emission;
                        if_(mirror>0.f,[&]{rgb=emission+direct*(1.f-f)+reflected*f;});
                    });
                });
            });
            output.write(xy,make_float4(safe_radiance(rgb,sky),1.f));
        }

        MainShader make_main()
        {
            using namespace lcompute;
            return _gpu.compile<2>([&](ImageFloat output,ImageUInt reflection_hits,Float3 eye,Float3 forward,Float3 right,Float3 up,
                Float mirror,UInt materials,Float3 sun,Float3 sky,Float3 light_f,Float3 light_r,Float3 light_u,UInt light_valid){
                set_block_size(8u,8u);
                shade_pixel<false>(output,eye,forward,right,up,mirror,materials,sun,sky,light_f,light_r,light_u,light_valid,
                    [&](UInt2 xy,UInt2,UInt,Float3,Float3,Float3,Float){return reflection_hits.read(xy);});
            });
        }

        MovingShader make_moving()
        {
            using namespace lcompute;using namespace detail::probes;
            return _gpu.compile<2>([&](ImageFloat output,ImageUInt previous_hits,ImageUInt current_hits,
                Float3 eye,Float3 forward,Float3 right,Float3 up,Float3 probe,UInt ready,UInt history,
                Float3 old_eye,Float3 old_forward,Float3 old_right,Float3 old_up,
                Float mirror,UInt materials,Float3 sun,Float3 sky,Float3 light_f,Float3 light_r,Float3 light_u,UInt light_valid){
                set_block_size(8u,_trace_group_y);
                UInt hit=INVALID;Float dist=1e30f;
                shade_pixel<true>(output,eye,forward,right,up,mirror,materials,sun,sky,light_f,light_r,light_u,light_valid,
                    [&](UInt2 xy,UInt2 size,UInt id,Float3 p,Float3 gn,Float3 l,Float eps){
                        auto previous=reproject_hint(previous_hits,xy,size,p,history,old_eye,old_forward,old_right,old_up);
                        auto result=trace_sample(id,p,p+gn*eps,l,probe,ready,previous);
                        hit=result.second;dist=result.first;
                        return make_uint4(hit,as<U>(dist),0u,0u);
                    });
                current_hits.write(dispatch_id().xy(),make_uint4(hit,as<U>(dist),0u,0u));
            });
        }

        // One exact reflection ray per interactive grid cell, using the
        // actual full-resolution primary hit at its center. The integer image
        // carries hit ID and current receiver metadata, not stale radiance.
        PreviewTrace make_preview_trace()
        {
            using namespace lcompute;using namespace detail::probes;
            const auto full=_primary_visibility.size();
            return _gpu.compile<2>([&,full](ImageFloat color,ImageUInt previous_hits,ImageUInt current_hits,
                Float3 eye,Float3 forward,Float3 right,Float3 up,Float3 probe,UInt step,UInt ready,UInt history,
                Float3 old_eye,Float3 old_forward,Float3 old_right,Float3 old_up,
                UInt materials,Float3 sun,Float3 sky,Float3 light_f,Float3 light_r,Float3 light_u,UInt light_valid){
                set_block_size(8u,_trace_group_y);
                auto cell=dispatch_id().xy();
                auto size=make_uint2(full.x,full.y);
                auto xy=min(cell*step+step/2u,size-1u);
                auto q=_primary_visibility->read(xy).xy();
                UInt hit=INVALID,receiver=INVALID,mesh=INVALID;
                Float depth=1e30f,encoded=0.f;
                Float3 rgb=sky;
                if_(valid_primary(q),[&]{
                    auto d=camera_ray(xy,size,forward,right,up);
                    auto t=primary_distance(q,d,forward);
                    if_(finite_scalar(t)&(t>0.f)&(t<1e29f),[&]{
                        auto p=eye+d*t;
                        auto surface=detail::probes::surface(_scene,q.x,d,p,Bool(true));
                        auto gn=surface.geometric;
                        auto n=reflection_normal(surface.normal,gn,d);
                        auto l=normalize(2.f*dot(-d,n)*n+d);
                        if_((dot(n,l)>0.f)&(dot(gn,l)>0.f),[&]{
                            receiver=q.x;mesh=surface.mesh;depth=as<float>(q.y);
                            // 24-bit normal key is represented exactly by FP32.
                            auto normalized=clamp(surface.normal*.5f+.5f,make_float3(0.f),make_float3(1.f))*255.f+.5f;
                            auto packed=make_uint3(cast<U>(normalized.x),cast<U>(normalized.y),cast<U>(normalized.z));
                            encoded=cast<float>(1u+packed.x+(packed.y<<8u)+(packed.z<<16u));
                            Float eps=max(1e-5f,1e-6f*max(abs(p.x),max(abs(p.y),abs(p.z))));
                            auto previous=reproject_hint(previous_hits,xy,size,p,history,old_eye,old_forward,old_right,old_up);
                            auto result=trace_sample(q.x,p,p+gn*eps,l,probe,ready,previous);
                            hit=result.second;
                            if_(hit!=INVALID,[&]{
                                auto lights=detail::DirectLighting::state(sun,sky,light_f,light_r,light_u,light_valid);
                                rgb=hit_radiance(hit,p+gn*eps+l*result.first,l,materials,lights);
                            });
                        });
                    });
                });
                current_hits.write(cell,make_uint4(hit,receiver,mesh,as<U>(depth)));
                color.write(cell,make_float4(safe_radiance(rgb,sky),encoded));
            });
        }

        // Resolve only the secondary radiance at full resolution. The primary
        // triangle, depth, normals, Fresnel and direct lighting are evaluated
        // at the actual pixel. Reject samples across geometric discontinuities.
        PreviewResolve make_preview_resolve()
        {
            using namespace lcompute;using namespace detail::probes;
            return _gpu.compile<2>([&](ImageFloat output,ImageFloat color,ImageUInt meta,
                Float3 eye,Float3 forward,Float3 right,Float3 up,Float3 probe,UInt step,UInt ready,
                Float mirror,UInt materials,Float3 sun,Float3 sky,Float3 light_f,Float3 light_r,Float3 light_u,UInt light_valid){
                set_block_size(8u,8u);
                auto lights=detail::DirectLighting::state(sun,sky,light_f,light_r,light_u,light_valid);
                shade_pixel<true,true>(output,eye,forward,right,up,mirror,materials,sun,sky,light_f,light_r,light_u,light_valid,
                    [&](UInt2 xy,UInt2 size,UInt id,Float3 p,Float3 gn,Float3 l,Float eps,const detail::probes::Surface &surface){
                        auto grid=(size+step-1u)/step;
                        auto pos=(make_float2(cast<float>(xy.x),cast<float>(xy.y))-cast<float>(step/2u))/cast<float>(step);
                        auto base=floor(pos),frac=pos-base;
                        Float depth=dot(p-eye,forward);
                        Float3 sum=make_float3(0.f);Float total=0.f;
                        if_(step>=8u,[&]{
                            auto nearest=min(xy/step,grid-1u);
                            auto m=meta.read(nearest);
                            if_(m.y==id,[&]{
                                auto sample=color.read(nearest);
                                if_(sample.w>0.f,[&]{sum=sample.xyz();total=1.f;});
                            });
                        });
                        if_(total==0.f,[&]{for(U k=0u;k<4u;++k){
                            Int x=cast<int>(base.x)+int(k&1u),y=cast<int>(base.y)+int(k>>1u);
                            auto c=make_uint2(cast<U>(clamp(x,0,cast<int>(grid.x)-1)),
                                cast<U>(clamp(y,0,cast<int>(grid.y)-1)));
                            auto m=meta.read(c);
                            if_(m.y!=INVALID,[&]{
                                auto sample=color.read(c);
                                if_(sample.w>0.f,[&]{
                                    UInt bits=cast<U>(sample.w)-1u;
                                    auto normal=make_float3(cast<float>(bits&255u),
                                        cast<float>((bits>>8u)&255u),cast<float>((bits>>16u)&255u))*(2.f/255.f)-1.f;
                                    Float agreement=dot(normal,surface.normal);
                                    Float relative=abs(as<float>(m.w)-depth)/max(abs(depth),1e-4f);
                                    Bool same=m.y==id,mesh=m.z==surface.mesh;
                                    Bool compatible=(same&(agreement>.75f))|
                                        (mesh&(relative<.035f)&(agreement>.85f))|
                                        ((relative<.008f)&(agreement>.97f));
                                    if_(compatible,[&]{
                                        Float w=(k&1u?frac.x:1.f-frac.x)*(k&2u?frac.y:1.f-frac.y);
                                        w*=ite(same,1.f,ite(mesh,.6f,.2f));
                                        sum+=sample.xyz()*w;total+=w;
                                    });
                                });
                            });
                        }});
                        Float3 result=sky;
                        if_(total>1e-6f,[&]{result=sum/total;}).else_([&]{
                            // A disoccluded thin surface may have no matching
                            // grid receiver. Test just the existing parallax
                            // cubemap's triangle, without launching another BVH ray.
                            if_(ready!=0u,[&]{
                                auto candidate=_reflection_geometry.hint(box_direction(probe,p,l),ready);
                                if_((candidate!=id)&(candidate<U(_scene.triangle_count)),[&]{
                                    auto v=_scene.vertices(candidate);
                                    auto origin=p+gn*eps;
                                    auto e1=v.b-v.a,e2=v.c-v.a,h=cross(l,e2);
                                    Float det=dot(e1,h);
                                    if_(abs(det)>1e-12f,[&]{
                                        auto delta=origin-v.a;
                                        Float inv=1.f/det,u=dot(delta,h)*inv;
                                        auto q=cross(delta,e1);
                                        Float b=dot(l,q)*inv,t=dot(e2,q)*inv;
                                        if_((u>=0.f)&(b>=0.f)&(u+b<=1.f)&(t>0.f)&(t<1e29f),[&]{
                                            result=hit_radiance(candidate,origin+l*t,l,materials,lights);
                                        });
                                    });
                                });
                            });
                        });
                        return result;
                    });
            });
        }

    public:
        Renderer(lcompute::Device &gpu,lcompute::Stream &stream,const GpuScene &scene,
            const Geometry &geometry,luisa::uint2 resolution,F3 probe_origin)
            : _gpu(gpu),_scene(scene),_acceleration(gpu,stream,scene,geometry),
              _lighting(scene,_acceleration),_reflection_geometry(scene,_acceleration),_probe_origin(probe_origin)
        {
            if(const char *v=std::getenv("LUILLUMINATION_SPLIT_REFLECTIONS"))_fuse_moving=*v!='1';
            if(const char *v=std::getenv("LUILLUMINATION_TRACE_GROUP")){
                const auto n=std::strtoul(v,nullptr,10);
                if(n==32u||n==64u||n==128u||n==256u)_trace_group_y=U(n/8u);
            }
            _background_done=gpu.create_event();
            for(auto &hits:_reflection_hits)hits=gpu.create_image<U>(lcompute::PixelStorage::INT2,resolution);
            const auto preview_size=luisa::make_uint2((resolution.x+1u)/2u,(resolution.y+1u)/2u);
            for(auto &hits:_preview_hits)hits=gpu.create_image<U>(lcompute::PixelStorage::INT4,preview_size);
            _preview_color=gpu.create_image<float>(lcompute::PixelStorage::FLOAT4,preview_size);
            // Bound transient memory on unified-memory devices. Higher resolutions
            // keep their original full-resolution reconstruction, with no quality change.
            const size_t surface_records=size_t(resolution.x)*resolution.y*3u;
            constexpr size_t surface_budget=64u*1024u*1024u;
            _cache_primary_surface=!_fuse_moving&&surface_records<=surface_budget/sizeof(luisa::float4);
            if(_cache_primary_surface)
                _primary_surface_cache=gpu.create_buffer<luisa::float4>(surface_records);
            if(_scene.texture_count){
                using namespace lcompute;
                _srgb_lut=gpu.create_buffer<float>(256u);
                _prepare_srgb=gpu.compile<1>([&]{
                    UInt i=dispatch_id().x;
                    Float v=cast<float>(i)/255.f;
                    _srgb_lut->write(i,ite(v<=.04045f,v/12.92f,pow((v+.055f)/1.055f,2.4f)));
                });
                stream<<_prepare_srgb().dispatch(256u);
            }
            init_raster(resolution,geometry);
            _lighting.init(gpu,stream,_shadow_visibility,_sun_visibility);
            _reflection_geometry.init(gpu,_cube_visibility);
            _raster=make_main();
            if(_fuse_moving)_moving_raster=make_moving();
            // The strip trace is also used to refine a settled interactive
            // preview. Its output is published only after every row is valid.
            _trace_raster=make_trace();
            _preview_trace=make_preview_trace();
            _preview_resolve=make_preview_resolve();
            std::fprintf(stderr,"[reflection motion] %s | %u threads per workgroup\n",
                _fuse_moving?"fused exact trace + shade":"split trace + shade",8u*_trace_group_y);
        }

        Renderer(lcompute::Device &gpu,lcompute::Stream &stream,const GpuScene &scene,
            const Geometry &geometry,luisa::uint2 resolution)
            : Renderer(gpu,stream,scene,geometry,resolution,(scene.scene_min+scene.scene_max)*.5f){}

        bool preview_active() const noexcept{return _preview_active;}

        // CPU submission counters: never stall the graphics stream for UI readback.
        void bake_progress(const Settings &settings) const
        {
            char label[96];
            std::snprintf(label,sizeof(label),"Cubemap: %u/6 faces%s",_face,
                _face<6u?(settings.reflectivity>0.f&&!_bake_deferred?" queued":" (paused)"):" queued");
            ImGui::ProgressBar(float(_face)/6.f,ImVec2(-1.f,0.f),label);
            if(_moving_ms>0.f)ImGui::Text("Moving frame interval: %.2f ms (%.1f FPS)",_moving_ms,1000.f/_moving_ms);
            ImGui::Text("Primary raster: %u triangles / %u spans",_submitted_triangles,_submitted_spans);
            if(_preview_active){
                const auto size=_primary_visibility.size();
                const U rays=((size.x+_preview_step-1u)/_preview_step)*((size.y+_preview_step-1u)/_preview_step);
                ImGui::Text("Moving reflections: %ux%u | <= %u rays",_preview_step,_preview_step,rays);
                if(_refine_row){
                    const auto h=_primary_visibility.size().y;
                    ImGui::ProgressBar(float(_refine_row)/float(h),ImVec2(-1.f,0.f),"Restoring exact reflections");
                }
            }else ImGui::TextUnformatted("Reflections: exact full resolution");
            if(ImGui::Button("Profile next moving frame"))_profile_requested=true;
            if(_profile_requested)ImGui::TextUnformatted("Move camera to measure one frame.");
            if(_profile_sample.valid){
                ImGui::Text("One-frame profile (%ux%u, synchronized)",_profile_sample.step,_profile_sample.step);
                ImGui::Text("Raster: %.2f ms | %s: %.2f ms",_profile_sample.raster,
                    _profile_sample.fused?"Fused trace+shade":"Trace",_profile_sample.trace);
                if(!_profile_sample.fused)ImGui::Text("Resolve/shade: %.2f ms",_profile_sample.resolve);
                if(ImGui::IsItemHovered())ImGui::SetTooltip("Diagnostic wall times include submission and synchronization; not normal asynchronous frame timings.");
            }
            auto total=_lighting.total_shadow_faces(),done=_lighting.submitted_shadow_faces();
            if(done<total)ImGui::Text("Light cubemaps: %u/%u faces queued%s",done,total,
                _bake_deferred?" (paused while moving)":"");
            if(detail::DirectLighting::needs_sky(settings)&&
                _lighting.submitted_sky_receivers()<_lighting.total_sky_receivers())
                ImGui::Text("Sky bake: %.1f%% queued%s",100.f*float(_lighting.submitted_sky_receivers())/
                    float(_lighting.total_sky_receivers()),_bake_deferred?" (paused while moving)":"");
        }

        // retain_output is only for a persistent image not written by any other pass.
        // The default API always writes the requested output.
        // Returns whether the HDR image was rewritten.
        bool render(lcompute::Stream &stream,const View &view,const Settings &settings,Image &output,
            bool retain_output=false)
        {
            const auto size=output.size(),allocated=_primary_visibility.size();
            if(size.x!=allocated.x||size.y!=allocated.y)
                throw std::runtime_error("Reflection output must match renderer resolution");
            const bool moving=!_visibility_view||!same_view(*_visibility_view,view);
            const auto ray_right=view.right*(view.tan_half_fov*float(size.x)/float(size.y));
            const auto ray_up=view.up*view.tan_half_fov;
            const bool capture_pending=_face<6u&&settings.reflectivity>0.f;
            // Do not submit a full shadow/cubemap draw or a sky ray batch
            // alongside interactive camera motion. Resume after a short
            // quiet period so intermittent input does not cause bake spikes.
            const auto now=std::chrono::steady_clock::now();
            if(moving){_last_motion=now;_refine_row=0u;}
            _still_frames=moving?0u:std::min(_still_frames+1u,3u);
            const bool settled=_still_frames>=3u&&now-_last_motion>=MOTION_QUIET;
            update_motion_rate(moving&&!_profile_requested,settings.motion_reflection_step==0u,now);
            const U step=settings.motion_reflection_step==0u?_adaptive_step:
                settings.motion_reflection_step>=8u?8u:settings.motion_reflection_step>=4u?4u:
                settings.motion_reflection_step>=2u?2u:1u;
            const bool preview=settings.reflectivity>0.f&&step>1u&&!settled;
            const bool profile=moving&&_profile_requested;
            auto profile_start=now;
            if(profile){
                // Only an explicitly requested diagnostic drains the stream.
                // Exclude previously queued work from this single-frame sample.
                stream.synchronize();
                profile_start=std::chrono::steady_clock::now();
                _profile_sample={};
                _profile_sample.step=preview?step:1u;
            }
            auto mark=[&](float &ms){
                if(profile){
                    stream.synchronize();
                    const auto end=std::chrono::steady_clock::now();
                    ms=std::chrono::duration<float,std::milli>(end-profile_start).count();
                    profile_start=end;
                }
            };
            auto finish_profile=[&]{
                if(profile){
                    _profile_requested=false;
                    _profile_sample.valid=true;
                }
            };
            // Never stack up idle work behind the GPU. Query completion
            // without a CPU wait; camera rendering can still submit immediately.
            if(_background_inflight&&_background_done.is_completed())_background_inflight=false;
            const bool background_ready=!_background_inflight;
            const bool allow_bake=settled&&background_ready&&!(settings.reflectivity>0.f&&!_reflection_valid);
            _bake_deferred=!allow_bake&&(capture_pending||_lighting.pending(settings));
            const bool lighting_pending=_lighting.pending(settings);
            const bool capture_now=allow_bake&&capture_pending&&(_capture_turn||!lighting_pending);
            if(allow_bake&&capture_pending)_capture_turn=!_capture_turn;
            bool changed=_lighting.update(stream,settings,[&](F3 eye,F3 f,F3 r,F3 u,float extent,float ortho,bool sun){
                auto &visibility=sun?_sun_visibility:_shadow_visibility;
                auto &depth=sun?_sun_depth:_shadow_depth;
                U side=sun?detail::DirectLighting::SUN_SIDE:detail::DirectLighting::SIDE;
                draw(stream,visibility,depth,eye,f,r,u,extent,.0001f,side,side,ortho);
            },allow_bake&&!capture_now,now-_last_motion<std::chrono::seconds(1));
            if(capture_now){
                raster_capture(stream,_probe_origin,_face);
                ++_face;
            }
            if(capture_now||(allow_bake&&lighting_pending)){
                stream<<_background_done.signal();
                _background_inflight=true;
            }
            if(moving){
                draw(stream,_primary_visibility,_primary_depth,view.position,view.forward,view.right,view.up,
                    view.tan_half_fov,.0001f,size.x,size.y);
                _visibility_view=view;
                _reflection_valid=false;
                changed=true;
                mark(_profile_sample.raster);
            }
            // Static geometry, fixed camera: the exact hit IDs and distances
            // do not depend on lighting, material colors or reflection weight.
            const auto lights=_lighting.uniforms(settings);
            const auto hint_view=(_preview_active&&_preview_view)?*_preview_view:(_hit_view?*_hit_view:view);
            auto &hint_image=_preview_active?_preview_hits[_preview_index]:_reflection_hits[_hit_index];
            const U history=_preview_active&&_preview_view?_preview_step:(_reflection_history?1u:0u);
            const float old_aspect=float(size.x)/float(size.y);
            const auto old_right=hint_view.right/(hint_view.tan_half_fov*old_aspect),old_up=hint_view.up/hint_view.tan_half_fov;
            const bool preview_needs_refresh=_preview_active&&
                (_preview_step!=step||_shaded_output!=&output||!_shaded_settings||*_shaded_settings!=settings||changed);
            // Refresh a preview on a setting change even after input settles.
            // Exact hits already calculated for this view remain valid.
            if(preview||(settled&&step>1u&&settings.reflectivity>0.f&&_preview_active&&preview_needs_refresh)){
                if(retain_output&&!moving&&!preview_needs_refresh&&_preview_active)return false;
                const U next=_preview_index^1u;
                const auto grid=luisa::make_uint2((size.x+step-1u)/step,(size.y+step-1u)/step);
                stream<<_preview_trace(_preview_color,hint_image,_preview_hits[next],
                    view.position,view.forward,ray_right,ray_up,_probe_origin,step,_face,history,
                    hint_view.position,hint_view.forward,old_right,old_up,U(settings.model_materials),
                    lights.sun,lights.sky,lights.f,lights.r,lights.u,lights.valid).dispatch(grid);
                mark(_profile_sample.trace);
                stream<<_preview_resolve(output,_preview_color,_preview_hits[next],
                    view.position,view.forward,ray_right,ray_up,_probe_origin,step,_face,
                    settings.reflectivity,U(settings.model_materials),
                    lights.sun,lights.sky,lights.f,lights.r,lights.u,lights.valid).dispatch(size);
                mark(_profile_sample.resolve);
                finish_profile();
                _preview_index=next;_preview_step=step;_preview_view=view;_preview_active=true;
                _reflection_valid=false;
                _shaded_settings=settings;_shaded_output=&output;
                return true;
            }
            if(settled&&step>1u&&settings.reflectivity>0.f&&_preview_active&&!_reflection_valid){
                // Keep displaying the last responsive preview while exact
                // reflection hits are regenerated in small, cancelable strips.
                // The old preview is an immutable hint source throughout this
                // refinement, and the final full-resolution image is published
                // only after every row is complete.
                const U next=_hit_index^1u;
                if(background_ready&&_refine_row<size.y){
                    // At most the smaller of 1/32 screen and the current
                    // preview ray budget. Never queue another strip until the
                    // GPU completes the previous one.
                    const U rows_per_frame=std::max(1u,std::min(size.y/32u,
                        (size.y+step*step-1u)/(step*step)));
                    const U rows=std::min(rows_per_frame,size.y-_refine_row);
                    stream<<_trace_raster(hint_image,_reflection_hits[next],
                        view.position,view.forward,ray_right,ray_up,_probe_origin,
                        _face,history,hint_view.position,hint_view.forward,old_right,old_up,_refine_row)
                        .dispatch(luisa::make_uint2(size.x,rows));
                    stream<<_background_done.signal();
                    _background_inflight=true;
                    _refine_row+=rows;
                }
                if(_refine_row<size.y||_background_inflight){
                    if(retain_output)return false;
                    stream<<_preview_resolve(output,_preview_color,_preview_hits[_preview_index],
                        view.position,view.forward,ray_right,ray_up,_probe_origin,_preview_step,_face,
                        settings.reflectivity,U(settings.model_materials),
                        lights.sun,lights.sky,lights.f,lights.r,lights.u,lights.valid).dispatch(size);
                    return true;
                }
                _hit_index=next;_hit_view=view;
                _reflection_valid=true;_reflection_history=true;
                _refine_row=0u;_preview_active=false;changed=true;
            }
            _preview_active=false;
            _refine_row=0u;
            if(settings.reflectivity>0.f&&!_reflection_valid){
                const U next=_hit_index^1u;
                if(_fuse_moving)
                    stream<<_moving_raster(output,hint_image,_reflection_hits[next],
                        view.position,view.forward,ray_right,ray_up,_probe_origin,
                        _face,history,hint_view.position,hint_view.forward,old_right,old_up,
                        settings.reflectivity,U(settings.model_materials),
                        lights.sun,lights.sky,lights.f,lights.r,lights.u,lights.valid).dispatch(size);
                else
                    stream<<_trace_raster(hint_image,_reflection_hits[next],
                        view.position,view.forward,ray_right,ray_up,_probe_origin,
                        _face,history,hint_view.position,hint_view.forward,old_right,old_up,0u).dispatch(size);
                mark(_profile_sample.trace);
                _hit_index=next;
                _hit_view=view;
                _reflection_valid=true;
                _reflection_history=true;
                if(_fuse_moving){
                    if(profile)_profile_sample.fused=true;
                    finish_profile();
                    _shaded_settings=settings;
                    _shaded_output=&output;
                    return true;
                }
                changed=true;
            }
            if(retain_output&&!changed&&_shaded_output==&output&&_shaded_settings&&*_shaded_settings==settings)
                return false;
            stream<<_raster(output,_reflection_hits[_hit_index],view.position,view.forward,ray_right,ray_up,
                settings.reflectivity,U(settings.model_materials),
                lights.sun,lights.sky,lights.f,lights.r,lights.u,lights.valid).dispatch(size);
            mark(_profile_sample.resolve);
            finish_profile();
            _shaded_settings=settings;
            _shaded_output=&output;
            return true;
        }
    };

}
