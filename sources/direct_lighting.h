#pragma once

// Direct lighting only: a directional sun, static hemispherical sky
// visibility, and original emissive geometry. No surface-to-surface transport.
namespace research
{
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
        lcompute::Shader1D<U,F3,F3,F3,F3> _trace;
        lcompute::Shader1D<U,F3,F3,F3,F3> _trace_sun;
        lcompute::Shader1D<U,U> _mark;
        lcompute::Shader1D<F4,F4,F4,F4,F4,F4> _set;
        lcompute::Shader1D<U> _bake_sky;
        std::vector<F4> _data;
        U _next=0u,_sky_next=0u,_sun_offset=0u;
        uint64_t _revision=~uint64_t(0);
        bool _initialized=false,_sun_ready=false;
        bool _need_sun=true,_need_sky=true,_need_emitters=true;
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
            auto f=_settings->read(3u).xyz(),r=_settings->read(4u).xyz(),u=_settings->read(5u).xyz();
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
            auto a=_scene.triangles->read(id*5u).xyz();
            auto e1=_scene.triangles->read(id*5u+1u).xyz();
            auto e2=_scene.triangles->read(id*5u+2u).xyz();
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
        U total() const{return U(_need_sun)+(_need_emitters?6u*_scene.direct_count:0u);}
        U completed() const{return U(_need_sun&&_sun_ready)+(_need_emitters?_next:0u);}
        U sky_total() const{return _need_sky?_scene.sky_count:0u;}
        U sky_completed() const{return _need_sky?_sky_next:0u;}
        bool ready() const{return _initialized&&completed()==total()&&sky_completed()==sky_total();}

        static F3 face_axis(U face,U axis)
        {
            static constexpr float basis[6][3][3]={
                {{1,0,0},{0,0,-1},{0,1,0}},{{-1,0,0},{0,0,1},{0,1,0}},
                {{0,1,0},{1,0,0},{0,0,-1}},{{0,-1,0},{1,0,0},{0,0,1}},
                {{0,0,1},{1,0,0},{0,1,0}},{{0,0,-1},{-1,0,0},{0,1,0}}
            };
            return luisa::make_float3(basis[face][axis][0],basis[face][axis][1],basis[face][axis][2]);
        }

        void init(lcompute::Device &gpu,const lcompute::Image<U> *raster,const lcompute::Image<U> *sun_raster)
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
            _settings=gpu.create_buffer<F4>(6u);
            _mark=gpu.compile<1>([&](UInt i,UInt v){_valid->write(i,v);});
            _set=gpu.compile<1>([&](Float4 sun,Float4 sky,Float4 emit,Float4 f,Float4 r,Float4 u){
                _settings->write(0u,sun);_settings->write(1u,sky);_settings->write(2u,emit);
                _settings->write(3u,f);_settings->write(4u,r);_settings->write(5u,u);
            });
            if(raster&&sun_raster){
                _copy=gpu.compile<1>([&,raster](UInt map){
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
                _copy_sun=gpu.compile<1>([&,sun_raster]{
                    UInt i=dispatch_id().x;
                    auto q=(*sun_raster)->read(make_uint2(i%SUN_SIDE,i/SUN_SIDE));
                    _sun_depth->write(i,ite(q.x!=0xffffffffu,as<float>(q.y),1e30f));
                });
            }else{
                _trace=gpu.compile<1>([&](UInt map,Float3 eye,Float3 f,Float3 r,Float3 u){
                    UInt i=dispatch_id().x;
                    Float x=(cast<float>(i%SIDE)+.5f)*2.f/float(SIDE)-1.f;
                    Float y=(cast<float>(i/SIDE)+.5f)*2.f/float(SIDE)-1.f;
                    auto hit=reference_trace(_scene,eye,normalize(f+x*r-y*u),1e30f);
                    _depth->write(map*SIDE*SIDE+i,hit.first);
                });
                _trace_sun=gpu.compile<1>([&](UInt start,Float3 eye,Float3 f,Float3 r,Float3 u){
                    UInt i=start+dispatch_id().x;
                    Float x=(cast<float>(i%SUN_SIDE)+.5f)*2.f/float(SUN_SIDE)-1.f;
                    Float y=(cast<float>(i/SUN_SIDE)+.5f)*2.f/float(SUN_SIDE)-1.f;
                    auto hit=reference_trace(_scene,eye+radius()*(x*r-y*u),f,1e30f);
                    _sun_depth->write(i,hit.first);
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
        void update(lcompute::Stream &stream,const Frame &frame,bool raster,Draw draw)
        {
            _need_sun=frame.sun_enabled&&frame.sun_strength>0.f;
            _need_sky=frame.sky_enabled&&frame.environment>0.f;
            _need_emitters=frame.emitters_enabled&&frame.emitter_strength>0.f;
            if(!_initialized){
                stream<<_params.copy_from(_data.data())<<_mark(0u,0u).dispatch(1u)
                    <<_mark(1u,U(_scene.sky_count==0u)).dispatch(1u)
                    <<_mark(2u,U(_scene.direct_count==0u)).dispatch(1u);
                _initialized=true;
            }
            if(frame.sun_azimuth!=_azimuth||frame.sun_elevation!=_elevation){
                _azimuth=frame.sun_azimuth;_elevation=frame.sun_elevation;
                sun_basis(_azimuth,_elevation);
                _sun_ready=false;_sun_offset=0u;
                stream<<_mark(0u,0u).dispatch(1u);
                _revision=~uint64_t(0);
            }
            if(frame.lighting_revision!=_revision){
                _revision=frame.lighting_revision;
                stream<<_set(pack(frame.sun_color*(frame.sun_enabled?frame.sun_strength:0.f)),
                    pack(frame.sky_color*(frame.sky_enabled?frame.environment:0.f)),
                    pack(frame.emitter_color*(frame.emitters_enabled?frame.emitter_strength:0.f)),
                    pack(_sun_f),pack(_sun_r),pack(_sun_u)).dispatch(1u);
            }
            if(_need_sun&&!_sun_ready){
                auto eye=center()-_sun_f*(2.f*radius());
                if(raster){
                    draw(eye,_sun_f,_sun_r,_sun_u,radius(),4.f*radius(),true);
                    stream<<_copy_sun().dispatch(SUN_SIDE*SUN_SIDE);
                    _sun_ready=true;
                }else{
                    U count=std::min(65536u,SUN_SIDE*SUN_SIDE-_sun_offset);
                    stream<<_trace_sun(_sun_offset,eye,_sun_f,_sun_r,_sun_u).dispatch(count);
                    _sun_offset+=count;_sun_ready=_sun_offset==SUN_SIDE*SUN_SIDE;
                }
                if(_sun_ready)stream<<_mark(0u,1u).dispatch(1u);
                return;
            }
            if(_need_emitters&&_next<6u*_scene.direct_count){
                U map=_next++,face=map%6u;
                auto f=face_axis(face,0u),r=face_axis(face,1u),u=face_axis(face,2u);
                auto eye=_scene.direct[map/6u].position;
                if(raster){draw(eye,f,r,u,1.f,0.f,false);stream<<_copy(map).dispatch(SIDE*SIDE);}
                else stream<<_trace(map,eye,f,r,u).dispatch(SIDE*SIDE);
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
        lcompute::Float3 emission(lcompute::Float3 original){return original*_settings->read(2u).xyz();}

        // All values are incident irradiance / pi, ready for multiplication
        // by the receiver's diffuse albedo. Sun strength is normal irradiance.
        lcompute::Float3 irradiance(lcompute::UInt id,lcompute::Float3 p,lcompute::Float3 n,
            lcompute::Float3 gn,lcompute::UInt component)
        {
            using namespace lcompute;
            Float3 incoming=make_float3(0.f);
            auto sun=_settings->read(0u).xyz(),sky=_settings->read(1u).xyz(),emit=_settings->read(2u).xyz();
            if_(((component==0u)|(component==3u))&(_valid->read(0u)!=0u)&(dot(sun,sun)>0.f),[&]{
                auto l=-_settings->read(3u).xyz();
                Float cosine=max(dot(n,l),0.f);
                if_((cosine>0.f)&(dot(gn,l)>0.f),[&]{
                    incoming+=sun*(cosine*sun_visibility(p,gn)/probes::PI);
                });
            });
            if_(((component==0u)|(component==1u))&(_valid->read(1u)!=0u)&(dot(sky,sky)>0.f),[&]{
                if(_scene.sky_count>0u)incoming+=sky*sky_visibility(id,p,gn);
            });
            if_(((component==0u)|(component==2u))&(_valid->read(2u)!=0u)&(dot(emit,emit)>0.f),[&]{
                for(auto k:dynamic_range(_scene.direct_count)){
                    UInt i=k*3u;
                    auto source=_params->read(i).xyz(),sn=_params->read(i+1u).xyz();
                    auto flux=_params->read(i+2u);
                    auto d=source-p;
                    Float d2=dot(d,d);
                    auto l=d/sqrt(max(d2,1e-12f));
                    Float c=max(dot(n,l),0.f),e=abs(dot(sn,-l));
                    if_((d2>bias()*bias())&(c>0.f)&(dot(gn,l)>0.f)&(e>0.f),[&]{
                        incoming+=emit*flux.xyz()*(c*e*source_visibility(source,p,gn,k)/
                            (probes::PI*max(d2+flux.w/probes::PI,bias()*bias())));
                    });
                }
            });
            return safe_radiance(incoming,make_float3(0.f));
        }
    };
}
