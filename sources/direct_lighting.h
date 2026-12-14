#pragma once

// Included after the cubemap coordinate helpers. This is source visibility,
// not a diffuse probe cache: all values are depths of the original geometry.
namespace research
{
    class DirectLighting
    {
        using F3=luisa::float3;
        using F4=luisa::float4;
        using U=uint32_t;
        const GpuScene &_scene;
        lcompute::Buffer<float> _depth;
        lcompute::Buffer<F4> _params;
        lcompute::Buffer<U> _valid;
        lcompute::Shader1D<U,U> _copy;
        lcompute::Shader1D<U,F3,F3,F3,F3,float,U> _trace;
        lcompute::Shader1D<U> _mark;
        std::vector<F4> _data;
        U _next=0u;
        bool _initialized=false;

        static lcompute::Float3 constant(F3 p)
        {return lcompute::make_float3(p.x,p.y,p.z);}

        float radius() const
        {
            auto d=_scene.scene_max-_scene.scene_min;
            return std::max(.505f*std::sqrt(d.x*d.x+d.y*d.y+d.z*d.z),.1f);
        }
        float bias() const{return std::max(.0001f,radius()*1e-5f);}
        F3 center() const{return (_scene.scene_min+_scene.scene_max)*.5f;}

        // Equal-area latitude bands. Each azimuth sample represents its
        // actual solid angle. The polar caps explicitly sample zenith/nadir,
        // important for narrow openings that oblique rays cannot see.
        struct SkySample { F3 f,r,u; float weight; };
        static SkySample sky_sample(U index)
        {
            constexpr float pi=3.14159265359f;
            constexpr U per_hemisphere=21u;
            U j=index%per_hemisphere;
            float sign=index<per_hemisphere?-1.f:1.f;
            float y=1.f,phi=0.f,weight=.04f;
            if(j>0u){
                constexpr U counts[]={4u,6u,10u};
                constexpr float edges[]={.96f,.80f,.50f,0.f};
                --j;
                for(U ring=0u;ring<3u;++ring){
                    if(j<counts[ring]){
                        y=.5f*(edges[ring]+edges[ring+1u]);
                        phi=2.f*pi*(float(j)+(ring==1u?.5f:0.f))/float(counts[ring]);
                        weight=(edges[ring]-edges[ring+1u])/float(counts[ring]);
                        break;
                    }
                    j-=counts[ring];
                }
            }
            float horizontal=std::sqrt(std::max(0.f,1.f-y*y));
            auto f=luisa::make_float3(horizontal*std::cos(phi),sign*y,horizontal*std::sin(phi));
            F3 r=luisa::make_float3(f.z,0.f,-f.x);
            if(horizontal<1e-6f)r=luisa::make_float3(1.f,0.f,0.f);
            float len=std::sqrt(r.x*r.x+r.y*r.y+r.z*r.z);
            r=r*(1.f/std::max(len,1e-6f));
            auto u=luisa::make_float3(f.y*r.z-f.z*r.y,f.z*r.x-f.x*r.z,f.x*r.y-f.y*r.x);
            return {f,r,u,2.f*pi*weight};
        }

        lcompute::Float visibility(lcompute::UInt map,lcompute::Float2 uv,
            lcompute::Float depth,lcompute::Float2 slopes)
        {
            using namespace lcompute;
            auto pixel=(uv*.5f+.5f)*float(SIDE)-.5f;
            auto cell=floor(pixel),frac=pixel-cell;
            Float value=0.f;
            for(U k=0;k<4u;++k){
                Int x=cast<int>(cell.x)+int(k&1u),y=cast<int>(cell.y)+int(k>>1u);
                UInt i=cast<U>(clamp(y,0,int(SIDE-1u)))*SIDE+cast<U>(clamp(x,0,int(SIDE-1u)));
                Float stored=_depth->read(map*SIDE*SIDE+i);
                Float w=(k&1u?frac.x:1.f-frac.x)*(k&2u?frac.y:1.f-frac.y);
                auto delta=make_float2(cast<float>(x),cast<float>(y))-pixel;
                value+=ite(depth+dot(delta,slopes)<=stored+bias()*4.f,1.f,0.f)*w;
            }
            return value;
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
                    Float stored=_depth->read((SKY_MAPS+index*6u+face)*SIDE*SIDE+iy*SIDE+ix);
                    Float w=(k&1u?frac.x:1.f-frac.x)*(k&2u?frac.y:1.f-frac.y);
                    result+=ite(expected<=stored+max(bias()*4.f,len*.0005f),1.f,0.f)*w;
                }
            });
            return result;
        }

    public:
        static constexpr U SIDE=512u,SKY_MAPS=42u;
        explicit DirectLighting(const GpuScene &scene):_scene(scene){}
        U total() const{return SKY_MAPS+6u*_scene.direct_count;}
        U completed() const{return _next;}
        bool ready() const{return _initialized&&_next==total();}

        static F3 face_axis(U face,U axis)
        {
            static constexpr float basis[6][3][3]={
                {{1,0,0},{0,0,-1},{0,1,0}},{{-1,0,0},{0,0,1},{0,1,0}},
                {{0,1,0},{1,0,0},{0,0,-1}},{{0,-1,0},{1,0,0},{0,0,1}},
                {{0,0,1},{1,0,0},{0,1,0}},{{0,0,-1},{-1,0,0},{0,1,0}}
            };
            return luisa::make_float3(basis[face][axis][0],basis[face][axis][1],basis[face][axis][2]);
        }

        void init(lcompute::Device &gpu,const lcompute::Image<U> *raster)
        {
            using namespace lcompute;
            _depth=gpu.create_buffer<float>(size_t(total())*SIDE*SIDE);
            _valid=gpu.create_buffer<U>(1u);
            _data.resize((SKY_MAPS+_scene.direct_count)*3u);
            for(U k=0;k<SKY_MAPS;++k){
                auto q=sky_sample(k);
                _data[k*3u]=luisa::make_float4(q.f.x,q.f.y,q.f.z,q.weight);
                _data[k*3u+1u]=luisa::make_float4(q.r.x,q.r.y,q.r.z,0.f);
                _data[k*3u+2u]=luisa::make_float4(q.u.x,q.u.y,q.u.z,0.f);
            }
            for(U k=0;k<_scene.direct_count;++k){
                const auto &v=_scene.direct[k];U i=(SKY_MAPS+k)*3u;
                _data[i]=luisa::make_float4(v.position.x,v.position.y,v.position.z,0.f);
                _data[i+1u]=luisa::make_float4(v.normal.x,v.normal.y,v.normal.z,0.f);
                _data[i+2u]=luisa::make_float4(v.flux.x,v.flux.y,v.flux.z,v.area);
            }
            _params=gpu.create_buffer<F4>(_data.size());
            _mark=gpu.compile<1>([&](UInt v){_valid->write(0u,v);});
            if(raster){
                _copy=gpu.compile<1>([&,raster](UInt map,UInt perspective){
                    UInt i=dispatch_id().x;
                    auto q=(*raster)->read(make_uint2(i%SIDE,i/SIDE));
                    Float z=1e30f;
                    if_(q.x!=0xffffffffu,[&]{
                        z=as<float>(q.y);
                        Float u=(cast<float>(i%SIDE)+.5f)*2.f/float(SIDE)-1.f;
                        Float v=(cast<float>(i/SIDE)+.5f)*2.f/float(SIDE)-1.f;
                        if_(perspective!=0u,[&]{z*=sqrt(1.f+u*u+v*v);});
                    });
                    _depth->write(map*SIDE*SIDE+i,z);
                });
            }else{
                // Only used once per map on backends without native raster.
                // No shadow rays are dispatched during ordinary shading.
                _trace=gpu.compile<1>([&](UInt map,Float3 eye,Float3 f,Float3 r,Float3 u,Float extent,UInt perspective){
                    UInt i=dispatch_id().x;
                    Float x=(cast<float>(i%SIDE)+.5f)*2.f/float(SIDE)-1.f;
                    Float y=(cast<float>(i/SIDE)+.5f)*2.f/float(SIDE)-1.f;
                    Float3 origin=eye,d=f;
                    if_(perspective!=0u,[&]{d=normalize(f+x*r-y*u);})
                        .else_([&]{origin+=extent*(x*r-y*u);});
                    auto hit=reference_trace(_scene,origin,d,1e30f);
                    _depth->write(map*SIDE*SIDE+i,hit.first);
                });
            }
        }

        template<typename Draw>
        void update(lcompute::Stream &stream,bool raster,Draw draw)
        {
            if(!_initialized){
                stream<<_params.copy_from(_data.data())<<_mark(0u).dispatch(1u);
                _initialized=true;
            }
            if(ready())return;
            U map=_next++;
            bool perspective=map>=SKY_MAPS;
            F3 f,r,u,eye;
            if(perspective){
                U face=(map-SKY_MAPS)%6u;
                f=face_axis(face,0u);r=face_axis(face,1u);u=face_axis(face,2u);
                eye=_scene.direct[(map-SKY_MAPS)/6u].position;
            }else{
                auto q=sky_sample(map);f=q.f;r=q.r;u=q.u;
                eye=center()-f*(2.f*radius());
            }
            if(raster){
                draw(eye,f,r,u,perspective?1.f:radius(),perspective?0.f:4.f*radius());
                stream<<_copy(map,U(perspective)).dispatch(SIDE*SIDE);
            }else stream<<_trace(map,eye,f,r,u,radius(),U(perspective)).dispatch(SIDE*SIDE);
            if(ready())stream<<_mark(1u).dispatch(1u);
        }

        // Lambertian incident irradiance / pi from original sky and emitters.
        // No reflected surface radiance enters this function.
        lcompute::Float3 irradiance(lcompute::Float3 p,lcompute::Float3 n,
            lcompute::Float3 gn,lcompute::Float environment,lcompute::UInt component)
        {
            using namespace lcompute;
            Float3 incoming=make_float3(0.f);
            if_(_valid->read(0u)!=0u,[&]{
                if_((component!=2u)&(environment>0.f),[&]{
                Float sky=0.f,weight=0.f;
                for(auto k:dynamic_range(SKY_MAPS)){
                    auto entry=_params->read(k*3u);
                    auto f=entry.xyz(),r=_params->read(k*3u+1u).xyz(),u=_params->read(k*3u+2u).xyz();
                    auto l=-f;
                    Float w=max(dot(n,l),0.f)*entry.w;weight+=w;
                    if_((w>0.f)&(dot(gn,l)>0.f),[&]{
                        auto v=p-constant(center())+f*(2.f*radius());
                        auto uv=make_float2(dot(v,r),-dot(v,u))/radius();
                        Float2 slopes=make_float2(0.f);
                        Float den=dot(gn,f);
                        if_(abs(den)>.05f,[&]{
                            slopes=make_float2(-dot(gn,r),dot(gn,u))*(2.f*radius()/float(SIDE))/den;
                        });
                        sky+=w*visibility(k,uv,dot(v,f),slopes);
                    });
                }
                incoming+=make_float3(environment*sky/max(weight,1e-6f));
                });
                if_(component!=1u,[&]{
                for(auto k:dynamic_range(_scene.direct_count)){
                    UInt i=(SKY_MAPS+k)*3u;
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
            });
            return safe_radiance(incoming,make_float3(0.f));
        }
    };
}
