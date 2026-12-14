#pragma once

// Capture triangle IDs, radial depth and normals with the radiance cubemap.
// A probe supplies a candidate; the scene BVH proves closest-hit visibility.
namespace research
{
    class ReflectionGeometry
    {
        using U=uint32_t;
        static constexpr U SIDE=probes::SIDE;
        static constexpr U BASE=6u*SIDE*SIDE,COUNT=probes::COUNT;
        static constexpr U INVALID=probes::INVALID;
        const GpuScene &_scene;
        lcompute::Buffer<float> _radial,_radial_scratch;
        lcompute::Buffer<U> _ids,_ids_scratch,_normals,_normals_scratch;
        lcompute::Shader1D<U> _publish_geometry;

        static lcompute::UInt pack(lcompute::Float3 n)
        {
            using namespace lcompute;
            auto q=clamp(n*.5f+.5f,make_float3(0.f),make_float3(1.f))*1023.f+.5f;
            return cast<U>(q.x)|(cast<U>(q.y)<<10u)|(cast<U>(q.z)<<20u);
        }

        static lcompute::Float3 unpack(lcompute::UInt n)
        {
            using namespace lcompute;
            return normalize(make_float3(cast<float>(n&1023u),cast<float>((n>>10u)&1023u),
                cast<float>((n>>20u)&1023u))*(2.f/1023.f)-1.f);
        }

    public:
        explicit ReflectionGeometry(const GpuScene &scene):_scene(scene){}

        void init(lcompute::Device &gpu)
        {
            using namespace lcompute;using namespace probes;
            _radial=gpu.create_buffer<float>(COUNT*BASE);_radial_scratch=gpu.create_buffer<float>(BASE);
            _ids=gpu.create_buffer<U>(COUNT*BASE);_ids_scratch=gpu.create_buffer<U>(BASE);
            _normals=gpu.create_buffer<U>(COUNT*BASE);_normals_scratch=gpu.create_buffer<U>(BASE);
            _publish_geometry=gpu.compile<1>([&](UInt slot){
                UInt i=dispatch_id().x,j=slot*BASE+i;
                _ids->write(j,_ids_scratch->read(i));_normals->write(j,_normals_scratch->read(i));
                _radial->write(j,_radial_scratch->read(i));
            });
        }

        void capture(lcompute::UInt i,lcompute::UInt id,lcompute::Float t,lcompute::Float3 d)
        {
            using namespace lcompute;
            UInt n=0u;
            if_(id!=INVALID,[&]{
                Float3 gn=normalize(cross(_scene.field(id,1u).xyz(),
                    _scene.field(id,2u).xyz()));
                if_(dot(gn,d)>0.f,[&]{gn=-gn;});
                n=pack(gn);
            });
            _ids_scratch->write(i,id);_normals_scratch->write(i,n);
            _radial_scratch->write(i,ite(id!=INVALID,t,1e30f));
        }

        void publish(lcompute::Stream &stream,U slot)
        {
            stream<<_publish_geometry(slot).dispatch(BASE);
        }

        lcompute::UInt hint(lcompute::UInt slot,lcompute::Float3 d)
        {
            using namespace lcompute;using namespace probes;
            auto [face,uv]=coordinates(d);
            auto cell=clamp(floor((uv*.5f+.5f)*float(SIDE)),make_float2(0.f),make_float2(float(SIDE-1u)));
            return _ids->read(slot*BASE+face*SIDE*SIDE+cast<U>(cell.y)*SIDE+cast<U>(cell.x));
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

        lcompute::Float3 debug(lcompute::UInt slot,lcompute::Float3 d,lcompute::UInt mode)
        {
            using namespace lcompute;using namespace probes;
            auto [face,uv]=coordinates(d);
            auto pixel=clamp(floor((uv*.5f+.5f)*float(SIDE)),make_float2(0.f),make_float2(float(SIDE-1u)));
            UInt i=slot*BASE+face*SIDE*SIDE+cast<U>(pixel.y)*SIDE+cast<U>(pixel.x);
            UInt id=_ids->read(i);
            Float3 rgb=make_float3(0.f);
            if_(id!=INVALID,[&]{
                if_(mode==10u,[&]{rgb=make_float3(1.f/(1.f+_radial->read(i)));});
                if_(mode==11u,[&]{rgb=unpack(_normals->read(i))*.5f+.5f;});
                if_(mode==12u,[&]{
                    UInt h=id*0x9e3779b9u+0x85ebca6bu;h^=h>>16u;h*=0x7feb352du;h^=h>>15u;
                    rgb=make_float3(cast<float>(h&255u),cast<float>((h>>8u)&255u),cast<float>((h>>16u)&255u))/255.f;
                });
            });
            return rgb;
        }
    };
}
