#pragma once

// Included after the cubemap coordinate helpers. Geometry is captured in
// exactly the same six passes as radiance. Probe-only lookup stays ray-free;
// exact mode optionally validates the nearest surface against the scene BVH.
namespace research
{
    class ReflectionGeometry
    {
        using U=uint32_t;
        using F2=luisa::float2;
        using F3=luisa::float3;
        static constexpr U SIDE=probes::SIDE,LEVELS=probes::LEVELS;
        static constexpr U BASE=6u*SIDE*SIDE,TEXELS=probes::TEXELS,COUNT=probes::COUNT;
        static constexpr U INVALID=probes::INVALID;
        const GpuScene &_scene;
        lcompute::Buffer<float> _radial,_radial_scratch;
        lcompute::Buffer<U> _ids,_ids_scratch,_normals,_normals_scratch;
        lcompute::Buffer<F2> _bounds,_bounds_scratch;
        lcompute::Shader1D<F3> _base;
        lcompute::Shader1D<U> _reduce,_publish_bounds,_publish_geometry;

        struct Axes {lcompute::Float3 f,x,y;};
        static Axes axes(lcompute::UInt face)
        {
            using namespace lcompute;
            Float3 f=make_float3(1.f,0.f,0.f),x=make_float3(0.f,0.f,-1.f),y=make_float3(0.f,-1.f,0.f);
            if_(face==1u,[&]{f=make_float3(-1.f,0.f,0.f);x=make_float3(0.f,0.f,1.f);});
            if_(face==2u,[&]{f=make_float3(0.f,1.f,0.f);x=make_float3(1.f,0.f,0.f);y=make_float3(0.f,0.f,1.f);});
            if_(face==3u,[&]{f=make_float3(0.f,-1.f,0.f);x=make_float3(1.f,0.f,0.f);y=make_float3(0.f,0.f,-1.f);});
            if_(face==4u,[&]{f=make_float3(0.f,0.f,1.f);x=make_float3(1.f,0.f,0.f);});
            if_(face==5u,[&]{f=make_float3(0.f,0.f,-1.f);x=make_float3(-1.f,0.f,0.f);});
            return {f,x,y};
        }

        static lcompute::UInt index(lcompute::UInt face,lcompute::Int x,lcompute::Int y)
        {
            using namespace lcompute;using namespace probes;
            UInt f=face;Int ix=x,iy=y;
            if_((x<0)|(y<0)|(x>=int(SIDE))|(y>=int(SIDE)),[&]{
                auto [other,uv]=coordinates(direction(face,
                    (cast<float>(x)+.5f)*2.f/float(SIDE)-1.f,
                    (cast<float>(y)+.5f)*2.f/float(SIDE)-1.f));
                f=other;
                ix=cast<int>(floor((uv.x*.5f+.5f)*float(SIDE)));
                iy=cast<int>(floor((uv.y*.5f+.5f)*float(SIDE)));
            });
            return f*SIDE*SIDE+cast<U>(clamp(iy,0,int(SIDE)-1))*SIDE+
                cast<U>(clamp(ix,0,int(SIDE)-1));
        }

        static lcompute::Float3 texel_direction(lcompute::UInt i)
        {
            using namespace lcompute;using namespace probes;
            UInt q=i%(SIDE*SIDE);
            return direction(i/(SIDE*SIDE),(cast<float>(q%SIDE)+.5f)*2.f/float(SIDE)-1.f,
                (cast<float>(q/SIDE)+.5f)*2.f/float(SIDE)-1.f);
        }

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

        // Bound the radial depth of a captured triangle over a whole
        // angular cell, not just its center sample. The denominator of
        // plane/ray intersection is linear in cube UV; its extrema are at
        // the corners. The direction length has independent analytic bounds.
        // Fall back to the triangle's vertex radius at grazing angles.
        lcompute::Float2 triangle_bounds(lcompute::UInt id,lcompute::Float3 center,
            const Axes &a,lcompute::Float2 lo,lcompute::Float2 hi)
        {
            using namespace lcompute;
            auto p=_scene.triangles->read(id*5u).xyz()-center;
            auto e1=_scene.triangles->read(id*5u+1u).xyz(),e2=_scene.triangles->read(id*5u+2u).xyz();
            Float3 n=normalize(cross(e1,e2));
            Float c=dot(n,p);
            if_(c<0.f,[&]{n=-n;c=-c;});
            Float x=dot(n,a.x),y=dot(n,a.y),f=dot(n,a.f);
            Float d0=f+min(x*lo.x,x*hi.x)+min(y*lo.y,y*hi.y);
            Float d1=f+max(x*lo.x,x*hi.x)+max(y*lo.y,y*hi.y);
            Float min_u=max(max(lo.x,-hi.x),0.f),min_v=max(max(lo.y,-hi.y),0.f);
            Float max_u=max(abs(lo.x),abs(hi.x)),max_v=max(abs(lo.y),abs(hi.y));
            Float low=c,high=max(length(p),max(length(p+e1),length(p+e2)));
            if_(d1>1e-8f,[&]{low=max(low,c*sqrt(1.f+min_u*min_u+min_v*min_v)/d1);});
            if_(d0>1e-8f,[&]{high=min(high,c*sqrt(1.f+max_u*max_u+max_v*max_v)/d0);});
            // Small conservative numerical padding, also useful at face seams.
            Float pad=max(high*2e-5f,1e-5f);
            return make_float2(max(low-pad,0.f),high+pad);
        }

        // Exit time of a ray from one angular cube cell. Each side is a
        // linear half-space through the probe origin. This is a DDA over
        // angular cells, not fixed-distance ray marching.
        static lcompute::Float cell_exit(lcompute::Float3 q,lcompute::Float3 r,
            const Axes &a,lcompute::Float2 lo,lcompute::Float2 hi,
            lcompute::Float start,lcompute::Float limit)
        {
            using namespace lcompute;
            Float end=limit;
            auto clip=[&](Float3 plane){
                Float slope=dot(r,plane);
                if_(slope< -1e-8f,[&]{
                    end=min(end,start+max(dot(q,plane),0.f)/(-slope));
                });
            };
            clip(a.x-a.f*lo.x);clip(a.f*hi.x-a.x);
            clip(a.y-a.f*lo.y);clip(a.f*hi.y-a.y);
            return end;
        }

        lcompute::Float candidate(lcompute::UInt slot,lcompute::UInt id,lcompute::UInt texel,
            lcompute::UInt receiver,lcompute::Float3 center,lcompute::Float3 p,lcompute::Float3 r,
            lcompute::Float start,lcompute::Float end,lcompute::UInt central,lcompute::Float epsilon)
        {
            using namespace lcompute;
            Float result=1e30f;
            if_((id!=INVALID)&(id!=receiver)&(id<U(_scene.triangles.size()/5u)),[&]{
                UInt address=slot*BASE+texel;
                auto n=unpack(_normals->read(address));
                // Captures are one-sided observations. Reject a reflection
                // hitting the uncaptured side of that same surface.
                if_(dot(n,r)<-.0001f,[&]{
                    auto a=_scene.triangles->read(id*5u).xyz();
                    auto e1=_scene.triangles->read(id*5u+1u).xyz(),e2=_scene.triangles->read(id*5u+2u).xyz();
                    auto q=cross(r,e2),delta=p-a;
                    Float det=dot(e1,q);
                    if_(abs(det)>1e-20f,[&]{
                        Float u=dot(delta,q)/det;
                        auto vq=cross(delta,e1);
                        Float v=dot(r,vq)/det,t=dot(e2,vq)/det;
                        if_((u>=-.0001f)&(v>=-.0001f)&(u+v<=1.0001f)&
                            (t>=max(epsilon,start-epsilon))&(t<=end+epsilon),[&]{
                            // Confirm the candidate really owns the source
                            // depth and was not a raster reconstruction error.
                            auto gn=cross(e1,e2);
                            auto d=texel_direction(texel);
                            Float plane=dot(gn,a-center),den=dot(gn,d);
                            Float stored=_radial->read(address);
                            if_(abs(den)>1e-20f,[&]{
                                Float predicted=plane/den;
                                Float tolerance=max(epsilon*4.f,stored*.002f);
                                if_((predicted>0.f)&(abs(predicted-stored)<=tolerance),[&]{
                                    // Neighbouring IDs fill subpixel edges,
                                    // but must not cross a nearer captured layer.
                                    UInt ci=slot*BASE+central;
                                    UInt other=_ids->read(ci);
                                    Bool visible=true;
                                    if_((other!=INVALID)&(other!=id),[&]{
                                        Float cd=dot(gn,texel_direction(central));
                                        if_(abs(cd)>1e-20f,[&]{
                                            Float projected=plane/cd,observed=_radial->read(ci);
                                            visible=(projected>0.f)&(projected<=observed+max(epsilon*4.f,observed*.003f));
                                        });
                                    });
                                    if_(visible,[&]{result=t;});
                                });
                            });
                        });
                    });
                });
            });
            return result;
        }

    public:
        struct Hit {lcompute::Float distance; lcompute::UInt id,texel; lcompute::Bool valid,complete;};
        explicit ReflectionGeometry(const GpuScene &scene):_scene(scene){}

        void init(lcompute::Device &gpu)
        {
            using namespace lcompute;using namespace probes;
            _radial=gpu.create_buffer<float>(COUNT*BASE);_radial_scratch=gpu.create_buffer<float>(BASE);
            _ids=gpu.create_buffer<U>(COUNT*BASE);_ids_scratch=gpu.create_buffer<U>(BASE);
            _normals=gpu.create_buffer<U>(COUNT*BASE);_normals_scratch=gpu.create_buffer<U>(BASE);
            _bounds=gpu.create_buffer<F2>(COUNT*TEXELS);_bounds_scratch=gpu.create_buffer<F2>(TEXELS);

            _base=gpu.compile<1>([&](Float3 center){
                UInt i=dispatch_id().x,face=i/(SIDE*SIDE),q=i%(SIDE*SIDE);
                Int x=cast<int>(q%SIDE),y=cast<int>(q/SIDE);
                Float2 lo=make_float2(cast<float>(x),cast<float>(y))*2.f/float(SIDE)-1.f;
                Float2 hi=lo+2.f/float(SIDE);
                auto a=axes(face);
                Float low=1e30f,high=0.f;
                // Include one ring of adjacent observed triangles; their
                // planes are bounded over THIS cell before mip reduction.
                for(auto k:dynamic_range(9u)){
                    UInt j=index(face,x+cast<int>(k%3u)-1,y+cast<int>(k/3u)-1);
                    UInt id=_ids_scratch->read(j);
                    if_(id!=INVALID,[&]{
                        auto b=triangle_bounds(id,center,a,lo,hi);
                        if_(b.x<=b.y,[&]{low=min(low,b.x);high=max(high,b.y);});
                    });
                }
                _bounds_scratch->write(i,make_float2(low,high));
            });
            _reduce=gpu.compile<1>([&](UInt level){
                UInt w=SIDE>>level,prev=w*2u;
                UInt i=dispatch_id().x,face=i/(w*w),q=i%(w*w);
                UInt x=(q%w)*2u,y=(q/w)*2u;
                Float low=1e30f,high=0.f;
                for(U k=0;k<4u;++k){
                    auto b=_bounds_scratch->read(offset(UInt(SIDE),prev)+face*prev*prev+
                        (y+(k>>1u))*prev+x+(k&1u));
                    low=min(low,b.x);high=max(high,b.y);
                }
                _bounds_scratch->write(offset(UInt(SIDE),w)+i,make_float2(low,high));
            });
            _publish_bounds=gpu.compile<1>([&](UInt slot){
                UInt i=dispatch_id().x;_bounds->write(slot*TEXELS+i,_bounds_scratch->read(i));
            });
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
                Float3 gn=normalize(cross(_scene.triangles->read(id*5u+1u).xyz(),
                    _scene.triangles->read(id*5u+2u).xyz()));
                if_(dot(gn,d)>0.f,[&]{gn=-gn;});
                n=pack(gn);
            });
            _ids_scratch->write(i,id);_normals_scratch->write(i,n);
            _radial_scratch->write(i,ite(id!=INVALID,t,1e30f));
        }

        void build(lcompute::Stream &stream,U level,F3 center)
        {
            if(level==0u)stream<<_base(center).dispatch(BASE);
            else{U w=SIDE>>level;stream<<_reduce(level).dispatch(6u*w*w);}
        }

        void publish(lcompute::Stream &stream,U slot)
        {
            stream<<_publish_geometry(slot).dispatch(BASE)<<_publish_bounds(slot).dispatch(TEXELS);
        }

        // Traverse hierarchical angular cells in increasing distance from
        // the reflecting surface. At the leaf, intersect the actual captured
        // triangle IDs. No depth interpolation across silhouettes.
        Hit intersect(lcompute::UInt slot,lcompute::UInt receiver,lcompute::Float3 center,
            lcompute::Float3 p,lcompute::Float3 r,lcompute::Float limit)
        {
            using namespace lcompute;using namespace probes;
            Float epsilon=max(1e-5f,1e-6f*max(abs(p.x),max(abs(p.y),abs(p.z))));
            Float t=epsilon,best=1e30f;UInt best_id=INVALID,best_texel=INVALID,level=LEVELS-1u,visits=0u;
            Float3 origin=p-center;
            loop([&]{
                if_((t>=limit)|(visits>=128u)|(best_id!=INVALID),[&]{break_();});
                visits+=1u;
                // A tiny forward probe resolves exact angular boundaries.
                Float start=min(t+epsilon*.25f,limit);
                auto q=origin+r*start;
                Float3 angular=ite(dot(q,q)>1e-16f,q,r);
                auto [face,uv]=coordinates(angular);
                auto a=axes(face);
                UInt w=SIDE>>level;
                auto cell=clamp(floor((uv*.5f+.5f)*cast<float>(w)),make_float2(0.f),make_float2(cast<float>(w)-1.f));
                auto lo=cell*2.f/cast<float>(w)-1.f,hi=lo+2.f/cast<float>(w);
                Float end=cell_exit(q,r,a,lo,hi,start,limit);
                end=max(end,min(t+epsilon,limit));
                UInt x=cast<U>(cell.x),y=cast<U>(cell.y);
                auto bounds=_bounds->read(slot*TEXELS+offset(UInt(SIDE),w)+face*w*w+y*w+x);
                auto v0=origin+r*t,v1=origin+r*end;
                Float closest=clamp(-dot(v0,r),0.f,max(end-t,0.f));
                Float low=length(v0+r*closest),high=max(length(v0),length(v1));
                Bool overlap=(bounds.x<=bounds.y)&(low<=bounds.y+epsilon)&(high>=bounds.x-epsilon);
                if_(overlap&(level>0u),[&]{level-=1u;}).else_([&]{
                    if_(overlap,[&]{
                        UInt central=face*SIDE*SIDE+y*SIDE+x;
                        UInt main_id=_ids->read(slot*BASE+central);
                        Float primary=candidate(slot,main_id,central,receiver,center,p,r,t,end,central,epsilon);
                        if_(primary<best,[&]{best=primary;best_id=main_id;best_texel=central;});
                        for(auto k:dynamic_range(9u)){
                            if_(k!=4u,[&]{
                                UInt texel=index(face,cast<int>(x)+cast<int>(k%3u)-1,
                                    cast<int>(y)+cast<int>(k/3u)-1);
                                UInt id=_ids->read(slot*BASE+texel);
                                if_((id!=main_id)|(primary>=1e29f),[&]{
                                    Float hit=candidate(slot,id,texel,receiver,center,p,r,t,end,central,epsilon);
                                    if_(hit<best,[&]{best=hit;best_id=id;best_texel=texel;});
                                });
                            });
                        }
                    });
                    t=end+epsilon*.25f;level=min(level+1u,LEVELS-1u);
                });
            });
            return {best,best_id,best_texel,best_id!=INVALID,(best_id!=INVALID)|(t>=limit)};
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
                if_((id!=receiver)&(id<U(_scene.triangles.size()/5u)),[&]{
                    auto p=_scene.triangles->read(id*5u).xyz();
                    auto e1=_scene.triangles->read(id*5u+1u).xyz(),e2=_scene.triangles->read(id*5u+2u).xyz();
                    auto a=project(p-origin),b=project(p+e1-origin),c=project(p+e2-origin);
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
                                if_(direction[a]==0.f,[&]{valid=valid&(make_float4(origin[a])>=lo)&(make_float4(origin[a])<=hi);});
                            }).else_([&]{
                                Float4 x=(lo-origin[a])*inverse[a],y=(hi-origin[a])*inverse[a];
                                Float4 guard=max(abs(x),abs(y))*4e-7f;
                                near_t=max(near_t,min(x,y)-guard);far_t=min(far_t,max(x,y)+guard);
                            });
                        }
                        auto live=valid&(near_t<=far_t);
                        for(U j=0;j<4u;++j){
                            refs[k*4u+j]=ref[j];distances[k*4u+j]=ite(live[j],near_t[j],1e30f);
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

        // A world-space first hit is already known. Test whether this
        // capture actually saw that surface, not just whether the projected
        // direction happens to have a color. Never accept a nearer layer.
        lcompute::Float visibility_score(lcompute::UInt slot,lcompute::UInt hit,
            lcompute::Float3 center,lcompute::Float3 p,lcompute::Float3 gn,
            lcompute::Float receiver_distance)
        {
            using namespace lcompute;using namespace probes;
            Float score=-1.f;
            auto delta=p-center;
            Float depth=length(delta);
            if_((depth>1e-5f)&(dot(gn,-delta)>1e-5f),[&]{
                auto [face,uv]=coordinates(delta);
                auto cell=clamp(floor((uv*.5f+.5f)*float(SIDE)),make_float2(0.f),make_float2(float(SIDE-1u)));
                UInt texel=face*SIDE*SIDE+cast<U>(cell.y)*SIDE+cast<U>(cell.x);
                UInt address=slot*BASE+texel,id=_ids->read(address);
                if_((id!=INVALID)&(id<U(_scene.triangles.size()/5u)),[&]{
                    auto a=_scene.triangles->read(hit*5u);
                    auto d=texel_direction(texel);
                    Float den=dot(gn,d);
                    if_(abs(den)>1e-5f,[&]{
                        Float projected=dot(gn,a.xyz()-center)/den;
                        Float stored=_radial->read(address);
                        auto n=unpack(_normals->read(address));
                        Bool same=(id==hit)|((_scene.triangles->read(id*5u).w==a.w)&
                            (dot(n,gn)>.995f));
                        if_(same&(dot(n,gn)>.99f)&(projected>0.f)&
                            (abs(projected-stored)<=max(1e-4f,stored*.002f)),[&]{
                            // Prefer a frontal capture with a similar footprint,
                            // rather than a grazing or extremely distant probe.
                            Float alignment=clamp(dot(gn,-delta/depth),0.f,1.f);
                            Float ratio=depth/max(receiver_distance,1e-4f);
                            score=alignment/(1.f+abs(log2(max(ratio,1e-4f))));
                            if_(id==hit,[&]{score+=.1f;});
                        });
                    });
                });
            });
            return score;
        }

        lcompute::Bool sky(lcompute::UInt slot,lcompute::Float3 d)
        {
            using namespace lcompute;using namespace probes;
            auto [face,uv]=coordinates(d);
            auto pixel=floor((uv*.5f+.5f)*float(SIDE));
            return _ids->read(slot*BASE+index(face,clamp(cast<int>(pixel.x),0,int(SIDE)-1),
                clamp(cast<int>(pixel.y),0,int(SIDE)-1)))==INVALID;
        }

        // At mip zero, don't interpolate across a foreground silhouette.
        // Match the exact hit's triangle or a coplanar neighbour of the same
        // mesh. Higher roughness still uses the original GGX convolution.
        lcompute::Float3 sharp(const lcompute::Buffer<luisa::float4> &atlas,lcompute::UInt slot,
            lcompute::UInt hit,lcompute::UInt winning_texel,lcompute::Float3 center,lcompute::Float3 p)
        {
            using namespace lcompute;using namespace probes;
            auto [face,uv]=coordinates(normalize(p-center));
            auto pixel=(uv*.5f+.5f)*float(SIDE)-.5f;
            auto cell=floor(pixel+.5f);
            auto a=_scene.triangles->read(hit*5u);
            auto gn=normalize(cross(_scene.triangles->read(hit*5u+1u).xyz(),
                _scene.triangles->read(hit*5u+2u).xyz()));
            Float3 sum=make_float3(0.f);Float total=0.f;
            for(auto k:dynamic_range(9u)){
                Int x=cast<int>(cell.x)+cast<int>(k%3u)-1,y=cast<int>(cell.y)+cast<int>(k/3u)-1;
                UInt i=index(face,x,y),address=slot*BASE+i,id=_ids->read(address);
                if_(id!=INVALID,[&]{
                    auto d=texel_direction(i);
                    Float depth=_radial->read(address),den=dot(gn,d);
                    Bool compatible=id==hit;
                    if_((id!=hit)&(abs(den)>1e-6f),[&]{
                        auto expected=dot(gn,a.xyz()-center)/den;
                        compatible=(_scene.triangles->read(id*5u).w==a.w)&
                            (abs(dot(gn,unpack(_normals->read(address))))>.99f)&
                            (abs(expected-depth)<max(depth*.001f,1e-4f));
                    });
                    if_(compatible,[&]{
                        auto delta=make_float2(cast<float>(x),cast<float>(y))-pixel;
                        Float w=1.f/(.2f+dot(delta,delta));
                        sum+=atlas->read(slot*TEXELS+i).xyz()*w;total+=w;
                    });
                });
            }
            Float3 result=sum/max(total,1e-8f);
            if_((total<=1e-8f)&(winning_texel<BASE),[&]{result=atlas->read(slot*TEXELS+winning_texel).xyz();});
            return result;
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
