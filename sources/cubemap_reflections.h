#pragma once

#include <array>
#include <cmath>
#include <limits>
#include <luisa/backends/ext/native_shader_ext.h>

namespace research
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

}

#include "sources/direct_lighting.h"
#include "sources/reflection_geometry.h"

namespace research
{
    class CubemapReflections final : public Experiment
    {
    private:
        using F3=luisa::float3;
        using U=uint32_t;
        using Image=lcompute::Image<float>;
        using MainShader=lcompute::Shader2D<Image,F3,F3,F3,F3,float,float,U>;
        using TraceShader=lcompute::Shader2D<F3,F3,F3,F3,F3,float,U>;

        lcompute::Device &_gpu;
        const GpuScene &_scene;
        DirectLighting _lighting;
        ReflectionGeometry _reflection_geometry;
        MainShader _raster;
        TraceShader _trace_raster;
        lcompute::Buffer<luisa::uint2> _reflection_hits;
        lcompute::Image<U> _primary_visibility,_cube_visibility,_shadow_visibility,_sun_visibility;
        lcompute::DepthBuffer _primary_depth,_cube_depth,_shadow_depth,_sun_depth;
        std::unique_ptr<lcompute::NativeRasterShader> _static_raster;
        U _face=0u;

        // The proxy box and capture location are independent. The ray is
        // intersected in world space; no camera-centred movement or depth warping.
        lcompute::Float3 box_direction(lcompute::Float3 origin,lcompute::Float3 p,lcompute::Float3 r)
        {
            using namespace lcompute;
            using namespace probes;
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

        // Exact hit shading is deliberately nonrecursive: the hit receives
        // the same direct light as a cubemap capture, never another reflection
        // or a diffuse bounce. This also covers surfaces invisible to all probes.
        lcompute::Float3 hit_radiance(lcompute::UInt id,lcompute::Float3 p,
            lcompute::Float3 ray,lcompute::UInt materials)
        {
            using namespace lcompute;
            Float3 result=geometry_color(id,p,materials);
            {
                auto n=probes::normal(_scene,id,ray,p);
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
            using namespace lcompute;using namespace probes;
            UInt candidate=INVALID;
            if_(ready!=0u,[&]{candidate=_reflection_geometry.hint(box_direction(probe,p,l));});
            return _reflection_geometry.trace_exact(triangle,candidate,origin,l);
        }

        // Raster owns the primary hit. The perspective-correct camera-space
        // depth attachment already describes that hit; do not intersect the
        // same triangle again just to reconstruct its position.
        auto primary_hit(lcompute::UInt2 xy,lcompute::Float3 d,lcompute::Float3 forward)
        {
            using namespace lcompute;using namespace probes;
            auto q=_primary_visibility->read(xy);
            Float t=as<float>(q.y)/max(dot(d,forward),1e-6f);
            Bool valid=(q.x<U(_scene.triangle_count))&finite_scalar(t)&(t>0.f)&(t<1e29f);
            return std::pair{ite(valid,t,1e30f),ite(valid,q.x,INVALID)};
        }

        TraceShader make_trace()
        {
            using namespace lcompute;using namespace probes;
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
                luisa::make_uint2(probes::SIDE), 1u, false, true);
            _primary_depth = _gpu.create_depth_buffer(DepthFormat::D32, resolution);
            _cube_depth = _gpu.create_depth_buffer(DepthFormat::D32, luisa::make_uint2(probes::SIDE));
            _shadow_visibility=_gpu.create_image<U>(PixelStorage::INT2,luisa::make_uint2(DirectLighting::SIDE),1u,false,true);
            _shadow_depth=_gpu.create_depth_buffer(DepthFormat::D32,luisa::make_uint2(DirectLighting::SIDE));
            _sun_visibility=_gpu.create_image<U>(PixelStorage::INT2,luisa::make_uint2(DirectLighting::SUN_SIDE),1u,false,true);
            _sun_depth=_gpu.create_depth_buffer(DepthFormat::D32,luisa::make_uint2(DirectLighting::SUN_SIDE));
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
                1.f, .0001f, probes::SIDE, probes::SIDE);
            _reflection_geometry.capture(stream,face);
        }

        MainShader make_main()
        {
            using namespace lcompute;using namespace probes;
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
        CubemapReflections(lcompute::Device &gpu, const GpuScene &scene, luisa::uint2 resolution)
            : _gpu(gpu), _scene(scene), _lighting(scene), _reflection_geometry(scene)
        {
            _reflection_hits=gpu.create_buffer<luisa::uint2>(size_t(resolution.x)*resolution.y);
            init_raster(resolution);
            _lighting.init(gpu,_shadow_visibility,_sun_visibility);
            _reflection_geometry.init(gpu,_cube_visibility);
            _raster=make_main();_trace_raster=make_trace();
        }

        const char *name() const override{return "Direct lighting + parallax reflections";}
        bool render(lcompute::Stream &stream, const Frame &frame, Image &output) override
        {
            _lighting.update(stream,frame,[&](F3 eye,F3 f,F3 r,F3 u,float extent,float ortho,bool sun){
                auto &visibility=sun?_sun_visibility:_shadow_visibility;
                auto &depth=sun?_sun_depth:_shadow_depth;
                U side=sun?DirectLighting::SUN_SIDE:DirectLighting::SIDE;
                draw(stream,visibility,depth,eye,f,r,u,extent,.0001f,side,side,ortho);
            });
            if(_face<6u){
                raster_capture(stream,frame.initial_probe,_face);
                ++_face;
            }
            auto size=output.size();
            draw(stream,_primary_visibility,_primary_depth,frame.position,frame.forward,frame.right,frame.up,
                frame.tan_half_fov,.0001f,size.x,size.y);
            if(frame.reflectivity>0.f)
                stream<<_trace_raster(frame.position,frame.forward,frame.right,frame.up,frame.initial_probe,
                    frame.tan_half_fov,U(_face==6u)).dispatch(size);
            stream<<_raster(output,frame.position,frame.forward,frame.right,frame.up,
                frame.tan_half_fov,frame.reflectivity,U(frame.material_colors)).dispatch(size);
            return true;
        }
    };
}
