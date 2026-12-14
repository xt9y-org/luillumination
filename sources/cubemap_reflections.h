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
        static constexpr uint32_t LEVELS = 9u;
        static constexpr uint32_t TEXELS = 8u * SIDE * SIDE - 2u;
        static constexpr uint32_t COUNT = 4u;
        static constexpr uint32_t INVALID = 0xffffffffu;
        static constexpr float PI = 3.14159265359f;

        static auto direction(UInt face, Float u, Float v)
        {
            Float3 d = make_float3(1.f, -v, -u);
            if_(face == 1u, [&] { d = make_float3(-1.f, -v, u); });
            if_(face == 2u, [&] { d = make_float3(u, 1.f, v); });
            if_(face == 3u, [&] { d = make_float3(u, -1.f, -v); });
            if_(face == 4u, [&] { d = make_float3(u, -v, 1.f); });
            if_(face == 5u, [&] { d = make_float3(-u, -v, -1.f); });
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

        static auto offset(UInt side, UInt width)
        {
            return 8u * (side * side - width * width);
        }

        // Remap taps crossing a face edge onto the adjacent face.
        static auto tap(const Buffer<luisa::float4> &atlas, UInt base, UInt side, UInt width,
            UInt face, Int x, Int y)
        {
            UInt f = face;
            Int ix = x, iy = y;
            if_((x < 0) | (y < 0) | (x >= cast<int>(width)) | (y >= cast<int>(width)), [&] {
                Float u = (cast<float>(x) + .5f) * 2.f / cast<float>(width) - 1.f;
                Float v = (cast<float>(y) + .5f) * 2.f / cast<float>(width) - 1.f;
                auto [nf, uv] = coordinates(direction(face, u, v));
                f = nf;
                ix = cast<int>(floor((uv.x * .5f + .5f) * cast<float>(width)));
                iy = cast<int>(floor((uv.y * .5f + .5f) * cast<float>(width)));
            });
            UInt cx = cast<uint32_t>(clamp(ix, 0, cast<int>(width) - 1));
            UInt cy = cast<uint32_t>(clamp(iy, 0, cast<int>(width) - 1));
            return atlas->read(base + offset(side, width) + f * width * width + cy * width + cx);
        }

        static auto sample(const Buffer<luisa::float4> &atlas, UInt base, UInt side, UInt width,
            Float3 d)
        {
            auto [face, uv] = coordinates(d);
            Float2 p = (uv * .5f + .5f) * cast<float>(width) - .5f;
            Int x = cast<int>(floor(p.x)), y = cast<int>(floor(p.y));
            Float2 t = p - floor(p);
            Float4 result = make_float4(0.f);
            for (uint32_t k = 0; k < 4u; ++k)
            {
                Float4 a = tap(atlas, base, side, width, face, x + int(k & 1u), y + int(k >> 1u));
                Float w = (k & 1u ? t.x : 1.f - t.x) * (k & 2u ? t.y : 1.f - t.y);
                result += a * w;
            }
            return result;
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

        static auto ggx(Float3 n, Float roughness, Float u, Float v)
        {
            Float a = max(roughness * roughness, .001f);
            Float cos_theta = sqrt((1.f - v) / max(1.f + (a * a - 1.f) * v, 1e-6f));
            Float sin_theta = sqrt(max(1.f - cos_theta * cos_theta, 0.f));
            Float3 axis = make_float3(0.f, 1.f, 0.f);
            if_(abs(n.y) > .9f, [&] { axis = make_float3(1.f, 0.f, 0.f); });
            auto x = normalize(cross(axis, n));
            auto y = cross(n, x);
            return normalize(x * (cos(2.f * PI * u) * sin_theta) +
                y * (sin(2.f * PI * u) * sin_theta) + n * cos_theta);
        }

        // Heitz visible-normal GGX sampling, in the actual shading frame.
        static Float3 ggx_visible(Float3 n,Float3 v,Float rough,Float u,Float w)
        {
            Float alpha=max(rough*rough,1e-4f);
            Float3 axis=make_float3(0.f,1.f,0.f);
            if_(abs(n.y)>.9f,[&]{axis=make_float3(1.f,0.f,0.f);});
            auto x=normalize(cross(axis,n)),y=cross(n,x);
            auto vh=normalize(make_float3(alpha*dot(v,x),alpha*dot(v,y),max(dot(v,n),1e-5f)));
            Float lensq=vh.x*vh.x+vh.y*vh.y;
            Float3 t1=make_float3(1.f,0.f,0.f);
            if_(lensq>1e-10f,[&]{t1=make_float3(-vh.y,vh.x,0.f)/sqrt(lensq);});
            auto t2=cross(vh,t1);
            Float radius=sqrt(u),phi=2.f*PI*w;
            Float a=radius*cos(phi),b=radius*sin(phi),blend=.5f*(1.f+vh.z);
            b=(1.f-blend)*sqrt(max(1.f-a*a,0.f))+blend*b;
            auto nh=a*t1+b*t2+sqrt(max(1.f-a*a-b*b,0.f))*vh;
            auto h=normalize(make_float3(alpha*nh.x,alpha*nh.y,max(nh.z,0.f)));
            return normalize(h.x*x+h.y*y+h.z*n);
        }

        static Float smith_lambda(Float cosine,Float alpha)
        {
            Float c=max(cosine,1e-5f);
            return .5f*(sqrt(1.f+alpha*alpha*max(1.f-c*c,0.f)/(c*c))-1.f);
        }

        static Float3 fresnel(Float3 f0,Float cosine)
        {
            Float x=1.f-clamp(cosine,0.f,1.f),x2=x*x;
            return f0+(1.f-f0)*(x2*x2*x);
        }

        // f*cos/pdf for GGX visible-normal sampling with correlated Smith G2.
        static Float3 visible_weight(Float3 n,Float3 v,Float3 l,Float3 h,Float rough,Float3 f0)
        {
            Float a=max(rough*rough,1e-4f);
            Float lv=smith_lambda(dot(n,v),a),ll=smith_lambda(dot(n,l),a);
            return fresnel(f0,dot(v,h))*((1.f+lv)/(1.f+lv+ll));
        }

        static auto trace(const GpuScene &scene,Float3 origin,Float3 dir,Float far_t)
        {
            return reference_trace(scene,origin,dir,far_t);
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
        using F4 = luisa::float4;
        using F3 = luisa::float3;
        using U = uint32_t;
        using Image = lcompute::Image<float>;
        using B4 = lcompute::Buffer<F4>;
        using S1 = lcompute::Shader1D<>;
        using CaptureShader = lcompute::Shader1D<U, F3, float, U, U>;
        using MainShader = lcompute::Shader2D<Image, F3, F3, F3, F3,
            float, float, float, U, U, float, U, U, U, U, U, U, U, U, U>;
        using TraceShader=lcompute::Shader2D<F3,F3,F3,F3,float,float,U,U,float,U,U>;

        lcompute::Device &_gpu;
        const GpuScene &_scene;
        DirectLighting _lighting;
        ReflectionGeometry _reflection_geometry;
        B4 _atlas, _scratch, _source, _metadata, _lut;
        lcompute::Buffer<U> _mesh_probes;
        lcompute::Shader1D<U, U, U> _assign;
        S1 _clear, _build_lut;
        lcompute::Shader1D<U, U, U> _filter;
        lcompute::Shader1D<U> _downsample;
        lcompute::Shader1D<U> _publish;
        lcompute::Shader1D<U, F3, F3, F3> _publish_meta;
        lcompute::Shader1D<U, F3, F3> _box;
        lcompute::Shader1D<U> _remove;
        CaptureShader _capture, _raster_capture;
        MainShader _main, _raster;
        TraceShader _trace_raster;
        lcompute::Buffer<luisa::uint2> _reflection_hits;
        static constexpr U MAX_RAYS=4u;
        lcompute::Image<uint32_t> _primary_visibility, _cube_visibility;
        lcompute::DepthBuffer _primary_depth, _cube_depth, _shadow_depth;
        lcompute::Image<U> _shadow_visibility,_sun_visibility;
        lcompute::DepthBuffer _sun_depth;
        std::unique_ptr<lcompute::NativeRasterShader> _static_raster;

        struct Probe {
            F3 origin{}, lo{}, hi{};
            bool ready = false;
        };
        std::array<Probe, probes::COUNT> _probes{};
        Probe _pending{};
        U _active = 0u, _face = 0u, _geometry_level=0u, _source_level = 1u, _level = 1u, _offset = 0u;
        U _capture_serial = 0u, _remove_serial = 0u, _assignment_serial = 0u, _rebake_serial = 0u;
        bool _initialized = false, _baking = false;
        float _capture_env = .025f;
        uint64_t _capture_lighting_revision=~uint64_t(0);
        bool _capture_materials = false;
        bool _capture_raster = false, _capture_lit = true;
        std::array<bool,probes::COUNT> _refresh{},_published{};

        // The proxy box and capture location are independent. The ray is
        // intersected in world space; no camera-centred movement or depth warping.
        lcompute::Float3 box_direction(lcompute::UInt slot, lcompute::Float3 p, lcompute::Float3 r,
            lcompute::Bool corrected)
        {
            using namespace lcompute;
            using namespace probes;
            auto origin = _metadata->read(slot * 3u).xyz();
            auto lo = _metadata->read(slot * 3u + 1u).xyz();
            auto hi = _metadata->read(slot * 3u + 2u).xyz();
            Float3 d = r;
            if_(corrected, [&] {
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
            });
            return d;
        }

        lcompute::Float3 filtered(lcompute::UInt slot,lcompute::Float3 d,lcompute::Float roughness,
            lcompute::UInt id,lcompute::UInt texel,lcompute::Float3 center,lcompute::Float3 hit)
        {
            using namespace lcompute;using namespace probes;
            Float mip = clamp(roughness, 0.f, 1.f) * float(LEVELS - 1u);
            UInt a = cast<U>(floor(mip)), b = min(a + 1u, LEVELS - 1u);
            UInt base = slot * TEXELS;
            Float3 x=make_float3(0.f);
            if_((id!=INVALID)&(a==0u),[&]{x=_reflection_geometry.sharp(_atlas,slot,id,texel,center,hit);})
                .else_([&]{x=sample(_atlas,base,UInt(SIDE),SIDE>>a,d).xyz();});
            auto y = sample(_atlas, base, UInt(SIDE), SIDE >> b, d).xyz();
            return safe_radiance(x + (y - x) * (mip - cast<float>(a)), make_float3(0.f));
        }

        struct Reflection {lcompute::Float3 radiance; lcompute::UInt coverage;};
        Reflection environment_reflection(lcompute::UInt triangle,lcompute::Float3 p,lcompute::Float3 r,
            lcompute::Float roughness,lcompute::Float3 environment,lcompute::Bool corrected,
            lcompute::Bool depth_aware,lcompute::Bool legacy_fallback)
        {
            using namespace lcompute;using namespace probes;
            UInt mesh=min(_scene.mesh(triangle),std::max(_scene.mesh_count,1u)-1u);
            UInt assigned=min(_mesh_probes->read(mesh),COUNT-1u);
            UInt fallback=INVALID,best_slot=INVALID,best_id=INVALID,best_texel=INVALID;
            Bool observed_sky=false,complete=true;
            Float3 best_center=make_float3(0.f),rgb=environment;
            UInt coverage=0u;
            auto host_center=(_scene.scene_min+_scene.scene_max)*.5f;
            auto host_extent=_scene.scene_max-_scene.scene_min;
            float radius=.51f*std::sqrt(host_extent.x*host_extent.x+host_extent.y*host_extent.y+host_extent.z*host_extent.z);
            Float limit=length(p-make_float3(host_center.x,host_center.y,host_center.z))+std::max(radius,.01f)+.01f;
            Float best=limit;
            // Assigned probe wins exact-distance ties, but another probe can
            // resolve a closer occluder or a surface hidden from that probe.
            for(auto k:dynamic_range(COUNT)){
                UInt slot=(assigned+k)%COUNT;
                auto meta=_metadata->read(slot*3u);
                if_(meta.w>.5f,[&]{
                    if_(fallback==INVALID,[&]{fallback=slot;});
                    if_(corrected&depth_aware,[&]{
                        auto h=_reflection_geometry.intersect(slot,triangle,meta.xyz(),p,r,best);
                        complete=complete&h.complete;
                        if_(h.valid&(h.distance<best),[&]{
                            best=h.distance;best_slot=slot;best_id=h.id;best_texel=h.texel;best_center=meta.xyz();
                        });
                        // An open capture in the outgoing direction is an
                        // approximate environment fallback, not a proven hit.
                        auto q=p+r*limit-meta.xyz();
                        observed_sky=observed_sky|_reflection_geometry.sky(slot,q);
                    });
                });
            }
            if_(best_slot!=INVALID,[&]{
                auto hit=p+r*best;
                auto d=normalize(hit-best_center);
                rgb=filtered(best_slot,d,roughness,best_id,best_texel,best_center,hit);
                coverage=1u;
            }).else_([&]{
                if_(fallback!=INVALID,[&]{
                    if_(!corrected|!depth_aware|legacy_fallback,[&]{
                        auto d=box_direction(fallback,p,r,corrected);
                        rgb=filtered(fallback,d,roughness,UInt(INVALID),UInt(INVALID),make_float3(0.f),make_float3(0.f));
                        coverage=2u;
                    }).else_([&]{
                        rgb=ite(observed_sky&complete,environment,make_float3(0.f));
                        coverage=ite(observed_sky&complete,4u,3u);
                    });
                });
            });
            return {rgb,coverage};
        }

        void compile()
        {
            using namespace lcompute;
            using namespace probes;
            _assign = _gpu.compile<1>([&](UInt slot, UInt mesh, UInt all_meshes) {
                UInt target = ite(all_meshes != 0u, dispatch_id().x, mesh);
                _mesh_probes->write(target, slot);
            });
            _clear = _gpu.compile<1>([&] {
                _metadata->write(dispatch_id().x * 3u, make_float4(0.f));
            });
            _build_lut = _gpu.compile<1>([&] {
                UInt i = dispatch_id().x;
                Float nv = (cast<float>(i % 64u) + .5f) / 64.f;
                Float rough = (cast<float>(i / 64u) + .5f) / 64.f;
                Float3 n = make_float3(0.f, 0.f, 1.f);
                Float3 v = make_float3(sqrt(max(1.f - nv * nv, 0.f)), 0.f, nv);
                Float a = 0.f, b = 0.f;
                for (auto j : dynamic_range(128u))
                {
                    auto h = ggx(n, rough, (cast<float>(j) + .5f) / 128.f, radical_inverse(j));
                    auto l = 2.f * dot(v, h) * h - v;
                    Float nl = max(l.z, 0.f), nh = max(h.z, 1e-5f), vh = max(dot(v, h), 0.f);
                    if_(nl > 0.f, [&] {
                        Float alpha=max(rough*rough,1e-4f);
                        Float g=1.f/(1.f+smith_lambda(nv,alpha)+smith_lambda(nl,alpha));
                        Float vis = g * vh / max(nh * nv, 1e-5f);
                        Float fc = pow(1.f - vh, 5.f);
                        a += (1.f - fc) * vis;
                        b += fc * vis;
                    });
                }
                _lut->write(i, make_float4(a / 128.f, b / 128.f, 0.f, 0.f));
            });

            // Ordinary radiance mip chain used only while baking. The GGX
            // result has its own chain, so it never samples partially filtered data.
            _downsample = _gpu.compile<1>([&](UInt level) {
                UInt width = SIDE >> level, previous = width * 2u;
                UInt i = dispatch_id().x;
                UInt face = i / (width * width), pixel = i % (width * width);
                UInt x = (pixel % width) * 2u, y = (pixel / width) * 2u;
                Float3 sum = make_float3(0.f);
                Float weight = 0.f;
                for (U j = 0u; j < 4u; ++j)
                {
                    UInt sx = x + (j & 1u), sy = y + (j >> 1u);
                    Float u = (cast<float>(sx) + .5f) * 2.f / cast<float>(previous) - 1.f;
                    Float v = (cast<float>(sy) + .5f) * 2.f / cast<float>(previous) - 1.f;
                    Float q = 1.f + u*u + v*v;
                    Float w = 1.f / (q * sqrt(q));
                    auto color = _source->read(offset(UInt(SIDE), previous) +
                        face * previous * previous + sy * previous + sx).xyz();
                    sum += color * w;
                    weight += w;
                }
                _source->write(offset(UInt(SIDE), width) + i,
                    make_float4(sum / max(weight, 1e-8f), 1.f));
            });

            _filter = _gpu.compile<1>([&](UInt level, UInt start, UInt samples) {
                UInt width = SIDE >> level;
                UInt i = start + dispatch_id().x;
                UInt face = i / (width * width), pixel = i % (width * width);
                auto n = direction(face,
                    (cast<float>(pixel % width) + .5f) * 2.f / cast<float>(width) - 1.f,
                    (cast<float>(pixel / width) + .5f) * 2.f / cast<float>(width) - 1.f);
                Float rough = cast<float>(level) / float(LEVELS - 1u);
                Float3 sum = make_float3(0.f);
                Float weight = 0.f;
                for (auto j : dynamic_range(samples))
                {
                    auto h = ggx(n, rough, (cast<float>(j) + .5f) / cast<float>(samples), radical_inverse(j));
                    auto l = normalize(2.f * dot(n, h) * h - n);
                    Float nl = max(dot(n, l), 0.f);
                    if_(nl > 0.f, [&] {
                        // Filtered importance sampling: match source texel
                        // solid angle to the solid angle represented by the GGX sample.
                        Float nh = max(dot(n, h), 0.f);
                        Float a = max(rough * rough, .001f);
                        Float a2 = a*a;
                        Float q = nh*nh*(a2 - 1.f) + 1.f;
                        Float pdf = a2 / max(4.f * PI * q*q, 1e-10f);
                        Float omega = 1.f / max(cast<float>(samples) * pdf, 1e-8f);
                        constexpr float texel_omega = 4.f * PI / float(6u * SIDE * SIDE);
                        Float mip = clamp(.5f * log2(max(omega / texel_omega, 1.f)),
                            0.f, float(LEVELS - 1u));
                        UInt a_mip = cast<U>(floor(mip)), b_mip = min(a_mip + 1u, LEVELS - 1u);
                        auto c0 = sample(_source, UInt(0u), UInt(SIDE), SIDE >> a_mip, l).xyz();
                        auto c1 = sample(_source, UInt(0u), UInt(SIDE), SIDE >> b_mip, l).xyz();
                        sum += (c0 + (c1 - c0) * (mip - cast<float>(a_mip))) * nl;
                        weight += nl;
                    });
                }
                _scratch->write(offset(UInt(SIDE), width) + i,
                    make_float4(safe_radiance(sum / max(weight, 1e-6f), make_float3(0.f)), 1.f));
            });
            _publish = _gpu.compile<1>([&](UInt slot) {
                UInt i = dispatch_id().x;
                _atlas->write(slot * TEXELS + i, _scratch->read(i));
            });
            _publish_meta = _gpu.compile<1>([&](UInt slot, Float3 origin, Float3 lo, Float3 hi) {
                _metadata->write(slot * 3u + 1u, make_float4(lo, 0.f));
                _metadata->write(slot * 3u + 2u, make_float4(hi, 0.f));
                _metadata->write(slot * 3u, make_float4(origin, 1.f));
            });
            _box = _gpu.compile<1>([&](UInt slot, Float3 lo, Float3 hi) {
                _metadata->write(slot * 3u + 1u, make_float4(lo, 0.f));
                _metadata->write(slot * 3u + 2u, make_float4(hi, 0.f));
            });
            _remove = _gpu.compile<1>([&](UInt slot) {
                _metadata->write(slot * 3u, make_float4(0.f));
            });
            _capture = make_capture(nullptr);
            _main = make_main(nullptr);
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

        lcompute::UInt material_hash(lcompute::UInt id)
        {
            using namespace lcompute;
            UInt h=_scene.mesh(id)*0x9e3779b9u+0x85ebca6bu;
            h^=h>>16u;h*=0x7feb352du;h^=h>>15u;
            return h;
        }

        // Exact hit shading is deliberately nonrecursive: the hit receives
        // the same direct light as a cubemap capture, never another reflection
        // or a diffuse bounce. This also covers surfaces invisible to all probes.
        lcompute::Float3 hit_radiance(lcompute::UInt id,lcompute::Float3 p,
            lcompute::Float3 ray,lcompute::UInt materials,lcompute::Bool lit)
        {
            using namespace lcompute;
            Float3 result=geometry_color(id,p,materials);
            if_(lit,[&]{
                auto n=probes::normal(_scene,id,ray,p);
                Float3 gn=normalize(cross(_scene.field(id,1u).xyz(),
                    _scene.field(id,2u).xyz()));
                if_(dot(gn,ray)>0.f,[&]{gn=-gn;});
                result*=_lighting.irradiance(id,p,n,gn,UInt(0u));
            });
            return safe_radiance(result+_lighting.emission(_scene.field(id,4u).xyz()),
                make_float3(0.f));
        }

        struct SurfaceParameters {lcompute::Float rough,reflectivity,metallic;};
        SurfaceParameters surface_parameters(lcompute::UInt id,lcompute::UInt materials,
            lcompute::Float roughness,lcompute::Float mirror,lcompute::UInt override_roughness,
            lcompute::UInt override_reflectivity)
        {
            using namespace lcompute;
            UInt h=material_hash(id);
            Float random_rough=.05f+.9f*cast<float>(h&255u)/255.f;
            Float random_mirror=.05f+.9f*cast<float>((h>>8u)&255u)/255.f;
            Float metal=clamp(_scene.field(id,3u).w,0.f,1.f);
            Float rough=clamp(ite(override_roughness!=0u,roughness,
                ite(materials!=0u,_scene.field(id,4u).w,random_rough)),0.f,1.f);
            Float reflectivity=clamp(ite(override_reflectivity!=0u,mirror,
                ite(materials!=0u,.04f+.96f*metal,random_mirror)),0.f,1.f);
            return {rough,reflectivity,ite((override_reflectivity==0u)&(materials!=0u),metal,0.f)};
        }

        static lcompute::Float3 reflection_normal(lcompute::Float3 n,lcompute::Float3 gn,lcompute::Float3 d)
        {
            using namespace lcompute;
            auto r=d-2.f*dot(d,n)*n;
            return ite((dot(n,-d)<=1e-5f)|(dot(r,gn)<=0.f),gn,n);
        }

        static lcompute::Float3 reflection_sample(lcompute::Float3 n,lcompute::Float3 v,
            lcompute::Float rough,lcompute::UInt k,lcompute::UInt samples)
        {
            using namespace lcompute;using namespace probes;
            Float3 h=n;
            if_(samples>1u,[&]{h=ggx_visible(n,v,rough,(cast<float>(k)+.5f)/cast<float>(samples),
                radical_inverse(k));});
            return h;
        }

        auto trace_sample(lcompute::UInt triangle,lcompute::Float3 p,lcompute::Float3 origin,
            lcompute::Float3 l,lcompute::UInt assigned)
        {
            using namespace lcompute;using namespace probes;
            UInt candidate=INVALID;
            if_(_metadata->read(assigned*3u).w>.5f,[&]{
                candidate=_reflection_geometry.hint(assigned,box_direction(assigned,p,l,Bool(true)));
            });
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
            return _gpu.compile<2>([&](Float3 eye,Float3 forward,Float3 right,Float3 up,
                Float tan_fov,Float mirror,UInt mode,UInt materials,Float roughness,
                UInt override_roughness,UInt override_reflectivity){
                auto xy=dispatch_id().xy(),size=dispatch_size().xy();
                UInt pixel=xy.y*size.x+xy.x;
                auto uv=(make_float2(cast<float>(xy.x),cast<float>(xy.y))+.5f)/
                    make_float2(cast<float>(size.x),cast<float>(size.y));
                auto d=normalize(forward+tan_fov*((2.f*uv.x-1.f)*cast<float>(size.x)/cast<float>(size.y)*right+
                    (1.f-2.f*uv.y)*up));
                auto [t,id]=primary_hit(xy,d,forward);
                if_(id!=INVALID,[&]{
                    auto surface=surface_parameters(id,materials,roughness,mirror,override_roughness,override_reflectivity);
                    if_((surface.reflectivity>0.f)|(mode==1u)|(mode==9u),[&]{
                        auto p=eye+d*t;
                        Float3 gn=normalize(cross(_scene.field(id,1u).xyz(),
                            _scene.field(id,2u).xyz()));
                        if_(dot(gn,d)>0.f,[&]{gn=-gn;});
                        auto n=reflection_normal(normal(_scene,id,d,p),gn,d);
                        Float epsilon=max(1e-5f,1e-6f*max(abs(p.x),max(abs(p.y),abs(p.z))));
                        auto origin=p+gn*epsilon;
                        UInt mesh=min(_scene.mesh(id),std::max(_scene.mesh_count,1u)-1u);
                        UInt assigned=min(_mesh_probes->read(mesh),COUNT-1u);
                        UInt samples=ite(surface.rough<=1e-4f,1u,MAX_RAYS);
                        for(auto k:dynamic_range(samples)){
                            auto h=reflection_sample(n,-d,surface.rough,k,samples);
                            auto l=normalize(2.f*dot(-d,h)*h+d);
                            UInt hit=INVALID;Float dist=1e30f;
                            if_((dot(n,l)>0.f)&(dot(gn,l)>0.f),[&]{
                                auto result=trace_sample(id,p,origin,l,assigned);
                                dist=result.first;hit=result.second;
                            });
                            _reflection_hits->write(pixel*MAX_RAYS+k,make_uint2(hit,as<U>(dist)));
                        }
                    });
                });
            });
        }

        // Exact receiver-space specular integration. A mirror needs one
        // query; rough materials use a fixed Hammersley VNDF quadrature.
        // No blend between mirror and blurred probe, or roughness remapping.
        Reflection exact_reflection(lcompute::UInt triangle,lcompute::Float3 p,
            lcompute::Float3 gn,lcompute::Float3 n,lcompute::Float3 v,lcompute::Float3 r,
            lcompute::Float roughness,lcompute::Float3 f0,
            lcompute::Float3 environment,lcompute::UInt materials,lcompute::Bool lit,lcompute::UInt pixel,lcompute::Bool split)
        {
            using namespace lcompute;using namespace probes;
            Float epsilon=max(1e-5f,1e-6f*max(abs(p.x),max(abs(p.y),abs(p.z))));
            Float3 origin=p+gn*epsilon;
            UInt mesh=min(_scene.mesh(triangle),
                std::max(_scene.mesh_count,1u)-1u);
            UInt assigned=min(_mesh_probes->read(mesh),COUNT-1u);
            Float3 rgb=make_float3(0.f);
            UInt coverage=4u;
            UInt samples=ite(roughness<=1e-4f,1u,MAX_RAYS);
            for(auto k:dynamic_range(samples)){
                auto h=reflection_sample(n,v,roughness,k,samples);
                auto l=normalize(2.f*dot(v,h)*h-v);
                Float3 weight=ite(samples==1u,fresnel(f0,dot(n,v)),visible_weight(n,v,l,h,roughness,f0));
                if_((dot(n,l)>0.f)&(dot(gn,l)>0.f),[&]{
                    UInt id=INVALID;Float distance=1e30f;
                    if_(split,[&]{
                        auto q=_reflection_hits->read(pixel*MAX_RAYS+k);
                        id=q.x;distance=as<float>(q.y);
                    }).else_([&]{
                        auto result=trace_sample(triangle,p,origin,l,assigned);
                        distance=result.first;id=result.second;
                    });
                    Float3 value=environment;
                    if_(id!=INVALID,[&]{
                        value=hit_radiance(id,origin+l*distance,l,materials,lit);
                        coverage=5u;
                    });
                    rgb+=value*weight;
                });
            }
            // Rejected samples contribute zero, rather than renormalizing
            // the surviving rays and artificially increasing reflectance.
            return {rgb/cast<float>(samples),coverage};
        }

        auto shade(lcompute::UInt triangle, lcompute::Float3 p, lcompute::Float3 n, lcompute::Float3 d,
            lcompute::Float3 color, lcompute::Float3 direct, lcompute::Float3 emission, lcompute::Float3 environment,
            lcompute::Float mirror, lcompute::Float rough,lcompute::Float metallic, lcompute::UInt mode, lcompute::Bool corrected,
            lcompute::Bool depth_aware,lcompute::Bool legacy_fallback,lcompute::Bool exact_visibility,
            lcompute::UInt materials,lcompute::Bool lit,lcompute::UInt pixel,lcompute::Bool split)
        {
            using namespace lcompute;
            Float3 gn=normalize(cross(_scene.field(triangle,1u).xyz(),
                _scene.field(triangle,2u).xyz()));
            if_(dot(gn,d)>0.f,[&]{gn=-gn;});
            n=reflection_normal(n,gn,d);
            Float3 r=normalize(d-2.f*dot(d,n)*n);
            Float3 f0=clamp(ite(metallic>0.f,make_float3(.04f)*(1.f-metallic)+color*metallic,make_float3(mirror)),
                make_float3(0.f),make_float3(1.f));
            // An explicit reflectivity override is supplied as metallic=0.
            Float3 reflected=environment;UInt coverage=0u;
            Bool exact=corrected&depth_aware&exact_visibility;
            if_(exact,[&]{
                auto reflection=exact_reflection(triangle,p,gn,n,-d,r,rough,f0,environment,materials,lit,pixel,split);
                reflected=reflection.radiance;coverage=reflection.coverage;
            }).else_([&]{
                auto reflection=environment_reflection(triangle,p,r,rough,environment,corrected,depth_aware,legacy_fallback);
                reflected=reflection.radiance;coverage=reflection.coverage;
            });
            Float nv = clamp(dot(n, -d), 0.f, 1.f);
            // The split-sum lookup is a continuous 2D function of NdotV
            // and perceptual roughness. Bilinear filtering avoids banding.
            Float2 texel = clamp(make_float2(nv, rough) * 64.f - .5f,
                make_float2(0.f), make_float2(63.f));
            Float2 cell = floor(texel), frac = texel - cell;
            UInt x = cast<U>(cell.x), y = cast<U>(cell.y);
            UInt x1 = min(x + 1u, 63u), y1 = min(y + 1u, 63u);
            auto a = _lut->read(y * 64u + x);
            auto b = _lut->read(y * 64u + x1);
            auto c = _lut->read(y1 * 64u + x);
            auto e = _lut->read(y1 * 64u + x1);
            auto low = a + (b - a) * frac.x;
            auto high = c + (e - c) * frac.x;
            auto lut = low + (high - low) * frac.y;
            Float3 directional_albedo=clamp(f0*lut.x+lut.y,make_float3(0.f),make_float3(1.f));
            if_(rough<=1e-4f,[&]{directional_albedo=probes::fresnel(f0,nv);});
            // Exact VNDF samples already include F*G/pdf; applying the LUT
            // again would double count the BRDF. The LUT is for probe IBL.
            auto specular=ite(exact,reflected,reflected*directional_albedo);
            auto rgb=emission+direct*(1.f-metallic)*(1.f-directional_albedo)+specular;
            Float3 debug=make_float3(.3f);
            if_(coverage==1u,[&]{debug=make_float3(.05f,.85f,.1f);});
            if_(coverage==2u,[&]{debug=make_float3(1.f,.65f,.04f);});
            if_(coverage==3u,[&]{debug=make_float3(.95f,.03f,.03f);});
            if_(coverage==4u,[&]{debug=make_float3(.05f,.55f,.95f);});
            if_(coverage==5u,[&]{debug=make_float3(.65f,.2f,.95f);});
            return safe_radiance(ite(mode==9u,debug,ite(mode==1u,specular,rgb)),color);
        }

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
            if (!compiled.ok()) return;
            auto metadata = ext->load_raster(compiled);
            if (!metadata.valid()) return;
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
        auto resolved_hit(lcompute::UInt id, lcompute::Float stored,
            lcompute::Float3 origin, lcompute::Float3 dir)
        {
            using namespace lcompute;
            using namespace probes;
            UInt result = INVALID;
            Float distance = 1e30f;
            if_((id < U(_scene.triangle_count)) & finite_scalar(stored) & (stored > 0.f), [&] {
                auto a = _scene.field(id,0u).xyz();
                auto e1 = _scene.field(id,1u).xyz();
                auto e2 = _scene.field(id,2u).xyz();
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
            // The raster owns visibility; never trace a secondary BVH
            // ray for a quantized attachment at a triangle edge.
            if_((result==INVALID)&(id<U(_scene.triangle_count))&
                finite_scalar(stored)&(stored>0.f)&(stored<1e29f),[&]{
                result=id;distance=stored;
            });
            return std::pair{distance, result};
        }

        CaptureShader make_capture(const lcompute::Image<uint32_t> *visibility_buffer)
        {
            using namespace lcompute;
            using namespace probes;
            return _gpu.compile<1>([&, visibility_buffer](UInt face, Float3 center, Float environment, UInt materials, UInt lit) {
                UInt i = dispatch_id().x;
                UInt2 xy = make_uint2(i % SIDE, i / SIDE);
                Float u = (cast<float>(xy.x) + .5f) * (2.f / float(SIDE)) - 1.f;
                Float v = (cast<float>(xy.y) + .5f) * (2.f / float(SIDE)) - 1.f;
                auto d = direction(face, u, v);
                Float t = 1e30f;
                UInt id = INVALID;
                if (visibility_buffer)
                {
                    auto q = (*visibility_buffer)->read(xy);
                    auto exact = resolved_hit(q.x, as<float>(q.y) * sqrt(1.f + u*u + v*v), center, d);
                    t = exact.first; id = exact.second;
                }
                else
                {
                    auto exact = trace(_scene, center, d, 1e30f);
                    t = exact.first; id = exact.second;
                }
                Float3 rgb = _lighting.environment();
                if_(id != INVALID, [&] {
                    auto p = center + t * d;
                    rgb = geometry_color(id, p, materials);
                    if_(lit!=0u,[&]{
                        auto gn=probes::normal(_scene,id,d,p);
                        Float3 geometric=normalize(cross(_scene.field(id,1u).xyz(),_scene.field(id,2u).xyz()));
                        if_(dot(geometric,d)>0.f,[&]{geometric=-geometric;});
                        rgb*= _lighting.irradiance(id,p,gn,geometric,UInt(0u));
                    });
                    rgb+=_lighting.emission(_scene.field(id,4u).xyz());
                });
                _reflection_geometry.capture(face*SIDE*SIDE+i,id,t,d);
                _scratch->write(face * SIDE * SIDE + i, make_float4(rgb, 1.f));
                _source->write(face * SIDE * SIDE + i, make_float4(rgb, 1.f));
            });
        }

        bool raster_capture(lcompute::Stream &stream, F3 p, U face, float env, U materials,U lit)
        {
            if (!_static_raster || !_raster_capture) return false;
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
            stream << _raster_capture(face, p, env, materials,lit).dispatch(probes::SIDE * probes::SIDE);
            return true;
        }

        MainShader make_main(const lcompute::Image<uint32_t> *visibility_buffer)
        {
            using namespace lcompute;
            using namespace probes;
            return _gpu.compile<2>([&, visibility_buffer](ImageFloat output, Float3 eye,
                Float3 forward, Float3 right, Float3 up, Float tan_fov, Float environment,
                Float mirror, UInt mode, UInt materials, Float roughness, UInt corrected, UInt selected, UInt override_roughness, UInt override_reflectivity,UInt depth_aware,UInt legacy_fallback,UInt exact_visibility,UInt lit_capture,UInt split) {
                auto xy = dispatch_id().xy();
                auto size = dispatch_size().xy();
                Float2 uv = (make_float2(cast<float>(xy.x), cast<float>(xy.y)) + .5f) /
                    make_float2(cast<float>(size.x), cast<float>(size.y));
                Float3 sky=_lighting.environment();
                Float3 rgb = ite((mode==7u)|(mode==8u)|(mode==9u),make_float3(0.f),sky);
                if_((mode==3u)|((mode>=10u)&(mode<=12u)), [&] {
                    // Show the actual stored cube, including the selected GGX mip.
                    rgb = make_float3(.03f);
                    if_(_metadata->read(selected * 3u).w > .5f, [&] {
                        Float2 cell = uv * make_float2(3.f, 2.f);
                        UInt face = min(cast<U>(cell.x), 2u) + 3u * min(cast<U>(cell.y), 1u);
                        Float2 q = (cell - floor(cell)) * 2.f - 1.f;
                        auto d = direction(face, q.x, q.y);
                        if_(mode>=10u,[&]{rgb=_reflection_geometry.debug(selected,d,mode);}).else_([&]{
                        Float mip = clamp(roughness, 0.f, 1.f) * float(LEVELS - 1u);
                        UInt a = cast<U>(floor(mip)), b = min(a + 1u, LEVELS - 1u);
                        auto c0 = sample(_atlas, selected * TEXELS, UInt(SIDE), SIDE >> a, d).xyz();
                        auto c1 = sample(_atlas, selected * TEXELS, UInt(SIDE), SIDE >> b, d).xyz();
                        rgb = c0 + (c1 - c0) * (mip - cast<float>(a));
                        });
                    });
                }).else_([&] {
                    Float sx = (2.f * uv.x - 1.f) * cast<float>(size.x) / cast<float>(size.y);
                    Float sy = 1.f - 2.f * uv.y;
                    auto d = normalize(forward + tan_fov * (sx * right + sy * up));
                    Float t = 1e30f;
                    UInt id = INVALID;
                    if (visibility_buffer)
                    {
                        auto exact=primary_hit(xy,d,forward);
                        id = exact.second; t = exact.first;
                    }
                    else
                    {
                        auto exact = trace(_scene, eye, d, 1e30f);
                        t = exact.first; id = exact.second;
                    }
                    if_(id != INVALID, [&] {
                        auto p = eye + d * t;
                        auto n = normal(_scene, id, d,p);
                        auto albedo = geometry_color(id, p, materials);
                        auto mat = _scene.field(id,4u);
                        if_(mode==2u,[&]{rgb=albedo;}).else_([&]{
                            Float3 gn=normalize(cross(_scene.field(id,1u).xyz(),
                                _scene.field(id,2u).xyz()));
                            if_(dot(gn,d)>0.f,[&]{gn=-gn;});
                            if_(mode==5u,[&]{rgb=n*.5f+.5f;}).else_([&]{
                                auto surface=surface_parameters(id,materials,roughness,mirror,override_roughness,override_reflectivity);
                                auto rough=surface.rough,reflectivity=surface.reflectivity;
                                auto emission=_lighting.emission(mat.xyz());
                                Float3 direct=make_float3(0.f);
                                if_((mode!=1u)&(mode!=9u),[&]{
                                    UInt component=ite(mode==6u,1u,ite(mode==7u,2u,ite(mode==8u,3u,0u)));
                                    direct=albedo*_lighting.irradiance(id,p,n,gn,component);
                                });
                                if_((mode==4u)|(mode==6u)|(mode==7u)|(mode==8u),[&]{
                                    rgb=direct+ite((mode==6u)|(mode==8u),make_float3(0.f),emission);
                                }).else_([&]{
                                    if_((reflectivity>0.f)|(mode==1u)|(mode==9u),[&]{
                                        rgb=shade(id,p,n,d,albedo,direct,emission,sky,
                                            reflectivity,rough,surface.metallic,mode,corrected!=0u,depth_aware!=0u,legacy_fallback!=0u,
                                            exact_visibility!=0u,materials,lit_capture!=0u,xy.y*size.x+xy.x,split!=0u);
                                    }).else_([&]{rgb=direct+emission;});
                                });
                            });
                        });
                    });
                });
                output.write(xy, make_float4(safe_radiance(rgb, sky), 1.f));
            });
        }

        void begin(U slot, F3 p, F3 lo, F3 hi, const Frame &frame)
        {
            _active = slot;
            _pending = {p, lo, hi, false};
            _face = 0u; _geometry_level=0u; _source_level = 1u; _level = 1u; _offset = 0u;
            _capture_env = frame.environment;
            _capture_lighting_revision=frame.lighting_revision;
            _capture_materials = frame.material_colors;
            _capture_raster = frame.raster_capture;
            _capture_lit = frame.lit_capture;
            _baking = true;
        }

        void update(lcompute::Stream &stream, const Frame &frame)
        {
            using namespace probes;
            U selected = std::min(frame.reflection_slot, COUNT - 1u);
            F3 lo = frame.box_min, hi = frame.box_max;
            for (U a = 0u; a < 3u; ++a)
            {
                if (!std::isfinite(lo[a]) || !std::isfinite(hi[a])) {
                    lo = _scene.scene_min; hi = _scene.scene_max; break;
                }
                if (lo[a] > hi[a]) std::swap(lo[a], hi[a]);
                hi[a] = std::max(hi[a], lo[a] + .001f);
            }
            if (!_initialized)
            {
                stream << _clear().dispatch(COUNT) << _build_lut().dispatch(64u * 64u)
                    << _assign(0u, 0u, 1u).dispatch(std::max(_scene.mesh_count, 1u));
                _initialized = true;
                // One stationary, scene-centred capture. Camera movement never
                // invalidates it. Additional local captures are explicitly placed.
                begin(0u, frame.initial_probe, frame.initial_box_min, frame.initial_box_max, frame);
            }
            if (frame.remove_serial != _remove_serial)
            {
                _remove_serial = frame.remove_serial;
                if (_baking && _active == selected) _baking = false;
                _probes[selected].ready = false;_refresh[selected]=false;_published[selected]=false;
                stream << _remove(selected).dispatch(1u);
            }
            if (frame.assignment_serial != _assignment_serial)
            {
                _assignment_serial = frame.assignment_serial;
                U mesh = std::min(frame.mesh_id, std::max(_scene.mesh_count, 1u) - 1u);
                stream << _assign(selected, mesh, U(frame.assign_all))
                    .dispatch(frame.assign_all ? std::max(_scene.mesh_count, 1u) : 1u);
            }
            if (frame.material_colors!=_capture_materials || frame.environment!=_capture_env ||
                frame.lit_capture!=_capture_lit || frame.lighting_revision!=_capture_lighting_revision)
            {
                for(U k=0;k<COUNT;++k){
                    _refresh[k]=_probes[k].ready;
                    if(_published[k]){stream<<_remove(k).dispatch(1u);_published[k]=false;}
                }
                U slot=_baking?_active:selected;
                auto q=_baking?_pending:_probes[slot];
                if(!_baking&&!q.ready){slot=0u;q=_probes[0u];}
                if(q.ready||_baking){
                    begin(slot,q.origin,q.lo,q.hi,frame);_refresh[slot]=false;
                }else{
                    _capture_materials=frame.material_colors;_capture_env=frame.environment;
                    _capture_lit=frame.lit_capture;_capture_lighting_revision=frame.lighting_revision;
                }
            }
            if (frame.rebake_serial != _rebake_serial)
            {
                _rebake_serial = frame.rebake_serial;
                if (_probes[selected].ready){begin(selected, _probes[selected].origin, lo, hi, frame);_refresh[selected]=false;}
            }
            if (frame.capture_serial != _capture_serial)
            {
                _capture_serial = frame.capture_serial;
                begin(selected, frame.position, lo, hi, frame);_refresh[selected]=false;
            }
            auto &probe = _probes[selected];
            if (probe.ready)
            {
                bool changed = false;
                for (U a = 0; a < 3u; ++a)
                    changed |= probe.lo[a] != lo[a] || probe.hi[a] != hi[a];
                if (changed)
                {
                    probe.lo = lo; probe.hi = hi;
                    stream << _box(selected, lo, hi).dispatch(1u);
                }
            }
            if (_baking && _active == selected) { _pending.lo = lo; _pending.hi = hi; }
            if(!_baking){
                for(U k=0;k<COUNT;++k)if(_refresh[k]&&_probes[k].ready){
                    _refresh[k]=false;auto q=_probes[k];begin(k,q.origin,q.lo,q.hi,frame);break;
                }
            }
            if (!_baking) return;
            if(_capture_lit&&!_lighting.ready())return;
            if (_face < 6u)
            {
                if (!_capture_raster || !raster_capture(stream, _pending.origin, _face, _capture_env, U(_capture_materials),U(_capture_lit)))
                    stream << _capture(_face, _pending.origin, _capture_env, U(_capture_materials),U(_capture_lit)).dispatch(SIDE * SIDE);
                ++_face;
                return;
            }
            if(_geometry_level<LEVELS){
                _reflection_geometry.build(stream,_geometry_level,_pending.origin);
                ++_geometry_level;return;
            }
            if (_source_level < LEVELS)
            {
                U w = SIDE >> _source_level;
                stream << _downsample(_source_level).dispatch(6u * w * w);
                ++_source_level;
                return;
            }
            if (_level < LEVELS)
            {
                U w = SIDE >> _level, total = 6u * w * w;
                U count = std::min(4096u, total - _offset);
                stream << _filter(_level, _offset, 64u).dispatch(count);
                _offset += count;
                if (_offset == total) { ++_level; _offset = 0u; }
                return;
            }
            _reflection_geometry.publish(stream,_active);
            stream << _publish(_active).dispatch(TEXELS)
                << _publish_meta(_active, _pending.origin, _pending.lo, _pending.hi).dispatch(1u);
            _pending.ready = true;
            _probes[_active] = _pending;
            _published[_active]=true;
            _baking = false;
        }

    public:
        CubemapReflections(lcompute::Device &gpu, const GpuScene &scene, luisa::uint2 resolution)
            : _gpu(gpu), _scene(scene), _lighting(scene), _reflection_geometry(scene)
        {
            using namespace probes;
            _atlas = gpu.create_buffer<F4>(COUNT * TEXELS);
            _scratch = gpu.create_buffer<F4>(TEXELS);
            _source = gpu.create_buffer<F4>(TEXELS);
            _metadata = gpu.create_buffer<F4>(COUNT * 3u);
            _mesh_probes = gpu.create_buffer<U>(std::max(scene.mesh_count, 1u));
            _lut = gpu.create_buffer<F4>(64u * 64u);
            _reflection_hits=gpu.create_buffer<luisa::uint2>(size_t(resolution.x)*resolution.y*MAX_RAYS);
            init_raster(resolution);
            _lighting.init(gpu,_static_raster?&_shadow_visibility:nullptr,_static_raster?&_sun_visibility:nullptr);
            _reflection_geometry.init(gpu);
            compile();
            if(_static_raster){_raster=make_main(&_primary_visibility);_raster_capture=make_capture(&_cube_visibility);_trace_raster=make_trace();}
        }

        const char *name() const override { return "Direct lighting + parallax reflections"; }
        U ready_probes() const override
        {
            U count = 0u;
            for (bool published : _published) count += published;
            return count;
        }
        U capacity_probes() const override { return probes::COUNT; }
        bool raster_probes() const override { return bool(_static_raster); }
        bool baking() const override { return _baking; }
        U ready_shadow_maps() const override{return _lighting.completed();}
        U total_shadow_maps() const override{return _lighting.total();}
        U ready_sky_samples() const override{return _lighting.sky_completed();}
        U total_sky_samples() const override{return _lighting.sky_total();}
        F3 probe_position(U slot) const override
        {
            slot = std::min(slot, probes::COUNT - 1u);
            return _baking && _active == slot ? _pending.origin : _probes[slot].origin;
        }
        bool render(lcompute::Stream &stream, const Frame &frame, Image &output) override
        {
            bool native=bool(_static_raster);
            _lighting.update(stream,frame,native,[&](F3 eye,F3 f,F3 r,F3 u,float extent,float ortho,bool sun){
                auto &visibility=sun?_sun_visibility:_shadow_visibility;
                auto &depth=sun?_sun_depth:_shadow_depth;
                U side=sun?DirectLighting::SUN_SIDE:DirectLighting::SIDE;
                draw(stream,visibility,depth,eye,f,r,u,extent,.0001f,side,side,ortho);
            });
            update(stream, frame);
            bool raster = frame.raster && _static_raster && _raster;
            if (raster && frame.reflection_mode != 3u && frame.reflection_mode<10u)
            {
                auto size = output.size();
                draw(stream, _primary_visibility, _primary_depth, frame.position,
                    frame.forward, frame.right, frame.up, frame.tan_half_fov, .0001f, size.x, size.y);
            }
            bool split=raster&&frame.exact_reflection_visibility&&frame.depth_reflections&&frame.parallax&&
                (frame.reflection_mode==0u||frame.reflection_mode==1u||frame.reflection_mode==9u);
            if(split)stream<<_trace_raster(frame.position,frame.forward,frame.right,frame.up,frame.tan_half_fov,
                frame.reflectivity,frame.reflection_mode,U(frame.material_colors),frame.reflection_roughness,
                U(frame.roughness_override),U(frame.reflectivity_override)).dispatch(output.size());
            auto &shader = raster ? _raster : _main;
            stream << shader(output, frame.position, frame.forward, frame.right, frame.up,
                frame.tan_half_fov, frame.environment, frame.reflectivity, frame.reflection_mode,
                U(frame.material_colors), frame.reflection_roughness, U(frame.parallax),
                std::min(frame.reflection_slot, probes::COUNT - 1u), U(frame.roughness_override),U(frame.reflectivity_override),
                U(frame.depth_reflections),U(frame.legacy_reflection_fallback),
                U(frame.exact_reflection_visibility),U(frame.lit_capture),U(split)).dispatch(output.size());
            return true;
        }
    };
}
