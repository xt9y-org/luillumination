#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <memory>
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
        static constexpr uint32_t CAPTURE_TEXELS = 6u * SIDE * SIDE;
        static constexpr uint32_t CACHE_SIDE=64u,CACHE_TEXELS=6u*CACHE_SIDE*CACHE_SIDE;
        static constexpr uint32_t CACHE_SPP=16u,FALLBACK_SCALE=12u;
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

        static auto trace(const GpuScene &scene,Float3 origin,Float3 dir,Float far_t)
        {
            return reference_trace(scene,origin,dir,far_t);
        }

        static auto normal(const GpuScene &scene, UInt id, Float3 dir, Float3 p)
        {
            Float3 n = normalize(cross(scene.triangles->read(id * 5u + 1u).xyz(),
                scene.triangles->read(id * 5u + 2u).xyz()));
            auto a = scene.triangles->read(id*5u).xyz();
            auto e1 = scene.triangles->read(id*5u+1u).xyz(), e2 = scene.triangles->read(id*5u+2u).xyz();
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

    class CubemapReflections final : public Experiment
    {
    private:
        using F4 = luisa::float4;
        using F3 = luisa::float3;
        using U = uint32_t;
        using Image = lcompute::Image<float>;
        using B4 = lcompute::Buffer<F4>;
        using S1 = lcompute::Shader1D<>;
        using CaptureShader = lcompute::Shader1D<U, F3, float, U>;
        using MainShader = lcompute::Shader2D<Image, F3, F3, F3, F3,
            float, float, float, U, U, float, U, U, U, float, float, U>;

        lcompute::Device &_gpu;
        const GpuScene &_scene;
        B4 _atlas,_scratch,_source,_metadata,_lut;
        B4 _geometry_atlas,_geometry_scratch,_direct_atlas,_indirect_atlas;
        B4 _surface_atlas,_surface_normal,_direct_raw,_indirect_raw,_direct_paths,_indirect_paths;
        lcompute::Buffer<U> _id_atlas,_id_scratch,_surface_ids,_gi_valid,_lit_valid;
        lcompute::Shader1D<U,F3,U> _bake_surface;
        lcompute::Shader1D<U,F3,U,U,float> _bake_paths;
        S1 _reduce_paths;
        lcompute::Shader1D<U> _filter_surface;
        lcompute::Shader1D<U,float> _specular_source;
        lcompute::Shader1D<U> _publish_geometry,_publish,_mark_gi,_mark_lit;
        B4 _fallback_position,_fallback_normal,_fallback_direct,_fallback_indirect;
        lcompute::Buffer<U> _fallback_ids;
        lcompute::Shader2D<F3,F3,F3,F3,float,float,U> _fallback_raster,_fallback_trace;
        luisa::uint2 _resolution{},_fallback_size{};
        uint64_t _fallback_revision=~uint64_t(0),_cache_revision=0u,_fallback_cache_revision=~uint64_t(0);
        float _fallback_env=-1.f;
        U _fallback_depth=0u;
        lcompute::Buffer<U> _mesh_probes;
        lcompute::Shader1D<U, U, U> _assign;
        S1 _clear, _build_lut, _invalidate_lighting;
        lcompute::Shader1D<U, U, U> _filter;
        lcompute::Shader1D<U> _downsample;
        lcompute::Shader1D<U, F3, F3, F3> _publish_meta;
        lcompute::Shader1D<U, F3, F3> _box;
        lcompute::Shader1D<U> _remove;
        CaptureShader _capture, _raster_capture;
        MainShader _main,_raster,_preview_main,_preview_raster;
        lcompute::Image<uint32_t> _primary_visibility, _cube_visibility;
        lcompute::DepthBuffer _primary_depth, _cube_depth;
        std::unique_ptr<lcompute::NativeRasterShader> _static_raster;

        struct Probe {
            F3 origin{}, lo{}, hi{};
            bool ready = false;
        };
        std::array<Probe, probes::COUNT> _probes{};
        Probe _pending{};
        U _active=0u,_face=0u,_level=1u,_offset=0u,_source_level=1u;
        U _gi_bounces=3u,_stage=0u;
        bool _geometry_dirty=true;
        std::array<bool,probes::COUNT> _auto_attempted{},_gi_ready{},_needs_refresh{};
        U _capture_serial = 0u, _remove_serial = 0u, _assignment_serial = 0u, _rebake_serial = 0u;
        bool _initialized=false,_baking=false;
        float _capture_env = .025f, _capture_light_env = .3f;
        bool _capture_materials = false;
        bool _capture_raster = false;

        enum Stage : U { Idle,Setup,Capture,PublishGeometry,SurfaceHits,PathBake,SurfaceFilter,PublishGI,
            LitSource,LitMips,LitGGX,Primary,Fallback,Shade,StageCount };
        struct Feedback {
            std::atomic<bool> pending{false};
            std::atomic<double> elapsed{0.0};
        };
        std::shared_ptr<Feedback> _feedback = std::make_shared<Feedback>();
        std::array<double, StageCount> _timings{};
        std::array<U, StageCount> _batch{};
        Stage _submitted = Idle, _pending_stage = Idle;
        U _submitted_count = 0u, _pending_count = 0u;
        float _budget_ms = 3.f;
        using Clock = std::chrono::steady_clock;

        void mark(Stage stage, U count = 0u)
        {
            _submitted = stage; _submitted_count = count;
        }
        U batch(Stage stage,U remaining,U initial)
        {
            if(!_batch[stage])_batch[stage]=initial;
            U low=stage==PathBake?1024u:2048u,high=stage==PathBake?16384u:65536u;
            return std::min(remaining,std::clamp(_batch[stage],low,high));
        }
        void record(Stage stage,double ms,U count)
        {
            _timings[stage]=ms;
            if(!count)return;
            double ratio=std::clamp(double(_budget_ms)/std::max(ms,.1),.25,2.0);
            U low=stage==PathBake?1024u:2048u,high=stage==PathBake?16384u:65536u;
            _batch[stage]=std::clamp(U(double(count)*ratio),low,high);
        }
        void pace_update(lcompute::Stream &stream, const Frame &frame)
        {
            _budget_ms = std::clamp(frame.bake_budget_ms, .5f, 16.f);
            if (_feedback->pending.load(std::memory_order_acquire)) return;
            if (_pending_stage != Idle)
            {
                record(_pending_stage, _feedback->elapsed.load(std::memory_order_relaxed), _pending_count);
                _pending_stage = Idle;
            }
            // Initialization is required even if baking has been paused.
            if (frame.bake_paused && _initialized) return;
            _submitted = Idle; _submitted_count = 0u;
            if (frame.profile_stages) stream.synchronize();
            auto start = Clock::now();
            update(stream, frame);
            if (_submitted == Idle) return;
            if (frame.profile_stages)
            {
                stream.synchronize();
                record(_submitted, std::chrono::duration<double, std::milli>(Clock::now() - start).count(), _submitted_count);
            }
            else
            {
                _pending_stage = _submitted; _pending_count = _submitted_count;
                auto feedback = _feedback;
                feedback->pending.store(true, std::memory_order_release);
                luisa::move_only_function<void()> completed = [feedback, start] {
                    feedback->elapsed.store(std::chrono::duration<double, std::milli>(Clock::now() - start).count(), std::memory_order_relaxed);
                    feedback->pending.store(false, std::memory_order_release);
                };
                stream << std::move(completed);
            }
        }

        // The proxy box and capture location are independent. The ray is
        // intersected in world space; no camera-centred movement or depth warping.
        lcompute::Float3 corrected_direction(lcompute::UInt slot, lcompute::Float3 p,
            lcompute::Float3 r, lcompute::Bool corrected)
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

        lcompute::Float3 lookup(lcompute::UInt slot, lcompute::Float3 p, lcompute::Float3 r,
            lcompute::Float roughness, lcompute::Bool corrected, bool lit = false)
        {
            using namespace lcompute;
            using namespace probes;
            auto d = corrected_direction(slot, p, r, corrected);
            Float mip = clamp(roughness, 0.f, 1.f) * float(LEVELS - 1u);
            UInt a = cast<U>(floor(mip)), b = min(a + 1u, LEVELS - 1u);
            UInt base = slot * TEXELS;
            const auto &atlas = _atlas;
            auto x = sample(atlas, base, UInt(SIDE), SIDE >> a, d).xyz();
            auto y = sample(atlas, base, UInt(SIDE), SIDE >> b, d).xyz();
            return safe_radiance(x + (y - x) * (mip - cast<float>(a)), make_float3(0.f));
        }

        auto environment_reflection(lcompute::UInt triangle, lcompute::Float3 p,
            lcompute::Float3 r, lcompute::Float roughness, lcompute::Float environment,
            lcompute::Bool corrected)
        {
            using namespace lcompute;
            using namespace probes;
            // Each source mesh is explicitly associated with one cubemap.
            // Neither camera distance nor a proxy overlap changes the association.
            UInt mesh = min(cast<U>(_scene.triangles->read(triangle * 5u).w),
                std::max(_scene.mesh_count, 1u) - 1u);
            UInt slot = min(_mesh_probes->read(mesh), COUNT - 1u);
            Float3 result = make_float3(environment);
            Bool ready = _lit_valid->read(slot)!=0u;
            if_(ready, [&] { result = lookup(slot, p, r, roughness, corrected); });
            return std::pair{result, ready};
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
                _gi_valid->write(dispatch_id().x, 0u);
                _lit_valid->write(dispatch_id().x, 0u);
            });
            _invalidate_lighting = _gpu.compile<1>([&] {
                UInt slot = dispatch_id().x;
                _gi_valid->write(slot, 0u);
                _lit_valid->write(slot, 0u);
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
                        Float k = rough * rough * .5f;
                        Float g = nv / (nv * (1.f - k) + k) * nl / (nl * (1.f - k) + k);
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
            _publish_geometry=_gpu.compile<1>([&](UInt slot){
                UInt i=dispatch_id().x,base=slot*CAPTURE_TEXELS;
                _geometry_atlas->write(base+i,_geometry_scratch->read(i));
                _id_atlas->write(base+i,_id_scratch->read(i));
            });
            _publish_meta=_gpu.compile<1>([&](UInt slot,Float3 origin,Float3 lo,Float3 hi){
                _metadata->write(slot*3u+1u,make_float4(lo,0.f));
                _metadata->write(slot*3u+2u,make_float4(hi,0.f));
                _metadata->write(slot*3u,make_float4(origin,1.f));
                _gi_valid->write(slot,0u);_lit_valid->write(slot,0u);
            });
            _box=_gpu.compile<1>([&](UInt slot,Float3 lo,Float3 hi){
                _metadata->write(slot*3u+1u,make_float4(lo,0.f));
                _metadata->write(slot*3u+2u,make_float4(hi,0.f));
            });
            _remove=_gpu.compile<1>([&](UInt slot){
                _metadata->write(slot*3u,make_float4(0.f));
                _gi_valid->write(slot,0u);_lit_valid->write(slot,0u);
            });
            // A cube texel is a real first surface hit. Trace the same
            // diffuse paths, NEE and MIS as the reference from that hit.
            // No ray ever uses cube depth as a substitute for visibility.
            _bake_surface=_gpu.compile<1>([&](UInt slot,Float3 center,UInt start){
                UInt i=start+dispatch_id().x;
                auto d=cache_direction(i);
                auto hit=reference_trace(_scene,center,d,1e30f);
                UInt id=hit.second;Float t=hit.first;
                Float4 p=make_float4(0.f),n=make_float4(0.f);
                if_(id!=INVALID,[&]{
                    p=make_float4(center+d*t,t);
                    n=make_float4(face_normal(id,d),1.f);
                });
                UInt index=slot*CACHE_TEXELS+i;
                _surface_ids->write(index,id);
                _surface_atlas->write(index,p);
                _surface_normal->write(index,n);
            });
            // Every path is independent. The fixed sample set is reduced
            // once; no sequential per-SPP full-cube scheduling barriers.
            _bake_paths=_gpu.compile<1>([&](UInt slot,Float3 center,UInt start,UInt depth,Float environment){
                UInt job=start+dispatch_id().x,i=job/CACHE_SPP,spp=job%CACHE_SPP;
                UInt index=slot*CACHE_TEXELS+i;
                UInt id=_surface_ids->read(index);
                Float3 direct=make_float3(0.f),indirect=make_float3(0.f);
                if_(id!=INVALID,[&]{
                    Float t=_surface_atlas->read(index).w;
                    auto d=cache_direction(i);
                    UInt seed=(i+1u)*0x9e3779b9u^(spp+1u)*0x85ebca6bu^(slot+1u)*0xc2b2ae35u;
                    auto light=reference_path(_scene,center,d,t,id,depth,environment,seed,true);
                    direct=safe_radiance(light.direct,make_float3(0.f));
                    indirect=safe_radiance(light.indirect,make_float3(0.f));
                });
                _direct_paths->write(job,make_float4(direct,1.f));
                _indirect_paths->write(job,make_float4(indirect,1.f));
            });
            _reduce_paths=_gpu.compile<1>([&]{
                UInt i=dispatch_id().x;
                Float3 direct=make_float3(0.f),indirect=make_float3(0.f);
                for(auto sample:dynamic_range(CACHE_SPP)){
                    UInt j=i*CACHE_SPP+sample;
                    direct+=_direct_paths->read(j).xyz();indirect+=_indirect_paths->read(j).xyz();
                }
                _direct_raw->write(i,make_float4(direct/float(CACHE_SPP),1.f));
                _indirect_raw->write(i,make_float4(indirect/float(CACHE_SPP),1.f));
            });
            // Fixed spatial filter, not temporal accumulation. Do not mix
            // different surfaces even when they are adjacent in cube UV.
            _filter_surface=_gpu.compile<1>([&](UInt slot){
                UInt i=dispatch_id().x,index=slot*CACHE_TEXELS+i;
                UInt id=_surface_ids->read(index);
                Float3 direct=make_float3(0.f),indirect=make_float3(0.f);
                if_(id!=INVALID,[&]{
                    auto q=_surface_atlas->read(index);
                    auto n=_surface_normal->read(index).xyz();
                    UInt face=i/(CACHE_SIDE*CACHE_SIDE),pixel=i%(CACHE_SIDE*CACHE_SIDE);
                    Int x=cast<int>(pixel%CACHE_SIDE),y=cast<int>(pixel/CACHE_SIDE);
                    Float weight=0.f;
                    for(auto k:dynamic_range(9u)){
                        Int ox=cast<int>(k%3u)-1,oy=cast<int>(k/3u)-1;
                        UInt j=surface_index(face,x+ox,y+oy);
                        UInt other=_surface_ids->read(slot*CACHE_TEXELS+j);
                        if_(other!=INVALID,[&]{
                            auto p=_surface_atlas->read(slot*CACHE_TEXELS+j).xyz();
                            auto gn=_surface_normal->read(slot*CACHE_TEXELS+j).xyz();
                            Float w=surface_weight(id,q.xyz(),n,other,p,gn,max(q.w*4.f/float(CACHE_SIDE),.02f));
                            w*=ite((ox==0)&(oy==0),2.f,1.f);
                            direct+=_direct_raw->read(j).xyz()*w;
                            indirect+=_indirect_raw->read(j).xyz()*w;
                            weight+=w;
                        });
                    }
                    direct/=max(weight,1e-8f);indirect/=max(weight,1e-8f);
                });
                _direct_atlas->write(index,make_float4(direct,1.f));
                _indirect_atlas->write(index,make_float4(indirect,1.f));
            });
            _mark_gi=_gpu.compile<1>([&](UInt slot){_gi_valid->write(slot,1u);});
            _mark_lit=_gpu.compile<1>([&](UInt slot){_lit_valid->write(slot,1u);});
            _specular_source=_gpu.compile<1>([&](UInt slot,Float environment){
                UInt i=dispatch_id().x,index=slot*CAPTURE_TEXELS+i;
                UInt id=_id_atlas->read(index);
                Float3 rgb=make_float3(environment);
                if_(id!=INVALID,[&]{
                    auto d=raw_direction(i);auto g=_geometry_atlas->read(index);
                    auto p=_metadata->read(slot*3u).xyz()+d*g.w;
                    auto n=face_normal(id,d);
                    auto light=sample_surface(slot,id,p,n);
                    rgb=base_color(_scene,id,p)*(light.direct+light.indirect)+_scene.triangles->read(id*5u+4u).xyz();
                });
                auto c=make_float4(safe_radiance(rgb,make_float3(0.f)),1.f);
                _source->write(i,c);_scratch->write(i,c);
            });
            _publish=_gpu.compile<1>([&](UInt slot){
                _atlas->write(slot*TEXELS+dispatch_id().x,_scratch->read(dispatch_id().x));
            });
            _capture=make_capture(nullptr);_main=make_main(nullptr);_preview_main=make_preview(nullptr);
            _fallback_trace=make_fallback(nullptr);
            if(_static_raster)_fallback_raster=make_fallback(&_primary_visibility);
        }

        float scene_radius() const{return std::max(_scene.extent,.1f);}
        static lcompute::Float3 raw_direction(lcompute::UInt i)
        {
            using namespace lcompute;using namespace probes;
            UInt j=i%(SIDE*SIDE);
            return direction(i/(SIDE*SIDE),(cast<float>(j%SIDE)+.5f)*2.f/float(SIDE)-1.f,
                (cast<float>(j/SIDE)+.5f)*2.f/float(SIDE)-1.f);
        }
        static lcompute::Float3 cache_direction(lcompute::UInt i)
        {
            using namespace lcompute;using namespace probes;
            // Exact center of the chosen high-resolution capture texel.
            UInt face=i/(CACHE_SIDE*CACHE_SIDE),q=i%(CACHE_SIDE*CACHE_SIDE);
            constexpr U step=SIDE/CACHE_SIDE;
            UInt x=(q%CACHE_SIDE)*step+step/2u,y=(q/CACHE_SIDE)*step+step/2u;
            return raw_direction(face*SIDE*SIDE+y*SIDE+x);
        }
        static lcompute::UInt raw_index(lcompute::Float3 d)
        {
            using namespace lcompute;using namespace probes;
            auto [face,uv]=coordinates(d);
            auto px=clamp((uv*.5f+.5f)*float(SIDE),make_float2(0.f),make_float2(float(SIDE-1u)));
            return face*SIDE*SIDE+cast<U>(px.y)*SIDE+cast<U>(px.x);
        }
        static lcompute::UInt surface_index(lcompute::UInt face,lcompute::Int x,lcompute::Int y)
        {
            using namespace lcompute;using namespace probes;
            auto d=direction(face,(cast<float>(x)+.5f)*2.f/float(CACHE_SIDE)-1.f,
                (cast<float>(y)+.5f)*2.f/float(CACHE_SIDE)-1.f);
            auto [f,uv]=coordinates(d);
            auto p=clamp((uv*.5f+.5f)*float(CACHE_SIDE),make_float2(0.f),make_float2(float(CACHE_SIDE-1u)));
            return f*CACHE_SIDE*CACHE_SIDE+cast<U>(p.y)*CACHE_SIDE+cast<U>(p.x);
        }
        lcompute::Float3 face_normal(lcompute::UInt id,lcompute::Float3 dir)
        {
            using namespace lcompute;
            Float3 n=normalize(cross(_scene.triangles->read(id*5u+1u).xyz(),_scene.triangles->read(id*5u+2u).xyz()));
            if_(dot(n,dir)>0.f,[&]{n=-n;});
            return n;
        }
        // Surface matching uses real world positions, normals and mesh
        // identity. No box projection is used to transfer diffuse light.
        lcompute::Float surface_weight(lcompute::UInt id,lcompute::Float3 p,lcompute::Float3 n,
            lcompute::UInt other,lcompute::Float3 q,lcompute::Float3 gn,lcompute::Float radius)
        {
            using namespace lcompute;
            auto delta=q-p;
            Float dist2=dot(delta,delta),plane=abs(dot(delta,n));
            Float facing=dot(n,gn),w=0.f;
            Bool same=(id==other)|(_scene.triangles->read(id*5u).w==_scene.triangles->read(other*5u).w);
            // A receiver on another side of a wall must not receive the
            // value, even if its projected cube UV happens to be the same.
            Float tolerance=max(0.003f,radius*.065f);
            if_(same&(facing>.92f)&(plane<tolerance)&(abs(dot(delta,gn))<tolerance)&(dist2<radius*radius),[&]{
                Float t=clamp(1.f-dist2/max(radius*radius,1e-8f),0.f,1.f);
                w=t*t*clamp(1.f-plane/tolerance,0.f,1.f);
            });
            return w;
        }
        struct CachedLight {lcompute::Float3 direct,indirect;lcompute::Float weight;};
        CachedLight sample_surface(lcompute::UInt slot,lcompute::UInt id,lcompute::Float3 p,lcompute::Float3 n)
        {
            using namespace lcompute;using namespace probes;
            Float3 direct=make_float3(0.f),indirect=make_float3(0.f);Float total=0.f;
            auto center=_metadata->read(slot*3u).xyz();
            auto delta=p-center;Float distance=length(delta);
            if_(distance>1e-5f,[&]{
                auto d=delta/distance;
                UInt raw=slot*CAPTURE_TEXELS+raw_index(d);
                UInt observed=_id_atlas->read(raw);
                auto g=_geometry_atlas->read(raw);
                // Reject receivers hidden behind the captured first surface.
                // For coplanar triangles use a small angular depth tolerance.
                Bool visible=observed==id;
                if_(observed!=INVALID,[&]{
                    auto q=center+raw_direction(raw%CAPTURE_TEXELS)*g.w;
                    auto gn=face_normal(observed,raw_direction(raw%CAPTURE_TEXELS));
                    visible=visible|(surface_weight(id,p,n,observed,q,gn,max(distance*5.f/float(SIDE),.02f))>0.f);
                });
                if_(visible,[&]{
                    auto [face,uv]=coordinates(d);
                    Float2 pixel=(uv*.5f+.5f)*float(CACHE_SIDE)-.5f;
                    auto cell=floor(pixel+.5f);
                    Int x=cast<int>(cell.x),y=cast<int>(cell.y);
                    Float radius=max(distance*5.f/float(CACHE_SIDE),.025f);
                    for(auto k:dynamic_range(9u)){
                        UInt i=surface_index(face,x+cast<int>(k%3u)-1,y+cast<int>(k/3u)-1);
                        UInt idx=slot*CACHE_TEXELS+i;
                        UInt other=_surface_ids->read(idx);
                        if_(other!=INVALID,[&]{
                            auto q=_surface_atlas->read(idx).xyz();
                            auto gn=_surface_normal->read(idx).xyz();
                            Float w=surface_weight(id,p,n,other,q,gn,radius);
                            direct+=_direct_atlas->read(idx).xyz()*w;
                            indirect+=_indirect_atlas->read(idx).xyz()*w;total+=w;
                        });
                    }
                });
            });
            return {direct/max(total,1e-8f),indirect/max(total,1e-8f),total};
        }
        CachedLight sample_cubes(lcompute::UInt id,lcompute::Float3 p,lcompute::Float3 n)
        {
            using namespace lcompute;using namespace probes;
            Float3 direct=make_float3(0.f),indirect=make_float3(0.f);Float sum=0.f;
            for(auto slot:dynamic_range(COUNT)){
                if_(_gi_valid->read(slot)!=0u,[&]{
                    auto light=sample_surface(slot,id,p,n);
                    Float distance=length(p-_metadata->read(slot*3u).xyz());
                    Float w=light.weight/max(distance*distance,.01f);
                    direct+=light.direct*w;indirect+=light.indirect*w;sum+=w;
                });
            }
            return {direct/max(sum,1e-12f),indirect/max(sum,1e-12f),sum};
        }

        // Camera-visible uncovered points use the same path integrator at
        // low resolution, never an ambient fill. This is a finite fallback
        // snapshot, not screen-space temporal GI or a second light solver.
        using FallbackShader=lcompute::Shader2D<F3,F3,F3,F3,float,float,U>;
        FallbackShader make_fallback(const lcompute::Image<uint32_t>* visibility_buffer)
        {
            using namespace lcompute;using namespace probes;
            return _gpu.compile<2>([&,visibility_buffer](Float3 eye,Float3 forward,Float3 right,Float3 up,
                Float tan_fov,Float environment,UInt depth){
                auto xy=dispatch_id().xy();
                UInt index=xy.y*_fallback_size.x+xy.x;
                UInt2 px=min(xy*FALLBACK_SCALE+FALLBACK_SCALE/2u,make_uint2(_resolution.x-1u,_resolution.y-1u));
                Float2 uv=(make_float2(cast<float>(px.x),cast<float>(px.y))+.5f)/
                    make_float2(float(_resolution.x),float(_resolution.y));
                auto d=normalize(forward+tan_fov*((2.f*uv.x-1.f)*float(_resolution.x)/float(_resolution.y)*right+
                    (1.f-2.f*uv.y)*up));
                Float t=1e30f;UInt id=INVALID;
                if(visibility_buffer){
                    auto v=(*visibility_buffer)->read(px);
                    auto hit=resolved_hit(v.x,as<float>(v.y)/max(dot(d,forward),1e-6f),eye,d,true);
                    id=hit.second;t=hit.first;
                }else{
                    auto hit=reference_trace(_scene,eye,d,1e30f);id=hit.second;t=hit.first;
                }
                Float3 direct=make_float3(0.f),indirect=make_float3(0.f);
                UInt stored=INVALID;
                if_(id!=INVALID,[&]{
                    auto p=eye+d*t,n=face_normal(id,d);
                    auto cached=sample_cubes(id,p,n);
                    if_(cached.weight<=1e-12f,[&]{
                        for(auto k:dynamic_range(4u)){
                            auto light=reference_path(_scene,eye,d,t,id,depth,environment,
                                (index+1u)*0x9e3779b9u^(k+1u)*0x85ebca6bu,true);
                            direct+=safe_radiance(light.direct,make_float3(0.f));
                            indirect+=safe_radiance(light.indirect,make_float3(0.f));
                        }
                        direct*=.25f;indirect*=.25f;
                    }).else_([&]{
                        direct=cached.direct;indirect=cached.indirect;
                    });
                    stored=id;
                    _fallback_position->write(index,make_float4(p,t));
                    _fallback_normal->write(index,make_float4(n,1.f));
                });
                _fallback_ids->write(index,stored);
                _fallback_direct->write(index,make_float4(direct,1.f));
                _fallback_indirect->write(index,make_float4(indirect,1.f));
            });
        }
        CachedLight sample_fallback(lcompute::UInt2 pixel,lcompute::UInt id,lcompute::Float3 p,lcompute::Float3 n)
        {
            using namespace lcompute;using namespace probes;
            Float3 direct=make_float3(0.f),indirect=make_float3(0.f);Float sum=0.f;
            Float2 f=(make_float2(cast<float>(pixel.x),cast<float>(pixel.y))+.5f)/float(FALLBACK_SCALE)-.5f;
            auto cell=floor(f+.5f);
            for(auto k:dynamic_range(9u)){
                UInt x=cast<U>(clamp(cast<int>(cell.x)+cast<int>(k%3u)-1,0,int(_fallback_size.x)-1));
                UInt y=cast<U>(clamp(cast<int>(cell.y)+cast<int>(k/3u)-1,0,int(_fallback_size.y)-1));
                UInt i=y*_fallback_size.x+x,other=_fallback_ids->read(i);
                if_(other!=INVALID,[&]{
                    auto q=_fallback_position->read(i);
                    auto gn=_fallback_normal->read(i).xyz();
                    Float w=surface_weight(id,p,n,other,q.xyz(),gn,max(q.w*.12f,.025f));
                    direct+=_fallback_direct->read(i).xyz()*w;indirect+=_fallback_indirect->read(i).xyz()*w;sum+=w;
                });
            }
            return {direct/max(sum,1e-8f),indirect/max(sum,1e-8f),sum};
        }

        lcompute::UInt assigned_slot(lcompute::UInt id)
        {
            using namespace lcompute;using namespace probes;
            return min(_mesh_probes->read(min(cast<U>(_scene.triangles->read(id*5u).w),
                std::max(_scene.mesh_count,1u)-1u)),COUNT-1u);
        }

        lcompute::Float3 gi_shade(lcompute::UInt id,lcompute::Float3 p,lcompute::Float3 d,
            lcompute::UInt2 pixel,lcompute::Float intensity,lcompute::Float rough,lcompute::Float mirror,
            lcompute::UInt mode,lcompute::Bool corrected,lcompute::Bool fallback_enabled)
        {
            using namespace lcompute;using namespace probes;
            auto n=face_normal(id,d);
            auto color=base_color(_scene,id,p);
            auto emission=_scene.triangles->read(id*5u+4u).xyz();
            auto light=sample_cubes(id,p,n);
            Bool covered=light.weight>1e-12f,filled=false;
            if_(fallback_enabled&!covered&(mode!=9u)&(mode!=12u)&(mode!=14u),[&]{
                auto other=sample_fallback(pixel,id,p,n);
                light.direct=other.direct;light.indirect=other.indirect;
                filled=other.weight>1e-8f;
            });
            auto direct=color*light.direct,indirect=color*light.indirect;
            Float3 result=direct+indirect*intensity+emission;
            if_(mode==7u,[&]{result=direct+emission;});
            if_((mode==9u)|(mode==10u),[&]{result=indirect;});
            if_(mode==12u,[&]{result=ite(covered,direct+indirect+emission,make_float3(0.f));});
            if_(mode==13u,[&]{result=ite(covered,make_float3(0.f,.85f,.1f),ite(filled,make_float3(.9f,.65f,.05f),make_float3(.9f,.05f,.05f)));});
            if_(mode==14u,[&]{result=ite(covered,make_float3(.05f,.6f,.9f),make_float3(0.f));});
            if_((mode==8u)&(mirror>0.f),[&]{
                UInt slot=assigned_slot(id);
                if_(_lit_valid->read(slot)!=0u,[&]{
                    auto sn=normal(_scene,id,d,p);
                    auto reflected=lookup(slot,p,normalize(d-2.f*dot(sn,d)*sn),rough,corrected,true);
                    result=emission+(direct+indirect*intensity)*(1.f-mirror)+reflected*mirror;
                });
            });
            return safe_radiance(result,make_float3(0.f));
        }

        // Same unlit hash palette as the Nanite preview, using stable source
        // mesh IDs instead of transient cluster IDs. No lighting terms.
        auto geometry_color(lcompute::UInt id, lcompute::Float3 p, lcompute::UInt materials)
        {
            using namespace lcompute;
            UInt hash = cast<U>(_scene.triangles->read(id * 5u).w) * 0x9e3779b9u + 1u;
            hash ^= hash >> 16u;
            hash *= 0x7feb352du;
            hash ^= hash >> 15u;
            Float3 rgb = make_float3(cast<float>(hash & 255u),
                cast<float>((hash >> 8u) & 255u), cast<float>((hash >> 16u) & 255u)) / 255.f * .8f + .2f;
            if_(materials != 0u, [&] { rgb = base_color(_scene, id, p); });
            return rgb;
        }

        auto shade(lcompute::UInt triangle, lcompute::Float3 p, lcompute::Float3 n, lcompute::Float3 d,
            lcompute::Float3 color, lcompute::Float environment,
            lcompute::Float mirror, lcompute::Float rough, lcompute::UInt mode, lcompute::Bool corrected)
        {
            using namespace lcompute;
            auto r = normalize(d - 2.f * dot(d, n) * n);
            auto [reflected, ready] = environment_reflection(triangle, p, r, rough, environment, corrected);
            Float3 f0 = make_float3(1.f);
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
            // A diagnostic mix, not a lit PBR material: zero means unlit
            // geometry, one means the filtered mirror response.
            auto specular = reflected * clamp(f0 * lut.x + lut.y, make_float3(0.f), make_float3(1.f));
            Float weight = ite(ready, mirror, 0.f);
            auto rgb = color * (1.f - weight) + specular * weight;
            return safe_radiance(ite(mode == 1u, reflected, rgb), color);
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
            _cube_visibility = _gpu.create_image<uint32_t>(PixelStorage::INT2,
                luisa::make_uint2(probes::SIDE), 1u, false, true);
            _primary_depth = _gpu.create_depth_buffer(DepthFormat::D32, resolution);
            _cube_depth = _gpu.create_depth_buffer(DepthFormat::D32, luisa::make_uint2(probes::SIDE));
            _raster = make_main(&_primary_visibility);
            _preview_raster = make_preview(&_primary_visibility);
            _raster_capture = make_capture(&_cube_visibility);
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
            using namespace probes;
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
                    auto exact = trace(_scene, origin, dir, 1e30f);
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

        CaptureShader make_capture(const lcompute::Image<uint32_t> *visibility_buffer)
        {
            using namespace lcompute;
            using namespace probes;
            return _gpu.compile<1>([&, visibility_buffer](UInt face, Float3 center, Float environment, UInt materials) {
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
                    auto exact = resolved_hit(q.x, as<float>(q.y) * sqrt(1.f + u*u + v*v), center, d, false);
                    t = exact.first; id = exact.second;
                }
                else
                {
                    auto exact = trace(_scene, center, d, 1e30f);
                    t = exact.first; id = exact.second;
                }
                Float4 geometry = make_float4(0.f);
                if_(id != INVALID, [&] {
                    auto p = center + t * d;
                    geometry = make_float4(normal(_scene, id, d, p), t);
                });
                UInt index = face * SIDE * SIDE + i;
                _geometry_scratch->write(index, geometry);
                _id_scratch->write(index, id);
            });
        }

        bool raster_capture(lcompute::Stream &stream, F3 p, U face, float env, U materials)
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
            stream << _raster_capture(face, p, env, materials).dispatch(probes::SIDE * probes::SIDE);
            return true;
        }

        // Compile the original preview separately. The startup path does
        // not inherit register pressure from any GI or debug shader branches.
        MainShader make_preview(const lcompute::Image<uint32_t> *visibility_buffer)
        {
            using namespace lcompute;
            using namespace probes;
            return _gpu.compile<2>([&, visibility_buffer](ImageFloat output, Float3 eye,
                Float3 forward, Float3 right, Float3 up, Float tan_fov, Float environment,
                Float mirror, UInt mode, UInt materials, Float roughness, UInt corrected,
                UInt selected, UInt override_roughness, Float light_environment, Float gi_intensity, UInt fallback_enabled) {
                auto xy = dispatch_id().xy();
                auto size = dispatch_size().xy();
                Float2 uv = (make_float2(cast<float>(xy.x), cast<float>(xy.y)) + .5f) /
                    make_float2(cast<float>(size.x), cast<float>(size.y));
                Float sx = (2.f * uv.x - 1.f) * cast<float>(size.x) / cast<float>(size.y);
                Float sy = 1.f - 2.f * uv.y;
                auto d = normalize(forward + tan_fov * (sx * right + sy * up));
                Float t = 1e30f;
                UInt id = INVALID;
                if (visibility_buffer)
                {
                    auto v = (*visibility_buffer)->read(xy);
                    auto exact = resolved_hit(v.x, as<float>(v.y) / max(dot(d, forward), 1e-6f), eye, d, false);
                    id = exact.second; t = exact.first;
                }
                else
                {
                    auto exact = trace(_scene, eye, d, 1e30f);
                    t = exact.first; id = exact.second;
                }
                Float3 rgb = make_float3(environment);
                if_(id != INVALID, [&] {
                    auto p = eye + d * t;
                    auto albedo = geometry_color(id, p, materials);
                    rgb = albedo;
                    if_(mode != 2u, [&] {
                        auto n = normal(_scene, id, d, p);
                        auto mat = _scene.triangles->read(id * 5u + 4u);
                        Float rough = clamp(ite(override_roughness != 0u, roughness, mat.w), 0.f, 1.f);
                        rgb = shade(id, p, n, d, albedo, environment, mirror, rough, mode, corrected != 0u);
                    });
                });
                output.write(xy, make_float4(safe_radiance(rgb, make_float3(environment)), 1.f));
            });
        }

        MainShader make_main(const lcompute::Image<uint32_t> *visibility_buffer)
        {
            using namespace lcompute;using namespace probes;
            return _gpu.compile<2>([&,visibility_buffer](ImageFloat output,Float3 eye,Float3 forward,Float3 right,Float3 up,
                Float tan_fov,Float environment,Float mirror,UInt mode,UInt materials,Float roughness,UInt corrected,
                UInt selected,UInt override_roughness,Float light_environment,Float gi_intensity,UInt fallback_enabled){
                auto xy=dispatch_id().xy(),size=dispatch_size().xy();
                Float2 uv=(make_float2(cast<float>(xy.x),cast<float>(xy.y))+.5f)/
                    make_float2(cast<float>(size.x),cast<float>(size.y));
                Float3 rgb=make_float3(light_environment);
                if_(((mode>=3u)&(mode<=6u))|(mode==11u)|(mode>=15u),[&]{
                    rgb=make_float3(0.f);
                    if_(_metadata->read(selected*3u).w>.5f,[&]{
                        auto cell=uv*make_float2(3.f,2.f);
                        UInt face=min(cast<U>(cell.x),2u)+3u*min(cast<U>(cell.y),1u);
                        auto q=(cell-floor(cell))*2.f-1.f;
                        auto d=direction(face,q.x,q.y);
                        UInt raw=raw_index(d),idx=selected*CAPTURE_TEXELS+raw;
                        UInt id=_id_atlas->read(idx);
                        auto g=_geometry_atlas->read(idx);
                        if_(mode==3u,[&]{
                            if_(_lit_valid->read(selected)!=0u,[&]{
                                Float mip=clamp(roughness,0.f,1.f)*float(LEVELS-1u);
                                UInt a=cast<U>(floor(mip)),b=min(a+1u,LEVELS-1u);
                                auto x=sample(_atlas,selected*TEXELS,UInt(SIDE),SIDE>>a,d).xyz();
                                auto y=sample(_atlas,selected*TEXELS,UInt(SIDE),SIDE>>b,d).xyz();
                                rgb=x+(y-x)*(mip-cast<float>(a));
                            });
                        });
                        if_(id!=INVALID,[&]{
                            auto p=_metadata->read(selected*3u).xyz()+raw_direction(raw)*g.w;
                            auto n=face_normal(id,raw_direction(raw));
                            if_(mode==4u,[&]{rgb=make_float3(1.f/(1.f+g.w));});
                            if_(mode==5u,[&]{rgb=n*.5f+.5f;});
                            if_(mode==15u,[&]{rgb=base_color(_scene,id,p);});
                            if_(mode==16u,[&]{rgb=geometry_color(id,p,0u);});
                            if_(_gi_valid->read(selected)!=0u,[&]{
                                if_((mode==6u)|(mode==11u),[&]{
                                    auto light=sample_surface(selected,id,p,n);
                                    auto color=base_color(_scene,id,p);
                                    rgb=color*ite(mode==6u,light.direct,light.direct+light.indirect)+
                                        _scene.triangles->read(id*5u+4u).xyz();
                                });
                            });
                        });
                    });
                }).else_([&]{
                    Float sx=(2.f*uv.x-1.f)*cast<float>(size.x)/cast<float>(size.y),sy=1.f-2.f*uv.y;
                    auto d=normalize(forward+tan_fov*(sx*right+sy*up));
                    Float t=1e30f;UInt id=INVALID;
                    if(visibility_buffer){
                        auto v=(*visibility_buffer)->read(xy);
                        auto hit=resolved_hit(v.x,as<float>(v.y)/max(dot(d,forward),1e-6f),eye,d,false);
                        id=hit.second;t=hit.first;
                    }else{
                        auto hit=reference_trace(_scene,eye,d,1e30f);id=hit.second;t=hit.first;
                    }
                    if_(mode>=9u,[&]{rgb=make_float3(0.f);});
                    if_(id!=INVALID,[&]{
                        auto p=eye+d*t;
                        auto mat=_scene.triangles->read(id*5u+4u);
                        Float rough=clamp(ite(override_roughness!=0u,roughness,mat.w),0.f,1.f);
                        rgb=gi_shade(id,p,d,xy,gi_intensity,rough,mirror,mode,corrected!=0u,fallback_enabled!=0u);
                    });
                });
                output.write(xy,make_float4(safe_radiance(rgb,make_float3(0.f)),1.f));
            });
        }

        void begin(U slot,F3 p,F3 lo,F3 hi,const Frame &frame,bool geometry=true)
        {
            _active=slot;_pending={p,lo,hi,false};_geometry_dirty=geometry;
            _face=geometry?0u:6u;_stage=0u;_offset=0u;_source_level=1u;_level=1u;
            _capture_env=frame.environment;_capture_light_env=frame.light_environment;
            _capture_materials=frame.material_colors;_capture_raster=frame.raster_capture;
            _gi_bounces=std::clamp(frame.gi_bounces,2u,8u);
            _baking=true;
        }
        void update(lcompute::Stream &stream,const Frame &frame)
        {
            using namespace probes;
            U selected=std::min(frame.reflection_slot,COUNT-1u);
            F3 lo=frame.box_min,hi=frame.box_max;
            for(U a=0;a<3u;++a){
                if(!std::isfinite(lo[a])||!std::isfinite(hi[a])){lo=_scene.scene_min;hi=_scene.scene_max;break;}
                if(lo[a]>hi[a])std::swap(lo[a],hi[a]);
                hi[a]=std::max(hi[a],lo[a]+.001f);
            }
            if(!_initialized){
                mark(Setup);
                stream<<_clear().dispatch(COUNT)<<_build_lut().dispatch(64u*64u)
                    <<_assign(0u,0u,1u).dispatch(std::max(_scene.mesh_count,1u));
                _initialized=true;
                begin(0u,frame.initial_probe,lo,hi,frame);
                return;
            }
            if(frame.bake_paused)return;
            if(frame.remove_serial!=_remove_serial){
                _remove_serial=frame.remove_serial;
                if(_baking&&_active==selected)_baking=false;
                _auto_attempted[selected]=true;_needs_refresh[selected]=false;
                _probes[selected].ready=false;_gi_ready[selected]=false;++_cache_revision;
                mark(Setup);stream<<_remove(selected).dispatch(1u);return;
            }
            if(frame.assignment_serial!=_assignment_serial){
                _assignment_serial=frame.assignment_serial;mark(Setup);
                stream<<_assign(selected,std::min(frame.mesh_id,std::max(_scene.mesh_count,1u)-1u),U(frame.assign_all))
                    .dispatch(frame.assign_all?std::max(_scene.mesh_count,1u):1u);return;
            }
            if(frame.light_environment!=_capture_light_env||std::clamp(frame.gi_bounces,2u,8u)!=_gi_bounces){
                for(U k=0;k<COUNT;++k)_needs_refresh[k]=_probes[k].ready;
                auto p=_baking?_pending.origin:(_probes[selected].ready?_probes[selected].origin:frame.initial_probe);
                U target=_baking?_active:selected;
                bool recapture=_baking?_geometry_dirty&&!_probes[target].ready:!_probes[target].ready;
                auto bounds_min=_baking?_pending.lo:(_probes[target].ready?_probes[target].lo:lo);
                auto bounds_max=_baking?_pending.hi:(_probes[target].ready?_probes[target].hi:hi);
                begin(target,p,bounds_min,bounds_max,frame,recapture);
                _needs_refresh[target]=false;_gi_ready.fill(false);++_cache_revision;
                mark(Setup);stream<<_invalidate_lighting().dispatch(COUNT);return;
            }
            if(frame.capture_serial!=_capture_serial){
                _capture_serial=frame.capture_serial;_auto_attempted[selected]=true;
                begin(selected,frame.position,lo,hi,frame);_gi_ready[selected]=false;_probes[selected].ready=false;++_cache_revision;
                mark(Setup);stream<<_remove(selected).dispatch(1u);return;
            }
            if(frame.rebake_serial!=_rebake_serial){
                _rebake_serial=frame.rebake_serial;
                if(_probes[selected].ready){begin(selected,_probes[selected].origin,lo,hi,frame,false);_needs_refresh[selected]=false;}
            }
            if(_probes[selected].ready){
                bool changed=false;
                for(U a=0;a<3u;++a)changed|=_probes[selected].lo[a]!=lo[a]||_probes[selected].hi[a]!=hi[a];
                if(changed){
                    _probes[selected].lo=lo;_probes[selected].hi=hi;mark(Setup);stream<<_box(selected,lo,hi).dispatch(1u);return;
                }
            }
            if(!_baking){
                for(U k=0;k<COUNT;++k)if(_needs_refresh[k]&&_probes[k].ready){
                    _needs_refresh[k]=false;auto q=_probes[k];begin(k,q.origin,q.lo,q.hi,frame,false);break;
                }
                if(!_baking&&frame.auto_coverage){
                    for(U k=1u;k<=std::min(frame.coverage_count,COUNT-1u);++k){
                        if(_auto_attempted[k]||_probes[k].ready)continue;
                        _auto_attempted[k]=true;
                        auto padding=luisa::make_float3(scene_radius()*.025f);
                        begin(k,frame.coverage_origins[k-1u],_scene.scene_min-padding,_scene.scene_max+padding,frame);
                        break;
                    }
                }
                if(!_baking)return;
            }
            if(_face<6u){
                mark(Capture);
                if(!_capture_raster||!raster_capture(stream,_pending.origin,_face,_capture_env,U(_capture_materials)))
                    stream<<_capture(_face,_pending.origin,_capture_env,U(_capture_materials)).dispatch(SIDE*SIDE);
                ++_face;return;
            }
            if(_stage==0u){
                mark(PublishGeometry);
                if(_geometry_dirty)stream<<_publish_geometry(_active).dispatch(CAPTURE_TEXELS);
                stream<<_publish_meta(_active,_pending.origin,_pending.lo,_pending.hi).dispatch(1u);
                _pending.ready=true;_probes[_active]=_pending;_gi_ready[_active]=false;++_cache_revision;
                ++_stage;return;
            }
            if(_stage==1u){
                U count=batch(SurfaceHits,CACHE_TEXELS-_offset,4096u);
                mark(SurfaceHits,count);
                stream<<_bake_surface(_active,_pending.origin,_offset).dispatch(count);
                _offset+=count;
                if(_offset==CACHE_TEXELS){_offset=0u;++_stage;}
                return;
            }
            if(_stage==2u){
                constexpr U total=CACHE_TEXELS*CACHE_SPP;
                U count=batch(PathBake,total-_offset,4096u);
                mark(PathBake,count);
                stream<<_bake_paths(_active,_pending.origin,_offset,_gi_bounces,_capture_light_env).dispatch(count);
                _offset+=count;
                if(_offset==total){_offset=0u;++_stage;}
                return;
            }
            if(_stage==3u){
                mark(SurfaceFilter);
                stream<<_reduce_paths().dispatch(CACHE_TEXELS)<<_filter_surface(_active).dispatch(CACHE_TEXELS);
                ++_stage;return;
            }
            if(_stage==4u){
                mark(PublishGI);stream<<_mark_gi(_active).dispatch(1u);
                _gi_ready[_active]=true;++_cache_revision;++_stage;return;
            }
            if(_stage==5u){
                mark(LitSource);stream<<_specular_source(_active,_capture_light_env).dispatch(CAPTURE_TEXELS);
                ++_stage;return;
            }
            if(_source_level<LEVELS){
                U w=SIDE>>_source_level;mark(LitMips);
                stream<<_downsample(_source_level).dispatch(6u*w*w);
                ++_source_level;return;
            }
            if(_level<LEVELS){
                U w=SIDE>>_level,total=6u*w*w,count=batch(LitGGX,total-_offset,16384u);
                mark(LitGGX,count);stream<<_filter(_level,_offset,32u).dispatch(count);
                _offset+=count;if(_offset==total){++_level;_offset=0u;}return;
            }
            mark(PublishGI);stream<<_publish(_active).dispatch(TEXELS)<<_mark_lit(_active).dispatch(1u);
            _baking=false;
        }

    public:
        CubemapReflections(lcompute::Device &gpu, const GpuScene &scene, luisa::uint2 resolution)
            : _gpu(gpu), _scene(scene)
        {
            using namespace probes;
            _atlas = gpu.create_buffer<F4>(COUNT * TEXELS);
            _scratch = gpu.create_buffer<F4>(TEXELS);
            _source = gpu.create_buffer<F4>(TEXELS);
            _geometry_atlas = gpu.create_buffer<F4>(COUNT * CAPTURE_TEXELS);
            _id_atlas=gpu.create_buffer<U>(COUNT*CAPTURE_TEXELS);
            _geometry_scratch=gpu.create_buffer<F4>(CAPTURE_TEXELS);
            _id_scratch=gpu.create_buffer<U>(CAPTURE_TEXELS);
            _gi_valid=gpu.create_buffer<U>(COUNT);_lit_valid=gpu.create_buffer<U>(COUNT);
            _direct_atlas=gpu.create_buffer<F4>(COUNT*CACHE_TEXELS);
            _indirect_atlas=gpu.create_buffer<F4>(COUNT*CACHE_TEXELS);
            _surface_atlas=gpu.create_buffer<F4>(COUNT*CACHE_TEXELS);
            _surface_normal=gpu.create_buffer<F4>(COUNT*CACHE_TEXELS);
            _surface_ids=gpu.create_buffer<U>(COUNT*CACHE_TEXELS);
            _direct_raw=gpu.create_buffer<F4>(CACHE_TEXELS);_indirect_raw=gpu.create_buffer<F4>(CACHE_TEXELS);
            _direct_paths=gpu.create_buffer<F4>(CACHE_TEXELS*CACHE_SPP);_indirect_paths=gpu.create_buffer<F4>(CACHE_TEXELS*CACHE_SPP);
            _resolution=resolution;
            _fallback_size=luisa::make_uint2((resolution.x+FALLBACK_SCALE-1u)/FALLBACK_SCALE,
                (resolution.y+FALLBACK_SCALE-1u)/FALLBACK_SCALE);
            U count=_fallback_size.x*_fallback_size.y;
            _fallback_position=gpu.create_buffer<F4>(count);_fallback_normal=gpu.create_buffer<F4>(count);
            _fallback_direct=gpu.create_buffer<F4>(count);_fallback_indirect=gpu.create_buffer<F4>(count);
            _fallback_ids=gpu.create_buffer<U>(count);
            _metadata = gpu.create_buffer<F4>(COUNT * 3u);
            _mesh_probes = gpu.create_buffer<U>(std::max(scene.mesh_count, 1u));
            _lut = gpu.create_buffer<F4>(64u * 64u);
            init_raster(resolution);
            compile();
        }

        const char *name() const override{return "Path-traced cubemap GI";}
        U ready_probes() const override
        {
            U count = 0u;
            for (const auto &p : _probes) count += p.ready;
            return count;
        }
        U capacity_probes() const override { return probes::COUNT; }
        bool raster_probes() const override { return bool(_static_raster); }
        bool baking() const override{return _baking||std::any_of(_needs_refresh.begin(),_needs_refresh.end(),[](bool v){return v;});}
        bool ready_direct() const override{return _initialized;}
        const char *bake_stage() const override
        {
            return stage_name(_pending_stage != Idle ? _pending_stage : (_baking ? _submitted : Idle));
        }
        float bake_progress() const override
        {
            using namespace probes;
            if(!_baking)return 1.f;
            if(_face<6u)return float(_face)/6.f;
            if(_stage==1u)return float(_offset)/float(CACHE_TEXELS);
            if(_stage==2u)return float(_offset)/float(CACHE_TEXELS*CACHE_SPP);
            if(_stage>=6u&&_level<LEVELS){
                U w=SIDE>>_level;
                return (float(_level-1u)+float(_offset)/float(6u*w*w))/float(LEVELS-1u);
            }
            return float(std::min(_stage,6u))/6.f;
        }
        U active_probe() const override{return _active;}
        U timing_count() const override { return StageCount - 1u; }
        const char *timing_name(U index) const override { return stage_name(Stage(index + 1u)); }
        double timing_ms(U index) const override { return index + 1u < StageCount ? _timings[index + 1u] : 0.0; }
        static const char *stage_name(Stage stage)
        {
            static constexpr const char *names[]={"Idle","Setup","Cube visibility","Publish geometry","Exact surface hits","Reference path samples",
                "Surface-aware filtering","Publish GI","Reflection source","Radiance mips","GGX","Primary raster",
                "Uncovered receiver paths","Screen shading"};
            return U(stage)<StageCount?names[U(stage)]:"Unknown";
        }
        bool measure_energy(lcompute::Stream &stream,U slot,EnergyStats &stats) override
        {
            using namespace probes;
            if(slot>=COUNT||!_gi_ready[slot])return false;
            std::vector<F4> direct(CACHE_TEXELS),indirect(CACHE_TEXELS);
            std::vector<U> ids(CACHE_TEXELS);
            stream<<_direct_atlas.view(slot*CACHE_TEXELS,CACHE_TEXELS).copy_to(direct.data())
                <<_indirect_atlas.view(slot*CACHE_TEXELS,CACHE_TEXELS).copy_to(indirect.data())
                <<_surface_ids.view(slot*CACHE_TEXELS,CACHE_TEXELS).copy_to(ids.data())<<lcompute::synchronize();
            stats={};
            auto lum=[](F4 v){return .2126*double(v.x)+.7152*double(v.y)+.0722*double(v.z);};
            for(U i=0;i<CACHE_TEXELS;++i){
                if(ids[i]==INVALID)continue;
                double d=lum(direct[i]),g=lum(indirect[i]);
                if(!std::isfinite(d)||!std::isfinite(g)||d<0.0||g<0.0){++stats.invalid;continue;}
                ++stats.samples;stats.direct_mean+=d;stats.indirect_mean+=g;
                stats.direct_peak=std::max(stats.direct_peak,d);stats.indirect_peak=std::max(stats.indirect_peak,g);
                stats.transport_peak=std::max(stats.transport_peak,d+g);
            }
            if(stats.samples){stats.direct_mean/=stats.samples;stats.indirect_mean/=stats.samples;}
            return true;
        }
        U ready_gi() const override { U count = 0u; for (bool v : _gi_ready) count += v; return count; }
        F3 probe_position(U slot) const override
        {
            slot = std::min(slot, probes::COUNT - 1u);
            return _baking && _active == slot ? _pending.origin : _probes[slot].origin;
        }
        bool render(lcompute::Stream &stream, const Frame &frame, Image &output) override
        {
            pace_update(stream, frame);
            bool raster = frame.raster && _static_raster && _raster;
            if (raster && (frame.reflection_mode < 3u || frame.reflection_mode > 6u) && frame.reflection_mode != 11u && frame.reflection_mode<15u)
            {
                if (frame.profile_stages) stream.synchronize();
                auto start = Clock::now();
                auto size = output.size();
                draw(stream, _primary_visibility, _primary_depth, frame.position,
                    frame.forward, frame.right, frame.up, frame.tan_half_fov, .0001f, size.x, size.y);
                if (frame.profile_stages)
                {
                    stream.synchronize();
                    _timings[Primary] = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                }
            }
            U mode=frame.reflection_mode;
            bool surface_view=frame.trace_uncovered&&(mode>=7u&&mode<=14u&&mode!=9u&&mode!=11u&&mode!=12u&&mode!=14u);
            if(surface_view&&(_fallback_revision!=frame.revision||_fallback_cache_revision!=_cache_revision||
                _fallback_env!=frame.light_environment||_fallback_depth!=frame.gi_bounces)){
                if(frame.profile_stages)stream.synchronize();
                auto start=Clock::now();
                auto &fallback=raster?_fallback_raster:_fallback_trace;
                stream<<fallback(frame.position,frame.forward,frame.right,frame.up,frame.tan_half_fov,
                    frame.light_environment,std::clamp(frame.gi_bounces,2u,8u)).dispatch(_fallback_size);
                _fallback_revision=frame.revision;_fallback_cache_revision=_cache_revision;
                _fallback_env=frame.light_environment;_fallback_depth=frame.gi_bounces;
                if(frame.profile_stages){
                    stream.synchronize();
                    _timings[Fallback]=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
                }
            }
            auto &view=mode<=2u?(raster?_preview_raster:_preview_main):(raster?_raster:_main);
            dispatch_view(stream, frame, output, view, mode);
            return true;
        }

    private:
        void dispatch_view(lcompute::Stream &stream, const Frame &frame, Image &output, MainShader &shader, U mode)
        {
            if (frame.profile_stages) stream.synchronize();
            auto start = Clock::now();
            stream << shader(output, frame.position, frame.forward, frame.right, frame.up,
                frame.tan_half_fov, frame.environment, frame.reflectivity, mode,
                U(frame.material_colors), frame.reflection_roughness, U(frame.parallax),
                std::min(frame.reflection_slot, probes::COUNT - 1u), U(frame.roughness_override), frame.light_environment, frame.gi_intensity, U(frame.trace_uncovered)).dispatch(output.size());
            if (frame.profile_stages)
            {
                stream.synchronize();
                _timings[Shade] = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            }
        }
    };
}
