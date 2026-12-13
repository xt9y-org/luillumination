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
        static constexpr uint32_t DIFFUSE_SIDE=16u, DIFFUSE_TEXELS=6u*DIFFUSE_SIDE*DIFFUSE_SIDE;
        static constexpr uint32_t SKY_MAPS=12u,SHADOW_MAPS=SKY_MAPS+6u*GpuScene::direct_samples;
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

        static auto trace(const GpuScene &scene, Float3 origin, Float3 dir, Float far_t)
        {
            Float best = far_t;
            UInt hit = INVALID, node = 0u;
            loop([&] {
                if_(node >= scene.node_count, [&] { break_(); });
                auto m = scene.nodes->read(node);
                auto lo = scene.bounds->read(node * 2u).xyz();
                auto hi = scene.bounds->read(node * 2u + 1u).xyz();
                Float near_t = 0.f, end_t = best;
                Bool valid = true;
                for (uint32_t a = 0; a < 3u; ++a)
                {
                    if_(abs(dir[a]) < 1e-20f, [&] {
                        valid = valid & (origin[a] >= lo[a]) & (origin[a] <= hi[a]);
                    }).else_([&] {
                        Float t0 = (lo[a] - origin[a]) / dir[a];
                        Float t1 = (hi[a] - origin[a]) / dir[a];
                        near_t = max(near_t, min(t0, t1));
                        end_t = min(end_t, max(t0, t1));
                    });
                }
                if_(valid & (near_t <= end_t), [&] {
                    if_(m.z == 0u, [&] { node += 1u; }).else_([&] {
                        for (auto i : dynamic_range(m.y, m.y + m.z))
                        {
                            auto a = scene.triangles->read(i * 5u).xyz();
                            auto e1 = scene.triangles->read(i * 5u + 1u).xyz();
                            auto e2 = scene.triangles->read(i * 5u + 2u).xyz();
                            auto p = cross(dir, e2);
                            Float det = dot(e1, p);
                            if_(abs(det) > 1e-12f, [&] {
                                auto q0 = origin - a;
                                auto q = cross(q0, e1);
                                Float u = dot(q0, p) / det;
                                Float v = dot(dir, q) / det;
                                Float t = dot(e2, q) / det;
                                if_((u >= 0.f) & (v >= 0.f) & (u + v <= 1.f) &
                                    (t > 1e-5f) & (t < best), [&] { best = t; hit = i; });
                            });
                        }
                        node = m.x;
                    });
                }).else_([&] { node = m.x; });
            });
            return std::pair{best, hit};
        }

        static auto blocked(const GpuScene &scene,Float3 origin,Float3 dir,Float far_t)
        {
            Bool hit=false;UInt node=0u;
            loop([&]{
                if_((node>=scene.node_count)|hit,[&]{break_();});
                auto m=scene.nodes->read(node);
                auto lo=scene.bounds->read(node*2u).xyz(),hi=scene.bounds->read(node*2u+1u).xyz();
                Float near_t=0.f,end_t=far_t;Bool valid=true;
                for(uint32_t a=0;a<3u;++a){
                    if_(abs(dir[a])<1e-20f,[&]{valid=valid&(origin[a]>=lo[a])&(origin[a]<=hi[a]);}).else_([&]{
                        Float t0=(lo[a]-origin[a])/dir[a],t1=(hi[a]-origin[a])/dir[a];
                        near_t=max(near_t,min(t0,t1));end_t=min(end_t,max(t0,t1));
                    });
                }
                if_(valid&(near_t<=end_t),[&]{
                    if_(m.z==0u,[&]{node+=1u;}).else_([&]{
                        for(auto i:dynamic_range(m.y,m.y+m.z)){
                            if_(hit,[&]{break_();});
                            auto a=scene.triangles->read(i*5u).xyz();
                            auto e1=scene.triangles->read(i*5u+1u).xyz(),e2=scene.triangles->read(i*5u+2u).xyz();
                            auto p=cross(dir,e2);Float det=dot(e1,p);
                            if_(abs(det)>1e-12f,[&]{
                                auto q0=origin-a,q=cross(q0,e1);
                                Float u=dot(q0,p)/det,v=dot(dir,q)/det,t=dot(e2,q)/det;
                                hit=(u>=0.f)&(v>=0.f)&(u+v<=1.f)&(t>1e-5f)&(t<far_t);
                            });
                        }
                        node=m.x;
                    });
                }).else_([&]{node=m.x;});
            });
            return hit;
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
            float, float, float, U, U, float, U, U, U, float, float>;

        lcompute::Device &_gpu;
        const GpuScene &_scene;
        B4 _atlas,_scratch,_source,_metadata,_lut;
        B4 _geometry_atlas,_geometry_scratch,_radiance_atlas,_bounce_atlas,_diffuse_atlas,_directional_atlas;
        lcompute::Buffer<U> _id_atlas,_id_scratch,_light_valid,_gi_valid,_lit_valid,_shadow_ready;
        lcompute::Buffer<float> _shadow_depth;
        B4 _source_params;
        std::vector<F4> _source_data;
        lcompute::Shader1D<U,U> _copy_shadow;
        lcompute::Shader1D<U,F3,float> _relight;
        lcompute::Shader1D<U,F3,U,U> _feedback_pass;
        lcompute::Shader1D<U,U> _convolve,_reduce_diffuse;
        lcompute::Shader1D<U> _copy_direct;
        lcompute::Shader1D<U,float> _specular_source;
        lcompute::Shader1D<U> _publish_geometry,_publish,_mark_light,_mark_gi,_mark_lit;
        S1 _mark_shadows;
        lcompute::Buffer<U> _mesh_probes;
        lcompute::Shader1D<U, U, U> _assign;
        S1 _clear, _build_lut, _invalidate_lighting;
        lcompute::Shader1D<U, U, U> _filter;
        lcompute::Shader1D<U> _downsample;
        lcompute::Shader1D<U, F3, F3, F3> _publish_meta;
        lcompute::Shader1D<U, F3, F3> _box;
        lcompute::Shader1D<U> _remove;
        CaptureShader _capture, _raster_capture;
        MainShader _main,_raster,_area_main,_area_raster,_preview_main,_preview_raster;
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
        U _shadow_face=0u,_gi_bounces=1u,_stage=0u;
        bool _shadows_built=false,_geometry_dirty=true;
        std::array<bool,probes::COUNT> _auto_attempted{},_gi_ready{},_needs_refresh{};
        U _capture_serial = 0u, _remove_serial = 0u, _assignment_serial = 0u, _rebake_serial = 0u;
        bool _initialized=false,_baking=false;
        float _capture_env = .025f, _capture_light_env = .3f;
        bool _capture_materials = false;
        bool _capture_raster = false;

        enum Stage : U { Idle,Setup,Shadow,Capture,PublishGeometry,Direct,Diffuse,FeedbackBake,
            PublishGI,LitSource,LitMips,LitGGX,Primary,Shade,StageCount };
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
            U lower=stage==FeedbackBake?1024u:4096u;
            U upper=stage==FeedbackBake?32768u:65536u;
            return std::min(remaining,std::clamp(_batch[stage],lower,upper));
        }
        void record(Stage stage,double ms,U count)
        {
            _timings[stage]=ms;
            if(!count)return;
            double ratio=std::clamp(double(_budget_ms)/std::max(ms,.1),.25,2.0);
            _batch[stage]=std::clamp(U(double(count)*ratio),1024u,65536u);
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
                if_(dispatch_id().x==0u,[&]{_shadow_ready->write(0u,0u);});
                _metadata->write(dispatch_id().x * 3u, make_float4(0.f));
                _light_valid->write(dispatch_id().x, 0u);
                _gi_valid->write(dispatch_id().x, 0u);
                _lit_valid->write(dispatch_id().x, 0u);
            });
            _invalidate_lighting = _gpu.compile<1>([&] {
                UInt slot = dispatch_id().x;
                _light_valid->write(slot, 0u);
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
                _light_valid->write(slot,0u);_gi_valid->write(slot,0u);_lit_valid->write(slot,0u);
            });
            _box=_gpu.compile<1>([&](UInt slot,Float3 lo,Float3 hi){
                _metadata->write(slot*3u+1u,make_float4(lo,0.f));
                _metadata->write(slot*3u+2u,make_float4(hi,0.f));
            });
            _remove=_gpu.compile<1>([&](UInt slot){
                _metadata->write(slot*3u,make_float4(0.f));
                _light_valid->write(slot,0u);_gi_valid->write(slot,0u);_lit_valid->write(slot,0u);
            });
            _mark_shadows=_gpu.compile<1>([&]{_shadow_ready->write(0u,1u);});
            if(_static_raster){
                _copy_shadow=_gpu.compile<1>([&](UInt map,UInt perspective){
                    UInt i=dispatch_id().x;
                    auto q=_cube_visibility->read(make_uint2(i%SIDE,i/SIDE));
                    Float z=1e30f;
                    if_(q.x!=INVALID,[&]{
                        z=as<float>(q.y);
                        Float u=(cast<float>(i%SIDE)+.5f)*2.f/float(SIDE)-1.f;
                        Float v=(cast<float>(i/SIDE)+.5f)*2.f/float(SIDE)-1.f;
                        if_(perspective!=0u,[&]{z*=sqrt(1.f+u*u+v*v);});
                    });
                    _shadow_depth->write(map*SIDE*SIDE+i,z);
                });
            }
            // Store only reflected outgoing radiance in the indirect field.
            // Emission and sky are handled by independent direct illumination.
            _relight=_gpu.compile<1>([&](UInt slot,Float3 center,Float environment){
                UInt i=dispatch_id().x,index=slot*CAPTURE_TEXELS+i;
                UInt id=_id_atlas->read(index);
                auto g=_geometry_atlas->read(index);
                Float3 rgb=make_float3(0.f);
                if_(id!=INVALID,[&]{
                    auto p=center+raw_direction(i)*g.w;
                    rgb=direct_diffuse(id,p,g.xyz(),environment);
                });
                _radiance_atlas->write(index,make_float4(rgb,1.f));
            });
            _mark_light=_gpu.compile<1>([&](UInt slot){_light_valid->write(slot,1u);});
            // Integrate every captured texel into a solid-angle weighted
            // low-resolution source, then perform Lambertian convolution.
            // No sparse nearest-neighbor sampling of tiny bright emitters.
            _reduce_diffuse=_gpu.compile<1>([&](UInt slot,UInt feedback){
                UInt i=dispatch_id().x,face=i/(DIFFUSE_SIDE*DIFFUSE_SIDE),j=i%(DIFFUSE_SIDE*DIFFUSE_SIDE);
                constexpr U step=SIDE/DIFFUSE_SIDE;
                UInt x=(j%DIFFUSE_SIDE)*step,y=(j/DIFFUSE_SIDE)*step;
                Float3 sum=make_float3(0.f);Float weights=0.f;
                for(auto k:dynamic_range(step*step)){
                    UInt sx=x+k%step,sy=y+k/step;
                    Float u=(cast<float>(sx)+.5f)*2.f/float(SIDE)-1.f;
                    Float v=(cast<float>(sy)+.5f)*2.f/float(SIDE)-1.f;
                    Float q=1.f+u*u+v*v,w=1.f/(q*sqrt(q));
                    UInt raw=slot*CAPTURE_TEXELS+face*SIDE*SIDE+sy*SIDE+sx;
                    Float3 rgb=make_float3(0.f);
                    if_(feedback!=0u,[&]{rgb=_bounce_atlas->read(raw).xyz();})
                        .else_([&]{rgb=_radiance_atlas->read(raw).xyz();});
                    sum+=rgb*w;weights+=w;
                }
                _directional_atlas->write(slot*DIFFUSE_TEXELS+i,make_float4(sum/max(weights,1e-8f),weights));
            });
            _convolve=_gpu.compile<1>([&](UInt slot,UInt unused){
                UInt i=dispatch_id().x,face=i/(DIFFUSE_SIDE*DIFFUSE_SIDE),j=i%(DIFFUSE_SIDE*DIFFUSE_SIDE);
                auto n=direction(face,(cast<float>(j%DIFFUSE_SIDE)+.5f)*2.f/float(DIFFUSE_SIDE)-1.f,
                    (cast<float>(j/DIFFUSE_SIDE)+.5f)*2.f/float(DIFFUSE_SIDE)-1.f);
                Float3 sum=make_float3(0.f);Float weights=0.f;
                for(auto k:dynamic_range(DIFFUSE_TEXELS)){
                    UInt f=k/(DIFFUSE_SIDE*DIFFUSE_SIDE),q=k%(DIFFUSE_SIDE*DIFFUSE_SIDE);
                    auto d=direction(f,(cast<float>(q%DIFFUSE_SIDE)+.5f)*2.f/float(DIFFUSE_SIDE)-1.f,
                        (cast<float>(q/DIFFUSE_SIDE)+.5f)*2.f/float(DIFFUSE_SIDE)-1.f);
                    auto v=_directional_atlas->read(slot*DIFFUSE_TEXELS+k);
                    Float w=max(dot(n,d),0.f)*v.w;
                    sum+=v.xyz()*w;weights+=w;
                }
                _diffuse_atlas->write(slot*DIFFUSE_TEXELS+i,make_float4(sum/max(weights,1e-8f),1.f));
            });
            _copy_direct=_gpu.compile<1>([&](UInt slot){
                UInt i=slot*CAPTURE_TEXELS+dispatch_id().x;
                _bounce_atlas->write(i,_radiance_atlas->read(i));
            });
            // Jacobi feedback reads a frozen direct field, never its output.
            // The first pass is just a copy; optional second bounce is local.
            _feedback_pass=_gpu.compile<1>([&](UInt slot,Float3 center,UInt start,UInt feedback){
                UInt i=start+dispatch_id().x,index=slot*CAPTURE_TEXELS+i;
                auto base=_radiance_atlas->read(index).xyz();
                Float3 rgb=base;
                UInt id=_id_atlas->read(index);
                if_((feedback!=0u)&(id!=INVALID),[&]{
                    auto g=_geometry_atlas->read(index);
                    auto p=center+raw_direction(i)*g.w;
                    auto gn=geometric_normal(id,g.xyz());
                    auto [incident,known]=gather_cube(slot,p,g.xyz(),gn,4u,true,UInt(COUNT),true,true);
                    rgb=base+diffuse_color(id,p)*incident;
                });
                _bounce_atlas->write(index,make_float4(safe_radiance(rgb,make_float3(0.f)),1.f));
            });
            _mark_gi=_gpu.compile<1>([&](UInt slot){_gi_valid->write(slot,1u);});
            _mark_lit=_gpu.compile<1>([&](UInt slot){_lit_valid->write(slot,1u);});
            _specular_source=_gpu.compile<1>([&](UInt slot,Float environment){
                UInt i=dispatch_id().x,index=slot*CAPTURE_TEXELS+i;
                UInt id=_id_atlas->read(index);
                Float3 rgb=make_float3(environment);
                if_(id!=INVALID,[&]{
                    rgb=_bounce_atlas->read(index).xyz()+_scene.triangles->read(id*5u+4u).xyz();
                });
                auto c=make_float4(safe_radiance(rgb,make_float3(0.f)),1.f);
                _source->write(i,c);_scratch->write(i,c);
            });
            _publish=_gpu.compile<1>([&](UInt slot){
                _atlas->write(slot*TEXELS+dispatch_id().x,_scratch->read(dispatch_id().x));
            });
            _capture=make_capture(nullptr);_main=make_main(nullptr);_preview_main=make_preview(nullptr);
        }

        static F3 face_axis(U face,U axis)
        {
            static constexpr float basis[6][3][3]={
                {{1,0,0},{0,0,-1},{0,1,0}},{{-1,0,0},{0,0,1},{0,1,0}},
                {{0,1,0},{1,0,0},{0,0,-1}},{{0,-1,0},{1,0,0},{0,0,1}},
                {{0,0,1},{1,0,0},{0,1,0}},{{0,0,-1},{-1,0,0},{0,1,0}}
            };
            return luisa::make_float3(basis[face][axis][0],basis[face][axis][1],basis[face][axis][2]);
        }
        // Twelve equal-solid-angle icosahedral directions, with a stable
        // orthographic basis. Axis-only sky sampling misses oblique light.
        static F3 sky_axis(U index,U axis)
        {
            constexpr float a=.5257311121f,b=.8506508084f;
            static constexpr float dirs[12][3]={
                {0,a,b},{0,a,-b},{0,-a,b},{0,-a,-b},
                {a,b,0},{a,-b,0},{-a,b,0},{-a,-b,0},
                {b,0,a},{b,0,-a},{-b,0,a},{-b,0,-a}
            };
            auto f=luisa::make_float3(dirs[index][0],dirs[index][1],dirs[index][2]);
            F3 r=luisa::make_float3(f.z,0.f,-f.x);
            if(std::abs(f.y)>.8f)r=luisa::make_float3(0.f,f.z,-f.y);
            float len=std::sqrt(r.x*r.x+r.y*r.y+r.z*r.z);
            r=r*(1.f/std::max(len,1e-6f));
            auto u=luisa::make_float3(f.y*r.z-f.z*r.y,f.z*r.x-f.x*r.z,f.x*r.y-f.y*r.x);
            return axis==0u?f:axis==1u?r:u;
        }
        static lcompute::Float3 constant(F3 p)
        {return lcompute::make_float3(p.x,p.y,p.z);}
        F3 scene_center() const
        {return (_scene.scene_min+_scene.scene_max)*.5f;}
        float scene_radius() const{return std::max(_scene.extent,.1f);}
        float ray_bias() const{return std::max(.0001f,scene_radius()*1e-5f);}

        static lcompute::UInt raw_index(lcompute::Float3 d)
        {
            using namespace lcompute;using namespace probes;
            auto [face,uv]=coordinates(d);
            auto px=clamp((uv*.5f+.5f)*float(SIDE),make_float2(0.f),make_float2(float(SIDE-1u)));
            return face*SIDE*SIDE+cast<U>(px.y)*SIDE+cast<U>(px.x);
        }
        static lcompute::Float3 raw_direction(lcompute::UInt i)
        {
            using namespace lcompute;using namespace probes;
            UInt j=i%(SIDE*SIDE);
            return direction(i/(SIDE*SIDE),(cast<float>(j%SIDE)+.5f)*2.f/float(SIDE)-1.f,
                (cast<float>(j/SIDE)+.5f)*2.f/float(SIDE)-1.f);
        }
        static lcompute::Float3 cosine_direction(lcompute::Float3 n,lcompute::UInt i,U count)
        {
            using namespace lcompute;using namespace probes;
            Float3 axis=make_float3(0.f,1.f,0.f);
            if_(abs(n.y)>.9f,[&]{axis=make_float3(1.f,0.f,0.f);});
            auto x=normalize(cross(axis,n)),y=cross(n,x);
            Float u=(cast<float>(i)+.5f)/float(count),a=2.f*PI*radical_inverse(i);
            return normalize(n*sqrt(1.f-u)+sqrt(u)*(x*cos(a)+y*sin(a)));
        }
        lcompute::Float3 geometric_normal(lcompute::UInt id,lcompute::Float3 facing)
        {
            using namespace lcompute;
            Float3 n=normalize(cross(_scene.triangles->read(id*5u+1u).xyz(),
                _scene.triangles->read(id*5u+2u).xyz()));
            if_(dot(n,facing)<0.f,[&]{n=-n;});
            return n;
        }
        lcompute::Float3 diffuse_color(lcompute::UInt id,lcompute::Float3 p)
        {
            using namespace lcompute;
            // Keep diffuse reflectance identical to the diffuse reference.
            return clamp(base_color(_scene,id,p),make_float3(0.f),make_float3(.99f));
        }

        // Independent source-space visibility. The sky is the original
        // uniform environment integrated with twelve directional shadow maps.
        // No directional sun or artificial ambient source is introduced.
        lcompute::Float shadow_tap(lcompute::UInt map,lcompute::Float2 uv,lcompute::Float depth,lcompute::Float bias,lcompute::Float2 slopes)
        {
            using namespace lcompute;using namespace probes;
            auto pixel=(uv*.5f+.5f)*float(SIDE)-.5f;
            auto cell=floor(pixel),frac=pixel-cell;
            Float value=0.f;
            for(U k=0;k<4u;++k){
                Int x=cast<int>(cell.x)+int(k&1u),y=cast<int>(cell.y)+int(k>>1u);
                UInt i=cast<U>(clamp(y,0,int(SIDE-1u)))*SIDE+cast<U>(clamp(x,0,int(SIDE-1u)));
                Float d=_shadow_depth->read(map*SIDE*SIDE+i);
                Float w=(k&1u?frac.x:1.f-frac.x)*(k&2u?frac.y:1.f-frac.y);
                auto delta=make_float2(cast<float>(x),cast<float>(y))-pixel;
                Float expected=depth+dot(delta,slopes);
                value+=ite(expected<=d+bias,1.f,0.f)*w;
            }
            return value;
        }
        lcompute::Float source_visibility(lcompute::Float3 source,lcompute::Float3 p,lcompute::Float3 gn,lcompute::UInt index)
        {
            using namespace lcompute;using namespace probes;
            auto v=p+gn*ray_bias()-source;
            Float len=length(v);
            Float visibility=0.f;
            if_(len>ray_bias(),[&]{
                if(_static_raster){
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
                        Float stored=_shadow_depth->read((SKY_MAPS+index*6u+face)*SIDE*SIDE+iy*SIDE+ix);
                        Float w=(k&1u?frac.x:1.f-frac.x)*(k&2u?frac.y:1.f-frac.y);
                        visibility+=ite(expected<=stored+max(ray_bias()*4.f,len*.001f),1.f,0.f)*w;
                    }
                }else{
                    auto delta=source-(p+gn*ray_bias());
                    visibility=ite(blocked(_scene,p+gn*ray_bias(),normalize(delta),max(length(delta)-ray_bias(),0.f)),0.f,1.f);
                }
            });
            return visibility;
        }
        lcompute::Float3 direct_diffuse(lcompute::UInt id,lcompute::Float3 p,lcompute::Float3 n,lcompute::Float environment)
        {
            using namespace lcompute;using namespace probes;
            Float3 incoming=make_float3(0.f);
            auto gn=geometric_normal(id,n);
            if_(_shadow_ready->read(0u)!=0u,[&]{
                Float sky=0.f,weight=0.f;
                for(auto k:dynamic_range(SKY_MAPS)){
                    auto f=_source_params->read(k*3u).xyz(),r=_source_params->read(k*3u+1u).xyz(),u=_source_params->read(k*3u+2u).xyz();
                    auto l=-f;
                    Float w=max(dot(n,l),0.f);
                    weight+=w;
                    if_((w>0.f)&(dot(gn,l)>0.f),[&]{
                        Float vis=0.f;
                        if(_static_raster){
                            auto v=p-constant(scene_center())+f*(2.f*scene_radius());
                            auto uv=make_float2(dot(v,r),-dot(v,u))/scene_radius();
                            Float2 slopes=make_float2(0.f);
                            Float den=dot(gn,f);
                            if_(abs(den)>.05f,[&]{
                                slopes=make_float2(-dot(gn,r),dot(gn,u))*(2.f*scene_radius()/float(SIDE))/den;
                            });
                            vis=shadow_tap(k,uv,dot(v,f),max(ray_bias()*4.f,scene_radius()*.0005f),slopes);
                        }else vis=ite(blocked(_scene,p+gn*ray_bias(),l,1e30f),0.f,1.f);
                        sky+=w*vis;
                    });
                }
                incoming+=make_float3(environment*sky/max(weight,1e-6f));
                for(auto k:dynamic_range(_scene.direct_count)){
                    UInt index=(SKY_MAPS+k)*3u;
                    auto source=_source_params->read(index).xyz(),sn=_source_params->read(index+1u).xyz();
                    auto sample=_source_params->read(index+2u);
                    auto flux=sample.xyz();
                    auto d=source-p;
                    Float dist2=dot(d,d);
                    auto l=d/sqrt(max(dist2,1e-12f));
                    Float c=max(dot(n,l),0.f),e=abs(dot(sn,-l));
                    if_((dist2>ray_bias()*ray_bias())&(c>0.f)&(dot(gn,l)>0.f)&(e>0.f),[&]{
                        // The effective disk area regularizes the point quadrature in
                        // the near field. It tends to the area integral at distance.
                        incoming+=flux*(c*e*source_visibility(source,p,gn,k)/(PI*max(dist2+sample.w/PI,ray_bias()*ray_bias())));
                    });
                }
            });
            return safe_radiance(diffuse_color(id,p)*incoming,make_float3(0.f));
        }

        // The local depth cube is a first-hit representation, not a solid
        // occupancy field. A hidden point is unknown; never treat it as a
        // confirmed blocker. A crossing must validate against a real triangle.
        lcompute::Float triangle_hit(lcompute::UInt id,lcompute::Float3 p,lcompute::Float3 d)
        {
            using namespace lcompute;using namespace probes;
            Float result=-1.f;
            if_(id!=INVALID,[&]{
                auto a=_scene.triangles->read(id*5u).xyz();
                auto e1=_scene.triangles->read(id*5u+1u).xyz(),e2=_scene.triangles->read(id*5u+2u).xyz();
                auto q=cross(d,e2);Float det=dot(e1,q);
                if_(abs(det)>1e-12f,[&]{
                    auto v=p-a,h=cross(v,e1);
                    Float u=dot(v,q)/det,w=dot(d,h)/det,t=dot(e2,h)/det;
                    if_((u>=-.001f)&(w>=-.001f)&(u+w<=1.001f)&(t>ray_bias()),[&]{result=t;});
                });
            });
            return result;
        }
        std::pair<lcompute::Float3,lcompute::Float> query(lcompute::UInt slot,lcompute::Float3 p,
            lcompute::Float3 d,bool first)
        {
            using namespace lcompute;using namespace probes;
            Float3 rgb=make_float3(0.f);Float known=0.f;
            auto center=_metadata->read(slot*3u).xyz();
            auto lo=_metadata->read(slot*3u+1u).xyz(),hi=_metadata->read(slot*3u+2u).xyz();
            Float limit=scene_radius()*2.f;
            for(U a=0;a<3u;++a){
                if_(abs(d[a])>1e-6f,[&]{
                    Float t=(ite(d[a]>0.f,hi[a],lo[a])-p[a])/d[a];
                    if_(t>0.f,[&]{limit=min(limit,t);});
                });
            }
            Float previous=0.f;
            Bool was_free=false,uncertain=false;
            // First test the ray origin, then take six nonuniform steps.
            // A small fixed iteration count bounds the query independently
            // of triangle count and probe resolution.
            for(auto k:dynamic_range(7u)){
                Float f=cast<float>(k)/6.f;
                Float t=ray_bias()*2.f+limit*f*f;
                auto q=p+d*t-center;
                Float len=length(q);
                if_(len>1e-6f,[&]{
                    UInt i=raw_index(q/len);
                    auto g=_geometry_atlas->read(slot*CAPTURE_TEXELS+i);
                    Float tolerance=max(ray_bias()*4.f,len*.003f);
                    Bool free=(g.w<=0.f)|(len<g.w-tolerance)|((k==0u)&(abs(len-g.w)<=tolerance));
                    Bool behind=(g.w>0.f)&(len>g.w+tolerance);
                    if_(behind&was_free,[&]{
                        Float a=previous,b=t;
                        for(U j=0;j<5u;++j){
                            Float m=(a+b)*.5f;
                            auto v=p+d*m-center;Float l=length(v);
                            auto h=_geometry_atlas->read(slot*CAPTURE_TEXELS+raw_index(v/max(l,1e-6f)));
                            if_((h.w<=0.f)|(l<h.w),[&]{a=m;}).else_([&]{b=m;});
                        }
                        auto v=p+d*b-center;
                        UInt hit=raw_index(v/max(length(v),1e-6f));
                        UInt id=_id_atlas->read(slot*CAPTURE_TEXELS+hit);
                        Float exact=triangle_hit(id,p,d);
                        Float lower=max(previous-ray_bias()*4.f,ray_bias()),upper=t+ray_bias()*4.f;
                        // At a triangle boundary, the refined depth texel can
                        // belong to an adjacent triangle. Try its immediate
                        // angular neighbors before classifying it as unknown.
                        if_((exact<lower)|(exact>upper),[&]{
                            exact=-1.f;
                            auto [face,uv]=coordinates(v/max(length(v),1e-6f));
                            auto cell=floor((uv*.5f+.5f)*float(SIDE)-.5f);
                            for(U j=0;j<4u;++j){
                                Float x=cell.x+float(j&1u)+.5f,y=cell.y+float(j>>1u)+.5f;
                                auto w=direction(face,x*2.f/float(SIDE)-1.f,y*2.f/float(SIDE)-1.f);
                                UInt candidate=_id_atlas->read(slot*CAPTURE_TEXELS+raw_index(w));
                                Float hit_t=triangle_hit(candidate,p,d);
                                if_((hit_t>=lower)&(hit_t<=upper)&((exact<0.f)|(hit_t<exact)),[&]{exact=hit_t;});
                            }
                        });
                        if_((exact>=lower)&(exact<=upper),[&]{
                            auto h=p+d*exact-center;
                            UInt raw=raw_index(h/max(length(h),1e-6f));
                            UInt idx=slot*CAPTURE_TEXELS+raw;
                            auto g2=_geometry_atlas->read(idx);
                            if_((g2.w>0.f)&(abs(length(h)-g2.w)<max(ray_bias()*4.f,g2.w*.008f))&
                                (dot(g2.xyz(),-d)>0.f),[&]{
                                if(first)rgb=_radiance_atlas->read(idx).xyz();
                                else rgb=_bounce_atlas->read(idx).xyz();
                                known=1.f;
                            });
                        });
                        uncertain=true;
                    });
                    if_(behind&!was_free,[&]{uncertain=true;});
                    was_free=free;
                    previous=t;
                    // Exit only a validated hit. A miss through the depth
                    // representation remains unknown if any segment was hidden.
                    if_((k==6u)&free&!uncertain&(g.w<=0.f),[&]{known=1.f;});
                });
                if_((known>.5f)|uncertain,[&]{break_();});
            }
            return {rgb,known};
        }
        lcompute::Float3 baseline(lcompute::UInt slot,lcompute::Float3 n)
        {
            using namespace lcompute;using namespace probes;
            return sample(_diffuse_atlas,slot*DIFFUSE_TEXELS,UInt(DIFFUSE_SIDE),UInt(DIFFUSE_SIDE),n).xyz();
        }
        // Low-frequency directional fallback. Box correction proposes a
        // direction; actual depth and the captured surface orientation must
        // be compatible with the receiver. This is not a visibility proof.
        std::pair<lcompute::Float3,lcompute::Float> directional_fallback(lcompute::UInt slot,
            lcompute::Float3 p,lcompute::Float3 n,lcompute::Float3 gn,lcompute::Float3 d,lcompute::Bool corrected)
        {
            using namespace lcompute;using namespace probes;
            auto w=corrected_direction(slot,p,d,corrected);
            UInt i=raw_index(w);
            auto g=_geometry_atlas->read(slot*CAPTURE_TEXELS+i);
            Float3 value=make_float3(0.f);Float valid=0.f;
            // Do not infer visibility of the real sky from a probe miss.
            if_(g.w>0.f,[&]{
                auto q=_metadata->read(slot*3u).xyz()+raw_direction(i)*g.w;
                auto delta=q-p;Float len=length(delta);
                auto l=delta/max(len,1e-6f);
                if_((len>ray_bias()*4.f)&(dot(n,l)>0.f)&(dot(gn,l)>0.f)&
                    (dot(g.xyz(),-l)>0.f)&(dot(l,d)>.7f),[&]{
                    value=sample(_directional_atlas,slot*DIFFUSE_TEXELS,UInt(DIFFUSE_SIDE),UInt(DIFFUSE_SIDE),w).xyz();
                    valid=1.f;
                });
            });
            return {value,valid};
        }

        std::pair<lcompute::Float3,lcompute::Float> gather_cube(lcompute::UInt slot,lcompute::Float3 p,
            lcompute::Float3 n,lcompute::Float3 gn,U count,bool first,lcompute::UInt secondary,
            lcompute::Bool use_fallback,lcompute::Bool corrected)
        {
            using namespace lcompute;using namespace probes;
            Float3 sum=make_float3(0.f);
            Float known_count=0.f,unknown=0.f;
            Bool retried=false;
            for(auto i:dynamic_range(count)){
                auto d=cosine_direction(n,i,count);
                if_(dot(gn,d)>0.f,[&]{
                    auto [rgb,known]=query(slot,p+gn*ray_bias(),d,first);
                    // At most one extra query per pixel. Choose one answer,
                    // never sum overlapping observations of the same ray.
                    if(!first){
                        if_((known<.5f)&(secondary<COUNT)&!retried,[&]{
                            auto [other,valid]=query(secondary,p+gn*ray_bias(),d,false);
                            rgb=ite(valid>.5f,other,rgb);known=max(known,valid);retried=true;
                        });
                    }
                    sum+=rgb*known;
                    known_count+=known;
                    if_((known<.5f)&use_fallback,[&]{
                        auto [value,valid]=directional_fallback(slot,p,n,gn,d,corrected);
                        sum+=value*valid;unknown+=1.f-valid;
                    });
                });
            }
            if_(use_fallback&(unknown>0.f),[&]{
                auto low=baseline(slot,n);
                if(!first){
                    if_(secondary<COUNT,[&]{
                        Float a=length(p-_metadata->read(slot*3u).xyz());
                        Float b=length(p-_metadata->read(secondary*3u).xyz());
                        low=(low/max(a,.1f)+baseline(secondary,n)/max(b,.1f))/
                            (1.f/max(a,.1f)+1.f/max(b,.1f));
                    });
                }
                sum+=low*unknown;
            });
            return {sum/float(count),known_count/float(count)};
        }
        lcompute::UInt assigned_slot(lcompute::UInt id)
        {
            using namespace lcompute;using namespace probes;
            return min(_mesh_probes->read(min(cast<U>(_scene.triangles->read(id*5u).w),
                std::max(_scene.mesh_count,1u)-1u)),COUNT-1u);
        }
        std::pair<lcompute::UInt,lcompute::UInt> choose_probes(lcompute::UInt assigned,
            lcompute::Float3 p,lcompute::Float3 n)
        {
            using namespace lcompute;using namespace probes;
            UInt best=COUNT,second=COUNT;Float best_score=-1.f,second_score=-1.f;
            for(auto k:dynamic_range(COUNT)){
                if_(_gi_valid->read(k)!=0u,[&]{
                    auto delta=p-_metadata->read(k*3u).xyz();
                    Float len=length(delta);
                    auto g=_geometry_atlas->read(k*CAPTURE_TEXELS+raw_index(delta/max(len,1e-6f)));
                    Float tol=max(ray_bias()*4.f,len*.015f);
                    Bool compatible=(g.w<=0.f)|(len<=g.w+tol);
                    // Hidden receivers can use low-frequency IBL, but are
                    // ranked below compatible observations.
                    Float score=ite(compatible,1.f,.025f)/(1.f+len/scene_radius());
                    if_(k==assigned,[&]{score*=1.02f;});
                    if_(score>best_score,[&]{
                        second=best;second_score=best_score;best=k;best_score=score;
                    }).else_([&]{
                        if_(score>second_score,[&]{second=k;second_score=score;});
                    });
                });
            }
            return {best,second};
        }
        lcompute::Float3 gi_shade(lcompute::UInt id,lcompute::Float3 p,lcompute::Float3 n,
            lcompute::Float3 d,lcompute::Float environment,lcompute::Float intensity,
            lcompute::Float rough,lcompute::Float mirror,lcompute::UInt mode,lcompute::Bool corrected,bool diagnostic)
        {
            using namespace lcompute;using namespace probes;
            auto assigned=assigned_slot(id);
            auto [slot,secondary]=choose_probes(assigned,p,n);
            auto gn=geometric_normal(id,n);
            Float3 indirect=make_float3(0.f);Float coverage=0.f;
            if_(slot<COUNT,[&]{
                if_(mode==9u,[&]{indirect=baseline(slot,n);}).else_([&]{
                    auto [rgb,known]=gather_cube(slot,p,n,gn,diagnostic?12u:4u,false,secondary,mode!=12u,corrected);
                    indirect=rgb;coverage=known;
                });
            });
            auto diffuse=diffuse_color(id,p)*indirect*intensity;
            Float3 result=diffuse;
            if_(mode==8u,[&]{
                auto emission=_scene.triangles->read(id*5u+4u).xyz();
                auto direct=direct_diffuse(id,p,n,environment);
                Float3 specular=make_float3(0.f);
                Float weight=0.f;
                if_((_lit_valid->read(assigned)!=0u)&(mirror>0.f),[&]{
                    auto r=normalize(d-2.f*dot(n,d)*n);
                    auto reflected=lookup(assigned,p,r,rough,corrected,true);
                    Float nv=clamp(dot(n,-d),0.f,1.f);
                    UInt x=cast<U>(clamp(nv*64.f,0.f,63.f)),y=cast<U>(clamp(rough*64.f,0.f,63.f));
                    auto lut=_lut->read(y*64u+x);
                    specular=reflected*clamp(lut.x+lut.y,0.f,1.f);
                    weight=mirror;
                });
                result=emission+(direct+diffuse)*(1.f-weight)+specular*weight;
            });
            if_(mode==13u,[&]{result=make_float3(1.f-coverage,coverage,0.f);});
            if_(mode==14u,[&]{
                result=make_float3(0.f);
                if_(slot==0u,[&]{result=make_float3(.9f,.2f,.2f);});
                if_(slot==1u,[&]{result=make_float3(.2f,.9f,.2f);});
                if_(slot==2u,[&]{result=make_float3(.2f,.4f,.9f);});
                if_(slot==3u,[&]{result=make_float3(.9f,.8f,.2f);});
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
        auto resolved_hit(lcompute::UInt id, lcompute::Float stored,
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
                UInt selected, UInt override_roughness, Float light_environment, Float gi_intensity) {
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

        MainShader make_main(const lcompute::Image<uint32_t> *visibility_buffer, bool diagnostic = false)
        {
            using namespace lcompute;
            using namespace probes;
            return _gpu.compile<2>([&, visibility_buffer, diagnostic](ImageFloat output, Float3 eye,
                Float3 forward, Float3 right, Float3 up, Float tan_fov, Float environment,
                Float mirror, UInt mode, UInt materials, Float roughness, UInt corrected, UInt selected, UInt override_roughness, Float light_environment, Float gi_intensity) {
                auto xy = dispatch_id().xy();
                auto size = dispatch_size().xy();
                Float2 uv = (make_float2(cast<float>(xy.x), cast<float>(xy.y)) + .5f) /
                    make_float2(cast<float>(size.x), cast<float>(size.y));
                Float3 rgb = make_float3(environment);
                if_(((mode>=3u)&(mode<=6u))|(mode==11u)|(mode==15u)|(mode==16u)|(mode==17u)|(mode==18u), [&] {
                    // Show the actual stored cube, including the selected GGX mip.
                    rgb = make_float3(.03f);
                    if_((_metadata->read(selected*3u).w>.5f)&(mode!=17u)&(mode!=18u), [&] {
                        Float2 cell = uv * make_float2(3.f, 2.f);
                        UInt face = min(cast<U>(cell.x), 2u) + 3u * min(cast<U>(cell.y), 1u);
                        Float2 q = (cell - floor(cell)) * 2.f - 1.f;
                        auto d = direction(face, q.x, q.y);
                        Float mip = clamp(roughness, 0.f, 1.f) * float(LEVELS - 1u);
                        UInt a = cast<U>(floor(mip)), b = min(a + 1u, LEVELS - 1u);
                        if_(_lit_valid->read(selected)!=0u,[&]{
                            auto c0=sample(_atlas,selected*TEXELS,UInt(SIDE),SIDE>>a,d).xyz();
                            auto c1=sample(_atlas,selected*TEXELS,UInt(SIDE),SIDE>>b,d).xyz();
                            rgb=c0+(c1-c0)*(mip-cast<float>(a));
                        });
                        if_(mode != 3u, [&] {
                            UInt x = min(cast<U>((q.x * .5f + .5f) * float(SIDE)), SIDE - 1u);
                            UInt y = min(cast<U>((q.y * .5f + .5f) * float(SIDE)), SIDE - 1u);
                            UInt index = selected * CAPTURE_TEXELS + face * SIDE * SIDE + y * SIDE + x;
                            auto g = _geometry_atlas->read(index);
                            UInt id = _id_atlas->read(index);
                            if_(mode == 4u, [&] {
                                // Radial depth in world units, displayed with a logarithmic-like range.
                                Float value = ite(id == INVALID, 0.f, 1.f / (1.f + g.w));
                                rgb = make_float3(value);
                            });
                            if_(mode == 5u, [&] {
                                rgb = ite(id == INVALID, make_float3(0.f), g.xyz() * .5f + .5f);
                            });
                            if_((mode==15u)|(mode==16u),[&]{
                                rgb=make_float3(0.f);
                                if_(id!=INVALID,[&]{
                                    auto p=_metadata->read(selected*3u).xyz()+raw_direction(index%CAPTURE_TEXELS)*g.w;
                                    rgb=ite(mode==15u,base_color(_scene,id,p),geometry_color(id,p,0u));
                                });
                            });
                            if_(mode == 11u, [&] {
                                rgb = make_float3(0.f);
                                if_(_gi_valid->read(selected) != 0u, [&] {
                                    rgb = _bounce_atlas->read(index).xyz();
                                });
                            });
                            if_(mode == 6u, [&] {
                                rgb = make_float3(.03f);
                                if_(_light_valid->read(selected) != 0u, [&] {
                                    rgb = _radiance_atlas->read(index).xyz();
                                });
                            });
                        });
                    });
                    if_((mode==17u)|(mode==18u),[&]{
                        rgb=make_float3(0.f);
                        if(_static_raster){
                            if_(_shadow_ready->read(0u)!=0u,[&]{
                                Float2 layout=ite(mode==18u,make_float2(4.f,3.f),make_float2(3.f,2.f));
                                auto cell=uv*layout;
                                UInt x=cast<U>(floor(cell.x)),y=cast<U>(floor(cell.y));
                                UInt map=x+y*cast<U>(layout.x);
                                Bool valid=mode==18u;
                                if_(mode==17u,[&]{
                                    if(_scene.direct_count>0u){
                                        map+=SKY_MAPS+min(selected,_scene.direct_count-1u)*6u;
                                        valid=true;
                                    }
                                });
                                if_(valid,[&]{
                                    auto pixel=clamp((cell-floor(cell))*float(SIDE),make_float2(0.f),make_float2(float(SIDE-1u)));
                                    Float z=_shadow_depth->read(map*SIDE*SIDE+cast<U>(pixel.y)*SIDE+cast<U>(pixel.x));
                                    rgb=make_float3(ite(z<1e29f,1.f/(1.f+z/max(scene_radius()*.1f,.1f)),0.f));
                                });
                            });
                        }
                    });
                }).else_([&] {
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
                    if_((mode == 7u) | (mode == 8u), [&] { rgb = make_float3(light_environment); });
                    if_(mode >= 9u, [&] { rgb = make_float3(0.f); });
                    if_(id != INVALID, [&] {
                        auto p = eye + d * t;
                        auto n = normal(_scene, id, d, p);
                        auto albedo = geometry_color(id, p, materials);
                        auto mat = _scene.triangles->read(id * 5u + 4u);
                        if_(mode >= 8u, [&] {
                            Float rough = clamp(ite(override_roughness != 0u, roughness, mat.w), 0.f, 1.f);
                            rgb = gi_shade(id, p, n, d, light_environment, gi_intensity, rough, mirror, mode, corrected != 0u, diagnostic);
                        }).else_([&] {
                        if_(mode == 7u, [&] {
                            rgb = _scene.triangles->read(id*5u+4u).xyz()+direct_diffuse(id,p,n,light_environment);
                        }).else_([&] {
                        if_(mode == 2u, [&] { rgb = albedo; }).else_([&] {
                            Float rough = ite(override_roughness != 0u, roughness, mat.w);
                            rgb = shade(id, p, n, d, albedo, environment,
                                mirror, clamp(rough, 0.f, 1.f), mode, corrected != 0u);
                        });
                        });
                        });
                    });
                });
                output.write(xy, make_float4(safe_radiance(rgb, make_float3(environment)), 1.f));
            });
        }

        void begin(U slot,F3 p,F3 lo,F3 hi,const Frame &frame,bool geometry=true)
        {
            _active=slot;_pending={p,lo,hi,false};_geometry_dirty=geometry;
            _face=geometry?0u:6u;_stage=0u;_offset=0u;_source_level=1u;_level=1u;
            _capture_env=frame.environment;_capture_light_env=frame.light_environment;
            _capture_materials=frame.material_colors;_capture_raster=frame.raster_capture;
            _gi_bounces=std::clamp(frame.gi_bounces,1u,2u);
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
                stream<<_source_params.copy_from(_source_data.data())<<_clear().dispatch(COUNT)<<_build_lut().dispatch(64u*64u)
                    <<_assign(0u,0u,1u).dispatch(std::max(_scene.mesh_count,1u));
                _initialized=true;
                begin(0u,frame.initial_probe,lo,hi,frame);
                return;
            }
            if(frame.bake_paused)return;
            if(!_shadows_built){
                mark(Shadow);
                U total=SKY_MAPS+6u*_scene.direct_count;
                if(_static_raster&&_shadow_face<total){
                    U map=_shadow_face++;
                    if(map<SKY_MAPS){
                        auto f=sky_axis(map,0),r=sky_axis(map,1),u=sky_axis(map,2);
                        auto eye=scene_center()-f*(2.f*scene_radius());
                        draw(stream,_cube_visibility,_cube_depth,eye,f,r,u,scene_radius(),.0001f,SIDE,SIDE,4.f*scene_radius());
                        stream<<_copy_shadow(map,0u).dispatch(SIDE*SIDE);
                    }else{
                        U face=(map-SKY_MAPS)%6u;
                        auto f=face_axis(face,0),r=face_axis(face,1),u=face_axis(face,2);
                        auto eye=_scene.direct[(map-SKY_MAPS)/6u].position;
                        draw(stream,_cube_visibility,_cube_depth,eye,f,r,u,1.f,.0001f,SIDE,SIDE);
                        stream<<_copy_shadow(map,1u).dispatch(SIDE*SIDE);
                    }
                    return;
                }
                stream<<_mark_shadows().dispatch(1u);
                _shadows_built=true;return;
            }
            if(frame.remove_serial!=_remove_serial){
                _remove_serial=frame.remove_serial;
                if(_baking&&_active==selected)_baking=false;
                _auto_attempted[selected]=true;_needs_refresh[selected]=false;
                _probes[selected].ready=false;_gi_ready[selected]=false;
                mark(Setup);stream<<_remove(selected).dispatch(1u);return;
            }
            if(frame.assignment_serial!=_assignment_serial){
                _assignment_serial=frame.assignment_serial;mark(Setup);
                stream<<_assign(selected,std::min(frame.mesh_id,std::max(_scene.mesh_count,1u)-1u),U(frame.assign_all))
                    .dispatch(frame.assign_all?std::max(_scene.mesh_count,1u):1u);return;
            }
            if(frame.light_environment!=_capture_light_env||std::clamp(frame.gi_bounces,1u,2u)!=_gi_bounces){
                for(U k=0;k<COUNT;++k)_needs_refresh[k]=_probes[k].ready;
                auto p=_baking?_pending.origin:(_probes[selected].ready?_probes[selected].origin:frame.initial_probe);
                U target=_baking?_active:selected;
                bool recapture=_baking?_geometry_dirty&&!_probes[target].ready:!_probes[target].ready;
                auto bounds_min=_baking?_pending.lo:(_probes[target].ready?_probes[target].lo:lo);
                auto bounds_max=_baking?_pending.hi:(_probes[target].ready?_probes[target].hi:hi);
                begin(target,p,bounds_min,bounds_max,frame,recapture);
                _needs_refresh[target]=false;_gi_ready.fill(false);
                mark(Setup);stream<<_invalidate_lighting().dispatch(COUNT);return;
            }
            if(frame.capture_serial!=_capture_serial){
                _capture_serial=frame.capture_serial;_auto_attempted[selected]=true;
                begin(selected,frame.position,lo,hi,frame);_gi_ready[selected]=false;_probes[selected].ready=false;
                mark(Setup);stream<<_remove(selected).dispatch(1u);return;
            }
            if(frame.rebake_serial!=_rebake_serial){
                _rebake_serial=frame.rebake_serial;
                if(_probes[selected].ready)begin(selected,_probes[selected].origin,lo,hi,frame,false);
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
                _pending.ready=true;_probes[_active]=_pending;_gi_ready[_active]=false;
                ++_stage;return;
            }
            if(_stage==1u){
                mark(Direct);stream<<_relight(_active,_pending.origin,_capture_light_env).dispatch(CAPTURE_TEXELS)
                    <<_mark_light(_active).dispatch(1u);
                ++_stage;return;
            }
            if(_stage==2u){
                mark(Diffuse);stream<<_reduce_diffuse(_active,0u).dispatch(DIFFUSE_TEXELS)<<_convolve(_active,0u).dispatch(DIFFUSE_TEXELS);
                ++_stage;return;
            }
            if(_stage==3u&&_gi_bounces==1u){
                mark(FeedbackBake);stream<<_copy_direct(_active).dispatch(CAPTURE_TEXELS);++_stage;return;
            }
            if(_stage==3u){
                U count=batch(FeedbackBake,CAPTURE_TEXELS-_offset,_gi_bounces>1u?8192u:65536u);
                mark(FeedbackBake,count);
                stream<<_feedback_pass(_active,_pending.origin,_offset,U(_gi_bounces>1u)).dispatch(count);
                _offset+=count;
                if(_offset==CAPTURE_TEXELS){_offset=0u;++_stage;}
                return;
            }
            if(_stage==4u){
                mark(PublishGI);
                if(_gi_bounces>1u)stream<<_reduce_diffuse(_active,1u).dispatch(DIFFUSE_TEXELS)<<_convolve(_active,1u).dispatch(DIFFUSE_TEXELS);
                stream<<_mark_gi(_active).dispatch(1u);
                _gi_ready[_active]=true;++_stage;return;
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
            _radiance_atlas = gpu.create_buffer<F4>(COUNT * CAPTURE_TEXELS);
            _id_atlas = gpu.create_buffer<U>(COUNT * CAPTURE_TEXELS);
            _geometry_scratch = gpu.create_buffer<F4>(CAPTURE_TEXELS);
            _id_scratch=gpu.create_buffer<U>(CAPTURE_TEXELS);
            _light_valid=gpu.create_buffer<U>(COUNT);_gi_valid=gpu.create_buffer<U>(COUNT);
            _lit_valid=gpu.create_buffer<U>(COUNT);_shadow_ready=gpu.create_buffer<U>(1u);
            _shadow_depth=gpu.create_buffer<float>(SHADOW_MAPS*SIDE*SIDE);
            _source_data.resize((SKY_MAPS+GpuScene::direct_samples)*3u);
            for(U k=0;k<SKY_MAPS;++k)for(U a=0;a<3u;++a){
                auto v=sky_axis(k,a);_source_data[k*3u+a]=luisa::make_float4(v.x,v.y,v.z,0.f);
            }
            for(U k=0;k<_scene.direct_count;++k){
                const auto &v=_scene.direct[k];U i=(SKY_MAPS+k)*3u;
                _source_data[i]=luisa::make_float4(v.position.x,v.position.y,v.position.z,0.f);
                _source_data[i+1u]=luisa::make_float4(v.normal.x,v.normal.y,v.normal.z,0.f);
                _source_data[i+2u]=luisa::make_float4(v.flux.x,v.flux.y,v.flux.z,v.area);
            }
            _source_params=gpu.create_buffer<F4>(_source_data.size());
            _bounce_atlas=gpu.create_buffer<F4>(COUNT*CAPTURE_TEXELS);
            _diffuse_atlas=gpu.create_buffer<F4>(COUNT*DIFFUSE_TEXELS);
            _directional_atlas=gpu.create_buffer<F4>(COUNT*DIFFUSE_TEXELS);
            _metadata = gpu.create_buffer<F4>(COUNT * 3u);
            _mesh_probes = gpu.create_buffer<U>(std::max(scene.mesh_count, 1u));
            _lut = gpu.create_buffer<F4>(64u * 64u);
            init_raster(resolution);
            compile();
        }

        const char *name() const override{return "Depth-reprojected cubemap GI";}
        U ready_probes() const override
        {
            U count = 0u;
            for (const auto &p : _probes) count += p.ready;
            return count;
        }
        U capacity_probes() const override { return probes::COUNT; }
        bool raster_probes() const override { return bool(_static_raster); }
        bool baking() const override{return _baking||!_shadows_built||std::any_of(_needs_refresh.begin(),_needs_refresh.end(),[](bool v){return v;});}
        bool ready_direct() const override{return _shadows_built;}
        const char *bake_stage() const override
        {
            return stage_name(_pending_stage != Idle ? _pending_stage : (_baking ? _submitted : Idle));
        }
        float bake_progress() const override
        {
            using namespace probes;
            if(!_shadows_built)return float(_shadow_face)/float(SKY_MAPS+6u*_scene.direct_count);
            if(!_baking)return 1.f;
            if(_face<6u)return float(_face)/6.f;
            if(_stage==3u)return _gi_bounces==1u?1.f:float(_offset)/float(CAPTURE_TEXELS);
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
            static constexpr const char *names[]={"Idle","Setup","Source shadow maps","Cube geometry","Publish geometry",
                "Direct radiance","Cosine convolution","Optional feedback","Publish cube","Specular source","Radiance mips","GGX","Primary raster","Screen shading"};
            return U(stage)<StageCount?names[U(stage)]:"Unknown";
        }
        bool measure_energy(lcompute::Stream &stream,U slot,EnergyStats &stats) override
        {
            using namespace probes;
            if(slot>=COUNT||!_gi_ready[slot])return false;
            std::vector<F4> direct(CAPTURE_TEXELS),bounce(CAPTURE_TEXELS);
            std::vector<U> ids(CAPTURE_TEXELS);
            stream<<_radiance_atlas.view(slot*CAPTURE_TEXELS,CAPTURE_TEXELS).copy_to(direct.data())
                <<_bounce_atlas.view(slot*CAPTURE_TEXELS,CAPTURE_TEXELS).copy_to(bounce.data())
                <<_id_atlas.view(slot*CAPTURE_TEXELS,CAPTURE_TEXELS).copy_to(ids.data())<<lcompute::synchronize();
            stats={};
            auto lum=[](F4 v){return .2126*double(v.x)+.7152*double(v.y)+.0722*double(v.z);};
            for(U i=0;i<CAPTURE_TEXELS;++i){
                if(ids[i]==INVALID)continue;
                double d=lum(direct[i]),total=lum(bounce[i]),indirect=total-d;
                if(!std::isfinite(d)||!std::isfinite(total)||d<0.0||indirect<-.00001){++stats.invalid;continue;}
                ++stats.samples;stats.direct_mean+=d;stats.indirect_mean+=std::max(0.,indirect);
                stats.direct_peak=std::max(stats.direct_peak,d);stats.indirect_peak=std::max(stats.indirect_peak,indirect);
                stats.transport_peak=std::max(stats.transport_peak,total);
            }
            if(stats.samples){stats.direct_mean/=stats.samples;stats.indirect_mean/=stats.samples;}
            stats.transport_bound=stats.direct_peak*(_gi_bounces>1u?1.99:1.);
            for(U i=0;i<CAPTURE_TEXELS;++i)if(ids[i]!=INVALID&&lum(bounce[i])>stats.transport_bound*1.001+1e-6)++stats.bound_violations;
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
            auto &shader = raster ? _raster : _main;
            if (frame.reflection_mode == 10u)
            {
                auto &area = raster ? _area_raster : _area_main;
                if (!area) area = make_main(raster ? &_primary_visibility : nullptr, true);
                dispatch_view(stream, frame, output, area, 10u);
                return true;
            }
            U mode = frame.reflection_mode;
            if(mode==8u&&ready_gi()==0u)mode=ready_direct()?7u:2u;
            auto &view = mode <= 2u ? (raster ? _preview_raster : _preview_main) : shader;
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
                std::min(frame.reflection_slot, probes::COUNT - 1u), U(frame.roughness_override), frame.light_environment, frame.gi_intensity).dispatch(output.size());
            if (frame.profile_stages)
            {
                stream.synchronize();
                _timings[Shade] = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            }
        }
    };
}
