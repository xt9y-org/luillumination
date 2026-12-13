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
        static constexpr uint32_t GI_SIDE = 16u, GI_DEPTH = 4u;
        static constexpr uint32_t RECEIVER_SIDE = 64u, RECEIVERS = 6u * RECEIVER_SIDE * RECEIVER_SIDE;
        static constexpr uint32_t GI_LEAVES = 6u * GI_SIDE * GI_SIDE;
        static constexpr uint32_t GI_FACE_NODES = (4u * GI_SIDE * GI_SIDE - 1u) / 3u;
        static constexpr uint32_t GI_NODES = 6u * GI_FACE_NODES;
        static constexpr uint32_t GI_LEAF_START = (GI_SIDE * GI_SIDE - 1u) / 3u;
        static constexpr uint32_t GI_MIPS = 8u * GI_SIDE * GI_SIDE - 2u;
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
        B4 _atlas, _scratch, _source, _metadata, _lut;
        // Unfiltered geometric and physical radiance layers, separate from GGX.
        B4 _geometry_atlas, _geometry_scratch, _radiance_atlas, _radiance_scratch;
        lcompute::Buffer<U> _id_atlas, _id_scratch, _light_valid;
        lcompute::Shader1D<U, F3, float> _light_capture;
        // Cube-local geometry hierarchy and Jacobi radiance fields. No external GI grid.
        B4 _gi_position, _gi_normal, _gi_albedo, _gi_base, _gi_field, _gi_next;
        B4 _gi_geometric, _gi_geometric_atlas;
        lcompute::Buffer<float> _transfer;
        lcompute::Shader1D<U,U> _build_transfer;
        lcompute::Shader1D<U> _publish_geometric;
        std::array<bool,probes::COUNT> _transfer_valid{};
        std::array<F3,probes::COUNT> _transfer_origin{};
        std::array<bool,probes::COUNT> _transfer_raster{};
        U _transfer_offset=0u;
        B4 _gi_atlas, _gi_cones, _gi_cone_atlas, _gi_indirect, _gi_receiver;
        B4 _direct_receiver, _direct_samples, _receiver_samples;
        B4 _receiver_filtered,_direct_filtered,_diffuse_scratch,_diffuse_atlas,_sky_atlas;
        lcompute::Buffer<U> _receiver_alias;
        lcompute::Shader1D<U> _smooth_receivers,_commit_receivers,_smooth_direct,_commit_direct;
        lcompute::Shader1D<> _build_diffuse;
        lcompute::Shader1D<U> _publish_diffuse,_build_sky;
        U _receiver_filter_step=0u;
        bool _direct_smoothed=false;
        lcompute::Buffer<U> _receiver_indices, _receiver_indices_atlas, _lit_valid;
        lcompute::Shader1D<U, F3, U, U> _receiver_gather;
        lcompute::Shader1D<U, F3, float,U> _direct_reconstruct;
        lcompute::Shader1D<U> _publish_receiver_geometry, _publish_direct_samples, _mark_lit;
        B4 _gi_history, _gi_history_atlas;
        lcompute::Shader1D<U> _gi_store_history, _gi_publish_history;
        B4 _lit_atlas;
        lcompute::Shader1D<U, F3> _lit_source;
        lcompute::Shader1D<U> _lit_publish, _gi_publish_cones, _gi_publish_receivers;
        lcompute::Buffer<U> _gi_valid;
        lcompute::Shader1D<F3> _gi_leaves;
        lcompute::Shader1D<U> _gi_parents, _gi_reduce, _gi_copy, _gi_cone_mip, _gi_publish;
        lcompute::Shader1D<U, U, U> _gi_bounce;
        lcompute::Shader1D<U> _gi_mark;
        S1 _gi_cone_base;
        lcompute::Buffer<U> _mesh_probes;
        lcompute::Shader1D<U, U, U> _assign;
        S1 _clear, _build_lut, _invalidate_lighting;
        lcompute::Shader1D<U, U, U> _filter;
        lcompute::Shader1D<U> _downsample;
        lcompute::Shader1D<U> _publish, _publish_light, _mark_light;
        lcompute::Shader1D<U, F3, F3, F3> _publish_meta;
        lcompute::Shader1D<U, F3, F3> _box;
        lcompute::Shader1D<U> _remove;
        CaptureShader _capture, _raster_capture;
        MainShader _main, _raster, _area_main, _area_raster, _preview_main, _preview_raster;
        lcompute::Image<uint32_t> _primary_visibility, _cube_visibility;
        lcompute::DepthBuffer _primary_depth, _cube_depth;
        std::unique_ptr<lcompute::NativeRasterShader> _static_raster;

        struct Probe {
            F3 origin{}, lo{}, hi{};
            bool ready = false;
        };
        std::array<Probe, probes::COUNT> _probes{};
        Probe _pending{};
        U _active = 0u, _face = 0u, _source_level = 1u, _level = 1u, _offset = 0u;
        U _light_offset = 0u, _receiver_offset = 0u;
        bool _direct_reconstructed = false;
        U _reconstruct_offset=0u,_lit_source_offset=0u;
        std::array<bool,probes::COUNT> _auto_attempted{};
        U _gi_stage = 0u, _gi_level = 0u, _gi_iteration = 0u, _gi_offset = 0u;
        U _gi_bounces = 3u;
        bool _light_published = false;
        U _lit_source_level = 1u, _lit_level = 1u, _lit_offset = 0u;
        std::array<bool, probes::COUNT> _gi_ready{};
        std::array<float, probes::COUNT> _baked_environment{};
        std::array<U, probes::COUNT> _baked_bounces{};
        std::array<bool, probes::COUNT> _needs_refresh{};
        lcompute::Shader1D<U> _restore_capture;
        bool _refresh = false;
        U _refresh_passes = 0u;
        U _capture_serial = 0u, _remove_serial = 0u, _assignment_serial = 0u, _rebake_serial = 0u;
        bool _initialized = false, _baking = false, _geometry_published = false;
        float _capture_env = .025f, _capture_light_env = .3f;
        bool _capture_materials = false;
        bool _capture_raster = false;

        enum Stage : U { Idle, Setup, Capture, RadianceMips, GGX, PublishGeometry,
            Direct, PublishDirect, Restore, Leaves, Hierarchy, Reduce, Bounce,
            ConeBase, ConeMips, LitSource, LitMips, LitGGX, PublishGI, Primary, Shade, ReceiverGather, DirectReconstruct, Transfer, ReceiverFilter, DiffuseFallback, StageCount };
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
        U batch(Stage stage, U remaining, U initial)
        {
            if (!_batch[stage]) _batch[stage] = initial;
            U minimum=(stage==Bounce||stage==ReceiverGather)?1u:128u;
            U maximum=(stage==Bounce||stage==ReceiverGather)?64u:
                ((stage==DirectReconstruct||stage==LitSource||stage==Transfer)?32768u:4096u);
            return std::min(remaining, std::clamp(_batch[stage], minimum, maximum));
        }
        void record(Stage stage, double ms, U count)
        {
            _timings[stage] = ms;
            if (!count) return;
            // Submission-to-completion latency includes queue delay. It is
            // deliberately conservative for pacing, not a GPU timestamp.
            double ratio = std::clamp(double(_budget_ms) / std::max(ms, .1), .25, 2.0);
            U minimum=(stage==Bounce||stage==ReceiverGather)?1u:128u;
            U maximum=(stage==Bounce||stage==ReceiverGather)?64u:
                ((stage==DirectReconstruct||stage==LitSource||stage==Transfer)?32768u:4096u);
            _batch[stage] = std::clamp(U(double(count) * ratio), minimum, maximum);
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
            const auto &atlas = lit ? _lit_atlas : _atlas;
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
            Bool ready = _metadata->read(slot * 3u).w > .5f;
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
            _light_capture = _gpu.compile<1>([&](UInt start, Float3 center, Float environment) {
                UInt i = start + dispatch_id().x;
                UInt face = i / (RECEIVER_SIDE*RECEIVER_SIDE), pixel = i % (RECEIVER_SIDE*RECEIVER_SIDE);
                constexpr U step = SIDE / RECEIVER_SIDE;
                UInt x = (pixel % RECEIVER_SIDE)*step, y = (pixel / RECEIVER_SIDE)*step;
                UInt raw = face*SIDE*SIDE+(y+step/2u)*SIDE+x+step/2u;
                UInt chosen = raw;
                Float best = 1e30f;
                // Prefer the actual centre hit, otherwise a nearby valid hit
                // in the same angular cell. Never average through foreground.
                if_(_id_scratch->read(raw)==INVALID, [&] {
                    for (auto k : dynamic_range(step*step))
                    {
                        UInt q = face*SIDE*SIDE+(y+k/step)*SIDE+x+k%step;
                        auto g = _geometry_scratch->read(q);
                        Float dx = cast<float>(k%step)-float(step/2u);
                        Float dy = cast<float>(k/step)-float(step/2u);
                        Float d2 = dx*dx+dy*dy;
                        if_((g.w>0.f)&(d2<best),[&]{chosen=q;best=d2;});
                    }
                });
                UInt id = _id_scratch->read(chosen);
                _receiver_indices->write(i,chosen);
                Float3 incident = make_float3(0.f);
                if_(id!=INVALID,[&]{
                    auto g = _geometry_scratch->read(chosen);
                    auto p = center + raw_direction(chosen)*g.w;
                    incident = direct_radiance(id,p,g.xyz(),environment,32u,center);
                });
                _direct_samples->write(i,make_float4(incident,0.f));
            });
            _direct_reconstruct = _gpu.compile<1>([&](UInt start, Float3 center, Float environment,UInt slot) {
                UInt i=start+dispatch_id().x;
                UInt id=_id_scratch->read(i);
                Float3 rgb=make_float3(environment);
                if_(id!=INVALID,[&]{
                    auto g=_geometry_scratch->read(i);
                    auto p=center+raw_direction(i)*g.w;
                    auto [incident,confidence]=receiver_filter(UInt(0u),center,p,g.xyz(),false,true);
                    Float3 fallback=sample(_sky_atlas,slot*GI_LEAVES,UInt(GI_SIDE),UInt(GI_SIDE),g.xyz()).xyz()*environment;
                    rgb=_scene.triangles->read(id*5u+4u).xyz()+base_color(_scene,id,p)*
                        (incident*confidence+fallback*(1.f-confidence));
                });
                _radiance_scratch->write(i,make_float4(rgb,1.f));
            });
            _publish_receiver_geometry = _gpu.compile<1>([&](UInt slot){
                UInt i=dispatch_id().x;
                _receiver_indices_atlas->write(slot*RECEIVERS+i,_receiver_indices->read(i));
            });
            _publish_direct_samples = _gpu.compile<1>([&](UInt slot){
                UInt i=dispatch_id().x;
                _direct_receiver->write(slot*RECEIVERS+i,_direct_samples->read(i));
            });
            _mark_lit = _gpu.compile<1>([&](UInt slot){_lit_valid->write(slot,1u);});
            _publish = _gpu.compile<1>([&](UInt slot) {
                UInt i = dispatch_id().x;
                _atlas->write(slot * TEXELS + i, _scratch->read(i));
                if_(i < CAPTURE_TEXELS, [&] {
                    UInt target = slot * CAPTURE_TEXELS + i;
                    _geometry_atlas->write(target, _geometry_scratch->read(i));
                    _id_atlas->write(target, _id_scratch->read(i));
                });
            });
            _publish_light = _gpu.compile<1>([&](UInt slot) {
                UInt i = dispatch_id().x;
                _radiance_atlas->write(slot * CAPTURE_TEXELS + i, _radiance_scratch->read(i));
            });
            _mark_light = _gpu.compile<1>([&](UInt slot) { _light_valid->write(slot, 1u); });
            _publish_meta = _gpu.compile<1>([&](UInt slot, Float3 origin, Float3 lo, Float3 hi) {
                _metadata->write(slot * 3u + 1u, make_float4(lo, 0.f));
                _metadata->write(slot * 3u + 2u, make_float4(hi, 0.f));
                _metadata->write(slot * 3u, make_float4(origin, 1.f));
                _light_valid->write(slot, 0u);
                _gi_valid->write(slot, 0u);
                _lit_valid->write(slot, 0u);
            });
            _box = _gpu.compile<1>([&](UInt slot, Float3 lo, Float3 hi) {
                _metadata->write(slot * 3u + 1u, make_float4(lo, 0.f));
                _metadata->write(slot * 3u + 2u, make_float4(hi, 0.f));
            });
            _remove = _gpu.compile<1>([&](UInt slot) {
                _metadata->write(slot * 3u, make_float4(0.f));
                _light_valid->write(slot, 0u);
                _gi_valid->write(slot, 0u);
                _lit_valid->write(slot, 0u);
            });
            compile_transport();
            _capture = make_capture(nullptr);
            _main = make_main(nullptr);
            _preview_main = make_preview(nullptr);
        }

        // Direct-only version of main/reference.h's diffuse NEE estimator.
        // The same emissive triangles, uniform triangle selection, area PDF,
        // two-sided emitter cosine and visibility test are used. No MIS weight
        // is needed because no competing emitter-hit estimator is accumulated.
        lcompute::Float3 direct_radiance(lcompute::UInt id, lcompute::Float3 p, lcompute::Float3 n,
            lcompute::Float environment, U samples, lcompute::Float3 center)
        {
            using namespace lcompute;
            using namespace probes;
            Float3 incoming = make_float3(0.f);
            auto e1g=_scene.triangles->read(id*5u+1u).xyz();
            auto e2g=_scene.triangles->read(id*5u+2u).xyz();
            Float3 gn=normalize(cross(e1g,e2g));
            if_(dot(gn,n)<0.f,[&]{gn=-gn;});
            Float eps=max(std::max(1e-4f,_scene.extent*1e-5f),1e-7f*max(abs(p.x),max(abs(p.y),abs(p.z))));
            auto origin=p+gn*eps;
            const U nl = _scene.light_count;
            for (auto j : dynamic_range(samples))
            {
                Float u = (cast<float>(j) + .5f) / float(samples);
                Float v = radical_inverse(j);
                if (nl > 0u)
                {
                    UInt low=0u, high=nl-1u;
                    loop([&]{
                        if_(low>=high,[&]{break_();});
                        UInt mid=low+(high-low)/2u;
                        if_(u<_scene.light_cdf->read(mid),[&]{high=mid;}).else_([&]{low=mid+1u;});
                    });
                    UInt light=_scene.lights->read(low);
                    Float previous=0.f;
                    if_(low>0u,[&]{previous=_scene.light_cdf->read(low-1u);});
                    Float probability=max(_scene.light_cdf->read(low)-previous,1e-12f);
                    auto la = _scene.triangles->read(light * 5u).xyz();
                    auto e1 = _scene.triangles->read(light * 5u + 1u).xyz();
                    auto e2 = _scene.triangles->read(light * 5u + 2u).xyz();
                    auto le = _scene.triangles->read(light * 5u + 4u).xyz();
                    Float a = sqrt(v);
                    Float b = radical_inverse(j ^ 0x55555555u);
                    auto lp = la + e1 * (a * (1.f - b)) + e2 * (a * b);
                    auto delta = lp - p;
                    Float dist2 = dot(delta, delta), dist = sqrt(dist2);
                    auto l = delta / max(dist, 1e-12f);
                    auto cross_light = cross(e1, e2);
                    Float area = .5f * length(cross_light);
                    Float cos_s = max(dot(n, l), 0.f);
                    Float cos_l = abs(dot(cross_light / max(2.f * area, 1e-12f), -l));
                    if_((cos_s > 0.f) & (dot(gn,l)>0.f) & (cos_l > 1e-8f) & (dist > 2.f * eps) &
                        (area > 1e-12f), [&] {
                        Float pdf = dist2 * probability / (area * cos_l);
                        auto sd = lp - origin;
                        Float len = length(sd);
                        // Exact visibility remains bake-only.
                        auto hit = trace(_scene, origin, sd / max(len, 1e-12f), max(len - eps, 0.f));
                        if_(hit.second == INVALID, [&] {
                            incoming += le * (cos_s / (PI * max(pdf, 1e-30f)));
                        });
                    });
                }
            }
            // Cosine hemisphere quadrature at the 64² receiver resolution.
            // Actual geometry visibility is evaluated only during the bake.
            Float3 axis=make_float3(0.f,1.f,0.f);
            if_(abs(n.y)>.9f,[&]{axis=make_float3(1.f,0.f,0.f);});
            auto tx=normalize(cross(axis,n)), ty=cross(n,tx);
            Float sky=0.f;
            if_(environment>0.f,[&]{
                for(auto j:dynamic_range(samples)){
                    Float u=(cast<float>(j)+.5f)/float(samples), phi=2.f*PI*radical_inverse(j);
                    auto d=normalize(tx*(sqrt(u)*cos(phi))+ty*(sqrt(u)*sin(phi))+n*sqrt(1.f-u));
                    if_(dot(gn,d)>0.f,[&]{
                        auto hit=trace(_scene,origin,d,1e30f);
                        if_(hit.second==INVALID,[&]{sky+=1.f;});
                    });
                }
            });
            return safe_radiance((incoming+make_float3(environment*sky))/float(samples),make_float3(0.f));
        }

        // Morton order makes each face a contiguous implicit quadtree.
        static lcompute::UInt morton(lcompute::UInt x, lcompute::UInt y)
        {
            using namespace lcompute;
            UInt index = 0u;
            for (U bit = 0u; bit < probes::GI_DEPTH; ++bit)
                index |= ((x >> bit) & 1u) << (2u * bit) |
                    ((y >> bit) & 1u) << (2u * bit + 1u);
            return index;
        }

        static lcompute::UInt2 unmorton(lcompute::UInt index)
        {
            using namespace lcompute;
            UInt2 xy = make_uint2(0u);
            for (U bit = 0u; bit < probes::GI_DEPTH; ++bit)
            {
                xy.x |= ((index >> (2u * bit)) & 1u) << bit;
                xy.y |= ((index >> (2u * bit + 1u)) & 1u) << bit;
            }
            return xy;
        }

        static lcompute::UInt raw_index(lcompute::Float3 d)
        {
            using namespace lcompute;
            using namespace probes;
            auto [face, uv] = coordinates(d);
            auto pixel = clamp((uv * .5f + .5f) * float(SIDE),
                make_float2(0.f), make_float2(float(SIDE - 1u)));
            UInt2 xy = make_uint2(cast<U>(pixel.x), cast<U>(pixel.y));
            return face * SIDE * SIDE + xy.y * SIDE + xy.x;
        }

        static lcompute::Float3 raw_direction(lcompute::UInt i)
        {
            using namespace lcompute;
            using namespace probes;
            UInt pixel = i % (SIDE * SIDE);
            return direction(i / (SIDE * SIDE),
                (cast<float>(pixel % SIDE) + .5f) * 2.f / float(SIDE) - 1.f,
                (cast<float>(pixel / SIDE) + .5f) * 2.f / float(SIDE) - 1.f);
        }

        // Two or more blocked samples on the segment indicate that the
        // connection goes behind the first surface visible to the cube.
        // Missing depth is unknown, not an occluder. This is intentionally
        // approximate: a single first-hit cubemap cannot resolve hidden rooms.
        lcompute::Float cube_visibility(lcompute::UInt slot, lcompute::Float3 center,
            lcompute::Float3 p, lcompute::Float3 q, lcompute::Float radius, bool scratch)
        {
            using namespace lcompute;
            using namespace probes;
            Float blocked = 0.f;
            for (U j = 1u; j <= 3u; ++j)
            {
                auto d = p + (q - p) * (float(j) * .25f) - center;
                Float len = length(d);
                if_(len > 1e-5f, [&] {
                    UInt i = raw_index(d / len);
                    auto g = scratch ? _geometry_scratch->read(i) :
                        _geometry_atlas->read(slot * CAPTURE_TEXELS + i);
                    Float bias = max(.015f, g.w * .018f + min(radius, len * .1f) * .3f);
                    if_(g.w > 0.f, [&] { blocked += clamp((len-g.w-bias)/max(bias*2.f,.02f),0.f,1.f); });
                });
            }
            Float v=clamp(1.f-blocked*.5f,0.f,1.f);
            return v*v*(3.f-2.f*v);
        }

        // Geometry normals govern visibility and ray origins; interpolated
        // shading normals govern the BRDF. Both face the captured free space.
        lcompute::Float3 geometric_normal(lcompute::UInt id,lcompute::Float3 facing)
        {
            using namespace lcompute;
            Float3 gn=normalize(cross(_scene.triangles->read(id*5u+1u).xyz(),
                                      _scene.triangles->read(id*5u+2u).xyz()));
            if_(dot(gn,facing)<0.f,[&]{gn=-gn;});
            return gn;
        }
        lcompute::Float exact_connection(lcompute::Float3 p,lcompute::Float3 pn,
            lcompute::Float3 q,lcompute::Float3 qn)
        {
            using namespace lcompute;
            using namespace probes;
            Float result=0.f;
            Float eps=std::max(.0001f,_scene.extent*1e-5f);
            auto delta=q-p;
            Float len=length(delta);
            if_((len>eps*4.f)&(dot(pn,delta)>0.f)&(dot(qn,-delta)>0.f),[&]{
                auto a=p+pn*eps,b=q+qn*eps;
                auto d=b-a;
                Float distance=length(d);
                if_(distance>eps,[&]{
                    auto hit=trace(_scene,a,d/max(distance,1e-12f),max(distance-eps,0.f));
                    result=ite(hit.second==INVALID,1.f,0.f);
                });
            });
            return result;
        }
        static lcompute::UInt leaf_node(lcompute::UInt i)
        {
            using namespace probes;
            return i/(GI_SIDE*GI_SIDE)*GI_FACE_NODES+GI_LEAF_START+i%(GI_SIDE*GI_SIDE);
        }

        // A bounded solid-angle approximation of a disk of area A. The
        // geometric cosines are on the source AND receiver. No inverse-square
        // singularity and no emitted/sky radiance is counted a second time.
        lcompute::Float form_factor(lcompute::Float3 p, lcompute::Float3 n,
            lcompute::Float4 source, lcompute::Float4 shape)
        {
            using namespace lcompute;
            using namespace probes;
            auto delta = source.xyz() - p;
            Float d2 = dot(delta, delta);
            auto d = delta / sqrt(max(d2, 1e-12f));
            Float cr = max(dot(n, d), 0.f);
            Float cs = max(dot(shape.xyz(), -d), 0.f);
            // Rationalized expression avoids cancellation for distant cells.
            Float a=source.w/PI;
            Float root=sqrt(max(d2+a,1e-12f));
            Float omega=2.f*PI*a/max(root*(root+sqrt(max(d2,0.f))),1e-12f);
            return ite(d2 > 1e-8f, omega * cr * cs, 0.f);
        }

        // Test whether a source is already represented by a nearer-priority
        // capture. This rejects duplicate surfaces, not whole overlapping boxes.
        lcompute::Bool represented(lcompute::UInt slot, lcompute::Float3 center,
            lcompute::Float3 p, lcompute::Float3 n, lcompute::Float radius, bool scratch)
        {
            using namespace lcompute;
            using namespace probes;
            Bool found = false;
            auto delta = p - center;
            Float len = length(delta);
            if_(len > 1e-5f, [&] {
                UInt i = raw_index(delta / len);
                auto g = scratch ? _geometry_scratch->read(i) :
                    _geometry_atlas->read(slot * CAPTURE_TEXELS + i);
                // Small depth tolerance: do not classify a surface behind a
                // foreground wall as a duplicate merely because a node is large.
                Float tolerance = max(.015f, len * .025f + min(radius * .05f, .05f));
                found = (g.w > 0.f) & (abs(g.w - len) < tolerance) &
                    (dot(g.xyz(), n) > .75f);
            });
            return found;
        }

        // Traverse each quadrant independently so a bounded traversal does not
        // systematically discard the latter half of a face. Mixed-depth and
        // mixed-normal nodes are split, never used as fictitious area emitters.
        void gather_tree(lcompute::UInt source_slot, lcompute::Float3 center,
            lcompute::Float3 p, lcompute::Float3 n, lcompute::Float3 gn,U budget, bool scratch,
            lcompute::UInt receiver_slot, lcompute::UInt iteration, bool exchange, bool exact,
            lcompute::Float3 &energy, lcompute::Float &weights,lcompute::Float &potential)
        {
            using namespace lcompute;
            using namespace probes;
            for (auto face : dynamic_range(6u))
            {
                for (auto quadrant : dynamic_range(4u))
                {
                    UInt root = quadrant + 1u, node = root, visits = 0u;
                    loop([&] {
                        if_((node >= GI_FACE_NODES) | (visits >= budget), [&] { break_(); });
                        visits += 1u;
                        UInt local = face * GI_FACE_NODES + node;
                        UInt index = local;
                        if (!scratch) index = source_slot * GI_NODES + local;
                        auto src = scratch ? _gi_position->read(index) : _gi_atlas->read(index * 3u);
                        auto shape = scratch ? _gi_normal->read(index) : _gi_atlas->read(index * 3u + 1u);
                        Float3 rgb = make_float3(0.f);
                        if (scratch) rgb = _gi_field->read(index).xyz();
                        else if (exchange)
                            rgb = _gi_history_atlas->read((source_slot * 4u + iteration) * GI_NODES + local).xyz();
                        else rgb = _gi_atlas->read(index * 3u + 2u).xyz();
                        Float dist = length(src.xyz() - p);
                        Bool leaf = node >= GI_LEAF_START;
                        Bool split = !leaf & (src.w > 0.f) &
                            ((shape.w < 0.f) | (dist < abs(shape.w) * 4.f));
                        if (exchange)
                        {
                            // Cross-probe sources use finer cells for ownership
                            // checks so two adjacent rooms are not merged.
                            split = !leaf & (src.w > 0.f);
                        }
                        if_(split, [&] { node = node * 4u + 1u; }).else_([&] {
                            if_((src.w > 0.f) & (dot(rgb, make_float3(1.f)) > 1e-7f), [&] {
                                Float w = form_factor(p, n, src, shape);
                                if_(w > 1e-6f, [&] {
                                    if (exchange)
                                    {
                                        auto receiver_center = _metadata->read(receiver_slot * 3u).xyz();
                                        Bool duplicate = represented(receiver_slot, receiver_center,
                                            src.xyz(), shape.xyz(), abs(shape.w), true);
                                        for (auto other : dynamic_range(COUNT))
                                        {
                                            if_((other < source_slot) & (other != receiver_slot) &
                                                (_gi_valid->read(other) != 0u), [&] {
                                                auto c = _metadata->read(other * 3u).xyz();
                                                duplicate = duplicate | represented(other, c,
                                                    src.xyz(), shape.xyz(), abs(shape.w), false);
                                            });
                                        }
                                        if_(duplicate, [&] { w = 0.f; });
                                    }
                                    if_(w > 1e-6f, [&] {
                                        potential+=w;
                                        if(exact){
                                            auto sg=scratch?_gi_geometric->read(local).xyz():_gi_geometric_atlas->read(source_slot*GI_NODES+local).xyz();
                                            w*=exact_connection(p,gn,src.xyz(),sg);
                                        }else w *= cube_visibility(source_slot, center, p, src.xyz(), abs(shape.w), scratch);
                                        energy += rgb * w;
                                        weights += w;
                                    });
                                });
                            });
                            loop([&] {
                                if_(node == root, [&] { node = GI_FACE_NODES; break_(); });
                                if_((node & 3u) != 0u, [&] { node += 1u; break_(); });
                                node = (node - 1u) / 4u;
                            });
                        });
                    });
                }
            }
        }

        lcompute::Float3 gather(lcompute::UInt slot, lcompute::Float3 center,
            lcompute::Float3 p, lcompute::Float3 n, lcompute::Float3 gn,U budget, bool scratch)
        {
            using namespace lcompute;
            using namespace probes;
            Float3 energy = make_float3(0.f);
            Float weights = 0.f,potential=0.f;
            gather_tree(slot,center,p,n,gn,budget/4u,scratch,
                slot,UInt(0u),false,true,energy,weights,potential);
            return safe_radiance(energy / max(PI, weights), make_float3(0.f));
        }

        lcompute::Float3 exchange_gather(lcompute::UInt slot, lcompute::Float3 center,
            lcompute::Float3 p, lcompute::Float3 n,lcompute::Float3 gn, lcompute::UInt iteration,
            lcompute::UInt receiver,bool cached,lcompute::Float &rejected)
        {
            using namespace lcompute;
            using namespace probes;
            Float3 energy = make_float3(0.f);
            Float weights = 0.f,potential=0.f;
            if(cached){
                for(auto j:dynamic_range(GI_LEAVES)){
                    Float w=_transfer->read((slot*GI_LEAVES+receiver)*GI_LEAVES+j);
                    if_(w>0.f,[&]{energy+=_gi_field->read(leaf_node(j)).xyz()*w;weights+=w;});
                }
            }else gather_tree(slot,center,p,n,gn,85u,true,slot,iteration,false,true,energy,weights,potential);
            for (auto other : dynamic_range(COUNT))
            {
                if_((other != slot) & (_gi_valid->read(other) != 0u), [&] {
                    auto c = _metadata->read(other * 3u).xyz();
                    gather_tree(other,c,p,n,gn,85u,false,slot,iteration,true,true,energy,weights,potential);
                });
            }
            rejected=clamp(1.f-weights/max(potential,1e-6f),0.f,1.f);
            if_(potential<=1e-6f,[&]{rejected=0.f;});
            // One common energy bound for all captures, not one per cube.
            return safe_radiance(energy / max(PI, weights), make_float3(0.f));
        }

        void compile_transport()
        {
            using namespace lcompute;
            using namespace probes;
            _gi_leaves = _gpu.compile<1>([&](Float3 center) {
                UInt i = dispatch_id().x, face = i / (GI_SIDE * GI_SIDE);
                UInt m = i % (GI_SIDE * GI_SIDE);
                auto xy = unmorton(m);
                constexpr U step = SIDE / GI_SIDE;
                UInt2 start = xy * step;
                // Find a representative actual hit; the raw depth and IDs
                // remain available at full 256 resolution for visibility.
                UInt center_index = face * SIDE * SIDE + (start.y + step / 2u) * SIDE + start.x + step / 2u;
                Float4 ref = _geometry_scratch->read(center_index);
                Float3 refp = center + raw_direction(center_index) * ref.w;
                Bool center_valid = ref.w > 0.f;
                for (auto j : dynamic_range(step * step))
                {
                    UInt index = face * SIDE * SIDE + (start.y + j / step) * SIDE + start.x + j % step;
                    auto g = _geometry_scratch->read(index);
                    if_(!center_valid & (g.w > 0.f) & ((ref.w == 0.f) | (g.w < ref.w)), [&] {
                        ref = g; refp = center + raw_direction(index) * g.w;
                    });
                }
                Float area = 0.f, radius = 0.f;
                Float3 pos = make_float3(0.f), normal_sum = make_float3(0.f);
                Float3 anchor=refp, anchor_gn=make_float3(0.f);
                Float anchor_distance=1e30f;
                Float3 albedo = make_float3(0.f), radiance = make_float3(0.f);
                for (auto j : dynamic_range(step * step))
                {
                    UInt x = start.x + j % step, y = start.y + j / step;
                    UInt index = face * SIDE * SIDE + y * SIDE + x;
                    auto g = _geometry_scratch->read(index);
                    UInt id = _id_scratch->read(index);
                    if_((id != INVALID) & (g.w > 0.f) & (dot(ref.xyz(), g.xyz()) > .75f), [&] {
                        auto d = raw_direction(index);
                        auto p = center + d * g.w;
                        Float delta = length(p - refp);
                        Float limit = max(.025f, ref.w * .32f);
                        if_((delta <= limit) & (abs(dot(p - refp, ref.xyz())) < max(.02f, ref.w * .04f)), [&] {
                            Float u = (cast<float>(x) + .5f) * 2.f / float(SIDE) - 1.f;
                            Float v = (cast<float>(y) + .5f) * 2.f / float(SIDE) - 1.f;
                            Float q = 1.f + u*u + v*v;
                            Float omega = (4.f / float(SIDE * SIDE)) / (q * sqrt(q));
                            auto ge1=_scene.triangles->read(id*5u+1u).xyz();
                            auto ge2=_scene.triangles->read(id*5u+2u).xyz();
                            auto geometric=normalize(cross(ge1,ge2));
                            if_(dot(geometric,-d)<0.f,[&]{geometric=-geometric;});
                            Float a = g.w * g.w * omega / max(abs(dot(geometric, -d)), .2f);
                            if_(delta<anchor_distance,[&]{anchor_distance=delta;anchor=p;anchor_gn=geometric;});
                            auto c = clamp(base_color(_scene, id, p), make_float3(0.f), make_float3(.95f));
                            auto e = _scene.triangles->read(id * 5u + 4u).xyz();
                            auto direct = max(_radiance_scratch->read(index).xyz() - e, make_float3(0.f));
                            pos += p * a; normal_sum += g.xyz() * a;
                            albedo += c * a; radiance += direct * a;
                            area += a; radius = max(radius, delta);
                        });
                    });
                }
                UInt node = face * GI_FACE_NODES + GI_LEAF_START + m;
                Float inv = 1.f / max(area, 1e-12f);
                Float3 n = normal_sum / max(length(normal_sum), 1e-12f);
                // A real captured surface point is safer for a shadow ray than a
                // centroid which may lie inside curved or disconnected geometry.
                _gi_position->write(node, make_float4(anchor, area));
                _gi_geometric->write(node,make_float4(anchor_gn,0.f));
                _gi_normal->write(node, make_float4(n, radius + sqrt(area / PI)));
                _gi_albedo->write(node, make_float4(albedo * inv, 0.f));
                _gi_base->write(node, make_float4(radiance * inv, 0.f));
                _gi_field->write(node, make_float4(radiance * inv, 0.f));
            });

            _gi_parents = _gpu.compile<1>([&](UInt width) {
                UInt i = dispatch_id().x, face = i / (width * width);
                UInt local = (width * width - 1u) / 3u + i % (width * width);
                UInt node = face * GI_FACE_NODES + local;
                Float area = 0.f;
                Float3 pos = make_float3(0.f), norm = make_float3(0.f);
                for (U j = 0u; j < 4u; ++j)
                {
                    UInt child = face * GI_FACE_NODES + local * 4u + 1u + j;
                    auto p = _gi_position->read(child);
                    pos += p.xyz() * p.w; norm += _gi_normal->read(child).xyz() * p.w;
                    area += p.w;
                }
                pos /= max(area, 1e-12f);
                norm /= max(length(norm), 1e-12f);
                Float radius = 0.f;
                Bool coherent = true;
                for (U j = 0u; j < 4u; ++j)
                {
                    UInt child = face * GI_FACE_NODES + local * 4u + 1u + j;
                    auto p = _gi_position->read(child);
                    auto n = _gi_normal->read(child);
                    if_(p.w > 0.f, [&] {
                        auto delta = p.xyz() - pos;
                        radius = max(radius, length(delta) + abs(n.w));
                        coherent = coherent & (n.w >= 0.f) & (dot(norm, n.xyz()) > .85f) &
                            (abs(dot(norm, delta)) < max(.02f, abs(n.w) * .3f));
                    });
                }
                // Coherent far regions keep a genuine child hit for exact
                // visibility instead of casting a ray to an empty centroid.
                Float3 anchor=pos, gn=make_float3(0.f);
                Float best=0.f;
                for(U j=0u;j<4u;++j){
                    UInt child=face*GI_FACE_NODES+local*4u+1u+j;
                    auto p=_gi_position->read(child);
                    if_(p.w>best,[&]{best=p.w;anchor=p.xyz();gn=_gi_geometric->read(child).xyz();});
                }
                radius+=length(anchor-pos);
                _gi_position->write(node,make_float4(anchor,area));
                _gi_normal->write(node,make_float4(norm,ite(coherent,radius,-max(radius,.001f))));
                _gi_geometric->write(node,make_float4(gn,0.f));
            });

            _gi_reduce = _gpu.compile<1>([&](UInt width) {
                UInt i = dispatch_id().x, face = i / (width * width);
                UInt local = (width * width - 1u) / 3u + i % (width * width);
                Float3 rgb = make_float3(0.f);
                Float area = 0.f;
                for (U j = 0u; j < 4u; ++j)
                {
                    UInt child = face * GI_FACE_NODES + local * 4u + 1u + j;
                    Float a = _gi_position->read(child).w;
                    rgb += _gi_field->read(child).xyz() * a; area += a;
                }
                _gi_field->write(face * GI_FACE_NODES + local, make_float4(rgb / max(area, 1e-12f), 0.f));
            });

            _build_transfer=_gpu.compile<1>([&](UInt start,UInt slot){
                UInt pair=start+dispatch_id().x,i=pair/GI_LEAVES,j=pair%GI_LEAVES;
                UInt a=leaf_node(i),b=leaf_node(j);
                auto p=_gi_position->read(a),q=_gi_position->read(b);
                Float w=0.f;
                if_((i!=j)&(p.w>0.f)&(q.w>0.f),[&]{
                    w=form_factor(p.xyz(),_gi_normal->read(a).xyz(),q,_gi_normal->read(b));
                    if_(w>1e-7f,[&]{w*=exact_connection(p.xyz(),_gi_geometric->read(a).xyz(),q.xyz(),_gi_geometric->read(b).xyz());});
                });
                _transfer->write(slot*GI_LEAVES*GI_LEAVES+pair,w);
            });
            _publish_geometric=_gpu.compile<1>([&](UInt slot){
                UInt i=dispatch_id().x;
                _gi_geometric_atlas->write(slot*GI_NODES+i,_gi_geometric->read(i));
            });
            _gi_store_history = _gpu.compile<1>([&](UInt iteration) {
                UInt i = dispatch_id().x;
                _gi_history->write(iteration * GI_NODES + i, _gi_field->read(i));
            });
            _gi_bounce = _gpu.compile<1>([&](UInt start, UInt slot, UInt iteration) {
                UInt i = start + dispatch_id().x;
                UInt node = i / (GI_SIDE * GI_SIDE) * GI_FACE_NODES + GI_LEAF_START + i % (GI_SIDE * GI_SIDE);
                auto p = _gi_position->read(node);
                auto n = _gi_normal->read(node).xyz();
                Float3 incoming = make_float3(0.f);
                if_(p.w > 0.f, [&] {
                    auto center = _metadata->read(slot * 3u).xyz();
                    Float rejected=0.f;
                    incoming = exchange_gather(slot,center,p.xyz(),n,_gi_geometric->read(node).xyz(),iteration,i,true,rejected);
                });
                Float3 value = _gi_base->read(node).xyz() + _gi_albedo->read(node).xyz() * incoming;
                _gi_indirect->write(node, make_float4(incoming, 0.f));
                _gi_next->write(node, make_float4(safe_radiance(value, make_float3(0.f)), 0.f));
            });
            _gi_copy = _gpu.compile<1>([&](UInt unused) {
                UInt i = dispatch_id().x;
                UInt node = i / (GI_SIDE * GI_SIDE) * GI_FACE_NODES + GI_LEAF_START + i % (GI_SIDE * GI_SIDE);
                _gi_field->write(node, _gi_next->read(node));
            });
            // A second cube mip chain contains only surface-reflected energy.
            // It is intentionally not the GGX mirror chain or the sky color.
            _gi_cone_base = _gpu.compile<1>([&] {
                UInt i = dispatch_id().x, face = i / (GI_SIDE * GI_SIDE);
                UInt pixel = i % (GI_SIDE * GI_SIDE);
                UInt node = face * GI_FACE_NODES + GI_LEAF_START + morton(pixel % GI_SIDE, pixel / GI_SIDE);
                _gi_cones->write(i, _gi_field->read(node));
            });
            _gi_cone_mip = _gpu.compile<1>([&](UInt width) {
                UInt i = dispatch_id().x, face = i / (width * width), pixel = i % (width * width);
                UInt previous = width * 2u;
                UInt x = (pixel % width) * 2u, y = (pixel / width) * 2u;
                Float4 sum = make_float4(0.f);
                Float weight = 0.f;
                for (U j = 0u; j < 4u; ++j)
                {
                    UInt sx = x + (j & 1u), sy = y + (j >> 1u);
                    Float u = (cast<float>(sx) + .5f) * 2.f / cast<float>(previous) - 1.f;
                    Float v = (cast<float>(sy) + .5f) * 2.f / cast<float>(previous) - 1.f;
                    Float q = 1.f + u*u + v*v, w = 1.f / (q * sqrt(q));
                    sum += _gi_cones->read(offset(UInt(GI_SIDE), previous) +
                        face * previous * previous + sy * previous + sx) * w;
                    weight += w;
                }
                _gi_cones->write(offset(UInt(GI_SIDE), width) + i, sum / max(weight, 1e-12f));
            });
            _gi_publish = _gpu.compile<1>([&](UInt slot) {
                UInt i = dispatch_id().x;
                UInt target = (slot * GI_NODES + i) * 3u;
                _gi_atlas->write(target, _gi_position->read(i));
                _gi_atlas->write(target + 1u, _gi_normal->read(i));
                _gi_atlas->write(target + 2u, _gi_field->read(i));
            });
            _gi_publish_cones = _gpu.compile<1>([&](UInt slot) {
                UInt i = dispatch_id().x;
                _gi_cone_atlas->write(slot * GI_MIPS + i, _gi_cones->read(i));
            });
            _gi_publish_history = _gpu.compile<1>([&](UInt slot) {
                UInt i = dispatch_id().x;
                _gi_history_atlas->write(slot * 4u * GI_NODES + i, _gi_history->read(i));
            });
            _restore_capture = _gpu.compile<1>([&](UInt slot) {
                UInt i = dispatch_id().x, base = slot * CAPTURE_TEXELS + i;
                _geometry_scratch->write(i, _geometry_atlas->read(base));
                _id_scratch->write(i, _id_atlas->read(base));
                _radiance_scratch->write(i, _radiance_atlas->read(base));
                if_(i<RECEIVERS,[&]{
                    _receiver_indices->write(i,_receiver_indices_atlas->read(slot*RECEIVERS+i));
                    _direct_samples->write(i,_direct_receiver->read(slot*RECEIVERS+i));
                });
            });
            _receiver_gather = _gpu.compile<1>([&](UInt start, Float3 center, UInt slot, UInt iteration) {
                UInt i=start+dispatch_id().x, raw=_receiver_indices->read(i);
                auto g=_geometry_scratch->read(raw);
                UInt face=i/(RECEIVER_SIDE*RECEIVER_SIDE),pixel=i%(RECEIVER_SIDE*RECEIVER_SIDE);
                UInt x=pixel%RECEIVER_SIDE,y=pixel/RECEIVER_SIDE;
                UInt anchor=face*RECEIVER_SIDE*RECEIVER_SIDE+(y&~1u)*RECEIVER_SIDE+(x&~1u);
                UInt ar=_receiver_indices->read(anchor);
                auto ag=_geometry_scratch->read(ar);
                Bool coherent=(ag.w>0.f)&(g.w>0.f);
                auto ap=center+raw_direction(ar)*ag.w;
                // Use a 32² effective sampling density only on flat, nearby
                // compatible blocks. Complex cells retain all 64² receivers.
                for(U k=0;k<4u;++k){
                    UInt j=anchor+(k>>1u)*RECEIVER_SIDE+(k&1u);
                    UInt r=_receiver_indices->read(j);
                    auto h=_geometry_scratch->read(r);
                    auto diff=center+raw_direction(r)*h.w-ap;
                    coherent=coherent&(h.w>0.f)&(dot(h.xyz(),ag.xyz())>.995f)&
                        (abs(dot(diff,ag.xyz()))<max(.005f,ag.w*.001f))&
                        (length(diff)<max(.08f,ag.w*.06f));
                }
                UInt chosen=ite(coherent,anchor,i);
                _receiver_alias->write(i,chosen);
                Float3 rgb=make_float3(0.f);
                Float rejected=0.f;
                if_((chosen==i)&(g.w>0.f),[&]{
                    auto p=center+raw_direction(raw)*g.w;
                    UInt id=_id_scratch->read(raw);
                    if_(id!=INVALID,[&]{rgb=exchange_gather(slot,center,p,g.xyz(),geometric_normal(id,g.xyz()),iteration,UInt(0u),false,rejected);});
                });
                _receiver_samples->write(i,make_float4(rgb,rejected));
            });
            // Bilateral filtering stays inside each face and rejects depth
            // and normal discontinuities. Aliased planar cells read anchors.
            auto filter=[&](bool indirect){
                return _gpu.compile<1>([&,indirect](UInt unused){
                    UInt i=dispatch_id().x,raw=_receiver_indices->read(i);
                    auto g=_geometry_scratch->read(raw);
                    UInt pixel=i%(RECEIVER_SIDE*RECEIVER_SIDE),face=i/(RECEIVER_SIDE*RECEIVER_SIDE);
                    Int x=cast<int>(pixel%RECEIVER_SIDE),y=cast<int>(pixel/RECEIVER_SIDE);
                    auto p=raw_direction(raw)*g.w;
                    Float4 sum=make_float4(0.f);Float weights=0.f;
                    if_(g.w>0.f,[&]{
                        for(U k=0;k<9u;++k){
                            Int sx=clamp(x+int(k%3u)-1,0,int(RECEIVER_SIDE-1u));
                            Int sy=clamp(y+int(k/3u)-1,0,int(RECEIVER_SIDE-1u));
                            UInt j=face*RECEIVER_SIDE*RECEIVER_SIDE+cast<U>(sy)*RECEIVER_SIDE+cast<U>(sx);
                            UInt r=_receiver_indices->read(j);auto h=_geometry_scratch->read(r);
                            auto delta=raw_direction(r)*h.w-p;
                            Float radius=max(.025f,g.w*3.f/float(RECEIVER_SIDE));
                            Float w=clamp((dot(g.xyz(),h.xyz())-.8f)*5.f,0.f,1.f)*
                                clamp(1.f-abs(dot(delta,g.xyz()))/max(.01f,radius*.15f),0.f,1.f)*
                                clamp(1.f-length(delta)/(radius*2.f),0.f,1.f);
                            if_(h.w>0.f,[&]{
                                Float4 v=indirect?_receiver_samples->read(_receiver_alias->read(j)):_direct_samples->read(j);
                                sum+=v*w;weights+=w;
                            });
                        }
                    });
                    auto v=sum/max(weights,1e-6f);
                    if(indirect)_receiver_filtered->write(i,v);else _direct_filtered->write(i,v);
                });
            };
            _smooth_receivers=filter(true);_smooth_direct=filter(false);
            _commit_receivers=_gpu.compile<1>([&](UInt unused){UInt i=dispatch_id().x;_receiver_samples->write(i,_receiver_filtered->read(i));});
            _commit_direct=_gpu.compile<1>([&](UInt unused){UInt i=dispatch_id().x;_direct_samples->write(i,_direct_filtered->read(i));});
            // Cosine convolution of the reflected cube field. Separate sky
            // irradiance from surface-reflected radiance (no double counting).
            _build_diffuse=_gpu.compile<1>([&]{
                UInt i=dispatch_id().x,face=i/(GI_SIDE*GI_SIDE),pixel=i%(GI_SIDE*GI_SIDE);
                auto n=direction(face,(cast<float>(pixel%GI_SIDE)+.5f)*2.f/float(GI_SIDE)-1.f,
                    (cast<float>(pixel/GI_SIDE)+.5f)*2.f/float(GI_SIDE)-1.f);
                Float3 sum=make_float3(0.f);Float weight=0.f;
                for(auto j:dynamic_range(GI_LEAVES)){
                    UInt f=j/(GI_SIDE*GI_SIDE),q=j%(GI_SIDE*GI_SIDE);
                    Float u=(cast<float>(q%GI_SIDE)+.5f)*2.f/float(GI_SIDE)-1.f;
                    Float v=(cast<float>(q/GI_SIDE)+.5f)*2.f/float(GI_SIDE)-1.f;
                    auto d=direction(f,u,v);Float t=1.f+u*u+v*v;
                    Float w=max(dot(n,d),0.f)/(t*sqrt(t));
                    sum+=_gi_cones->read(j).xyz()*w;weight+=w;
                }
                _diffuse_scratch->write(i,make_float4(sum/max(weight,1e-6f),0.f));
            });
            _publish_diffuse=_gpu.compile<1>([&](UInt slot){UInt i=dispatch_id().x;_diffuse_atlas->write(slot*GI_LEAVES+i,_diffuse_scratch->read(i));});
            _build_sky=_gpu.compile<1>([&](UInt slot){
                UInt i=dispatch_id().x,face=i/(GI_SIDE*GI_SIDE),pixel=i%(GI_SIDE*GI_SIDE);
                auto n=direction(face,(cast<float>(pixel%GI_SIDE)+.5f)*2.f/float(GI_SIDE)-1.f,
                    (cast<float>(pixel/GI_SIDE)+.5f)*2.f/float(GI_SIDE)-1.f);
                Float sum=0.f,weight=0.f;
                for(auto j:dynamic_range(GI_LEAVES)){
                    UInt f=j/(GI_SIDE*GI_SIDE),q=j%(GI_SIDE*GI_SIDE);
                    Float u=(cast<float>(q%GI_SIDE)+.5f)*2.f/float(GI_SIDE)-1.f;
                    Float v=(cast<float>(q/GI_SIDE)+.5f)*2.f/float(GI_SIDE)-1.f;
                    auto d=direction(f,u,v);Float t=1.f+u*u+v*v;
                    Float w=max(dot(n,d),0.f)/(t*sqrt(t));
                    if_(_geometry_scratch->read(raw_index(d)).w<=0.f,[&]{sum+=w;});
                    weight+=w;
                }
                _sky_atlas->write(slot*GI_LEAVES+i,make_float4(make_float3(sum/max(weight,1e-6f)),0.f));
            });
            _gi_publish_receivers = _gpu.compile<1>([&](UInt slot) {
                UInt i=dispatch_id().x;
                _gi_receiver->write(slot*RECEIVERS+i,_receiver_samples->read(i));
            });
            _lit_source = _gpu.compile<1>([&](UInt start, Float3 center) {
                UInt i = start+dispatch_id().x;
                UInt id = _id_scratch->read(i);
                Float3 rgb = _radiance_scratch->read(i).xyz();
                if_(id != INVALID, [&] {
                    auto g=_geometry_scratch->read(i);
                    auto p=center+raw_direction(i)*g.w;
                    auto [incoming,confidence]=receiver_filter(UInt(0u),center,p,g.xyz(),true,true);
                    rgb+=base_color(_scene,id,p)*incoming*confidence;
                });
                auto value = make_float4(safe_radiance(rgb, make_float3(0.f)), 1.f);
                _source->write(i, value); _scratch->write(i, value);
            });
            _lit_publish = _gpu.compile<1>([&](UInt slot) {
                UInt i = dispatch_id().x;
                _lit_atlas->write(slot * TEXELS + i, _scratch->read(i));
            });
            _gi_mark = _gpu.compile<1>([&](UInt slot) {
                _gi_valid->write(slot, 1u);
                _lit_valid->write(slot,0u);
            });
        }

        lcompute::UInt assigned_slot(lcompute::UInt id)
        {
            using namespace lcompute;
            using namespace probes;
            UInt mesh = min(cast<U>(_scene.triangles->read(id * 5u).w), std::max(_scene.mesh_count, 1u) - 1u);
            return min(_mesh_probes->read(mesh), COUNT - 1u);
        }

        // Keep the manual assignment for reflections. For diffuse lighting,
        // another ready capture may supply a receiver hidden from that probe.
        lcompute::UInt receiver_slot(lcompute::UInt assigned, lcompute::Float3 p,
            lcompute::Float3 n, bool require_gi)
        {
            using namespace lcompute;
            using namespace probes;
            UInt chosen = assigned;
            Bool found = false;
            const auto &valid = require_gi ? _gi_valid : _light_valid;
            if_(valid->read(assigned) != 0u, [&] {
                auto center = _metadata->read(assigned * 3u).xyz();
                found = represented(assigned, center, p, n, Float(0.f), false);
            });
            for (auto k : dynamic_range(COUNT))
            {
                if_(!found & (k != assigned) & (valid->read(k) != 0u), [&] {
                    auto center = _metadata->read(k * 3u).xyz();
                    if_(represented(k, center, p, n, Float(0.f), false), [&] {
                        chosen = k; found = true;
                    });
                });
            }
            if_(!found,[&]{
                // Prefer any valid capture to an uninitialized assigned slot.
                for(auto k:dynamic_range(COUNT)){
                    if_((valid->read(chosen)==0u)&(valid->read(k)!=0u),[&]{chosen=k;});
                }
            });
            return chosen;
        }

        // Fixed-cost approximation for uncaptured receivers. Test five
        // cosine-weighted directions against the radial first-hit depth.
        // No BVH traversal, and no constant ambient added to closed rooms.
        lcompute::Float sky_visibility(lcompute::UInt slot, lcompute::Float3 center,
            lcompute::Float3 p, lcompute::Float3 n, bool scratch)
        {
            using namespace lcompute;
            using namespace probes;
            Float3 axis = make_float3(0.f, 1.f, 0.f);
            if_(abs(n.y) > .9f, [&] { axis = make_float3(1.f, 0.f, 0.f); });
            auto x = normalize(cross(axis, n)), y = cross(n, x);
            Float visible = 0.f;
            for (U j = 0u; j < 9u; ++j)
            {
                Float3 d = n;
                if (j != 0u)
                {
                    float a = float(j - 1u) * PI * .25f;
                    d = normalize(n * .57735027f +
                        (x * std::cos(a) + y * std::sin(a)) * .81649658f);
                }
                // Follow the receiver ray to the outer scene bounds.
                Float far_t = 1e30f;
                for (U a = 0u; a < 3u; ++a)
                {
                    if_(abs(d[a]) > 1e-6f, [&] {
                        Float boundary = ite(d[a] > 0.f, _scene.scene_max[a], _scene.scene_min[a]);
                        Float t = (boundary - p[a]) / d[a];
                        if_(t >= 0.f, [&] { far_t = min(far_t, t); });
                    });
                }
                auto q = p + d * (min(far_t, std::max(_scene.extent, 1.f) * 2.f) + .05f);
                auto delta = q - center;
                Float len = length(delta);
                if_(len > 1e-5f, [&] {
                    UInt index = raw_index(delta / len);
                    auto g = scratch ? _geometry_scratch->read(index) :
                        _geometry_atlas->read(slot * CAPTURE_TEXELS + index);
                    if_(g.w <= 0.f, [&] {
                        Float w = cube_visibility(slot, center, p, q, 0.f, scratch);
                        visible += w * (j == 0u ? .2f : .1f);
                    });
                });
            }
            return clamp(visible, 0.f, 1.f);
        }

        // Continuous bilateral reconstruction in cube coordinates. Use the
        // actual representative hit, not the angular cell centre. The confidence
        // is the sum of geometric and bilinear weights, so fallback blends out.
        std::pair<lcompute::Float3,lcompute::Float> receiver_filter(lcompute::UInt slot,
            lcompute::Float3 center,lcompute::Float3 p,lcompute::Float3 n,bool indirect,bool scratch,bool rejection=false)
        {
            using namespace lcompute;
            using namespace probes;
            Float3 sum=make_float3(0.f);
            Float weights=0.f;
            auto delta=p-center;
            Float len=length(delta);
            if_(len>1e-5f,[&]{
                auto [face,uv]=coordinates(delta/len);
                auto pixel=(uv*.5f+.5f)*float(RECEIVER_SIDE)-.5f;
                auto cell=floor(pixel), frac=pixel-cell;
                for(U k=0;k<4u;++k){
                    Int x=cast<int>(cell.x)+int(k&1u),y=cast<int>(cell.y)+int(k>>1u);
                    auto d=direction(face,(cast<float>(x)+.5f)*2.f/float(RECEIVER_SIDE)-1.f,
                        (cast<float>(y)+.5f)*2.f/float(RECEIVER_SIDE)-1.f);
                    auto [f,q]=coordinates(d);
                    UInt sx=cast<U>(clamp(floor((q.x*.5f+.5f)*float(RECEIVER_SIDE)),0.f,float(RECEIVER_SIDE-1u)));
                    UInt sy=cast<U>(clamp(floor((q.y*.5f+.5f)*float(RECEIVER_SIDE)),0.f,float(RECEIVER_SIDE-1u)));
                    UInt i=f*RECEIVER_SIDE*RECEIVER_SIDE+sy*RECEIVER_SIDE+sx;
                    UInt raw=scratch?_receiver_indices->read(i):_receiver_indices_atlas->read(slot*RECEIVERS+i);
                    auto g=scratch?_geometry_scratch->read(raw):_geometry_atlas->read(slot*CAPTURE_TEXELS+raw);
                    if_(g.w>0.f,[&]{
                        auto q=center+raw_direction(raw)*g.w;
                        auto diff=p-q;
                        Float radius=max(.025f,len*3.f/float(RECEIVER_SIDE));
                        UInt id=scratch?_id_scratch->read(raw):_id_atlas->read(slot*CAPTURE_TEXELS+raw);
                        Float3 plane_n=g.xyz();
                        if_(id!=INVALID,[&]{plane_n=geometric_normal(id,g.xyz());});
                        Float plane=abs(dot(diff,plane_n));
                        Float nw=clamp((dot(g.xyz(),n)-.55f)/.4f,0.f,1.f);
                        Float pw=clamp(1.f-plane/max(.015f,radius*.32f),0.f,1.f);
                        Float dw=clamp(1.f-length(diff)/(radius*3.f),0.f,1.f);
                        Float w=(k&1u?frac.x:1.f-frac.x)*(k&2u?frac.y:1.f-frac.y)*
                            nw*nw*pw*pw*dw;
                        Float3 rgb=make_float3(0.f);
                        if(indirect){
                            auto v=scratch?_receiver_samples->read(i):_gi_receiver->read(slot*RECEIVERS+i);
                            if(rejection)rgb=make_float3(v.w);else rgb=v.xyz();
                        }
                        else rgb=scratch?_direct_samples->read(i).xyz():_direct_receiver->read(slot*RECEIVERS+i).xyz();
                        sum+=rgb*w;weights+=w;
                    });
                }
            });
            Float confidence=clamp(weights*3.f,0.f,1.f);
            confidence=confidence*confidence*(3.f-2.f*confidence);
            return {sum/max(weights,1e-6f),confidence};
        }

        // The assigned capture gets first priority. Neighboring captures fill
        // only its missing confidence, so adding a probe does not replace an
        // already well-reconstructed surface with a different estimator.
        std::pair<lcompute::Float3,lcompute::Float> blend_coverage(lcompute::UInt slot,
            lcompute::Float3 p,lcompute::Float3 n,bool indirect,bool rejection=false)
        {
            using namespace lcompute;
            using namespace probes;
            const auto &valid=indirect?_gi_valid:_light_valid;
            Float3 sum=make_float3(0.f);
            Float remaining=1.f;
            if_(valid->read(slot)!=0u,[&]{
                auto center=_metadata->read(slot*3u).xyz();
                auto [rgb,confidence]=receiver_filter(slot,center,p,n,indirect,false,rejection);
                sum=rgb*confidence;
                remaining=1.f-confidence;
            });
            for(auto k:dynamic_range(COUNT)){
                if_((remaining>.001f)&(k!=slot)&(valid->read(k)!=0u),[&]{
                    auto center=_metadata->read(k*3u).xyz();
                    auto [rgb,confidence]=receiver_filter(k,center,p,n,indirect,false,rejection);
                    Float weight=remaining*confidence;
                    sum+=rgb*weight;
                    remaining-=weight;
                });
            }
            return {sum,clamp(remaining,0.f,1.f)};
        }

        // Spatially blend the low-frequency, baked irradiance of the
        // stationary probes. Unlike parallax cones this is a continuous
        // normal-dependent approximation; it is not exact local visibility.
        lcompute::Float3 fallback_irradiance(lcompute::Float3 p,lcompute::Float3 n,bool indirect)
        {
            using namespace lcompute;
            using namespace probes;
            const auto &valid=indirect?_gi_valid:_light_valid;
            const auto &atlas=indirect?_diffuse_atlas:_sky_atlas;
            Float3 sum=make_float3(0.f);
            Float weights=0.f;
            for(auto k:dynamic_range(COUNT)){
                if_(valid->read(k)!=0u,[&]{
                    auto delta=p-_metadata->read(k*3u).xyz();
                    Float floor_radius=std::max(.1f,_scene.extent*.035f);
                    Float w=1.f/max(dot(delta,delta),floor_radius*floor_radius);
                    // Inverse fourth-power distance keeps the nearest room
                    // dominant while allowing continuous overlap transitions.
                    w*=w;
                    sum+=sample(atlas,k*GI_LEAVES,UInt(GI_SIDE),UInt(GI_SIDE),n).xyz()*w;
                    weights+=w;
                });
            }
            return sum/max(weights,1e-20f);
        }

        lcompute::Float3 direct_lookup(lcompute::UInt slot, lcompute::UInt id,
            lcompute::Float3 p, lcompute::Float3 n, lcompute::Float environment)
        {
            using namespace lcompute;
            auto emission=_scene.triangles->read(id*5u+4u).xyz();
            Float3 result=emission;
            auto [incident,missing]=blend_coverage(slot,p,n,false);
            if_(missing>.001f,[&]{
                incident+=fallback_irradiance(p,n,false)*environment*missing;
            });
            result+=base_color(_scene,id,p)*incident;
            return result;
        }

        lcompute::Float3 cones(lcompute::UInt slot, lcompute::Float3 p, lcompute::Float3 n,
            lcompute::Bool corrected)
        {
            using namespace lcompute;
            using namespace probes;
            Float3 axis = make_float3(0.f, 1.f, 0.f);
            if_(abs(n.y) > .9f, [&] { axis = make_float3(1.f, 0.f, 0.f); });
            auto x = normalize(cross(axis, n)), y = cross(n, x);
            Float3 rgb = make_float3(0.f);
            auto center = _metadata->read(slot * 3u).xyz();
            for (U j = 0u; j < 5u; ++j)
            {
                Float3 d = n;
                if (j != 0u)
                {
                    float a = float(j - 1u) * PI * .5f;
                    d = normalize(n * .57735027f + (x * std::cos(a) + y * std::sin(a)) * .81649658f);
                }
                auto v = corrected_direction(slot, p, d, corrected);
                UInt i = raw_index(v);
                auto g = _geometry_atlas->read(slot * CAPTURE_TEXELS + i);
                Float visible = 0.f;
                if_(g.w > 0.f, [&] {
                    auto q = center + raw_direction(i) * g.w;
                    auto delta = q - p;
                    Float dist = length(delta);
                    if_(dist > 1e-4f,[&]{
                        Float cr=clamp(dot(n,delta/dist)*4.f,0.f,1.f);
                        Float cs=clamp(dot(g.xyz(),-delta/dist)*4.f,0.f,1.f);
                        visible=cr*cs*cube_visibility(slot,center,p,q,0.f,false);
                    });
                });
                rgb += sample(_gi_cone_atlas, slot * GI_MIPS, UInt(GI_SIDE), UInt(4u), v).xyz() *
                    (j == 0u ? .33333333f : .16666667f) * visible;
            }
            return rgb;
        }

        lcompute::Float3 cached_indirect(lcompute::UInt slot,lcompute::Float3 p,lcompute::Float3 n,
            lcompute::Bool corrected)
        {
            using namespace lcompute;
            auto [rgb,missing]=blend_coverage(slot,p,n,true);
            if_(missing>.001f,[&]{
                rgb+=fallback_irradiance(p,n,true)*missing;
            });
            return rgb;
        }

        lcompute::Float3 gi_shade(lcompute::UInt id, lcompute::Float3 p, lcompute::Float3 n,
            lcompute::Float3 d, lcompute::Float environment, lcompute::Float intensity,
            lcompute::Float rough, lcompute::Float mirror, lcompute::UInt mode, lcompute::Bool corrected,
            bool diagnostic)
        {
            using namespace lcompute;
            using namespace probes;
            UInt assigned = assigned_slot(id);
            UInt slot = receiver_slot(assigned, p, n, true);
            auto color = base_color(_scene, id, p);
            Float3 indirect = make_float3(0.f), reflected = make_float3(0.f);
            Float3 direct = make_float3(0.f);
            if_(mode == 8u, [&] {
                direct = direct_lookup(assigned, id, p, n, environment);
            });
            if_((_gi_valid->read(slot) != 0u)&(mode<=12u), [&] {
                if_(mode == 9u, [&] { indirect = cones(slot, p, n, corrected); }).else_([&] {
                    if (diagnostic)
                    {
                        if_(mode == 10u, [&] {
                            indirect = gather(slot,_metadata->read(slot*3u).xyz(),p,n,geometric_normal(id,n),340u,false);
                        }).else_([&] { indirect = cached_indirect(assigned, p, n, corrected); });
                    }
                    else indirect = cached_indirect(assigned, p, n, corrected);
                });
            });
            // Specular reflection still obeys the explicit mesh assignment.
            if_((_lit_valid->read(assigned) != 0u) & (mode == 8u) & (mirror > 0.f), [&] {
                    auto r = normalize(d - 2.f * dot(d, n) * n);
                    reflected = lookup(assigned, p, r, rough, corrected, true);
            });
            auto diffuse = color * indirect * intensity;
            // Keep the diagnostic reflectivity override, but no unlit palette
            // radiance is admitted to the physically lit composite.
            Float3 result = diffuse;
            if_(mode == 8u, [&] {
                auto emission = _scene.triangles->read(id * 5u + 4u).xyz();
                Float weight = ite(_lit_valid->read(assigned) != 0u, mirror, 0.f);
                result = emission + (max(direct - emission, make_float3(0.f)) + diffuse) *
                    (1.f - weight) + reflected * weight;
            });
            if_(mode==13u,[&]{
                auto [unused,missing]=blend_coverage(assigned,p,n,true);
                result=make_float3(missing,1.f-missing,0.f);
            });
            if_(mode==14u,[&]{
                auto [value,missing]=blend_coverage(assigned,p,n,true,true);
                Float rejected=clamp(value.x/max(1.f-missing,1e-6f),0.f,1.f);
                result=make_float3(rejected*(1.f-missing)+missing,(1.f-rejected)*(1.f-missing),missing);
            });
            return safe_radiance(result, make_float3(0.f));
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
                Float3 rgb = make_float3(environment);
                Float4 geometry = make_float4(0.f);
                if_(id != INVALID, [&] {
                    auto p = center + t * d;
                    rgb = geometry_color(id, p, materials);
                    geometry = make_float4(normal(_scene, id, d, p), t);
                });
                UInt index = face * SIDE * SIDE + i;
                _scratch->write(index, make_float4(rgb, 1.f));
                _source->write(index, make_float4(rgb, 1.f));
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
                if_(((mode >= 3u) & (mode <= 6u)) | (mode == 11u), [&] {
                    // Show the actual stored cube, including the selected GGX mip.
                    rgb = make_float3(.03f);
                    if_(_metadata->read(selected * 3u).w > .5f, [&] {
                        Float2 cell = uv * make_float2(3.f, 2.f);
                        UInt face = min(cast<U>(cell.x), 2u) + 3u * min(cast<U>(cell.y), 1u);
                        Float2 q = (cell - floor(cell)) * 2.f - 1.f;
                        auto d = direction(face, q.x, q.y);
                        Float mip = clamp(roughness, 0.f, 1.f) * float(LEVELS - 1u);
                        UInt a = cast<U>(floor(mip)), b = min(a + 1u, LEVELS - 1u);
                        auto c0 = sample(_atlas, selected * TEXELS, UInt(SIDE), SIDE >> a, d).xyz();
                        auto c1 = sample(_atlas, selected * TEXELS, UInt(SIDE), SIDE >> b, d).xyz();
                        rgb = c0 + (c1 - c0) * (mip - cast<float>(a));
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
                            if_(mode == 11u, [&] {
                                rgb = make_float3(0.f);
                                if_(_gi_valid->read(selected) != 0u, [&] {
                                    rgb = sample(_gi_cone_atlas, selected * GI_MIPS, UInt(GI_SIDE), UInt(GI_SIDE), d).xyz();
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
                            rgb = direct_lookup(assigned_slot(id), id, p, n, light_environment);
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

        void begin(U slot, F3 p, F3 lo, F3 hi, const Frame &frame)
        {
            _active = slot;
            _pending = {p, lo, hi, false};
            _face = 0u; _source_level = 1u; _level = 1u; _offset = 0u; _light_offset = 0u;
            _receiver_offset=0u; _direct_reconstructed=false;
            _transfer_offset=0u;_receiver_filter_step=0u;_direct_smoothed=false;
            if(_transfer_origin[slot].x!=p.x||_transfer_origin[slot].y!=p.y||_transfer_origin[slot].z!=p.z||_transfer_raster[slot]!=frame.raster_capture)
                _transfer_valid[slot]=false;
            _reconstruct_offset=0u; _lit_source_offset=0u;
            _capture_env = frame.environment;
            _capture_light_env = frame.light_environment;
            _capture_materials = frame.material_colors;
            _capture_raster = frame.raster_capture;
            _baking = true;
            _refresh = false;
            _geometry_published = false;
            _light_published = false;
            _gi_stage = 0u; _gi_iteration = 0u; _gi_offset = 0u; _gi_level = 0u;
            _gi_bounces = std::clamp(frame.gi_bounces, 1u, 4u);
            _lit_source_level = 1u; _lit_level = 1u; _lit_offset = 0u;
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
                mark(Setup);
                stream << _clear().dispatch(COUNT) << _build_lut().dispatch(64u * 64u)
                    << _assign(0u, 0u, 1u).dispatch(std::max(_scene.mesh_count, 1u));
                _initialized = true;
                // One stationary, preconfigured interior capture. Camera movement never
                // invalidates it. Additional local captures are explicitly placed.
                begin(0u, frame.initial_probe, lo, hi, frame);
            }
            if (frame.remove_serial != _remove_serial)
            {
                _remove_serial = frame.remove_serial;
                if (_baking && _active == selected) _baking = false;
                _auto_attempted[selected]=true;
                _transfer_valid[selected]=false;
                _probes[selected].ready = false;
                _gi_ready[selected] = false;
                _baked_bounces[selected] = 0u;
                _needs_refresh[selected] = false;
                mark(Setup);
                stream << _remove(selected).dispatch(1u);
                _refresh_passes = _gi_bounces;
                for (U k = 0u; k < COUNT; ++k) _needs_refresh[k] = _probes[k].ready;
            }
            if (frame.assignment_serial != _assignment_serial)
            {
                _assignment_serial = frame.assignment_serial;
                U mesh = std::min(frame.mesh_id, std::max(_scene.mesh_count, 1u) - 1u);
                mark(Setup);
                stream << _assign(selected, mesh, U(frame.assign_all))
                    .dispatch(frame.assign_all ? std::max(_scene.mesh_count, 1u) : 1u);
            }
            if (frame.material_colors != _capture_materials || frame.environment != _capture_env ||
                frame.light_environment != _capture_light_env || frame.gi_bounces != _gi_bounces)
            {
                if (frame.light_environment != _capture_light_env)
                {
                    mark(Setup);
                    stream << _invalidate_lighting().dispatch(COUNT);
                    _gi_ready.fill(false);
                }
                _refresh_passes = std::clamp(frame.gi_bounces, 1u, 4u);
                for (U k = 0u; k < COUNT; ++k) _needs_refresh[k] = _probes[k].ready && k != selected;
                // Rebuild the selected cube explicitly when its unlit source changes.
                F3 origin = _baking && _active == selected ? _pending.origin :
                    (_probes[selected].ready ? _probes[selected].origin : frame.initial_probe);
                begin(selected, origin, lo, hi, frame);
            }
            if (frame.rebake_serial != _rebake_serial)
            {
                _rebake_serial = frame.rebake_serial;
                if (_probes[selected].ready) begin(selected, _probes[selected].origin, lo, hi, frame);
            }
            if (frame.capture_serial != _capture_serial)
            {
                _capture_serial = frame.capture_serial;
                _transfer_valid[selected]=false;
                _auto_attempted[selected]=true;
                begin(selected, frame.position, lo, hi, frame);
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
                    mark(Setup);
                    stream << _box(selected, lo, hi).dispatch(1u);
                }
            }
            if (_baking && _active == selected) { _pending.lo = lo; _pending.hi = hi; }
            if (!_baking && frame.auto_coverage)
            {
                for(U k=1u;k<=std::min(frame.coverage_count,COUNT-1u);++k)
                {
                    if(_auto_attempted[k]||_probes[k].ready)continue;
                    _auto_attempted[k]=true;
                    auto padding=luisa::make_float3(_scene.extent*.025f);
                    begin(k,frame.coverage_origins[k-1u],_scene.scene_min-padding,_scene.scene_max+padding,frame);
                    break;
                }
            }
            if (!_baking)
            {
                if (_refresh_passes && std::none_of(_needs_refresh.begin(), _needs_refresh.end(), [](bool v) { return v; }))
                {
                    --_refresh_passes;
                    if (_refresh_passes)
                        for (U k = 0u; k < COUNT; ++k) _needs_refresh[k] = _probes[k].ready;
                }
                for (U k = 0u; k < COUNT; ++k)
                {
                    if (!_needs_refresh[k] || !_probes[k].ready) continue;
                    _needs_refresh[k] = false;
                    auto previous = _probes[k];
                    begin(k, previous.origin, previous.lo, previous.hi, frame);
                    // Environment changes need a new direct bake; ordinary
                    // inter-probe exchange can reuse all the static data.
                    if (_baked_bounces[k] != 0u && _baked_environment[k] == frame.light_environment)
                    {
                        mark(Restore);
                        stream << _restore_capture(k).dispatch(CAPTURE_TEXELS);
                        _refresh = true;
                        _face = 6u; _source_level = LEVELS; _level = LEVELS;
                        _geometry_published = true; _light_published = true;
                        _light_offset = RECEIVERS; _direct_reconstructed=true;_direct_smoothed=true;
                        stream << _mark_light(k).dispatch(1u);
                    }
                    // Restoring a capture is a separate submission, not
                    // combined with the next hierarchy build.
                    if (_refresh) return;
                    break;
                }
                if (!_baking) return;
            }
            if (frame.bake_paused) return;
            if (_face < 6u)
            {
                mark(Capture);
                if (!_capture_raster || !raster_capture(stream, _pending.origin, _face, _capture_env, U(_capture_materials)))
                    stream << _capture(_face, _pending.origin, _capture_env, U(_capture_materials)).dispatch(SIDE * SIDE);
                ++_face;
                return;
            }
            if (_source_level < LEVELS)
            {
                U w = SIDE >> _source_level;
                mark(RadianceMips);
                stream << _downsample(_source_level).dispatch(6u * w * w);
                ++_source_level;
                return;
            }
            if (_level < LEVELS)
            {
                U w = SIDE >> _level, total = 6u * w * w;
                U count = batch(GGX, total - _offset, 512u);
                mark(GGX, count);
                stream << _filter(_level, _offset, 128u).dispatch(count);
                _offset += count;
                if (_offset == total) { ++_level; _offset = 0u; }
                return;
            }
            // Keep the working reflection path independent of the additional
            // lighting bake. Publish its geometry and GGX chain first.
            if (!_geometry_published)
            {
                mark(PublishGeometry);
                stream << _publish(_active).dispatch(TEXELS)
                    << _publish_meta(_active, _pending.origin, _pending.lo, _pending.hi).dispatch(1u);
                _pending.ready = true;
                _probes[_active] = _pending;
                _geometry_published = true;
                _gi_ready[_active] = false;
                _baked_bounces[_active]=0u;
                return;
            }
            if (_light_offset < RECEIVERS)
            {
                U count = batch(Direct, RECEIVERS - _light_offset, 128u);
                mark(Direct, count);
                stream << _light_capture(_light_offset, _pending.origin, _capture_light_env).dispatch(count);
                _light_offset += count;
                return;
            }
            if(!_direct_smoothed){
                mark(ReceiverFilter);
                stream << _smooth_direct(0u).dispatch(RECEIVERS)<<_commit_direct(0u).dispatch(RECEIVERS)
                    <<_build_sky(_active).dispatch(GI_LEAVES);
                _direct_smoothed=true;return;
            }
            if (!_direct_reconstructed)
            {
                mark(DirectReconstruct);
                U count=batch(DirectReconstruct,CAPTURE_TEXELS-_reconstruct_offset,4096u);
                mark(DirectReconstruct,count);
                stream << _direct_reconstruct(_reconstruct_offset,_pending.origin,_capture_light_env,_active).dispatch(count);
                _reconstruct_offset+=count;
                _direct_reconstructed=_reconstruct_offset==CAPTURE_TEXELS; return;
            }
            if (!_light_published)
            {
                mark(PublishDirect);
                stream << _publish_light(_active).dispatch(CAPTURE_TEXELS)
                    << _publish_receiver_geometry(_active).dispatch(RECEIVERS)
                    << _publish_direct_samples(_active).dispatch(RECEIVERS)
                    << _mark_light(_active).dispatch(1u);
                _light_published = true;
                return;
            }
            transport_step(stream);
        }

        void transport_step(lcompute::Stream &stream)
        {
            using namespace probes;
            // Build the hierarchy once, then update only radiance between
            // Jacobi iterations. Each stage is bounded and camera-independent.
            if (_gi_stage == 0u)
            {
                mark(Leaves);
                stream << _gi_leaves(_pending.origin).dispatch(GI_LEAVES);
                _gi_level = GI_SIDE / 2u; _gi_stage = 1u; return;
            }
            if (_gi_stage == 1u)
            {
                U w = _gi_level;
                mark(Hierarchy);
                stream << _gi_parents(w).dispatch(6u * w * w);
                _gi_level >>= 1u;
                if (!_gi_level) { _gi_stage = 2u; _gi_level = GI_SIDE / 2u; }
                return;
            }
            if(_gi_stage==2u&&!_transfer_valid[_active]){
                U total=GI_LEAVES*GI_LEAVES;
                U count=batch(Transfer,total-_transfer_offset,1024u);
                mark(Transfer,count);
                stream << _build_transfer(_transfer_offset,_active).dispatch(count);
                _transfer_offset+=count;
                if(_transfer_offset==total){_transfer_valid[_active]=true;_transfer_origin[_active]=_pending.origin;_transfer_raster[_active]=_capture_raster;}
                return;
            }
            if (_gi_stage == 2u)
            {
                U w = _gi_level;
                mark(Reduce);
                stream << _gi_reduce(w).dispatch(6u * w * w);
                _gi_level >>= 1u;
                if (!_gi_level)
                {
                    stream << _gi_store_history(_gi_iteration).dispatch(GI_NODES);
                    _gi_stage = 3u; _gi_offset = 0u;
                }
                return;
            }
            if (_gi_stage == 3u)
            {
                U count = batch(Bounce,GI_LEAVES-_gi_offset,8u);
                mark(Bounce, count);
                stream << _gi_bounce(_gi_offset, _active, _gi_iteration).dispatch(count);
                _gi_offset += count;
                if (_gi_offset == GI_LEAVES)
                {
                    ++_gi_iteration;
                    if (_gi_iteration < _gi_bounces)
                    {
                        stream << _gi_copy(0u).dispatch(GI_LEAVES);
                        _gi_stage = 2u; _gi_level = GI_SIDE / 2u;
                    }
                    else { _gi_stage = 4u; }
                }
                return;
            }
            // Intermediate cross-probe sweeps only need matching bounce
            // histories. Keep the previously published receiver and reflection
            // textures intact; rebuild them once on the final sweep.
            if(_gi_stage==4u&&_refresh&&_gi_ready[_active]&&_refresh_passes>1u){
                mark(PublishGI);
                for(U j=_gi_bounces;j<4u;++j)stream<<_gi_store_history(j).dispatch(GI_NODES);
                stream<<_gi_publish_history(_active).dispatch(4u*GI_NODES);
                _baking=false;return;
            }
            if (_gi_stage == 4u && _receiver_offset < RECEIVERS)
            {
                U count=batch(ReceiverGather,RECEIVERS-_receiver_offset,8u);
                mark(ReceiverGather,count);
                stream << _receiver_gather(_receiver_offset,_pending.origin,_active,_gi_bounces-1u).dispatch(count);
                _receiver_offset+=count;return;
            }
            if(_gi_stage==4u&&_receiver_filter_step==0u){
                mark(ReceiverFilter);
                stream<<_smooth_receivers(0u).dispatch(RECEIVERS)<<_commit_receivers(0u).dispatch(RECEIVERS);
                _receiver_filter_step=1u;return;
            }
            if (_gi_stage == 4u)
            {
                mark(ConeBase);
                stream << _gi_cone_base().dispatch(GI_LEAVES);
                _gi_level = GI_SIDE / 2u; _gi_stage = 5u; return;
            }
            if (_gi_stage == 5u)
            {
                U w = _gi_level;
                mark(ConeMips);
                stream << _gi_cone_mip(w).dispatch(6u * w * w);
                _gi_level >>= 1u;
                if (!_gi_level) _gi_stage = 6u;
                return;
            }
            if(_gi_stage==6u&&_receiver_filter_step==1u){
                mark(DiffuseFallback);stream<<_build_diffuse().dispatch(GI_LEAVES);
                _receiver_filter_step=2u;return;
            }
            if (_gi_stage == 6u)
            {
                // Fill unused history levels with the last available field so
                // another probe with a higher bounce count cannot read garbage.
                mark(LitSource);
                for (U j = _gi_bounces; j < 4u; ++j)
                    stream << _gi_store_history(j).dispatch(GI_NODES);
                stream << _gi_publish(_active).dispatch(GI_NODES)
                    << _publish_geometric(_active).dispatch(GI_NODES)
                    << _publish_diffuse(_active).dispatch(GI_LEAVES)
                    << _gi_publish_receivers(_active).dispatch(RECEIVERS)
                    << _gi_publish_cones(_active).dispatch(GI_MIPS)
                    << _gi_publish_history(_active).dispatch(4u*GI_NODES)
                    << _gi_mark(_active).dispatch(1u);
                _gi_ready[_active]=true;
                _gi_stage = 7u; return;
            }
            if (_lit_source_offset<CAPTURE_TEXELS)
            {
                U count=batch(LitSource,CAPTURE_TEXELS-_lit_source_offset,4096u);
                mark(LitSource,count);
                stream << _lit_source(_lit_source_offset,_pending.origin).dispatch(count);
                _lit_source_offset+=count;return;
            }
            if (_lit_source_level < LEVELS)
            {
                U w = SIDE >> _lit_source_level;
                mark(LitMips);
                stream << _downsample(_lit_source_level).dispatch(6u * w * w);
                ++_lit_source_level; return;
            }
            if (_lit_level < LEVELS)
            {
                U w = SIDE >> _lit_level, total = 6u * w * w;
                U count = batch(LitGGX, total - _lit_offset, 512u);
                mark(LitGGX, count);
                stream << _filter(_lit_level, _lit_offset, 128u).dispatch(count);
                _lit_offset += count;
                if (_lit_offset == total) { ++_lit_level; _lit_offset = 0u; }
                return;
            }
            // Diffuse data was published earlier. Commit the complete lit
            // reflection chain independently, after all of its mips are ready.
            mark(PublishGI);
            stream << _lit_publish(_active).dispatch(TEXELS)
                << _mark_lit(_active).dispatch(1u);
            _gi_ready[_active] = true;
            _baked_environment[_active] = _capture_light_env;
            _baked_bounces[_active] = _gi_bounces;
            if (!_refresh)
            {
                // New captures alter coverage. Refresh other existing probes
                // in bounded sweeps using their matching bounce histories.
                U ready = 0u;
                for (const auto &p : _probes) ready += p.ready;
                if (ready > 1u && !_refresh_passes)
                {
                    _refresh_passes = _gi_bounces;
                    for (U k = 0u; k < COUNT; ++k) _needs_refresh[k] = _probes[k].ready;
                }
            }
            _baking = false;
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
            _radiance_scratch = gpu.create_buffer<F4>(CAPTURE_TEXELS);
            _id_scratch = gpu.create_buffer<U>(CAPTURE_TEXELS);
            _light_valid = gpu.create_buffer<U>(COUNT);
            _gi_valid = gpu.create_buffer<U>(COUNT);
            _gi_position = gpu.create_buffer<F4>(GI_NODES);
            _gi_geometric=gpu.create_buffer<F4>(GI_NODES);
            _gi_geometric_atlas=gpu.create_buffer<F4>(COUNT*GI_NODES);
            _transfer=gpu.create_buffer<float>(COUNT*GI_LEAVES*GI_LEAVES);
            _gi_normal = gpu.create_buffer<F4>(GI_NODES);
            _gi_albedo = gpu.create_buffer<F4>(GI_NODES);
            _gi_base = gpu.create_buffer<F4>(GI_NODES);
            _gi_field = gpu.create_buffer<F4>(GI_NODES);
            _gi_next = gpu.create_buffer<F4>(GI_NODES);
            _gi_indirect = gpu.create_buffer<F4>(GI_NODES);
            _gi_atlas = gpu.create_buffer<F4>(COUNT * GI_NODES * 3u);
            _gi_history = gpu.create_buffer<F4>(4u * GI_NODES);
            _gi_history_atlas = gpu.create_buffer<F4>(COUNT * 4u * GI_NODES);
            _gi_cones = gpu.create_buffer<F4>(GI_MIPS);
            _gi_cone_atlas = gpu.create_buffer<F4>(COUNT * GI_MIPS);
            _gi_receiver = gpu.create_buffer<F4>(COUNT * RECEIVERS);
            _direct_receiver = gpu.create_buffer<F4>(COUNT * RECEIVERS);
            _direct_samples = gpu.create_buffer<F4>(RECEIVERS);
            _receiver_samples = gpu.create_buffer<F4>(RECEIVERS);
            _receiver_filtered=gpu.create_buffer<F4>(RECEIVERS);
            _direct_filtered=gpu.create_buffer<F4>(RECEIVERS);
            _receiver_alias=gpu.create_buffer<U>(RECEIVERS);
            _diffuse_scratch=gpu.create_buffer<F4>(GI_LEAVES);
            _diffuse_atlas=gpu.create_buffer<F4>(COUNT*GI_LEAVES);
            _sky_atlas=gpu.create_buffer<F4>(COUNT*GI_LEAVES);
            _receiver_indices = gpu.create_buffer<U>(RECEIVERS);
            _receiver_indices_atlas = gpu.create_buffer<U>(COUNT*RECEIVERS);
            _lit_valid=gpu.create_buffer<U>(COUNT);
            _lit_atlas = gpu.create_buffer<F4>(COUNT * TEXELS);
            _metadata = gpu.create_buffer<F4>(COUNT * 3u);
            _mesh_probes = gpu.create_buffer<U>(std::max(scene.mesh_count, 1u));
            _lut = gpu.create_buffer<F4>(64u * 64u);
            init_raster(resolution);
            compile();
        }

        const char *name() const override { return "Parallax corrected reflections"; }
        U ready_probes() const override
        {
            U count = 0u;
            for (const auto &p : _probes) count += p.ready;
            return count;
        }
        U capacity_probes() const override { return probes::COUNT; }
        bool raster_probes() const override { return bool(_static_raster); }
        bool baking() const override { return _baking || _refresh_passes != 0u; }
        const char *bake_stage() const override
        {
            return stage_name(_pending_stage != Idle ? _pending_stage : (_baking ? _submitted : Idle));
        }
        float bake_progress() const override
        {
            using namespace probes;
            if(!_baking)return 1.f;
            Stage stage=_pending_stage!=Idle?_pending_stage:_submitted;
            auto mip_fraction=[](U level,U offset){
                if(level>=LEVELS)return 1.f;
                U w=SIDE>>level;
                return (float(level-1u)+float(offset)/float(6u*w*w))/float(LEVELS-1u);
            };
            switch(stage){
                case Capture:return float(_face)/6.f;
                case RadianceMips:return float(_source_level-1u)/float(LEVELS-1u);
                case GGX:return mip_fraction(_level,_offset);
                case Direct:return float(_light_offset)/float(RECEIVERS);
                case DirectReconstruct:return float(_reconstruct_offset)/float(CAPTURE_TEXELS);
                case Bounce:return (float(_gi_iteration)+(_gi_offset==GI_LEAVES?0.f:float(_gi_offset)/float(GI_LEAVES)))/float(_gi_bounces);
                case Transfer:return float(_transfer_offset)/float(GI_LEAVES*GI_LEAVES);
                case ReceiverGather:return float(_receiver_offset)/float(RECEIVERS);
                case LitSource:return float(_lit_source_offset)/float(CAPTURE_TEXELS);
                case LitMips:return float(_lit_source_level-1u)/float(LEVELS-1u);
                case LitGGX:return mip_fraction(_lit_level,_lit_offset);
                default:return 1.f;
            }
        }
        U active_probe() const override{return _active;}
        U timing_count() const override { return StageCount - 1u; }
        const char *timing_name(U index) const override { return stage_name(Stage(index + 1u)); }
        double timing_ms(U index) const override { return index + 1u < StageCount ? _timings[index + 1u] : 0.0; }
        static const char *stage_name(Stage stage)
        {
            static constexpr const char *names[] = {"Idle", "Setup", "Cube visibility", "Radiance mips", "Unlit GGX", "Publish geometry", "Direct radiance", "Publish direct", "Restore capture", "Build leaves", "Build hierarchy", "Reduce radiance", "Bounce transport", "Cone base", "Cone mips", "Lit source", "Lit mips", "Lit GGX", "Publish GI", "Primary raster", "Screen shading", "Receiver gather", "Direct reconstruction", "Exact transfer coefficients", "Receiver filter", "Diffuse fallback"};
            return U(stage) < StageCount ? names[U(stage)] : "Unknown";
        }
        bool measure_energy(lcompute::Stream &stream,U slot,EnergyStats &stats) override
        {
            using namespace probes;
            if(slot>=COUNT||!_gi_ready[slot])return false;
            std::vector<F4> direct(RECEIVERS), indirect(RECEIVERS), geometry(CAPTURE_TEXELS);
            std::vector<U> indices(RECEIVERS);
            stream << _direct_receiver.view(slot*RECEIVERS,RECEIVERS).copy_to(direct.data())
                << _gi_receiver.view(slot*RECEIVERS,RECEIVERS).copy_to(indirect.data())
                << _receiver_indices_atlas.view(slot*RECEIVERS,RECEIVERS).copy_to(indices.data())
                << _geometry_atlas.view(slot*CAPTURE_TEXELS,CAPTURE_TEXELS).copy_to(geometry.data())
                << lcompute::synchronize();
            stats={};
            auto luminance=[](F4 v){return .2126*double(v.x)+.7152*double(v.y)+.0722*double(v.z);};
            for(U k=0;k<RECEIVERS;++k){
                if(indices[k]>=CAPTURE_TEXELS||geometry[indices[k]].w<=0.f)continue;
                double d=luminance(direct[k]),g=luminance(indirect[k]);
                if(!std::isfinite(d)||!std::isfinite(g)||d<0.0||g<0.0){++stats.invalid;continue;}
                ++stats.samples;stats.direct_mean+=d;stats.indirect_mean+=g;
                stats.direct_peak=std::max(stats.direct_peak,d);stats.indirect_peak=std::max(stats.indirect_peak,g);
            }
            if(stats.samples){stats.direct_mean/=stats.samples;stats.indirect_mean/=stats.samples;}
            // Every gather divides by max(pi,sum(weights)), and transport
            // albedo is <= .95. Check the resulting conservative luminance
            // bound against all currently published source histories.
            std::vector<F4> history(COUNT*4u*GI_NODES);
            for(U k=0;k<COUNT;++k)if(_gi_ready[k])
                stream << _gi_history_atlas.view(k*4u*GI_NODES,4u*GI_NODES).copy_to(history.data()+k*4u*GI_NODES);
            stream << lcompute::synchronize();
            double base=0.0;
            for(U k=0;k<COUNT;++k)if(_gi_ready[k])for(U i=0;i<GI_NODES;++i){
                double d=luminance(history[k*4u*GI_NODES+i]);
                if(std::isfinite(d)&&d>=0.0)base=std::max(base,d);
            }
            double scale=0.0;
            for(U j=0;j<4u;++j)scale+=std::pow(.95,double(j));
            stats.transport_bound=base*scale;
            for(U k=0;k<COUNT;++k)if(_gi_ready[k])for(U j=0;j<4u*GI_NODES;++j){
                double d=luminance(history[k*4u*GI_NODES+j]);
                if(!std::isfinite(d)||d<0.0){++stats.invalid;continue;}
                stats.transport_peak=std::max(stats.transport_peak,d);
                if(d>stats.transport_bound*1.001+1e-6)++stats.bound_violations;
            }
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
            if (raster && (frame.reflection_mode < 3u || frame.reflection_mode > 6u) && frame.reflection_mode != 11u)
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
            if (mode == 8u && ready_gi() == 0u) mode = 2u;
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
