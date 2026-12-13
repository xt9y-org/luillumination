#pragma once

#include <array>
#include <cmath>
#include <limits>
#include <chrono>
#include <atomic>
#include <luisa/runtime/event.h>
#include <luisa/backends/ext/native_shader_ext.h>

namespace research
{
    namespace probes
    {
        using namespace lcompute;
        static constexpr uint32_t SIDE = 64u;
        static constexpr uint32_t LEVELS = 7u;
        static constexpr uint32_t TEXELS = 32766u;
        static constexpr uint32_t GRID = 4u;
        static constexpr uint32_t CASCADE = 64u;
        static constexpr uint32_t COUNT = 192u;
        static constexpr uint32_t PHYSICAL_COUNT = 320u;
        static constexpr uint32_t ATLAS_TEXELS = CASCADE * (2u * 32766u + 2u * 8190u + 2046u);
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

        static auto cascade_of(UInt slot)
        {
            UInt bank = slot / CASCADE;
            return ite(bank >= 3u, bank - 3u, bank);
        }

        static auto atlas_base(UInt slot)
        {
            UInt bank = slot / CASCADE;
            UInt cascade = cascade_of(slot);
            UInt stride = 8u * (SIDE >> cascade) * (SIDE >> cascade) - 2u;
            UInt start = ite(bank == 0u, 0u, ite(bank == 1u, CASCADE * 32766u,
                ite(bank == 2u, CASCADE * (32766u + 8190u),
                ite(bank == 3u, CASCADE * (32766u + 8190u + 2046u),
                CASCADE * (2u * 32766u + 8190u + 2046u)))));
            return start + (slot % CASCADE) * stride;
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
            Float3 d, bool moments = false)
        {
            auto [face, uv] = coordinates(d);
            Float2 p = (uv * .5f + .5f) * cast<float>(width) - .5f;
            Int x = cast<int>(floor(p.x)), y = cast<int>(floor(p.y));
            Float2 t = p - floor(p);
            Float4 result = make_float4(0.f);
            for (uint32_t k = 0; k < 4u; ++k)
            {
                Float4 a = tap(atlas, base, side, width, face, x + int(k & 1u), y + int(k >> 1u));
                if (moments) a = make_float4(a.w, a.w * a.w, 0.f, 0.f);
                Float w = (k & 1u ? t.x : 1.f - t.x) * (k & 2u ? t.y : 1.f - t.y);
                result += a * w;
            }
            return result;
        }

        static auto sh(UInt i, Float3 d)
        {
            Float r = .2820947918f;
            if_(i == 1u, [&] { r = .4886025119f * d.y; });
            if_(i == 2u, [&] { r = .4886025119f * d.z; });
            if_(i == 3u, [&] { r = .4886025119f * d.x; });
            if_(i == 4u, [&] { r = 1.0925484306f * d.x * d.y; });
            if_(i == 5u, [&] { r = 1.0925484306f * d.y * d.z; });
            if_(i == 6u, [&] { r = .3153915653f * (3.f * d.z * d.z - 1.f); });
            if_(i == 7u, [&] { r = 1.0925484306f * d.x * d.z; });
            if_(i == 8u, [&] { r = .5462742153f * (d.x * d.x - d.y * d.y); });
            return r;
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

        static auto ring(Int x)
        {
            return cast<uint32_t>(((x % int(GRID)) + int(GRID)) % int(GRID));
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

        static auto normal(const GpuScene &scene, UInt id, Float3 dir)
        {
            Float3 n = normalize(cross(scene.triangles->read(id * 5u + 1u).xyz(),
                scene.triangles->read(id * 5u + 2u).xyz()));
            if_(dot(n, dir) > 0.f, [&] { n = -n; });
            return n;
        }
    }

    class ProbeGI final : public Experiment
    {
    private:
        using F4 = luisa::float4;
        using F3 = luisa::float3;
        using U = uint32_t;
        using Image = lcompute::Image<float>;
        using B4 = lcompute::Buffer<F4>;
        using S1 = lcompute::Shader1D<>;
        using CaptureShader = lcompute::Shader1D<U, U, float, float, float>;
        using MainShader = lcompute::Shader2D<Image, F3, F3, F3, F3, float, float, float, U, float>;

        struct Slot {
            std::array<int, 3> wanted{}, published{};
            bool ready = false;
            uint64_t stamp = 0;
            U quality = 0;
        };

        lcompute::Device &_gpu;
        const GpuScene &_scene;
        float _spacing;
        F3 _scene_center;
        struct LightView { F3 eye, forward, right, up; float span, range; };
        LightView _sun_view{}, _sky_view{};
        static constexpr U SHADOW_SIZE = 2048u;
        B4 _atlas, _metadata, _coefficients, _scratch, _scratch_sh, _scratch_meta, _lut, _sh_partial;
        S1 _clear, _build_lut, _fade;
        lcompute::Shader1D<F3, float> _relocate;
        CaptureShader _capture, _raster_capture;
        lcompute::Image<uint32_t> _primary_visibility, _cube_visibility, _sun_map, _sky_map;
        lcompute::DepthBuffer _primary_depth, _cube_depth, _sun_depth, _sky_depth;
        std::unique_ptr<lcompute::NativeRasterShader> _static_raster;
        lcompute::Shader2D<lcompute::Image<uint32_t>> _clear_visibility;
        lcompute::Shader1D<U, U, U, U> _filter;
        lcompute::Shader1D<U, U> _expand;
        B4 _bootstrap;
        lcompute::Shader1D<U, U, float> _publish;
        lcompute::Shader1D<U, U> _publish_meta;
        lcompute::Shader1D<U> _project, _reduce_sh;
        MainShader _main, _raster;
        std::array<Slot, probes::PHYSICAL_COUNT> _slots{};
        std::array<std::array<int, 3>, probes::COUNT> _wanted{};
        lcompute::Event _update_event;
        uint64_t _update_fence = 0u;
        std::chrono::steady_clock::time_point _batch_start{};
        float _batch_ms = 0.f, _work_credit = 1.f;
        std::atomic<int64_t> _batch_begin_ns{0}, _batch_end_ns{0};
        U _selection_serial = 0u;
        bool _shadows_ready = false;
        int _active = -1;
        U _stage = 0, _filter_offset = 0, _capture_side = 8u;
        bool _quick = true;
        uint64_t _clock = 0;
        float _environment = -1.f, _sun = -1.f;
        bool _initialized = false;

        auto visibility(lcompute::UInt slot, lcompute::Float3 p, lcompute::Float3 n)
        {
            using namespace lcompute;
            using namespace probes;
            auto meta = _metadata->read(slot * 4u + 1u);
            auto delta = p + n * (meta.w * .025f) - meta.xyz();
            Float distance = length(delta);
            auto d = delta / max(distance, 1e-6f);
            UInt side = SIDE >> cascade_of(slot);
            auto moments = sample(_atlas, atlas_base(slot), side, side, d, true);
            Float mean = moments.x;
            Float variance = max(moments.y - mean * mean, meta.w * meta.w * .0004f);
            Float excess = max(distance - mean - meta.w * .035f, 0.f);
            Float weight = variance / (variance + excess * excess);
            return weight * weight * weight;
        }

        auto reflection(lcompute::UInt slot, lcompute::Float3 p, lcompute::Float3 r,
            lcompute::Float roughness)
        {
            using namespace lcompute;
            using namespace probes;
            auto meta = _metadata->read(slot * 4u + 1u);
            auto lo = _metadata->read(slot * 4u + 2u).xyz();
            auto hi = _metadata->read(slot * 4u + 3u).xyz();
            UInt side = SIDE >> cascade_of(slot);
            UInt base = atlas_base(slot);
            Float3 d = r;
            if_(all(p >= lo) & all(p <= hi), [&] {
                Float t = 1e20f;
                for (U a = 0; a < 3u; ++a)
                {
                    if_(abs(r[a]) > 1e-6f, [&] {
                        Float side = ite(r[a] > 0.f, hi[a], lo[a]);
                        t = min(t, (side - p[a]) / r[a]);
                    });
                }
                auto v = p + r * max(t, 0.f) - meta.xyz();
                if_(length(v) > 1e-6f, [&] { d = normalize(v); });
            });
            // Depth-assisted radial reprojection; reject invalid or backward solutions.
            if_(roughness < .45f, [&] {
                Float depth = sample(_atlas, base, side, side, d).w;
                auto o = p - meta.xyz();
                Float b = dot(o, r);
                Float disc = b * b + depth * depth - dot(o, o);
                if_((disc > 0.f) & (depth < meta.w * 7.99f), [&] {
                    Float t = -b + sqrt(disc);
                    if_(t > 1e-5f, [&] {
                        auto v = o + t * r;
                        if_(length(v) > 1e-6f, [&] { d = normalize(v); });
                    });
                });
            });
            UInt last = LEVELS - 1u - cascade_of(slot);
            Float mip = clamp(roughness, 0.f, 1.f) * cast<float>(last);
            UInt l = cast<U>(floor(mip));
            UInt h = min(l + 1u, last);
            auto a = sample(_atlas, base, side, side >> l, d).xyz();
            auto b = sample(_atlas, base, side, side >> h, d).xyz();
            return safe_radiance(a + (b - a) * (mip - cast<float>(l)), make_float3(0.f));
        }

        auto indirect(lcompute::Float3 p, lcompute::Float3 n, lcompute::Float3 r,
            lcompute::Float roughness, lcompute::Float environment, bool specular)
        {
            using namespace lcompute;
            using namespace probes;
            Float3 diffuse = make_float3(0.f), reflected = make_float3(0.f);
            Float remaining = 1.f;
            for (auto c : dynamic_range(3u))
            {
                if_(remaining < .01f, [&] { break_(); });
                Float step = _spacing * exp2(cast<float>(c) * 2.f);
                Float3 grid = p / step - .5f;
                Float3 f = floor(grid);
                auto cell = make_int3(cast<int>(f.x), cast<int>(f.y), cast<int>(f.z));
                auto frac = grid - f;
                Float3 sum = make_float3(0.f);
                Float weight = 0.f, spatial = 0.f, visible_spatial = 0.f;
                Float w0 = 0.f, w1 = 0.f;
                UInt s0 = 0u, s1 = 0u;
                for (auto k : dynamic_range(8u))
                {
                    Int x = cast<int>(k & 1u), y = cast<int>((k >> 1u) & 1u);
                    Int z = cast<int>((k >> 2u) & 1u);
                    auto xyz = cell + make_int3(x, y, z);
                    UInt slot = c * CASCADE + ring(xyz.x) + GRID *
                        (ring(xyz.y) + GRID * ring(xyz.z));
                    auto key = _metadata->read(slot * 4u);
                    if_(c < 2u, [&] {
                        UInt other = slot + 3u * CASCADE;
                        auto alternate = _metadata->read(other * 4u);
                        auto target = (make_float3(cast<float>(xyz.x), cast<float>(xyz.y),
                            cast<float>(xyz.z)) + .5f) * step;
                        if_((alternate.w > .5f) & (length(alternate.xyz() - target) < step * .01f) &
                            ((key.w <= .5f) | (length(key.xyz() - target) >= step * .01f)), [&] {
                            slot = other; key = alternate;
                        });
                    });
                    auto expected = (make_float3(cast<float>(xyz.x), cast<float>(xyz.y),
                        cast<float>(xyz.z)) + .5f) * step;
                    Float w = ite(x == 1, frac.x, 1.f - frac.x) *
                        ite(y == 1, frac.y, 1.f - frac.y) *
                        ite(z == 1, frac.z, 1.f - frac.z);
                    if_((key.w > .5f) & (length(key.xyz() - expected) < step * .01f) &
                        (w > 1e-5f), [&] {
                        w *= clamp(_metadata->read(slot * 4u + 3u).w, 0.f, 1.f);
                        spatial += w;
                        auto q = _metadata->read(slot * 4u + 1u).xyz() - p;
                        Float facing = clamp(dot(n, q / max(length(q), 1e-6f)) * .5f + .5f,
                            .05f, 1.f);
                        Float visible = visibility(slot, p, n);
                        visible_spatial += w * visible;
                        w *= facing * facing * visible;
                        Float3 e = make_float3(0.f);
                        for (auto j : dynamic_range(9u))
                            e += _coefficients->read(slot * 9u + j).xyz() * sh(j, n);
                        sum += safe_radiance(e, make_float3(0.f)) * w;
                        weight += w;
                        if (specular)
                        {
                            if_(w > w0, [&] { w1 = w0; s1 = s0; w0 = w; s0 = slot; })
                                .else_([&] { if_(w > w1, [&] { w1 = w; s1 = slot; }); });
                        }
                    });
                }
                if_(weight > 1e-5f, [&] {
                    // Fade at the cascade boundary, but do not replace occluded light with sky.
                    Float coverage = clamp(spatial, 0.f, 1.f);
                    Float blend = remaining * coverage;
                    Float attenuation = clamp(visible_spatial / max(spatial, 1e-6f) * 2.f, 0.f, 1.f);
                    diffuse += sum / weight * blend * attenuation;
                    if (specular)
                    {
                        Float3 s = make_float3(0.f);
                        if_(w0 > 0.f, [&] { s += reflection(s0, p, r, roughness) * w0; });
                        if_(w1 > 0.f, [&] { s += reflection(s1, p, r, roughness) * w1; });
                        reflected += s / max(w0 + w1, 1e-6f) * blend * attenuation;
                    }
                    remaining -= blend * attenuation;
                });
            }
            diffuse += make_float3(environment * PI * remaining * .08f);
            if (specular) reflected += make_float3(environment * remaining * .08f);
            return std::pair{safe_radiance(diffuse, make_float3(0.f)),
                safe_radiance(reflected, make_float3(0.f))};
        }

        void compile()
        {
            using namespace lcompute;
            using namespace probes;
            _clear = _gpu.compile<1>([&] {
                _metadata->write(dispatch_id().x * 4u, make_float4(0.f));
            });

            _fade = _gpu.compile<1>([&] {
                UInt slot = dispatch_id().x;
                if_(_metadata->read(slot * 4u).w > .5f, [&] {
                    Float4 bounds = _metadata->read(slot * 4u + 3u);
                    bounds.w = min(1.f, bounds.w + .12f);
                    _metadata->write(slot * 4u + 3u, bounds);
                });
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

            _relocate = _gpu.compile<1>([&](Float3 center, Float step) {
                Float3 p = center;
                Float closest = step * .12f;
                Float exit_t = step * .45f;
                Float3 shift = make_float3(0.f), exit_shift = make_float3(0.f);
                UInt backfaces = 0u;
                for (auto face : dynamic_range(6u))
                {
                    auto d = direction(face, Float(0.f), Float(0.f));
                    auto [t, id] = trace(_scene, center, d, step * 8.f);
                    if_(id != INVALID, [&] {
                        auto n = normalize(cross(_scene.triangles->read(id * 5u + 1u).xyz(),
                            _scene.triangles->read(id * 5u + 2u).xyz()));
                        if_(dot(n, d) > 0.f, [&] {
                            backfaces += 1u;
                            if_(t < exit_t, [&] {
                                exit_t = t; exit_shift = d * (t + step * .04f);
                            });
                        });
                        if_(t < closest, [&] {
                            closest = t; shift = -d * (step * .12f - t);
                        });
                    });
                }
                p += shift;
                Float valid = 1.f;
                if_(backfaces >= 4u, [&] {
                    if_(length(exit_shift) > 0.f, [&] { p = center + exit_shift; })
                        .else_([&] { valid = 0.f; });
                });
                _scratch_meta->write(0u, make_float4(center, valid));
                _scratch_meta->write(1u, make_float4(p, step));
            });

            _capture = make_capture(nullptr);

            _filter = _gpu.compile<1>([&](UInt level, UInt side, UInt start, UInt samples) {
                UInt width = side >> level;
                UInt i = start + dispatch_id().x;
                UInt face = i / (width * width), pixel = i % (width * width);
                auto n = direction(face,
                    (cast<float>(pixel % width) + .5f) * 2.f / cast<float>(width) - 1.f,
                    (cast<float>(pixel / width) + .5f) * 2.f / cast<float>(width) - 1.f);
                Float rough = cast<float>(level) / log2(cast<float>(side));
                Float3 sum = make_float3(0.f);
                Float weight = 0.f;
                for (auto j : dynamic_range(samples))
                {
                    auto h = ggx(n, rough, (cast<float>(j) + .5f) / cast<float>(samples), radical_inverse(j));
                    auto l = normalize(2.f * dot(n, h) * h - n);
                    Float nl = max(dot(n, l), 0.f);
                    if_(nl > 0.f, [&] {
                        sum += sample(_scratch, UInt(0u), side, side, l).xyz() * nl;
                        weight += nl;
                    });
                }
                _scratch->write(offset(side, width) + i, make_float4(sum / max(weight, 1e-6f), 0.f));
            });

            _expand = _gpu.compile<1>([&](UInt source, UInt target) {
                UInt i = dispatch_id().x;
                UInt face = i / (target * target), pixel = i % (target * target);
                UInt x = min((pixel % target) * source / target, source - 1u);
                UInt y = min((pixel / target) * source / target, source - 1u);
                _scratch->write(i, _bootstrap->read(face * source * source + y * source + x));
            });

            _project = _gpu.compile<1>([&](UInt side) {
                // One invocation per coefficient and 32 angular samples.
                // This keeps long serial integrations out of individual GPU lanes.
                UInt i = dispatch_id().x;
                UInt chunks = (6u * side * side + 31u) / 32u;
                UInt j = i / chunks, begin = (i % chunks) * 32u;
                Float3 value = make_float3(0.f);
                Float weight = 0.f;
                for (auto k : dynamic_range(32u))
                {
                    UInt t = begin + k;
                    if_(t < 6u * side * side, [&] {
                        UInt face = t / (side * side), pixel = t % (side * side);
                        Float u = (cast<float>(pixel % side) + .5f) * (2.f / cast<float>(side)) - 1.f;
                        Float v = (cast<float>(pixel / side) + .5f) * (2.f / cast<float>(side)) - 1.f;
                        Float q = 1.f + u * u + v * v;
                        Float solid = 1.f / (q * sqrt(q));
                        value += _bootstrap->read(t).xyz() * (sh(j, direction(face, u, v)) * solid);
                        weight += solid;
                    });
                }
                _sh_partial->write(i, make_float4(value, weight));
            });

            _reduce_sh = _gpu.compile<1>([&](UInt side) {
                UInt j = dispatch_id().x;
                UInt chunks = (6u * side * side + 31u) / 32u;
                Float4 sum = make_float4(0.f);
                for (auto i : dynamic_range(chunks))
                    sum += _sh_partial->read(j * chunks + i);
                Float band = ite(j == 0u, PI, ite(j < 4u, 2.f * PI / 3.f, PI / 4.f));
                _scratch_sh->write(j, make_float4(sum.xyz() * (4.f * PI * band / max(sum.w, 1e-8f)), 0.f));
            });

            _publish = _gpu.compile<1>([&](UInt slot, UInt side, Float blend) {
                UInt i = dispatch_id().x;
                _atlas->write(atlas_base(slot) + i, _scratch->read(i));
                if_(i < 9u, [&] {
                    Float4 value = _scratch_sh->read(i);
                    auto key = _scratch_meta->read(0u);
                    auto old = _metadata->read(slot * 4u);
                    if_((key.w > .5f) & (old.w > .5f) &
                        (length(key.xyz() - old.xyz()) < _scratch_meta->read(1u).w * .01f), [&] {
                        auto previous = _coefficients->read(slot * 9u + i);
                        value = previous + (value - previous) * blend;
                    });
                    _coefficients->write(slot * 9u + i, value);
                });
            });

            // Publish metadata separately: no workgroup can observe a new key
            // before the radiance and irradiance writes have finished.
            _publish_meta = _gpu.compile<1>([&](UInt slot, UInt side) {
                auto key = _scratch_meta->read(0u);
                auto p = _scratch_meta->read(1u);
                auto previous = _metadata->read(slot * 4u);
                Float confidence = .12f;
                if_((previous.w > .5f) & (key.w > .5f) &
                    (length(previous.xyz() - key.xyz()) < p.w * .01f), [&] {
                    confidence = _metadata->read(slot * 4u + 3u).w;
                });
                Float3 lo = p.xyz(), hi = p.xyz();
                for (U a = 0; a < 3u; ++a)
                {
                    auto d = direction(UInt(a * 2u), Float(0.f), Float(0.f));
                    Float plus = sample(_scratch, UInt(0u), side, side, d).w;
                    Float minus = sample(_scratch, UInt(0u), side, side, -d).w;
                    hi[a] += clamp(plus, p.w * .10f, p.w * 4.f);
                    lo[a] -= clamp(minus, p.w * .10f, p.w * 4.f);
                }
                _metadata->write(slot * 4u, key);
                _metadata->write(slot * 4u + 1u, p);
                _metadata->write(slot * 4u + 2u, make_float4(lo, 0.f));
                _metadata->write(slot * 4u + 3u, make_float4(hi, confidence));
            });

            _main = make_main(nullptr);
        }

        static F3 unit(F3 a)
        {
            float l = std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
            return a / std::max(l, 1e-8f);
        }

        static F3 cross_host(F3 a, F3 b)
        {
            return luisa::make_float3(a.y * b.z - a.z * b.y,
                a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
        }

        LightView light_view(F3 incoming) const
        {
            F3 forward = unit(incoming);
            auto axis = std::abs(forward.y) > .95f ?
                luisa::make_float3(0.f, 0.f, 1.f) : luisa::make_float3(0.f, 1.f, 0.f);
            F3 right = unit(cross_host(forward, axis));
            F3 up = cross_host(right, forward);
            auto e = _scene.scene_max - _scene.scene_min;
            float radius = std::max(.1f, .5f * std::sqrt(e.x * e.x + e.y * e.y + e.z * e.z));
            return {_scene_center - forward * (radius * 1.2f), forward, right, up,
                radius * 1.08f, radius * 2.4f};
        }

        auto map_visibility(const lcompute::Image<uint32_t> &map, const LightView &view,
            lcompute::Float3 p, lcompute::Float3 n)
        {
            using namespace lcompute;
            Float visible = 1.f;
            const float texel = 2.f * view.span / float(SHADOW_SIZE);
            auto f = make_float3(view.forward.x, view.forward.y, view.forward.z);
            auto r = make_float3(view.right.x, view.right.y, view.right.z);
            auto u = make_float3(view.up.x, view.up.y, view.up.z);
            auto e = make_float3(view.eye.x, view.eye.y, view.eye.z);
            if (_static_raster)
            {
                auto d = p + n * (texel * .65f) - e;
                Float2 uv = make_float2(dot(d, r), -dot(d, u)) / (2.f * view.span) + .5f;
                Float z = dot(d, f);
                if_((uv.x >= 0.f) & (uv.x < 1.f) & (uv.y >= 0.f) & (uv.y < 1.f) &
                    (z >= 0.f) & (z <= view.range), [&] {
                    auto pixel = uv * float(SHADOW_SIZE) - .5f;
                    auto cell = floor(pixel);
                    Int x = cast<int>(cell.x), y = cast<int>(cell.y);
                    auto frac = pixel - cell;
                    visible = 0.f;
                    Float bias = texel * (.35f + .8f * (1.f - abs(dot(n, f))));
                    for (U j = 0; j < 4u; ++j)
                    {
                        UInt ix = cast<U>(clamp(x + int(j & 1u), 0, int(SHADOW_SIZE - 1u)));
                        UInt iy = cast<U>(clamp(y + int(j >> 1u), 0, int(SHADOW_SIZE - 1u)));
                        auto v = map->read(make_uint2(ix, iy));
                        Float weight = (j & 1u ? frac.x : 1.f - frac.x) *
                            (j & 2u ? frac.y : 1.f - frac.y);
                        visible += weight * ite((v.x == probes::INVALID) |
                            (z <= as<float>(v.y) + bias), 1.f, 0.f);
                    }
                });
            }
            else
            {
                auto hit = probes::trace(_scene, p + n * max(texel * .01f, 1e-5f), -f, 1e30f);
                visible = ite(hit.second == probes::INVALID, 1.f, 0.f);
            }
            return visible;
        }

        auto sky_irradiance(lcompute::Float3 p, lcompute::Float3 n, lcompute::Float environment)
        {
            using namespace lcompute;
            // A stable, deliberately conservative approximation to the visible sky
            // hemisphere. Use as a floor for the integrated probe irradiance, not
            // an additive second copy of the sky contribution.
            Float openness = map_visibility(_sky_map, _sky_view, p, n);
            Float hemisphere = clamp(.5f + .5f * n.y, 0.f, 1.f);
            return make_float3(environment * probes::PI *
                (.10f + .35f * openness * hemisphere));
        }

        auto direct_sun(lcompute::Float3 p, lcompute::Float3 n, lcompute::Float3 v,
            lcompute::Float3 f0, lcompute::Float roughness, lcompute::Float intensity)
        {
            using namespace lcompute;
            auto l = make_float3(-_sun_view.forward.x, -_sun_view.forward.y, -_sun_view.forward.z);
            Float nl = max(dot(n, l), 0.f), nv = max(dot(n, v), 0.f);
            Float3 diffuse = make_float3(0.f), specular = make_float3(0.f);
            if_((nl > 0.f) & (intensity > 0.f), [&] {
                Float visible = map_visibility(_sun_map, _sun_view, p, n);
                diffuse = make_float3(1.f, .96f, .89f) * (intensity * nl * visible);
                Float3 h = (l + v) / max(length(l + v), 1e-6f);
                Float nh = max(dot(n, h), 0.f), vh = max(dot(v, h), 0.f);
                // Finite angular source width prevents singular mirror highlights.
                Float a = max(roughness * roughness, .0064f);
                Float a2 = a * a;
                Float denominator = nh * nh * (a2 - 1.f) + 1.f;
                Float distribution = a2 / max(probes::PI * denominator * denominator, 1e-8f);
                Float k = (roughness + 1.f) * (roughness + 1.f) * .125f;
                Float g = nv / max(nv * (1.f - k) + k, 1e-6f) *
                    nl / max(nl * (1.f - k) + k, 1e-6f);
                auto fresnel = f0 + (make_float3(1.f) - f0) * pow(1.f - vh, 5.f);
                specular = diffuse * fresnel * (distribution * g / max(4.f * nl * nv, 1e-5f));
            });
            return std::pair{diffuse, specular};
        }

        auto shade(lcompute::Float3 p, lcompute::Float3 n, lcompute::Float3 d,
            lcompute::Float3 color, lcompute::Float3 emission, lcompute::Float metallic,
            lcompute::Float material_roughness, lcompute::Float environment, lcompute::Float mirror, lcompute::Float sun)
        {
            using namespace lcompute;
            Float roughness = clamp(material_roughness * (1.f - mirror) + .04f * mirror, .04f, 1.f);
            Float metal = clamp(metallic, 0.f, 1.f);
            Float3 f0 = make_float3(.04f) * (1.f - metal) + color * metal;
            f0 += (make_float3(.85f) - f0) * mirror;
            Float nv = max(dot(n, -d), 0.f);
            auto r = normalize(d - 2.f * dot(d, n) * n);
            auto [irradiance, radiance] = indirect(p, n, r, roughness, environment, true);
            UInt x = min(cast<U>(nv * 64.f), 63u);
            UInt y = min(cast<U>(roughness * 64.f), 63u);
            auto lut = _lut->read(y * 64u + x);
            auto f = f0 + (make_float3(1.f) - f0) * pow(1.f - nv, 5.f);
            auto sky = sky_irradiance(p, n, environment);
            irradiance = max(irradiance, sky);
            auto kd = color * (1.f - metal) * (make_float3(1.f) - f);
            auto diffuse = kd * irradiance / probes::PI;
            auto [direct_diffuse, direct_specular] = direct_sun(p, n, -d, f0, roughness, sun);
            auto baseline = emission + kd * (sky + direct_diffuse) / probes::PI;
            return safe_radiance(emission + diffuse + kd * direct_diffuse / probes::PI +
                direct_specular + radiance * (f0 * lut.x + lut.y), safe_radiance(baseline, make_float3(0.f)));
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
        camera_z = uintBitsToFloat(0x7f800000u);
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
            _clear_visibility = _gpu.compile<2>([](ImageUInt image) {
                image.write(dispatch_id().xy(), make_uint4(probes::INVALID, 0x7f800000u, 0u, 0u));
            });
            auto shadow_size = luisa::make_uint2(SHADOW_SIZE);
            _sun_map = _gpu.create_image<uint32_t>(PixelStorage::INT2, shadow_size, 1u, false, true);
            _sky_map = _gpu.create_image<uint32_t>(PixelStorage::INT2, shadow_size, 1u, false, true);
            _sun_depth = _gpu.create_depth_buffer(DepthFormat::D32, shadow_size);
            _sky_depth = _gpu.create_depth_buffer(DepthFormat::D32, shadow_size);
            _raster = make_main(&_primary_visibility);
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
            stream << depth.clear(ortho_range > 0.f ? 1.f : 0.f)
                << _clear_visibility(visibility).dispatch(visibility.size());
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
            lcompute::Float3 origin, lcompute::Float3 dir)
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
            if_((result == INVALID) & (id != INVALID), [&] {
                auto exact = trace(_scene, origin, dir, 1e30f);
                distance = exact.first; result = exact.second;
            });
            return std::pair{distance, result};
        }

        CaptureShader make_capture(const lcompute::Image<uint32_t> *visibility_buffer)
        {
            using namespace lcompute;
            using namespace probes;
            return _gpu.compile<1>([&, visibility_buffer](UInt face, UInt side, Float environment, Float step, Float sun) {
                UInt index = dispatch_id().x;
                UInt i = index % (side * side);
                UInt capture_face = ite(face < 6u, face, index / (side * side));
                UInt2 xy = make_uint2(i % side, i / side);
                Float u = (cast<float>(xy.x) + .5f) * (2.f / cast<float>(side)) - 1.f;
                Float w = (cast<float>(xy.y) + .5f) * (2.f / cast<float>(side)) - 1.f;
                auto d = direction(capture_face, u, w);
                auto center = _scratch_meta->read(1u).xyz();
                Float t = 1e30f;
                UInt id = INVALID;
                if (visibility_buffer)
                {
                    auto key = _scratch_meta->read(0u).xyz();
                    if_(length(center - key) < step * .0001f, [&] {
                        auto v = (*visibility_buffer)->read(xy);
                        auto exact = resolved_hit(v.x, as<float>(v.y) * sqrt(1.f + u * u + w * w), center, d);
                        t = exact.first; id = exact.second;
                    }).else_([&] {
                        auto exact = trace(_scene, center, d, 1e30f);
                        t = exact.first; id = exact.second;
                    });
                }
                else
                {
                    auto exact = trace(_scene, center, d, 1e30f);
                    t = exact.first; id = exact.second;
                }
                Float3 radiance = make_float3(environment);
                Float depth = min(t, step * 8.f);
                if_(id != INVALID, [&] {
                    auto p = center + t * d;
                    auto n = normal(_scene, id, d);
                    auto mat = _scene.triangles->read(id * 5u + 3u);
                    auto albedo = base_color(_scene, id, p);
                    auto emission = _scene.triangles->read(id * 5u + 4u).xyz();
                    auto [irradiance, unused] = indirect(p, n, n, Float(1.f), Float(0.f), false);
                    auto sky = sky_irradiance(p, n, environment);
                    auto [direct_diffuse, ignored] = direct_sun(p, n, -d, make_float3(.04f), Float(1.f), sun);
                    radiance = emission + clamp(albedo, make_float3(0.f), make_float3(.96f)) *
                        (1.f - mat.w) * (max(irradiance, sky) + direct_diffuse) / PI;
                });
                _bootstrap->write(capture_face * side * side + i,
                    make_float4(safe_radiance(radiance, make_float3(environment)), depth));
            });
        }

        bool raster_capture(lcompute::Stream &stream, F3 p, U face, U side, float env, float step, float sun)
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
                1.f, std::max(step * .00005f, .0001f), side, side);
            stream << _raster_capture(face, side, env, step, sun).dispatch(side * side);
            return true;
        }

        MainShader make_main(const lcompute::Image<uint32_t> *visibility_buffer)
        {
            using namespace lcompute;
            using namespace probes;
            return _gpu.compile<2>([&, visibility_buffer](ImageFloat output, Float3 eye, Float3 forward,
                Float3 right, Float3 up, Float tan_fov, Float environment, Float mirror, UInt geometry_only, Float sun) {
                auto xy = dispatch_id().xy();
                auto size = dispatch_size().xy();
                Float sx = (2.f * (cast<float>(xy.x) + .5f) / cast<float>(size.x) - 1.f) *
                    cast<float>(size.x) / cast<float>(size.y);
                Float sy = 1.f - 2.f * (cast<float>(xy.y) + .5f) / cast<float>(size.y);
                auto d = normalize(forward + tan_fov * (sx * right + sy * up));
                Float t = 1e30f;
                UInt id = INVALID;
                if (visibility_buffer)
                {
                    auto v = (*visibility_buffer)->read(xy);
                    auto exact = resolved_hit(v.x, as<float>(v.y) / max(dot(d, forward), 1e-6f), eye, d);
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
                    auto n = normal(_scene, id, d);
                    auto color = _scene.triangles->read(id * 5u + 3u);
                    auto albedo = base_color(_scene, id, p);
                    auto mat = _scene.triangles->read(id * 5u + 4u);
                    if_(geometry_only != 0u, [&] {
                        rgb = albedo;
                    }).else_([&] {
                        rgb = shade(p, n, d, albedo, mat.xyz(), color.w, mat.w, environment, mirror, sun);
                    });
                });
                output.write(xy, make_float4(safe_radiance(rgb, make_float3(environment)), 1.f));
            });
        }

        static int wrap(int x) { return ((x % 4) + 4) % 4; }

        static U cascade(U physical)
        {
            U bank = physical / probes::CASCADE;
            return bank >= 3u ? bank - 3u : bank;
        }

        float spacing(U i) const { return _spacing * float(1u << (2u * cascade(i))); }

        F3 position(const std::array<int, 3> &k, float s) const
        {
            return luisa::make_float3((float(k[0]) + .5f) * s,
                (float(k[1]) + .5f) * s, (float(k[2]) + .5f) * s);
        }

        F3 center(U i) const { return position(_slots[i].wanted, spacing(i)); }

        void desired(const Frame &frame)
        {
            using namespace probes;
            for (U c = 0; c < 3u; ++c)
            {
                float s = spacing(c * CASCADE);
                // The entire far cascade is scene-anchored. Fine cascades lead the
                // camera by half a cell to capture the visible corridor in advance.
                F3 p = c == 2u ? _scene_center : frame.position + frame.forward * (s * .5f);
                int ox = int(std::floor(p.x / s - .5f)) - 1;
                int oy = int(std::floor(p.y / s - .5f)) - 1;
                int oz = int(std::floor(p.z / s - .5f)) - 1;
                for (int z = oz; z < oz + 4; ++z)
                    for (int y = oy; y < oy + 4; ++y)
                        for (int x = ox; x < ox + 4; ++x)
                        {
                            U i = c * CASCADE + wrap(x) + GRID * (wrap(y) + GRID * wrap(z));
                            _wanted[i] = {x, y, z};
                        }
            }
        }

        int resident(U logical) const
        {
            using namespace probes;
            if (_slots[logical].ready && _slots[logical].published == _wanted[logical])
                return int(logical);
            if (logical < 2u * CASCADE)
            {
                U alternate = logical + 3u * CASCADE;
                if (_slots[alternate].ready && _slots[alternate].published == _wanted[logical])
                    return int(alternate);
            }
            return -1;
        }

        bool select(const Frame &frame)
        {
            using namespace probes;
            if (_active >= 0) return true;
            float best = std::numeric_limits<float>::infinity();
            int chosen = -1;
            bool quick = false;
            U coarse = coarse_probes();
            bool global_turn = coarse < CASCADE && (++_selection_serial % 3u == 0u);
            for (U i = 0; i < COUNT; ++i)
            {
                int current = resident(i);
                bool missing = current < 0;
                U c = cascade(i);
                auto p = position(_wanted[i], spacing(i));
                auto delta = (p - frame.position) / spacing(i);
                float dist = delta.x * delta.x + delta.y * delta.y + delta.z * delta.z;
                float ahead = delta.x * frame.forward.x + delta.y * frame.forward.y +
                    delta.z * frame.forward.z;
                float score = dist - std::clamp(ahead, -2.f, 2.f) * .75f;
                if (missing)
                {
                    // Establish nearby lighting immediately while reserving enough
                    // work for a complete global fallback independent of movement.
                    if (c == 2u)
                    {
                        score = std::min(score, 20.f) - (coarse < 8u ? 5.f : 2.f);
                        if (global_turn) score -= 10000.f;
                    }
                    if (c == 0u) score -= 3.f;
                    score -= 100.f;
                }
                else
                {
                    auto &slot = _slots[U(current)];
                    uint64_t age = _clock - slot.stamp;
                    if (slot.quality >= 2u && age < 90u) continue;
                    score += slot.quality < 2u ? 0.f : 30.f;
                    score -= std::min(float(age) * .05f, 60.f);
                }
                if (score < best)
                {
                    best = score;
                    chosen = int(i);
                    quick = missing;
                }
            }
            if (chosen < 0) return false;
            U logical = U(chosen);
            int current = resident(logical);
            U target = current >= 0 ? U(current) : logical;
            if (current < 0 && logical < 2u * CASCADE)
            {
                U alternate = logical + 3u * CASCADE;
                if (_slots[target].ready && (!_slots[alternate].ready ||
                    _slots[alternate].stamp < _slots[target].stamp))
                    target = alternate;
            }
            _slots[target].wanted = _wanted[logical];
            _active = int(target);
            _quick = quick;
            _capture_side = quick ? 8u : (SIDE >> cascade(target));
            _stage = 0; _filter_offset = 0;
            return true;
        }

        void shadows(lcompute::Stream &stream)
        {
            if (_shadows_ready || !_static_raster) return;
            for (U i = 0; i < 2u; ++i)
            {
                const auto &v = i == 0u ? _sun_view : _sky_view;
                auto &image = i == 0u ? _sun_map : _sky_map;
                auto &depth = i == 0u ? _sun_depth : _sky_depth;
                draw(stream, image, depth, v.eye, v.forward, v.right, v.up,
                    v.span, .0001f, SHADOW_SIZE, SHADOW_SIZE, v.range);
            }
            _shadows_ready = true;
        }

        float advance(lcompute::Stream &stream, const Frame &frame)
        {
            using namespace probes;
            U i = U(_active);
            float step = spacing(i);
            U side = SIDE >> cascade(i), levels = LEVELS - cascade(i);
            if (_stage == 0u)
            {
                stream << _relocate(center(i), step).dispatch(1u);
                ++_stage;
                return .1f;
            }
            if (_stage <= 6u)
            {
                if (_quick)
                {
                    // Six low-resolution faces in one dispatch; publish a usable
                    // irradiance and reflection probe before full-quality refinement.
                    stream << _capture(6u, _capture_side, frame.environment, step, frame.sun)
                        .dispatch(6u * _capture_side * _capture_side);
                    _stage = 7u;
                    return .6f;
                }
                if (!frame.raster_capture || !raster_capture(stream, center(i), _stage - 1u,
                    _capture_side, frame.environment, step, frame.sun))
                    stream << _capture(_stage - 1u, _capture_side, frame.environment, step, frame.sun)
                        .dispatch(_capture_side * _capture_side);
                ++_stage;
                return frame.raster_capture && _static_raster ? 3.f :
                    std::max(.25f, float(_capture_side * _capture_side) / 1024.f);
            }
            if (_stage == 7u)
            {
                stream << _expand(_capture_side, side).dispatch(6u * side * side);
                ++_stage;
                return .2f;
            }
            if (_stage < 7u + levels)
            {
                U level = _stage - 7u, w = side >> level;
                U count = std::min(_quick ? 8192u : 1024u, 6u * w * w - _filter_offset);
                stream << _filter(level, side, _filter_offset, _quick ? 8u : 64u).dispatch(count);
                _filter_offset += count;
                if (_filter_offset == 6u * w * w)
                {
                    _filter_offset = 0;
                    ++_stage;
                }
                return std::max(.1f, float(count) * (_quick ? 8.f : 64.f) / 65536.f);
            }
            if (_stage == 7u + levels)
            {
                stream << _project(_capture_side).dispatch(9u * ((6u * _capture_side * _capture_side + 31u) / 32u))
                    << _reduce_sh(_capture_side).dispatch(9u);
                ++_stage;
                return .4f;
            }
            // A complete cube, visibility data, irradiance and all mip levels
            // become visible together. The previous bank remains readable.
            float blend = _slots[i].quality == 1u ? .8f : .45f;
            stream << _publish(i, side, blend).dispatch(8u * side * side - 2u)
                << _publish_meta(i, side).dispatch(1u);
            auto &slot = _slots[i];
            slot.ready = true; slot.published = slot.wanted; slot.stamp = _clock;
            slot.quality = _quick ? 1u : 2u;
            _active = -1; _stage = 0; _filter_offset = 0;
            return .2f;
        }

        static int64_t now_ns()
        {
            return std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        }

        void update(lcompute::Stream &stream, const Frame &frame)
        {
            using namespace probes;
            ++_clock;
            desired(frame);
            if (_update_fence)
            {
                if (!_update_event.is_completed(_update_fence) ||
                    _batch_end_ns.load(std::memory_order_acquire) == 0)
                {
                    _work_credit = std::max(.25f, _work_credit * .8f);
                    return;
                }
                auto begin = _batch_begin_ns.load(std::memory_order_acquire);
                auto end = _batch_end_ns.load(std::memory_order_acquire);
                if (begin > 0 && end > begin)
                {
                    _batch_ms = float(end - begin) * 1e-6f;
                    float ratio = std::clamp(frame.probe_budget_ms / std::max(_batch_ms, .1f), .5f, 1.3f);
                    _work_credit = std::clamp(_work_credit * (.75f + .25f * ratio), .25f, 4.f);
                }
                else
                {
                    _batch_ms = std::chrono::duration<float, std::milli>(
                        std::chrono::steady_clock::now() - _batch_start).count();
                }
                _update_fence = 0u;
            }
            shadows(stream);
            if (!_initialized)
            {
                stream << _build_lut().dispatch(64u * 64u);
                _initialized = true;
            }
            if (_environment != frame.environment || _sun != frame.sun)
            {
                stream << _clear().dispatch(PHYSICAL_COUNT);
                for (auto &slot : _slots) { slot.ready = false; slot.quality = 0u; }
                _active = -1; _stage = 0; _filter_offset = 0;
                _environment = frame.environment; _sun = frame.sun;
            }
            // The budget is an adaptive work estimate, not a blocking GPU timer.
            // Backpressure guarantees at most one outstanding update batch.
            float credit = std::clamp(frame.probe_budget_ms * _work_credit, .25f, 12.f);
            if (ready_probes() < 12u)
                credit = std::min(12.f, credit * 1.2f);
            U operations = 0u;
            if (!select(frame)) return;
            _batch_start = std::chrono::steady_clock::now();
            _batch_begin_ns.store(0, std::memory_order_relaxed);
            _batch_end_ns.store(0, std::memory_order_relaxed);
            stream << luisa::move_only_function<void()>{[this] {
                _batch_begin_ns.store(now_ns(), std::memory_order_release);
            }};
            while (operations < 32u && credit > 0.f && select(frame))
            {
                bool expensive = !_quick && _stage >= 1u && _stage <= 6u &&
                    frame.raster_capture && bool(_static_raster);
                credit -= advance(stream, frame);
                ++operations;
                // Full scene raster captures are indivisible. Never schedule
                // two such draws in one update batch.
                if (expensive) break;
            }
            stream << luisa::move_only_function<void()>{[this] {
                _batch_end_ns.store(now_ns(), std::memory_order_release);
            }};
            auto signal = _update_event.signal();
            _update_fence = signal.fence;
            stream << std::move(signal);
        }

    public:
        ProbeGI(lcompute::Device &gpu, const GpuScene &scene, luisa::uint2 resolution)
            : _gpu(gpu), _scene(scene),
              _spacing(std::max(scene.extent / 32.f, .25f)),
              _scene_center((scene.scene_min + scene.scene_max) * .5f)
        {
            using namespace probes;
            _atlas = gpu.create_buffer<F4>(ATLAS_TEXELS);
            _metadata = gpu.create_buffer<F4>(PHYSICAL_COUNT * 4u);
            _coefficients = gpu.create_buffer<F4>(PHYSICAL_COUNT * 9u);
            _scratch = gpu.create_buffer<F4>(TEXELS);
            _bootstrap = gpu.create_buffer<F4>(6u * SIDE * SIDE);
            _scratch_sh = gpu.create_buffer<F4>(9u);
            _sh_partial = gpu.create_buffer<F4>(9u * ((6u * SIDE * SIDE + 31u) / 32u));
            _scratch_meta = gpu.create_buffer<F4>(2u);
            _lut = gpu.create_buffer<F4>(64u * 64u);
            _update_event = gpu.create_event();
            _sun_view = light_view(luisa::make_float3(-.45f, -.82f, -.35f));
            _sky_view = light_view(luisa::make_float3(0.f, -1.f, 0.f));
            init_raster(resolution);
            compile();
        }

        const char *name() const override { return "Parallax cubemap GI"; }

        U ready_probes() const override
        {
            U count = 0u;
            for (U i = 0; i < probes::COUNT; ++i) count += resident(i) >= 0;
            return count;
        }

        U capacity_probes() const override { return probes::COUNT; }

        U coarse_probes() const override
        {
            U count = 0u;
            for (U i = 2u * probes::CASCADE; i < probes::COUNT; ++i)
                count += resident(i) >= 0;
            return count;
        }

        U cached_probes() const override
        {
            U count = 0u;
            for (const auto &slot : _slots) count += slot.ready;
            return count > ready_probes() ? count - ready_probes() : 0u;
        }

        float probe_batch_ms() const override { return _batch_ms; }
        bool raster_probes() const override { return bool(_static_raster); }

        bool render(lcompute::Stream &stream, const Frame &frame, Image &output) override
        {
            if (!frame.geometry_only)
            {
                update(stream, frame);
                if (_initialized) stream << _fade().dispatch(probes::PHYSICAL_COUNT);
            }
            bool raster = frame.raster && _static_raster && _raster;
            if (raster)
            {
                auto size = output.size();
                draw(stream, _primary_visibility, _primary_depth, frame.position,
                    frame.forward, frame.right, frame.up, frame.tan_half_fov, .0001f, size.x, size.y);
            }
            auto &shader = raster ? _raster : _main;
            stream << shader(output, frame.position, frame.forward, frame.right, frame.up,
                frame.tan_half_fov, frame.environment, frame.reflectivity, U(frame.geometry_only), frame.sun).dispatch(output.size());
            return true;
        }
    };
}
