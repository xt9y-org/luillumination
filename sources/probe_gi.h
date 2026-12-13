#pragma once

#include <array>
#include <cmath>
#include <limits>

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
        static constexpr uint32_t ATLAS_TEXELS = CASCADE * (32766u + 8190u + 2046u);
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

        static auto atlas_base(UInt slot)
        {
            UInt cascade = slot / CASCADE;
            UInt stride = 8u * (SIDE >> cascade) * (SIDE >> cascade) - 2u;
            UInt start = ite(cascade == 0u, 0u, ite(cascade == 1u,
                CASCADE * 32766u, CASCADE * (32766u + 8190u)));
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
        using CaptureShader = lcompute::Shader1D<U, U, float, float>;
        using MainShader = lcompute::Shader2D<Image, F3, F3, F3, F3, float, float, float>;

        struct Slot {
            std::array<int, 3> wanted{}, published{};
            bool ready = false;
            uint64_t stamp = 0;
        };

        lcompute::Device &_gpu;
        const GpuScene &_scene;
        float _spacing;
        B4 _atlas, _metadata, _coefficients, _scratch, _scratch_sh, _scratch_meta, _lut, _sh_partial;
        S1 _clear, _build_lut;
        lcompute::Shader1D<F3, float> _relocate;
        CaptureShader _capture, _raster_capture;
        nanite_renderer *_capture_renderer = nullptr;
        lcompute::Shader1D<U, U, U> _filter;
        lcompute::Shader1D<U, U> _publish;
        lcompute::Shader1D<U> _project, _reduce_sh;
        MainShader _main, _raster;
        std::array<Slot, probes::COUNT> _slots{};
        int _active = -1;
        U _stage = 0, _filter_offset = 0;
        uint64_t _clock = 0;
        float _environment = -1.f;
        bool _initialized = false;

        auto visibility(lcompute::UInt slot, lcompute::Float3 p, lcompute::Float3 n)
        {
            using namespace lcompute;
            using namespace probes;
            auto meta = _metadata->read(slot * 4u + 1u);
            auto delta = p + n * (meta.w * .025f) - meta.xyz();
            Float distance = length(delta);
            auto d = delta / max(distance, 1e-6f);
            UInt side = SIDE >> (slot / CASCADE);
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
            UInt side = SIDE >> (slot / CASCADE);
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
            UInt last = LEVELS - 1u - slot / CASCADE;
            Float mip = clamp(roughness, 0.f, 1.f) * cast<float>(last);
            UInt l = cast<U>(floor(mip));
            UInt h = min(l + 1u, last);
            auto a = sample(_atlas, base, side, side >> l, d).xyz();
            auto b = sample(_atlas, base, side, side >> h, d).xyz();
            return a + (b - a) * (mip - cast<float>(l));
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
                    auto expected = (make_float3(cast<float>(xyz.x), cast<float>(xyz.y),
                        cast<float>(xyz.z)) + .5f) * step;
                    Float w = ite(x == 1, frac.x, 1.f - frac.x) *
                        ite(y == 1, frac.y, 1.f - frac.y) *
                        ite(z == 1, frac.z, 1.f - frac.z);
                    if_((key.w > .5f) & (length(key.xyz() - expected) < step * .01f) &
                        (w > 1e-5f), [&] {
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
                        sum += max(e, make_float3(0.f)) * w;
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
                    remaining -= blend;
                }).else_([&] {
                    // A populated, fully occluded neighborhood contributes no light.
                    remaining *= 1.f - clamp(spatial, 0.f, 1.f);
                });
            }
            diffuse += make_float3(environment * PI * remaining);
            if (specular) reflected += make_float3(environment * remaining);
            return std::pair{diffuse, reflected};
        }

        void compile()
        {
            using namespace lcompute;
            using namespace probes;
            _clear = _gpu.compile<1>([&] {
                _metadata->write(dispatch_id().x * 4u, make_float4(0.f));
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

            _filter = _gpu.compile<1>([&](UInt level, UInt side, UInt start) {
                UInt width = side >> level;
                UInt i = start + dispatch_id().x;
                UInt face = i / (width * width), pixel = i % (width * width);
                auto n = direction(face,
                    (cast<float>(pixel % width) + .5f) * 2.f / cast<float>(width) - 1.f,
                    (cast<float>(pixel / width) + .5f) * 2.f / cast<float>(width) - 1.f);
                Float rough = cast<float>(level) / log2(cast<float>(side));
                Float3 sum = make_float3(0.f);
                Float weight = 0.f;
                for (auto j : dynamic_range(64u))
                {
                    auto h = ggx(n, rough, (cast<float>(j) + .5f) / 64.f, radical_inverse(j));
                    auto l = normalize(2.f * dot(n, h) * h - n);
                    Float nl = max(dot(n, l), 0.f);
                    if_(nl > 0.f, [&] {
                        sum += sample(_scratch, UInt(0u), side, side, l).xyz() * nl;
                        weight += nl;
                    });
                }
                _scratch->write(offset(side, width) + i, make_float4(sum / max(weight, 1e-6f), 0.f));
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
                        value += _scratch->read(t).xyz() * (sh(j, direction(face, u, v)) * solid);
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

            _publish = _gpu.compile<1>([&](UInt slot, UInt side) {
                UInt i = dispatch_id().x;
                _atlas->write(atlas_base(slot) + i, _scratch->read(i));
                if_(i < 9u, [&] {
                    _coefficients->write(slot * 9u + i, _scratch_sh->read(i));
                });
                if_(i == 0u, [&] {
                    auto key = _scratch_meta->read(0u);
                    auto p = _scratch_meta->read(1u);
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
                    _metadata->write(slot * 4u + 3u, make_float4(hi, 0.f));
                });
            });

            _main = make_main(nullptr);
        }

        auto shade(lcompute::Float3 p, lcompute::Float3 n, lcompute::Float3 d,
            lcompute::Float3 color, lcompute::Float3 emission, lcompute::Float metallic,
            lcompute::Float material_roughness, lcompute::Float environment, lcompute::Float mirror)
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
            auto diffuse = color * (1.f - metal) * (make_float3(1.f) - f) * irradiance / probes::PI;
            return emission + diffuse + radiance * (f0 * lut.x + lut.y);
        }

        CaptureShader make_capture(const Visibility *visibility_buffer)
        {
            using namespace lcompute;
            using namespace probes;
            const auto v = visibility_buffer ? *visibility_buffer : Visibility{};
            return _gpu.compile<1>([&, v](UInt face, UInt side, Float environment, Float step) {
                UInt i = dispatch_id().x;
                Float u = (cast<float>(i % side) + .5f) * (2.f / cast<float>(side)) - 1.f;
                Float w = (cast<float>(i / side) + .5f) * (2.f / cast<float>(side)) - 1.f;
                auto d = direction(face, u, w);
                auto center = _scratch_meta->read(1u).xyz();
                Float3 p = center, n = d, color = make_float3(0.f), emission = make_float3(0.f);
                Float metal = 0.f, depth = step * 8.f;
                Bool hit = false;
                if (v.id)
                {
                    // Raster capture is exact at the near resolution. Relocated probes
                    // and missing streamed geometry use the independent exact BVH.
                    auto key = _scratch_meta->read(0u).xyz();
                    if_(length(center - key) < step * .0001f, [&] {
                        UInt x = min((i % side) * SIDE / side + SIDE / side / 2u, SIDE - 1u);
                        UInt y = min((i / side) * SIDE / side + SIDE / side / 2u, SIDE - 1u);
                        UInt index = y * SIDE + x;
                        UInt id = (*v.id)->read(index);
                        if_(id != INVALID, [&] {
                            auto cluster = (*v.clusters)->read(id / 128u);
                            auto info = (*v.info)->read(id / 128u);
                            UInt slot = (*v.table)->read(cluster.x);
                            if_(slot != INVALID, [&] {
                                UInt base = (slot + cluster.y) * 256u;
                                UInt packed = (*v.pool)->read(base + id % 128u).w;
                                auto r0 = (*v.transforms)->read(info.y * 3u);
                                auto r1 = (*v.transforms)->read(info.y * 3u + 1u);
                                auto r2 = (*v.transforms)->read(info.y * 3u + 2u);
                                auto vertex = [&](U corner) {
                                    auto bits = (*v.pool)->read(base + ((packed >> (corner * 8u)) & 255u));
                                    auto q = make_float3(as<float>(bits.x), as<float>(bits.y), as<float>(bits.z));
                                    return make_float3(dot(r0.xyz(), q) + r0.w,
                                        dot(r1.xyz(), q) + r1.w, dot(r2.xyz(), q) + r2.w);
                                };
                                auto a = vertex(0u), b = vertex(1u), c = vertex(2u);
                                // For coarse captures, intersect the actual requested
                                // direction with the raster triangle plane.
                                n = normalize(cross(b - a, c - a));
                                Float den = dot(n, d);
                                if_(abs(den) > 1e-6f, [&] {
                                    Float t = dot(n, a - center) / den;
                                    if_(t > 1e-5f, [&] {
                                        p = center + t * d;
                                        auto e0 = b - a, e1 = c - a, e2 = p - a;
                                        Float aa = dot(e0, e0), ab = dot(e0, e1), bb = dot(e1, e1);
                                        Float det = aa * bb - ab * ab;
                                        Float bu = (bb * dot(e0, e2) - ab * dot(e1, e2)) / max(det, 1e-20f);
                                        Float bv = (aa * dot(e1, e2) - ab * dot(e0, e2)) / max(det, 1e-20f);
                                        if_((bu >= -.001f) & (bv >= -.001f) & (bu + bv <= 1.001f), [&] {
                                            depth = min(t, step * 8.f);
                                            if_(den > 0.f, [&] { n = -n; });
                                            color = (*v.colors)->read(info.y).xyz();
                                            if_(info.w < _scene.material_count, [&] {
                                                emission = _scene.materials->read(info.w * 2u).xyz();
                                                metal = _scene.materials->read(info.w * 2u + 1u).x;
                                            });
                                            hit = true;
                                        });
                                    });
                                });
                            });
                        });
                    });
                }
                if_(!hit, [&] {
                    auto [t, id] = trace(_scene, center, d, 1e30f);
                    if_(id != INVALID, [&] {
                        p = center + t * d;
                        n = normal(_scene, id, d);
                        auto mat = _scene.triangles->read(id * 5u + 3u);
                        color = mat.xyz(); metal = mat.w;
                        emission = _scene.triangles->read(id * 5u + 4u).xyz();
                        depth = min(t, step * 8.f);
                        hit = true;
                    });
                });
                Float3 radiance = make_float3(environment);
                if_(hit, [&] {
                    auto [irradiance, unused] = indirect(p, n, n, Float(1.f), Float(0.f), false);
                    radiance = emission + clamp(color, make_float3(0.f), make_float3(.96f)) *
                        (1.f - metal) * irradiance / PI;
                });
                _scratch->write(face * side * side + i, make_float4(radiance, depth));
            });
        }

        bool raster_capture(lcompute::Stream &stream, F3 p, U face, U side, float env, float step)
        {
            if (!_capture_renderer || !_raster_capture) return false;
            static constexpr float forward[6][3] = {
                {1,0,0}, {-1,0,0}, {0,1,0}, {0,-1,0}, {0,0,1}, {0,0,-1}
            };
            static constexpr float right[6][3] = {
                {0,0,-1}, {0,0,1}, {1,0,0}, {1,0,0}, {1,0,0}, {-1,0,0}
            };
            static constexpr float up[6][3] = {
                {0,1,0}, {0,1,0}, {0,0,-1}, {0,0,1}, {0,1,0}, {0,1,0}
            };
            nanite_camera view{};
            view.position[0] = p.x; view.position[1] = p.y; view.position[2] = p.z;
            std::copy_n(forward[face], 3u, view.forward);
            std::copy_n(right[face], 3u, view.right);
            std::copy_n(up[face], 3u, view.up);
            view.near_plane = std::max(step * .00005f, .0001f);
            view.tan_half_fov_y = 1.f;
            if (!nanite_render(_capture_renderer, &view))
            {
                _capture_renderer = nullptr;
                return false;
            }
            stream << _raster_capture(face, side, env, step).dispatch(side * side);
            if (!nanite_service(_capture_renderer)) _capture_renderer = nullptr;
            return true;
        }

        MainShader make_main(const Visibility *visibility_buffer)
        {
            using namespace lcompute;
            using namespace probes;
            // The bindings are fixed when the raster visibility buffers are installed.
            const auto v = visibility_buffer ? *visibility_buffer : Visibility{};
            return _gpu.compile<2>([&, v](ImageFloat output, Float3 eye, Float3 forward,
                Float3 right, Float3 up, Float tan_fov, Float environment, Float mirror) {
                auto xy = dispatch_id().xy();
                auto size = dispatch_size().xy();
                Float sx = (2.f * (cast<float>(xy.x) + .5f) / cast<float>(size.x) - 1.f) *
                    cast<float>(size.x) / cast<float>(size.y);
                Float sy = 1.f - 2.f * (cast<float>(xy.y) + .5f) / cast<float>(size.y);
                auto d = normalize(forward + tan_fov * (sx * right + sy * up));
                Float3 rgb = make_float3(environment);
                if (v.id)
                {
                    UInt index = xy.y * size.x + xy.x;
                    UInt id = (*v.id)->read(index);
                    if_(id != INVALID, [&] {
                        auto cluster = (*v.clusters)->read(id / 128u);
                        auto info = (*v.info)->read(id / 128u);
                        UInt slot = (*v.table)->read(cluster.x);
                        if_(slot != INVALID, [&] {
                            UInt base = (slot + cluster.y) * 256u;
                            UInt packed = (*v.pool)->read(base + id % 128u).w;
                            auto r0 = (*v.transforms)->read(info.y * 3u);
                            auto r1 = (*v.transforms)->read(info.y * 3u + 1u);
                            auto r2 = (*v.transforms)->read(info.y * 3u + 2u);
                            auto vertex = [&](U corner) {
                                auto bits = (*v.pool)->read(base + ((packed >> (corner * 8u)) & 255u));
                                auto p = make_float3(as<float>(bits.x), as<float>(bits.y), as<float>(bits.z));
                                return make_float3(dot(r0.xyz(), p) + r0.w,
                                    dot(r1.xyz(), p) + r1.w, dot(r2.xyz(), p) + r2.w);
                            };
                            auto a = vertex(0u), b = vertex(1u), c = vertex(2u);
                            Float3 n = normalize(cross(b - a, c - a));
                            if_(dot(n, d) > 0.f, [&] { n = -n; });
                            Float depth = as<float>((*v.depth)->read(index));
                            auto p = eye + d * (depth / max(dot(d, forward), 1e-6f));
                            auto color = (*v.colors)->read(info.y).xyz();
                            Float4 mat = make_float4(0.f, 0.f, 0.f, 1.f);
                            Float metal = 0.f;
                            if_(info.w < _scene.material_count, [&] {
                                mat = _scene.materials->read(info.w * 2u);
                                metal = _scene.materials->read(info.w * 2u + 1u).x;
                            });
                            rgb = shade(p, n, d, color, mat.xyz(), metal, mat.w, environment, mirror);
                        });
                    });
                }
                else
                {
                    auto [t, id] = trace(_scene, eye, d, 1e30f);
                    if_(id != INVALID, [&] {
                        auto p = eye + d * t;
                        auto n = normal(_scene, id, d);
                        auto color = _scene.triangles->read(id * 5u + 3u);
                        auto mat = _scene.triangles->read(id * 5u + 4u);
                        rgb = shade(p, n, d, color.xyz(), mat.xyz(), color.w, mat.w, environment, mirror);
                    });
                }
                output.write(xy, make_float4(rgb, 1.f));
            });
        }

        static int wrap(int x) { return ((x % 4) + 4) % 4; }

        float spacing(U i) const { return _spacing * float(1u << (2u * (i / probes::CASCADE))); }

        F3 center(U i) const
        {
            const auto &k = _slots[i].wanted;
            float s = spacing(i);
            return luisa::make_float3((float(k[0]) + .5f) * s,
                (float(k[1]) + .5f) * s, (float(k[2]) + .5f) * s);
        }

        void select(F3 camera)
        {
            using namespace probes;
            for (U c = 0; c < 3u; ++c)
            {
                float s = spacing(c * CASCADE);
                int ox = int(std::floor(camera.x / s - .5f)) - 1;
                int oy = int(std::floor(camera.y / s - .5f)) - 1;
                int oz = int(std::floor(camera.z / s - .5f)) - 1;
                for (int z = oz; z < oz + 4; ++z)
                    for (int y = oy; y < oy + 4; ++y)
                        for (int x = ox; x < ox + 4; ++x)
                        {
                            U i = c * CASCADE + wrap(x) + GRID * (wrap(y) + GRID * wrap(z));
                            auto &slot = _slots[i];
                            std::array<int, 3> key{x, y, z};
                            if (slot.wanted != key)
                            {
                                slot.wanted = key;
                                if (_active == int(i)) { _active = -1; _stage = 0; _filter_offset = 0; }
                            }
                        }
            }
            if (_active >= 0) return;
            float best = std::numeric_limits<float>::infinity();
            for (U i = 0; i < COUNT; ++i)
            {
                auto &slot = _slots[i];
                auto p = center(i);
                float s = spacing(i);
                float x = (p.x - camera.x) / s, y = (p.y - camera.y) / s, z = (p.z - camera.z) / s;
                float distance = x * x + y * y + z * z;
                bool fresh = slot.ready && slot.wanted == slot.published;
                float score = distance + (fresh ? 100.f : 0.f) -
                    (fresh ? std::min(float(_clock - slot.stamp) * .03f, 90.f) : 0.f);
                // Favor the coarsest fallback while the cache is initially empty.
                if (!fresh) score -= float(i / CASCADE) * .4f;
                if (score < best) { best = score; _active = int(i); }
            }
            _stage = 0; _filter_offset = 0;
        }

        void update(lcompute::Stream &stream, const Frame &frame)
        {
            using namespace probes;
            if (!_initialized)
            {
                stream << _build_lut().dispatch(64u * 64u);
                _initialized = true;
            }
            if (_environment != frame.environment)
            {
                stream << _clear().dispatch(COUNT);
                for (auto &slot : _slots) slot.ready = false;
                _active = -1; _stage = 0;
                _environment = frame.environment;
            }
            ++_clock;
            select(frame.position);
            U i = U(_active);
            float s = spacing(i);
            U side = SIDE >> (i / CASCADE);
            U levels = LEVELS - i / CASCADE;
            // One bounded stage per frame, no host readbacks or synchronization.
            if (_stage == 0u)
                stream << _relocate(center(i), s).dispatch(1u);
            else if (_stage <= 6u)
            {
                if (!frame.raster_capture || !raster_capture(stream, center(i), _stage - 1u,
                    side, frame.environment, s))
                    stream << _capture(_stage - 1u, side, frame.environment, s).dispatch(side * side);
            }
            else if (_stage < 6u + levels)
            {
                U level = _stage - 6u, w = side >> level;
                U count = std::min(1024u, 6u * w * w - _filter_offset);
                stream << _filter(level, side, _filter_offset).dispatch(count);
                _filter_offset += count;
                if (_filter_offset < 6u * w * w) return;
                _filter_offset = 0;
            }
            else if (_stage == 6u + levels)
                stream << _project(side).dispatch(9u * ((6u * side * side + 31u) / 32u))
                    << _reduce_sh(side).dispatch(9u);
            else
            {
                stream << _publish(i, side).dispatch(8u * side * side - 2u);
                auto &slot = _slots[i];
                slot.ready = true; slot.published = slot.wanted; slot.stamp = _clock;
                _active = -1; _stage = 0;
                return;
            }
            ++_stage;
        }

    public:
        ProbeGI(lcompute::Device &gpu, const GpuScene &scene)
            : _gpu(gpu), _scene(scene),
              _spacing(std::max(scene.extent / 32.f, .25f))
        {
            using namespace probes;
            _atlas = gpu.create_buffer<F4>(ATLAS_TEXELS);
            _metadata = gpu.create_buffer<F4>(COUNT * 4u);
            _coefficients = gpu.create_buffer<F4>(COUNT * 9u);
            _scratch = gpu.create_buffer<F4>(TEXELS);
            _scratch_sh = gpu.create_buffer<F4>(9u);
            _sh_partial = gpu.create_buffer<F4>(9u * ((6u * SIDE * SIDE + 31u) / 32u));
            _scratch_meta = gpu.create_buffer<F4>(2u);
            _lut = gpu.create_buffer<F4>(64u * 64u);
            compile();
        }

        const char *name() const override { return "Parallax cubemap GI"; }

        U ready_probes() const override
        {
            U count = 0u;
            for (const auto &slot : _slots)
                count += slot.ready && slot.wanted == slot.published;
            return count;
        }

        U capacity_probes() const override { return probes::COUNT; }
        bool raster_probes() const override { return _capture_renderer != nullptr; }

        void set_visibility(const Visibility &visibility_buffer) override
        {
            if (!_raster) _raster = make_main(&visibility_buffer);
        }

        void set_capture(nanite_renderer *renderer, const Visibility &visibility_buffer) override
        {
            if (renderer && !_raster_capture)
            {
                _raster_capture = make_capture(&visibility_buffer);
                _capture_renderer = renderer;
            }
        }

        bool render(lcompute::Stream &stream, const Frame &frame, Image &output) override
        {
            update(stream, frame);
            auto &shader = frame.raster && _raster ? _raster : _main;
            stream << shader(output, frame.position, frame.forward, frame.right, frame.up,
                frame.tan_half_fov, frame.environment, frame.reflectivity).dispatch(output.size());
            return true;
        }
    };
}
