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

    class CubemapReflections final : public Experiment
    {
    private:
        using F4 = luisa::float4;
        using F3 = luisa::float3;
        using U = uint32_t;
        using Image = lcompute::Image<float>;
        using B4 = lcompute::Buffer<F4>;
        using S1 = lcompute::Shader1D<>;
        using CaptureShader = lcompute::Shader1D<U, F3, float, float>;
        using MainShader = lcompute::Shader2D<Image, F3, F3, F3, F3,
            float, float, float, U, float, float, U, U, U>;

        lcompute::Device &_gpu;
        const GpuScene &_scene;
        F3 _scene_center;
        struct LightView { F3 eye, forward, right, up; float span, range; };
        LightView _sun_view{};
        static constexpr U SHADOW_SIZE = 2048u;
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
        lcompute::Image<uint32_t> _primary_visibility, _cube_visibility, _sun_map;
        lcompute::DepthBuffer _primary_depth, _cube_depth, _sun_depth;
        std::unique_ptr<lcompute::NativeRasterShader> _static_raster;

        struct Probe {
            F3 origin{}, lo{}, hi{};
            bool ready = false;
        };
        std::array<Probe, probes::COUNT> _probes{};
        Probe _pending{};
        U _active = 0u, _face = 0u, _source_level = 1u, _level = 1u, _offset = 0u;
        U _capture_serial = 0u, _remove_serial = 0u, _assignment_serial = 0u, _rebake_serial = 0u;
        bool _initialized = false, _baking = false, _shadows_ready = false;
        float _capture_env = .3f, _capture_sun = 2.f;
        bool _capture_raster = false;

        // The proxy box and capture location are independent. The ray is
        // intersected in world space; no camera-centred movement or depth warping.
        auto lookup(lcompute::UInt slot, lcompute::Float3 p, lcompute::Float3 r,
            lcompute::Float roughness, lcompute::Bool corrected)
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
            Float mip = clamp(roughness, 0.f, 1.f) * float(LEVELS - 1u);
            UInt a = cast<U>(floor(mip)), b = min(a + 1u, LEVELS - 1u);
            UInt base = slot * TEXELS;
            auto x = sample(_atlas, base, UInt(SIDE), SIDE >> a, d).xyz();
            auto y = sample(_atlas, base, UInt(SIDE), SIDE >> b, d).xyz();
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
            if_(_metadata->read(slot * 3u).w > .5f, [&] {
                result = lookup(slot, p, r, roughness, corrected);
            });
            return result;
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

        // Constant ambient is only a visible baseline, not a GI approximation
        // or a recursively captured lighting contribution.
        auto direct_surface(lcompute::Float3 p, lcompute::Float3 n, lcompute::Float3 d,
            lcompute::Float3 color, lcompute::Float3 emission, lcompute::Float metal,
            lcompute::Float rough, lcompute::Float environment, lcompute::Float sun)
        {
            using namespace lcompute;
            auto f0 = make_float3(.04f) * (1.f - metal) + color * metal;
            auto [diffuse, spec] = direct_sun(p, n, -d, f0, rough, sun);
            return safe_radiance(emission + color * (1.f - metal) *
                (make_float3(environment * .22f) + diffuse / probes::PI) + spec,
                make_float3(0.f));
        }

        auto shade(lcompute::UInt triangle, lcompute::Float3 p, lcompute::Float3 n, lcompute::Float3 d,
            lcompute::Float3 color, lcompute::Float3 emission, lcompute::Float metal,
            lcompute::Float environment, lcompute::Float mirror, lcompute::Float rough,
            lcompute::Float sun, lcompute::UInt mode, lcompute::Bool corrected)
        {
            using namespace lcompute;
            auto r = normalize(d - 2.f * dot(d, n) * n);
            auto reflected = environment_reflection(triangle, p, r, rough, environment, corrected);
            Float3 f0 = make_float3(.04f) * (1.f - metal) + color * metal;
            f0 += (make_float3(.98f) - f0) * mirror;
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
            auto f = f0 + (make_float3(1.f) - f0) * pow(1.f - nv, 5.f);
            auto [direct, spec] = direct_sun(p, n, -d, f0, max(rough, .04f), sun);
            auto kd = color * (1.f - metal) * (make_float3(1.f) - f);
            auto rgb = emission + kd * (make_float3(environment * .22f) +
                direct / probes::PI) + spec + reflected * (f0 * lut.x + lut.y);
            return safe_radiance(ite(mode == 1u, reflected, rgb), make_float3(0.f));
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
            auto shadow_size = luisa::make_uint2(SHADOW_SIZE);
            _sun_map = _gpu.create_image<uint32_t>(PixelStorage::INT2, shadow_size, 1u, false, true);
            _sun_depth = _gpu.create_depth_buffer(DepthFormat::D32, shadow_size);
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
            return _gpu.compile<1>([&, visibility_buffer](UInt face, Float3 center, Float environment, Float sun) {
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
                Float3 rgb = make_float3(environment);
                if_(id != INVALID, [&] {
                    auto p = center + t * d;
                    auto n = normal(_scene, id, d);
                    auto material = _scene.triangles->read(id * 5u + 3u);
                    auto emission = _scene.triangles->read(id * 5u + 4u);
                    rgb = direct_surface(p, n, d, base_color(_scene, id, p),
                        emission.xyz(), material.w, emission.w, environment, sun);
                });
                _scratch->write(face * SIDE * SIDE + i, make_float4(rgb, 1.f));
                _source->write(face * SIDE * SIDE + i, make_float4(rgb, 1.f));
            });
        }

        bool raster_capture(lcompute::Stream &stream, F3 p, U face, float env, float sun)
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
            stream << _raster_capture(face, p, env, sun).dispatch(probes::SIDE * probes::SIDE);
            return true;
        }

        MainShader make_main(const lcompute::Image<uint32_t> *visibility_buffer)
        {
            using namespace lcompute;
            using namespace probes;
            return _gpu.compile<2>([&, visibility_buffer](ImageFloat output, Float3 eye,
                Float3 forward, Float3 right, Float3 up, Float tan_fov, Float environment,
                Float mirror, UInt mode, Float sun, Float roughness, UInt corrected, UInt selected, UInt override_roughness) {
                auto xy = dispatch_id().xy();
                auto size = dispatch_size().xy();
                Float2 uv = (make_float2(cast<float>(xy.x), cast<float>(xy.y)) + .5f) /
                    make_float2(cast<float>(size.x), cast<float>(size.y));
                Float3 rgb = make_float3(environment);
                if_(mode == 3u, [&] {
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
                        auto exact = resolved_hit(v.x, as<float>(v.y) / max(dot(d, forward), 1e-6f), eye, d);
                        id = exact.second; t = exact.first;
                    }
                    else
                    {
                        auto exact = trace(_scene, eye, d, 1e30f);
                        t = exact.first; id = exact.second;
                    }
                    if_(id != INVALID, [&] {
                        auto p = eye + d * t;
                        auto n = normal(_scene, id, d);
                        auto color = _scene.triangles->read(id * 5u + 3u);
                        auto albedo = base_color(_scene, id, p);
                        auto mat = _scene.triangles->read(id * 5u + 4u);
                        if_(mode == 2u, [&] { rgb = albedo; }).else_([&] {
                            Float rough = ite(override_roughness != 0u, roughness, mat.w);
                            rgb = shade(id, p, n, d, albedo, mat.xyz(), color.w, environment,
                                mirror, clamp(rough, 0.f, 1.f), sun, mode, corrected != 0u);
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
            _face = 0u; _source_level = 1u; _level = 1u; _offset = 0u;
            _capture_env = frame.environment;
            _capture_sun = frame.sun;
            _capture_raster = frame.raster_capture;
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
                begin(0u, _scene_center, lo, hi, frame);
            }
            if (!_shadows_ready && _static_raster)
            {
                auto &v = _sun_view;
                draw(stream, _sun_map, _sun_depth, v.eye, v.forward, v.right, v.up,
                    v.span, .0001f, SHADOW_SIZE, SHADOW_SIZE, v.range);
                _shadows_ready = true;
            }
            if (frame.remove_serial != _remove_serial)
            {
                _remove_serial = frame.remove_serial;
                if (_baking && _active == selected) _baking = false;
                _probes[selected].ready = false;
                stream << _remove(selected).dispatch(1u);
            }
            if (frame.assignment_serial != _assignment_serial)
            {
                _assignment_serial = frame.assignment_serial;
                U mesh = std::min(frame.mesh_id, std::max(_scene.mesh_count, 1u) - 1u);
                stream << _assign(selected, mesh, U(frame.assign_all))
                    .dispatch(frame.assign_all ? std::max(_scene.mesh_count, 1u) : 1u);
            }
            if (frame.rebake_serial != _rebake_serial)
            {
                _rebake_serial = frame.rebake_serial;
                if (_probes[selected].ready) begin(selected, _probes[selected].origin, lo, hi, frame);
            }
            if (frame.capture_serial != _capture_serial)
            {
                _capture_serial = frame.capture_serial;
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
                    stream << _box(selected, lo, hi).dispatch(1u);
                }
            }
            if (_baking && _active == selected) { _pending.lo = lo; _pending.hi = hi; }
            if (!_baking) return;
            if (_face < 6u)
            {
                if (!_capture_raster || !raster_capture(stream, _pending.origin, _face, _capture_env, _capture_sun))
                    stream << _capture(_face, _pending.origin, _capture_env, _capture_sun).dispatch(SIDE * SIDE);
                ++_face;
                return;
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
                stream << _filter(_level, _offset, 128u).dispatch(count);
                _offset += count;
                if (_offset == total) { ++_level; _offset = 0u; }
                return;
            }
            stream << _publish(_active).dispatch(TEXELS)
                << _publish_meta(_active, _pending.origin, _pending.lo, _pending.hi).dispatch(1u);
            _pending.ready = true;
            _probes[_active] = _pending;
            _baking = false;
        }

    public:
        CubemapReflections(lcompute::Device &gpu, const GpuScene &scene, luisa::uint2 resolution)
            : _gpu(gpu), _scene(scene), _scene_center((scene.scene_min + scene.scene_max) * .5f)
        {
            using namespace probes;
            _atlas = gpu.create_buffer<F4>(COUNT * TEXELS);
            _scratch = gpu.create_buffer<F4>(TEXELS);
            _source = gpu.create_buffer<F4>(TEXELS);
            _metadata = gpu.create_buffer<F4>(COUNT * 3u);
            _mesh_probes = gpu.create_buffer<U>(std::max(scene.mesh_count, 1u));
            _lut = gpu.create_buffer<F4>(64u * 64u);
            _sun_view = light_view(luisa::make_float3(-.45f, -.82f, -.35f));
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
        bool baking() const override { return _baking; }
        F3 probe_position(U slot) const override
        {
            slot = std::min(slot, probes::COUNT - 1u);
            return _baking && _active == slot ? _pending.origin : _probes[slot].origin;
        }
        bool render(lcompute::Stream &stream, const Frame &frame, Image &output) override
        {
            update(stream, frame);
            bool raster = frame.raster && _static_raster && _raster;
            if (raster && frame.reflection_mode != 3u)
            {
                auto size = output.size();
                draw(stream, _primary_visibility, _primary_depth, frame.position,
                    frame.forward, frame.right, frame.up, frame.tan_half_fov, .0001f, size.x, size.y);
            }
            auto &shader = raster ? _raster : _main;
            stream << shader(output, frame.position, frame.forward, frame.right, frame.up,
                frame.tan_half_fov, frame.environment, frame.reflectivity, frame.reflection_mode,
                frame.sun, frame.reflection_roughness, U(frame.parallax),
                std::min(frame.reflection_slot, probes::COUNT - 1u), U(frame.roughness_override)).dispatch(output.size());
            return true;
        }
    };
}
