#pragma once

#include "sources/path_fast.h"

namespace research
{
    // Frame-local surface irradiance probes. Full-resolution primary visibility
    // and direct illumination are independent of the sparse indirect estimate.
    // No persistent radiance, voxel opacity, or image history is used.
    struct TraceStats {
        lcompute::UInt paths = 0u, shadows = 0u, boxes = 0u, triangles = 0u;
    };

    static auto probe_trace(SoftwareScene &scene, lcompute::Float3 o,
        lcompute::Float3 d, lcompute::Float far_t, bool shadow, TraceStats *stats = nullptr, bool compact = false, bool voxel = false,
        lcompute::UInt *hint = nullptr)
    {
        using namespace lcompute;
        UInt candidate = SoftwareScene::invalid;
        if (hint) candidate = *hint;
        UInt a = 0u, b = 0u, c = 0u, e = 0u;
        auto [t, id] = trace_software(scene, o, d, far_t, shadow, Bool(stats != nullptr),
            stats ? stats->paths : a, stats ? stats->shadows : b,
            stats ? stats->boxes : c, stats ? stats->triangles : e,
            candidate, nullptr, 0u, Bool(false), compact, voxel);
        if (hint) if_(id != SoftwareScene::invalid, [&] { *hint = id; });
        return std::pair{t, id};
    }

    static lcompute::Float probe_mis(lcompute::Float a, lcompute::Float b)
    {
        using namespace lcompute;
        Float m = max(max(a, b), 1e-20f);
        a /= m; b /= m;
        return a * a / max(a * a + b * b, 1e-30f);
    }

    // Returns demodulated outgoing direct diffuse radiance. The receiver's
    // reflectance is applied at composition, not during spatial interpolation.
    static lcompute::Float3 probe_direct(SoftwareScene &scene,
        lcompute::Float3 point, lcompute::Float3 normal, lcompute::UInt sample,
        lcompute::UInt dim, lcompute::UInt seed, lcompute::Bool spatial,
        bool competing_bsdf, TraceStats *stats = nullptr, bool compact = false, bool voxel = false)
    {
        using namespace lcompute;
        Float3 result = make_float3(0.f);
        if (scene.light_count)
        {
            auto rng = [&](UInt d) { return sample_dimension(scene.directions, sample, dim + d, seed); };
            auto [id, p] = select_light(scene, point, rng(0u), rng(1u), spatial);
            auto tri = scene.triangle(id);
            auto a = tri.a, b = tri.b, c = tri.c;
            Float r = sqrt(rng(2u)), v = rng(3u);
            Float3 target = a + (b - a) * (r * (1.f - v)) + (c - a) * (r * v);
            auto delta = target - point;
            Float d2 = dot(delta, delta), dist = sqrt(d2);
            Float3 dir = delta / max(dist, 1e-12f);
            Float cs = dot(normal, dir);
            Float eps = max(1e-5f, 1e-7f * max(abs(point.x), max(abs(point.y), abs(point.z))));
            if_((cs > 0.f) & (dist > 2.f * eps), [&] {
                auto na = scene.normals->read(id);
                Float cl = abs(dot(na.xyz(), dir));
                if_((cl > 1e-8f) & (p > 0.f), [&] {
                    Float pdf = p * d2 / max(na.w * cl, 1e-30f);
                    auto o = offset_ray(point, normal);
                    auto sd = target - o;
                    Float limit = max(1.f - eps / max(length(sd), 1e-12f), 0.f);
                    auto [t, hit] = probe_trace(scene, o, sd, limit, true, stats, compact, voxel);
                    if_(hit == SoftwareScene::invalid, [&] {
                        Float bsdf = cs * .31830988618f, mis = 1.f;
                        if (competing_bsdf) mis = probe_mis(pdf, bsdf);
                        auto le = scene.materials->read(scene.material_ids->read(id) * 2u + 1u).xyz();
                        result = le * (bsdf * mis / max(pdf, 1e-30f));
                    });
                });
            });
        }
        return result;
    }

    // Fresh within-frame resampled importance sampling, not ReSTIR:
    // four independent proposals, exactly one selected visibility query.
    // Conditional on the proposals the estimator is their unbiased mean.
    static lcompute::Float3 probe_primary_direct(SoftwareScene &scene,
        lcompute::Float3 point, lcompute::Float3 normal, lcompute::UInt sample,
        lcompute::UInt seed, lcompute::Bool spatial, TraceStats *stats = nullptr, bool compact = false, bool voxel = false,
        lcompute::UInt proposals = 4u, lcompute::Bool oriented = false,
        lcompute::UInt *hint = nullptr)
    {
        using namespace lcompute;
        Float3 result = make_float3(0.f);
        if (scene.light_count)
        {
            Float3 target = make_float3(0.f), selected = make_float3(0.f);
            Float total = 0.f, chosen = 0.f;
            const auto lum = make_float3(.2126f, .7152f, .0722f);
            Float eps = max(1e-5f, 1e-7f * max(abs(point.x), max(abs(point.y), abs(point.z))));
            for (auto k : dynamic_range(proposals))
            {
                UInt proposal_seed = sample_hash(seed ^ ((k + 1u) * 0x9e3779b9u));
                auto rng = [&](UInt dim) {
                    return sample_dimension(scene.directions, sample, dim, proposal_seed);
                };
                auto [id, pdf] = select_primary_light(scene, point, normal, rng(0u), rng(1u), spatial, oriented);
                auto tri = scene.triangle(id);
                auto a = tri.a, b = tri.b, c = tri.c;
                Float r = sqrt(rng(2u)), v = rng(3u);
                Float3 lp = a + (b - a) * (r * (1.f - v)) + (c - a) * (r * v);
                auto delta = lp - point;
                Float d2 = dot(delta, delta), dist = sqrt(d2);
                Float cs = dot(normal, delta) / max(dist, 1e-12f);
                if_((cs > 0.f) & (dist > 2.f * eps) & (pdf > 0.f), [&] {
                    auto na = scene.normals->read(id);
                    Float cl = abs(dot(na.xyz(), delta)) / max(dist, 1e-12f);
                    if_(cl > 1e-8f, [&] {
                        auto le = scene.materials->read(scene.material_ids->read(id) * 2u + 1u).xyz();
                        Float3 value = le * (cs * cl * na.w * .31830988618f /
                            max(pdf * d2, 1e-30f));
                        Float weight = max(dot(value, lum), 0.f);
                        total += weight;
                        Float draw = cast<float>(sample_hash(seed ^ (sample * 0x85ebca6bu) ^
                            ((k + 1u) * 0xc2b2ae35u) ^ 0x165667b1u) >> 8u) * (1.f / 16777216.f);
                        if_((weight > 0.f) & (draw * total < weight), [&] {
                            chosen = weight; selected = value; target = lp;
                        });
                    });
                });
            }
            if_(chosen > 0.f, [&] {
                auto o = offset_ray(point, normal);
                auto d = target - o;
                Float limit = max(1.f - eps / max(length(d), 1e-12f), 0.f);
                auto [t, hit] = probe_trace(scene, o, d, limit, true, stats, compact, voxel, hint);
                if_(hit == SoftwareScene::invalid, [&] {
                    result = selected * (total / (cast<float>(proposals) * chosen));
                });
            });
        }
        return result;
    }

    // Estimate indirect diffuse light for one receiver. First secondary hit
    // emission is omitted because primary direct NEE already covers it.
    // Sky escape remains here. The next emitter hit competes with secondary NEE.
    static lcompute::Float3 probe_indirect(SoftwareScene &scene, lcompute::Float3 point,
        lcompute::Float3 normal, lcompute::UInt sample, lcompute::UInt seed,
        lcompute::Float environment, lcompute::Bool spatial, TraceStats *stats = nullptr,
        lcompute::UInt depth = 2u, bool compact = false, bool voxel = false)
    {
        using namespace lcompute;
        auto rng = [&](UInt d) { return sample_dimension(scene.directions, sample, d, seed); };
        Float3 result = make_float3(0.f);
        auto d = sample_cosine(normal, rng(0u), rng(1u));
        auto o = offset_ray(point, normal);
        auto [t, id] = probe_trace(scene, o, d, 1e30f, false, stats, compact, voxel);
        if_(id == SoftwareScene::invalid, [&] { result = make_float3(environment); })
            .else_([&] {
                auto p = o + d * t;
                Float3 n = scene.normals->read(id).xyz();
                if_(dot(n, d) > 0.f, [&] { n = -n; });
                auto color = scene.materials->read(scene.material_ids->read(id) * 2u).xyz();
                if_(max(color.x, max(color.y, color.z)) > 0.f, [&] {
                    if_(depth == 1u, [&] {
                        result = color * probe_direct(scene, p, n, sample, 2u, seed, spatial, false, stats, compact, voxel);
                    }).else_([&] {
                    result = color * probe_direct(scene, p, n, sample, 2u, seed, spatial, true, stats, compact, voxel);
                    auto d2 = sample_cosine(n, rng(6u), rng(7u));
                    auto o2 = offset_ray(p, n);
                    auto [t2, id2] = probe_trace(scene, o2, d2, 1e30f, false, stats, compact, voxel);
                    if_(id2 == SoftwareScene::invalid, [&] { result += color * environment; })
                        .else_([&] {
                            auto p2 = o2 + d2 * t2;
                            auto na = scene.normals->read(id2);
                            Float3 n2 = na.xyz();
                            if_(dot(n2, d2) > 0.f, [&] { n2 = -n2; });
                            UInt mat = scene.material_ids->read(id2) * 2u;
                            auto le = scene.materials->read(mat + 1u).xyz();
                            if_(dot(le, make_float3(1.f)) > 0.f, [&] {
                                Float pdf = 0.f;
                                if (scene.light_count)
                                    pdf = light_selection_pdf(scene, id2, p, spatial) *
                                        emitter_pdf(scene, id2, p, p2, Bool(false));
                                result += color * le * probe_mis(max(dot(n, d2), 0.f) * .31830988618f, pdf);
                            });
                            auto c2 = scene.materials->read(mat).xyz();
                            result += color * c2 * probe_direct(scene, p2, n2, sample, 8u, seed, spatial, false, stats, compact, voxel);
                        });
                    });
                });
            });
        return result;
    }

    class SurfaceProbes
    {
        using Image = lcompute::Image<float>;
        using F3 = luisa::float3;
        Image position, normal, probe_position, probe_normal, indirect;
        Image direct_full[2], indirect_full[2];
        lcompute::Shader2D<Image, F3, F3, F3, F3, float, uint32_t, uint32_t, float, bool> primary;
        lcompute::Shader2D<uint32_t, uint32_t, uint32_t, float, bool> gather;
        lcompute::Shader2D<uint32_t, float> resolve;
        lcompute::Shader2D<uint32_t, float, bool, uint32_t> fallback;
        lcompute::Shader2D<Image, Image, Image, Image, uint32_t, float> filter;
        lcompute::Shader2D<Image, Image, Image> compose;
        luisa::uint2 size, grid;
        uint32_t spacing;

    public:
        SurfaceProbes(lcompute::Device &gpu, SoftwareScene &scene, luisa::uint2 resolution, uint32_t step)
            : size(resolution), grid(luisa::make_uint2((resolution.x + step - 1u) / step,
                (resolution.y + step - 1u) / step)), spacing(step)
        {
            using namespace lcompute;
            auto image = [&](luisa::uint2 s) { return gpu.create_image<float>(PixelStorage::FLOAT4, s); };
            position = image(size); normal = image(size);
            probe_position = image(grid); probe_normal = image(grid); indirect = image(grid);
            for (int i = 0; i < 2; ++i) { direct_full[i] = image(size); indirect_full[i] = image(size); }

            primary = gpu.compile<2>([&](ImageFloat output, Float3 camera, Float3 forward, Float3 right,
                Float3 up, Float tan_fov, UInt spp, UInt seed, Float environment, Bool spatial) {
                set_block_size(8u, 8u, 1u);
                auto xy = dispatch_id().xy(), wh = dispatch_size().xy();
                Float sx = (2.f * (cast<float>(xy.x) + .5f) - cast<float>(wh.x)) / cast<float>(wh.y);
                Float sy = 1.f - 2.f * (cast<float>(xy.y) + .5f) / cast<float>(wh.y);
                auto ray = normalize(forward + tan_fov * (sx * right + sy * up));
                auto [t, id] = probe_trace(scene, camera, ray, 1e30f, false);
                Float4 P = make_float4(0.f), N = make_float4(0.f);
                Float3 L = make_float3(environment);
                Float4 D = make_float4(0.f);
                if_(id != SoftwareScene::invalid, [&] {
                    auto p = camera + t * ray;
                    Float3 n = scene.normals->read(id).xyz();
                    if_(dot(n, ray) > 0.f, [&] { n = -n; });
                    UInt mat = scene.material_ids->read(id) * 2u;
                    auto color = scene.materials->read(mat).xyz();
                    L = scene.materials->read(mat + 1u).xyz();
                    Float3 sum = make_float3(0.f);
                    Float m1 = 0.f, m2 = 0.f;
                    UInt pixel_seed = sample_hash(xy.y * wh.x + xy.x) ^ seed;
                    if_(max(color.x, max(color.y, color.z)) > 0.f, [&] {
                        for (auto i : dynamic_range(spp))
                        {
                            auto value = probe_primary_direct(scene, p, n, i, pixel_seed, spatial);
                            sum += value;
                            Float lum = dot(value, make_float3(.2126f, .7152f, .0722f));
                            Float delta = lum - m1;
                            m1 += delta / cast<float>(i + 1u);
                            m2 += delta * (lum - m1);
                        }
                    });
                    Float count = cast<float>(spp);
                    D = make_float4(sum / count, max(m2 / (count * max(count - 1.f, 1.f)), 0.f));
                    // Material index + 1 is exactly representable for the scene limit.
                    P = make_float4(p, cast<float>(mat / 2u + 1u)); N = make_float4(n, t);
                });
                position->write(xy, P); normal->write(xy, N);
                direct_full[0]->write(xy, D);
                output.write(xy, make_float4(L, 1.f));
            });

            const auto full = size;
            gather = gpu.compile<2>([&, full](UInt step, UInt spp, UInt seed, Float environment, Bool spatial) {
                auto xy = dispatch_id().xy(), wh = dispatch_size().xy();
                auto coord = min(xy * step + step / 2u, full - luisa::make_uint2(1u));
                auto p = position->read(coord), n = normal->read(coord);
                Float3 sum = make_float3(0.f);
                Float m1 = 0.f, m2 = 0.f;
                if_(p.w > .5f, [&] {
                    UInt local_seed = sample_hash(xy.y * wh.x + xy.x) ^ seed ^ 0x7f4a7c15u;
                    for (auto i : dynamic_range(spp))
                    {
                        auto value = probe_indirect(scene, p.xyz(), n.xyz(), i, local_seed, environment, spatial);
                        sum += value;
                        Float lum = dot(value, make_float3(.2126f, .7152f, .0722f));
                        Float delta = lum - m1;
                        m1 += delta / cast<float>(i + 1u);
                        m2 += delta * (lum - m1);
                    }
                });
                Float count = cast<float>(spp);
                probe_position->write(xy, p); probe_normal->write(xy, n);
                indirect->write(xy, make_float4(sum / count, max(m2 / (count * max(count - 1.f, 1.f)), 0.f)));
            });

            const auto small = grid;
            resolve = gpu.compile<2>([&, small](UInt step, Float pixel_angle) {
                auto xy = dispatch_id().xy(), wh = dispatch_size().xy();
                auto p = position->read(xy), n = normal->read(xy);
                Float4 I = make_float4(0.f);
                if_(p.w > .5f, [&] {
                    auto a = scene.materials->read((cast<uint32_t>(p.w) - 1u) * 2u).xyz();
                    Float2 g = (make_float2(cast<float>(xy.x), cast<float>(xy.y)) -
                        cast<float>(step / 2u)) / cast<float>(step);
                    Int gx = cast<int>(floor(g.x)), gy = cast<int>(floor(g.y));
                    Float3 sum = make_float3(0.f);
                    Float weight = 0.f, variance = 0.f;
                    Float footprint = max(1e-5f, n.w * pixel_angle * cast<float>(step));
                    for (int j = -1; j <= 2; ++j)
                    for (int i = -1; i <= 2; ++i)
                    {
                        Int x = gx + i, y = gy + j;
                        if_((x >= 0) & (y >= 0) & (x < int(small.x)) & (y < int(small.y)), [&] {
                            auto q = make_uint2(cast<uint32_t>(x), cast<uint32_t>(y));
                            auto pp = probe_position->read(q), nn = probe_normal->read(q);
                            auto delta = pp.xyz() - p.xyz();
                            Float nd = dot(n.xyz(), nn.xyz());
                            Float plane = max(abs(dot(delta, n.xyz())), abs(dot(delta, nn.xyz())));
                            Float d = length(delta);
                            if_((pp.w > .5f) & (nd > .95f) & (plane < footprint * .35f) &
                                (d < footprint * 5.f), [&] {
                                Float dx = cast<float>(x) - g.x, dy = cast<float>(y) - g.y;
                                Float w = exp(-.85f * (dx * dx + dy * dy)) *
                                    exp(-plane / max(.2f * footprint, 1e-6f)) *
                                    max(nd, 0.f) / (1.f + d / footprint);
                                auto value = indirect->read(q);
                                sum += value.xyz() * w;
                                variance += value.w * w * w;
                                weight += w;
                            });
                        });
                    }
                    if_(weight > .002f, [&] {
                        I = make_float4(sum / weight, variance / (weight * weight));
                    }).else_([&] {
                        if_(max(a.x, max(a.y, a.z)) > 0.f, [&] { I.w = -1.f; });
                    });
                });
                indirect_full[0]->write(xy, I);
            });

            fallback = gpu.compile<2>([&](UInt seed, Float environment, Bool spatial, UInt spp) {
                auto xy = dispatch_id().xy(), wh = dispatch_size().xy();
                if_(indirect_full[0]->read(xy).w < 0.f, [&] {
                    auto p = position->read(xy), n = normal->read(xy);
                    UInt local_seed = sample_hash(xy.y * wh.x + xy.x) ^ seed ^ 0x9e3779b9u;
                    Float3 sum = make_float3(0.f);
                    Float m1 = 0.f, m2 = 0.f;
                    for (auto i : dynamic_range(spp))
                    {
                        auto value = probe_indirect(scene, p.xyz(), n.xyz(), i, local_seed, environment, spatial);
                        sum += value;
                        Float lum = dot(value, make_float3(.2126f, .7152f, .0722f));
                        Float delta = lum - m1;
                        m1 += delta / cast<float>(i + 1u);
                        m2 += delta * (lum - m1);
                    }
                    Float count = cast<float>(spp);
                    indirect_full[0]->write(xy, make_float4(sum / count, max(m2 / (count * max(count - 1.f, 1.f)), 0.f)));
                });
            });

            // Reconstruct demodulated lighting, not the final image. In
            // particular, a zero-valued stochastic sample is not a geometry edge.
            filter = gpu.compile<2>([&](ImageFloat din, ImageFloat iin, ImageFloat dout,
                ImageFloat iout, UInt step, Float pixel_angle) {
                auto xy = dispatch_id().xy(), wh = dispatch_size().xy();
                auto p = position->read(xy), n = normal->read(xy);
                auto dc = din.read(xy), ic = iin.read(xy);
                Float4 D = dc, I = ic;
                if_(p.w > .5f, [&] {
                    Float3 sum_d = make_float3(0.f), sum_i = make_float3(0.f);
                    Float wd = 0.f, wi = 0.f, vd = 0.f, vi = 0.f;
                    const auto lum = make_float3(.2126f, .7152f, .0722f);
                    Float ld = dot(dc.xyz(), lum), li = dot(ic.xyz(), lum);
                    Float footprint = max(n.w * pixel_angle, 1e-6f);
                    for (int y = -1; y <= 1; ++y)
                    for (int x = -1; x <= 1; ++x)
                    {
                        Int qx = cast<int>(xy.x) + x * cast<int>(step);
                        Int qy = cast<int>(xy.y) + y * cast<int>(step);
                        if_((qx >= 0) & (qy >= 0) & (qx < cast<int>(wh.x)) & (qy < cast<int>(wh.y)), [&] {
                            auto q = make_uint2(cast<uint32_t>(qx), cast<uint32_t>(qy));
                            auto qp = position->read(q), qn = normal->read(q);
                            auto delta = qp.xyz() - p.xyz();
                            Float nd = dot(n.xyz(), qn.xyz());
                            Float plane = max(abs(dot(delta, n.xyz())), abs(dot(delta, qn.xyz())));
                            Float tolerance = footprint * (.5f + .2f * cast<float>(step));
                            if_((qp.w == p.w) & (nd > .9f) & (plane < tolerance) &
                                (length(delta) < footprint * (3.f + 3.f * cast<float>(step))), [&] {
                                float kernel = float((x == 0 ? 2 : 1) * (y == 0 ? 2 : 1));
                                Float geometric = kernel * pow(max(nd, 0.f), 16.f) *
                                    exp(-plane / max(tolerance, 1e-6f));
                                auto d = din.read(q), i = iin.read(q);
                                Float lqd = dot(d.xyz(), lum), lqi = dot(i.xyz(), lum);
                                // Use both samples' uncertainty and a relative floor.
                                // A black estimate with zero measured variance can
                                // still have missed every light in a small batch.
                                Float sd = 2.5f * sqrt(max(dc.w + d.w, 0.f)) +
                                    .2f * max(ld, lqd) + .002f;
                                Float si = 3.f * sqrt(max(ic.w + i.w, 0.f)) +
                                    .35f * max(li, lqi) + .002f;
                                Float dw = geometric * exp(-abs(ld - lqd) / sd);
                                Float iw = geometric * exp(-abs(li - lqi) / si);
                                // The first pass is deliberately less selective:
                                // zero-hit pixels must not form permanent black holes.
                                if_(step == 1u, [&] {
                                    dw = geometric * (.35f + .65f * dw / max(geometric, 1e-10f));
                                    iw = geometric;
                                });
                                sum_d += d.xyz() * dw; wd += dw; vd += d.w * dw * dw;
                                sum_i += i.xyz() * iw; wi += iw; vi += i.w * iw * iw;
                            });
                        });
                    }
                    if_((step < 4u) & (wd > 0.f), [&] { D = make_float4(sum_d / wd, vd / (wd * wd)); });
                    if_(wi > 0.f, [&] { I = make_float4(sum_i / wi, vi / (wi * wi)); });
                });
                dout.write(xy, D); iout.write(xy, I);
            });

            compose = gpu.compile<2>([&](ImageFloat output, ImageFloat D, ImageFloat I) {
                auto xy = dispatch_id().xy();
                auto p = position->read(xy);
                if_(p.w > .5f, [&] {
                    auto a = scene.materials->read((cast<uint32_t>(p.w) - 1u) * 2u).xyz();
                    auto base = output.read(xy).xyz();
                    output.write(xy, make_float4(base + a * (D.read(xy).xyz() + I.read(xy).xyz()), 1.f));
                });
            });
        }

        uint32_t step() const { return spacing; }
        size_t bytes() const { return (size_t(size.x) * size.y * 6u +
            size_t(grid.x) * grid.y * 3u) * sizeof(luisa::float4); }

        void render(lcompute::Stream &stream, Image &output, F3 camera, F3 forward,
            F3 right, F3 up, float tan_fov, uint32_t spp, uint32_t seed,
            float environment, bool spatial, uint32_t direct_spp, bool reconstruct)
        {
            stream << primary(output, camera, forward, right, up, tan_fov, direct_spp, seed,
                environment, spatial).dispatch(size)
                << gather(spacing, spp, seed, environment, spatial).dispatch(grid)
                << resolve(spacing, 2.f * tan_fov / float(size.y)).dispatch(size)
                << fallback(seed, environment, spatial, 4u).dispatch(size);
            uint32_t iterations = reconstruct ? 3u : 0u;
            for (uint32_t i = 0u; i < iterations; ++i)
                stream << filter(direct_full[i & 1u], indirect_full[i & 1u],
                    direct_full[(i + 1u) & 1u], indirect_full[(i + 1u) & 1u],
                    1u << i, 2.f * tan_fov / float(size.y)).dispatch(size);
            stream << compose(output, direct_full[iterations & 1u], indirect_full[iterations & 1u]).dispatch(size);
        }
    };
}
