#pragma once

#include "sources/path_fast.h"

namespace research
{
    // Frame-local surface irradiance probes. Full-resolution primary visibility
    // and direct illumination are independent of the sparse indirect estimate.
    // No persistent radiance, voxel opacity, or image history is used.
    static auto probe_trace(SoftwareScene &scene, lcompute::Float3 o,
        lcompute::Float3 d, lcompute::Float far_t, bool shadow)
    {
        using namespace lcompute;
        UInt a = 0u, b = 0u, c = 0u, e = 0u;
        return trace_software(scene, o, d, far_t, shadow, Bool(false), a, b, c, e);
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
        bool competing_bsdf)
    {
        using namespace lcompute;
        Float3 result = make_float3(0.f);
        if (scene.light_count)
        {
            auto rng = [&](UInt d) { return sample_dimension(scene.directions, sample, dim + d, seed); };
            auto [id, p] = select_light(scene, point, rng(0u), rng(1u), spatial);
            auto a = scene.vertices->read(id * 3u).xyz();
            auto b = scene.vertices->read(id * 3u + 1u).xyz();
            auto c = scene.vertices->read(id * 3u + 2u).xyz();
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
                    auto [t, hit] = probe_trace(scene, o, sd, limit, true);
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

    // Estimate indirect diffuse light for one receiver. First secondary hit
    // emission is omitted because primary direct NEE already covers it.
    // Sky escape remains here. The next emitter hit competes with secondary NEE.
    static lcompute::Float3 probe_indirect(SoftwareScene &scene, lcompute::Float3 point,
        lcompute::Float3 normal, lcompute::UInt sample, lcompute::UInt seed,
        lcompute::Float environment, lcompute::Bool spatial)
    {
        using namespace lcompute;
        auto rng = [&](UInt d) { return sample_dimension(scene.directions, sample, d, seed); };
        Float3 result = make_float3(0.f);
        auto d = sample_cosine(normal, rng(0u), rng(1u));
        auto o = offset_ray(point, normal);
        auto [t, id] = probe_trace(scene, o, d, 1e30f, false);
        if_(id == SoftwareScene::invalid, [&] { result = make_float3(environment); })
            .else_([&] {
                auto p = o + d * t;
                Float3 n = scene.normals->read(id).xyz();
                if_(dot(n, d) > 0.f, [&] { n = -n; });
                auto color = scene.materials->read(scene.material_ids->read(id) * 2u).xyz();
                if_(max(color.x, max(color.y, color.z)) > 0.f, [&] {
                    result = color * probe_direct(scene, p, n, sample, 2u, seed, spatial, true);
                    auto d2 = sample_cosine(n, rng(6u), rng(7u));
                    auto o2 = offset_ray(p, n);
                    auto [t2, id2] = probe_trace(scene, o2, d2, 1e30f, false);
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
                            result += color * c2 * probe_direct(scene, p2, n2, sample, 8u, seed, spatial, false);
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
        lcompute::Shader2D<Image, F3, F3, F3, F3, float, uint32_t, uint32_t, float, bool> primary;
        lcompute::Shader2D<uint32_t, uint32_t, uint32_t, float, bool> gather;
        lcompute::Shader2D<Image, uint32_t> resolve;
        lcompute::Shader2D<Image, uint32_t, float, bool, uint32_t> fallback;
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
                if_(id != SoftwareScene::invalid, [&] {
                    auto p = camera + t * ray;
                    Float3 n = scene.normals->read(id).xyz();
                    if_(dot(n, ray) > 0.f, [&] { n = -n; });
                    UInt mat = scene.material_ids->read(id) * 2u;
                    auto color = scene.materials->read(mat).xyz();
                    L = scene.materials->read(mat + 1u).xyz();
                    Float3 sum = make_float3(0.f);
                    UInt pixel_seed = sample_hash(xy.y * wh.x + xy.x) ^ seed;
                    if_(max(color.x, max(color.y, color.z)) > 0.f, [&] {
                        for (auto i : dynamic_range(spp))
                            sum += probe_direct(scene, p, n, i, 0u, pixel_seed, spatial, false);
                    });
                    L += color * sum / cast<float>(spp);
                    // Material index + 1 is exactly representable for the scene limit.
                    P = make_float4(p, cast<float>(mat / 2u + 1u)); N = make_float4(n, t);
                });
                position->write(xy, P); normal->write(xy, N);
                output.write(xy, make_float4(L, 1.f));
            });

            const auto full = size;
            gather = gpu.compile<2>([&, full](UInt step, UInt spp, UInt seed, Float environment, Bool spatial) {
                auto xy = dispatch_id().xy(), wh = dispatch_size().xy();
                auto coord = min(xy * step + step / 2u, full - luisa::make_uint2(1u));
                auto p = position->read(coord), n = normal->read(coord);
                Float3 sum = make_float3(0.f);
                if_(p.w > .5f, [&] {
                    UInt local_seed = sample_hash(xy.y * wh.x + xy.x) ^ seed ^ 0x7f4a7c15u;
                    for (auto i : dynamic_range(spp))
                        sum += probe_indirect(scene, p.xyz(), n.xyz(), i, local_seed, environment, spatial);
                });
                probe_position->write(xy, p); probe_normal->write(xy, n);
                indirect->write(xy, make_float4(sum / cast<float>(spp), 1.f));
            });

            const auto small = grid;
            resolve = gpu.compile<2>([&, small](ImageFloat output, UInt step) {
                auto xy = dispatch_id().xy(), wh = dispatch_size().xy();
                auto p = position->read(xy), n = normal->read(xy);
                Float3 L = output.read(xy).xyz();
                Float complete = 1.f;
                if_(p.w > .5f, [&] {
                    auto a = scene.materials->read((cast<uint32_t>(p.w) - 1u) * 2u).xyz();
                    Float2 g = (make_float2(cast<float>(xy.x), cast<float>(xy.y)) -
                        cast<float>(step / 2u)) / cast<float>(step);
                    Int gx = cast<int>(floor(g.x)), gy = cast<int>(floor(g.y));
                    Float3 sum = make_float3(0.f);
                    Float weight = 0.f;
                    Float footprint = max(1e-5f, n.w / cast<float>(wh.y) * cast<float>(step));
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
                            if_((pp.w > .5f) & (nd > .97f) & (plane < footprint * .25f) &
                                (d < footprint * 4.f), [&] {
                                Float dx = cast<float>(x) - g.x, dy = cast<float>(y) - g.y;
                                Float w = exp(-2.f * (dx * dx + dy * dy)) *
                                    max(nd, 0.f) / (1.f + d / footprint);
                                sum += indirect->read(q).xyz() * w;
                                weight += w;
                            });
                        });
                    }
                    if_(weight > .015f, [&] { L += a * sum / weight; })
                        .else_([&] {
                            if_(max(a.x, max(a.y, a.z)) > 0.f, [&] { complete = 0.f; });
                        });
                });
                // Keep the large tracing kernel out of this lightweight resolve.
                // Alpha is a private fallback marker, restored to 1 in the next pass.
                output.write(xy, make_float4(L, complete));
            });

            fallback = gpu.compile<2>([&](ImageFloat output, UInt seed,
                Float environment, Bool spatial, UInt spp) {
                auto xy = dispatch_id().xy(), wh = dispatch_size().xy();
                auto base = output.read(xy);
                if_(base.w < .5f, [&] {
                    auto p = position->read(xy), n = normal->read(xy);
                    auto a = scene.materials->read((cast<uint32_t>(p.w) - 1u) * 2u).xyz();
                    UInt local_seed = sample_hash(xy.y * wh.x + xy.x) ^ seed ^ 0x9e3779b9u;
                    Float3 sum = make_float3(0.f);
                    for (auto i : dynamic_range(spp))
                        sum += probe_indirect(scene, p.xyz(), n.xyz(), i, local_seed, environment, spatial);
                    output.write(xy, make_float4(base.xyz() + a * sum / cast<float>(spp), 1.f));
                });
            });
        }

        uint32_t step() const { return spacing; }
        size_t bytes() const { return (size_t(size.x) * size.y * 2u +
            size_t(grid.x) * grid.y * 3u) * sizeof(luisa::float4); }

        void render(lcompute::Stream &stream, Image &output, F3 camera, F3 forward,
            F3 right, F3 up, float tan_fov, uint32_t spp, uint32_t seed,
            float environment, bool spatial, uint32_t direct_spp)
        {
            stream << primary(output, camera, forward, right, up, tan_fov, direct_spp, seed,
                environment, spatial).dispatch(size)
                << gather(spacing, spp, seed, environment, spatial).dispatch(grid)
                << resolve(output, spacing).dispatch(size)
                << fallback(output, seed, environment, spatial, 2u).dispatch(size);
        }
    };
}
