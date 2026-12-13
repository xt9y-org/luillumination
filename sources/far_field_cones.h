#pragma once

#include "sources/surface_probes.h"

namespace research
{
    // Static, coarse, reflected-radiance volume. Emission is intentionally
    // excluded: the receiver's direct NEE already integrates emitters.
    // The volume uses conservative cell candidates, not a watertight opacity
    // representation. This is a biased, opt-in far-field experiment.
    class FarFieldCones
    {
        using F4 = luisa::float4;
        static constexpr uint32_t dim = SoftwareScene::voxel_dim;
        lcompute::Buffer<F4> volume;
        lcompute::Shader1D<uint32_t, bool> build;
        lcompute::Shader1D<uint32_t, uint32_t, uint32_t, uint32_t> downsample;
        V origin, step;
        std::vector<uint32_t> dimensions, offsets;
        uint32_t entries = 0u;
        bool initialized = false, previous_spatial = false;

    public:
        FarFieldCones(lcompute::Device &gpu, SoftwareScene &scene)
            : origin(scene.voxel_origin), step(scene.voxel_step)
        {
            using namespace lcompute;
            for (uint32_t d = dim;; d = (d + 1u) / 2u)
            {
                dimensions.push_back(d); offsets.push_back(entries);
                entries += d * d * d;
                if (d == 1u) break;
            }
            volume = gpu.create_buffer<F4>(entries);
            build = gpu.compile<1>([&](UInt seed, Bool spatial) {
                UInt i = dispatch_id().x;
                UInt offset = i * SoftwareScene::voxel_stride;
                UInt count = scene.voxel_cells->read(offset);
                Float4 value = make_float4(0.f);
                if_(count != 0u, [&] {
                    UInt id = scene.voxel_cells->read(offset + 1u);
                    auto tri = scene.triangle(id);
                    auto p = (tri.a + tri.b + tri.c) * (1.f / 3.f);
                    auto n = scene.normals->read(id).xyz();
                    auto a = scene.materials->read(scene.material_ids->read(id) * 2u).xyz();
                    Float3 radiance = make_float3(0.f);
                    UInt h = sample_hash(i ^ seed);
                    // Two sides because the current diffuse reference is
                    // two-sided. Each estimate uses independent light samples.
                    for (auto k : dynamic_range(4u))
                    {
                        radiance += a * probe_direct(scene, p, n, k, 0u, h, spatial, false);
                        radiance += a * probe_direct(scene, p, -n, k, 0u,
                            h ^ 0x85ebca6bu, spatial, false);
                    }
                    // A deliberately conservative opacity proxy. Crowded
                    // cells use a representative sample, not all surfaces.
                    Float alpha = .5f;
                    value = make_float4(radiance * (.125f * alpha), alpha);
                });
                volume->write(i, value);
            });
            downsample = gpu.compile<1>([&](UInt src, UInt dst, UInt from, UInt to) {
                UInt i = dispatch_id().x;
                auto p = make_uint3(i % to, (i / to) % to, i / (to * to));
                Float4 sum = make_float4(0.f);
                Float count = 0.f;
                for (uint32_t z = 0u; z < 2u; ++z)
                    for (uint32_t y = 0u; y < 2u; ++y)
                        for (uint32_t x = 0u; x < 2u; ++x)
                        {
                            auto q = p * 2u + make_uint3(x, y, z);
                            if_((q.x < from) & (q.y < from) & (q.z < from), [&] {
                                sum += volume->read(src + q.x + q.y * from + q.z * from * from);
                                count += 1.f;
                            });
                        }
                volume->write(dst + i, sum / max(count, 1.f));
            });
        }

        size_t bytes() const { return size_t(entries) * sizeof(F4); }
        void invalidate() { initialized = false; }
        float near_distance() const { return 4.f * std::max(step[0], std::max(step[1], step[2])); }

        void prepare(lcompute::Stream &stream, uint32_t seed, bool spatial)
        {
            if (initialized && previous_spatial == spatial) return;
            stream << build(seed, spatial).dispatch(dim * dim * dim);
            for (size_t i = 1u; i < dimensions.size(); ++i)
            {
                uint32_t d = dimensions[i];
                stream << downsample(offsets[i - 1u], offsets[i], dimensions[i - 1u], d)
                    .dispatch(d * d * d);
            }
            initialized = true; previous_spatial = spatial;
        }

        auto trace(lcompute::Float3 ray_origin, lcompute::Float3 direction,
            lcompute::Float environment)
        {
            using namespace lcompute;
            auto cell_size = make_float3(step[0], step[1], step[2]);
            auto go = (ray_origin - make_float3(origin[0], origin[1], origin[2])) / cell_size;
            auto gd = direction / cell_size;
            Float rate = max(length(gd), 1e-8f);
            Float t = near_distance() * rate;
            Float3 result = make_float3(0.f);
            Float transmittance = 1.f;
            Bool left_grid = false;
            Float observed = 0.f;
            for (auto iteration : dynamic_range(32u))
            {
                auto p = go + gd * (t / rate);
                if_((min(p.x, min(p.y, p.z)) < 0.f) |
                    (max(p.x, max(p.y, p.z)) >= float(dim)), [&] {
                    left_grid = true; break_();
                });
                // Diameter grows with distance, selecting a prefiltered
                // voxel level rather than evaluating individual triangles.
                Float diameter = max(1.f, .28f * t);
                UInt level = cast<uint32_t>(clamp(floor(log2(diameter)), 0.f,
                    float(dimensions.size() - 1u)));
                UInt d = dim, base = 0u;
                for (uint32_t k = 1u; k < dimensions.size(); ++k)
                    if_(level == k, [&] { d = dimensions[k]; base = offsets[k]; });
                Float3 sample = p * (cast<float>(d) / float(dim)) - .5f;
                Int3 low = cast<int3>(floor(sample));
                auto f = sample - cast<float3>(low);
                Float4 value = make_float4(0.f);
                for (uint32_t z = 0u; z < 2u; ++z)
                    for (uint32_t y = 0u; y < 2u; ++y)
                        for (uint32_t x = 0u; x < 2u; ++x)
                        {
                            auto q = clamp(low + make_int3(int(x), int(y), int(z)),
                                make_int3(0), make_int3(cast<int>(d) - 1));
                            Float wx = f.x, wy = f.y, wz = f.z;
                            if (!x) wx = 1.f - wx;
                            if (!y) wy = 1.f - wy;
                            if (!z) wz = 1.f - wz;
                            Float w = wx * wy * wz;
                            UInt index = cast<uint32_t>(q.x) + cast<uint32_t>(q.y) * d +
                                cast<uint32_t>(q.z) * d * d;
                            value += volume->read(base + index) * w;
                        }
                Float alpha = clamp(value.w, 0.f, 1.f);
                observed = max(observed, alpha);
                result += transmittance * value.xyz();
                transmittance *= 1.f - alpha;
                if_(transmittance < .05f, [&] { break_(); });
                t += max(1.f, diameter * .65f);
            }
            if_(left_grid, [&] { result += transmittance * environment; });
            // A mostly empty or unfinished cone is not considered useful.
            // Callers fall back to exact tracing in those cases.
            Bool valid = (observed >= .08f) & (left_grid | (transmittance < .05f));
            return std::pair{result, valid};
        }
    };
}
