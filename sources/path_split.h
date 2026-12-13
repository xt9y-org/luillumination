#pragma once

#include "sources/surface_probes.h"

namespace research
{
    // Full-resolution split estimator. Every sample has its own jittered
    // primary hit. Direct emitter illumination and indirect transport are
    // disjoint integrals; the latter excludes first-hit emitter emission.
    // No spatial radiance sharing or reconstruction, including at silhouettes.
    static auto split_path_shader(lcompute::Device &gpu, SoftwareScene &scene)
    {
        using namespace lcompute;
        return gpu.compile<2>([&](ImageFloat output, BufferFloat4 partial,
            Float3 camera, Float3 forward, Float3 right, Float3 up, Float tan_fov,
            UInt spp, UInt groups, UInt seed, Float environment, Bool spatial) {
            set_block_size(8u, 8u, 1u);
            auto launch = dispatch_id().xy();
            UInt width = dispatch_size().x / groups, height = dispatch_size().y;
            UInt group = launch.x / width;
            auto xy = make_uint2(launch.x % width, launch.y);
            UInt pixel = xy.y * width + xy.x;
            UInt count = spp / groups;
            UInt pixel_seed = sample_hash(pixel) ^ seed;
            UInt camera_seed = sample_hash(pixel_seed ^ 0x7f4a7c15u);
            UInt direct_seed = sample_hash(pixel_seed ^ 0x85ebca6bu);
            UInt indirect_seed = sample_hash(pixel_seed ^ 0xc2b2ae35u);
            Float inv_h = 1.f / cast<float>(height);
            Float3 sum = make_float3(0.f);

            for (auto k : dynamic_range(count))
            {
                UInt sample = group * count + k;
                Float jx = sample_dimension(scene.directions, sample, 0u, camera_seed);
                Float jy = sample_dimension(scene.directions, sample, 1u, camera_seed);
                Float sx = (2.f * (cast<float>(xy.x) + jx) - cast<float>(width)) * inv_h;
                Float sy = 1.f - 2.f * (cast<float>(xy.y) + jy) * inv_h;
                auto ray = normalize(forward + tan_fov * (sx * right + sy * up));
                auto [t, id] = probe_trace(scene, camera, ray, 1e30f, false);
                if_(id == SoftwareScene::invalid, [&] {
                    sum += make_float3(environment);
                }).else_([&] {
                    auto point = camera + t * ray;
                    Float3 normal = scene.normals->read(id).xyz();
                    if_(dot(normal, ray) > 0.f, [&] { normal = -normal; });
                    UInt material = scene.material_ids->read(id) * 2u;
                    auto albedo = scene.materials->read(material).xyz();
                    sum += scene.materials->read(material + 1u).xyz();
                    if_(max(albedo.x, max(albedo.y, albedo.z)) > 0.f, [&] {
                        auto direct = probe_primary_direct(scene, point, normal, sample, direct_seed, spatial);
                        auto indirect = probe_indirect(scene, point, normal, sample, indirect_seed, environment, spatial);
                        sum += albedo * (direct + indirect);
                    });
                });
            }

            auto value = make_float4(sum / cast<float>(count), 1.f);
            if_(groups == 1u, [&] { output.write(xy, value); })
                .else_([&] { partial.write(group * width * height + pixel, value); });
        });
    }
}
