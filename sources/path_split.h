#pragma once

#include "sources/surface_probes.h"

namespace research
{
    // Full-resolution split estimator. Every sample has its own jittered
    // primary hit. Direct emitter illumination and indirect transport are
    // disjoint integrals; the latter excludes first-hit emitter emission.
    // No spatial radiance sharing or reconstruction, including at silhouettes.
    static auto split_path_shader(lcompute::Device &gpu, SoftwareScene &scene,
        lcompute::Buffer<uint32_t> &primary_cache, bool profile, bool compact = false, bool voxel = false)
    {
        using namespace lcompute;
        return gpu.compile<2>([&](ImageFloat output, BufferFloat4 partial,
            Float3 camera, Float3 forward, Float3 right, Float3 up, Float tan_fov,
            UInt spp, UInt groups, UInt seed, Float environment, Bool spatial,
            UInt stage, UInt tile, Bool beams, BufferUInt4 counters, UInt proposals, Bool oriented,
            UInt2 full_size, UInt2 region_origin) {
            set_block_size(8u, 8u, 1u);
            auto launch = dispatch_id().xy();
            UInt local_width = dispatch_size().x / groups, local_height = dispatch_size().y;
            UInt group = launch.x / local_width;
            auto local = make_uint2(launch.x % local_width, launch.y);
            auto xy = local + region_origin;
            UInt width = full_size.x, height = full_size.y;
            UInt pixel = xy.y * width + xy.x;
            UInt local_pixel = local.y * local_width + local.x;
            UInt stride = local_width * local_height;
            UInt count = spp / groups;
            UInt pixel_seed = sample_hash(pixel) ^ seed;
            UInt camera_seed = sample_hash(pixel_seed ^ 0x7f4a7c15u);
            UInt direct_seed = sample_hash(pixel_seed ^ 0x85ebca6bu);
            UInt indirect_seed = sample_hash(pixel_seed ^ 0xc2b2ae35u);
            Float inv_h = 1.f / cast<float>(height);
            Float3 sum = make_float3(0.f);
            TraceStats stats;
            auto *diagnostic = profile ? &stats : nullptr;
            UInt tile_width = (width + tile - 1u) / tile;
            UInt cache_offset = ((xy.y / tile) * tile_width + xy.x / tile) * primary_stride;
            UInt hint = SoftwareScene::invalid, shadow_hint = SoftwareScene::invalid;

            for (auto k : dynamic_range(count))
            {
                UInt sample = group * count + k;
                Float jx = sample_dimension(scene.directions, sample, 0u, camera_seed);
                Float jy = sample_dimension(scene.directions, sample, 1u, camera_seed);
                Float sx = (2.f * (cast<float>(xy.x) + jx) - cast<float>(width)) * inv_h;
                Float sy = 1.f - 2.f * (cast<float>(xy.y) + jy) * inv_h;
                auto ray = normalize(forward + tan_fov * (sx * right + sy * up));
                auto [t, id] = trace_software(scene, camera, ray, 1e30f, false, Bool(profile),
                    stats.paths, stats.shadows, stats.boxes, stats.triangles, hint,
                    &primary_cache, cache_offset, beams, compact, voxel);
                hint = id;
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
                        if_(stage >= 1u, [&] {
                            sum += albedo * probe_primary_direct(scene, point, normal, sample, direct_seed, spatial, diagnostic,
                                compact, voxel, proposals, oriented, &shadow_hint);
                        });
                        if_(stage >= 2u, [&] {
                            sum += albedo * probe_indirect(scene, point, normal, sample, indirect_seed,
                                environment, spatial, diagnostic, stage - 1u, compact, voxel);
                        });
                    });
                });
            }

            if (profile) counters.write(group * stride + local_pixel,
                make_uint4(stats.paths, stats.shadows, stats.boxes, stats.triangles));
            auto value = make_float4(sum / cast<float>(count), 1.f);
            if_(groups == 1u, [&] { output.write(xy, value); })
                .else_([&] { partial.write(group * stride + local_pixel, value); });
        });
    }
}
