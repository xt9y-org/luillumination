#pragma once

#include "sources/experiment.h"
#include <chrono>
#include <limits>

namespace research
{
    // One bounded region per presentation. A full-resolution frame is
    // published only when every region has finished the same independent
    // sample batch. No radiance from previous frames enters the estimator.
    class InteractiveSplit
    {
        using Clock = std::chrono::steady_clock;
        using Image = lcompute::Image<float>;
        using F3 = luisa::float3;
        using U2 = luisa::uint2;
        using Split = decltype(split_path_shader(std::declval<lcompute::Device &>(),
            std::declval<SoftwareScene &>(), std::declval<lcompute::Buffer<uint32_t> &>(), false));
        using Cache = decltype(primary_cache_shader(std::declval<lcompute::Device &>(),
            std::declval<SoftwareScene &>(), std::declval<lcompute::Buffer<uint32_t> &>()));
        lcompute::Device &gpu;
        SoftwareScene &scene;
        U2 size, preview_size;
        Image scratch, preview;
        lcompute::Buffer<uint32_t> beam_cache;
        lcompute::Buffer<luisa::float4> partial;
        lcompute::Buffer<luisa::uint4> counters;
        Split split;
        Cache build_cache;
        lcompute::Shader2D<Image, F3, F3, F3, F3, float, float, float> navigate;
        lcompute::Shader2D<Image, Image, U2> copy_region;
        lcompute::Shader2D<Image, lcompute::Buffer<luisa::float4>, uint32_t, U2> resolve_region;
        lcompute::Shader2D<Image, Image, U2, float> display_preview;
        Frame job{};
        bool have_job = false, compiled = false, compact = false, voxel = false;
        bool published = false, preview_valid = false;
        uint32_t side = 32u, cursor = 0u, columns = 0u, rows = 0u, groups = 1u, spp = 16u;
        uint32_t beam_tile = 4u, beam_width = 0u, beam_height = 0u;
        uint32_t seed = 0u, sequence = 0u;
        uint64_t beam_revision = std::numeric_limits<uint64_t>::max();
        Clock::time_point changed_at{}, started_at{};
        double last_frame_ms = 0.;

        static bool same(const Frame &a, const Frame &b)
        {
            return a.revision == b.revision && a.cache_epoch == b.cache_epoch &&
                a.environment == b.environment && a.tan_half_fov == b.tan_half_fov &&
                a.samples_per_frame == b.samples_per_frame && a.split_spp == b.split_spp &&
                a.group_limit == b.group_limit && a.primary_beams == b.primary_beams &&
                a.compact_bvh == b.compact_bvh && a.voxel_dda == b.voxel_dda &&
                a.hierarchical_lights == b.hierarchical_lights &&
                a.direct_proposals == b.direct_proposals && a.normal_lights == b.normal_lights &&
                a.split_stage == b.split_stage;
        }

    public:
        InteractiveSplit(lcompute::Device &device, SoftwareScene &geometry, U2 resolution)
            : gpu(device), scene(geometry), size(resolution)
        {
            using namespace lcompute;
            // Small, separately labelled navigation image; never used as
            // input to the full-resolution lighting estimate.
            preview_size = luisa::make_uint2(std::min(size.x, 128u),
                std::max(1u, uint32_t(uint64_t(std::min(size.x, 128u)) * size.y / size.x)));
            if (preview_size.y > 128u)
                preview_size = luisa::make_uint2(std::max(1u, uint32_t(uint64_t(128u) * size.x / size.y)), 128u);
            scratch = gpu.create_image<float>(PixelStorage::FLOAT4, size);
            preview = gpu.create_image<float>(PixelStorage::FLOAT4, preview_size);
            for (;;)
            {
                beam_width = (size.x + beam_tile - 1u) / beam_tile;
                beam_height = (size.y + beam_tile - 1u) / beam_tile;
                if (size_t(beam_width) * beam_height * primary_stride * sizeof(uint32_t) <= 32u * 1024u * 1024u) break;
                beam_tile *= 2u;
            }
            beam_cache = gpu.create_buffer<uint32_t>(size_t(beam_width) * beam_height * primary_stride);
            partial = gpu.create_buffer<luisa::float4>(64u * 64u * 16u);
            counters = gpu.create_buffer<luisa::uint4>(1u);
            build_cache = primary_cache_shader(gpu, scene, beam_cache);
            navigate = gpu.compile<2>([&](ImageFloat output, Float3 eye, Float3 forward, Float3 right,
                Float3 up, Float fov, Float aspect, Float environment) {
                auto xy = dispatch_id().xy(), wh = dispatch_size().xy();
                Float sx = (2.f * (cast<float>(xy.x) + .5f) / cast<float>(wh.x) - 1.f) * aspect;
                Float sy = 1.f - 2.f * (cast<float>(xy.y) + .5f) / cast<float>(wh.y);
                auto d = normalize(forward + fov * (sx * right + sy * up));
                auto [t, id] = probe_trace(scene, eye, d, 1e30f, false);
                Float3 value = make_float3(environment);
                if_(id != SoftwareScene::invalid, [&] {
                    auto n = scene.normals->read(id).xyz();
                    Float facing = abs(dot(n, d));
                    UInt mat = scene.material_ids->read(id) * 2u;
                    value = scene.materials->read(mat).xyz() * (.18f + .62f * facing) +
                        scene.materials->read(mat + 1u).xyz();
                });
                output.write(xy, make_float4(value, 1.f));
            });
            copy_region = gpu.compile<2>([](ImageFloat output, ImageFloat input, UInt2 origin) {
                auto xy = dispatch_id().xy() + origin;
                output.write(xy, input.read(xy));
            });
            resolve_region = gpu.compile<2>([](ImageFloat output, BufferFloat4 sums, UInt groups, UInt2 origin) {
                auto xy = dispatch_id().xy(), wh = dispatch_size().xy();
                UInt index = xy.y * wh.x + xy.x, stride = wh.x * wh.y;
                Float3 value = make_float3(0.f);
                for (auto k : dynamic_range(groups)) value += sums.read(k * stride + index).xyz();
                output.write(xy + origin, make_float4(value / cast<float>(groups), 1.f));
            });
            display_preview = gpu.compile<2>([](ImageFloat output, ImageFloat input, UInt2 input_size, Float exposure) {
                auto xy = dispatch_id().xy(), wh = dispatch_size().xy();
                auto q = min(xy * input_size / wh, input_size - make_uint2(1u));
                Float3 rgb = max(input.read(q).xyz() * exp2(exposure), make_float3(0.f));
                rgb = rgb / (1.f + rgb);
                output.write(xy, make_float4(pow(rgb, make_float3(1.f / 2.2f)), 1.f));
            });
        }

        static bool compatible(const Frame &f)
        {
            return f.split_path && f.max_depth == 3u && !f.deferred && !f.surface_probes &&
                !f.wavefront && !f.denoise && !f.adaptive && !f.solid_angle &&
                !f.environment_nee && !f.profile_rays && !f.profile_time;
        }

        // Cancels the unfinished image, but never reuses incomplete tiles.
        void cancel() { have_job = published = preview_valid = false; cursor = 0u; }
        bool has_preview() const { return preview_valid; }
        bool has_image() const { return published; }
        uint32_t samples() const { return spp; }
        uint32_t completed_regions() const { return cursor; }
        uint32_t total_regions() const { return columns * rows; }
        double frame_ms() const { return last_frame_ms; }
        uint32_t sample_groups() const { return groups; }
        size_t bytes() const
        {
            return (size_t(size.x) * size.y + size_t(preview_size.x) * preview_size.y +
                partial.size()) * sizeof(luisa::float4) + beam_cache.size() * sizeof(uint32_t);
        }

        bool step(lcompute::Stream &stream, const Frame &input, Image &output, uint32_t region_side)
        {
            region_side = std::clamp(region_side, 8u, 64u);
            region_side = std::max(beam_tile, region_side / beam_tile * beam_tile);
            if (!have_job || !same(job, input) || side != region_side)
            {
                bool new_view = !have_job || job.revision != input.revision;
                job = input; side = region_side;
                columns = (size.x + side - 1u) / side; rows = (size.y + side - 1u) / side;
                cursor = 0u; published = false; have_job = true;
                spp = std::clamp(std::min(job.samples_per_frame, job.split_spp), 1u, 16u);
                groups = 1u;
                for (uint32_t g : {16u, 8u, 4u, 2u})
                    if (g <= job.group_limit && spp % g == 0u) { groups = g; break; }
                changed_at = Clock::now();
                if (new_view || !preview_valid)
                {
                    stream << navigate(preview, job.position, job.forward, job.right, job.up,
                        job.tan_half_fov, float(size.x) / float(size.y), job.environment).dispatch(preview_size);
                    preview_valid = true;
                }
                return false;
            }
            if (Clock::now() - changed_at < std::chrono::milliseconds(180)) return published;

            if (!compiled || compact != job.compact_bvh || voxel != job.voxel_dda)
            {
                // Compile only on a stable camera/configuration, not while flying.
                // Backend specialization may still cause a one-time CPU stall.
                stream.synchronize();
                compact = job.compact_bvh; voxel = job.voxel_dda;
                split = split_path_shader(gpu, scene, beam_cache, false, compact, voxel);
                compiled = true;
            }
            if (cursor == total_regions()) cursor = 0u;
            if (cursor == 0u)
            {
                started_at = Clock::now();
                seed = job.seed ^ (++sequence * 0x85ebca6bu);
            }
            U2 origin = luisa::make_uint2((cursor % columns) * side, (cursor / columns) * side);
            U2 extent = luisa::make_uint2(std::min(side, size.x - origin.x), std::min(side, size.y - origin.y));
            if (job.primary_beams && beam_revision != job.revision)
            {
                U2 tile_origin = luisa::make_uint2(origin.x / beam_tile, origin.y / beam_tile);
                stream << build_cache(job.position, job.forward, job.right, job.up, job.tan_half_fov,
                    size.x, size.y, beam_tile, tile_origin, beam_width)
                    .dispatch((extent.x + beam_tile - 1u) / beam_tile, (extent.y + beam_tile - 1u) / beam_tile);
            }
            stream << split(scratch, partial, job.position, job.forward, job.right, job.up,
                job.tan_half_fov, spp, groups, seed, job.environment, job.hierarchical_lights,
                job.split_stage, beam_tile, job.primary_beams, counters,
                std::clamp(job.direct_proposals, 1u, 4u), job.normal_lights, size, origin)
                .dispatch(extent.x * groups, extent.y);
            if (groups > 1u) stream << resolve_region(scratch, partial, groups, origin).dispatch(extent);
            ++cursor;
            if (cursor == total_regions())
            {
                // Publish atomically from the point of view of the subsequent
                // display commands on this same ordered graphics stream.
                stream << copy_region(output, scratch, luisa::make_uint2(0u)).dispatch(size);
                if (job.primary_beams) beam_revision = job.revision;
                published = true;
                last_frame_ms = std::chrono::duration<double, std::milli>(Clock::now() - started_at).count();
            }
            return published;
        }

        void show_preview(lcompute::Stream &stream, Image &display, float exposure)
        {
            stream << display_preview(display, preview, preview_size, exposure).dispatch(display.size());
        }
    };
}
