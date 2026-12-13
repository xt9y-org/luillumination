#pragma once

#include "sources/path_split.h"
#include "sources/far_field_cones.h"
#include <memory>

namespace research
{
    // Reflected radiance leaving the exact secondary surface, excluding its
    // own emission (already estimated by primary direct light sampling).
    static lcompute::Float3 secondary_radiance(SoftwareScene &scene,
        lcompute::Float3 p, lcompute::Float3 n, lcompute::UInt id,
        lcompute::UInt sample, lcompute::UInt seed, lcompute::Float environment,
        lcompute::Bool spatial, TraceStats *stats = nullptr, bool compact = false, bool voxel = false)
    {
        using namespace lcompute;
        auto color = scene.materials->read(scene.material_ids->read(id) * 2u).xyz();
        Float3 result = make_float3(0.f);
        if_(max(color.x, max(color.y, color.z)) > 0.f, [&] {
            auto direct = probe_direct(scene, p, n, sample, 2u, seed, spatial, true, stats, compact, voxel);
            auto d = sample_cosine(n, sample_dimension(scene.directions, sample, 6u, seed),
                sample_dimension(scene.directions, sample, 7u, seed));
            auto o = offset_ray(p, n);
            auto [t, hit] = probe_trace(scene, o, d, 1e30f, false, stats, compact, voxel);
            Float3 incoming = make_float3(environment);
            if_(hit != SoftwareScene::invalid, [&] {
                auto p2 = o + d * t;
                Float3 n2 = scene.normals->read(hit).xyz();
                if_(dot(n2, d) > 0.f, [&] { n2 = -n2; });
                UInt mat = scene.material_ids->read(hit) * 2u;
                auto le = scene.materials->read(mat + 1u).xyz();
                incoming = make_float3(0.f);
                if_(dot(le, make_float3(1.f)) > 0.f, [&] {
                    Float pdf = 0.f;
                    if (scene.light_count)
                        pdf = light_selection_pdf(scene, hit, p, spatial) *
                            emitter_pdf(scene, hit, p, p2, Bool(false));
                    incoming += le * probe_mis(max(dot(n, d), 0.f) * .31830988618f, pdf);
                });
                auto c = scene.materials->read(mat).xyz();
                if_(max(c.x, max(c.y, c.z)) > 0.f, [&] {
                    incoming += c * probe_direct(scene, p2, n2, sample, 8u, seed, spatial, false, stats, compact, voxel);
                });
            });
            result = color * (direct + incoming);
        });
        return result;
    }

    // Optional far-field estimator for the final continuation only. Exact
    // near intersections retain contact geometry. Direct emitter NEE uses
    // its full weight because the continuation excludes emitter emission.
    static lcompute::Float3 secondary_cone_radiance(SoftwareScene &scene,
        FarFieldCones &cones, lcompute::Float3 p, lcompute::Float3 n, lcompute::UInt id,
        lcompute::UInt sample, lcompute::UInt seed, lcompute::Float environment,
        lcompute::Bool spatial, bool compact, bool voxel)
    {
        using namespace lcompute;
        auto color = scene.materials->read(scene.material_ids->read(id) * 2u).xyz();
        Float3 result = make_float3(0.f);
        if_(max(color.x, max(color.y, color.z)) > 0.f, [&] {
            auto direct = probe_direct(scene, p, n, sample, 2u, seed, spatial, false, nullptr, compact, voxel);
            auto d = sample_cosine(n, sample_dimension(scene.directions, sample, 6u, seed),
                sample_dimension(scene.directions, sample, 7u, seed));
            auto o = offset_ray(p, n);
            auto [near_t, near_id] = probe_trace(scene, o, d, cones.near_distance(), false, nullptr, compact, voxel);
            Float t = near_t;
            UInt hit = near_id;
            Bool exact = true;
            Float3 incoming = make_float3(0.f);
            if_(near_id == SoftwareScene::invalid, [&] {
                auto [value, valid] = cones.trace(o, d, environment);
                if_(valid, [&] { incoming = value; exact = false; })
                    .else_([&] {
                        auto [distance, id2] = probe_trace(scene, o, d, 1e30f, false, nullptr, compact, voxel);
                        t = distance; hit = id2;
                    });
            });
            if_(exact, [&] {
                incoming = make_float3(environment);
                if_(hit != SoftwareScene::invalid, [&] {
                    auto p2 = o + d * t;
                    Float3 n2 = scene.normals->read(hit).xyz();
                    if_(dot(n2, d) > 0.f, [&] { n2 = -n2; });
                    auto a = scene.materials->read(scene.material_ids->read(hit) * 2u).xyz();
                    incoming = a * probe_direct(scene, p2, n2, sample, 8u, seed, spatial, false,
                        nullptr, compact, voxel);
                });
            });
            result = color * (direct + incoming);
        });
        return result;
    }

    // One fresh jittered primary sample per pixel, reused only within the
    // frame. Lighting is evaluated at that exact hit, not screen-space probes.
    // Optional cache approximates ONLY continuation after a secondary hit.
    class DeferredPath
    {
        using F3 = luisa::float3;
        using F4 = luisa::float4;
        using U4 = luisa::uint4;
        using Image = lcompute::Image<float>;
        static constexpr uint32_t capacity = 65536u;
        static constexpr uint32_t update_budget = 8192u;

        Image position, normal, coverage_sum;
        lcompute::Shader2D<Image, uint32_t, uint32_t> coverage_resolve;
        lcompute::Buffer<U4> keys, request_keys;
        lcompute::Buffer<F4> values, requests, projected;
        lcompute::Shader1D<F3, F3, F3, F3> project;
        size_t projection_slots = 0u;
        uint64_t projection_revision = std::numeric_limits<uint64_t>::max();
        lcompute::Buffer<uint32_t> owners;
        lcompute::Buffer<float> variance;
        lcompute::Buffer<luisa::uint2> cache_stats;
        lcompute::Shader2D<Image, F3, F3, F3, F3, float, uint32_t, uint32_t, bool, bool> visibility;
        lcompute::Shader2D<Image, uint32_t, uint32_t, bool, uint32_t, bool, bool> direct;
        lcompute::Shader2D<Image, uint32_t, uint32_t, float, bool, bool, uint32_t, bool> indirect;
        lcompute::Shader1D<bool> clear;
        lcompute::Shader1D<uint32_t, uint32_t, float, bool> update;
        luisa::uint2 size;
        float cell;
        bool compact_mode, voxel_mode, cache_mode, raster_mode;
        uint32_t coverage_mode;
        bool cone_mode;
        std::unique_ptr<FarFieldCones> far_field;
        bool initialized = false, previous_spatial = false;
        float previous_environment = 0.f;
        uint32_t update_cursor = 0u;
        uint64_t cache_epoch = std::numeric_limits<uint64_t>::max();

    public:
        std::array<double, 4> timings{};
        std::array<uint64_t, 2> hit_miss{};
        DeferredPath(lcompute::Device &gpu, SoftwareScene &scene, luisa::uint2 resolution,
            lcompute::Buffer<uint32_t> &beam_cache, bool compact, bool voxel, bool cache, bool raster, uint32_t coverage, bool cone)
            : size(resolution), compact_mode(compact), voxel_mode(voxel), cache_mode(cache), raster_mode(raster), coverage_mode(coverage), cone_mode(cone)
        {
            using namespace lcompute;
            if (cone && !cache && scene.voxel_ready) far_field = std::make_unique<FarFieldCones>(gpu, scene);
            position = gpu.create_image<float>(PixelStorage::FLOAT4, size);
            normal = gpu.create_image<float>(PixelStorage::FLOAT4, size);
            if (coverage_mode > 1u)
            {
                coverage_sum = gpu.create_image<float>(PixelStorage::FLOAT4, size);
                coverage_resolve = gpu.compile<2>([&](ImageFloat output, UInt index, UInt count) {
                    auto xy = dispatch_id().xy();
                    Float3 value = output.read(xy).xyz();
                    if_(index != 0u, [&] { value += coverage_sum->read(xy).xyz(); });
                    if_(index + 1u == count, [&] {
                        output.write(xy, make_float4(value / cast<float>(count), 1.f));
                    }).else_([&] { coverage_sum->write(xy, make_float4(value, 1.f)); });
                });
            }
            size_t pixels = size_t(size.x) * size.y;
            keys = gpu.create_buffer<U4>(cache ? capacity : 1u);
            values = gpu.create_buffer<F4>(cache ? capacity : 1u);
            owners = gpu.create_buffer<uint32_t>(cache ? capacity : 1u);
            variance = gpu.create_buffer<float>(cache ? capacity : 1u);
            request_keys = gpu.create_buffer<U4>(cache ? pixels : 1u);
            requests = gpu.create_buffer<F4>(cache ? pixels : 1u);
            cache_stats = gpu.create_buffer<luisa::uint2>(cache ? pixels : 1u);
            size_t slots = beam_cache.size() / primary_stride * primary_capacity;
            if (raster && slots * 3u * sizeof(F4) <= 64u * 1024u * 1024u) projection_slots = slots;
            projected = gpu.create_buffer<F4>(std::max(size_t(1), projection_slots * 3u));
            // Small, fixed world-space cells. Triangle and side form part of
            // the key so adjacent unrelated surfaces cannot share entries.
            auto lo = scene.light_grid_min;
            auto ext = scene.light_grid_scale;
            float diagonal2 = 0.f;
            for (int i = 0; i < 3; ++i) {
                float e = float(scene.light_grid_dim) / std::max(ext[i], 1e-12f);
                diagonal2 += e * e;
            }
            cell = std::max(std::sqrt(diagonal2) / 2048.f, 1e-4f);
            const float inv_cell = 1.f / cell;
            auto key_for = [inv_cell, lo, &scene](Float3 p, UInt id, Float3 n) {
                UInt side = select(0u, 0x80000000u, dot(n, scene.normals->read(id).xyz()) < 0.f);
                return make_uint4(as<uint32_t>(cast<int>(floor((p.x - lo[0]) * inv_cell))),
                    as<uint32_t>(cast<int>(floor((p.y - lo[1]) * inv_cell))),
                    as<uint32_t>(cast<int>(floor((p.z - lo[2]) * inv_cell))), id | side);
            };
            auto slot_for = [](UInt4 k) {
                return sample_hash(k.x ^ sample_hash(k.y) ^ sample_hash(k.z) ^ sample_hash(k.w)) & (capacity - 1u);
            };
            auto equal = [](UInt4 a, UInt4 b) {
                return (a.x == b.x) & (a.y == b.y) & (a.z == b.z) & (a.w == b.w);
            };
            project = gpu.compile<1>([&](Float3 camera, Float3 forward, Float3 right, Float3 up) {
                UInt i = dispatch_id().x;
                UInt base = (i / primary_capacity) * primary_stride;
                UInt slot = i % primary_capacity, count = beam_cache->read(base);
                if_((count != SoftwareScene::invalid) & (slot < count), [&] {
                    UInt id = beam_cache->read(base + 1u + slot);
                    auto tri = scene.triangle(id);
                    auto a = tri.a - camera, b = tri.b - camera, c = tri.c - camera;
                    Float za = dot(a, forward), zb = dot(b, forward), zc = dot(c, forward);
                    Float4 pa = make_float4(0.f), pb = make_float4(0.f), pc = make_float4(0.f);
                    if_((za > 1e-5f) & (zb > 1e-5f) & (zc > 1e-5f), [&] {
                        Float2 p = make_float2(dot(a, right), dot(a, up)) / za;
                        Float2 u = make_float2(dot(b, right), dot(b, up)) / zb - p;
                        Float2 v = make_float2(dot(c, right), dot(c, up)) / zc - p;
                        Float det = edge_difference(u.x, v.y, u.y, v.x);
                        Float scale = max(dot(u, u), dot(v, v));
                        if_(abs(det) > max(1e-14f, scale * 1e-5f), [&] {
                            pa = make_float4(p.x, p.y, 1.f / za, 1.f / det);
                            pb = make_float4(u.x, u.y, 1.f / zb, 0.f);
                            pc = make_float4(v.x, v.y, 1.f / zc, 0.f);
                        });
                    });
                    projected->write(i * 3u, pa);
                    projected->write(i * 3u + 1u, pb);
                    projected->write(i * 3u + 2u, pc);
                });
            });
            visibility = gpu.compile<2>([&](ImageFloat output, Float3 camera, Float3 forward,
                Float3 right, Float3 up, Float tan_fov, UInt seed, UInt tile, Bool beams, Bool raster) {
                auto xy = dispatch_id().xy(), wh = dispatch_size().xy();
                UInt pixel = xy.y * wh.x + xy.x;
                UInt hash = sample_hash(pixel) ^ seed;
                Float jx = sample_dimension(scene.directions, 0u, 0u, hash);
                Float jy = sample_dimension(scene.directions, 0u, 1u, hash);
                Float sx = (2.f * (cast<float>(xy.x) + jx) - cast<float>(wh.x)) / cast<float>(wh.y);
                Float sy = 1.f - 2.f * (cast<float>(xy.y) + jy) / cast<float>(wh.y);
                auto ray = normalize(forward + tan_fov * (sx * right + sy * up));
                UInt offset = ((xy.y / tile) * ((wh.x + tile - 1u) / tile) + xy.x / tile) * primary_stride;
                Float t = 1e30f;
                UInt id = SoftwareScene::invalid;
                Bool fallback = true;
                if_(raster & beams, [&] {
                    UInt count = beam_cache->read(offset);
                    if_(count != SoftwareScene::invalid, [&] {
                        fallback = false;
                        UInt base = offset / primary_stride * primary_capacity;
                        Float2 sample = make_float2(sx, sy) * tan_fov;
                        Float forward_component = dot(ray, forward);
                        for (auto k : dynamic_range(count))
                        {
                            UInt i = (base + k) * 3u;
                            auto a = projected->read(i);
                            auto b = projected->read(i + 1u);
                            auto c = projected->read(i + 2u);
                            if_(a.w == 0.f, [&] { fallback = true; break_(); });
                            Float2 d = sample - a.xy();
                            Float w1 = edge_difference(d.x, c.y, d.y, c.x) * a.w;
                            Float w2 = edge_difference(b.x, d.y, b.y, d.x) * a.w;
                            Float w0 = 1.f - w1 - w2;
                            Float min_w = min(w0, min(w1, w2));
                            // Near-edge ambiguity, clipped triangles, and close
                            // depth ties all use robust exact triangle tracing.
                            if_(min_w >= -1e-4f, [&] {
                                if_(min_w <= 1e-4f, [&] { fallback = true; break_(); });
                                Float inv_z = w0 * a.z + w1 * b.z + w2 * c.z;
                                Float distance = 1.f / max(inv_z * forward_component, 1e-30f);
                                if_(abs(distance - t) < max(1e-5f, distance * 1e-5f), [&] {
                                    fallback = true; break_();
                                });
                                if_(distance < t, [&] {
                                    t = distance;
                                    id = beam_cache->read(offset + 1u + k);
                                });
                            });
                        }
                    });
                });
                if_(fallback, [&] {
                    TraceStats s;
                    auto [distance, hit] = trace_software(scene, camera, ray, 1e30f, false, Bool(false),
                        s.paths, s.shadows, s.boxes, s.triangles, SoftwareScene::invalid, &beam_cache, offset, beams, compact, voxel);
                    t = distance; id = hit;
                });
                Float4 P = make_float4(0.f), N = make_float4(0.f);
                Float3 L = make_float3(0.f);
                if_(id != SoftwareScene::invalid, [&] {
                    Float3 n = scene.normals->read(id).xyz();
                    if_(dot(n, ray) > 0.f, [&] { n = -n; });
                    P = make_float4(camera + ray * t, cast<float>(id + 1u));
                    N = make_float4(n, t);
                    L = scene.materials->read(scene.material_ids->read(id) * 2u + 1u).xyz();
                });
                position->write(xy, P); normal->write(xy, N);
                output.write(xy, make_float4(L, 1.f));
            });
            direct = gpu.compile<2>([&](ImageFloat output, UInt spp, UInt seed, Bool spatial, UInt proposals, Bool oriented, Bool adaptive) {
                auto xy = dispatch_id().xy(), wh = dispatch_size().xy();
                auto p = position->read(xy);
                if_(p.w > 0.f, [&] {
                    UInt id = cast<uint32_t>(p.w) - 1u;
                    auto a = scene.materials->read(scene.material_ids->read(id) * 2u).xyz();
                    if_(max(a.x, max(a.y, a.z)) > 0.f, [&] {
                        auto n = normal->read(xy).xyz();
                        UInt h = sample_hash(xy.y * wh.x + xy.x) ^ seed ^ 0x8c4a351du;
                        Float3 sum = make_float3(0.f);
                        UInt hint = SoftwareScene::invalid, count = spp;
                        // Independent pilot samples determine the production
                        // budget; they are never included in the estimate.
                        if_(adaptive & (spp >= 8u), [&] {
                            UInt pilot_seed = sample_hash(h ^ 0x7f4a7c15u);
                            auto x = probe_primary_direct(scene, p.xyz(), n, 0u, pilot_seed, spatial,
                                nullptr, compact, voxel, proposals, oriented, &hint);
                            auto y = probe_primary_direct(scene, p.xyz(), n, 1u, pilot_seed, spatial,
                                nullptr, compact, voxel, proposals, oriented, &hint);
                            auto luma = make_float3(.2126f, .7152f, .0722f);
                            Float l0 = dot(x, luma), l1 = dot(y, luma);
                            Float variation = abs(l0 - l1) / max(l0 + l1, 1e-8f);
                            // All-zero pilots can mean missed emitters: retain
                            // the maximum budget rather than assume darkness.
                            if_(l0 + l1 > 1e-6f, [&] {
                                count = max(4u, min(spp, cast<uint32_t>(ceil(cast<float>(spp) *
                                    clamp(.25f + variation * 1.5f, .25f, 1.f)))));
                            });
                        });
                        for (auto i : dynamic_range(count))
                            sum += probe_primary_direct(scene, p.xyz(), n, i, h, spatial, nullptr, compact, voxel, proposals, oriented, &hint);
                        output.write(xy, make_float4(output.read(xy).xyz() + a * sum / cast<float>(count), 1.f));
                    });
                });
            });
            indirect = gpu.compile<2>([&, key_for, slot_for, equal](ImageFloat output, UInt spp, UInt seed,
                Float environment, Bool spatial, Bool cache, UInt cursor, Bool report) {
                auto xy = dispatch_id().xy(), wh = dispatch_size().xy();
                auto p = position->read(xy);
                UInt pixel = xy.y * wh.x + xy.x;
                UInt hits = 0u, misses = 0u;
                if_(p.w == 0.f, [&] {
                    output.write(xy, make_float4(make_float3(environment), 1.f));
                }).else_([&] {
                    UInt id = cast<uint32_t>(p.w) - 1u;
                    auto a = scene.materials->read(scene.material_ids->read(id) * 2u).xyz();
                    if_(max(a.x, max(a.y, a.z)) > 0.f, [&] {
                        auto n = normal->read(xy).xyz();
                        UInt h = sample_hash(pixel) ^ seed ^ 0x9e3779b9u;
                        Float3 sum = make_float3(0.f);
                        for (auto i : dynamic_range(spp))
                        {
                            auto d = sample_cosine(n, sample_dimension(scene.directions, i, 0u, h),
                                sample_dimension(scene.directions, i, 1u, h));
                            auto o = offset_ray(p.xyz(), n);
                            auto [t, hit] = probe_trace(scene, o, d, 1e30f, false, nullptr, compact, voxel);
                            if_(hit == SoftwareScene::invalid, [&] { sum += make_float3(environment); })
                                .else_([&] {
                                    auto q = o + d * t;
                                    Float3 qn = scene.normals->read(hit).xyz();
                                    if_(dot(qn, d) > 0.f, [&] { qn = -qn; });
                                    Bool found = false;
                                    if_(cache, [&] {
                                        auto key = key_for(q, hit, qn);
                                        UInt slot = slot_for(key);
                                        auto value = values->read(slot);
                                        Float lum = dot(value.xyz(), make_float3(.2126f, .7152f, .0722f));
                                        Float error = sqrt(max(variance->read(slot), 0.f) /
                                            max(value.w * max(value.w - 1.f, 1.f), 1.f));
                                        Bool confident = (value.w >= 16.f) &
                                            (error <= .25f * max(lum, .01f)) & ((lum > .001f) | (value.w >= 32.f));
                                        if_(confident & equal(keys->read(slot), key), [&] {
                                            sum += value.xyz(); found = true;
                                            if_(report, [&] { hits += 1u; });
                                        });
                                        if_(report & !found, [&] { misses += 1u; });
                                        // One request per pixel, unique owner per slot.
                                        if_((i == 0u) & (((slot - cursor) & (capacity - 1u)) < update_budget), [&] {
                                            request_keys->write(pixel, key);
                                            requests->write(pixel, make_float4(q, 0.f));
                                            owners->atomic(slot).fetch_min(pixel);
                                        });
                                    });
                                    if_(!found, [&] {
                                        if (far_field)
                                            sum += secondary_cone_radiance(scene, *far_field, q, qn, hit, i, h,
                                                environment, spatial, compact, voxel);
                                        else sum += secondary_radiance(scene, q, qn, hit, i, h, environment, spatial, nullptr, compact, voxel);
                                    });
                                });
                        }
                        output.write(xy, make_float4(output.read(xy).xyz() + a * sum / cast<float>(spp), 1.f));
                    });
                });
                if_(report, [&] { cache_stats->write(pixel, make_uint2(hits, misses)); });
            });
            clear = gpu.compile<1>([&](Bool invalidate) {
                UInt i = dispatch_id().x;
                owners->write(i, SoftwareScene::invalid);
                if_(invalidate, [&] {
                    values->write(i, make_float4(0.f));
                    variance->write(i, 0.f);
                    keys->write(i, make_uint4(SoftwareScene::invalid));
                });
            });
            update = gpu.compile<1>([&, equal](UInt cursor, UInt seed, Float environment, Bool spatial) {
                UInt slot = (cursor + dispatch_id().x) & (capacity - 1u);
                UInt pixel = owners->read(slot);
                if_(pixel != SoftwareScene::invalid, [&] {
                    auto key = request_keys->read(pixel);
                    auto p = requests->read(pixel).xyz();
                    UInt id = key.w & 0x7fffffffu;
                    Float3 n = scene.normals->read(id).xyz();
                    if_((key.w & 0x80000000u) != 0u, [&] { n = -n; });
                    UInt h = sample_hash(slot ^ seed ^ 0x243f6a88u);
                    Float3 sum = make_float3(0.f);
                    const auto luminance = make_float3(.2126f, .7152f, .0722f);
                    Float batch_mean = 0.f, batch_m2 = 0.f;
                    for (auto i : dynamic_range(4u))
                    {
                        auto v = secondary_radiance(scene, p, n, id, i, h, environment, spatial, nullptr, compact, voxel);
                        sum += v;
                        Float l = dot(v, luminance), d = l - batch_mean;
                        batch_mean += d / cast<float>(i + 1u);
                        batch_m2 += d * (l - batch_mean);
                    }
                    auto old = values->read(slot);
                    Float count = 0.f, old_m2 = 0.f;
                    if_(equal(key, keys->read(slot)), [&] {
                        count = min(old.w, 60.f);
                        old_m2 = variance->read(slot) * count / max(old.w, 1.f);
                    });
                    Float delta = batch_mean - dot(old.xyz(), luminance);
                    Float m2 = old_m2 + batch_m2 + delta * delta * count * 4.f / (count + 4.f);
                    variance->write(slot, max(m2, 0.f));
                    values->write(slot, make_float4((old.xyz() * count + sum) / (count + 4.f), count + 4.f));
                    keys->write(slot, key);
                });
            });
        }

        bool compact() const { return compact_mode; }
        bool voxel() const { return voxel_mode; }
        bool cache_enabled() const { return cache_mode; }
        bool raster_enabled() const { return raster_mode; }
        uint32_t coverage() const { return coverage_mode; }
        bool cones() const { return cone_mode; }
        size_t bytes() const
        {
            size_t pixels = size_t(size.x) * size.y;
            return pixels * (coverage_mode > 1u ? 3u : 2u) * sizeof(F4) +
                (cache_mode ? pixels : 1u) * (sizeof(U4) + sizeof(F4) + sizeof(luisa::uint2)) +
                (cache_mode ? capacity : 1u) * (sizeof(U4) + sizeof(F4) + sizeof(uint32_t) + sizeof(float)) +
                std::max(size_t(1), projection_slots * 3u) * sizeof(F4) + (far_field ? far_field->bytes() : 0u);
        }
        void render(lcompute::Stream &stream, Image &output, F3 camera, F3 forward, F3 right, F3 up,
            float fov, uint32_t seed, float environment, bool spatial, uint32_t tile, bool beams,
            uint32_t direct_spp, uint32_t indirect_spp, bool cache, bool profile,
            bool raster, uint64_t revision, bool report, uint32_t proposals, bool oriented, bool adaptive, uint64_t epoch)
        {
            timings = {}; hit_miss = {};
            report = report && cache;
            if (cache_epoch != epoch)
            {
                cache_epoch = epoch; initialized = false; update_cursor = 0u;
                if (far_field) far_field->invalidate();
            }
            auto start = std::chrono::steady_clock::now();
            if (far_field) far_field->prepare(stream, seed, spatial);
            auto finish = [&](size_t i) {
                if (!profile) return;
                stream.synchronize();
                auto now = std::chrono::steady_clock::now();
                timings[i] += std::chrono::duration<double, std::milli>(now - start).count();
                start = now;
            };
            raster = raster && beams && projection_slots != 0u;
            if (raster && projection_revision != revision)
            {
                stream << project(camera, forward, right, up).dispatch(uint32_t(projection_slots));
                projection_revision = revision;
            }
            // Each coverage sample is a complete independently jittered
            // visibility/lighting evaluation. Never reuse a previous frame.
            // Cache refresh remains bounded: only the first coverage pass
            // may publish requests and run the update shader.
            uint32_t count = coverage_mode;
            for (uint32_t k = 0u; k < count; ++k)
            {
                uint32_t local_seed = seed ^ (k * 0x9e3779b9u);
                stream << visibility(output, camera, forward, right, up, fov, local_seed, tile, beams, raster).dispatch(size);
                finish(0);
                stream << direct(output, direct_spp, local_seed, spatial, proposals, oriented, adaptive).dispatch(size);
                finish(1);
                if (cache && k == 0u)
                {
                    bool reset = !initialized || previous_environment != environment || previous_spatial != spatial;
                    stream << clear(reset).dispatch(capacity);
                    initialized = true; previous_environment = environment; previous_spatial = spatial;
                }
                else if (!cache) initialized = false;
                // Later coverage passes use exact indirect transport; they
                // neither overwrite request owners nor increase update work.
                stream << indirect(output, indirect_spp, local_seed, environment, spatial,
                    cache && k == 0u, update_cursor, report && k == 0u).dispatch(size);
                finish(2);
                if (cache && k == 0u)
                {
                    stream << update(update_cursor, local_seed, environment, spatial).dispatch(update_budget);
                    update_cursor = (update_cursor + update_budget) & (capacity - 1u);
                }
                if (count > 1u) stream << coverage_resolve(output, k, count).dispatch(size);
                finish(3);
            }
            if (report)
            {
                std::vector<luisa::uint2> readback(size_t(size.x) * size.y);
                stream << cache_stats.copy_to(readback.data()) << lcompute::synchronize();
                for (auto v : readback) { hit_miss[0] += v.x; hit_miss[1] += v.y; }
            }
        }
    };
}
