#pragma once

#include "sources/experiment.h"
#include "sources/reservoir.h"
#include <imgui.h>

namespace research::restir
{
    using namespace lcompute;

    static Float target(Float3 radiance)
    {
        return max(dot(radiance, make_float3(.2126f, .7152f, .0722f)), 0.f) + 1e-4f;
    }

    static UInt hash(UInt x)
    {
        x ^= x >> 16u;
        x *= 0x7feb352du;
        x ^= x >> 15u;
        x *= 0x846ca68bu;
        x ^= x >> 16u;
        return x;
    }

    static Float uniform(UInt seed)
    {
        return cast<float>(hash(seed) >> 8u) * (1.f / 16777216.f);
    }

    struct Reservoir {
        UInt seed = 0u;
        UInt count = 0u;
        Float3 rgb = make_float3(0.f);
        Float sum = 0.f;

        void add(UInt candidate, Float3 value, Float w, UInt m, Float u)
        {
            Float weight = reservoir::merge_weight(target(value), w, cast<float>(m));
            Float total = sum + weight;
            if_(u * total < weight, [&] {
                seed = candidate;
                rgb = value;
            });
            sum = total;
            count += m;
        }

        Float weight()
        {
            return reservoir::contribution_weight(sum, max(cast<float>(count), 1.f), target(rgb));
        }
    };

    // Double-buffered geometry and direct-light reservoirs permit safe reprojection.
    // Direct spatial reservoirs persist across frames; residual history is pixel-local.
    struct History {
        Buffer<luisa::float4> surface, direct_sample, final_direct_sample, indirect_sample;
        Buffer<luisa::float4> fresh, endpoint, suffix, paired;
        Buffer<luisa::uint2> direct_meta, final_direct_meta, indirect_meta;
        Buffer<luisa::uint2> duplication;
        Buffer<uint32_t> neighbors;

        History(Device &gpu, luisa::uint2 size)
        {
            size_t n = size_t(size.x) * size.y;
            surface = gpu.create_buffer<luisa::float4>(2 * n);
            direct_sample = gpu.create_buffer<luisa::float4>(n);
            direct_meta = gpu.create_buffer<luisa::uint2>(n);
            final_direct_sample = gpu.create_buffer<luisa::float4>(n);
            final_direct_meta = gpu.create_buffer<luisa::uint2>(n);
            indirect_sample = gpu.create_buffer<luisa::float4>(n);
            indirect_meta = gpu.create_buffer<luisa::uint2>(n);
            duplication = gpu.create_buffer<luisa::uint2>(n);
            neighbors = gpu.create_buffer<uint32_t>(n);
            fresh = gpu.create_buffer<luisa::float4>(2 * n);
            endpoint = gpu.create_buffer<luisa::float4>(2 * n);
            suffix = gpu.create_buffer<luisa::float4>(2 * n);
            paired = gpu.create_buffer<luisa::float4>(n);
        }
    };

    static Float4 pack_surface(PrimarySurface &surface)
    {
        return make_float4(surface.position, select(-1.f, cast<float>(surface.id),
            surface.id != 0xffffffffu));
    }

    static Float3 normal(const GpuScene &scene, Float4 surface, Float3 camera)
    {
        auto [a, e1, e2] = transport::read_geometry(scene, cast<uint32_t>(surface.w));
        Float3 n = normalize(cross(e1, e2));
        if_(dot(n, surface.xyz() - camera) > 0.f, [&] { n = -n; });
        return n;
    }

    // Global emitter-area domain: shifting a stored light sample to a new
    // receiver has unit domain Jacobian. Visibility and MIS are recomputed.
    static Float3 reconnect(const GpuScene &scene, Float4 surface, Float3 camera,
        UInt seed, UInt max_depth, bool visibility = false)
    {
        Float3 result = make_float3(0.f);
        if (scene.light_count)
        {
            if_(surface.w >= 0.f, [&] {
                UInt light_id = transport::sample_light(scene, uniform(seed ^ 0x37a4d931u),
                    uniform(seed ^ 0xb5297a4du));
                Float2 uv = make_float2(uniform(seed ^ 0x8c4d93b1u),
                    uniform(seed ^ 0x91e10da5u));
                result = transport::direct(scene, surface.xyz(), normal(scene, surface, camera),
                    transport::read_color(scene, cast<uint32_t>(surface.w)),
                    light_id, uv, max_depth > 1u, visibility);
            });
        }
        return result;
    }

    static Bool compatible(const GpuScene &scene, Float4 a, Float4 b,
        Float3 camera, Float3 other_camera, Float footprint, Float tolerance)
    {
        Bool good = false;
        if_((a.w >= 0.f) & (b.w >= 0.f), [&] {
            auto delta = b.xyz() - a.xyz();
            Float3 na = normal(scene, a, camera);
            Float3 nb = normal(scene, b, other_camera);
            auto ca = transport::read_color(scene, cast<uint32_t>(a.w));
            auto cb = transport::read_color(scene, cast<uint32_t>(b.w));
            Float color_delta = length(ca - cb);
            good = (dot(na, nb) > .9f) & (color_delta < .25f) &
                (length(delta) < tolerance * footprint) &
                (max(abs(dot(na, delta)), abs(dot(nb, delta))) <
                    max(.5f * footprint, 1e-4f));
        });
        return good;
    }

    static Float footprint(Float4 surface, Float3 camera, Float tan_fov, UInt height)
    {
        return max(length(surface.xyz() - camera) * 2.f * tan_fov / cast<float>(height), 1e-4f);
    }

    static Int2 reproject(Float4 surface, Float3 camera, Float3 forward,
        Float3 right, Float3 up, Float tan_fov, UInt2 size)
    {
        Int2 pixel = make_int2(-1);
        Float3 delta = surface.xyz() - camera;
        Float z = dot(delta, forward);
        if_((surface.w >= 0.f) & (z > 1e-5f), [&] {
            Float sx = dot(delta, right) / (z * tan_fov);
            Float sy = dot(delta, up) / (z * tan_fov);
            Float x = .5f * (sx * cast<float>(size.y) + cast<float>(size.x));
            Float y = .5f * (1.f - sy) * cast<float>(size.y);
            // Reject before conversion to avoid overflow from grazing rays.
            if_((x >= 0.f) & (y >= 0.f) & (x < cast<float>(size.x)) &
                (y < cast<float>(size.y)), [&] {
                pixel = make_int2(cast<int>(floor(x)), cast<int>(floor(y)));
            });
        });
        return pixel;
    }

    static Bool inside(Int2 p, UInt2 size)
    {
        return (p.x >= 0) & (p.y >= 0) & (p.x < cast<int>(size.x)) &
            (p.y < cast<int>(size.y));
    }

    static UInt linear(Int2 p, UInt2 size)
    {
        return cast<uint32_t>(p.x) + cast<uint32_t>(p.y) * size.x;
    }

    static Float compatibility_score(const GpuScene &scene, Float4 a, Float4 b, Float3 camera)
    {
        Float score = 0.f;
        if_((a.w >= 0.f) & (b.w >= 0.f), [&] {
            Float3 na = normal(scene, a, camera);
            Float3 nb = normal(scene, b, camera);
            Float scale = max(.1261566261f * min(length(a.xyz() - camera),
                length(b.xyz() - camera)), 1e-4f);
            Float n = max(dot(na, nb), 0.f);
            Float n2 = n * n;
            Float n4 = n2 * n2;
            score = n4 * n4 * exp(-length(a.xyz() - b.xyz()) / scale);
        });
        return score;
    }

    // Stochastic reciprocal matching in shifted 2x2 tiles. All three perfect
    // matchings have support. Geometry scores depend on receivers, not suffixes.
    // Incomplete edge tiles are canonical-only; there are no cross-tile writes.
    template<typename H>
    static auto neighbor_shader(Device &gpu, const GpuScene &scene, H &history)
    {
        auto &surface = history.surface;
        auto &neighbors = history.neighbors;

        return gpu.compile<2>([&](Float3 camera, UInt frame, UInt seed, UInt guided) {
            auto xy = dispatch_id().xy();
            auto size = dispatch_size().xy();
            UInt index = xy.x + xy.y * size.x;
            UInt current = (frame & 1u) * size.x * size.y;
            Int2 offset = make_int2(cast<int>(frame & 1u), cast<int>((frame >> 1u) & 1u));
            Int2 pixel = make_int2(cast<int>(xy.x), cast<int>(xy.y));
            Int2 tile = ((pixel + offset) / 2) * 2 - offset;

            if_(inside(tile, size) & inside(tile + make_int2(1), size), [&] {
                if_((pixel.x == tile.x) & (pixel.y == tile.y), [&] {
                    UInt a = linear(tile, size);
                    UInt b = a + 1u;
                    UInt c = a + size.x;
                    UInt d = c + 1u;
                    Float h = 1.f, v = 1.f, diagonal = 1.f;

                    if_(guided != 0u, [&] {
                        auto sa = surface->read(current + a);
                        auto sb = surface->read(current + b);
                        auto sc = surface->read(current + c);
                        auto sd = surface->read(current + d);

                        h = .001f + sqrt(compatibility_score(scene, sa, sb, camera) *
                            compatibility_score(scene, sc, sd, camera));
                        v = .001f + sqrt(compatibility_score(scene, sa, sc, camera) *
                            compatibility_score(scene, sb, sd, camera));
                        diagonal = .001f + sqrt(compatibility_score(scene, sa, sd, camera) *
                            compatibility_score(scene, sb, sc, camera));
                    });

                    Float choice = uniform(hash(index ^ hash(frame + seed) ^ 0x4cf5ad43u)) *
                        (h + v + diagonal);

                    if_(choice < h, [&] {
                        neighbors->write(a, b); neighbors->write(b, a);
                        neighbors->write(c, d); neighbors->write(d, c);
                    }).else_([&] {
                        if_(choice < h + v, [&] {
                            neighbors->write(a, c); neighbors->write(c, a);
                            neighbors->write(b, d); neighbors->write(d, b);
                        }).else_([&] {
                            neighbors->write(a, d); neighbors->write(d, a);
                            neighbors->write(b, c); neighbors->write(c, b);
                        });
                    });
                });
            }).else_([&] {
                neighbors->write(index, index);
            });
        });
    }

    // Cosine continuation density in endpoint-area measure.
    struct Connection {
        Float density = 0.f;
        Float side = 0.f;
        Float3 value = make_float3(0.f);
    };

    static Connection connection(const GpuScene &scene, Float4 receiver,
        Float4 endpoint, Float3 suffix, Float3 camera, Float primary_radius, bool visibility)
    {
        Connection result;
        if_((receiver.w >= 0.f) & (endpoint.w >= 0.f), [&] {
            auto [a, e1, e2] = transport::read_geometry(scene, cast<uint32_t>(endpoint.w));
            Float3 ny = normalize(cross(e1, e2));
            Float3 nx = normal(scene, receiver, camera);
            Float eps = transport::epsilon(receiver.xyz());
            Float3 origin = receiver.xyz() + nx * eps;
            Float3 delta = endpoint.xyz() - origin;
            Float distance2 = dot(delta, delta);
            Float distance = sqrt(distance2);
            Float3 direction = delta / max(distance, 1e-12f);
            Float cosine = max(dot(nx, direction), 0.f);
            Float signed_cosine = dot(ny, -direction);
            Float3 color = transport::read_color(scene, cast<uint32_t>(receiver.w));
            Float density = (cosine * .31830988618f) * abs(signed_cosine) / max(distance2, 1e-30f);
            // Diffuse-only footprint criterion: the area represented by the
            // continuation must exceed the approximate primary pixel footprint.
            // Apply identically in both directions to preserve the common domain.
            Bool footprint_ok = density * (16.f * primary_radius * primary_radius) <= 1.f;

            if_(footprint_ok & (distance > 4.f * eps) & (cosine > 1e-6f) &
                (abs(signed_cosine) > 1e-6f) &
                (max(color.x, max(color.y, color.z)) > 0.f), [&] {
                Bool visible = true;
                if (visibility)
                {
                    auto [t, blocker] = transport::trace(scene, origin, direction,
                        max(distance - max(2.f * eps, transport::epsilon(endpoint.xyz())), 0.f), true);
                    visible = blocker == 0xffffffffu;
                }

                if_(visible, [&] {
                    Float bsdf = cosine * .31830988618f;
                    result.density = density;
                    result.side = signed_cosine;
                    auto light = transport::read_light(scene, cast<uint32_t>(endpoint.w));
                    Float3 d = endpoint.xyz() - receiver.xyz();
                    Float area = .5f * length(cross(e1, e2));
                    Float light_pdf = light.w * dot(d, d) /
                        max(area * abs(signed_cosine), 1e-30f);
                    Float mis = select(1.f, transport::power(bsdf, light_pdf), light.w > 0.f);
                    result.value = color * (suffix + light.xyz() * mis);
                });
            });
        });
        return result;
    }

    // Pairwise balance MIS on the common visible same-side endpoint domain.
    // Canonical samples outside that domain keep their full contribution.
    static std::pair<Float3, Float3> reconnect_pair(const GpuScene &scene, Float4 receiver,
        Float4 other, Float4 own_endpoint, Float3 own_suffix, Float3 own_value,
        Float4 incoming_endpoint, Float3 incoming_suffix, Float3 incoming_value,
        Float3 camera, Float3 other_camera, Float radius, Float other_radius)
    {
        Float3 result = own_value;
        Float3 other_result = incoming_value;

        if_((receiver.w >= 0.f) & (other.w >= 0.f), [&] {
            auto own = connection(scene, receiver, own_endpoint, own_suffix, camera, radius, false);
            auto reverse = connection(scene, other, own_endpoint, own_suffix, other_camera, other_radius, true);
            auto source = connection(scene, other, incoming_endpoint, incoming_suffix, other_camera, other_radius, false);
            auto shifted = connection(scene, receiver, incoming_endpoint, incoming_suffix, camera, radius, true);

            if_((own.density > 0.f) & (reverse.density > 0.f) &
                (own.side * reverse.side > 0.f), [&] {
                Float3 emission = transport::read_light(scene, cast<uint32_t>(receiver.w)).xyz();
                Float balance = reservoir::balance(own.density, reverse.density);
                result = emission + (own_value - emission) * balance;
                other_result += reverse.value * (1.f - balance);
            });

            if_((source.density > 0.f) & (shifted.density > 0.f) &
                (source.side * shifted.side > 0.f), [&] {
                Float balance = reservoir::balance(shifted.density, source.density);
                result += shifted.value * balance;
                Float3 emission = transport::read_light(scene, cast<uint32_t>(other.w)).xyz();
                other_result -= (incoming_value - emission) * balance;
            });
        });

        return {result, other_result};
    }

    static auto temporal_shader(Device &gpu, const GpuScene &scene, History &history)
    {
        auto &surface = history.surface;
        auto &dm = history.direct_meta;
        auto &ds = history.direct_sample;
        auto &fm = history.final_direct_meta;
        auto &fs = history.final_direct_sample;
        auto &im = history.indirect_meta;
        auto &is = history.indirect_sample;
        auto &duplication = history.duplication;
        auto &fresh = history.fresh;
        auto &endpoints = history.endpoint;
        auto &suffixes = history.suffix;

        return gpu.compile<2>([&](Float3 camera, Float3 forward, Float3 right,
            Float3 up, Float tan_fov, Float environment, UInt max_depth,
            Float3 old_camera, Float3 old_forward, Float3 old_right, Float3 old_up,
            Float old_fov, UInt frame, UInt seed, UInt reset, UInt moved,
            UInt limit, UInt reproject_enabled, UInt duplicate_cap) {

            const auto xy = dispatch_id().xy();
            const auto size = dispatch_size().xy();
            UInt n = size.x * size.y;
            UInt index = xy.x + xy.y * size.x;
            UInt current = (frame & 1u) * n;
            UInt previous = n - current;
            UInt key = hash(index ^ hash(frame + seed));

            UInt path_seed = hash(key ^ 0x9e3779b9u);
            PrimarySurface primary;
            PathSuffix path;
            Float3 residual = sample_path(scene, xy, size, camera, forward,
                right, up, tan_fov, path_seed, max_depth, environment, &primary, &path);
            fresh->write(current + index, make_float4(residual, 1.f));
            endpoints->write(current + index, make_float4(path.position, select(-1.f,
                cast<float>(path.id), path.id != 0xffffffffu)));
            suffixes->write(current + index, make_float4(path.radiance, 0.f));
            Float4 receiver = pack_surface(primary);
            surface->write(current + index, receiver);

            Reservoir indirect;
            indirect.add(path_seed, residual, 1.f, 1u, 0.f);

            if_((reset == 0u) & (moved == 0u) & (limit > 1u), [&] {
                auto old_meta = im->read(index);
                auto old_sample = is->read(index);
                UInt m = min(old_meta.y, limit - 1u);
                if_(duplicate_cap != 0u, [&] {
                    Float fraction = cast<float>(duplication->read(index).y - 1u) / 288.f;
                    UInt cap = 1u + cast<uint32_t>(cast<float>(limit - 2u) * (1.f - clamp(fraction, 0.f, 1.f)));
                    m = min(m, cap);
                });
                indirect.add(old_meta.x, old_sample.xyz(), old_sample.w, m,
                    uniform(key ^ 0x43f629adu));
            });

            im->write(index, make_uint2(indirect.seed, indirect.count));
            is->write(index, make_float4(indirect.rgb, indirect.weight()));

            Reservoir direct;
            UInt light_seed = hash(key ^ 0x85ebca6bu);
            direct.add(light_seed, reconnect(scene, receiver, camera, light_seed, max_depth),
                1.f, 1u, 0.f);

            if_((reset == 0u) & (limit > 1u), [&] {
                Int2 p = make_int2(cast<int>(xy.x), cast<int>(xy.y));
                if_(moved != 0u, [&] {
                    p = reproject(receiver, old_camera, old_forward, old_right, old_up, old_fov, size);
                });

                if_(inside(p, size) & ((moved == 0u) | (reproject_enabled != 0u)), [&] {
                    UInt old_index = linear(p, size);
                    Bool reuse = moved == 0u;
                    if_(moved != 0u, [&] {
                        reuse = compatible(scene, receiver, surface->read(previous + old_index),
                            camera, old_camera, footprint(receiver, camera, tan_fov, size.y), 3.f);
                    });

                    if_(reuse, [&] {
                        auto old_meta = fm->read(old_index);
                        auto old_sample = fs->read(old_index);
                        UInt m = min(old_meta.y, limit - 1u);

                        // Optional, sample-dependent confidence heuristic.
                        // Disabled by default for raw estimator comparisons.
                        if_(duplicate_cap != 0u, [&] {
                            Float fraction = cast<float>(duplication->read(old_index).x - 1u) / 288.f;
                            UInt cap = 1u + cast<uint32_t>(cast<float>(limit - 2u) * (1.f - clamp(fraction, 0.f, 1.f)));
                            m = min(m, cap);
                        });

                        Float3 shifted = reconnect(scene, receiver, camera, old_meta.x, max_depth);
                        direct.add(old_meta.x, shifted, old_sample.w, m,
                            uniform(key ^ 0x682f3e6du));
                    });
                });
            });

            dm->write(index, make_uint2(direct.seed, direct.count));
            ds->write(index, make_float4(direct.rgb, direct.weight()));
        });
    }

    // Each reciprocal pair has exactly one owner. Evaluate the two cross
    // visibility rays once, then publish both balance-weighted estimates.
    static auto pair_shader(Device &gpu, const GpuScene &scene, History &history)
    {
        auto &surface = history.surface;
        auto &fresh = history.fresh;
        auto &endpoints = history.endpoint;
        auto &suffixes = history.suffix;
        auto &paired = history.paired;
        auto &neighbors = history.neighbors;

        return gpu.compile<2>([&](Float3 camera, Float tan_fov, UInt frame, UInt gate) {
            auto xy = dispatch_id().xy();
            auto size = dispatch_size().xy();
            UInt index = xy.x + xy.y * size.x;
            UInt current = (frame & 1u) * size.x * size.y;
            UInt neighbor = neighbors->read(index);

            if_(neighbor != index, [&] {
                if_(index < neighbor, [&] {
                    Float3 own = fresh->read(current + index).xyz();
                    Float3 other_value = fresh->read(current + neighbor).xyz();
                    Float4 receiver = surface->read(current + index);
                    Float4 other = surface->read(current + neighbor);

                    Bool reuse = true;
                    if_(gate != 0u, [&] {
                        Float radius = min(footprint(receiver, camera, tan_fov, size.y),
                            footprint(other, camera, tan_fov, size.y));
                        reuse = compatible(scene, receiver, other, camera, camera, radius, 3.f);
                    });

                    if_(reuse, [&] {
                        auto [a, b] = reconnect_pair(scene, receiver, other,
                            endpoints->read(current + index), suffixes->read(current + index).xyz(), own,
                            endpoints->read(current + neighbor), suffixes->read(current + neighbor).xyz(), other_value,
                            camera, camera, footprint(receiver, camera, tan_fov, size.y),
                            footprint(other, camera, tan_fov, size.y));
                        own = a;
                        other_value = b;
                    });

                    paired->write(index, make_float4(own, 1.f));
                    paired->write(neighbor, make_float4(other_value, 1.f));
                });
            }).else_([&] {
                paired->write(index, fresh->read(current + index));
            });
        });
    }

    static auto spatial_shader(Device &gpu, const GpuScene &scene, History &history)
    {
        auto &surface = history.surface;
        auto &dm = history.direct_meta;
        auto &ds = history.direct_sample;
        auto &fm = history.final_direct_meta;
        auto &fs = history.final_direct_sample;
        auto &im = history.indirect_meta;
        auto &is = history.indirect_sample;
        auto &paired = history.paired;
        auto &neighbors = history.neighbors;
        auto &fresh = history.fresh;
        auto &endpoints = history.endpoint;
        auto &suffixes = history.suffix;

        return gpu.compile<2>([&](ImageFloat output, Float3 camera, Float3 forward,
            Float3 right, Float3 up, Float tan_fov, Float environment, UInt max_depth,
            UInt frame, UInt seed, UInt direct_enabled, UInt replay_enabled, UInt gate,
            UInt suffix_enabled, UInt temporal_enabled, UInt limit,
            Float3 old_camera, Float3 old_forward, Float3 old_right, Float3 old_up,
            Float old_fov, UInt reset, UInt moved, UInt reproject_enabled) {

            const auto xy = dispatch_id().xy();
            const auto size = dispatch_size().xy();
            UInt index = xy.x + xy.y * size.x;
            UInt n = size.x * size.y;
            UInt current = (frame & 1u) * n;
            UInt previous = n - current;
            UInt key = hash(index ^ hash(frame + seed) ^ 0xb5297a4du);
            Float4 receiver = surface->read(current + index);
            auto d = ds->read(index);
            auto dmeta = dm->read(index);
            auto i = is->read(index);
            auto imeta = im->read(index);

            Reservoir direct, indirect;
            direct.add(dmeta.x, d.xyz(), d.w, dmeta.y, 0.f);
            indirect.add(imeta.x, i.xyz(), i.w, imeta.y, 0.f);

            UInt neighbor = neighbors->read(index);

            if_((direct_enabled != 0u) | (replay_enabled != 0u), [&] {
                if_(neighbor != index, [&] {
                    Bool use_direct = true;
                    if_(gate != 0u, [&] {
                        auto other = surface->read(current + neighbor);
                        Float radius = min(footprint(receiver, camera, tan_fov, size.y),
                            footprint(other, camera, tan_fov, size.y));
                        use_direct = compatible(scene, receiver, other, camera, camera, radius, 3.f);
                    });

                    if_((direct_enabled != 0u) & use_direct, [&] {
                        auto incoming = dm->read(neighbor);
                        auto old = ds->read(neighbor);
                        Float3 shifted = reconnect(scene, receiver, camera, incoming.x, max_depth);
                        direct.add(incoming.x, shifted, old.w, incoming.y, uniform(key ^ 0x43f629adu));
                    });

                    // Identity primary-sample replay retains full support for
                    // residual paths. Geometry-dependent gating is deliberately
                    // not applied to these seed-dependent proposals.
                    if_(replay_enabled != 0u, [&] {
                        auto incoming = im->read(neighbor);
                        auto old = is->read(neighbor);
                        PrimarySurface unused;
                        PathSuffix unused_suffix;
                        Float3 shifted = sample_path(scene, xy, size, camera, forward, right,
                            up, tan_fov, incoming.x, max_depth, environment, &unused, &unused_suffix);
                        indirect.add(incoming.x, shifted, old.w, incoming.y, uniform(key ^ 0x91e10da5u));
                    });
                });
            });

            // Store the selected spatial sample, not the pre-spatial seed.
            // Confidence is capped without changing the estimator's W.
            fm->write(index, make_uint2(direct.seed, min(direct.count, limit)));
            fs->write(index, make_float4(direct.rgb, direct.weight()));

            // Resampling used unoccluded targets. Trace visibility only for
            // the selected light and retain the original target normalization.
            Float3 visible = reconnect(scene, receiver, camera, direct.seed, max_depth, true);
            Float3 residual = indirect.rgb * indirect.weight();
            if_(suffix_enabled != 0u, [&] {
                Float3 spatial_indirect = paired->read(index).xyz();
                residual = spatial_indirect;
                if_((temporal_enabled != 0u) | (replay_enabled != 0u), [&] {
                    residual = .5f * (spatial_indirect + indirect.rgb * indirect.weight());
                });
            });

            // The previous fresh path is independent of reservoir selection.
            // Reproject only when moving; on a failed shift preserve the
            // canonical estimator, never darken a disoccluded pixel.
            if_((suffix_enabled != 0u) & (temporal_enabled != 0u) &
                (reproject_enabled != 0u) & (reset == 0u) & (moved != 0u), [&] {
                Float3 temporal_indirect = fresh->read(current + index).xyz();
                Int2 old_pixel = reproject(receiver, old_camera, old_forward,
                    old_right, old_up, old_fov, size);

                if_(inside(old_pixel, size), [&] {
                    UInt old_index = previous + linear(old_pixel, size);
                    Float4 other = surface->read(old_index);
                    Float radius = min(footprint(receiver, camera, tan_fov, size.y),
                        footprint(other, old_camera, old_fov, size.y));

                    if_(compatible(scene, receiver, other, camera, old_camera, radius, 3.f), [&] {
                        auto [shifted, unused] = reconnect_pair(scene, receiver, other,
                            endpoints->read(current + index), suffixes->read(current + index).xyz(),
                            temporal_indirect, endpoints->read(old_index),
                            suffixes->read(old_index).xyz(), fresh->read(old_index).xyz(),
                            camera, old_camera, footprint(receiver, camera, tan_fov, size.y),
                            footprint(other, old_camera, old_fov, size.y));
                        temporal_indirect = shifted;
                    });
                });

                residual = .5f * (residual + temporal_indirect);
            });

            output.write(xy, make_float4(visible * direct.weight() + residual, 1.f));
        });
    }

    // Optional exact local duplication map. No cost in the raw baseline
    // unless history reduction is enabled.
    static auto duplication_shader(Device &gpu, History &history)
    {
        auto &fm = history.final_direct_meta;
        auto &im = history.indirect_meta;
        auto &duplication = history.duplication;

        return gpu.compile<2>([&]() {
            auto xy = dispatch_id().xy();
            auto size = dispatch_size().xy();
            UInt index = xy.x + xy.y * size.x;
            UInt direct_seed = fm->read(index).x;
            UInt indirect_seed = im->read(index).x;
            UInt2 count = make_uint2(0u);
            Int2 center = make_int2(cast<int>(xy.x), cast<int>(xy.y));

            for (auto y : dynamic_range(17u))
            {
                for (auto x : dynamic_range(17u))
                {
                    Int2 p = center + make_int2(cast<int>(x) - 8, cast<int>(y) - 8);
                    if_(inside(p, size), [&] {
                        UInt j = linear(p, size);
                        if_(fm->read(j).x == direct_seed, [&] { count.x += 1u; });
                        if_(im->read(j).x == indirect_seed, [&] { count.y += 1u; });
                    });
                }
            }

            duplication->write(index, count);
        });
    }

    // One reservoir over terminal light paths, regardless of direct, indirect
    // or environment contribution. A seed identifies all primary dimensions.
    struct PathReservoir {
        Reservoir ris;
        PathEvent selected;
        PathShift shift;

        void add(UInt seed, Float3 rgb, const PathEvent &event, Float w, UInt m, Float u,
            const PathShift *record = nullptr)
        {
            Float weight = reservoir::merge_weight(target(rgb), w, cast<float>(m));
            Float total = ris.sum + weight;
            if_(u * total < weight, [&] {
                ris.seed = seed;
                ris.rgb = rgb;
                selected.depth = event.depth;
                selected.kind = event.kind;
                selected.position = event.position;
                selected.primitive = event.primitive;
                if (record) shift = *record;
            });
            ris.sum = total;
            ris.count += m;
        }
    };

    struct PathHistory {
        Buffer<luisa::float4> surface, current_value, final_value;
        Buffer<luisa::uint2> current_meta, final_meta, current_event, final_event;
        Buffer<luisa::float4> current_endpoint, final_endpoint;
        Buffer<luisa::float4> current_shift, final_shift, current_vertex, final_vertex;
        Buffer<uint32_t> neighbors, duplication;

        PathHistory(Device &gpu, luisa::uint2 size, bool geometric)
        {
            size_t n = size_t(size.x) * size.y;
            surface = gpu.create_buffer<luisa::float4>(2 * n);
            current_value = gpu.create_buffer<luisa::float4>(n);
            final_value = gpu.create_buffer<luisa::float4>(n);
            current_meta = gpu.create_buffer<luisa::uint2>(n);
            final_meta = gpu.create_buffer<luisa::uint2>(n);
            current_event = gpu.create_buffer<luisa::uint2>(n);
            final_event = gpu.create_buffer<luisa::uint2>(n);
            current_endpoint = gpu.create_buffer<luisa::float4>(n);
            final_endpoint = gpu.create_buffer<luisa::float4>(n);
            if (geometric)
            {
                current_shift = gpu.create_buffer<luisa::float4>(n);
                final_shift = gpu.create_buffer<luisa::float4>(n);
                current_vertex = gpu.create_buffer<luisa::float4>(n);
                final_vertex = gpu.create_buffer<luisa::float4>(n);
            }
            neighbors = gpu.create_buffer<uint32_t>(n);
            duplication = gpu.create_buffer<uint32_t>(n);
        }
    };

    static PrimarySurface unpack_surface(Float4 record)
    {
        PrimarySurface result;
        result.position = record.xyz();
        result.id = 0xffffffffu;
        if_(record.w >= 0.f, [&] { result.id = cast<uint32_t>(record.w); });
        return result;
    }

    static PathEvent unpack_event(UInt2 info, Float4 endpoint)
    {
        PathEvent result;
        result.depth = info.x;
        result.kind = info.y;
        result.position = endpoint.xyz();
        if_(endpoint.w >= 0.f, [&] { result.primitive = cast<uint32_t>(endpoint.w); });
        return result;
    }

    static Float4 pack_event(const PathEvent &event)
    {
        return make_float4(event.position, select(-1.f, cast<float>(event.primitive),
            event.primitive != 0xffffffffu));
    }

    static Float4 pack_shift(const PathShift &shift)
    {
        return make_float4(shift.uv.x, shift.uv.y,
            select(-1.f, cast<float>(shift.depth), shift.depth != 0xffffffffu), shift.density);
    }

    static Float4 pack_vertex(const PathShift &shift)
    {
        return make_float4(shift.position,
            select(-1.f, cast<float>(shift.primitive), shift.primitive != 0xffffffffu));
    }

    static PathShift unpack_shift(Float4 parameters, Float4 vertex)
    {
        PathShift result;
        result.uv = parameters.xy();
        result.density = parameters.w;
        result.position = vertex.xyz();
        if_(parameters.z >= 0.f, [&] { result.depth = cast<uint32_t>(parameters.z); });
        if_(vertex.w >= 0.f, [&] { result.primitive = cast<uint32_t>(vertex.w); });
        return result;
    }

    // GRIS merge with a partial change of variables. Reverse support is
    // evaluated for the canonical sample as well as forward support for the
    // incoming sample. Invalid shifts leave canonical support intact.
    static void merge_geometric(const GpuScene &scene, PathReservoir &reservoir,
        UInt2 xy, UInt2 size, Float3 camera, Float3 forward, Float3 right,
        Float3 up, Float fov, const PrimarySurface &primary,
        UInt2 other_xy, Float3 other_camera, Float3 other_forward, Float3 other_right,
        Float3 other_up, Float other_fov, const PrimarySurface &other,
        UInt max_depth, Float environment, UInt incoming_seed, Float incoming_weight,
        UInt incoming_count, const PathShift &incoming_shift, Float coin)
    {
        Float reverse_j = 0.f;
        Float forward_j = 0.f;
        PathShift reverse = reservoir.shift;
        PathShift shifted = incoming_shift;
        PathEvent reverse_event, event;
        Float3 value = make_float3(0.f);

        if_(reservoir.shift.density > 0.f, [&] {
            sample_material_path(scene, other_xy, size, other_camera, other_forward,
                other_right, other_up, other_fov, reservoir.ris.seed,
                max_depth, environment, &reverse_event, &other,
                &reverse, &reservoir.shift, true);
            if_(reverse.density > 0.f, [&] {
                reverse_j = reverse.density / reservoir.shift.density;
            });
        });

        if_(incoming_shift.density > 0.f, [&] {
            value = sample_material_path(scene, xy, size, camera, forward,
                right, up, fov, incoming_seed, max_depth, environment, &event, &primary,
                &shifted, &incoming_shift);
            if_(shifted.density > 0.f, [&] {
                forward_j = shifted.density / incoming_shift.density;
            });
        });

        Float a = cast<float>(reservoir.ris.count);
        Float b = cast<float>(incoming_count);
        Float own_scale = research::reservoir::canonical_scale(a, b, reverse_j);
        Float other_scale = research::reservoir::shifted_scale(a, b, forward_j);

        PathReservoir combined;
        combined.add(reservoir.ris.seed, reservoir.ris.rgb, reservoir.selected,
            reservoir.ris.weight() * own_scale, reservoir.ris.count, 0.f, &reservoir.shift);
        combined.add(incoming_seed, value, event, incoming_weight * other_scale,
            incoming_count, coin, &shifted);

        reservoir = combined;
    }

    static auto path_temporal_shader(Device &gpu, const GpuScene &scene, PathHistory &history)
    {
        auto &surface = history.surface;
        auto &cm = history.current_meta;
        auto &cv = history.current_value;
        auto &ce = history.current_event;
        auto &cp = history.current_endpoint;
        auto &fm = history.final_meta;
        auto &fv = history.final_value;
        auto &cs = history.current_shift;
        auto &vs = history.current_vertex;
        auto &fs = history.final_shift;
        auto &vf = history.final_vertex;
        auto &duplication = history.duplication;

        return gpu.compile<2>([&](Float3 camera, Float3 forward, Float3 right, Float3 up,
            Float tan_fov, Float environment, UInt max_depth, Float3 old_camera,
            Float3 old_forward, Float3 old_right, Float3 old_up, Float old_fov,
            UInt frame, UInt seed, UInt reset, UInt moved, UInt limit,
            UInt reprojection, UInt duplicate_cap, UInt initial_candidates, UInt geometric) {

            auto xy = dispatch_id().xy();
            auto size = dispatch_size().xy();
            UInt n = size.x * size.y;
            UInt index = xy.x + xy.y * size.x;
            UInt current = (frame & 1u) * n;
            UInt previous = n - current;
            UInt key = hash(index ^ hash(frame + seed));

            // Primary jitter is independent of every reservoir candidate.
            // Every candidate, including replays, shares one visibility hit.
            PrimarySurface primary = camera_surface(scene, xy, size, camera, forward,
                right, up, tan_fov, hash(key ^ 0x2c1b3c6du));
            Float4 receiver = pack_surface(primary);
            surface->write(current + index, receiver);

            PathReservoir reservoir;

            for (auto k : dynamic_range(initial_candidates))
            {
                UInt path_seed = hash(key ^ hash(k + 0x9e3779b9u));
                PathEvent event;
                PathShift shift;
                if (scene.geometric_shifts)
                    shift = initial_shift(path_seed, hash(key ^ hash(k + 0xa511e9b3u)), max_depth);
                Float3 rgb = sample_material_path(scene, xy, size, camera, forward, right, up,
                    tan_fov, path_seed, max_depth, environment, &event, &primary,
                    scene.geometric_shifts ? &shift : nullptr);
                reservoir.add(path_seed, rgb, event, 1.f, 1u, uniform(key ^ hash(k + 0x43f629adu)),
                    scene.geometric_shifts ? &shift : nullptr);
            }

            if_((reset == 0u) & (limit > initial_candidates), [&] {
                Int2 p = make_int2(cast<int>(xy.x), cast<int>(xy.y));
                if_(moved != 0u, [&] {
                    p = reproject(receiver, old_camera, old_forward, old_right, old_up, old_fov, size);
                });

                if_(inside(p, size) & ((moved == 0u) | (reprojection != 0u)), [&] {
                    UInt j = linear(p, size);
                    Bool reuse = moved == 0u;
                    if_(moved != 0u, [&] {
                        Float4 old_surface = surface->read(previous + j);
                        Float radius = min(footprint(receiver, camera, tan_fov, size.y),
                            footprint(old_surface, old_camera, old_fov, size.y));
                        reuse = compatible(scene, receiver, old_surface, camera, old_camera, radius, 3.f);
                    });

                    if_(reuse, [&] {
                        auto meta = fm->read(j);
                        auto value = fv->read(j);
                        UInt m = min(meta.y, limit - initial_candidates);
                        if_(duplicate_cap != 0u, [&] {
                            m = max(1u, m / max(duplication->read(j), 1u));
                        });
                        PathShift shift;
                        if (scene.geometric_shifts)
                            shift = unpack_shift(fs->read(j), vf->read(j));

                        auto replay = [&] {
                            PathEvent event;
                            Float3 shifted = sample_material_path(scene, xy, size, camera, forward,
                                right, up, tan_fov, meta.x, max_depth, environment, &event, &primary,
                                scene.geometric_shifts ? &shift : nullptr);
                            reservoir.add(meta.x, shifted, event, value.w, m, uniform(key ^ 0x682f3e6du),
                                scene.geometric_shifts ? &shift : nullptr);
                        };

                        if (scene.geometric_shifts)
                        {
                            // Mode choice is independent of selected paths;
                            // both the identity and partial geometric estimator
                            // separately cover the complete target integral.
                            if_((geometric != 0u) & (uniform(key ^ 0xd192e819u) < .5f), [&] {
                                PrimarySurface other = unpack_surface(surface->read(previous + j));
                                merge_geometric(scene, reservoir, xy, size, camera, forward, right,
                                    up, tan_fov, primary, make_uint2(cast<uint32_t>(p.x), cast<uint32_t>(p.y)),
                                    old_camera, old_forward, old_right, old_up, old_fov, other,
                                    max_depth, environment, meta.x, value.w, m, shift,
                                    uniform(key ^ 0x682f3e6du));
                            }).else_(replay);
                        }
                        else
                            replay();
                    });
                });
            });

            cm->write(index, make_uint2(reservoir.ris.seed, reservoir.ris.count));
            cv->write(index, make_float4(reservoir.ris.rgb, reservoir.ris.weight()));
            ce->write(index, make_uint2(reservoir.selected.depth, reservoir.selected.kind));
            cp->write(index, pack_event(reservoir.selected));
            if (scene.geometric_shifts)
            {
                cs->write(index, pack_shift(reservoir.shift));
                vs->write(index, pack_vertex(reservoir.shift));
            }
        });
    }

    static auto path_spatial_shader(Device &gpu, const GpuScene &scene, PathHistory &history)
    {
        auto &surface = history.surface;
        auto &cm = history.current_meta;
        auto &cv = history.current_value;
        auto &ce = history.current_event;
        auto &cp = history.current_endpoint;
        auto &fm = history.final_meta;
        auto &fv = history.final_value;
        auto &fe = history.final_event;
        auto &fp = history.final_endpoint;
        auto &cs = history.current_shift;
        auto &vs = history.current_vertex;
        auto &fs = history.final_shift;
        auto &vf = history.final_vertex;
        auto &neighbors = history.neighbors;

        return gpu.compile<2>([&](ImageFloat output, Float3 camera, Float3 forward,
            Float3 right, Float3 up, Float tan_fov, Float environment, UInt max_depth,
            UInt frame, UInt seed, UInt enabled, UInt gate, UInt limit, UInt geometric) {

            auto xy = dispatch_id().xy();
            auto size = dispatch_size().xy();
            UInt index = xy.x + xy.y * size.x;
            UInt current = (frame & 1u) * size.x * size.y;

            auto read = [&](UInt j) {
                auto meta = cm->read(j);
                auto value = cv->read(j);
                PathEvent event = unpack_event(ce->read(j), cp->read(j));
                PathShift shift;
                if (scene.geometric_shifts)
                    shift = unpack_shift(cs->read(j), vs->read(j));
                PathReservoir result;
                result.add(meta.x, value.xyz(), event, value.w, meta.y, 0.f,
                    scene.geometric_shifts ? &shift : nullptr);
                return result;
            };

            auto write = [&](UInt j, PathReservoir &r) {
                Float w = r.ris.weight();
                fm->write(j, make_uint2(r.ris.seed, min(r.ris.count, limit)));
                fv->write(j, make_float4(r.ris.rgb, w));
                fe->write(j, make_uint2(r.selected.depth, r.selected.kind));
                fp->write(j, pack_event(r.selected));
                if (scene.geometric_shifts)
                {
                    fs->write(j, pack_shift(r.shift));
                    vf->write(j, pack_vertex(r.shift));
                }
                output.write(make_uint2(j % size.x, j / size.x),
                    make_float4(r.ris.rgb * w, 1.f));
            };

            UInt neighbor = index;
            if_(enabled != 0u, [&] { neighbor = neighbors->read(index); });

            auto reuse_allowed = [&](Float4 a, Float4 b) {
                Bool reuse = true;
                if_(gate != 0u, [&] {
                    Float radius = min(footprint(a, camera, tan_fov, size.y),
                        footprint(b, camera, tan_fov, size.y));
                    reuse = compatible(scene, a, b, camera, camera, radius, 3.f);
                });
                return reuse;
            };

            // Identity shifts use one thread per receiver. No reverse trace
            // is required for the uniform primary-space proposal.
            auto replay = [&] {
                PathReservoir own = read(index);
                if_(neighbor != index, [&] {
                    Float4 receiver = surface->read(current + index);
                    Float4 other = surface->read(current + neighbor);

                    if_(reuse_allowed(receiver, other), [&] {
                        PrimarySurface primary = unpack_surface(receiver);
                        PathReservoir incoming = read(neighbor);
                        PathEvent event;
                        PathShift shift = incoming.shift;
                        Float3 shifted = sample_material_path(scene, xy, size, camera, forward,
                            right, up, tan_fov, incoming.ris.seed, max_depth, environment,
                            &event, &primary, scene.geometric_shifts ? &shift : nullptr);
                        Float coin = uniform(hash(index ^ hash(frame + seed) ^ 0xb5297a4du));
                        own.add(incoming.ris.seed, shifted, event, incoming.ris.weight(),
                            incoming.ris.count, coin, scene.geometric_shifts ? &shift : nullptr);
                    });
                });
                write(index, own);
            };

            if (scene.geometric_shifts)
            {
                UInt pair_key = hash(min(index, neighbor) ^ hash(frame + seed) ^ 0xd192e819u);
                Bool use_geometry = (geometric != 0u) & (neighbor != index) &
                    (uniform(pair_key) < .5f);

                if_(use_geometry, [&] {
                    // Exactly one owner writes both output reservoirs. The
                    // two shifted paths supply forward and reverse support
                    // and their Jacobians to both receiver estimators.
                    if_(index < neighbor, [&] {
                        PathReservoir a = read(index);
                        PathReservoir b = read(neighbor);
                        Float4 sa = surface->read(current + index);
                        Float4 sb = surface->read(current + neighbor);

                        if_(reuse_allowed(sa, sb), [&] {
                            PrimarySurface pa = unpack_surface(sa);
                            PrimarySurface pb = unpack_surface(sb);
                            UInt2 bxy = make_uint2(neighbor % size.x, neighbor / size.x);
                            PathShift ab = a.shift, ba = b.shift;
                            PathEvent event_ab, event_ba;
                            Float3 value_ab = make_float3(0.f), value_ba = make_float3(0.f);
                            Float jab = 0.f, jba = 0.f;

                            if_(a.shift.density > 0.f, [&] {
                                value_ab = sample_material_path(scene, bxy, size, camera, forward,
                                    right, up, tan_fov, a.ris.seed, max_depth, environment,
                                    &event_ab, &pb, &ab, &a.shift);
                                if_(ab.density > 0.f, [&] { jab = ab.density / a.shift.density; });
                            });

                            if_(b.shift.density > 0.f, [&] {
                                value_ba = sample_material_path(scene, xy, size, camera, forward,
                                    right, up, tan_fov, b.ris.seed, max_depth, environment,
                                    &event_ba, &pa, &ba, &b.shift);
                                if_(ba.density > 0.f, [&] { jba = ba.density / b.shift.density; });
                            });

                            Float ma = cast<float>(a.ris.count);
                            Float mb = cast<float>(b.ris.count);
                            Float wa = a.ris.weight(), wb = b.ris.weight();
                            PathReservoir ra, rb;

                            ra.add(a.ris.seed, a.ris.rgb, a.selected,
                                wa * reservoir::canonical_scale(ma, mb, jab),
                                a.ris.count, 0.f, &a.shift);
                            ra.add(b.ris.seed, value_ba, event_ba,
                                wb * reservoir::shifted_scale(ma, mb, jba),
                                b.ris.count, uniform(hash(pair_key ^ 0x85ebca6bu)), &ba);

                            rb.add(b.ris.seed, b.ris.rgb, b.selected,
                                wb * reservoir::canonical_scale(mb, ma, jba),
                                b.ris.count, 0.f, &b.shift);
                            rb.add(a.ris.seed, value_ab, event_ab,
                                wa * reservoir::shifted_scale(mb, ma, jab),
                                a.ris.count, uniform(hash(pair_key ^ 0xc2b2ae35u)), &ab);

                            a = ra;
                            b = rb;
                        });

                        write(index, a);
                        write(neighbor, b);
                    });
                }).else_(replay);
            }
            else
                replay();
        });
    }

    static auto path_duplication_shader(Device &gpu, PathHistory &history)
    {
        auto &meta = history.final_meta;
        auto &duplication = history.duplication;
        return gpu.compile<2>([&]() {
            auto xy = dispatch_id().xy();
            auto size = dispatch_size().xy();
            UInt index = xy.x + xy.y * size.x;
            UInt seed = meta->read(index).x;
            UInt count = 0u;
            Int2 center = make_int2(cast<int>(xy.x), cast<int>(xy.y));

            for (auto y : dynamic_range(17u))
            for (auto x : dynamic_range(17u))
            {
                Int2 p = center + make_int2(cast<int>(x) - 8, cast<int>(y) - 8);
                if_(inside(p, size), [&] {
                    if_(meta->read(linear(p, size)).x == seed, [&] { count += 1u; });
                });
            }

            duplication->write(index, count);
        });
    }

    class Unified final : public Experiment
    {
        PathHistory history;
        using TemporalShader = decltype(path_temporal_shader(
            std::declval<Device &>(), std::declval<const GpuScene &>(), std::declval<PathHistory &>()));
        using SpatialShader = decltype(path_spatial_shader(
            std::declval<Device &>(), std::declval<const GpuScene &>(), std::declval<PathHistory &>()));
        using NeighborShader = decltype(neighbor_shader(
            std::declval<Device &>(), std::declval<const GpuScene &>(), std::declval<PathHistory &>()));
        using DuplicationShader = decltype(path_duplication_shader(
            std::declval<Device &>(), std::declval<PathHistory &>()));

        TemporalShader temporal;
        SpatialShader spatial;
        NeighborShader neighbors;
        DuplicationShader duplicate;
        luisa::uint2 size;
        Frame previous{};
        bool dirty = true;
        bool temporal_reuse = true;
        bool spatial_reuse = true;
        bool compatibility = true;
        bool reprojection = true;
        bool duplication_cap = false;
        bool geometric_available = false;
        bool geometric_reuse = true;
        int initial_candidates = 16;
        int history_limit = 32;

    public:

        Unified(Device &gpu, const GpuScene &scene, luisa::uint2 resolution)
            : history(gpu, resolution, scene.geometric_shifts),
              temporal(path_temporal_shader(gpu, scene, history)),
              spatial(path_spatial_shader(gpu, scene, history)),
              neighbors(neighbor_shader(gpu, scene, history)),
              duplicate(path_duplication_shader(gpu, history)),
              size(resolution), geometric_available(scene.geometric_shifts)
        {
        }

        const char *name() const override
        {
            return geometric_available ? "ReSTIR PT | Unified path-event RIS + shifts" :
                "ReSTIR PT | Unified path-event RIS";
        }

        bool controls() override
        {
            ImGui::SeparatorText("Unified path reservoirs");
            bool changed = ImGui::Checkbox("Temporal path reuse", &temporal_reuse);
            changed |= ImGui::Checkbox("Spatial path reuse", &spatial_reuse);
            changed |= ImGui::Checkbox("Compatibility-guided matching", &compatibility);
            changed |= ImGui::Checkbox("Temporal reprojection", &reprojection);
            changed |= ImGui::Checkbox("Duplication confidence cap (heuristic)", &duplication_cap);
            if (geometric_available)
                changed |= ImGui::Checkbox("Geometric interior shifts (experimental)", &geometric_reuse);
            changed |= ImGui::SliderInt("Initial path candidates", &initial_candidates, 1, 16);
            changed |= ImGui::SliderInt("History samples", &history_limit, 1, 64);
            ImGui::Text("Path and reservoir buffers: %.2f MiB", size_t(size.x) * size.y * (geometric_available ? 200. : 136.) / 1048576.);
            dirty |= changed;
            return changed;
        }

        bool render(Stream &stream, const Frame &frame, Image<float> &output) override
        {
            uint32_t reset = dirty || previous.transport_revision != frame.transport_revision;
            uint32_t moved = previous.revision != frame.revision;
            uint32_t count = uint32_t(initial_candidates);
            uint32_t limit = temporal_reuse ? std::max(count, uint32_t(history_limit)) : count;

            stream << temporal(frame.position, frame.forward, frame.right,
                frame.up, frame.tan_half_fov, frame.environment, frame.max_depth,
                previous.position, previous.forward, previous.right, previous.up,
                previous.tan_half_fov, frame.frame, frame.seed, reset, moved,
                limit, uint32_t(reprojection), uint32_t(duplication_cap), count,
                uint32_t(geometric_available && geometric_reuse)).dispatch(size);

            if (spatial_reuse)
                stream << neighbors(frame.position, frame.frame, frame.seed,
                    uint32_t(compatibility)).dispatch(size);

            stream << spatial(output, frame.position, frame.forward, frame.right,
                frame.up, frame.tan_half_fov, frame.environment, frame.max_depth,
                frame.frame, frame.seed, uint32_t(spatial_reuse),
                uint32_t(compatibility), limit,
                uint32_t(geometric_available && geometric_reuse)).dispatch(size);

            if (duplication_cap)
                stream << duplicate().dispatch(size);

            previous = frame;
            dirty = false;
            return true;
        }
    };

    class Hybrid final : public Experiment
    {
        History history;
        using TemporalShader = decltype(temporal_shader(
            std::declval<Device &>(), std::declval<const GpuScene &>(), std::declval<History &>()));
        using SpatialShader = decltype(spatial_shader(
            std::declval<Device &>(), std::declval<const GpuScene &>(), std::declval<History &>()));
        using NeighborShader = decltype(neighbor_shader(
            std::declval<Device &>(), std::declval<const GpuScene &>(), std::declval<History &>()));
        using PairShader = decltype(pair_shader(
            std::declval<Device &>(), std::declval<const GpuScene &>(), std::declval<History &>()));
        using DuplicationShader = decltype(duplication_shader(
            std::declval<Device &>(), std::declval<History &>()));

        TemporalShader temporal;
        SpatialShader spatial;
        NeighborShader neighbors;
        PairShader pair;
        DuplicationShader duplicate;
        luisa::uint2 size;
        Frame previous{};
        bool dirty = true;
        bool temporal_reuse = true;
        bool direct_reuse = true;
        bool indirect_replay = false;
        bool compatibility = true;
        bool reprojection = true;
        bool duplication_cap = false;
        bool suffix_reuse = true;
        int history_limit = 16;

    public:

        Hybrid(Device &gpu, const GpuScene &scene, luisa::uint2 resolution)
            : history(gpu, resolution),
              temporal(temporal_shader(gpu, scene, history)),
              spatial(spatial_shader(gpu, scene, history)),
              neighbors(neighbor_shader(gpu, scene, history)),
              pair(pair_shader(gpu, scene, history)),
              duplicate(duplication_shader(gpu, history)),
              size(resolution)
        {
        }

        const char *name() const override
        {
            return "ReSTIR | Diffuse path reconnection + replay";
        }

        bool controls() override
        {
            ImGui::SeparatorText("ReSTIR hybrid");
            bool changed = ImGui::Checkbox("Temporal reservoirs", &temporal_reuse);
            changed |= ImGui::Checkbox("Direct spatial reconnection", &direct_reuse);
            changed |= ImGui::Checkbox("Indirect suffix reconnection", &suffix_reuse);
            changed |= ImGui::Checkbox("Residual spatial replay (slow)", &indirect_replay);
            changed |= ImGui::Checkbox("Compatibility-guided matching", &compatibility);
            changed |= ImGui::Checkbox("Temporal path reprojection", &reprojection);
            changed |= ImGui::Checkbox("Duplication confidence cap (heuristic)", &duplication_cap);
            changed |= ImGui::SliderInt("History samples", &history_limit, 1, 64);
            ImGui::Text("Path and reservoir buffers: %.2f MiB", size_t(size.x) * size.y * 228. / 1048576.);
            dirty |= changed;
            return changed;
        }

        bool render(Stream &stream, const Frame &frame, Image<float> &output) override
        {
            uint32_t reset = dirty || previous.transport_revision != frame.transport_revision;
            uint32_t moved = previous.revision != frame.revision;
            uint32_t limit = temporal_reuse ? uint32_t(history_limit) : 1u;

            stream << temporal(frame.position, frame.forward, frame.right,
                frame.up, frame.tan_half_fov, frame.environment, frame.max_depth,
                previous.position, previous.forward, previous.right, previous.up,
                previous.tan_half_fov, frame.frame, frame.seed, reset, moved,
                limit, uint32_t(reprojection), uint32_t(duplication_cap)).dispatch(size);

            stream << neighbors(frame.position, frame.frame, frame.seed,
                uint32_t(compatibility)).dispatch(size);

            if (suffix_reuse)
                stream << pair(frame.position, frame.tan_half_fov, frame.frame,
                    uint32_t(compatibility)).dispatch(size);

            stream << spatial(output, frame.position, frame.forward, frame.right,
                frame.up, frame.tan_half_fov, frame.environment, frame.max_depth,
                frame.frame, frame.seed, uint32_t(direct_reuse),
                uint32_t(indirect_replay), uint32_t(compatibility),
                uint32_t(suffix_reuse), uint32_t(temporal_reuse), limit,
                previous.position, previous.forward, previous.right, previous.up,
                previous.tan_half_fov, reset, moved, uint32_t(reprojection)).dispatch(size);

            if (duplication_cap)
                stream << duplicate().dispatch(size);

            previous = frame;
            dirty = false;
            return true;
        }
    };
}

namespace research
{
    static std::vector<std::unique_ptr<Experiment>> make_experiments(
        lcompute::Device &gpu, const GpuScene &scene, luisa::uint2 size)
    {
        std::vector<std::unique_ptr<Experiment>> experiments;
        if (scene.unified_transport)
            experiments.push_back(std::make_unique<restir::Unified>(gpu, scene, size));
        else
            experiments.push_back(std::make_unique<restir::Hybrid>(gpu, scene, size));
        return experiments;
    }
}
