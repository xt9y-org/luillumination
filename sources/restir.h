#pragma once

#include "sources/experiment.h"
#include "sources/reservoir.h"
#include <imgui.h>

namespace research::restir
{
    using namespace lcompute;

    // Positive everywhere: a sample with zero radiance at the source may
    // have nonzero radiance after replay at another pixel.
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

    // Per pixel: seed + M (8 bytes), selected RGB + W (16 bytes).
    // History stays at its original pixel; spatial results never feed it.
    struct History {
        Buffer<luisa::uint2> meta;
        Buffer<luisa::float4> sample;

        History(Device &gpu, luisa::uint2 size)
        {
            const size_t count = size_t(size.x) * size.y;
            meta = gpu.create_buffer<luisa::uint2>(count);
            sample = gpu.create_buffer<luisa::float4>(count);
        }
    };

    static auto temporal_shader(Device &gpu, const GpuScene &scene, History &history)
    {
        auto &meta = history.meta;
        auto &samples = history.sample;

        return gpu.compile<2>([&](Float3 camera, Float3 forward, Float3 right,
            Float3 up, Float tan_fov, Float environment, UInt max_depth,
            UInt frame, UInt seed, UInt reset, UInt limit) {

            const auto xy = dispatch_id().xy();
            const auto size = dispatch_size().xy();
            UInt index = xy.x + xy.y * size.x;
            UInt key = hash(index ^ hash(frame + seed));
            UInt path_seed = hash(key ^ 0x9e3779b9u);
            Float3 selected = sample_path(scene, xy, size, camera, forward,
                right, up, tan_fov, path_seed, max_depth, environment);
            UInt selected_seed = path_seed;
            UInt count = 1u;
            Float sum = target(selected);

            if_((reset == 0u) & (limit > 1u), [&] {
                auto previous = meta->read(index);
                auto old = samples->read(index);
                UInt m = min(previous.y, limit - 1u);
                Float3 old_rgb = old.xyz();
                Float weight = reservoir::merge_weight(target(old_rgb), old.w, cast<float>(m));
                Float total = sum + weight;

                if_(uniform(key ^ 0x43f629adu) * total < weight, [&] {
                    selected = old_rgb;
                    selected_seed = previous.x;
                });

                sum = total;
                count += m;
            });

            Float w = reservoir::contribution_weight(sum, cast<float>(count), target(selected));

            meta->write(index, make_uint2(selected_seed, count));
            samples->write(index, make_float4(selected, w));
        });
    }

    static auto spatial_shader(Device &gpu, const GpuScene &scene, History &history)
    {
        auto &meta = history.meta;
        auto &samples = history.sample;

        return gpu.compile<2>([&](ImageFloat output, Float3 camera, Float3 forward,
            Float3 right, Float3 up, Float tan_fov, Float environment,
            UInt max_depth, UInt frame, UInt seed, UInt enabled) {

            const auto xy = dispatch_id().xy();
            const auto size = dispatch_size().xy();
            UInt index = xy.x + xy.y * size.x;
            auto own = samples->read(index);
            auto own_meta = meta->read(index);
            Float3 selected = own.xyz();
            Float sum = reservoir::merge_weight(target(selected), own.w,
                cast<float>(own_meta.y));
            UInt count = own_meta.y;

            if_(enabled != 0u, [&] {
                // Reciprocal non-overlapping pairs; alternate axis and parity.
                // This is a replay baseline, not Enhanced's reconnection scheme.
                Int2 other = make_int2(cast<int>(xy.x), cast<int>(xy.y));
                UInt phase = (frame >> 1u) & 1u;

                if_((frame & 1u) == 0u, [&] {
                    if_(((xy.x + phase) & 1u) == 0u, [&] {
                        other.x += 1;
                    }).else_([&] { other.x -= 1; });
                }).else_([&] {
                    if_(((xy.y + phase) & 1u) == 0u, [&] {
                        other.y += 1;
                    }).else_([&] { other.y -= 1; });
                });

                if_((other.x >= 0) & (other.y >= 0) &
                    (other.x < cast<int>(size.x)) & (other.y < cast<int>(size.y)), [&] {
                    UInt neighbor = cast<uint32_t>(other.x) + cast<uint32_t>(other.y) * size.x;
                    auto incoming = meta->read(neighbor);
                    auto old = samples->read(neighbor);

                    // Identity shift in primary sample space: evaluate the
                    // complete random path sequence at the destination pixel.
                    Float3 shifted = sample_path(scene, xy, size, camera, forward,
                        right, up, tan_fov, incoming.x, max_depth, environment);
                    Float weight = reservoir::merge_weight(target(shifted), old.w,
                        cast<float>(incoming.y));
                    Float total = sum + weight;
                    UInt key = hash(index ^ hash(frame + seed) ^ 0xb5297a4du);

                    if_(uniform(key) * total < weight, [&] {
                        selected = shifted;
                    });

                    sum = total;
                    count += incoming.y;
                });
            });

            Float w = reservoir::contribution_weight(sum, cast<float>(count), target(selected));
            output.write(xy, make_float4(selected * w, 1.f));
        });
    }

    class Replay final : public Experiment
    {
        History history;
        using TemporalShader = decltype(temporal_shader(
            std::declval<Device &>(), std::declval<const GpuScene &>(), std::declval<History &>()));
        using SpatialShader = decltype(spatial_shader(
            std::declval<Device &>(), std::declval<const GpuScene &>(), std::declval<History &>()));

        TemporalShader temporal;
        SpatialShader spatial;
        luisa::uint2 size;
        uint64_t revision = 0;
        bool dirty = true;
        bool temporal_reuse = true;
        bool spatial_reuse = true;
        int history_limit = 16;

    public:

        Replay(Device &gpu, const GpuScene &scene, luisa::uint2 resolution)
            : history(gpu, resolution),
              temporal(temporal_shader(gpu, scene, history)),
              spatial(spatial_shader(gpu, scene, history)),
              size(resolution)
        {
        }

        const char *name() const override
        {
            return "ReSTIR PT | Full-path replay baseline";
        }

        bool controls() override
        {
            ImGui::SeparatorText("ReSTIR replay");
            bool changed = ImGui::Checkbox("Temporal reuse", &temporal_reuse);
            changed |= ImGui::Checkbox("Spatial replay", &spatial_reuse);
            changed |= ImGui::SliderInt("History samples", &history_limit, 1, 64);
            ImGui::Text("Reservoirs: %.2f MiB", size_t(size.x) * size.y * 24. / 1048576.);
            dirty |= changed;
            return changed;
        }

        bool render(Stream &stream, const Frame &frame, Image<float> &output) override
        {
            const uint32_t reset = dirty || revision != frame.revision;
            revision = frame.revision;
            dirty = false;

            stream << temporal(frame.position, frame.forward, frame.right,
                frame.up, frame.tan_half_fov, frame.environment, frame.max_depth,
                frame.frame, frame.seed, reset,
                temporal_reuse ? uint32_t(history_limit) : 1u).dispatch(size);

            stream << spatial(output, frame.position, frame.forward, frame.right,
                frame.up, frame.tan_half_fov, frame.environment, frame.max_depth,
                frame.frame, frame.seed, uint32_t(spatial_reuse)).dispatch(size);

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
        experiments.push_back(std::make_unique<restir::Replay>(gpu, scene, size));
        return experiments;
    }
}
