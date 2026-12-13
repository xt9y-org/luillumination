#pragma once

#include "sources/software_scene.h"

namespace research
{
    static lcompute::UInt light_grid_offset(SoftwareScene &scene, lcompute::Float3 point)
    {
        using namespace lcompute;
        const auto &lo = scene.light_grid_min;
        const auto &scale = scene.light_grid_scale;
        auto p = clamp((point - make_float3(lo[0], lo[1], lo[2])) *
            make_float3(scale[0], scale[1], scale[2]), make_float3(0.f),
            make_float3(float(scene.light_grid_dim) - .0001f));
        auto x = cast<uint32_t>(p.x), y = cast<uint32_t>(p.y), z = cast<uint32_t>(p.z);
        uint32_t d = scene.light_grid_dim;
        return (x + y * d + z * d * d) * scene.light_count;
    }

    static auto select_light(SoftwareScene &scene, lcompute::Float3 point,
        lcompute::Float u, lcompute::Float v, lcompute::Bool hierarchical)
    {
        using namespace lcompute;
        UInt id = 0u;
        Float probability = 0.f;
        if (scene.light_count > 0u)
        {
            UInt column = min(cast<uint32_t>(u * float(scene.light_count)), scene.light_count - 1u);
            auto alias = [&] {
                auto entry = scene.light_alias->read(column * 2u);
                id = entry.x;
                if_(v >= cast<float>(entry.y) * (1.f / 16777216.f), [&] {
                    id = scene.light_alias->read(column * 2u + 1u).x;
                });
                probability = scene.light_probability->read(id);
            };
            if (scene.light_grid_dim > 1u)
            {
                if_(hierarchical, [&] {
                    UInt offset = light_grid_offset(scene, point);
                    auto entry = scene.spatial_alias->read(offset + column);
                    if_(v >= cast<float>(entry.y) * (1.f / 16777216.f), [&] {
                        entry = scene.spatial_alias->read(offset + entry.x);
                    });
                    id = entry.w;
                    probability = as<float>(entry.z);
                }).else_(alias);
            }
            else alias();
        }
        return std::pair{id, probability};
    }

    static lcompute::Float light_selection_pdf(SoftwareScene &scene, lcompute::UInt triangle,
        lcompute::Float3 point, lcompute::Bool hierarchical)
    {
        using namespace lcompute;
        Float pdf = scene.light_probability->read(triangle);
        if (scene.light_grid_dim > 1u)
        {
            if_(hierarchical, [&] {
                UInt column = scene.emitter_indices->read(triangle);
                pdf = 0.f;
                if_(column != SoftwareScene::invalid, [&] {
                    pdf = as<float>(scene.spatial_alias->read(light_grid_offset(scene, point) + column).z);
                });
            });
        }
        return pdf;
    }
}
