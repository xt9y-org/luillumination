#pragma once

#include "sources/software_scene.h"

namespace research
{
    static lcompute::Float light_importance(SoftwareScene &scene, lcompute::UInt node, lcompute::Float3 point)
    {
        using namespace lcompute;
        auto sphere = scene.light_bounds->read(node * 2u);
        Float power = scene.light_bounds->read(node * 2u + 1u).x;
        Float distance = max(length(point - sphere.xyz()) - sphere.w, max(.25f * sphere.w, 1e-4f));
        return power / max(distance * distance, 1e-20f);
    }

    static lcompute::Float light_left_probability(SoftwareScene &scene,
        lcompute::UInt left, lcompute::UInt right, lcompute::Float3 point)
    {
        using namespace lcompute;
        Float l = light_importance(scene, left, point), r = light_importance(scene, right, point);
        Float lp = scene.light_bounds->read(left * 2u + 1u).x;
        Float rp = scene.light_bounds->read(right * 2u + 1u).x;
        Float spatial = l / max(l + r, 1e-30f);
        Float power = lp / max(lp + rp, 1e-30f);
        // Keep support for distant lights and avoid zero-probability branches.
        return clamp(.95f * spatial + .05f * power, 1e-5f, 1.f - 1e-5f);
    }

    static auto select_light(SoftwareScene &scene, lcompute::Float3 point,
        lcompute::Float u, lcompute::Float v, lcompute::Bool hierarchical)
    {
        using namespace lcompute;
        UInt id = 0u;
        Float probability = 0.f;
        if (scene.light_count > 0u)
        {
            auto alias = [&] {
                UInt column = min(cast<uint32_t>(u * float(scene.light_count)), scene.light_count - 1u);
                auto entry = scene.light_alias->read(column * 2u);
                id = entry.x;
                if_(v >= cast<float>(entry.y) * (1.f / 16777216.f), [&] {
                    id = scene.light_alias->read(column * 2u + 1u).x;
                });
                probability = scene.light_probability->read(id);
            };
            if (scene.light_count > 1u)
            {
                if_(hierarchical, [&] {
                    UInt node = 0u;
                    Float remap = u;
                    probability = 1.f;
                    loop([&] {
                        auto meta = scene.light_nodes->read(node);
                        if_(meta.w != SoftwareScene::invalid, [&] {
                            id = meta.w;
                            break_();
                        });
                        Float p = light_left_probability(scene, meta.y, meta.z, point);
                        if_(remap < p, [&] {
                            probability *= p;
                            remap /= p;
                            node = meta.y;
                        }).else_([&] {
                            probability *= 1.f - p;
                            remap = (remap - p) / (1.f - p);
                            node = meta.z;
                        });
                        remap = clamp(remap, 0.f, .99999994f);
                    });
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
        if (scene.light_count > 1u)
        {
            if_(hierarchical, [&] {
                UInt node = scene.light_leaves->read(triangle);
                pdf = 0.f;
                if_(node != SoftwareScene::invalid, [&] {
                    pdf = 1.f;
                    loop([&] {
                        UInt parent = scene.light_nodes->read(node).x;
                        if_(parent == SoftwareScene::invalid, [&] { break_(); });
                        auto meta = scene.light_nodes->read(parent);
                        Float p = light_left_probability(scene, meta.y, meta.z, point);
                        if_(node == meta.y, [&] { pdf *= p; })
                            .else_([&] { pdf *= 1.f - p; });
                        node = parent;
                    });
                });
            });
        }
        return pdf;
    }
}
