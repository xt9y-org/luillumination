#pragma once

#include "sources/reference.h"
#include <numeric>
#include <cstdlib>

namespace research
{
    // Shared local-space hierarchy per source mesh; a world-space TLAS over
    // instances. Leaves map to the original candidate triangle IDs so material,
    // emitter PDFs and exact world-space intersection tests remain unchanged.
    struct InstanceBvh
    {
        static constexpr uint32_t invalid = 0xffffffffu;
        static constexpr size_t budget = 128u * 1024u * 1024u;
        using F4 = luisa::float4;
        using U4 = luisa::uint4;
        lcompute::Buffer<F4> bounds, transforms;
        lcompute::Buffer<U4> nodes, instances;
        lcompute::Buffer<uint32_t> leaves, mapping;
        uint32_t tlas_end = 0u, mesh_count = 0u, instance_count = 0u;
        size_t bytes = 0u;
        bool ready = false;

        struct Bounds
        {
            V lo{INFINITY, INFINITY, INFINITY};
            V hi{-INFINITY, -INFINITY, -INFINITY};
            void grow(V p) { lo = lower(lo, p); hi = upper(hi, p); }
            void grow(const Bounds &b) { lo = lower(lo, b.lo); hi = upper(hi, b.hi); }
        };
        struct Prim { Bounds b; V center; uint32_t id; };

        template<class Primitives>
        void build(lcompute::Device &gpu, lcompute::Stream &stream,
            const scene::Data &data, const Geometry &geometry, const Primitives &primitives)
        {
            const char *enabled = std::getenv("LUILLUMINATION_INSTANCE_BVH");
            if (!enabled || enabled[0] != '1' || data.instances.empty()) return;
            if (data.instances.size() > budget / (sizeof(U4) + 3u * sizeof(F4))) return;

            std::vector<Bounds> world(data.instances.size());
            std::vector<uint32_t> counts(data.instances.size(), 0u);
            for (const auto &p : primitives)
            {
                const auto &t = geometry.triangles[p.id];
                world[t.instance_id].grow(t.a); world[t.instance_id].grow(t.b); world[t.instance_id].grow(t.c);
                ++counts[t.instance_id];
            }

            std::vector<U4> info(data.instances.size(), luisa::make_uint4(invalid));
            std::vector<F4> rows(data.instances.size() * 3u, luisa::make_float4(0.f));
            std::vector<uint32_t> ids;
            std::vector<Prim> top;
            std::vector<uint32_t> roots(data.meshes.size(), invalid), ends(data.meshes.size(), invalid);
            size_t fixed = info.size() * sizeof(U4) + rows.size() * sizeof(F4);
            size_t map_size = 0u;
            for (uint32_t i = 0u; i < data.instances.size(); ++i)
            {
                if (!counts[i]) continue;
                const auto &instance = data.instances[i];
                const auto &mesh = data.meshes[instance.mesh_id];
                size_t n = mesh.indices.size() / 3u;
                if (n > (budget - fixed) / sizeof(uint32_t) - map_size) return;
                info[i] = luisa::make_uint4(invalid, invalid, uint32_t(map_size), uint32_t(n));
                map_size += n;
                for (uint32_t a = 0u; a < 3u; ++a)
                {
                    const auto &m = instance.transform;
                    for (uint32_t j = 0u; j < 4u; ++j)
                        if (!std::isfinite(m[a * 4u + j])) return;
                    rows[i * 3u + a] = luisa::make_float4(m[a * 4u], m[a * 4u + 1u],
                        m[a * 4u + 2u], m[a * 4u + 3u]);
                }
                V center = scale(add(world[i].lo, world[i].hi), .5f);
                if (!finite(center)) return;
                top.push_back({world[i], center, i});
            }
            if (top.empty()) return;
            ids.assign(map_size, invalid);
            fixed += ids.size() * sizeof(uint32_t);
            for (uint32_t i = 0u; i < primitives.size(); ++i)
            {
                const auto &t = geometry.triangles[primitives[i].id];
                ids[info[t.instance_id].z + t.primitive_id] = i;
            }

            std::vector<F4> boxes;
            std::vector<U4> meta;
            std::vector<uint32_t> refs;
            bool failed = false;
            auto pack = [](V v) { return luisa::make_float4(v[0], v[1], v[2], 0.f); };
            auto memory = [&] {
                return fixed + boxes.size() * sizeof(F4) + meta.size() * sizeof(U4) +
                    refs.size() * sizeof(uint32_t);
            };
            auto make_tree = [&](auto &&self, std::vector<Prim> &p, uint32_t first,
                uint32_t end, uint32_t leaf_size) -> uint32_t {
                if (failed || memory() + 2u * sizeof(F4) + sizeof(U4) > budget)
                { failed = true; return invalid; }
                Bounds b, centers;
                for (uint32_t i = first; i < end; ++i) { b.grow(p[i].b); centers.grow(p[i].center); }
                uint32_t node = uint32_t(meta.size());
                boxes.push_back(pack(b.lo)); boxes.push_back(pack(b.hi));
                meta.push_back(luisa::make_uint4(0u));
                if (end - first <= leaf_size)
                {
                    if (memory() + size_t(end - first) * sizeof(uint32_t) > budget)
                    { failed = true; return invalid; }
                    uint32_t offset = uint32_t(refs.size());
                    for (uint32_t i = first; i < end; ++i) refs.push_back(p[i].id);
                    meta[node] = luisa::make_uint4(node + 1u, offset, end - first, 0u);
                }
                else
                {
                    auto extent = sub(centers.hi, centers.lo);
                    uint32_t axis = extent[1] > extent[0] ? 1u : 0u;
                    if (extent[2] > extent[axis]) axis = 2u;
                    uint32_t mid = first + (end - first) / 2u;
                    std::nth_element(p.begin() + first, p.begin() + mid, p.begin() + end,
                        [axis](const Prim &a, const Prim &b) { return a.center[axis] < b.center[axis]; });
                    self(self, p, first, mid, leaf_size);
                    self(self, p, mid, end, leaf_size);
                    meta[node].x = uint32_t(meta.size());
                }
                return node;
            };

            make_tree(make_tree, top, 0u, uint32_t(top.size()), 2u);
            if (failed) return;
            uint32_t top_end = uint32_t(meta.size()), built_meshes = 0u;
            for (const auto &p : top)
            {
                uint32_t id = p.id, mesh_id = data.instances[id].mesh_id;
                if (roots[mesh_id] == invalid)
                {
                    const auto &mesh = data.meshes[mesh_id];
                    uint32_t n = uint32_t(mesh.indices.size() / 3u);
                    // Bound temporary memory and CPU work as well as resident
                    // GPU data; a large unique mesh can use the existing BVH.
                    if (size_t(n) * sizeof(Prim) > budget || size_t(n) * sizeof(uint32_t) > budget - memory()) return;
                    std::vector<Prim> local;
                    local.reserve(n);
                    for (uint32_t j = 0u; j < n; ++j)
                    {
                        Bounds b;
                        for (uint32_t k = 0u; k < 3u; ++k)
                        {
                            size_t index = size_t(mesh.indices[j * 3u + k]) * 3u;
                            if (index + 2u >= mesh.positions.size()) return;
                            V v{mesh.positions[index], mesh.positions[index + 1u], mesh.positions[index + 2u]};
                            if (!finite(v)) return;
                            b.grow(v);
                        }
                        V center = scale(add(b.lo, b.hi), .5f);
                        if (!finite(center)) return;
                        local.push_back({b, center, j});
                    }
                    roots[mesh_id] = make_tree(make_tree, local, 0u, n, 4u);
                    if (failed) return;
                    ends[mesh_id] = uint32_t(meta.size());
                    ++built_meshes;
                }
                info[id].x = roots[mesh_id];
                info[id].y = ends[mesh_id];
            }

            if (memory() > budget) return;
            bounds = gpu.create_buffer<F4>(boxes.size());
            nodes = gpu.create_buffer<U4>(meta.size());
            instances = gpu.create_buffer<U4>(info.size());
            transforms = gpu.create_buffer<F4>(rows.size());
            leaves = gpu.create_buffer<uint32_t>(refs.size());
            mapping = gpu.create_buffer<uint32_t>(ids.size());
            stream << bounds.copy_from(boxes.data()) << nodes.copy_from(meta.data())
                << instances.copy_from(info.data()) << transforms.copy_from(rows.data())
                << leaves.copy_from(refs.data()) << mapping.copy_from(ids.data()) << lcompute::synchronize();
            bytes = memory(); tlas_end = top_end; mesh_count = built_meshes;
            instance_count = uint32_t(top.size()); ready = true;
        }
    };
}
