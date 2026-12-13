#pragma once

#include "sources/path_sampling.h"
#include <chrono>
#include <numeric>
#include <map>

namespace research
{
    // Candidate-owned geometry. The reference keeps its original triangle order
    // and hierarchy so that measurements remain independent.
    struct SoftwareScene
    {
        static constexpr uint32_t invalid = 0xffffffffu;
        static constexpr uint32_t leaf_bit = 0x80000000u;
        static constexpr uint32_t first_mask = 0x00ffffffu;
        static constexpr uint32_t bins = 16u;

        struct Bounds {
            V lo{INFINITY, INFINITY, INFINITY};
            V hi{-INFINITY, -INFINITY, -INFINITY};
            void grow(V p) { lo = lower(lo, p); hi = upper(hi, p); }
            void grow(const Bounds &b) { lo = lower(lo, b.lo); hi = upper(hi, b.hi); }
            float area() const
            {
                auto d = sub(hi, lo);
                if (d[0] < 0.f || d[1] < 0.f || d[2] < 0.f) return 0.f;
                return 2.f * (d[0] * d[1] + d[1] * d[2] + d[2] * d[0]);
            }
        };
        struct Primitive { Bounds bounds; V center; uint32_t id; };
        struct Binary { Bounds bounds; uint32_t first, count, left, right; };
        struct Bin { Bounds bounds; uint32_t count = 0; };

        lcompute::Buffer<luisa::float4> vertices, materials, normals, boxes;
        lcompute::Buffer<luisa::uint4> children;
        lcompute::Buffer<uint32_t> material_ids;
        lcompute::Buffer<luisa::uint2> parents;
        lcompute::Buffer<luisa::uint2> light_alias;
        lcompute::Buffer<float> light_probability;
        lcompute::Buffer<uint32_t> directions;
        lcompute::Buffer<luisa::float4> light_bounds;
        lcompute::Buffer<luisa::uint4> light_nodes;
        lcompute::Buffer<uint32_t> light_leaves;
        uint32_t light_node_count = 0;
        uint32_t light_count = 0, wide_count = 0, binary_count = 0;
        size_t bytes = 0;
        double build_ms = 0.0;

        SoftwareScene(lcompute::Device &gpu, lcompute::Stream &stream, const Geometry &geometry)
        {
            auto start = std::chrono::steady_clock::now();
            std::vector<Primitive> primitives;
            std::vector<Binary> tree;
            primitives.reserve(geometry.triangles.size());
            for (uint32_t i = 0; i < geometry.triangles.size(); ++i)
            {
                const auto &t = geometry.triangles[i];
                Bounds b;
                b.grow(t.a); b.grow(t.b); b.grow(t.c);
                primitives.push_back({b, t.center(), i});
            }
            auto build = [&](auto &&self, uint32_t first, uint32_t end, uint32_t depth) -> uint32_t {
                Bounds bounds, centers;
                for (uint32_t i = first; i < end; ++i)
                {
                    bounds.grow(primitives[i].bounds);
                    centers.grow(primitives[i].center);
                }
                uint32_t id = uint32_t(tree.size()), count = end - first;
                tree.push_back({bounds, first, count, invalid, invalid});
                if (count <= 4u) return id;

                float best = std::numeric_limits<float>::infinity();
                int axis = -1;
                uint32_t split = 0;
                V extent = sub(centers.hi, centers.lo);
                auto bin_id = [&](const Primitive &p, int a) {
                    return std::min(bins - 1u, uint32_t(std::max(0.f,
                        (p.center[a] - centers.lo[a]) / extent[a] * float(bins))));
                };
                if (depth < 48u)
                {
                    for (int a = 0; a < 3; ++a)
                    {
                        if (!(extent[a] > 1e-12f)) continue;
                        std::array<Bin, bins> hist{};
                        for (uint32_t i = first; i < end; ++i)
                        {
                            auto &b = hist[bin_id(primitives[i], a)];
                            b.bounds.grow(primitives[i].bounds); ++b.count;
                        }
                        std::array<Bounds, bins> suffix{};
                        std::array<uint32_t, bins> counts{};
                        Bounds b; uint32_t n = 0;
                        for (int i = int(bins) - 1; i >= 0; --i)
                        {
                            if (hist[i].count) b.grow(hist[i].bounds);
                            n += hist[i].count; suffix[i] = b; counts[i] = n;
                        }
                        b = Bounds{}; n = 0;
                        for (uint32_t i = 0; i + 1 < bins; ++i)
                        {
                            if (hist[i].count) b.grow(hist[i].bounds);
                            n += hist[i].count;
                            if (!n || !counts[i + 1]) continue;
                            float cost = b.area() * float(n) +
                                suffix[i + 1].area() * float(counts[i + 1]);
                            if (cost < best) { best = cost; axis = a; split = i; }
                        }
                    }
                }
                // Compare split cost to a leaf, but keep a bounded leaf size.
                if (count <= 8u && (axis < 0 || best + bounds.area() >= bounds.area() * float(count)))
                    return id;

                uint32_t mid = first;
                if (axis >= 0)
                    mid = uint32_t(std::partition(primitives.begin() + first, primitives.begin() + end,
                        [&](const Primitive &p) { return bin_id(p, axis) <= split; }) - primitives.begin());
                if (mid == first || mid == end)
                {
                    int a = extent[1] > extent[0] ? 1 : 0;
                    if (extent[2] > extent[a]) a = 2;
                    mid = first + count / 2;
                    std::nth_element(primitives.begin() + first, primitives.begin() + mid,
                        primitives.begin() + end, [a](const Primitive &p, const Primitive &q) {
                            return p.center[a] < q.center[a];
                        });
                }
                uint32_t left = self(self, first, mid, depth + 1);
                uint32_t right = self(self, mid, end, depth + 1);
                tree[id].count = 0; tree[id].left = left; tree[id].right = right;
                return id;
            };
            build(build, 0u, uint32_t(primitives.size()), 0u);
            binary_count = uint32_t(tree.size());

            auto pack = [](V v, float w = 0.f) { return luisa::make_float4(v[0], v[1], v[2], w); };
            std::vector<luisa::float4> v, m, normals_cpu, b;
            std::vector<luisa::uint4> c;
            std::vector<luisa::uint2> p;
            std::vector<uint32_t> emitters;
            std::vector<double> weights;
            std::vector<float> probability(primitives.size(), 0.f);
            v.reserve(primitives.size() * 3);
            std::vector<uint32_t> material_index;
            material_index.reserve(primitives.size());
            std::map<std::array<float, 6>, uint32_t> material_map;
            normals_cpu.reserve(primitives.size());
            for (uint32_t i = 0; i < primitives.size(); ++i)
            {
                const auto &t = geometry.triangles[primitives[i].id];
                auto e1 = sub(t.b, t.a), e2 = sub(t.c, t.a), n = cross(e1, e2);
                float len = std::sqrt(dot(n, n)), area = .5f * len;
                // Keep original vertices for shared-edge intersection consistency.
                v.push_back(pack(t.a)); v.push_back(pack(t.b)); v.push_back(pack(t.c));
                std::array<float, 6> key{t.color[0], t.color[1], t.color[2],
                    t.emission[0], t.emission[1], t.emission[2]};
                auto [it, inserted] = material_map.emplace(key, uint32_t(m.size() / 2));
                if (inserted) { m.push_back(pack(t.color)); m.push_back(pack(t.emission)); }
                material_index.push_back(it->second);
                normals_cpu.push_back(pack(scale(n, 1.f / len), area));
                double power = double(area) * (.2126 * t.emission[0] + .7152 * t.emission[1] + .0722 * t.emission[2]);
                if (power > 0.0) { emitters.push_back(i); weights.push_back(power); }
            }

            // Four-way nodes in structure-of-arrays order: all four quantized
            // X/Y/Z slabs and the four references are contiguous vector loads.
            auto wide = [&](auto &&self, uint32_t source, uint32_t parent, uint32_t slot) -> uint32_t {
                uint32_t id = uint32_t(p.size());
                p.push_back(luisa::make_uint2(parent, slot));
                auto bounds = tree[source].bounds;
                V extent = sub(bounds.hi, bounds.lo);
                b.push_back(pack(bounds.lo)); b.push_back(pack(extent));
                c.resize(c.size() + 4, luisa::make_uint4(0u));
                uint32_t qx[4]{}, qy[4]{}, qz[4]{}, refs[4]{invalid, invalid, invalid, invalid};
                std::vector<uint32_t> frontier{source};
                while (frontier.size() < 4)
                {
                    size_t largest = frontier.size(); float area = -1.f;
                    for (size_t j = 0; j < frontier.size(); ++j)
                    {
                        const auto &n = tree[frontier[j]];
                        if (!n.count && n.bounds.area() > area)
                        { area = n.bounds.area(); largest = j; }
                    }
                    if (largest == frontier.size()) break;
                    auto n = tree[frontier[largest]];
                    frontier[largest] = n.left;
                    frontier.insert(frontier.begin() + largest + 1, n.right);
                }
                for (uint32_t j = 0; j < frontier.size(); ++j)
                {
                    auto n = tree[frontier[j]];
                    uint32_t ref = n.count ? leaf_bit | (n.count << 24u) | n.first : self(self, frontier[j], id, j);
                    uint32_t q[3]{};
                    for (int a = 0; a < 3; ++a)
                    {
                        if (!(extent[a] > 0.f)) { q[a] = 0xffff0000u; continue; }
                        double f = 65535.0 / double(extent[a]);
                        uint32_t lo = uint32_t(std::clamp(std::floor((double(n.bounds.lo[a]) - bounds.lo[a]) * f) - 1.0, 0.0, 65535.0));
                        uint32_t hi = uint32_t(std::clamp(std::ceil((double(n.bounds.hi[a]) - bounds.lo[a]) * f) + 1.0, 0.0, 65535.0));
                        q[a] = lo | (hi << 16u);
                    }
                    qx[j] = q[0]; qy[j] = q[1]; qz[j] = q[2]; refs[j] = ref;
                }
                c[id * 4] = luisa::make_uint4(qx[0], qx[1], qx[2], qx[3]);
                c[id * 4 + 1] = luisa::make_uint4(qy[0], qy[1], qy[2], qy[3]);
                c[id * 4 + 2] = luisa::make_uint4(qz[0], qz[1], qz[2], qz[3]);
                c[id * 4 + 3] = luisa::make_uint4(refs[0], refs[1], refs[2], refs[3]);
                return id;
            };
            wide(wide, 0u, invalid, 0u);
            wide_count = uint32_t(p.size());

            // Vose alias table. Store actual per-triangle selection probability
            // independently so that both light sampling and emitter-hit MIS agree.
            light_count = uint32_t(emitters.size());
            std::vector<luisa::uint2> alias(std::max(1u, light_count) * 2u);
            if (light_count)
            {
                double sum = std::accumulate(weights.begin(), weights.end(), 0.0);
                std::vector<double> scaled(light_count);
                std::vector<uint32_t> small, large;
                for (uint32_t i = 0; i < light_count; ++i)
                {
                    scaled[i] = weights[i] * light_count / sum;
                    (scaled[i] < 1.0 ? small : large).push_back(i);
                }
                std::vector<uint32_t> other(light_count);
                std::vector<float> cutoff(light_count, 1.f);
                std::iota(other.begin(), other.end(), 0u);
                while (!small.empty() && !large.empty())
                {
                    uint32_t s = small.back(), l = large.back();
                    small.pop_back(); large.pop_back();
                    cutoff[s] = float(scaled[s]); other[s] = l;
                    scaled[l] += scaled[s] - 1.0;
                    (scaled[l] < 1.0 ? small : large).push_back(l);
                }
                for (uint32_t i = 0; i < light_count; ++i)
                {
                    uint32_t threshold = uint32_t(std::clamp(double(cutoff[i]) * 16777216.0, 0.0, 16777216.0));
                    alias[i * 2] = luisa::make_uint2(emitters[i], threshold);
                    alias[i * 2 + 1] = luisa::make_uint2(emitters[other[i]], 0u);
                    double q = double(threshold) / 16777216.0;
                    probability[emitters[i]] += float(q / light_count);
                    probability[emitters[other[i]]] += float((1.0 - q) / light_count);
                }
            }

            // Spatial emitter hierarchy. Leaves reference the reordered
            // triangle IDs; a reverse map evaluates the exact tree selection
            // probability for BSDF light hits.
            std::vector<luisa::float4> light_b;
            std::vector<luisa::uint4> light_n;
            std::vector<uint32_t> leaf_of(primitives.size(), invalid);
            if (light_count)
            {
                std::vector<uint32_t> order(light_count);
                std::iota(order.begin(), order.end(), 0u);
                double total = std::accumulate(weights.begin(), weights.end(), 0.0);
                auto build_light = [&](auto &&self, uint32_t first, uint32_t end, uint32_t parent) -> uint32_t {
                    Bounds bounds, centers;
                    double power = 0.0;
                    for (uint32_t j = first; j < end; ++j)
                    {
                        uint32_t e = order[j];
                        const auto &p = primitives[emitters[e]];
                        bounds.grow(p.bounds); centers.grow(p.center);
                        power += weights[e];
                    }
                    uint32_t id = uint32_t(light_n.size());
                    light_n.push_back(luisa::make_uint4(parent, invalid, invalid, invalid));
                    V center = scale(add(bounds.lo, bounds.hi), .5f);
                    auto d = sub(bounds.hi, center);
                    light_b.push_back(pack(center, std::sqrt(dot(d, d))));
                    light_b.push_back(luisa::make_float4(float(power / total), 0.f, 0.f, 0.f));
                    if (end - first == 1u)
                    {
                        uint32_t triangle = emitters[order[first]];
                        light_n[id] = luisa::make_uint4(parent, invalid, invalid, triangle);
                        leaf_of[triangle] = id;
                        return id;
                    }
                    auto extent = sub(centers.hi, centers.lo);
                    int axis = extent[1] > extent[0] ? 1 : 0;
                    if (extent[2] > extent[axis]) axis = 2;
                    uint32_t mid = first + (end - first) / 2u;
                    std::nth_element(order.begin() + first, order.begin() + mid, order.begin() + end,
                        [&](uint32_t a, uint32_t b) {
                            return primitives[emitters[a]].center[axis] < primitives[emitters[b]].center[axis];
                        });
                    uint32_t left = self(self, first, mid, id);
                    uint32_t right = self(self, mid, end, id);
                    light_n[id] = luisa::make_uint4(parent, left, right, invalid);
                    return id;
                };
                build_light(build_light, 0u, light_count, invalid);
            }
            light_node_count = uint32_t(light_n.size());
            if (light_n.empty())
            {
                light_n.push_back(luisa::make_uint4(invalid));
                light_b.resize(2, luisa::make_float4(0.f));
            }

            vertices = gpu.create_buffer<luisa::float4>(v.size());
            materials = gpu.create_buffer<luisa::float4>(m.size());
            material_ids = gpu.create_buffer<uint32_t>(material_index.size());
            normals = gpu.create_buffer<luisa::float4>(normals_cpu.size());
            boxes = gpu.create_buffer<luisa::float4>(b.size());
            children = gpu.create_buffer<luisa::uint4>(c.size());
            parents = gpu.create_buffer<luisa::uint2>(p.size());
            light_alias = gpu.create_buffer<luisa::uint2>(alias.size());
            light_probability = gpu.create_buffer<float>(probability.size());
            directions = gpu.create_buffer<uint32_t>(sizeof(sobol_directions) / sizeof(uint32_t));
            light_bounds = gpu.create_buffer<luisa::float4>(light_b.size());
            light_nodes = gpu.create_buffer<luisa::uint4>(light_n.size());
            light_leaves = gpu.create_buffer<uint32_t>(leaf_of.size());
            bytes = sizeof(sobol_directions) + (v.size() + m.size() + normals_cpu.size() + b.size()) * sizeof(luisa::float4) +
                c.size() * sizeof(luisa::uint4) + (p.size() + alias.size()) * sizeof(luisa::uint2) +
                material_index.size() * sizeof(uint32_t) + probability.size() * sizeof(float) + light_b.size() * sizeof(luisa::float4) +
                light_n.size() * sizeof(luisa::uint4) + leaf_of.size() * sizeof(uint32_t);
            stream << vertices.copy_from(v.data()) << materials.copy_from(m.data())
                << material_ids.copy_from(material_index.data()) << normals.copy_from(normals_cpu.data()) << boxes.copy_from(b.data())
                << children.copy_from(c.data()) << parents.copy_from(p.data())
                << light_alias.copy_from(alias.data()) << light_probability.copy_from(probability.data())
                << directions.copy_from(sobol_directions) << light_bounds.copy_from(light_b.data())
                << light_nodes.copy_from(light_n.data()) << light_leaves.copy_from(leaf_of.data())
                << lcompute::synchronize();
            build_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        }
    };
}
