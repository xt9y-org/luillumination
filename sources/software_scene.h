#pragma once

#include "sources/path_sampling.h"
#include "sources/instance_bvh.h"
#include <chrono>
#include <numeric>
#include <map>
#include <cstring>
#include <cstdlib>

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
        lcompute::Buffer<uint32_t> vertex_indices, vertex_blocks;
        static constexpr uint32_t vertex_block_size = 64u;
        bool packed_vertices = false, instanced_vertices = false;
        lcompute::Buffer<luisa::uint2> triangle_sources;
        lcompute::Buffer<luisa::uint4> mesh_triangles;
        lcompute::Buffer<luisa::float4> instance_rows;
        struct TriangleVertices { lcompute::Float3 a, b, c; };
        TriangleVertices triangle(lcompute::UInt id)
        {
            using namespace lcompute;
            if (instanced_vertices)
            {
                auto source = triangle_sources->read(id);
                auto tri = mesh_triangles->read(source.x);
                auto r0 = instance_rows->read(source.y * 3u);
                auto r1 = instance_rows->read(source.y * 3u + 1u);
                auto r2 = instance_rows->read(source.y * 3u + 2u);
                auto transform = [&](UInt index) {
                    auto p = vertices->read(index).xyz();
                    return make_float3(dot(r0.xyz(), p) + r0.w,
                        dot(r1.xyz(), p) + r1.w, dot(r2.xyz(), p) + r2.w);
                };
                return {transform(tri.x), transform(tri.y), transform(tri.z)};
            }
            if (packed_vertices)
            {
                UInt base = vertex_blocks->read(id / vertex_block_size);
                UInt i = vertex_indices->read(id);
                return {vertices->read(base + (i & 255u)).xyz(),
                    vertices->read(base + ((i >> 8u) & 255u)).xyz(),
                    vertices->read(base + ((i >> 16u) & 255u)).xyz()};
            }
            return {vertices->read(id * 3u).xyz(), vertices->read(id * 3u + 1u).xyz(),
                vertices->read(id * 3u + 2u).xyz()};
        }
        lcompute::Buffer<luisa::uint4> children, compact_nodes;
        lcompute::Buffer<uint32_t> compact_leaves;
        uint32_t compact_count = 0u;
        InstanceBvh instance_bvh;
        static constexpr uint32_t voxel_dim = 48u, voxel_capacity = 16u, voxel_stride = voxel_capacity + 1u;
        static constexpr uint32_t brick_size = 4u, brick_dim = voxel_dim / brick_size;
        lcompute::Buffer<uint32_t> voxel_cells, brick_distance;
        bool distance_skip = true;
        V voxel_origin{}, voxel_step{};
        bool voxel_ready = true;
        lcompute::Buffer<uint32_t> material_ids;
        lcompute::Buffer<luisa::uint2> parents;
        lcompute::Buffer<luisa::uint2> light_alias;
        lcompute::Buffer<float> light_probability;
        lcompute::Buffer<uint32_t> directions;
        lcompute::Buffer<luisa::uint4> spatial_alias, normal_alias;
        uint32_t normal_grid_dim = 0u;
        lcompute::Buffer<uint32_t> emitter_indices;
        V light_grid_min{}, light_grid_scale{};
        uint32_t light_grid_dim = 1u;
        uint32_t light_count = 0, wide_count = 0, binary_count = 0;
        size_t bytes = 0;
        double build_ms = 0.0;

        SoftwareScene(lcompute::Device &gpu, lcompute::Stream &stream, const Geometry &geometry,
            const scene::Data *source = nullptr)
        {
            auto start = std::chrono::steady_clock::now();
            std::vector<Primitive> primitives;
            std::vector<Binary> tree;
            primitives.reserve(geometry.triangles.size());
            const char *instance_storage = std::getenv("LUILLUMINATION_INSTANCE_VERTICES");
            bool request_instances = source && instance_storage && instance_storage[0] == '1';
            for (uint32_t i = 0; i < geometry.triangles.size(); ++i)
            {
                const auto &t = geometry.triangles[i];
                Bounds b;
                b.grow(t.a); b.grow(t.b); b.grow(t.c);
                if (request_instances)
                {
                    const auto &inst = source->instances[t.instance_id];
                    const auto &mesh = source->meshes[inst.mesh_id];
                    for (uint32_t a = 0u; a < 3u; ++a)
                    {
                        double magnitude = std::abs(double(inst.transform[a * 4u + 3u]));
                        for (uint32_t j = 0u; j < 3u; ++j)
                        {
                            double maximum = 0.;
                            for (uint32_t k = 0u; k < 3u; ++k)
                            {
                                size_t index = size_t(mesh.indices[size_t(t.primitive_id) * 3u + k]) * 3u + j;
                                maximum = std::max(maximum, std::abs(double(mesh.positions[index])));
                            }
                            magnitude += maximum * std::abs(double(inst.transform[a * 4u + j]));
                        }
                        double error = std::max(1e-8, magnitude * 7.62939453125e-6);
                        b.lo[a] = std::nextafter(float(double(b.lo[a]) - error), -INFINITY);
                        b.hi[a] = std::nextafter(float(double(b.hi[a]) + error), INFINITY);
                    }
                }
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
            const char *packed_option = std::getenv("LUILLUMINATION_PACKED_TRIANGLES");
            bool request_packed = packed_option && packed_option[0] == '1';
            std::vector<uint32_t> indices, blocks;
            if (request_packed)
            {
                indices.reserve(primitives.size());
                blocks.reserve((primitives.size() + vertex_block_size - 1u) / vertex_block_size);
            }
            else v.reserve(primitives.size() * 3);
            // A block contains at most 192 unique vertices; a local index
            // therefore fits in one byte. Exact IEEE coordinates are retained.
            struct VertexSlot { std::array<uint32_t, 3> key{}; uint32_t index = invalid; };
            std::array<VertexSlot, 512> dictionary{};
            auto vertex_bits = [](V p) {
                std::array<uint32_t, 3> key{};
                for (uint32_t a = 0u; a < 3u; ++a) std::memcpy(&key[a], &p[a], sizeof(float));
                return key;
            };
            auto intern = [&](V vertex) {
                auto key = vertex_bits(vertex);
                uint32_t hash = (key[0] * 0x9e3779b9u) ^ (key[1] * 0x85ebca6bu) ^ (key[2] * 0xc2b2ae35u);
                hash ^= hash >> 16u;
                uint32_t slot = hash & 511u;
                while (dictionary[slot].index != invalid && dictionary[slot].key != key)
                    slot = (slot + 1u) & 511u;
                if (dictionary[slot].index == invalid)
                {
                    uint32_t local = uint32_t(v.size()) - blocks.back();
                    dictionary[slot] = {key, local};
                    v.push_back(pack(vertex));
                }
                return dictionary[slot].index;
            };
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
                if (request_packed)
                {
                    if (i % vertex_block_size == 0u)
                    {
                        blocks.push_back(uint32_t(v.size()));
                        for (auto &entry : dictionary) entry.index = invalid;
                    }
                    uint32_t a = intern(t.a), b = intern(t.b), c = intern(t.c);
                    indices.push_back(a | (b << 8u) | (c << 16u));
                }
                else { v.push_back(pack(t.a)); v.push_back(pack(t.b)); v.push_back(pack(t.c)); }
                std::array<float, 6> key{t.color[0], t.color[1], t.color[2],
                    t.emission[0], t.emission[1], t.emission[2]};
                auto [it, inserted] = material_map.emplace(key, uint32_t(m.size() / 2));
                if (inserted) { m.push_back(pack(t.color)); m.push_back(pack(t.emission)); }
                material_index.push_back(it->second);
                normals_cpu.push_back(pack(scale(n, 1.f / len), area));
                double power = double(area) * (.2126 * t.emission[0] + .7152 * t.emission[1] + .0722 * t.emission[2]);
                if (power > 0.0) { emitters.push_back(i); weights.push_back(power); }
            }

            if (request_packed)
            {
                size_t packed_bytes = v.size() * sizeof(luisa::float4) +
                    (indices.size() + blocks.size()) * sizeof(uint32_t);
                size_t flat_bytes = primitives.size() * 3u * sizeof(luisa::float4);
                packed_vertices = packed_bytes < flat_bytes;
                if (!packed_vertices)
                {
                    v.clear(); v.reserve(primitives.size() * 3u);
                    indices.clear(); blocks.clear();
                    for (const auto &p : primitives)
                    {
                        const auto &t = geometry.triangles[p.id];
                        v.push_back(pack(t.a)); v.push_back(pack(t.b)); v.push_back(pack(t.c));
                    }
                }
            }
            if (!packed_vertices) { indices.assign(1u, 0u); blocks.assign(1u, 0u); }

            // Four-way nodes in structure-of-arrays order: all four quantized
            // X/Y/Z slabs and the four references are contiguous vector loads.
            auto wide = [&](auto &&self, uint32_t source, uint32_t parent, uint32_t slot) -> uint32_t {
                uint32_t id = uint32_t(p.size());
                p.push_back(luisa::make_uint2(parent, slot));
                auto bounds = tree[source].bounds;
                V extent = sub(bounds.hi, bounds.lo), base{}, step{};
                for (int a = 0; a < 3; ++a)
                {
                    // Expand once on CPU, instead of computing a guard and
                    // quantization scale on every GPU node visit.
                    double pad = std::max(1e-8, (std::abs(double(bounds.lo[a])) +
                        std::abs(double(extent[a]))) * 1.9073486328125e-6);
                    base[a] = std::nextafter(float(double(bounds.lo[a]) - pad),
                        -std::numeric_limits<float>::infinity());
                    double upper = double(bounds.hi[a]) + pad;
                    step[a] = std::nextafter(float((upper - double(base[a])) / 65535.0),
                        std::numeric_limits<float>::infinity());
                }
                b.push_back(pack(base)); b.push_back(pack(step));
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
                        double f = 1.0 / double(step[a]);
                        uint32_t lo = uint32_t(std::clamp(std::floor((double(n.bounds.lo[a]) - base[a]) * f) - 1.0, 0.0, 65535.0));
                        uint32_t hi = uint32_t(std::clamp(std::ceil((double(n.bounds.hi[a]) - base[a]) * f) + 1.0, 0.0, 65535.0));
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

            // Experimental 80-byte BVH8 node: FP32 origin + three packed
            // power-of-two exponents, child/leaf bases + eight metadata bytes,
            // then six arrays of eight quantized bounds. Leaf indirection
            // preserves original reordered triangle IDs for MIS/materials.
            std::vector<luisa::uint4> compact(5u);
            std::vector<uint32_t> leaf_refs;
            auto bits = [](float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; };
            auto wide8 = [&](auto &&self, uint32_t source, uint32_t id) -> void {
                const auto bounds = tree[source].bounds;
                V base{}, step{};
                uint32_t exponent = 0u;
                for (uint32_t a = 0; a < 3u; ++a)
                {
                    double pad = std::max(1e-8, (std::abs(double(bounds.lo[a])) +
                        std::abs(double(bounds.hi[a]))) * 1.9073486328125e-6);
                    base[a] = std::nextafter(float(double(bounds.lo[a]) - pad), -INFINITY);
                    double span = double(bounds.hi[a]) + pad - double(base[a]);
                    int e = std::clamp(int(std::ceil(std::log2(span / 255.0))), -126, 127);
                    step[a] = std::ldexp(1.f, e);
                    exponent |= uint32_t(e + 127) << (8u * a);
                }
                std::vector<uint32_t> frontier{source};
                while (frontier.size() < 8u)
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
                // Assign children to directional octants once. Traversal can
                // select a near-side order from ray signs without sorting.
                std::array<uint32_t, 8> ordered{};
                ordered.fill(invalid);
                V extent = sub(bounds.hi, bounds.lo);
                std::array<V, 8> relative{};
                for (uint32_t j = 0u; j < frontier.size(); ++j)
                    for (uint32_t a = 0u; a < 3u; ++a)
                    {
                        const auto &b = tree[frontier[j]].bounds;
                        relative[j][a] = extent[a] > 0.f ?
                            ((b.lo[a] - bounds.lo[a]) + (b.hi[a] - bounds.lo[a])) / extent[a] - 1.f : 0.f;
                    }
                uint32_t used = 0u;
                for (uint32_t k = 0u; k < frontier.size(); ++k)
                {
                    float best = -INFINITY;
                    uint32_t child = 0u, slot = 0u;
                    for (uint32_t j = 0u; j < frontier.size(); ++j)
                    {
                        if (used & (1u << j)) continue;
                        for (uint32_t o = 0u; o < 8u; ++o)
                        {
                            if (ordered[o] != invalid) continue;
                            float score = 0.f;
                            for (uint32_t a = 0u; a < 3u; ++a)
                                score += relative[j][a] * ((o & (1u << a)) ? 1.f : -1.f);
                            if (score > best) { best = score; child = j; slot = o; }
                        }
                    }
                    used |= 1u << child;
                    ordered[slot] = frontier[child];
                }
                uint32_t child_base = uint32_t(compact.size() / 5u);
                uint32_t leaf_base = uint32_t(leaf_refs.size());
                uint32_t internal = 0u, leaf = 0u, meta[2]{}, q[3][4]{};
                for (uint32_t j = 0; j < 8u; ++j)
                {
                    if (ordered[j] == invalid) continue;
                    const auto n = tree[ordered[j]];
                    uint32_t m;
                    if (n.count)
                    {
                        m = ++leaf;
                        leaf_refs.push_back(leaf_bit | (n.count << 24u) | n.first);
                    }
                    else m = 128u | (++internal);
                    meta[j / 4u] |= m << ((j & 3u) * 8u);
                    for (uint32_t a = 0; a < 3u; ++a)
                    {
                        uint32_t low = uint32_t(std::clamp(std::floor((double(n.bounds.lo[a]) - base[a]) / step[a]) - 1.0, 0.0, 255.0));
                        uint32_t high = uint32_t(std::clamp(std::ceil((double(n.bounds.hi[a]) - base[a]) / step[a]) + 1.0, 0.0, 255.0));
                        q[a][j / 4u] |= low << ((j & 3u) * 8u);
                        q[a][2u + j / 4u] |= high << ((j & 3u) * 8u);
                    }
                }
                compact[id * 5u] = luisa::make_uint4(bits(base[0]), bits(base[1]), bits(base[2]), exponent);
                compact[id * 5u + 1u] = luisa::make_uint4(child_base, leaf_base, meta[0], meta[1]);
                for (uint32_t a = 0; a < 3u; ++a)
                    compact[id * 5u + 2u + a] = luisa::make_uint4(q[a][0], q[a][1], q[a][2], q[a][3]);
                compact.resize(compact.size() + size_t(internal) * 5u);
                uint32_t next = child_base;
                for (auto child : ordered)
                    if (child != invalid && !tree[child].count) self(self, child, next++);
            };
            wide8(wide8, 0u, 0u);
            compact_count = uint32_t(compact.size() / 5u);

            // Conservative bounded triangle grid. A cell with too many
            // triangles is marked for exact BVH fallback, never truncated.
            std::vector<uint32_t> voxels(size_t(voxel_dim) * voxel_dim * voxel_dim * voxel_stride, 0u);
            for (int a = 0; a < 3; ++a)
            {
                double pad = std::max(1e-6, (std::abs(double(geometry.lo[a])) +
                    std::abs(double(geometry.hi[a]))) * 3.814697265625e-6);
                voxel_origin[a] = std::nextafter(float(double(geometry.lo[a]) - pad), -INFINITY);
                voxel_step[a] = std::nextafter(float((double(geometry.hi[a]) + pad -
                    double(voxel_origin[a])) / voxel_dim), INFINITY);
            }
            uint64_t visits = 0u;
            constexpr uint64_t voxel_build_budget = 32u * 1024u * 1024u;
            for (uint32_t i = 0u; i < primitives.size(); ++i)
            {
                int lo[3], hi[3];
                for (int a = 0; a < 3; ++a)
                {
                    double p = (double(primitives[i].bounds.lo[a]) - voxel_origin[a]) / voxel_step[a];
                    double q = (double(primitives[i].bounds.hi[a]) - voxel_origin[a]) / voxel_step[a];
                    // Expand in cell coordinates to include shared boundaries.
                    lo[a] = std::clamp(int(std::floor(p - 1e-3)), 0, int(voxel_dim) - 1);
                    hi[a] = std::clamp(int(std::floor(q + 1e-3)), 0, int(voxel_dim) - 1);
                }
                uint64_t volume = uint64_t(hi[0] - lo[0] + 1) * (hi[1] - lo[1] + 1) * (hi[2] - lo[2] + 1);
                visits += volume;
                if (visits > voxel_build_budget)
                {
                    voxel_ready = false;
                    voxels.assign(1u, invalid);
                    break;
                }
                for (int z = lo[2]; z <= hi[2]; ++z)
                    for (int y = lo[1]; y <= hi[1]; ++y)
                        for (int x = lo[0]; x <= hi[0]; ++x)
                        {
                            size_t offset = (size_t(x) + size_t(y) * voxel_dim +
                                size_t(z) * voxel_dim * voxel_dim) * voxel_stride;
                            uint32_t count = voxels[offset];
                            if (count == invalid) continue;
                            if (count == voxel_capacity) { voxels[offset] = invalid; continue; }
                            voxels[offset + 1u + count] = i;
                            voxels[offset] = count + 1u;
                        }
            }

            // Exact Chebyshev distance to the nearest occupied brick.
            // Overflow cells count as occupied. A radius (distance - 1)
            // cube of bricks is empty by construction, including diagonals.
            const char *skip_option = std::getenv("LUILLUMINATION_VOXEL_SKIP");
            distance_skip = !(skip_option && skip_option[0] == '0');
            std::vector<uint32_t> distances(voxel_ready && distance_skip ?
                brick_dim * brick_dim * brick_dim : 1u, brick_dim);
            if (voxel_ready && distance_skip)
            {
                std::vector<uint32_t> queue;
                queue.reserve(distances.size());
                for (uint32_t z = 0u; z < voxel_dim; ++z)
                    for (uint32_t y = 0u; y < voxel_dim; ++y)
                        for (uint32_t x = 0u; x < voxel_dim; ++x)
                        {
                            size_t cell = (x + y * voxel_dim + z * voxel_dim * voxel_dim) * voxel_stride;
                            if (!voxels[cell]) continue;
                            uint32_t brick = x / brick_size + (y / brick_size) * brick_dim +
                                (z / brick_size) * brick_dim * brick_dim;
                            if (distances[brick] != 0u)
                            {
                                distances[brick] = 0u;
                                queue.push_back(brick);
                            }
                        }
                for (size_t head = 0u; head < queue.size(); ++head)
                {
                    uint32_t b = queue[head], next = distances[b] + 1u;
                    int x = int(b % brick_dim), y = int((b / brick_dim) % brick_dim);
                    int z = int(b / (brick_dim * brick_dim));
                    for (int dz = -1; dz <= 1; ++dz)
                        for (int dy = -1; dy <= 1; ++dy)
                            for (int dx = -1; dx <= 1; ++dx)
                            {
                                int xx = x + dx, yy = y + dy, zz = z + dz;
                                if (xx < 0 || yy < 0 || zz < 0 ||
                                    xx >= int(brick_dim) || yy >= int(brick_dim) || zz >= int(brick_dim)) continue;
                                uint32_t n = uint32_t(xx + yy * int(brick_dim) + zz * int(brick_dim * brick_dim));
                                if (distances[n] <= next) continue;
                                distances[n] = next; queue.push_back(n);
                            }
                }
            }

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

            // Precompute a spatially varying distribution in each grid cell.
            // Every cell has full emitter support, with a global-power mixture.
            // Store actual quantized PMFs, including the alias contribution.
            constexpr size_t spatial_budget = 16u * 1024u * 1024u;
            if (light_count > 1u)
            {
                for (uint32_t d : {8u, 4u, 2u})
                    if (size_t(d) * d * d * light_count * sizeof(luisa::uint4) <= spatial_budget)
                    { light_grid_dim = d; break; }
            }
            light_grid_min = geometry.lo;
            auto grid_extent = sub(geometry.hi, geometry.lo);
            for (int a = 0; a < 3; ++a)
                light_grid_scale[a] = float(light_grid_dim) / std::max(grid_extent[a], 1e-6f);
            std::vector<uint32_t> emitter_map(light_grid_dim > 1u ? primitives.size() : 1u, invalid);
            if (light_grid_dim > 1u)
                for (uint32_t i = 0; i < light_count; ++i) emitter_map[emitters[i]] = i;

            uint32_t cells = light_grid_dim * light_grid_dim * light_grid_dim;
            std::vector<luisa::uint4> spatial(light_grid_dim > 1u ? size_t(cells) * light_count : 1u);
            if (light_grid_dim > 1u)
            {
                double global_sum = std::accumulate(weights.begin(), weights.end(), 0.0);
                std::vector<double> local(light_count), scaled(light_count), pmf(light_count);
                std::vector<uint32_t> small, large, other(light_count), threshold(light_count);
                small.reserve(light_count); large.reserve(light_count);
                for (uint32_t cell = 0; cell < cells; ++cell)
                {
                    uint32_t coords[3]{cell % light_grid_dim, (cell / light_grid_dim) % light_grid_dim,
                        cell / (light_grid_dim * light_grid_dim)};
                    V center{}, half{};
                    for (int a = 0; a < 3; ++a)
                    {
                        half[a] = .5f * grid_extent[a] / float(light_grid_dim);
                        center[a] = geometry.lo[a] + (float(coords[a]) + .5f) * 2.f * half[a];
                    }
                    double floor_dist2 = std::max(double(dot(half, half)) * .0625, 1e-12);
                    double sum = 0.0;
                    for (uint32_t i = 0; i < light_count; ++i)
                    {
                        const auto &p = primitives[emitters[i]];
                        auto delta = sub(p.center, center);
                        local[i] = weights[i] / std::max(double(dot(delta, delta)), floor_dist2);
                        sum += local[i];
                    }
                    small.clear(); large.clear();
                    std::fill(pmf.begin(), pmf.end(), 0.0);
                    std::fill(threshold.begin(), threshold.end(), 16777216u);
                    std::iota(other.begin(), other.end(), 0u);
                    for (uint32_t i = 0; i < light_count; ++i)
                    {
                        scaled[i] = light_count * (.95 * local[i] / sum + .05 * weights[i] / global_sum);
                        (scaled[i] < 1.0 ? small : large).push_back(i);
                    }
                    while (!small.empty() && !large.empty())
                    {
                        uint32_t s = small.back(), l = large.back();
                        small.pop_back(); large.pop_back();
                        threshold[s] = uint32_t(std::clamp(std::round(scaled[s] * 16777216.0), 1.0, 16777216.0));
                        other[s] = l;
                        scaled[l] += scaled[s] - 1.0;
                        (scaled[l] < 1.0 ? small : large).push_back(l);
                    }
                    for (uint32_t i = 0; i < light_count; ++i)
                    {
                        double q = double(threshold[i]) / 16777216.0;
                        pmf[i] += q / light_count;
                        pmf[other[i]] += (1.0 - q) / light_count;
                    }
                    for (uint32_t i = 0; i < light_count; ++i)
                    {
                        float probability = float(pmf[i]);
                        uint32_t bits = 0;
                        std::memcpy(&bits, &probability, sizeof(bits));
                        spatial[size_t(cell) * light_count + i] =
                            luisa::make_uint4(other[i], threshold[i], bits, emitters[i]);
                    }
                }
            }

            // Receiver-normal-aware light proposals. Six axis lobes in a
            // coarse spatial grid, with a nonzero global power mixture.
            // This table is used for primary direct NEE only; its own PMF is
            // returned with every sample, so no change to secondary MIS.
            constexpr size_t normal_budget = 8u * 1024u * 1024u;
            if (light_count > 1u)
                for (uint32_t d : {4u, 2u, 1u})
                    if (size_t(d) * d * d * 6u * light_count * sizeof(luisa::uint4) <= normal_budget)
                    { normal_grid_dim = d; break; }
            std::vector<luisa::uint4> oriented(normal_grid_dim ?
                size_t(normal_grid_dim) * normal_grid_dim * normal_grid_dim * 6u * light_count : 1u);
            if (normal_grid_dim)
            {
                double global_sum = std::accumulate(weights.begin(), weights.end(), 0.0);
                std::vector<double> local(light_count), scaled(light_count), pmf(light_count);
                std::vector<uint32_t> small, large, other(light_count), threshold(light_count);
                small.reserve(light_count); large.reserve(light_count);
                uint32_t d = normal_grid_dim;
                for (uint32_t cell = 0u; cell < d * d * d; ++cell)
                {
                    uint32_t xyz[3]{cell % d, (cell / d) % d, cell / (d * d)};
                    V center{}, half{};
                    for (int a = 0; a < 3; ++a)
                    {
                        half[a] = (geometry.hi[a] - geometry.lo[a]) / (2.f * float(d));
                        center[a] = geometry.lo[a] + (float(xyz[a]) + .5f) * 2.f * half[a];
                    }
                    double floor_dist2 = std::max(double(dot(half, half)) * .0625, 1e-12);
                    for (uint32_t face = 0; face < 6u; ++face)
                    {
                        uint32_t axis = face / 2u;
                        float sign = face % 2u ? -1.f : 1.f;
                        double sum = 0.0;
                        for (uint32_t i = 0u; i < light_count; ++i)
                        {
                            auto delta = sub(primitives[emitters[i]].center, center);
                            double dist2 = std::max(double(dot(delta, delta)), floor_dist2);
                            double cosine = std::max(0.0, double(sign * delta[axis]) / std::sqrt(dist2));
                            local[i] = weights[i] * (.05 + .95 * cosine) / dist2;
                            sum += local[i];
                        }
                        small.clear(); large.clear();
                        std::fill(pmf.begin(), pmf.end(), 0.0);
                        std::fill(threshold.begin(), threshold.end(), 16777216u);
                        std::iota(other.begin(), other.end(), 0u);
                        for (uint32_t i = 0u; i < light_count; ++i)
                        {
                            scaled[i] = light_count * (.95 * local[i] / sum + .05 * weights[i] / global_sum);
                            (scaled[i] < 1.0 ? small : large).push_back(i);
                        }
                        while (!small.empty() && !large.empty())
                        {
                            uint32_t s = small.back(), l = large.back();
                            small.pop_back(); large.pop_back();
                            threshold[s] = uint32_t(std::clamp(std::round(scaled[s] * 16777216.0), 1.0, 16777216.0));
                            other[s] = l; scaled[l] += scaled[s] - 1.0;
                            (scaled[l] < 1.0 ? small : large).push_back(l);
                        }
                        for (uint32_t i = 0u; i < light_count; ++i)
                        {
                            double q = double(threshold[i]) / 16777216.0;
                            pmf[i] += q / light_count;
                            pmf[other[i]] += (1.0 - q) / light_count;
                        }
                        size_t base = (size_t(cell) * 6u + face) * light_count;
                        for (uint32_t i = 0u; i < light_count; ++i)
                            oriented[base + i] = luisa::make_uint4(other[i], threshold[i],
                                bits(float(pmf[i])), emitters[i]);
                    }
                }
            }

            // Optional source-mesh storage replaces (rather than supplements)
            // the candidate's world-space vertex buffer when it saves memory.
            // Triangle IDs, world-space material/normal tables and BVHs stay
            // stable. Transformed vertices may differ by FP32 roundoff.
            std::vector<luisa::uint2> source_ids;
            std::vector<luisa::uint4> source_triangles;
            std::vector<luisa::float4> source_rows;
            if (request_instances)
            {
                size_t old_bytes = v.size() * sizeof(luisa::float4) +
                    (indices.size() + blocks.size()) * sizeof(uint32_t);
                size_t estimate = primitives.size() * sizeof(luisa::uint2) +
                    source->instances.size() * 3u * sizeof(luisa::float4);
                std::vector<uint32_t> mesh_base(source->meshes.size(), invalid);
                std::vector<bool> used(source->meshes.size(), false);
                for (const auto &inst : source->instances) used[inst.mesh_id] = true;
                for (size_t j = 0u; j < used.size(); ++j)
                    if (used[j])
                    {
                        const auto &mesh = source->meshes[j];
                        estimate += (mesh.positions.size() / 3u + mesh.indices.size() / 3u) * sizeof(luisa::float4);
                    }
                if (estimate < old_bytes)
                {
                    std::vector<luisa::float4> local_vertices;
                    for (size_t j = 0u; j < used.size(); ++j)
                        if (used[j])
                        {
                            const auto &mesh = source->meshes[j];
                            uint32_t base = uint32_t(local_vertices.size());
                            mesh_base[j] = uint32_t(source_triangles.size());
                            for (size_t k = 0u; k < mesh.positions.size(); k += 3u)
                                local_vertices.push_back(pack({mesh.positions[k], mesh.positions[k+1u], mesh.positions[k+2u]}));
                            for (size_t k = 0u; k < mesh.indices.size(); k += 3u)
                                source_triangles.push_back(luisa::make_uint4(base + mesh.indices[k],
                                    base + mesh.indices[k+1u], base + mesh.indices[k+2u], 0u));
                        }
                    source_rows.reserve(source->instances.size() * 3u);
                    for (const auto &inst : source->instances)
                        for (uint32_t a = 0u; a < 3u; ++a)
                            source_rows.push_back(luisa::make_float4(inst.transform[a*4u], inst.transform[a*4u+1u],
                                inst.transform[a*4u+2u], inst.transform[a*4u+3u]));
                    source_ids.reserve(primitives.size());
                    for (const auto &p : primitives)
                    {
                        const auto &t = geometry.triangles[p.id];
                        source_ids.push_back(luisa::make_uint2(mesh_base[source->instances[t.instance_id].mesh_id] +
                            t.primitive_id, t.instance_id));
                    }
                    v.swap(local_vertices);
                    packed_vertices = false; instanced_vertices = true;
                    // Voxel domain was built from unexpanded world scene bounds.
                    // Until rebuilt for transformed storage, use the BVH instead.
                    voxel_ready = false;
                    indices.assign(1u, 0u); blocks.assign(1u, 0u);
                }
            }
            if (!instanced_vertices)
            {
                source_ids.resize(1u); source_triangles.resize(1u); source_rows.resize(1u);
            }
            triangle_sources = gpu.create_buffer<luisa::uint2>(source_ids.size());
            mesh_triangles = gpu.create_buffer<luisa::uint4>(source_triangles.size());
            instance_rows = gpu.create_buffer<luisa::float4>(source_rows.size());
            vertices = gpu.create_buffer<luisa::float4>(v.size());
            vertex_indices = gpu.create_buffer<uint32_t>(indices.size());
            vertex_blocks = gpu.create_buffer<uint32_t>(blocks.size());
            materials = gpu.create_buffer<luisa::float4>(m.size());
            material_ids = gpu.create_buffer<uint32_t>(material_index.size());
            normals = gpu.create_buffer<luisa::float4>(normals_cpu.size());
            boxes = gpu.create_buffer<luisa::float4>(b.size());
            children = gpu.create_buffer<luisa::uint4>(c.size());
            compact_nodes = gpu.create_buffer<luisa::uint4>(compact.size());
            compact_leaves = gpu.create_buffer<uint32_t>(leaf_refs.size());
            voxel_cells = gpu.create_buffer<uint32_t>(voxels.size());
            brick_distance = gpu.create_buffer<uint32_t>(distances.size());
            parents = gpu.create_buffer<luisa::uint2>(p.size());
            light_alias = gpu.create_buffer<luisa::uint2>(alias.size());
            light_probability = gpu.create_buffer<float>(probability.size());
            directions = gpu.create_buffer<uint32_t>(sobol_table.size());
            spatial_alias = gpu.create_buffer<luisa::uint4>(spatial.size());
            normal_alias = gpu.create_buffer<luisa::uint4>(oriented.size());
            emitter_indices = gpu.create_buffer<uint32_t>(emitter_map.size());
            bytes = sizeof(sobol_table) + (v.size() + m.size() + normals_cpu.size() + b.size()) * sizeof(luisa::float4) +
                c.size() * sizeof(luisa::uint4) + (p.size() + alias.size()) * sizeof(luisa::uint2) +
                material_index.size() * sizeof(uint32_t) + probability.size() * sizeof(float) + (spatial.size() + oriented.size()) * sizeof(luisa::uint4) +
                emitter_map.size() * sizeof(uint32_t) + compact.size() * sizeof(luisa::uint4) +
                (leaf_refs.size() + voxels.size() + distances.size() + indices.size() + blocks.size()) * sizeof(uint32_t);
            bytes += source_ids.size() * sizeof(luisa::uint2) + source_triangles.size() * sizeof(luisa::uint4) +
                source_rows.size() * sizeof(luisa::float4);
            stream << triangle_sources.copy_from(source_ids.data()) << mesh_triangles.copy_from(source_triangles.data())
                << instance_rows.copy_from(source_rows.data()) << vertices.copy_from(v.data()) << vertex_indices.copy_from(indices.data())
                << vertex_blocks.copy_from(blocks.data()) << materials.copy_from(m.data())
                << material_ids.copy_from(material_index.data()) << normals.copy_from(normals_cpu.data()) << boxes.copy_from(b.data())
                << children.copy_from(c.data()) << parents.copy_from(p.data())
                << compact_nodes.copy_from(compact.data()) << compact_leaves.copy_from(leaf_refs.data())
                << voxel_cells.copy_from(voxels.data()) << brick_distance.copy_from(distances.data())
                << light_alias.copy_from(alias.data()) << light_probability.copy_from(probability.data())
                << directions.copy_from(sobol_table.data()) << spatial_alias.copy_from(spatial.data())
                << normal_alias.copy_from(oriented.data())
                << emitter_indices.copy_from(emitter_map.data())
                << lcompute::synchronize();
            if (source) instance_bvh.build(gpu, stream, *source, geometry, primitives);
            bytes += instance_bvh.bytes;
            build_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        }
    };
}
