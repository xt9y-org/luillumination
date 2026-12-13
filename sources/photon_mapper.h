#pragma once

#include "sources/experiment.h"
#include <bit>
#include <cstdio>
#include <tuple>
#include <unordered_map>

namespace research
{
    static auto photon_trace(const GpuScene &scene, lcompute::Float3 origin,
        lcompute::Float3 direction, lcompute::Float far_t, bool any_hit = false)
    {
        using namespace lcompute;
        auto &tris = scene.triangles;
        auto &boxes = scene.bounds;
        auto &nodes = scene.nodes;
        const uint32_t nn = scene.node_count;
        Float best = far_t;
        UInt hit = 0xffffffffu;
        Float bu = 0.f, bv = 0.f;
        UInt node = 0u;
        // Compute reciprocal and parallel-axis masks once per ray.
        Bool3 parallel = abs(direction) < make_float3(1e-20f);
        Float3 inverse = make_float3(1.f) / select(direction, make_float3(1.f), parallel);

        loop([&] {
            if_(node >= nn, [&] { break_(); });

            auto meta = nodes->read(node);
            auto lo = boxes->read(node * 2u).xyz();
            auto hi = boxes->read(node * 2u + 1u).xyz();

            // Vector slabs without divergent per-axis branches in the
            // hot traversal loop. Parallel rays retain exact containment.
            Float3 a0 = (lo - origin) * inverse;
            Float3 a1 = (hi - origin) * inverse;
            Float3 near_slab = select(min(a0, a1), make_float3(-1e30f), parallel);
            Float3 far_slab = select(max(a0, a1), make_float3(1e30f), parallel);
            Float near_t = max(0.f, max(near_slab.x, max(near_slab.y, near_slab.z)));
            Float end_t = min(best, min(far_slab.x, min(far_slab.y, far_slab.z)));
            Bool valid = true;
            for (uint32_t a = 0; a < 3u; ++a)
                valid = valid & (!parallel[a] | ((origin[a] >= lo[a]) & (origin[a] <= hi[a])));

            if_(valid & (near_t <= end_t), [&] {
                if_(meta.z == 0u, [&] {
                    node += 1u;
                }).else_([&] {
                    for (auto i : dynamic_range(meta.y, meta.y + meta.z))
                    {
                        auto a = tris->read(i * 5u).xyz();
                        auto e1 = tris->read(i * 5u + 1u).xyz();
                        auto e2 = tris->read(i * 5u + 2u).xyz();
                        auto p = cross(direction, e2);
                        Float det = dot(e1, p);

                        if_(abs(det) > 1e-12f, [&] {
                            Float inv = 1.f / det;
                            auto q0 = origin - a;
                            Float u = dot(q0, p) * inv;
                            auto q = cross(q0, e1);
                            Float v = dot(direction, q) * inv;
                            Float t = dot(e2, q) * inv;

                            if_((u >= 0.f) & (v >= 0.f) & (u + v <= 1.f) &
                                (t > 0.f) & (t < best), [&] {
                                best = t;
                                hit = i;
                                bu = u;
                                bv = v;
                            });
                        });
                        if (any_hit)
                            if_(hit != 0xffffffffu, [&] { break_(); });
                    }

                    node = meta.x;
                });
            }).else_([&] {
                node = meta.x;
            });
            if (any_hit)
                if_(hit != 0xffffffffu, [&] { break_(); });
        });

        return std::tuple{best, hit, bu, bv};
    }

    // Equal-area triangular subdivision. Each triangle has n*n cells.
    // The packed offset is shared by the two independent surface sides.
    static lcompute::UInt photon_cell(lcompute::UInt packed, lcompute::Float u,
        lcompute::Float v)
    {
        using namespace lcompute;
        UInt n = (packed >> 26u) + 1u;
        Float x = clamp(u, 0.f, 1.f) * cast<float>(n);
        Float y = clamp(v, 0.f, 1.f) * cast<float>(n);
        UInt i = min(cast<uint32_t>(x), n - 1u);
        UInt j = min(cast<uint32_t>(y), n - i - 1u);
        UInt second = 0u;
        if_((i + j + 1u < n) &
            (x - cast<float>(i) + y - cast<float>(j) > 1.f), [&] {
            second = 1u;
        });
        return (packed & 0x03ffffffu) + i * (2u * n - i) + 2u * j + second;
    }

    static lcompute::Float photon_random(lcompute::UInt &state)
    {
        using namespace lcompute;
        state = state * 747796405u + 2891336453u;
        UInt word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
        word = (word >> 22u) ^ word;
        return cast<float>(word >> 8u) * (1.f / 16777216.f);
    }

    static lcompute::Float3 photon_tangent(lcompute::Float3 n)
    {
        using namespace lcompute;
        Float3 axis = make_float3(0.f, 1.f, 0.f);
        if_(abs(n.y) > .9f, [&] { axis = make_float3(1.f, 0.f, 0.f); });
        return normalize(cross(axis, n));
    }

    static lcompute::Float3 photon_cosine(lcompute::Float3 n, lcompute::UInt &state)
    {
        using namespace lcompute;
        Float r = sqrt(photon_random(state)), phi = 6.28318530718f * photon_random(state);
        Float3 t = photon_tangent(n), b = cross(n, t);
        return normalize(t * (r * cos(phi)) + b * (r * sin(phi)) +
            n * sqrt(max(0.f, 1.f - r * r)));
    }

    struct PhotonConfig {
        uint32_t paths = 32768;
        uint32_t cells = 65536;
        uint32_t memory_mib = 0; // Automatic unless explicitly capped.
        uint32_t primary_samples = 1;
        bool reconstruct = true;
        uint32_t gather_samples = 3;
        uint32_t light_samples = 1;
        uint32_t sky_sites = 4;
        uint32_t sky_directions = 2;
        bool live = false;
        bool spatial_filter = true;
        uint32_t filter_radius = 1;
        uint32_t control_samples = 16;
        uint32_t control_sites = 2;
        bool control_variates = true;
    };

    class PhotonMapper final : public Experiment
    {
    private:
        PhotonConfig config;
        lcompute::Buffer<uint32_t> atlas, layout, hits, sky_hits, control_records;
        lcompute::Buffer<luisa::float4> resolved, control_mean, receiver_base;
        lcompute::Buffer<float> inverse_area;
        lcompute::Buffer<uint32_t> subdivisions, neighbors;
        lcompute::Buffer<luisa::float4> sites, receiver_points, receiver_normals;
        lcompute::Buffer<luisa::float4> lighting_cache, mesh_cache, filtered_lighting, filtered_mesh;
        lcompute::Buffer<luisa::float4> sky_points, sky_normals;
        lcompute::Buffer<luisa::uint2> light_alias, receivers;
        lcompute::Shader1D<> clear, control_trace, control_reduce;
        lcompute::Shader1D<float> resolve;
        lcompute::Shader1D<uint32_t, uint32_t> shoot;
        lcompute::Shader1D<uint32_t, uint32_t, float> sky;
        lcompute::Shader2D<luisa::float3, luisa::float3, luisa::float3,
            luisa::float3, float> primary;
        lcompute::Shader2D<uint32_t> gather;
        lcompute::Shader2D<float, luisa::float3> filter_horizontal;
        lcompute::Shader2D<lcompute::Image<float>, float, float, luisa::float3> shade;
        uint32_t cell_count = 0, light_count = 0;
        size_t triangle_count = 0;
        float spacing = 0.f;
        uint64_t transport_revision = 0, primary_revision = 0;
        bool image_valid = false, primary_valid = false;
        uint64_t paths = 0;
        size_t bytes = 0, receiver_bytes = 0;
        char info[192]{};

        // Use integer CAS on float bits: no Vulkan float-atomic extension
        // or shader int64 requirement, and no fixed-point quantization.
        void add_flux(lcompute::UInt index, lcompute::Float value)
        {
            using namespace lcompute;
            if_(value > 0.f, [&] {
                UInt old = atlas->atomic(index).fetch_add(0u);
                loop([&] {
                    Float sum = old.as<float>() + value;
                    UInt desired = sum.as<uint32_t>();
                    UInt seen = atlas->atomic(index).compare_exchange(old, desired);
                    if_(seen == old, [&] { break_(); });
                    old = seen;
                });
            });
        }

        static float triangle_area(const Triangle &t)
        {
            V n = cross(sub(t.b, t.a), sub(t.c, t.a));
            return .5f * std::sqrt(dot(n, n));
        }

    public:
        PhotonMapper(lcompute::Device &gpu, lcompute::Stream &stream,
            const GpuScene &scene, const Geometry &geometry, luisa::uint2 resolution,
            PhotonConfig settings)
            : config(settings), light_count(scene.light_count)
        {
            using namespace lcompute;

            if (config.primary_samples != 1u && config.primary_samples != 4u)
                throw std::runtime_error("LUILLUMINATION_PHOTON_PRIMARY_SAMPLES must be 1 or 4");

            const uint32_t samples = config.primary_samples;
            const uint32_t sky_samples = config.sky_sites;
            const uint32_t sky_rays = sky_samples * config.sky_directions;
            const uint32_t control_count = config.control_samples;
            const uint32_t control_sites = std::min(config.control_sites, sky_samples);
            const size_t receiver_count = size_t(resolution.x) * resolution.y * samples;
            receiver_bytes = receiver_count * (sizeof(luisa::uint2) + (6u + uint32_t(config.control_variates)) * sizeof(luisa::float4));

            const size_t triangles = geometry.triangles.size();
            triangle_count = triangles;
            constexpr uint64_t mib = 1024u * 1024u;
            const uint64_t metadata = triangles * sizeof(uint32_t) +
                std::max<size_t>(1, light_count) * sizeof(luisa::uint2) + receiver_bytes;

            // Raw flux, hit counts, resolved irradiance for both sides,
            // inverse area, geometric neighbors, and area-stratified sky sites.
            constexpr uint32_t neighbor_count = 32u;
            constexpr uint32_t gather_neighbors = 4u;
            const uint64_t cell_bytes = 28u + 16u + 32u + 16u + neighbor_count * 4u +
                uint64_t(sky_samples) * 2u * sizeof(luisa::float4) +
                (config.control_variates ? 2u * control_sites * (sizeof(luisa::float4) + uint64_t(control_count) * sizeof(uint32_t)) : 0u);
            // Bound the extra microtriangle mapping independently of cell count.
            constexpr uint64_t subdivision_bytes = 32u;
            const uint64_t budget = config.memory_mib ?
                uint64_t(config.memory_mib) * mib : metadata + uint64_t(config.cells) * (cell_bytes + subdivision_bytes) + 4u;
            const uint64_t max_cells = budget > metadata + 4u ? (budget - metadata - 4u) / (cell_bytes + subdivision_bytes) : 0u;
            const uint32_t target = uint32_t(std::min<uint64_t>(
                std::min<uint64_t>(max_cells, config.cells), (1u << 26u) - 1u
            ));

            if (!target)
                throw std::runtime_error(
                    "Photon atlas metadata exceeds the configured memory budget"
                );

            std::vector<float> areas(triangles);
            double total_area = 0.;

            for (size_t i = 0; i < triangles; ++i)
            {
                areas[i] = triangle_area(geometry.triangles[i]);
                if (!(areas[i] > 0.f) || !std::isfinite(areas[i]))
                    throw std::runtime_error("Invalid photon atlas triangle area");
                total_area += areas[i];
            }

            // Spatial quantization is performed in scene-relative coordinates.
            // Separate orientation bins and narrow plane bands limit mixing
            // across creases and parallel layers. This is not a topological
            // connectivity guarantee: it is an area-averaged flux estimator.
            struct Key {
                std::array<int32_t, 7> value;
                bool operator==(const Key &) const = default;
            };
            struct KeyHash {
                size_t operator()(const Key &key) const noexcept
                {
                    uint64_t h = 1469598103934665603ull;
                    for (int32_t v : key.value)
                    {
                        h ^= uint32_t(v);
                        h *= 1099511628211ull;
                    }
                    return size_t(h);
                }
            };

            std::vector<uint32_t> map(triangles);
            std::vector<double> cell_areas;
            std::vector<V> cell_centers, cell_normals;
            std::vector<luisa::float4> sample_points, sample_normals;
            std::vector<uint32_t> micro_map;
            cell_areas.reserve(target);
            uint64_t grouped = 0, split = 0;
            uint32_t attempts = 0;
            const V origin = geometry.lo;
            const V span = sub(geometry.hi, origin);
            const double max_extent = std::max({double(span[0]), double(span[1]), double(span[2])});
            spacing = float(std::max({
                std::sqrt(total_area / double(target)),
                max_extent / 1000000., 1e-8
            }));

            // Increase physical spacing until the complete atlas fits.
            // Never omit a triangle or discard flux to enforce the budget.
            for (;;)
            {
                std::unordered_map<Key, uint32_t, KeyHash> groups;
                groups.reserve(std::min<size_t>(triangles, target));
                cell_areas.clear();
                cell_centers.clear();
                cell_normals.clear();
                sample_points.clear();
                sample_normals.clear();
                uint32_t rng = 0x85ebca6bu;
                auto random = [&] {
                    rng = rng * 747796405u + 2891336453u;
                    uint32_t w = ((rng >> ((rng >> 28u) + 4u)) ^ rng) * 277803737u;
                    return float((w ^ (w >> 22u)) >> 8u) * (1.f / 16777216.f);
                };
                micro_map.clear();
                grouped = split = 0;
                bool fits = true;

                auto index = [&](double value) {
                    return int32_t(std::floor(value));
                };

                auto insert_cell = [&](V center, V normal, double area, V a, V e1, V e2, uint32_t tri) {
                    std::array<int32_t, 3> pos{}, orientation{};
                    V local{}, axis{};

                    for (uint32_t a = 0; a < 3u; ++a)
                    {
                        pos[a] = index(double(center[a]) / spacing);
                        local[a] = float(double(center[a]) - (double(pos[a]) + .5) * spacing);
                        orientation[a] = index(double(normal[a]) * 4.);
                        axis[a] = (float(orientation[a]) + .5f) * .25f;
                    }

                    axis = scale(axis, 1.f / std::sqrt(dot(axis, axis)));

                    Key key{{pos[0], pos[1], pos[2],
                        orientation[0], orientation[1], orientation[2],
                        index(double(dot(axis, local)) / (.125 * spacing))}};

                    auto it = groups.find(key);
                    if (it == groups.end())
                    {
                        if (cell_areas.size() == target)
                        {
                            fits = false;
                            return 0u;
                        }

                        uint32_t id = uint32_t(cell_areas.size());
                        it = groups.emplace(key, id).first;
                        cell_areas.push_back(0.);
                        cell_centers.push_back({});
                        cell_normals.push_back({});
                        sample_points.resize(sample_points.size() + sky_samples);
                        sample_normals.resize(sample_normals.size() + sky_samples);
                    }

                    uint32_t id = it->second;
                    double sum = cell_areas[id] + area;
                    float weight = float(area / sum);
                    cell_centers[id] = add(cell_centers[id],
                        scale(sub(center, cell_centers[id]), weight));
                    cell_normals[id] = add(cell_normals[id],
                        scale(sub(normal, cell_normals[id]), weight));
                    cell_areas[id] = sum;
                    // Independent area-weighted reservoirs of actual points
                    // on the cell's triangles, never its off-surface centroid.
                    for (uint32_t slot = 0; slot < sky_samples; ++slot)
                    {
                        if (random() >= weight) continue;
                        float u = std::sqrt(random()), v = random();
                        V p = add(a, add(scale(e1, u * (1.f - v)), scale(e2, u * v)));
                        size_t k = size_t(id) * sky_samples + slot;
                        sample_points[k] = luisa::make_float4(p[0], p[1], p[2], float(tri));
                        sample_normals[k] = luisa::make_float4(normal[0], normal[1], normal[2], 0.f);
                    }
                    return id;
                };

                for (size_t i = 0; i < triangles && fits; ++i)
                {
                    const auto &t = geometry.triangles[i];
                    V e1 = sub(t.b, t.a), e2 = sub(t.c, t.a), e3 = sub(t.c, t.b);
                    float length_max = std::sqrt(std::max({dot(e1, e1), dot(e2, e2), dot(e3, e3)}));
                    V normal = scale(cross(e1, e2), .5f / areas[i]);
                    V base = sub(t.a, origin);
                    uint32_t n = uint32_t(std::clamp(
                        std::ceil(double(length_max) / spacing), 1., 32.
                    ));

                    if (n == 1u)
                    {
                        map[i] = insert_cell(add(base, scale(add(e1, e2), 1.f / 3.f)),
                            normal, areas[i], t.a, e1, e2, uint32_t(i));
                        ++grouped;
                        continue;
                    }

                    if (micro_map.size() + n * n > uint64_t(target) * 8u ||
                        micro_map.size() + n * n >= (1u << 26u))
                    {
                        fits = false;
                        break;
                    }

                    // Subtriangles use the same physical cell table as small
                    // triangles. Their area is counted exactly once.
                    map[i] = uint32_t(micro_map.size()) | ((n - 1u) << 26u);
                    double area = double(areas[i]) / (n * n);
                    for (uint32_t u = 0; u < n && fits; ++u)
                    {
                        for (uint32_t v = 0; v < n - u && fits; ++v)
                        {
                            auto deposit = [&](float offset) {
                                V p = add(base, add(scale(e1, (u + offset) / n),
                                    scale(e2, (v + offset) / n)));
                                const bool upper = offset > .5f;
                                V a = add(t.a, add(scale(e1, float(u + (upper ? 1u : 0u)) / n),
                                    scale(e2, float(v + (upper ? 1u : 0u)) / n)));
                                float sign = upper ? -1.f : 1.f;
                                micro_map.push_back(insert_cell(p, normal, area, a,
                                    scale(e1, sign / n), scale(e2, sign / n), uint32_t(i)));
                            };
                            deposit(1.f / 3.f);
                            if (u + v + 1u < n && fits) deposit(2.f / 3.f);
                        }
                    }
                    ++split;
                }

                if (fits) break;

                if (++attempts >= 32u || !std::isfinite(spacing * 1.5f))
                    throw std::runtime_error(
                        "Photon spatial atlas cannot fit the requested cell budget"
                    );

                spacing *= 1.5f;
            }

            cell_count = uint32_t(cell_areas.size());
            std::vector<float> inv_area(cell_count);
            std::vector<luisa::float4> positions(cell_count);
            double mapped_area = 0.;

            for (uint32_t i = 0; i < cell_count; ++i)
            {
                if (!(cell_areas[i] > 0.) || !std::isfinite(cell_areas[i]))
                    throw std::runtime_error("Invalid photon surface cell area");

                inv_area[i] = float(1. / cell_areas[i]);
                if (!std::isfinite(inv_area[i]))
                    throw std::runtime_error("Photon surface cell reciprocal area overflow");

                mapped_area += cell_areas[i];
                auto c = cell_centers[i];
                positions[i] = luisa::make_float4(c[0], c[1], c[2], 0.f);
                auto n = cell_normals[i];
                cell_normals[i] = scale(n, 1.f / std::sqrt(std::max(dot(n, n), 1e-20f)));
            }

            if (std::abs(mapped_area - total_area) > total_area * 1e-8)
                throw std::runtime_error("Photon surface atlas area conservation failed");

            std::fprintf(stderr,
                "Photon surface atlas: %zu triangles -> %u cells, spacing %.6g, "
                "%llu grouped / %llu subdivided triangles, %u retries, area error %.3g\n",
                triangles, cell_count, spacing,
                (unsigned long long)grouped, (unsigned long long)split, attempts,
                std::abs(mapped_area - total_area) / total_area);

            // Compact geometric neighborhood; no lighting or reference
            // values are used to choose the candidates.
            std::unordered_map<Key, std::vector<uint32_t>, KeyHash> spatial;
            spatial.reserve(cell_count);
            auto bucket = [&](V p) {
                return Key{{int32_t(std::floor(double(p[0]) / spacing)),
                    int32_t(std::floor(double(p[1]) / spacing)),
                    int32_t(std::floor(double(p[2]) / spacing)), 0, 0, 0, 0}};
            };

            for (uint32_t i = 0; i < cell_count; ++i)
                spatial[bucket(cell_centers[i])].push_back(i);

            std::vector<uint32_t> adjacency(size_t(cell_count) * neighbor_count, 0xffffffffu);
            const float support = 2.f * spacing;
            const float recovery_support = 3.f * spacing;
            const float plane_limit = .12f * spacing;
            for (uint32_t i = 0; i < cell_count; ++i)
            {
                auto k = bucket(cell_centers[i]);
                auto normal = cell_normals[i];
                std::array<std::pair<float, uint32_t>, neighbor_count> best;
                best.fill({std::numeric_limits<float>::infinity(), 0xffffffffu});
                best[0] = {0.f, i};
                if (config.reconstruct)
                for (int x = -3; x <= 3; ++x)
                for (int y = -3; y <= 3; ++y)
                for (int z = -3; z <= 3; ++z)
                {
                    Key q = k;
                    q.value[0] += x; q.value[1] += y; q.value[2] += z;
                    auto found = spatial.find(q);
                    if (found == spatial.end()) continue;
                    for (uint32_t j : found->second)
                    {
                        if (j == i || dot(normal, cell_normals[j]) < .97f) continue;
                        V d = sub(cell_centers[j], cell_centers[i]);
                        float d2 = dot(d, d);
                        if (d2 >= recovery_support * recovery_support || d2 >= best.back().first ||
                            std::abs(dot(normal, d)) > plane_limit ||
                            std::abs(dot(cell_normals[j], d)) > plane_limit) continue;
                        auto p = std::pair{d2, j};
                        for (uint32_t slot = 1; slot < neighbor_count; ++slot)
                            if (p < best[slot]) std::swap(p, best[slot]);
                    }
                }
                for (uint32_t j = 0; j < neighbor_count; ++j)
                    adjacency[size_t(i) * neighbor_count + j] = best[j].second;
            }

            // Importance sample emissive triangles by area * max RGB emission.
            // Two-sided cosine emission: total source power is 2*pi*A*Le.
            std::vector<luisa::uint2> alias(std::max(1u, light_count),
                luisa::make_uint2(0u, std::bit_cast<uint32_t>(1.f)));
            std::vector<double> probability(light_count);
            double total_weight = 0.;

            for (uint32_t i = 0; i < light_count; ++i)
            {
                uint32_t id = geometry.lights[i];
                auto e = geometry.triangles[id].emission;
                probability[i] = double(areas[id]) * std::max({e[0], e[1], e[2]});
                total_weight += probability[i];
            }

            if (light_count && (!(total_weight > 0.) || !std::isfinite(total_weight) ||
                total_weight > std::numeric_limits<float>::max() / 6.28318530718))
                throw std::runtime_error("Invalid photon emitter power");

            std::vector<uint32_t> small, large;
            for (uint32_t i = 0; i < light_count; ++i)
            {
                probability[i] *= double(light_count) / total_weight;
                (probability[i] < 1. ? small : large).push_back(i);
            }

            while (!small.empty() && !large.empty())
            {
                uint32_t a = small.back(), b = large.back();
                small.pop_back();
                large.pop_back();
                alias[a] = luisa::make_uint2(b, std::bit_cast<uint32_t>(
                    float(std::clamp(probability[a], 0., 1.))
                ));
                probability[b] -= 1. - probability[a];
                (probability[b] < 1. ? small : large).push_back(b);
            }

            for (auto i : small) alias[i] = luisa::make_uint2(i, std::bit_cast<uint32_t>(1.f));
            for (auto i : large) alias[i] = luisa::make_uint2(i, std::bit_cast<uint32_t>(1.f));

            const float emitter_power = float(total_weight * 6.28318530718);
            const float inv_paths = 1.f / float(config.paths);

            atlas = gpu.create_buffer<uint32_t>(size_t(cell_count) * 6u);
            hits = gpu.create_buffer<uint32_t>(size_t(cell_count) * 2u);
            sky_hits = gpu.create_buffer<uint32_t>(size_t(cell_count) * 2u);
            resolved = gpu.create_buffer<luisa::float4>(size_t(cell_count) * 2u);
            layout = gpu.create_buffer<uint32_t>(map.size());
            inverse_area = gpu.create_buffer<float>(inv_area.size());
            if (micro_map.empty()) micro_map.push_back(0u);
            subdivisions = gpu.create_buffer<uint32_t>(micro_map.size());
            neighbors = gpu.create_buffer<uint32_t>(adjacency.size());
            sites = gpu.create_buffer<luisa::float4>(positions.size());
            receiver_points = gpu.create_buffer<luisa::float4>(receiver_count);
            lighting_cache = gpu.create_buffer<luisa::float4>(receiver_count);
            if (config.control_variates)
            {
                receiver_base = gpu.create_buffer<luisa::float4>(receiver_count);
                control_records = gpu.create_buffer<uint32_t>(size_t(cell_count) * 2u * control_sites * control_count);
                control_mean = gpu.create_buffer<luisa::float4>(size_t(cell_count) * 2u * control_sites);
            }
            receiver_normals = gpu.create_buffer<luisa::float4>(receiver_count);
            mesh_cache = gpu.create_buffer<luisa::float4>(receiver_count);
            filtered_lighting = gpu.create_buffer<luisa::float4>(receiver_count);
            filtered_mesh = gpu.create_buffer<luisa::float4>(receiver_count);
            light_alias = gpu.create_buffer<luisa::uint2>(alias.size());
            sky_points = gpu.create_buffer<luisa::float4>(sample_points.size());
            sky_normals = gpu.create_buffer<luisa::float4>(sample_normals.size());
            receivers = gpu.create_buffer<luisa::uint2>(receiver_count);
            bytes = size_t(cell_count) * cell_bytes + size_t(metadata) + micro_map.size() * sizeof(uint32_t);

            stream << layout.copy_from(map.data()) << inverse_area.copy_from(inv_area.data())
                << subdivisions.copy_from(micro_map.data()) << neighbors.copy_from(adjacency.data())
                << sites.copy_from(positions.data()) << light_alias.copy_from(alias.data())
                << sky_points.copy_from(sample_points.data()) << sky_normals.copy_from(sample_normals.data())
                << lcompute::synchronize();

            auto &tris = scene.triangles;
            auto &lights = scene.lights;
            const uint32_t nl = light_count;

            auto cell_at = [&](UInt id, Float u, Float v) {
                UInt packed = layout->read(id);
                UInt cell = photon_cell(packed, u, v);
                if_((packed >> 26u) != 0u, [&] { cell = subdivisions->read(cell); });
                return cell;
            };

            clear = gpu.compile<1>([&] {
                UInt i = dispatch_id().x;
                atlas->write(i, 0u);
                if_(i < cell_count * 2u, [&] {
                    hits->write(i, 0u);
                    sky_hits->write(i, 0u);
                });
            });

            shoot = gpu.compile<1>([&](UInt seed, UInt depth) {
                UInt state = dispatch_id().x + 1u;
                state ^= seed;
                Float3 origin = make_float3(0.f);
                Float3 dir = make_float3(0.f, 1.f, 0.f);
                Float3 flux = make_float3(0.f);
                UInt limit = depth - 1u;

                if (nl > 0)
                {
                    UInt index = min(cast<uint32_t>(photon_random(state) * float(nl)), nl - 1u);
                    auto entry = light_alias->read(index);
                    if_(photon_random(state) >= entry.y.as<float>(), [&] { index = entry.x; });
                    UInt id = lights->read(index);
                    auto a = tris->read(id * 5u).xyz();
                    auto e1 = tris->read(id * 5u + 1u).xyz();
                    auto e2 = tris->read(id * 5u + 2u).xyz();
                    auto emission = tris->read(id * 5u + 4u).xyz();
                    Float u = sqrt(photon_random(state)), v = photon_random(state);
                    Float3 p = a + e1 * (u * (1.f - v)) + e2 * (u * v);
                    Float3 n = normalize(cross(e1, e2));
                    if_(photon_random(state) < .5f, [&] { n = -n; });
                    dir = photon_cosine(n, state);
                    Float eps = max(1e-5f, 1e-7f * max(abs(p.x), max(abs(p.y), abs(p.z))));
                    origin = p + n * eps;
                    flux = emission / max(emission.x, max(emission.y, emission.z)) *
                        (emitter_power * inv_paths);
                }

                for (auto bounce : dynamic_range(limit))
                {
                    if_(max(flux.x, max(flux.y, flux.z)) <= 0.f, [&] { break_(); });
                    auto [distance, id, u, v] = photon_trace(scene, origin, dir, 1e30f);
                    if_(id == 0xffffffffu, [&] { break_(); });

                    auto e1 = tris->read(id * 5u + 1u).xyz();
                    auto e2 = tris->read(id * 5u + 2u).xyz();
                    auto color = tris->read(id * 5u + 3u).xyz();
                    Float3 p = origin + dir * distance;
                    Float3 n = normalize(cross(e1, e2));
                    UInt side = 0u;

                    if_(dot(n, dir) > 0.f, [&] {
                        side = 1u;
                        n = -n;
                    });

                    // Final gathering supplies the last connection, so
                    // include all allowed photon hits, including first hits.
                    UInt cell = cell_at(id, u, v);
                    UInt address = (cell * 2u + side) * 3u;
                    add_flux(address, flux.x);
                    add_flux(address + 1u, flux.y);
                    add_flux(address + 2u, flux.z);
                    hits->atomic(cell * 2u + side).fetch_add(1u);

                    flux *= color;
                    Float eps = max(1e-5f, 1e-7f * max(abs(p.x), max(abs(p.y), abs(p.z))));
                    origin = p + n * eps;
                    dir = photon_cosine(n, state);
                }
            });

            // Stratified first-hit environment flux. Sample real receiving
            // surfaces with area measure and test the reverse sky connection.
            // If visible, launch the reflected continuation forward.
            sky = gpu.compile<1>([&](UInt seed, UInt depth, Float environment) {
                UInt i = dispatch_id().x;
                UInt cell = i / (2u * sky_rays);
                UInt side = (i / sky_rays) % 2u;
                UInt ray = i % sky_rays;
                UInt slot = ray % sky_samples;
                UInt index = cell * sky_samples + slot;
                auto record = sky_points->read(index);
                Float3 n = sky_normals->read(index).xyz();
                if_(side != 0u, [&] { n = -n; });
                UInt id = cast<uint32_t>(record.w);
                Float3 p = record.xyz();
                Float eps = max(1e-5f, 1e-7f * max(abs(p.x), max(abs(p.y), abs(p.z))));
                Float3 o = p + n * eps;
                UInt state = (i + 1u) ^ seed;
                UInt rotation_state = (cell * 2u + side + 1u) ^ seed;
                Float radial = (cast<float>(ray) + photon_random(state)) / float(sky_rays);
                Float azimuth = cast<float>(ray) * .61803398875f + photon_random(rotation_state);
                Float phi = 6.28318530718f * (azimuth - floor(azimuth));
                Float3 tangent = photon_tangent(n), bitangent = cross(n, tangent);
                Float3 wi = normalize(sqrt(radial) * (cos(phi) * tangent + sin(phi) * bitangent) +
                    sqrt(max(0.f, 1.f - radial)) * n);
                auto [distance, blocker, u, v] = photon_trace(scene, o, wi, 1e30f, true);
                if_(blocker == 0xffffffffu, [&] {
                    // A blocked sample is an observed zero, not missing
                    // flux. Keep the sky integral separate from sparse
                    // forward photon hits.
                    sky_hits->atomic(cell * 2u + side).fetch_add(1u);
                    Float3 flux = make_float3(environment * 3.14159265359f /
                        (inverse_area->read(cell) * float(sky_rays)));
                    flux *= tris->read(id * 5u + 3u).xyz();
                    Float3 dir = photon_cosine(n, state);
                    for (auto bounce : dynamic_range(depth - 3u))
                    {
                        if_(max(flux.x, max(flux.y, flux.z)) <= 0.f, [&] { break_(); });
                        auto [t, hit, bu, bv] = photon_trace(scene, o, dir, 1e30f);
                        if_(hit == 0xffffffffu, [&] { break_(); });
                        auto e1 = tris->read(hit * 5u + 1u).xyz();
                        auto e2 = tris->read(hit * 5u + 2u).xyz();
                        Float3 hn = normalize(cross(e1, e2));
                        UInt hs = 0u;
                        if_(dot(hn, dir) > 0.f, [&] { hn = -hn; hs = 1u; });
                        UInt hc = cell_at(hit, bu, bv);
                        UInt a = (hc * 2u + hs) * 3u;
                        add_flux(a, flux.x);
                        add_flux(a + 1u, flux.y);
                        add_flux(a + 2u, flux.z);
                        hits->atomic(hc * 2u + hs).fetch_add(1u);
                        flux *= tris->read(hit * 5u + 3u).xyz();
                        p = o + dir * t;
                        Float e = max(1e-5f, 1e-7f * max(abs(p.x), max(abs(p.y), abs(p.z))));
                        o = p + hn * e;
                        dir = photon_cosine(hn, state);
                    }
                });
            });

            // Resolve one independent photon batch, never prior-frame flux.
            // Expand spatial support only for cells with few recorded hits.
            // This is an explicitly biased reconstruction, not new transport.
            resolve = gpu.compile<1>([&](Float environment) {
                UInt i = dispatch_id().x;
                UInt cell = i / 2u, side = i % 2u;
                UInt address = i * 3u;
                Float3 flux = make_float3(atlas->read(address).as<float>(),
                    atlas->read(address + 1u).as<float>(), atlas->read(address + 2u).as<float>());
                Float area = 1.f / inverse_area->read(cell);
                Float sky_area = area;
                Float sky_sum = area * cast<float>(sky_hits->read(i));
                UInt count = hits->read(i);

                if (config.reconstruct)
                {
                    {
                        // Continuous support change rather than a hard
                        // sample-count-dependent estimator switch.
                        Float radius = support + (recovery_support - support) *
                            max(0.f, 1.f - cast<float>(count) / 16.f);
                        auto p = sites->read(cell).xyz();
                        for (auto k : dynamic_range(1u, neighbor_count))
                        {
                            UInt j = neighbors->read(cell * neighbor_count + k);
                            if_(j != 0xffffffffu, [&] {
                                UInt a = (j * 2u + side) * 3u;
                                auto delta = sites->read(j).xyz() - p;
                                Float r = sqrt(dot(delta, delta)) / radius;
                                Float t = max(0.f, 1.f - r);
                                Float w = t * t;
                                flux += w * make_float3(atlas->read(a).as<float>(),
                                    atlas->read(a + 1u).as<float>(), atlas->read(a + 2u).as<float>());
                                Float neighbor_area = 1.f / inverse_area->read(j);
                                area += w * neighbor_area;
                                if_(w > .01f, [&] { count += hits->read(j * 2u + side); });

                                // Geometry-only kernel for equal-budget sky
                                // trials. Zero visibility contributes its
                                // full area to the normalization.
                                Float sr = sqrt(dot(delta, delta)) / (1.5f * spacing);
                                Float st = max(0.f, 1.f - sr);
                                Float sw = st * st * neighbor_area;
                                sky_sum += sw * cast<float>(sky_hits->read(j * 2u + side));
                                sky_area += sw;
                            });
                        }
                    }
                }

                Float visibility = clamp(sky_sum / max(sky_area * float(sky_rays), 1e-30f), 0.f, 1.f);
                Float3 irradiance = flux / max(area, 1e-30f) + make_float3(3.14159265359f * environment * visibility);
                resolved->write(i, make_float4(irradiance, cast<float>(count)));
            });

            // Exact primary surface correspondence, cached independently of
            // the photon snapshot. Fixed subpixel positions keep it stable.
            primary = gpu.compile<2>([&](Float3 camera, Float3 forward,
                Float3 right, Float3 up, Float tan_fov) {
                auto xy = dispatch_id().xy();
                auto size = dispatch_size().xy();
                UInt pixel = xy.x + xy.y * size.x;

                for (auto sample : dynamic_range(samples))
                {
                    Float jx = .5f, jy = .5f;
                    if (samples == 4u)
                    {
                        jx = .25f + .5f * cast<float>(sample & 1u);
                        jy = .25f + .5f * cast<float>(sample >> 1u);
                    }

                    Float sx = (2.f * (cast<float>(xy.x) + jx) / cast<float>(size.x) - 1.f) *
                        cast<float>(size.x) / cast<float>(size.y);
                    Float sy = 1.f - 2.f * (cast<float>(xy.y) + jy) / cast<float>(size.y);
                    Float3 dir = normalize(forward + tan_fov * (sx * right + sy * up));
                    auto [distance, id, u, v] = photon_trace(scene, camera, dir, 1e30f);
                    UInt address = 0u;

                    if_(id != 0xffffffffu, [&] {
                        auto e1 = tris->read(id * 5u + 1u).xyz();
                        auto e2 = tris->read(id * 5u + 2u).xyz();
                        UInt side = 0u;
                        if_(dot(cross(e1, e2), dir) > 0.f, [&] { side = 1u; });
                        address = (cell_at(id, u, v) * 2u + side) * 3u;
                        // Store barycentric surface position in world space,
                        // avoiding cancellation in camera + direction * t.
                        auto a = tris->read(id * 5u).xyz();
                        Float3 p = a + e1 * u + e2 * v;
                        receiver_points->write(pixel * samples + sample, make_float4(p, distance));
                        Float3 n = normalize(cross(e1, e2));
                        if_(side != 0u, [&] { n = -n; });
                        receiver_normals->write(pixel * samples + sample, make_float4(n, 1.f));
                    });

                    receivers->write(pixel * samples + sample, make_uint2(id, address));
                }
            });

            // Photon-assisted final gather: exact secondary geometry,
            // sky escape or reflected photon flux, plus mesh-light NEE.
            // The cache and receiver trace use exactly the same secondary
            // radiance evaluator. This is a control variate, not a second
            // approximation added on top of the original integral.
            auto reflected_at = [&](UInt blocker, Float bu, Float bv, Float3 wi) {
                auto se1 = tris->read(blocker * 5u + 1u).xyz();
                auto se2 = tris->read(blocker * 5u + 2u).xyz();
                auto rho = tris->read(blocker * 5u + 3u).xyz();
                Float3 reflected = make_float3(0.f);
                UInt side = 0u;
                if_(dot(cross(se1, se2), wi) > 0.f, [&] { side = 1u; });
                UInt cell = cell_at(blocker, bu, bv);
                Float3 irradiance = make_float3(0.f);
                Float weights = 0.f;
                if (config.reconstruct)
                {
                    auto base = tris->read(blocker * 5u).xyz();
                    Float3 p = base + se1 * bu + se2 * bv -
                        luisa::make_float3(origin[0], origin[1], origin[2]);
                    for (auto k : dynamic_range(gather_neighbors))
                    {
                        UInt j = neighbors->read(cell * neighbor_count + k);
                        if_(j != 0xffffffffu, [&] {
                            auto delta = sites->read(j).xyz() - p;
                            Float r = sqrt(dot(delta, delta)) / support;
                            Float t = max(0.f, 1.f - r);
                            Float w = t * t * t * t * (1.f + 4.f * r);
                            if_(j == cell, [&] { w = max(w, .025f); });
                            irradiance += w * resolved->read(j * 2u + side).xyz();
                            weights += w;
                        });
                    }
                }
                else
                {
                    irradiance = resolved->read(cell * 2u + side).xyz();
                    weights = 1.f;
                }
                reflected = rho * irradiance *
                    (.31830988618f / max(weights, 1e-20f));

                return reflected;
            };

            // Finite randomized cosine quadrature indexed by cell side.
            // Directions agree in local coordinates at the cache site and
            // at the exact receiver, even when their normals differ slightly.
            auto control_direction = [&](Float3 n, Float3 tangent, Float3 bitangent,
                UInt key, UInt trial) {
                UInt state = (key + 1u) * 0x9e3779b9u ^ ((trial + 1u) * 0x85ebca6bu);
                UInt rotation_state = (key + 1u) * 0x7f4a7c15u;
                Float u = (cast<float>(trial) + photon_random(state)) / float(control_count);
                Float azimuth = cast<float>(trial) * .61803398875f + photon_random(rotation_state);
                Float phi = 6.28318530718f * (azimuth - floor(azimuth));
                return normalize(sqrt(u) * (tangent * cos(phi) + bitangent * sin(phi)) +
                    n * sqrt(max(0.f, 1.f - u)));
            };

            // RGBE-like 24-bit mantissa, seven-bit exponent, one sky bit.
            // Decode the SAME stored values for the mean and subtraction;
            // quantization therefore cancels in the expected residual.
            auto encode_control = [&](Float3 rgb, Bool visible) {
                Float peak = max(rgb.x, max(rgb.y, rgb.z));
                UInt packed = 0u;
                if_(peak > 1e-19f, [&] {
                    Float exponent = clamp(ceil(log2(peak)), -62.f, 63.f);
                    Float3 q = clamp(rgb * (255.f / exp2(exponent)), make_float3(0.f), make_float3(255.f));
                    UInt r = cast<uint32_t>(min(q.x + .5f, 255.f));
                    UInt g = cast<uint32_t>(min(q.y + .5f, 255.f));
                    UInt b = cast<uint32_t>(min(q.z + .5f, 255.f));
                    packed = r | (g << 8u) | (b << 16u) |
                        (cast<uint32_t>(exponent + 63.f) << 24u);
                });
                if_(visible, [&] { packed = packed | 0x80000000u; });
                return packed;
            };

            auto decode_control = [&](UInt packed) {
                UInt e = (packed >> 24u) & 127u;
                Float3 rgb = make_float3(0.f);
                if_(e != 0u, [&] {
                    rgb = make_float3(cast<float>(packed & 255u),
                        cast<float>((packed >> 8u) & 255u),
                        cast<float>((packed >> 16u) & 255u)) *
                        (exp2(cast<float>(e) - 63.f) / 255.f);
                });
                return make_float4(rgb, cast<float>(packed >> 31u));
            };

            if (config.control_variates)
            {
                // A fixed snapshot, constructed only after photon resolve.
                // Each sample uses an actual area-reservoir point, not the
                // potentially off-surface cell centroid.
                control_trace = gpu.compile<1>([&] {
                    UInt i = dispatch_id().x;
                    UInt key = i / control_count;
                    UInt trial = i % control_count;
                    UInt side_key = key / control_sites;
                    UInt site = (side_key / 2u) * sky_samples + key % control_sites;
                    Float3 p = sky_points->read(site).xyz();
                    Float3 n = sky_normals->read(site).xyz();
                    if_((side_key & 1u) != 0u, [&] { n = -n; });
                    Float3 tangent = photon_tangent(n), bitangent = cross(n, tangent);
                    Float3 wi = control_direction(n, tangent, bitangent, key, trial);
                    Float eps = max(1e-5f, 1e-7f * max(abs(p.x), max(abs(p.y), abs(p.z))));
                    auto [distance, id, u, v] = photon_trace(scene, p + n * eps, wi, 1e30f);
                    Float3 reflected = make_float3(0.f);
                    if_(id != 0xffffffffu, [&] { reflected = reflected_at(id, u, v, wi); });
                    control_records->write(i, encode_control(reflected, id == 0xffffffffu));
                });

                control_reduce = gpu.compile<1>([&] {
                    UInt key = dispatch_id().x;
                    Float4 mean = make_float4(0.f);
                    for (auto k : dynamic_range(control_count))
                        mean += decode_control(control_records->read(key * control_count + k));
                    control_mean->write(key, mean / float(control_count));
                });
            }

            gather = gpu.compile<2>([&](UInt depth) {
                auto xy = dispatch_id().xy();
                auto size = dispatch_size().xy();
                UInt pixel = xy.x + xy.y * size.x;
                for (auto sample : dynamic_range(samples))
                {
                    UInt index = pixel * samples + sample;
                    auto receiver = receivers->read(index);
                    UInt id = receiver.x;
                    Float3 indirect = make_float3(0.f);
                    Float3 mesh_hit = make_float3(0.f), mesh_nee = make_float3(0.f);
                    Float sky_visibility = 0.f;
                    Float4 baseline = make_float4(0.f);

                    if_(id != 0xffffffffu, [&] {
                        Float3 n = receiver_normals->read(index).xyz();
                        Float3 point = receiver_points->read(index).xyz();
                        Float eps = max(1e-5f, 1e-7f * max(abs(point.x), max(abs(point.y), abs(point.z))));
                        Float3 o = point + n * eps;
                        Float3 tangent = photon_tangent(n), bitangent = cross(n, tangent);
                        Float rotation = 0.f;
                        if (!config.control_variates)
                        {
                            UInt rotation_state = (index + 1u) * 0x9e3779b9u ^ 0x85ebca6bu;
                            rotation = photon_random(rotation_state);
                        }

                        // Each control integral now belongs to one fixed
                        // point. Choose the closest compatible points, not
                        // the centroid of an unrelated surface group.
                        UInt key0 = (receiver.y / 3u) * control_sites;
                        UInt key1 = key0;
                        Float d0 = 1e30f, d1 = 1e30f;
                        Float alpha0 = 0.f, alpha1 = 0.f;
                        Float mixture = 1.f;
                        if (config.control_variates)
                        {
                            if_(depth > 1u, [&] {
                                UInt cell = receiver.y / 6u;
                                UInt side = (receiver.y % 6u) / 3u;
                                for (auto k : dynamic_range(gather_neighbors))
                                {
                                    UInt j = neighbors->read(cell * neighbor_count + k);
                                    if_(j != 0xffffffffu, [&] {
                                        for (auto slot : dynamic_range(control_sites))
                                        {
                                            UInt site = j * sky_samples + slot;
                                            Float3 q = sky_points->read(site).xyz();
                                            Float3 sn = sky_normals->read(site).xyz();
                                            if_(side != 0u, [&] { sn = -sn; });
                                            Float3 delta = q - point;
                                            Float normal_match = dot(n, sn);
                                            Float distance2 = dot(delta, delta);
                                            Float plane = abs(dot(n, delta));
                                            if_((normal_match > .98f) &
                                                (plane < .05f * spacing) &
                                                (abs(dot(sn, delta)) < .05f * spacing) &
                                                (distance2 < support * support), [&] {
                                                Float metric = distance2 + 16.f * plane * plane;
                                                Float confidence = clamp(1.f - sqrt(distance2) /
                                                    max(.75f * spacing, 1e-8f), 0.f, 1.f) *
                                                    clamp((normal_match - .98f) * 50.f, 0.f, 1.f);
                                                UInt key = (j * 2u + side) * control_sites + slot;
                                                if_(metric < d0, [&] {
                                                    d1 = d0; key1 = key0; alpha1 = alpha0;
                                                    d0 = metric; key0 = key; alpha0 = confidence;
                                                }).else_([&] {
                                                    if_(metric < d1, [&] {
                                                        d1 = metric; key1 = key; alpha1 = confidence;
                                                    });
                                                });
                                            });
                                        }
                                    });
                                }
                                if_(d0 < 1e29f, [&] {
                                    if_(d1 < 1e29f, [&] {
                                        Float floor_d = max(1e-12f, .0025f * spacing * spacing);
                                        mixture = (d1 + floor_d) /
                                            max(d0 + d1 + 2.f * floor_d, 1e-20f);
                                    });
                                    baseline = mixture * alpha0 * control_mean->read(key0);
                                    if_(d1 < 1e29f, [&] {
                                        baseline += (1.f - mixture) * alpha1 * control_mean->read(key1);
                                    });
                                });
                            });
                        }

                        for (auto count : dynamic_range(config.gather_samples))
                        {
                            UInt state = (index + 1u) ^ ((count + 1u) * 0x9e3779b9u) ^ 0x7f4a7c15u;

                            // Randomized stratification avoids projecting
                            // identical directional shadows onto every wall.
                            if_(depth > 1u, [&] {
                                Float3 wi = make_float3(0.f);
                                if (config.control_variates)
                                {
                                    if_(d0 < 1e29f, [&] {
                                        UInt key = key0;
                                        Float alpha = alpha0;
                                        if_(photon_random(state) >= mixture, [&] {
                                            key = key1; alpha = alpha1;
                                        });
                                        UInt trial = min(cast<uint32_t>(photon_random(state) * float(control_count)),
                                            control_count - 1u);
                                        auto cached = decode_control(control_records->read(key * control_count + trial));
                                        indirect -= alpha * cached.xyz();
                                        sky_visibility -= alpha * cached.w;
                                        wi = control_direction(n, tangent, bitangent, key, trial);
                                    }).else_([&] {
                                        // Thin or disconnected geometry has
                                        // no reliable control: use the true
                                        // cosine distribution, not a bad cache.
                                        wi = photon_cosine(n, state);
                                    });
                                }
                                else
                                {
                                    Float u = (cast<float>(count) + photon_random(state)) /
                                        float(config.gather_samples);
                                    Float azimuth = cast<float>(count) * .61803398875f + rotation;
                                    Float v = azimuth - floor(azimuth);
                                    Float r = sqrt(u), phi = 6.28318530718f * v;
                                    wi = normalize(tangent * (r * cos(phi)) + bitangent * (r * sin(phi)) +
                                        n * sqrt(max(0.f, 1.f - u)));
                                }
                                auto [distance, blocker, bu, bv] = photon_trace(scene, o, wi, 1e30f);
                                if_(blocker == 0xffffffffu, [&] {
                                    sky_visibility += 1.f;
                                }).else_([&] {
                                    auto se1 = tris->read(blocker * 5u + 1u).xyz();
                                    auto se2 = tris->read(blocker * 5u + 2u).xyz();
                                    // Balance direct emitter hits with the independent
                                    // power-weighted light sample. No double counting.
                                    if (nl > 0)
                                    {
                                        auto le = tris->read(blocker * 5u + 4u).xyz();
                                        Float intensity = max(le.x, max(le.y, le.z));
                                        if_(intensity > 0.f, [&] {
                                            auto base = tris->read(blocker * 5u).xyz();
                                            auto delta = base + se1 * bu + se2 * bv - point;
                                            Float cos_l = max(abs(dot(normalize(cross(se1, se2)), wi)), 1e-12f);
                                            Float pl = intensity * dot(delta, delta) /
                                                max(float(total_weight) * cos_l, 1e-30f);
                                            Float pb = max(dot(n, wi), 0.f) * .31830988618f;
                                            Float a = pb * float(config.gather_samples);
                                            Float b = pl * float(config.light_samples);
                                            // Scale before squaring to avoid overflow.
                                            Float scale = max(max(a, b), 1e-20f);
                                            a /= scale; b /= scale;
                                            mesh_hit += le * (a * a / max(a * a + b * b, 1e-30f));
                                        });
                                    }
                                    indirect += reflected_at(blocker, bu, bv, wi);
                                });
                            });

                        }
                        indirect /= float(config.gather_samples);
                        sky_visibility /= float(config.gather_samples);
                        mesh_hit /= float(config.gather_samples);

                        // Independent light samples, not one shadow
                        // ray for every hemisphere sample.
                        for (auto count : dynamic_range(config.light_samples))
                        {
                            UInt state = (index + 1u) ^ ((count + 1u) * 0x85ebca6bu) ^ 0x96a3b117u;
                            if (nl > 0)
                            {
                                UInt li = min(cast<uint32_t>(photon_random(state) * float(nl)), nl - 1u);
                                auto entry = light_alias->read(li);
                                if_(photon_random(state) >= entry.y.as<float>(), [&] { li = entry.x; });
                                UInt lid = lights->read(li);
                                auto a = tris->read(lid * 5u).xyz();
                                auto le1 = tris->read(lid * 5u + 1u).xyz();
                                auto le2 = tris->read(lid * 5u + 2u).xyz();
                                auto emission = tris->read(lid * 5u + 4u).xyz();
                                Float u = sqrt(photon_random(state)), v = photon_random(state);
                                Float3 lp = a + le1 * (u * (1.f - v)) + le2 * (u * v);
                                Float3 delta = lp - point;
                                Float d2 = dot(delta, delta);
                                Float3 wi = delta / sqrt(max(d2, 1e-24f));
                                Float cs = max(dot(n, wi), 0.f);
                                Float cl = abs(dot(normalize(cross(le1, le2)), wi));

                                if_((lid != id) & (cs > 0.f) & (cl > 1e-8f) & (d2 > 4.f * eps * eps), [&] {
                                    Float3 shadow = lp - o;
                                    Float distance = length(shadow);
                                    auto [st, blocker, bu, bv] = photon_trace(scene, o,
                                        shadow / max(distance, 1e-12f), max(distance - eps, 0.f), true);
                                    if_(blocker == 0xffffffffu, [&] {
                                        // p(light) = A * max(Le) / sum(A * max(Le)).
                                        // Area cancels; cache irradiance / pi.
                                        Float intensity = max(emission.x, max(emission.y, emission.z));
                                        Float mis = 1.f;
                                        if_(depth > 1u, [&] {
                                            Float pl = intensity * d2 / max(float(total_weight) * cl, 1e-30f);
                                            Float pb = cs * .31830988618f;
                                            Float a = pl * float(config.light_samples);
                                            Float b = pb * float(config.gather_samples);
                                            Float scale = max(max(a, b), 1e-20f);
                                            a /= scale; b /= scale;
                                            mis = a * a / max(a * a + b * b, 1e-30f);
                                        });
                                        mesh_nee += emission / max(intensity, 1e-30f) *
                                            (float(total_weight) * .31830988618f * cs * cl * mis / d2);
                                    });
                                });
                            }
                        }
                        mesh_nee /= float(config.light_samples);
                    });
                    lighting_cache->write(index, make_float4(indirect, sky_visibility));
                    if (config.control_variates) receiver_base->write(index, baseline);
                    mesh_cache->write(index, make_float4(mesh_hit + mesh_nee, 1.f));
                }
            });

            // Filter signed local residuals rather than the cached mean.
            // No clamping before the residual is added back in final shading.
            // Without the control variate, filter the original estimates.
            auto filter = [&](UInt2 xy, UInt2 size, UInt sample, Float tan_fov,
                Float3 camera, bool horizontal) {
                UInt index = (xy.x + xy.y * size.x) * samples + sample;
                auto receiver = receivers->read(index);
                auto &source = horizontal ? lighting_cache : filtered_lighting;
                auto &source_mesh = horizontal ? mesh_cache : filtered_mesh;
                Float4 center = source->read(index);
                Float3 center_mesh = source_mesh->read(index).xyz();
                Float3 indirect = center.xyz(), mesh = center_mesh;
                Float visibility = center.w;

                if_(receiver.x != 0xffffffffu, [&] {
                    auto point = receiver_points->read(index);
                    Float3 p = point.xyz();
                    auto n = receiver_normals->read(index).xyz();
                    Float pixel_world = max(1e-5f, 2.f * tan_fov * point.w /
                        cast<float>(size.y));
                    Float facing = max(.2f, abs(dot(n, camera - p)) / max(point.w, 1e-5f));
                    Float radius = float(config.filter_radius);
                    Float reach = min(spacing * .25f,
                        pixel_world * (radius + 1.f) / facing);
                    Float plane = max(1e-5f, min(spacing * .005f, pixel_world * .15f));
                    Float sky_weight = 1.f, mesh_weight = 1.f, indirect_weight = 1.f;

                    // Separable bounded footprint. Geometry, not brightness,
                    // decides whether a visibility observation is reusable.
                    for (auto k : dynamic_range(2u * config.filter_radius + 1u))
                    {
                        Int offset = cast<int>(k) - int(config.filter_radius);
                        if_(offset != 0, [&] {
                            Int x = cast<int>(xy.x), y = cast<int>(xy.y);
                            if (horizontal) x += offset;
                            else y += offset;

                            if_((x >= 0) & (y >= 0) &
                                (x < cast<int>(size.x)) & (y < cast<int>(size.y)), [&] {
                                UInt j = (cast<uint32_t>(x) + cast<uint32_t>(y) * size.x) * samples + sample;
                                auto other = receivers->read(j);
                                if_(other.x != 0xffffffffu, [&] {
                                    auto q = receiver_points->read(j);
                                    auto delta = q.xyz() - p;
                                    Float d2 = dot(delta, delta);
                                    if_((d2 < reach * reach) & (abs(dot(n, delta)) < plane), [&] {
                                        auto on = receiver_normals->read(j).xyz();
                                        if_((dot(n, on) > .995f) &
                                            (abs(dot(on, delta)) < plane), [&] {
                                            Float t = abs(cast<float>(offset)) / (radius + 1.f);
                                            Float w = (1.f - t * t) * (1.f - d2 / (reach * reach));
                                            auto v = source->read(j);
                                            visibility += w * v.w;
                                            sky_weight += w;
                                            mesh += w * source_mesh->read(j).xyz();
                                            mesh_weight += w;

                                            // Reflected photon lighting uses a
                                            // narrower footprint than direct visibility.
                                            Float wi = w * max(0.f, 1.f - abs(cast<float>(offset)) / 2.f);
                                            indirect += wi * v.xyz();
                                            indirect_weight += wi;
                                        });
                                    });
                                });
                            });
                        });
                    }

                    indirect /= indirect_weight;
                    mesh /= mesh_weight;
                    visibility /= sky_weight;
                });

                return std::pair{make_float4(indirect, visibility), mesh};
            };

            filter_horizontal = gpu.compile<2>([&](Float tan_fov, Float3 camera) {
                auto xy = dispatch_id().xy();
                auto size = dispatch_size().xy();
                UInt pixel = xy.x + xy.y * size.x;
                for (auto sample : dynamic_range(samples))
                {
                    auto [incident, mesh] = filter(xy, size, sample, tan_fov, camera, true);
                    UInt index = pixel * samples + sample;
                    filtered_lighting->write(index, incident);
                    filtered_mesh->write(index, make_float4(mesh, 1.f));
                }
            });

            // Preserve exact primary geometry, albedo and visible emission.
            // Only incident light is spatially reconstructed.
            shade = gpu.compile<2>([&](ImageFloat output, Float environment,
                Float tan_fov, Float3 camera) {
                auto xy = dispatch_id().xy();
                auto size = dispatch_size().xy();
                UInt pixel = xy.x + xy.y * size.x;
                Float3 radiance = make_float3(0.f);

                for (auto sample : dynamic_range(samples))
                {
                    UInt index = pixel * samples + sample;
                    auto receiver = receivers->read(index);
                    UInt id = receiver.x;
                    Float3 value = make_float3(environment);

                    if_(id != 0xffffffffu, [&] {
                        Float4 incident = lighting_cache->read(index);
                        Float3 mesh = mesh_cache->read(index).xyz();

                        if (config.spatial_filter)
                        {
                            auto [filtered, direct] = filter(xy, size, sample, tan_fov, camera, false);
                            incident = filtered;
                            mesh = direct;
                        }

                        auto color = tris->read(id * 5u + 3u).xyz();
                        auto emission = tris->read(id * 5u + 4u).xyz();
                        if (config.control_variates) incident += receiver_base->read(index);
                        value = emission + color * (max(incident.xyz(), make_float3(0.f)) + mesh +
                            environment * clamp(incident.w, 0.f, 1.f));
                    });

                    radiance += value;
                }

                output.write(xy, make_float4(radiance / float(samples), 1.f));
            });

            std::fprintf(stderr, "Photon flux: %u cells, %zu triangles, %.2f MiB total (%.2f MiB receivers), %u mesh paths, %u sky trials/side\n",
                cell_count, triangles, bytes / 1048576., receiver_bytes / 1048576., config.paths, sky_rays);
        }

        const char *name() const override
        {
            return "Photon mapper";
        }

        const char *status() const override
        {
            return info;
        }

        bool needs_update(const Frame &frame) const override
        {
            return config.live || !image_valid || !primary_valid ||
                transport_revision != frame.transport_revision || primary_revision != frame.revision;
        }

        bool render(lcompute::Stream &stream, const Frame &frame,
            lcompute::Image<float> &output) override
        {
            const bool transport_changed = config.live || !image_valid || transport_revision != frame.transport_revision;
            const bool camera_changed = !primary_valid || primary_revision != frame.revision;

            // Fixed independent snapshot: clear, trace, resolve, publish.
            // No batch counters, temporal blending or progressive convergence.
            if (transport_changed)
            {
                stream << clear().dispatch(cell_count * 6u);
                paths = 0;
                if (light_count && frame.max_depth > 1u)
                {
                    stream << shoot(frame.seed, frame.max_depth).dispatch(config.paths);
                    paths += config.paths;
                }
                if (frame.environment > 0.f && frame.max_depth > 2u)
                {
                    uint32_t count = cell_count * 2u * config.sky_sites * config.sky_directions;
                    stream << sky(frame.seed ^ 0x85ebca6bu, frame.max_depth, frame.environment).dispatch(count);
                    paths += count;
                }
                stream << resolve(frame.environment).dispatch(cell_count * 2u);
                if (config.control_variates && frame.max_depth > 1u)
                {
                    uint32_t keys = cell_count * 2u * std::min(config.control_sites, config.sky_sites);
                    stream << control_trace().dispatch(keys * config.control_samples);
                    stream << control_reduce().dispatch(keys);
                }
                transport_revision = frame.transport_revision;
            }

            if (camera_changed)
            {
                stream << primary(frame.position, frame.forward, frame.right, frame.up,
                    frame.tan_half_fov).dispatch(output.size());
                primary_valid = true;
                primary_revision = frame.revision;
            }

            if (camera_changed || transport_changed || !image_valid)
            {
                stream << gather(frame.max_depth).dispatch(output.size());
                if (config.spatial_filter)
                    stream << filter_horizontal(frame.tan_half_fov, frame.position).dispatch(output.size());
                stream << shade(output, frame.environment, frame.tan_half_fov, frame.position).dispatch(output.size());
                image_valid = true;
            }

            std::snprintf(info, sizeof(info), "%llu source samples | gather %u + %u light spp | CV %ux%u | %u cells | %.2f MiB | no history%s",
                (unsigned long long)paths, config.gather_samples, config.light_samples,
                config.control_variates ? std::min(config.control_sites, config.sky_sites) : 0u,
                config.control_variates ? config.control_samples : 0u, cell_count, bytes / 1048576., config.live ? " | live rebuild" : (transport_changed ? " | rebuilt" : (camera_changed ? " | camera update" : " | cached")));

            return true;
        }
    };

    static std::vector<std::unique_ptr<Experiment>> make_experiments(
        lcompute::Device &gpu, lcompute::Stream &stream, const GpuScene &scene,
        const Geometry &geometry, luisa::uint2 resolution, PhotonConfig config)
    {
        std::vector<std::unique_ptr<Experiment>> experiments;
        experiments.push_back(std::make_unique<PhotonMapper>(gpu, stream, scene, geometry, resolution, config));
        return experiments;
    }
}
