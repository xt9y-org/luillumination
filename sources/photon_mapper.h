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
        Float3 inverse = make_float3(0.f);
        for (uint32_t a = 0; a < 3u; ++a)
            if_(abs(direction[a]) >= 1e-20f, [&] { inverse[a] = 1.f / direction[a]; });

        loop([&] {
            if_(node >= nn, [&] { break_(); });

            auto meta = nodes->read(node);
            auto lo = boxes->read(node * 2u).xyz();
            auto hi = boxes->read(node * 2u + 1u).xyz();

            Float near_t = 0.f;
            Float end_t = best;
            Bool valid = true;

            for (uint32_t a = 0; a < 3; ++a)
            {
                if_(abs(direction[a]) < 1e-20f, [&] {
                    valid = valid & (origin[a] >= lo[a]) & (origin[a] <= hi[a]);
                }).else_([&] {
                    Float a0 = (lo[a] - origin[a]) * inverse[a];
                    Float a1 = (hi[a] - origin[a]) * inverse[a];

                    near_t = max(near_t, min(a0, a1));
                    end_t = min(end_t, max(a0, a1));
                });
            }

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
        bool live = false;
        bool spatial_filter = true;
    };

    class PhotonMapper final : public Experiment
    {
    private:
        PhotonConfig config;
        lcompute::Buffer<uint32_t> atlas, layout, hits;
        lcompute::Buffer<luisa::float4> resolved;
        lcompute::Buffer<float> inverse_area;
        lcompute::Buffer<uint32_t> subdivisions, neighbors;
        lcompute::Buffer<luisa::float4> sites, receiver_points, lighting_cache, sky_points, sky_normals;
        lcompute::Buffer<luisa::uint2> light_alias, receivers;
        lcompute::Shader1D<> clear, resolve;
        lcompute::Shader1D<uint32_t, uint32_t> shoot;
        lcompute::Shader1D<uint32_t, uint32_t, float> sky;
        lcompute::Shader2D<luisa::float3, luisa::float3, luisa::float3,
            luisa::float3, float> primary;
        lcompute::Shader2D<uint32_t, float> gather;
        lcompute::Shader2D<lcompute::Image<float>, float, luisa::float3> shade;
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
            const size_t receiver_count = size_t(resolution.x) * resolution.y * samples;
            receiver_bytes = receiver_count * (sizeof(luisa::uint2) + 2u * sizeof(luisa::float4));

            const size_t triangles = geometry.triangles.size();
            triangle_count = triangles;
            constexpr uint64_t mib = 1024u * 1024u;
            const uint64_t metadata = triangles * sizeof(uint32_t) +
                std::max<size_t>(1, light_count) * sizeof(luisa::uint2) + receiver_bytes;

            // Raw flux, hit counts, resolved irradiance for both sides,
            // inverse area, geometric neighbors, and area-stratified sky sites.
            constexpr uint32_t neighbor_count = 32u;
            constexpr uint32_t gather_neighbors = 4u;
            const uint64_t cell_bytes = 28u + 8u + 32u + 16u + neighbor_count * 4u +
                uint64_t(sky_samples) * 2u * sizeof(luisa::float4);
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
            resolved = gpu.create_buffer<luisa::float4>(size_t(cell_count) * 2u);
            layout = gpu.create_buffer<uint32_t>(map.size());
            inverse_area = gpu.create_buffer<float>(inv_area.size());
            if (micro_map.empty()) micro_map.push_back(0u);
            subdivisions = gpu.create_buffer<uint32_t>(micro_map.size());
            neighbors = gpu.create_buffer<uint32_t>(adjacency.size());
            sites = gpu.create_buffer<luisa::float4>(positions.size());
            receiver_points = gpu.create_buffer<luisa::float4>(receiver_count);
            lighting_cache = gpu.create_buffer<luisa::float4>(receiver_count);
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
                if_(i < cell_count * 2u, [&] { hits->write(i, 0u); });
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
                UInt cell = i / (2u * sky_samples);
                UInt side = (i / sky_samples) % 2u;
                UInt slot = i % sky_samples;
                UInt index = cell * sky_samples + slot;
                auto record = sky_points->read(index);
                Float3 n = sky_normals->read(index).xyz();
                if_(side != 0u, [&] { n = -n; });
                UInt id = cast<uint32_t>(record.w);
                Float3 p = record.xyz();
                Float eps = max(1e-5f, 1e-7f * max(abs(p.x), max(abs(p.y), abs(p.z))));
                Float3 o = p + n * eps;
                UInt state = (i + 1u) ^ seed;
                Float3 wi = photon_cosine(n, state);
                auto [distance, blocker, u, v] = photon_trace(scene, o, wi, 1e30f, true);
                if_(blocker == 0xffffffffu, [&] {
                    Float3 flux = make_float3(environment * 3.14159265359f /
                        (inverse_area->read(cell) * float(sky_samples)));
                    UInt address = (cell * 2u + side) * 3u;
                    add_flux(address, flux.x);
                    add_flux(address + 1u, flux.y);
                    add_flux(address + 2u, flux.z);
                    hits->atomic(cell * 2u + side).fetch_add(1u);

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
            resolve = gpu.compile<1>([&] {
                UInt i = dispatch_id().x;
                UInt cell = i / 2u, side = i % 2u;
                UInt address = i * 3u;
                Float3 flux = make_float3(atlas->read(address).as<float>(),
                    atlas->read(address + 1u).as<float>(), atlas->read(address + 2u).as<float>());
                Float area = 1.f / inverse_area->read(cell);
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
                                area += w / inverse_area->read(j);
                                if_(w > .01f, [&] { count += hits->read(j * 2u + side); });
                            });
                        }
                    }
                }

                resolved->write(i, make_float4(flux / max(area, 1e-30f), cast<float>(count)));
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
                        receiver_points->write(pixel * samples + sample, make_float4(p, 0.f));
                    });

                    receivers->write(pixel * samples + sample, make_uint2(id, address));
                }
            });

            // Photon-assisted final gather: exact secondary geometry,
            // sky escape or reflected photon flux, plus mesh-light NEE.
            gather = gpu.compile<2>([&](UInt depth, Float environment) {
                auto xy = dispatch_id().xy();
                auto size = dispatch_size().xy();
                UInt pixel = xy.x + xy.y * size.x;
                for (auto sample : dynamic_range(samples))
                {
                    UInt index = pixel * samples + sample;
                    auto receiver = receivers->read(index);
                    UInt id = receiver.x;
                    Float3 value = make_float3(0.f);

                    if_(id != 0xffffffffu, [&] {
                        auto e1 = tris->read(id * 5u + 1u).xyz();
                        auto e2 = tris->read(id * 5u + 2u).xyz();
                        Float3 n = normalize(cross(e1, e2));
                        if_(receiver.y % 6u == 3u, [&] { n = -n; });
                        Float3 point = receiver_points->read(index).xyz();
                        Float eps = max(1e-5f, 1e-7f * max(abs(point.x), max(abs(point.y), abs(point.z))));
                        Float3 o = point + n * eps;
                        UInt rotation_state = (index + 1u) * 0x9e3779b9u ^ 0x85ebca6bu;
                        Float rotation = photon_random(rotation_state);
                        for (auto count : dynamic_range(config.gather_samples))
                        {
                            UInt state = (index + 1u) ^ ((count + 1u) * 0x9e3779b9u) ^ 0x7f4a7c15u;

                            // Randomized stratification avoids projecting
                            // identical directional shadows onto every wall.
                            if_(depth > 1u, [&] {
                                Float u = (cast<float>(count) + photon_random(state)) /
                                    float(config.gather_samples);
                                Float azimuth = cast<float>(count) * .61803398875f + rotation;
                                Float v = azimuth - floor(azimuth);
                                Float r = sqrt(u), phi = 6.28318530718f * v;
                                Float3 t = photon_tangent(n), b = cross(n, t);
                                Float3 wi = normalize(t * (r * cos(phi)) + b * (r * sin(phi)) +
                                    n * sqrt(max(0.f, 1.f - u)));
                                auto [distance, blocker, bu, bv] = photon_trace(scene, o, wi, 1e30f);
                                if_(blocker == 0xffffffffu, [&] {
                                    value += make_float3(environment);
                                }).else_([&] {
                                    auto se1 = tris->read(blocker * 5u + 1u).xyz();
                                    auto se2 = tris->read(blocker * 5u + 2u).xyz();
                                    auto rho = tris->read(blocker * 5u + 3u).xyz();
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
                                            value += le * (a * a / max(a * a + b * b, 1e-30f));
                                        });
                                    }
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
                                    value += rho * irradiance *
                                        (.31830988618f / max(weights, 1e-20f));
                                });
                            });

                        }
                        value /= float(config.gather_samples);

                        // Independent light samples, not one shadow
                        // ray for every hemisphere sample.
                        Float3 mesh_value = make_float3(0.f);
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
                                        mesh_value += emission / max(intensity, 1e-30f) *
                                            (float(total_weight) * .31830988618f * cs * cl * mis / d2);
                                    });
                                });
                            }
                        }
                        value += mesh_value / float(config.light_samples);
                    });
                    lighting_cache->write(index, make_float4(value, 0.f));
                }
            });

            // No ray queries, photon gathering or reference reads in shading.
            shade = gpu.compile<2>([&](ImageFloat output, Float environment, Float3 camera) {
                auto xy = dispatch_id().xy();
                auto size = dispatch_size().xy();
                UInt pixel = xy.x + xy.y * size.x;
                Float3 radiance = make_float3(0.f);

                for (auto sample : dynamic_range(samples))
                {
                    auto receiver = receivers->read(pixel * samples + sample);
                    UInt id = receiver.x;
                    Float3 value = make_float3(environment);

                    if_(id != 0xffffffffu, [&] {
                        auto color = tris->read(id * 5u + 3u).xyz();
                        auto emission = tris->read(id * 5u + 4u).xyz();
                        UInt index = pixel * samples + sample;
                        Float3 lighting = lighting_cache->read(index).xyz();
                        if (config.spatial_filter)
                        {
                            auto e1 = tris->read(id * 5u + 1u).xyz();
                            auto e2 = tris->read(id * 5u + 2u).xyz();
                            Float3 n = normalize(cross(e1, e2));
                            if_(receiver.y % 6u == 3u, [&] { n = -n; });
                            auto p = receiver_points->read(index).xyz();
                            Float limit = min(spacing * .0625f, max(1e-5f, .0125f * length(p - camera)));
                            Float3 sum = lighting;
                            Float weight = 1.f;
                            // Same-frame only: pool nearby incident lighting,
                            // not reflected color. Do not mix across creases
                            // or depth discontinuities.
                            for (auto k : dynamic_range(9u))
                            {
                                if_(k != 4u, [&] {
                                    Int dx = cast<int>(k % 3u) - 1;
                                    Int dy = cast<int>(k / 3u) - 1;
                                    Int x = cast<int>(xy.x) + dx;
                                    Int y = cast<int>(xy.y) + dy;
                                    if_((x >= 0) & (y >= 0) &
                                        (x < cast<int>(size.x)) & (y < cast<int>(size.y)), [&] {
                                        UInt j = (cast<uint32_t>(x) + cast<uint32_t>(y) * size.x) * samples + sample;
                                        auto other = receivers->read(j);
                                        if_(other.x != 0xffffffffu, [&] {
                                            auto d = receiver_points->read(j).xyz() - p;
                                            Float d2 = dot(d, d);
                                            if_((d2 < limit * limit) &
                                                (abs(dot(n, d)) < max(1e-5f, .025f * limit)), [&] {
                                                Float3 on = n;
                                                if_(other.x != id, [&] {
                                                    auto a = tris->read(other.x * 5u + 1u).xyz();
                                                    auto b = tris->read(other.x * 5u + 2u).xyz();
                                                    on = normalize(cross(a, b));
                                                    if_(other.y % 6u == 3u, [&] { on = -on; });
                                                }).else_([&] {
                                                    if_(other.y % 6u != receiver.y % 6u, [&] { on = -n; });
                                                });
                                                if_(dot(n, on) > .995f, [&] {
                                                    Float3 v = lighting_cache->read(j).xyz();
                                                    Float l0 = dot(lighting, make_float3(.2126f, .7152f, .0722f));
                                                    Float l1 = dot(v, make_float3(.2126f, .7152f, .0722f));
                                                    Float difference = abs(l0 - l1) / max(.025f, max(l0, l1));
                                                    Float spatial = max(0.f, 1.f - d2 / (limit * limit));
                                                    Float w = spatial / (1.f + 8.f * difference * difference);
                                                    sum += w * v;
                                                    weight += w;
                                                });
                                            });
                                        });
                                    });
                                });
                            }
                            lighting = sum / weight;
                        }
                        value = emission + color * lighting;
                    });

                    radiance += value;
                }

                output.write(xy, make_float4(radiance / float(samples), 1.f));
            });

            std::fprintf(stderr, "Photon flux: %u cells, %zu triangles, %.2f MiB total (%.2f MiB receivers), %u mesh paths, %u sky sites/side\n",
                cell_count, triangles, bytes / 1048576., receiver_bytes / 1048576., config.paths, config.sky_sites);
        }

        const char *name() const override
        {
            return "Photon mapper";
        }

        const char *status() const override
        {
            return info;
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
                    uint32_t count = cell_count * 2u * config.sky_sites;
                    stream << sky(frame.seed ^ 0x85ebca6bu, frame.max_depth, frame.environment).dispatch(count);
                    paths += count;
                }
                stream << resolve().dispatch(cell_count * 2u);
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
                stream << gather(frame.max_depth, frame.environment).dispatch(output.size());
                stream << shade(output, frame.environment, frame.position).dispatch(output.size());
                image_valid = true;
            }

            std::snprintf(info, sizeof(info), "%llu source samples | gather %u + %u light spp | %u cells | %.2f MiB | no history%s",
                (unsigned long long)paths, config.gather_samples, config.light_samples, cell_count,
                bytes / 1048576., config.live ? " | live rebuild" : (transport_changed ? " | rebuilt" : ""));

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
