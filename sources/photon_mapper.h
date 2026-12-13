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
                    Float a0 = (lo[a] - origin[a]) / direction[a];
                    Float a1 = (hi[a] - origin[a]) / direction[a];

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
        uint32_t direct_samples = 16;
        uint32_t direct_stride = 2;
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
        lcompute::Buffer<luisa::float4> sites, receiver_points, lighting_cache;
        lcompute::Buffer<luisa::uint2> light_alias, receivers;
        lcompute::Shader1D<> clear, resolve;
        lcompute::Shader1D<uint32_t, uint32_t, uint32_t, float> shoot;
        lcompute::Shader2D<luisa::float3, luisa::float3, luisa::float3,
            luisa::float3, float> primary;
        lcompute::Shader2D<uint32_t, uint32_t, float, luisa::float3> gather;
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
            const size_t receiver_count = size_t(resolution.x) * resolution.y * samples;
            receiver_bytes = receiver_count * (sizeof(luisa::uint2) + 2u * sizeof(luisa::float4));

            const size_t triangles = geometry.triangles.size();
            triangle_count = triangles;
            constexpr uint64_t mib = 1024u * 1024u;
            const uint64_t metadata = triangles * sizeof(uint32_t) +
                std::max<size_t>(1, light_count) * sizeof(luisa::uint2) + receiver_bytes;

            // Raw flux, hit counts, resolved irradiance for both sides,
            // inverse area, representative position, and geometric neighbors.
            constexpr uint32_t neighbor_count = 32u;
            constexpr uint32_t gather_neighbors = 4u;
            constexpr uint64_t cell_bytes = 28u + 8u + 32u + 16u + neighbor_count * 4u;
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
                micro_map.clear();
                grouped = split = 0;
                bool fits = true;

                auto index = [&](double value) {
                    return int32_t(std::floor(value));
                };

                auto insert_cell = [&](V center, V normal, double area) {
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
                    }

                    uint32_t id = it->second;
                    double sum = cell_areas[id] + area;
                    float weight = float(area / sum);
                    cell_centers[id] = add(cell_centers[id],
                        scale(sub(center, cell_centers[id]), weight));
                    cell_normals[id] = add(cell_normals[id],
                        scale(sub(normal, cell_normals[id]), weight));
                    cell_areas[id] = sum;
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
                            normal, areas[i]);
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
                                micro_map.push_back(insert_cell(p, normal, area));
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

            // Tight enclosing box for isotropic incident environment flux.
            V extent = sub(geometry.hi, geometry.lo);
            const float pad = std::max(1e-4f, 1e-5f * std::sqrt(dot(extent, extent)));
            const auto env_lo = luisa::make_float3(geometry.lo[0] - pad,
                geometry.lo[1] - pad, geometry.lo[2] - pad);
            const auto env_size = luisa::make_float3(extent[0] + 2.f * pad,
                extent[1] + 2.f * pad, extent[2] + 2.f * pad);
            const float ax = env_size.y * env_size.z;
            const float ay = env_size.x * env_size.z;
            const float az = env_size.x * env_size.y;
            const float face_sum = ax + ay + az;
            const float emitter_power = float(total_weight * 6.28318530718);
            const float inv_paths = 1.f / float(config.paths);

            const double env_power = 6.28318530718 * double(face_sum);
            if (!(face_sum > 0.f) || !std::isfinite(face_sum) ||
                (double(emitter_power) + 4. * env_power) * 64. >
                    std::numeric_limits<float>::max())
                throw std::runtime_error("Photon flux exceeds FP32 accumulation range");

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
            receivers = gpu.create_buffer<luisa::uint2>(receiver_count);
            bytes = size_t(cell_count) * cell_bytes + size_t(metadata) + micro_map.size() * sizeof(uint32_t);

            stream << layout.copy_from(map.data()) << inverse_area.copy_from(inv_area.data())
                << subdivisions.copy_from(micro_map.data()) << neighbors.copy_from(adjacency.data())
                << sites.copy_from(positions.data()) << light_alias.copy_from(alias.data())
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

            shoot = gpu.compile<1>([&](UInt seed, UInt source, UInt depth, Float environment) {
                UInt state = dispatch_id().x + 1u;
                state ^= seed;
                Float3 origin = make_float3(0.f);
                Float3 dir = make_float3(0.f, 1.f, 0.f);
                Float3 flux = make_float3(0.f);
                UInt limit = depth - 1u;

                if_(source == 0u, [&] {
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
                }).else_([&] {
                    // Area-weighted box face and inward cosine direction.
                    // Flux = pi * box surface area * Le / N.
                    Float choose = photon_random(state) * face_sum;
                    UInt axis = 0u;
                    if_(choose >= ax, [&] { axis = 1u; });
                    if_(choose >= ax + ay, [&] { axis = 2u; });
                    Bool upper = photon_random(state) < .5f;
                    Float3 uv = make_float3(photon_random(state), photon_random(state),
                        photon_random(state));
                    Float3 n = make_float3(0.f);
                    for (uint32_t k = 0; k < 3u; ++k)
                    {
                        if_(axis == k, [&] {
                            uv[k] = 0.f;
                            n[k] = 1.f;
                            if_(upper, [&] { uv[k] = 1.f; n[k] = -1.f; });
                        });
                    }
                    origin = env_lo + env_size * uv;
                    dir = photon_cosine(n, state);
                    flux = make_float3(environment * (float(env_power) * inv_paths));
                    // Final gathering supplies one edge; sky escape another.
                    limit = depth - 2u;
                });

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
            gather = gpu.compile<2>([&](UInt stage, UInt depth, Float environment, Float3 camera) {
                auto xy = dispatch_id().xy();
                auto size = dispatch_size().xy();
                UInt pixel = xy.x + xy.y * size.x;
                const uint32_t stride = config.direct_stride;
                Bool anchor = (xy.x % stride == 0u) & (xy.y % stride == 0u);

                if_(((stage == 0u) & anchor) | ((stage != 0u) & !anchor), [&] {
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
                            Float weight = 0.f;
                            if (stride > 1u)
                            {
                                // Read only anchors from the completed first pass.
                                // Reject dissimilar normals, surfaces separated in
                                // depth, and samples far away in world space.
                                if_(!anchor, [&] {
                                    auto low = (xy / stride) * stride;
                                    auto high = min(low + make_uint2(stride),
                                        ((size - make_uint2(1u)) / stride) * stride);
                                    Float limit = min(spacing * .125f,
                                        max(16.f * eps, .02f * length(point - camera)));
                                    for (uint32_t corner = 0; corner < 4u; ++corner)
                                    {
                                        UInt ax = (corner & 1u) ? high.x : low.x;
                                        UInt ay = (corner & 2u) ? high.y : low.y;
                                        UInt ai = (ax + ay * size.x) * samples + sample;
                                        auto ar = receivers->read(ai);
                                        if_(ar.x != 0xffffffffu, [&] {
                                            auto an1 = tris->read(ar.x * 5u + 1u).xyz();
                                            auto an2 = tris->read(ar.x * 5u + 2u).xyz();
                                            Float3 an = normalize(cross(an1, an2));
                                            if_(ar.y % 6u == 3u, [&] { an = -an; });
                                            auto ap = receiver_points->read(ai).xyz();
                                            Float3 delta = ap - point;
                                            Float distance2 = dot(delta, delta);
                                            if_((dot(n, an) > .995f) & (distance2 < limit * limit) &
                                                (abs(dot(n, delta)) < max(8.f * eps, .01f * limit)), [&] {
                                                Float w = 1.f / max(distance2, .0025f * limit * limit);
                                                value += w * lighting_cache->read(ai).xyz();
                                                weight += w;
                                            });
                                        });
                                    }
                                });
                            }

                            if_(weight > 0.f, [&] { value /= weight; }).else_([&] {
                                UInt rotation_state = (index + 1u) * 0x9e3779b9u ^ 0x85ebca6bu;
                                Float rotation = photon_random(rotation_state);
                                for (auto count : dynamic_range(config.direct_samples))
                                {
                                    UInt state = (index + 1u) ^ ((count + 1u) * 0x9e3779b9u) ^ 0x7f4a7c15u;

                                    // Randomized stratification avoids projecting
                                    // identical directional shadows onto every wall.
                                    if_(depth > 1u, [&] {
                                        Float u = (cast<float>(count) + photon_random(state)) /
                                            float(config.direct_samples);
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
                                                value += emission / max(emission.x, max(emission.y, emission.z)) *
                                                    (float(total_weight) * .31830988618f * cs * cl / d2);
                                            });
                                        });
                                    }
                                }
                                value /= float(config.direct_samples);
                            });
                        });
                        lighting_cache->write(index, make_float4(value, 0.f));
                    }
                });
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
                            Float limit = min(spacing * .125f, max(1e-5f, .025f * length(p - camera)));
                            Float3 sum = lighting;
                            Float weight = 1.f;
                            // Same-frame only: pool nearby incident lighting,
                            // not reflected color. Do not mix across creases
                            // or depth discontinuities.
                            for (auto k : dynamic_range(9u))
                            {
                                if_(k != 4u, [&] {
                                    Int dx = (cast<int>(k % 3u) - 1) * int(config.direct_stride);
                                    Int dy = (cast<int>(k / 3u) - 1) * int(config.direct_stride);
                                    Int x = cast<int>(xy.x) + dx;
                                    Int y = cast<int>(xy.y) + dy;
                                    if_((x >= 0) & (y >= 0) &
                                        (x < cast<int>(size.x)) & (y < cast<int>(size.y)), [&] {
                                        UInt j = (cast<uint32_t>(x) + cast<uint32_t>(y) * size.x) * samples + sample;
                                        auto other = receivers->read(j);
                                        if_(other.x != 0xffffffffu, [&] {
                                            auto a = tris->read(other.x * 5u + 1u).xyz();
                                            auto b = tris->read(other.x * 5u + 2u).xyz();
                                            Float3 on = normalize(cross(a, b));
                                            if_(other.y % 6u == 3u, [&] { on = -on; });
                                            auto d = receiver_points->read(j).xyz() - p;
                                            Float d2 = dot(d, d);
                                            if_((dot(n, on) > .995f) & (d2 < limit * limit) &
                                                (abs(dot(n, d)) < max(1e-5f, .025f * limit)), [&] {
                                                Float3 v = lighting_cache->read(j).xyz();
                                                Float l0 = dot(lighting, make_float3(.2126f, .7152f, .0722f));
                                                Float l1 = dot(v, make_float3(.2126f, .7152f, .0722f));
                                                Float difference = abs(l0 - l1) / max(.05f, max(l0, l1));
                                                Float spatial = max(0.f, 1.f - d2 / (limit * limit));
                                                Float w = spatial / (1.f + 4.f * difference * difference);
                                                sum += w * v;
                                                weight += w;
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

            std::fprintf(stderr, "Photon flux: %u cells, %zu triangles, %.2f MiB total (%.2f MiB receivers), %u paths/source/batch\n",
                cell_count, triangles, bytes / 1048576., receiver_bytes / 1048576., config.paths);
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
                    stream << shoot(frame.seed, 0u, frame.max_depth, frame.environment).dispatch(config.paths);
                    paths += config.paths;
                }
                if (frame.environment > 0.f && frame.max_depth > 2u)
                {
                    stream << shoot(frame.seed ^ 0x85ebca6bu, 1u, frame.max_depth, frame.environment).dispatch(config.paths);
                    paths += config.paths;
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
                stream << gather(0u, frame.max_depth, frame.environment, frame.position).dispatch(output.size());
                if (config.direct_stride > 1u)
                    stream << gather(1u, frame.max_depth, frame.environment, frame.position).dispatch(output.size());
                stream << shade(output, frame.environment, frame.position).dispatch(output.size());
                image_valid = true;
            }

            std::snprintf(info, sizeof(info), "%llu paths/snapshot | gather %u spp / %ux%u | %u cells | %.2f MiB | no history%s",
                (unsigned long long)paths, config.direct_samples, config.direct_stride, config.direct_stride, cell_count,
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
