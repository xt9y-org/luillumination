#pragma once

#include "sources/scene.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace research
{
    using V = std::array<float, 3>;

    static V add(V a, V b)
    {
        return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
    }

    static V sub(V a, V b)
    {
        return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
    }

    static V scale(V a, float b)
    {
        return {a[0] * b, a[1] * b, a[2] * b};
    }

    static V cross(V a, V b)
    {
        return {
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]
        };
    }

    static float dot(V a, V b)
    {
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    }

    static V lower(V a, V b)
    {
        return {std::min(a[0], b[0]), std::min(a[1], b[1]), std::min(a[2], b[2])};
    }

    static V upper(V a, V b)
    {
        return {std::max(a[0], b[0]), std::max(a[1], b[1]), std::max(a[2], b[2])};
    }

    static bool finite(V a)
    {
        return std::isfinite(a[0]) && std::isfinite(a[1]) && std::isfinite(a[2]);
    }

    static V point(const std::array<float, 12> &m, V p)
    {
        return {
            m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3],
            m[4] * p[0] + m[5] * p[1] + m[6] * p[2] + m[7],
            m[8] * p[0] + m[9] * p[1] + m[10] * p[2] + m[11]
        };
    }

    struct Triangle {
        V a, b, c;
        V color, emission;
        float metallic{}, roughness{1.f};
        std::array<float, 6> uv{};
        uint32_t material_id = UINT32_MAX;
        uint32_t mesh_id = 0u;
        std::array<uint32_t, 3> normals{};

        V center() const
        {
            return scale(add(add(a, b), c), 1.f / 3.f);
        }
    };

    struct Node {
        V lo, hi;
        uint32_t escape, first, count;
    };

    class Geometry
    {
    private:
        static double surface_area(V lo,V hi)
        {
            auto d=sub(hi,lo);
            return 2.0*(double(d[0])*d[1]+double(d[1])*d[2]+double(d[2])*d[0]);
        }

        uint32_t build(uint32_t begin,uint32_t end,uint32_t depth=0u)
        {
            constexpr uint32_t bins=12u;
            const float inf=std::numeric_limits<float>::infinity();
            struct Box {
                V lo,hi;
                uint32_t count=0;
                void include(const Box &b){
                    if(!b.count)return;
                    lo=lower(lo,b.lo);hi=upper(hi,b.hi);count+=b.count;
                }
            };
            auto empty=[&]{return Box{{inf,inf,inf},{-inf,-inf,-inf},0u};};
            uint32_t id=uint32_t(nodes.size());
            Box bounds=empty(),centers=empty();
            for(uint32_t i=begin;i<end;++i){
                const auto &t=triangles[i];
                auto c=t.center();
                bounds.include({lower(t.a,lower(t.b,t.c)),upper(t.a,upper(t.b,t.c)),1u});
                centers.include({c,c,1u});
            }
            nodes.push_back({bounds.lo,bounds.hi,0u,begin,end-begin});
            if(end-begin>4u){
                auto extent=sub(centers.hi,centers.lo);
                int axis=extent[1]>extent[0]?1:0;
                if(extent[2]>extent[axis])axis=2;
                uint32_t mid=begin+(end-begin)/2u;
                double best=std::numeric_limits<double>::infinity();
                int best_axis=-1;uint32_t best_bin=0u;
                // Bound recursion for pathological overlapping geometry.
                // Binned SAH on all three axes minimizes expected ray work.
                if(depth<32u){
                    for(int a=0;a<3;++a){
                        if(!(extent[a]>1e-12f))continue;
                        std::array<Box,bins> bucket,left,right;
                        bucket.fill(empty());
                        for(uint32_t i=begin;i<end;++i){
                            const auto &t=triangles[i];
                            auto c=t.center();
                            auto k=std::min(bins-1u,uint32_t(std::max(0.f,
                                (c[a]-centers.lo[a])/extent[a]*float(bins))));
                            bucket[k].include({lower(t.a,lower(t.b,t.c)),upper(t.a,upper(t.b,t.c)),1u});
                        }
                        Box l=empty(),r=empty();
                        for(uint32_t k=0;k<bins;++k){
                            l.include(bucket[k]);left[k]=l;
                            r.include(bucket[bins-1u-k]);right[bins-1u-k]=r;
                        }
                        for(uint32_t k=0;k+1u<bins;++k){
                            auto &l=left[k];auto &r=right[k+1u];
                            if(!l.count||!r.count)continue;
                            double cost=surface_area(l.lo,l.hi)*l.count+surface_area(r.lo,r.hi)*r.count;
                            if(cost<best){best=cost;best_axis=a;best_bin=k;}
                        }
                    }
                }
                bool split=false;
                if(best_axis>=0){
                    float lo=centers.lo[best_axis],span=extent[best_axis];
                    auto it=std::partition(triangles.begin()+begin,triangles.begin()+end,[&](const Triangle &t){
                        auto k=std::min(bins-1u,uint32_t(std::max(0.f,
                            (t.center()[best_axis]-lo)/span*float(bins))));
                        return k<=best_bin;
                    });
                    mid=uint32_t(it-triangles.begin());
                    split=mid>begin&&mid<end;
                }
                if(!split){
                    mid=begin+(end-begin)/2u;
                    std::nth_element(triangles.begin()+begin,triangles.begin()+mid,triangles.begin()+end,
                        [axis](const Triangle &a,const Triangle &b){return a.center()[axis]<b.center()[axis];});
                }
                nodes[id].count=0u;
                build(begin,mid,depth+1u);build(mid,end,depth+1u);
            }
            nodes[id].escape=uint32_t(nodes.size());
            return id;
        }

    public:
        std::vector<Triangle> triangles;
        std::vector<Node> nodes;
        std::vector<uint32_t> lights;
        V lo{}, hi{};
        std::vector<scene::Material> materials;
        size_t unsupported_material_triangles = 0;
        uint32_t mesh_count = 0u;

        explicit Geometry(const scene::Data &data, size_t limit = 4000000)
        {
            materials = data.materials;
            mesh_count = static_cast<uint32_t>(data.meshes.size());
            if (!limit || limit > 10000000)
                throw std::runtime_error("Invalid reference triangle limit");

            for (const auto &instance : data.instances)
            {
                if (instance.mesh_id >= data.meshes.size())
                    throw std::runtime_error("Invalid mesh ID");

                const auto &mesh = data.meshes[instance.mesh_id];

                if (mesh.positions.size() % 3 || mesh.indices.size() % 3)
                    throw std::runtime_error("Malformed triangle mesh");

                const scene::Material fallback{};
                const auto &mat = mesh.material_id < data.materials.size() ?
                    data.materials[mesh.material_id] : fallback;

                V color{mat.base_color[0], mat.base_color[1], mat.base_color[2]};
                V emission = mat.emission;

                if (!finite(color) || !finite(emission))
                    throw std::runtime_error("Non-finite material");

                for (auto &x : color) x = std::clamp(x, 0.f, 1.f);
                for (auto &x : emission) x = std::max(x, 0.f);

                auto vertex = [&](uint32_t index) {
                    size_t p = size_t(index) * 3;

                    if (p + 2 >= mesh.positions.size())
                        throw std::runtime_error("Invalid vertex index");

                    auto v = point(instance.transform, {
                        mesh.positions[p], mesh.positions[p + 1], mesh.positions[p + 2]
                    });

                    if (!finite(v))
                        throw std::runtime_error("Non-finite vertex");

                    return v;
                };

                for (size_t j = 0; j < mesh.indices.size(); j += 3)
                {
                    Triangle t{
                        vertex(mesh.indices[j]),
                        vertex(mesh.indices[j + 1]),
                        vertex(mesh.indices[j + 2]),
                        color, emission, std::clamp(mat.metallic, 0.f, 1.f),
                        std::clamp(mat.roughness, .04f, 1.f)
                    };

                    t.mesh_id = instance.mesh_id;
                    if (mesh.uvs.size() == mesh.positions.size() / 3u * 2u)
                    {
                        t.material_id = mesh.material_id;
                        for (size_t corner = 0; corner < 3u; ++corner)
                        {
                            size_t index = size_t(mesh.indices[j + corner]) * 2u;
                            t.uv[corner * 2u] = mesh.uvs[index];
                            t.uv[corner * 2u + 1u] = mesh.uvs[index + 1u];
                        }
                        for (float v : t.uv) if (!std::isfinite(v)) t.material_id = UINT32_MAX;
                    }
                    if (!mat.authored_color && mat.albedo_path.empty() &&
                        mesh.colors.size() == mesh.positions.size() / 3u * 4u)
                    {
                        V rgb{};
                        for (size_t corner = 0; corner < 3u; ++corner)
                            for (size_t channel = 0; channel < 3u; ++channel)
                                rgb[channel] += mesh.colors[size_t(mesh.indices[j + corner]) * 4u + channel] / 3.f;
                        if (finite(rgb))
                            for (size_t channel = 0; channel < 3u; ++channel)
                                t.color[channel] = std::clamp(rgb[channel], 0.f, 1.f);
                    }
                    auto normal = cross(sub(t.b, t.a), sub(t.c, t.a));
                    if (dot(normal, normal) <= 1e-20f) continue;
                    // Transform authored corner normals by the inverse transpose.
                    // Pack 10 bits per axis; preserve hard edges from the importer.
                    const auto &m = instance.transform;
                    V x{m[0],m[4],m[8]}, y{m[1],m[5],m[9]}, z{m[2],m[6],m[10]};
                    V cx = cross(y,z), cy = cross(z,x), cz = cross(x,y);
                    float det = dot(x,cx);
                    V geometric = scale(normal, 1.f / std::sqrt(dot(normal,normal)));
                    for (size_t k = 0; k < 3; ++k)
                    {
                        V n = geometric;
                        if (mesh.normals.size() == mesh.positions.size() && std::abs(det) > 1e-20f)
                        {
                            size_t v = size_t(mesh.indices[j+k])*3u;
                            V q = add(add(scale(cx,mesh.normals[v]),scale(cy,mesh.normals[v+1])),scale(cz,mesh.normals[v+2]));
                            q = scale(q, det < 0.f ? -1.f : 1.f);
                            float len = dot(q,q);
                            if (finite(q) && len > 1e-20f) n = scale(q,1.f/std::sqrt(len));
                            if (dot(n,geometric)<0.f) n=scale(n,-1.f);
                        }
                        uint32_t packed = 0u;
                        for (size_t a=0;a<3;++a)
                            packed |= uint32_t(std::lround(std::clamp(n[a]*.5f+.5f,0.f,1.f)*1023.f)) << (10u*a);
                        t.normals[k]=packed;
                    }

                    if (triangles.size() == limit)
                        throw std::runtime_error(
                            "Reference triangle budget exceeded; increase LUILLUMINATION_MAX_TRIANGLES"
                        );

                    if (mat.metallic > 0.f || mat.base_color[3] < .999f)
                        ++unsupported_material_triangles;

                    triangles.push_back(t);
                }
            }

            if (triangles.empty())
                throw std::runtime_error("No nondegenerate triangles");

            build(0, static_cast<uint32_t>(triangles.size()));

            lo = nodes[0].lo;
            hi = nodes[0].hi;

            for (uint32_t i = 0; i < triangles.size(); ++i)
                if (dot(triangles[i].emission, {1, 1, 1}) > 0)
                    lights.push_back(i);
        }
    };
}
