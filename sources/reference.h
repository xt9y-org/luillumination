#pragma once
#include <bit>
#include <cstdlib>

#include "sources/research_scene.h"
#include <luisa/luisa-compute.h>
#include <luisa/dsl/syntax.h>
#include <utility>
#include <array>
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <unordered_map>
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include "third-party/LuisaCompute/src/ext/stb/stb/stb_image.h"
#undef STB_IMAGE_IMPLEMENTATION
#undef STB_IMAGE_STATIC

namespace research
{
    namespace lcompute = luisa::compute;

    struct GpuScene {
        lcompute::Buffer<luisa::float4> positions,triangle_attributes,bounds,materials;
        lcompute::Buffer<luisa::uint2> triangle_indices;
        lcompute::Buffer<uint32_t> vertex_blocks;
        static constexpr uint32_t vertex_block_size=64u;
        uint32_t triangle_count=0u;
        lcompute::Buffer<luisa::uint4> nodes, texture_info;
        lcompute::Buffer<luisa::float4> triangle_uv;
        lcompute::Buffer<uint32_t> texture_pixels, corner_normals;
        uint32_t texture_count = 0u, mesh_count = 0u;
        lcompute::Buffer<uint32_t> lights;
        lcompute::Buffer<float> light_cdf;
        uint32_t node_count{}, light_count{}, material_count{};
        lcompute::Buffer<luisa::uint4> wide_nodes;
        uint32_t wide_count=0u,wide_width=8u;
        static constexpr uint32_t wide_invalid=0xffffffffu,wide_leaf=0x80000000u;
        float extent{};
        luisa::float3 scene_min{}, scene_max{};
        size_t bytes{};

        struct TriangleVertices {lcompute::Float3 a,b,c;};
        TriangleVertices vertices(lcompute::UInt id) const
        {
            using namespace lcompute;
            UInt base=vertex_blocks->read(id/vertex_block_size);
            UInt q=triangle_indices->read(id).x;
            return {positions->read(base+(q&255u)).xyz(),positions->read(base+((q>>8u)&255u)).xyz(),
                positions->read(base+((q>>16u)&255u)).xyz()};
        }

        lcompute::Float4 field(lcompute::UInt id,uint32_t k) const
        {
            using namespace lcompute;
            if(k>=3u)return triangle_attributes->read(id*2u+k-3u);
            UInt base=vertex_blocks->read(id/vertex_block_size);
            auto info=triangle_indices->read(id);
            auto a=positions->read(base+(info.x&255u)).xyz();
            if(k==0u)return make_float4(a,cast<float>(info.y));
            auto p=positions->read(base+((info.x>>(8u*k))&255u)).xyz();
            return make_float4(p-a,0.f);
        }

        lcompute::UInt mesh(lcompute::UInt id) const {return triangle_indices->read(id).y;}

        // Fixed power-stratified quadrature of the original emissive triangles.
        // RGB flux includes the inverse triangle probability and sample count.
        static constexpr uint32_t direct_samples = 4u;
        struct DirectSample { luisa::float3 position{}, normal{}, flux{}; float area{}; };
        std::array<DirectSample,direct_samples> direct{};
        uint32_t direct_count=0u;

        // Static receiver sampling for direct environment visibility only.
        lcompute::Buffer<luisa::uint2> sky_receivers;
        lcompute::Buffer<uint32_t> sky_indices;
        lcompute::Buffer<luisa::float4> sky_points;
        uint32_t sky_count=0u;

        void build_sky_receivers(lcompute::Device &gpu,lcompute::Stream &stream,const Geometry &geometry)
        {
            // Small triangles share nearby, similarly oriented surface samples.
            // Large triangles get a subdivided barycentric lattice, so a floor
            // is never assigned a single constant visibility value.
            using Key=std::array<int64_t,8>;
            struct Hash {
                size_t operator()(const Key &k) const noexcept {
                    size_t h=0;
                    for(auto v:k)h^=std::hash<int64_t>{}(v)+size_t(0x9e3779b9u)+(h<<6u)+(h>>2u);
                    return h;
                }
            };
            using U=uint32_t;
            std::vector<luisa::uint2> receivers;
            std::vector<U> indices;
            std::vector<luisa::float4> points;
            float spacing=std::max(extent/160.f,.015f);
            constexpr U target=262144u;
            for(U attempt=0;attempt<5u;++attempt){
                receivers.clear();indices.clear();points.clear();
                receivers.reserve(geometry.triangles.size());
                std::unordered_map<Key,U,Hash> samples;
                samples.reserve(target);
                auto sample=[&](V p,V n,U mesh){
                    V q=sub(p,geometry.lo);
                    // Position and plane quantization are distinct: parallel
                    // opposing surfaces or nearby thin walls should not merge.
                    float cell=spacing*.5f,plane=std::max(spacing*.04f,1e-5f);
                    Key key={int64_t(std::floor(q[0]/cell)),int64_t(std::floor(q[1]/cell)),
                        int64_t(std::floor(q[2]/cell)),int64_t(std::round(n[0]*8.f)),
                        int64_t(std::round(n[1]*8.f)),int64_t(std::round(n[2]*8.f)),
                        int64_t(std::round(dot(q,n)/plane)),int64_t(mesh)};
                    auto it=samples.find(key);
                    if(it!=samples.end())return it->second;
                    U id=U(points.size()/2u);
                    samples.emplace(key,id);
                    points.push_back(luisa::make_float4(p[0],p[1],p[2],0.f));
                    points.push_back(luisa::make_float4(n[0],n[1],n[2],0.f));
                    return id;
                };
                bool retry=false;
                for(const auto &t:geometry.triangles){
                    auto e1=sub(t.b,t.a),e2=sub(t.c,t.a),e3=sub(t.c,t.b);
                    auto g=cross(e1,e2);
                    float len=std::sqrt(dot(g,g));
                    V n=len>1e-20f?scale(g,1.f/len):V{0.f,1.f,0.f};
                    float edge=std::sqrt(std::max({dot(e1,e1),dot(e2,e2),dot(e3,e3)}));
                    U grid=edge<=spacing?0u:U(std::clamp(std::ceil(edge/spacing),2.f,48.f));
                    if(grid==0u){
                        receivers.push_back(luisa::make_uint2(sample(t.center(),n,t.mesh_id),0u));
                    }else{
                        receivers.push_back(luisa::make_uint2(U(indices.size()),grid));
                        for(U y=0;y<=grid;++y)for(U x=0;x<=grid;++x){
                            float u=float(x)/float(grid),v=float(y)/float(grid)*(1.f-u);
                            auto p=add(t.a,add(scale(e1,u),scale(e2,v)));
                            // Keep edge samples on the originating triangle.
                            p=add(scale(p,.999f),scale(t.center(),.001f));
                            indices.push_back(sample(p,n,t.mesh_id));
                        }
                    }
                    if(attempt<4u&&points.size()/2u>target){retry=true;break;}
                }
                if(!retry)break;
                spacing*=1.6f;
            }
            sky_count=U(points.size()/2u);
            if(receivers.empty())receivers.push_back(luisa::make_uint2(0u));
            if(indices.empty())indices.push_back(0u);
            if(points.empty())points.resize(2u);
            sky_receivers=gpu.create_buffer<luisa::uint2>(receivers.size());
            sky_indices=gpu.create_buffer<U>(indices.size());
            sky_points=gpu.create_buffer<luisa::float4>(points.size());
            stream<<sky_receivers.copy_from(receivers.data())<<sky_indices.copy_from(indices.data())
                <<sky_points.copy_from(points.data())<<lcompute::synchronize();
            bytes+=receivers.size()*sizeof(receivers[0])+indices.size()*sizeof(indices[0])+points.size()*sizeof(points[0]);
            std::fprintf(stderr,"[sky] %u surface samples | spacing %.3f | %zu lattice references\n",
                sky_count,spacing,indices.size());
        }

        // Collapse the SAH tree into quantized BVH4 or BVH8 groups.
        // Triangle IDs are unchanged: raster, reference and probes share them.
        void build_wide(lcompute::Device &gpu,lcompute::Stream &stream,const Geometry &geometry)
        {
            using U=uint32_t;
            if(const char *v=std::getenv("LUILLUMINATION_BVH_WIDTH"))
                wide_width=(*v=='4')?4u:8u;
            U stride=2u+3u*(wide_width/4u);
            std::vector<luisa::uint4> words;
            auto bits=[](float v){return std::bit_cast<U>(v);};
            auto area=[](const Node &n){
                auto d=sub(n.hi,n.lo);return double(d[0])*d[1]+double(d[1])*d[2]+double(d[2])*d[0];
            };
            auto emit=[&](auto &&self,U root)->U{
                U group=U(words.size()/stride);
                words.resize(words.size()+stride,luisa::make_uint4(0u));
                std::array<U,8> frontier{};
                U count=1u;frontier[0]=root;
                while(count<wide_width){
                    U choice=wide_invalid;double best=-1.;
                    for(U k=0;k<count;++k){
                        const auto &n=geometry.nodes[frontier[k]];
                        if(!n.count&&area(n)>best){choice=k;best=area(n);}
                    }
                    if(choice==wide_invalid)break;
                    U left=frontier[choice]+1u,right=geometry.nodes[left].escape;
                    for(U k=count;k>choice+1u;--k)frontier[k]=frontier[k-1u];
                    frontier[choice]=left;frontier[choice+1u]=right;++count;
                }
                const auto &parent=geometry.nodes[root];
                V base{},step{};
                for(U a=0;a<3;++a){
                    double pad=std::max(1e-7,(std::abs(double(parent.lo[a]))+std::abs(double(parent.hi[a])))*2e-6);
                    base[a]=std::nextafter(float(double(parent.lo[a])-pad),-INFINITY);
                    step[a]=std::nextafter(float((double(parent.hi[a])+pad-double(base[a]))/255.),INFINITY);
                }
                size_t address=size_t(group)*stride;
                words[address]=luisa::make_uint4(bits(base[0]),bits(base[1]),bits(base[2]),0u);
                words[address+1u]=luisa::make_uint4(bits(step[0]),bits(step[1]),bits(step[2]),0u);
                for(U k=0;k<wide_width;++k){
                    U ref=wide_invalid,ql=0u,qh=0u;
                    if(k<count){
                        const auto &n=geometry.nodes[frontier[k]];
                        for(U a=0;a<3;++a){
                            double x=(double(n.lo[a])-base[a])/step[a],y=(double(n.hi[a])-base[a])/step[a];
                            ql|=U(std::clamp(std::floor(x)-1.,0.,255.))<<(8u*a);
                            qh|=U(std::clamp(std::ceil(y)+1.,0.,255.))<<(8u*a);
                        }
                        ref=n.count?(wide_leaf|(n.count<<24u)|n.first):self(self,frontier[k]);
                    }
                    U block=2u+(k/4u)*3u,lane=k%4u;
                    words[address+block][lane]=ref;
                    words[address+block+1u][lane]=ql;
                    words[address+block+2u][lane]=qh;
                }
                return group;
            };
            emit(emit,0u);
            wide_count=U(words.size()/stride);
            wide_nodes=gpu.create_buffer<luisa::uint4>(words.size());
            stream<<wide_nodes.copy_from(words.data())<<lcompute::synchronize();
            bytes+=words.size()*sizeof(words[0]);
            std::fprintf(stderr,"[reflection BVH%u] %u groups | %.2f MiB quantized bounds\n",
                wide_width,wide_count,double(words.size()*sizeof(words[0]))/1048576.);
        }

        GpuScene(lcompute::Device &gpu, lcompute::Stream &stream, const Geometry &geometry)
        {
            std::vector<luisa::float4> t, b;
            std::vector<luisa::uint4> n, texture_desc;
            std::vector<luisa::float4> uv;
            std::vector<uint32_t> pixels, normals;
            std::vector<uint32_t> material_textures(geometry.materials.size(), UINT32_MAX);
            std::unordered_map<std::string, uint32_t> loaded_textures;

            auto pack = [](V v, float w = 0.f) {
                return luisa::make_float4(v[0], v[1], v[2], w);
            };

            constexpr size_t pixel_budget = 32u * 1024u * 1024u;
            for (size_t i = 0; i < geometry.materials.size(); ++i)
            {
                const auto &mat = geometry.materials[i];
                if (mat.albedo_path.empty()) continue;
                std::string key = mat.albedo_path + (mat.albedo_srgb ? "|srgb" : "|linear");
                if (auto found = loaded_textures.find(key); found != loaded_textures.end())
                {
                    material_textures[i] = found->second;
                    continue;
                }
                int w = 0, h = 0, channels = 0;
                // The stdio path also supports native Windows Unicode filenames.
                FILE *file = nullptr;
#ifdef _WIN32
                auto native = std::filesystem::u8path(mat.albedo_path).wstring();
                file = _wfopen(native.c_str(), L"rb");
#else
                file = std::fopen(mat.albedo_path.c_str(), "rb");
#endif
                unsigned char *image = file ? stbi_load_from_file(file, &w, &h, &channels, 4) : nullptr;
                if (file) std::fclose(file);
                if (!image || w <= 0 || h <= 0)
                {
                    if (image) stbi_image_free(image);
                    std::fprintf(stderr, "[materials] could not decode %s\n", mat.albedo_path.c_str());
                    loaded_textures.emplace(std::move(key), UINT32_MAX);
                    continue;
                }
                unsigned int scale = 1u;
                while (std::max(w, h) / int(scale) > 1024) scale *= 2u;
                unsigned int width = std::max(1u, unsigned(w) / scale);
                unsigned int height = std::max(1u, unsigned(h) / scale);
                while (pixels.size() + size_t(width) * height > pixel_budget && (width > 1u || height > 1u))
                {
                    scale *= 2u;
                    width = std::max(1u, unsigned(w) / scale);
                    height = std::max(1u, unsigned(h) / scale);
                }
                if (pixels.size() + size_t(width) * height > pixel_budget)
                {
                    stbi_image_free(image);
                    loaded_textures.emplace(std::move(key), UINT32_MAX);
                    continue;
                }
                uint32_t id = uint32_t(texture_desc.size());
                texture_desc.push_back(luisa::make_uint4(uint32_t(pixels.size()), width, height,
                    uint32_t(mat.albedo_srgb)));
                for (uint32_t y = 0; y < height; ++y)
                    for (uint32_t x = 0; x < width; ++x)
                    {
                        // Box-filter the source when limiting resolution.
                        uint64_t rgb[3]{}, count = 0;
                        uint32_t x0 = uint32_t(uint64_t(x) * unsigned(w) / width);
                        uint32_t x1 = uint32_t(uint64_t(x + 1u) * unsigned(w) / width);
                        uint32_t y0 = uint32_t(uint64_t(y) * unsigned(h) / height);
                        uint32_t y1 = uint32_t(uint64_t(y + 1u) * unsigned(h) / height);
                        for (uint32_t sy = y0; sy < y1; ++sy)
                            for (uint32_t sx = x0; sx < x1; ++sx)
                            {
                                auto *p = image + (size_t(sy) * unsigned(w) + sx) * 4u;
                                for (int c = 0; c < 3; ++c) rgb[c] += p[c];
                                ++count;
                            }
                        count = std::max<uint64_t>(1u, count);
                        pixels.push_back(uint32_t(rgb[0] / count) |
                            (uint32_t(rgb[1] / count) << 8u) | (uint32_t(rgb[2] / count) << 16u));
                    }
                stbi_image_free(image);
                material_textures[i] = id;
                loaded_textures.emplace(std::move(key), id);
            }
            mesh_count = geometry.mesh_count;
            texture_count = uint32_t(texture_desc.size());
            if (texture_count) uv.reserve(geometry.triangles.size() * 2u);
            triangle_count=uint32_t(geometry.triangles.size());
            t.reserve(geometry.triangles.size()*2u);
            std::vector<luisa::float4> vertices;
            std::vector<luisa::uint2> indices;
            std::vector<uint32_t> blocks;
            indices.reserve(triangle_count);
            vertices.reserve(triangle_count);
            struct VertexHash {size_t operator()(const std::array<uint32_t,3>& v) const noexcept{
                size_t h=v[0];for(int a=1;a<3;++a)h^=size_t(v[a])+0x9e3779b9u+(h<<6u)+(h>>2u);return h;
            }};
            std::unordered_map<std::array<uint32_t,3>,uint32_t,VertexHash> local;
            local.reserve(vertex_block_size*3u);
            normals.reserve(geometry.triangles.size()*3u);

            for (const auto &triangle : geometry.triangles)
            {
                // Share exact FP32 vertex positions within 64-triangle
                // blocks. Three local 8-bit indices fit in a single word.
                if(indices.size()%vertex_block_size==0u){
                    local.clear();blocks.push_back(uint32_t(vertices.size()));
                }
                uint32_t packed_indices=0u;
                const V corners[3]={triangle.a,triangle.b,triangle.c};
                for(uint32_t k=0;k<3u;++k){
                    auto p=corners[k];
                    std::array<uint32_t,3> key{std::bit_cast<uint32_t>(p[0]),std::bit_cast<uint32_t>(p[1]),std::bit_cast<uint32_t>(p[2])};
                    auto [it,inserted]=local.emplace(key,uint32_t(local.size()));
                    if(inserted)vertices.push_back(pack(p));
                    packed_indices|=it->second<<(8u*k);
                }
                indices.push_back(luisa::make_uint2(packed_indices,triangle.mesh_id));
                normals.insert(normals.end(),triangle.normals.begin(),triangle.normals.end());
                t.push_back(pack(triangle.color, triangle.metallic));
                t.push_back(pack(triangle.emission, triangle.roughness));
                if (texture_count)
                {
                    uint32_t tex = triangle.material_id < material_textures.size() ?
                        material_textures[triangle.material_id] : UINT32_MAX;
                    uv.push_back(luisa::make_float4(triangle.uv[0], triangle.uv[1],
                        triangle.uv[2], triangle.uv[3]));
                    uv.push_back(luisa::make_float4(triangle.uv[4], triangle.uv[5],
                        tex == UINT32_MAX ? -1.f : float(tex), 0.f));
                }
            }

            for (const auto &node : geometry.nodes)
            {
                b.push_back(pack(node.lo));
                b.push_back(pack(node.hi));
                n.push_back(luisa::make_uint4(node.escape, node.first, node.count, 0u));
            }

            std::vector<luisa::float4> m;
            for (const auto &material : geometry.materials)
            {
                m.push_back(pack(material.emission, std::clamp(material.roughness, .04f, 1.f)));
                m.push_back(luisa::make_float4(std::clamp(material.metallic, 0.f, 1.f), 0.f, 0.f, 0.f));
            }
            material_count = static_cast<uint32_t>(geometry.materials.size());
            if (m.empty()) m.resize(2);
            materials = gpu.create_buffer<luisa::float4>(m.size());
            scene_min = luisa::make_float3(geometry.lo[0], geometry.lo[1], geometry.lo[2]);
            scene_max = luisa::make_float3(geometry.hi[0], geometry.hi[1], geometry.hi[2]);
            extent = std::max({geometry.hi[0] - geometry.lo[0],
                geometry.hi[1] - geometry.lo[1], geometry.hi[2] - geometry.lo[2]});

            node_count = static_cast<uint32_t>(n.size());
            light_count = static_cast<uint32_t>(geometry.lights.size());

            auto light_ids = geometry.lights;
            std::vector<float> cdf;
            double sum=0.0;
            for(uint32_t id: light_ids){
                const auto &t=geometry.triangles[id];
                auto n=cross(sub(t.b,t.a),sub(t.c,t.a));
                double area=.5*std::sqrt(double(dot(n,n)));
                sum+=area*double(.2126f*t.emission[0]+.7152f*t.emission[1]+.0722f*t.emission[2]);
                cdf.push_back(float(sum));
            }
            if(sum>0.0){for(auto &v:cdf)v=float(double(v)/sum);cdf.back()=1.f;}
            if(sum>0.0 && !light_ids.empty()){
                direct_count=direct_samples;
                for(uint32_t k=0;k<direct_count;++k){
                    float u=(float(k)+.5f)/float(direct_count);
                    size_t j=std::min(size_t(std::upper_bound(cdf.begin(),cdf.end(),u)-cdf.begin()),light_ids.size()-1u);
                    const auto &t=geometry.triangles[light_ids[j]];
                    auto e1=sub(t.b,t.a),e2=sub(t.c,t.a),gn=cross(e1,e2);
                    float twice_area=std::sqrt(dot(gn,gn));
                    float probability=cdf[j]-(j?cdf[j-1u]:0.f);
                    if(twice_area<=1e-12f||probability<=0.f)continue;
                    float a=std::sqrt((float(k)+.5f)/float(direct_count));
                    float b=float((k*3u+1u)%direct_count+.5f)/float(direct_count);
                    auto p=add(t.a,add(scale(e1,a*(1.f-b)),scale(e2,a*b)));
                    auto n=scale(gn,1.f/twice_area);
                    auto flux=scale(t.emission,.5f*twice_area/(probability*float(direct_count)));
                    direct[k]={luisa::make_float3(p[0],p[1],p[2]),luisa::make_float3(n[0],n[1],n[2]),
                        luisa::make_float3(flux[0],flux[1],flux[2]),.5f*twice_area/(probability*float(direct_count))};
                }
            }
            if(cdf.empty())cdf.push_back(1.f);
            if (light_ids.empty()) light_ids.push_back(0);

            if (uv.empty()) uv.resize(2u);
            if (pixels.empty()) pixels.push_back(0u);
            if (texture_desc.empty()) texture_desc.resize(1u);
            triangle_uv = gpu.create_buffer<luisa::float4>(uv.size());
            texture_info = gpu.create_buffer<luisa::uint4>(texture_desc.size());
            texture_pixels = gpu.create_buffer<uint32_t>(pixels.size());
            std::fprintf(stderr, "[materials] %u diffuse textures, %.1f MiB texels\n",
                texture_count, double(pixels.size() * sizeof(uint32_t)) / 1048576.0);
            positions=gpu.create_buffer<luisa::float4>(vertices.size());
            triangle_indices=gpu.create_buffer<luisa::uint2>(indices.size());
            vertex_blocks=gpu.create_buffer<uint32_t>(blocks.size());
            triangle_attributes=gpu.create_buffer<luisa::float4>(t.size());
            corner_normals = gpu.create_buffer<uint32_t>(normals.size());
            bounds = gpu.create_buffer<luisa::float4>(b.size());
            nodes = gpu.create_buffer<luisa::uint4>(n.size());
            lights = gpu.create_buffer<uint32_t>(light_ids.size());
            light_cdf=gpu.create_buffer<float>(cdf.size());

            bytes = vertices.size()*sizeof(vertices[0])+indices.size()*sizeof(indices[0])+blocks.size()*sizeof(blocks[0])+t.size() * sizeof(t[0]) + b.size() * sizeof(b[0]) +
                n.size() * sizeof(n[0]) + cdf.size()*sizeof(float) + light_ids.size() * sizeof(uint32_t) + m.size() * sizeof(m[0]) +
                normals.size()*sizeof(uint32_t) + uv.size() * sizeof(uv[0]) + texture_desc.size() * sizeof(texture_desc[0]) + pixels.size() * sizeof(pixels[0]);

            stream << light_cdf.copy_from(cdf.data()) << corner_normals.copy_from(normals.data()) << positions.copy_from(vertices.data()) << triangle_indices.copy_from(indices.data())
                <<vertex_blocks.copy_from(blocks.data())<<triangle_attributes.copy_from(t.data())<< bounds.copy_from(b.data())
                << nodes.copy_from(n.data()) << lights.copy_from(light_ids.data())
                << materials.copy_from(m.data()) << triangle_uv.copy_from(uv.data())
                << texture_info.copy_from(texture_desc.data()) << texture_pixels.copy_from(pixels.data())
                << lcompute::synchronize();
            // Release temporary geometry upload storage before building receiver data.
            std::fprintf(stderr,"[geometry] %u triangles | %zu shared vertices | %.2f MiB triangle data\n",triangle_count,vertices.size(),
                double(vertices.size()*16u+indices.size()*8u+blocks.size()*4u+t.size()*16u)/1048576.);
            std::vector<luisa::float4>().swap(vertices);std::vector<luisa::uint2>().swap(indices);std::vector<uint32_t>().swap(blocks);
            std::vector<luisa::float4>().swap(t);std::vector<luisa::float4>().swap(b);
            std::vector<luisa::uint4>().swap(n);std::vector<uint32_t>().swap(normals);
            build_wide(gpu,stream,geometry);
            build_sky_receivers(gpu,stream,geometry);
        }
    };

    static auto finite_scalar(lcompute::Float x)
    {
        using namespace lcompute;
        return (as<uint32_t>(x) & 0x7f800000u) != 0x7f800000u;
    }

    static auto finite_rgb(lcompute::Float3 x)
    {
        return finite_scalar(x.x) & finite_scalar(x.y) & finite_scalar(x.z);
    }

    static auto safe_radiance(lcompute::Float3 rgb, lcompute::Float3 fallback)
    {
        using namespace lcompute;
        Float3 value = fallback;
        if_(finite_rgb(rgb), [&] { value = clamp(rgb, make_float3(0.f), make_float3(65504.f)); });
        return value;
    }

    static auto base_color(const GpuScene &scene, lcompute::UInt id, lcompute::Float3 p)
    {
        using namespace lcompute;
        Float3 color = scene.field(id,3u).xyz();
        if (scene.texture_count)
        {
            auto uv0 = scene.triangle_uv->read(id * 2u);
            auto uv1 = scene.triangle_uv->read(id * 2u + 1u);
            if_((uv1.z >= 0.f) & (uv1.z < float(scene.texture_count)), [&] {
                auto a = scene.field(id,0u).xyz();
                auto e1 = scene.field(id,1u).xyz();
                auto e2 = scene.field(id,2u).xyz();
                auto delta = p - a;
                auto n = cross(e1, e2);
                Float denom = dot(n, n);
                if_(denom > 1e-20f, [&] {
                    Float b = clamp(dot(cross(delta, e2), n) / denom, 0.f, 1.f);
                    Float c = clamp(dot(cross(e1, delta), n) / denom, 0.f, 1.f - b);
                    auto uv = uv0.xy() * (1.f - b - c) + uv0.zw() * b + uv1.xy() * c;
                    auto desc = scene.texture_info->read(cast<uint32_t>(uv1.z));
                    Float2 wrap = make_float2(uv.x, 1.f - uv.y);
                    wrap -= floor(wrap);
                    Float2 texel = wrap * make_float2(cast<float>(desc.y), cast<float>(desc.z)) - .5f;
                    Float2 cell = floor(texel), frac = texel - cell;
                    Int x = cast<int>(cell.x), y = cast<int>(cell.y);
                    Float3 rgb = make_float3(0.f);
                    for (uint32_t k = 0; k < 4u; ++k)
                    {
                        Int width = cast<int>(desc.y), height = cast<int>(desc.z);
                        UInt ix = cast<uint32_t>(((x + int(k & 1u)) % width + width) % width);
                        UInt iy = cast<uint32_t>(((y + int(k >> 1u)) % height + height) % height);
                        UInt packed = scene.texture_pixels->read(desc.x + iy * desc.y + ix);
                        Float3 tex = make_float3(cast<float>(packed & 255u),
                            cast<float>((packed >> 8u) & 255u), cast<float>((packed >> 16u) & 255u)) / 255.f;
                        if_(desc.w != 0u, [&] {
                            for (uint32_t channel = 0; channel < 3u; ++channel)
                            {
                                Float v = tex[channel];
                                tex[channel] = ite(v <= .04045f, v / 12.92f, pow((v + .055f) / 1.055f, 2.4f));
                            }
                        });
                        Float w = (k & 1u ? frac.x : 1.f - frac.x) * (k & 2u ? frac.y : 1.f - frac.y);
                        rgb += tex * w;
                    }
                    color = rgb;
                });
            });
        }
        return color;
    }

    static auto reference_trace(const GpuScene &scene,lcompute::Float3 origin,lcompute::Float3 direction,lcompute::Float far_t,bool any_hit=false)
    {
        using namespace lcompute;
        const auto &boxes=scene.bounds;
        const auto &nodes=scene.nodes;
        const uint32_t nn=scene.node_count;
                Float best = far_t;
                UInt hit = 0xffffffffu;
                UInt node = 0u;

                loop([&] {
                    if_(node >= nn, [&] { break_(); });
                    if(any_hit)if_(hit!=0xffffffffu,[&]{break_();});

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
                                auto vertices=scene.vertices(i);
                                auto a=vertices.a,e1=vertices.b-a,e2=vertices.c-a;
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
                                    });
                                });
                                if(any_hit)if_(hit!=0xffffffffu,[&]{break_();});
                            }

                            node = meta.x;
                        });
                    }).else_([&] {
                        node = meta.x;
                    });
                });

                return std::pair{best, hit};
    }

    // Independent optional ground-truth renderer; never called by direct lighting.
    static lcompute::Float3 reference_path(const GpuScene &scene,lcompute::Float3 origin,lcompute::Float3 dir,
        lcompute::Float first_t,lcompute::UInt first_id,lcompute::UInt max_depth,lcompute::Float environment,
        lcompute::UInt state)
    {
        using namespace lcompute;
        const auto &lights=scene.lights;
        const uint32_t nl=scene.light_count;
        auto probability=[&](UInt index){
            Float previous=0.f;
            if_(index>0u,[&]{previous=scene.light_cdf->read(index-1u);});
            return max(scene.light_cdf->read(index)-previous,1e-30f);
        };
        auto light_index=[&](UInt triangle){
            UInt lo=0u,hi=nl;
            loop([&]{
                if_(lo>=hi,[&]{break_();});
                UInt mid=lo+(hi-lo)/2u;
                if_(lights->read(mid)<triangle,[&]{lo=mid+1u;}).else_([&]{hi=mid;});
            });
            return min(lo,nl-1u);
        };
        auto choose_light=[&](Float u){
            UInt lo=0u,hi=nl-1u;
            loop([&]{
                if_(lo>=hi,[&]{break_();});
                UInt mid=lo+(hi-lo)/2u;
                if_(u<scene.light_cdf->read(mid),[&]{hi=mid;}).else_([&]{lo=mid+1u;});
            });
            return lo;
        };
            auto rng = [&]() {
                state = state * 747796405u + 2891336453u;
                UInt word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
                word = (word >> 22u) ^ word;

                return cast<float>(word >> 8u) * (1.f / 16777216.f);
            };

            auto power = [](Float a, Float b) {
                return a * a / max(a * a + b * b, 1e-30f);
            };

            Float3 throughput = make_float3(1.f);
            Float3 radiance = make_float3(0.f);

            Float3 previous_point = origin;
            Float previous_pdf = 0.f;

            for (auto bounce : dynamic_range(max_depth))
            {
                Float t=first_t;UInt id=first_id;
                if_(bounce!=0u,[&]{
                    auto hit=reference_trace(scene,origin,dir,1e30f);
                    t=hit.first;id=hit.second;
                });

                if_(id == 0xffffffffu, [&] {
                    radiance+=throughput*environment;
                    break_();
                });

                auto e1 = scene.field(id,1u).xyz();
                auto e2 = scene.field(id,2u).xyz();
                Float3 color = base_color(scene, id, origin + dir * t);
                auto emission = scene.field(id,4u).xyz();

                Float3 point = origin + dir * t;
                Float3 n = normalize(cross(e1, e2));

                if_(dot(n, dir) > 0.f, [&] { n = -n; });

                Float eps = max(1e-5f, 1e-7f * max(abs(point.x), max(abs(point.y), abs(point.z))));
                Float weight = 1.f;

                // MIS on light hits.
                if (nl > 0)
                {
                    if_((bounce > 0u) & (dot(emission, make_float3(1.f)) > 0.f), [&] {
                        auto delta = point - previous_point;
                        Float area = .5f * length(cross(e1, e2));
                        Float pdf=dot(delta,delta)*probability(light_index(id))/
                             max(area*abs(dot(n,dir)),1e-30f);

                        weight = power(previous_pdf, pdf);
                    });
                }

                radiance+=throughput*emission*weight;
                if_(max(color.x, max(color.y, color.z)) <= 0.f, [&] { break_(); });

                // Next-event estimation and power-heuristic MIS.
                if (nl > 0)
                {
                    UInt index=choose_light(rng());
                     UInt light_id=lights->read(index);
                    auto la = scene.field(light_id,0u).xyz();
                    auto le1 = scene.field(light_id,1u).xyz();
                    auto le2 = scene.field(light_id,2u).xyz();
                    auto le = scene.field(light_id,4u).xyz();

                    Float a = sqrt(rng()), b = rng();
                    auto lp = la + le1 * (a * (1.f - b)) + le2 * (a * b);
                    auto delta = lp - point;
                    Float dist2 = dot(delta, delta);
                    Float dist = sqrt(dist2);
                    Float3 ldir = delta / max(dist, 1e-12f);

                    Float cos_s = max(0.f, dot(n, ldir));
                    Float cos_l = abs(dot(normalize(cross(le1, le2)), -ldir));
                    Float area = .5f * length(cross(le1, le2));

                    if_((cos_s > 0.f) & (cos_l > 1e-8f) & (dist > 2.f * eps) & (area>1e-12f), [&] {
                        Float pdf=dist2*probability(index)/max(area*cos_l,1e-30f);
                        Float bsdf = cos_s * .31830988618f;

                        auto shadow_o = point + n * eps;
                        auto shadow_delta = lp - shadow_o;
                        Float shadow_dist = length(shadow_delta);
                        auto [st, blocker] = reference_trace(scene,
                            shadow_o, shadow_delta / max(shadow_dist, 1e-12f),
                            max(shadow_dist - eps, 0.f)
                        );

                        if_(blocker == 0xffffffffu, [&] {
                            // At the last bounce there is no competing BSDF light sample.
                            Float mis = 1.f;

                            if_(bounce + 1u < max_depth, [&] {
                                mis = power(pdf, bsdf);
                            });

                            auto value=throughput*color*le*(bsdf*mis/max(pdf,1e-30f));
                             radiance+=value;
                        });
                    });
                }

                if_(bounce + 1u >= max_depth, [&] { break_(); });

                throughput *= color;

                // Roulette is applied after NEE; surviving paths carry inverse survival weight.
                Float survival = 1.f;

                if_(bounce >= 3u, [&] {
                    survival = clamp(max(throughput.x, max(throughput.y, throughput.z)), .05f, .95f);
                    if_(rng() >= survival, [&] { break_(); });
                    throughput /= survival;
                });

                Float r = sqrt(rng()), phi = 6.28318530718f * rng();
                Float3 axis = make_float3(0.f, 1.f, 0.f);

                if_(abs(n.y) > .9f, [&] { axis = make_float3(1.f, 0.f, 0.f); });

                auto tangent = normalize(cross(axis, n));
                auto bitangent = cross(n, tangent);

                dir = normalize(tangent * (r * cos(phi)) + bitangent * (r * sin(phi)) +
                    n * sqrt(max(0.f, 1.f - r * r)));

                // MIS uses the conditional direction PDF. Roulette is independent of direction.
                previous_pdf = max(dot(n, dir), 0.f) * .31830988618f;
                previous_point = point;
                origin = point + n * eps;
            }

        return radiance;
    }

    static auto reference_shader(lcompute::Device &gpu,GpuScene &scene)
    {
        using namespace lcompute;
        return gpu.compile<2>([&](ImageFloat mean,Float3 camera,Float3 forward,
            Float3 right,Float3 up,Float tan_fov,UInt spp,UInt seed,UInt max_depth,Float environment){
            const auto xy=dispatch_id().xy(),size=dispatch_size().xy();
            UInt state=xy.x+xy.y*size.x+1u;
            state^=(spp+1u)*0x9e3779b9u^seed;
            auto rng = [&]() {
                state = state * 747796405u + 2891336453u;
                UInt word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
                word = (word >> 22u) ^ word;

                return cast<float>(word >> 8u) * (1.f / 16777216.f);
            };

            Float jitter_x = rng(), jitter_y = rng();
            Float sx = (2.f * (cast<float>(xy.x) + jitter_x) / cast<float>(size.x) - 1.f) *
                cast<float>(size.x) / cast<float>(size.y);
            Float sy = 1.f - 2.f * (cast<float>(xy.y) + jitter_y) / cast<float>(size.y);

            Float3 origin = camera;
            Float3 dir = normalize(forward + tan_fov * (sx * right + sy * up));
            auto hit=reference_trace(scene,origin,dir,1e30f);
            auto radiance=reference_path(scene,origin,dir,hit.first,hit.second,max_depth,environment,state);
            if_(spp == 0u, [&] {
                mean.write(xy, make_float4(radiance, 1.f));
            }).else_([&] {
                auto old = mean.read(xy).xyz();
                mean.write(xy, make_float4(old + (radiance - old) / cast<float>(spp + 1u), 1.f));
            });
        });
    }

    static void display(lcompute::ImageFloat &output, lcompute::ImageFloat &source, lcompute::Float exposure)
    {
        using namespace lcompute;
        auto xy = dispatch_id().xy();
        Float3 rgb = safe_radiance(source.read(xy).xyz(), make_float3(0.f)) * exp2(exposure);
        rgb = rgb / (1.f + rgb);

        for(uint32_t k=0;k<3u;++k){
            Float v=rgb[k];
            rgb[k]=ite(v<=.0031308f,12.92f*v,1.055f*pow(v,1.f/2.4f)-.055f);
        }
        output.write(xy, make_float4(rgb, 1.f));
    }

    static void error(lcompute::ImageFloat &output, lcompute::ImageFloat &reference,
        lcompute::ImageFloat &candidate, lcompute::Float gain)
    {
        using namespace lcompute;
        auto xy = dispatch_id().xy();
        auto d = abs(reference.read(xy).xyz() - candidate.read(xy).xyz());
        Float e = clamp(max(d.x, max(d.y, d.z)) * gain, 0.f, 1.f);

        output.write(xy, make_float4(e, e * e, 0.f, 1.f));
    }
}
