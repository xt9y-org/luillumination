#pragma once
#include "sources/scene.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
#include <utility>

namespace research {
using V = std::array<float, 3>;
inline V add(V a,V b){return {a[0]+b[0],a[1]+b[1],a[2]+b[2]};}
inline V sub(V a,V b){return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};}
inline V scale(V a,float b){return {a[0]*b,a[1]*b,a[2]*b};}
inline V cross(V a,V b){return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};}
inline float dot(V a,V b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
inline V lower(V a,V b){return {std::min(a[0],b[0]),std::min(a[1],b[1]),std::min(a[2],b[2])};}
inline V upper(V a,V b){return {std::max(a[0],b[0]),std::max(a[1],b[1]),std::max(a[2],b[2])};}
inline bool finite(V a){return std::isfinite(a[0])&&std::isfinite(a[1])&&std::isfinite(a[2]);}
inline constexpr std::array<float,12> identity{1,0,0,0,0,1,0,0,0,0,1,0};
inline V point(const std::array<float,12>& m,V p){
    return {m[0]*p[0]+m[1]*p[1]+m[2]*p[2]+m[3],
            m[4]*p[0]+m[5]*p[1]+m[6]*p[2]+m[7],
            m[8]*p[0]+m[9]*p[1]+m[10]*p[2]+m[11]};
}
inline uint32_t material(scene::Data &s,V color,V emission={0,0,0}){
    scene::Material m;
    m.base_color={color[0],color[1],color[2],1};
    m.emission=emission;
    s.materials.push_back(m);
    return uint32_t(s.materials.size()-1);
}
inline void quad(scene::Data &s,uint32_t m,V a,V b,V c,V d){
    scene::Mesh mesh;
    mesh.material_id=m;
    mesh.double_sided=true;
    for(V p:{a,b,c,d}) mesh.positions.insert(mesh.positions.end(),p.begin(),p.end());
    mesh.indices={0,1,2,0,2,3};
    s.instances.push_back({uint32_t(s.meshes.size()),identity});
    s.meshes.push_back(std::move(mesh));
}
inline void box(scene::Data &s,uint32_t m,V lo,V hi){
    auto [x,y,z]=lo; auto [X,Y,Z]=hi;
    quad(s,m,{x,y,z},{X,y,z},{X,y,Z},{x,y,Z});
    quad(s,m,{x,Y,z},{x,Y,Z},{X,Y,Z},{X,Y,z});
    quad(s,m,{x,y,z},{x,Y,z},{X,Y,z},{X,y,z});
    quad(s,m,{x,y,Z},{X,y,Z},{X,Y,Z},{x,Y,Z});
    quad(s,m,{x,y,z},{x,y,Z},{x,Y,Z},{x,Y,z});
    quad(s,m,{X,y,z},{X,Y,z},{X,Y,Z},{X,y,Z});
}
inline scene::Data cornell(){
    scene::Data s;
    auto white=material(s,{.73f,.73f,.73f});
    auto red=material(s,{.65f,.05f,.05f});
    auto green=material(s,{.12f,.55f,.15f});
    auto light=material(s,{0,0,0},{16,14,11});
    quad(s,white,{-1,0,-1},{1,0,-1},{1,0,1},{-1,0,1});
    quad(s,white,{-1,2,-1},{-1,2,1},{1,2,1},{1,2,-1});
    quad(s,white,{-1,0,-1},{-1,2,-1},{1,2,-1},{1,0,-1});
    quad(s,red,{-1,0,-1},{-1,0,1},{-1,2,1},{-1,2,-1});
    quad(s,green,{1,0,-1},{1,2,-1},{1,2,1},{1,0,1});
    quad(s,light,{-.32f,1.995f,-.35f},{.32f,1.995f,-.35f},{.32f,1.995f,.25f},{-.32f,1.995f,.25f});
    box(s,white,{-.77f,0,-.55f},{-.13f,1.15f,.12f});
    box(s,white,{.12f,0,.03f},{.75f,.63f,.73f});
    return s;
}
struct Triangle {
    V a,b,c,color,emission;
    V center()const{return scale(add(add(a,b),c),1.f/3.f);}
};
struct Node {
    V lo,hi;
    uint32_t escape,first,count;
};
struct Geometry {
    std::vector<Triangle> triangles;
    std::vector<Node> nodes;
    std::vector<uint32_t> lights;
    V lo{},hi{};
    size_t unsupported_material_triangles{};
    uint32_t build(uint32_t begin,uint32_t end){
        const auto id=uint32_t(nodes.size());
        const float inf=std::numeric_limits<float>::infinity();
        Node n{{inf,inf,inf},{-inf,-inf,-inf},0,begin,end-begin};
        V cl=n.lo,ch=n.hi;
        for(uint32_t i=begin;i<end;++i){
            const auto &t=triangles[i];
            n.lo=lower(n.lo,lower(t.a,lower(t.b,t.c)));
            n.hi=upper(n.hi,upper(t.a,upper(t.b,t.c)));
            cl=lower(cl,t.center());ch=upper(ch,t.center());
        }
        nodes.push_back(n);
        if(end-begin>4){
            V e=sub(ch,cl);int axis=e[1]>e[0]?1:0;if(e[2]>e[axis])axis=2;
            uint32_t mid=begin+(end-begin)/2;
            std::nth_element(triangles.begin()+begin,triangles.begin()+mid,triangles.begin()+end,
                [axis](const Triangle &a,const Triangle &b){return a.center()[axis]<b.center()[axis];});
            nodes[id].count=0;
            build(begin,mid);build(mid,end);
        }
        nodes[id].escape=uint32_t(nodes.size());
        return id;
    }
    explicit Geometry(const scene::Data &s,size_t limit=1000000){
        if(!limit||limit>10000000)throw std::runtime_error("Invalid reference triangle limit");
        for(const auto &i:s.instances){
            if(i.mesh_id>=s.meshes.size())throw std::runtime_error("Invalid mesh ID");
            const auto &m=s.meshes[i.mesh_id];
            if(m.positions.size()%3||m.indices.size()%3)throw std::runtime_error("Malformed triangle mesh");
            const scene::Material fallback{};
            const auto &mat=m.material_id<s.materials.size()?s.materials[m.material_id]:fallback;
            V color{mat.base_color[0],mat.base_color[1],mat.base_color[2]},em=mat.emission;
            if(!finite(color)||!finite(em))throw std::runtime_error("Non-finite material");
            for(auto &x:color)x=std::clamp(x,0.f,1.f);
            for(auto &x:em)x=std::max(x,0.f);
            auto vertex=[&](uint32_t k){
                size_t p=size_t(k)*3;
                if(p+2>=m.positions.size())throw std::runtime_error("Invalid vertex index");
                auto v=point(i.transform,{m.positions[p],m.positions[p+1],m.positions[p+2]});
                if(!finite(v))throw std::runtime_error("Non-finite vertex");
                return v;
            };
            for(size_t j=0;j<m.indices.size();j+=3){
                Triangle t{vertex(m.indices[j]),vertex(m.indices[j+1]),vertex(m.indices[j+2]),color,em};
                auto n=cross(sub(t.b,t.a),sub(t.c,t.a));if(dot(n,n)<=1e-20f)continue;
                if(triangles.size()==limit)throw std::runtime_error("Reference triangle budget exceeded; use a smaller USD scene or increase LUILLUMINATION_MAX_TRIANGLES");
                if(mat.metallic>0.f||mat.base_color[3]<.999f)++unsupported_material_triangles;
                triangles.push_back(t);
            }
        }
        if(triangles.empty())throw std::runtime_error("No nondegenerate triangles");
        build(0,uint32_t(triangles.size()));
        lo=nodes[0].lo;hi=nodes[0].hi;
        for(uint32_t i=0;i<triangles.size();++i)
            if(dot(triangles[i].emission,{1,1,1})>0)lights.push_back(i);
    }
};
}
