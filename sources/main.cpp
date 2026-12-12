#include "sources/init.h"
#include "sources/model.h"
#include "sources/cam.h"
#include "sources/experiment.h"
#include "sources/research_metrics.h"
#include <luisa/gui/imgui_window.h>
#include <imgui.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace lc=luisa::compute;
namespace lab=research;
using luisa::float4;

static uint32_t env_uint(const char *name,uint32_t fallback,uint32_t lo,uint32_t hi){
    auto s=std::getenv(name);if(!s||!*s)return fallback;
    char *end=nullptr;auto n=std::strtoul(s,&end,10);
    if(end==s||*end||n<lo||n>hi)throw std::runtime_error(std::string("Invalid ")+name);
    return uint32_t(n);
}
static void image(uint64_t texture,luisa::uint2 size){
    auto avail=ImGui::GetContentRegionAvail();
    float width=std::min(avail.x,avail.y*float(size.x)/float(size.y));
    if(width>0.f)ImGui::Image(static_cast<ImTextureID>(texture),{width,width*float(size.y)/float(size.x)});
}
struct View {
    lc::Image<float> display;
    lc::ImGuiWindow &window;
    uint64_t texture;
    View(lc::Device &gpu,lc::ImGuiWindow &w,luisa::uint2 size)
        :display(gpu.create_image<float>(lc::PixelStorage::BYTE4,size)),
         window(w),texture(w.register_texture(display,lc::Sampler::linear_point_edge())){}
    ~View(){window.unregister_texture(texture);}
    View(const View&)=delete;View&operator=(const View&)=delete;
};
struct Slot {
    std::unique_ptr<lab::Experiment> algorithm;
    lc::Image<float> hdr;
    View view;
    bool valid=false;
    double synchronized_ms=0.;
    Slot(lc::Device &gpu,lc::ImGuiWindow &window,luisa::uint2 size,std::unique_ptr<lab::Experiment> a)
        :algorithm(std::move(a)),hdr(gpu.create_image<float>(lc::PixelStorage::FLOAT4,size)),view(gpu,window,size){}
    const char *name()const{return algorithm?algorithm->name():"Reference self-check";}
};
static auto make_nanite(const scene::Data &data,lc::Device &gpu,lc::Stream &stream,luisa::uint2 size){
    std::unique_ptr<nanite_scene,decltype(&nanite_scene_destroy)> builder(nanite_scene_create(),nanite_scene_destroy);
    model::check(bool(builder));
    std::vector<uint32_t> ids;
    for(const auto &m:data.meshes){
        if(m.positions.empty()||m.indices.empty()){ids.push_back(NANITE_INVALID_ID);continue;}
        nanite_mesh desc{};
        desc.vertex_count=m.positions.size()/3u;desc.positions=m.positions.data();
        desc.normals=m.normals.empty()?nullptr:m.normals.data();
        desc.uvs=m.uvs.empty()?nullptr:m.uvs.data();
        desc.index_count=m.indices.size();desc.indices=m.indices.data();desc.material_id=m.material_id;
        const scene::Material fallback{};
        const auto &mat=m.material_id<data.materials.size()?data.materials[m.material_id]:fallback;
        std::copy(mat.base_color.begin(),mat.base_color.end(),desc.base_color);
        auto id=nanite_add_mesh(builder.get(),&desc);model::check(id!=NANITE_INVALID_ID);ids.push_back(id);
    }
    for(const auto &i:data.instances){
        if(i.mesh_id>=ids.size())throw std::runtime_error("Invalid Nanite mesh index");
        if(ids[i.mesh_id]==NANITE_INVALID_ID)continue;
        const auto &m=i.transform;
        const float matrix[16]={m[0],m[4],m[8],0,m[1],m[5],m[9],0,m[2],m[6],m[10],0,m[3],m[7],m[11],1};
        model::check(nanite_add_spatial_instance(builder.get(),ids[i.mesh_id],matrix,data.chunk_size));
    }
    auto config=nanite_default_config();
    config.width=size.x;config.height=size.y;config.page_pool_mib=64;
    std::unique_ptr<nanite_renderer,decltype(&nanite_destroy)> renderer(
        nanite_create(builder.get(),&gpu,&stream,&config),nanite_destroy);
    model::check(bool(renderer));
    return renderer;
}

int main(int argc,char **argv){
    try{
        lc::Context context(argv[0]);
        auto gpu=device::create_device(context);
        auto stream=gpu.create_stream(lc::StreamTag::GRAPHICS);
        lc::ImGuiWindow::Config config{};
        config.size=luisa::make_uint2(1280,720);
        config.vsync=false;config.resizable=true;config.dpi_aware=false;
        config.docking=false;config.multi_viewport=false;
        lc::ImGuiWindow window(gpu,stream,"Luillumination",config);
        window.with_context([]{ImGui::GetIO().ConfigWindowsResizeFromEdges=true;});
        const char *path=argc>1?argv[1]:std::getenv("LUISA_SCENE_PATH");
        bool builtin=!path||!*path;
        if(!builtin)model::register_usd_plugins(argv[0]);
        auto data=builtin?lab::cornell():openusd::load_scene(path);
        const auto max_triangles=env_uint("LUILLUMINATION_MAX_TRIANGLES",1000000,1,10000000);
        lab::Geometry geometry(data,max_triangles);
        const auto triangle_count=geometry.triangles.size(),node_count=geometry.nodes.size();
        const auto light_count=geometry.lights.size(),unsupported=geometry.unsupported_material_triangles;
        nanite_scene_info info{};
        std::copy(geometry.lo.begin(),geometry.lo.end(),info.bounds_min);
        std::copy(geometry.hi.begin(),geometry.hi.end(),info.bounds_max);
        Camera camera(info);
        if(builtin){camera.pos=luisa::make_float3(0.f,1.f,3.2f);camera.pitch=0.f;}
        lab::GpuScene scene(gpu,stream,geometry);
        geometry.triangles.clear();geometry.triangles.shrink_to_fit();
        geometry.nodes.clear();geometry.nodes.shrink_to_fit();
        geometry.lights.clear();geometry.lights.shrink_to_fit();
        auto size=luisa::make_uint2(env_uint("LUILLUMINATION_WIDTH",640,16,3840),
                                   env_uint("LUILLUMINATION_HEIGHT",360,16,2160));
        auto reference=gpu.create_image<float>(lc::PixelStorage::FLOAT4,size);
        View reference_view(gpu,window,size),error_view(gpu,window,size),nanite_view(gpu,window,size);
        auto trace=lab::reference_shader(gpu,scene);
        auto display=lab::display_shader(gpu);
        auto error=lab::error_shader(gpu);
        auto clear=gpu.compile<2>([](lc::ImageFloat out){
            out.write(lc::dispatch_id().xy(),lc::make_float4(.03f,.03f,.03f,1.f));
        });
        std::vector<std::unique_ptr<Slot>> slots;
        // Slot zero is an independent-seed reference sanity check, not an experimental GI.
        slots.push_back(std::make_unique<Slot>(gpu,window,size,nullptr));
        for(auto &algorithm:lab::make_experiments(gpu,scene,size))
            if(algorithm)slots.push_back(std::make_unique<Slot>(gpu,window,size,std::move(algorithm)));
        int error_slot=slots.size()>1?1:0;
        uint32_t check_spp=0;
        bool self_check=false;
        std::unique_ptr<nanite_renderer,decltype(&nanite_destroy)> nanite(nullptr,nanite_destroy);
        lc::Shader2D<lc::Image<float>> nanite_shader;
        bool show_nanite=false,paused=false,reference_hover=false,experiment_hover=false;
        bool have_metrics=false;std::string nanite_error_message;
        lab::Metrics metrics{};
        uint32_t measured_frame=0,measured_spp=0;
        uint32_t spp=0,frame=0;uint64_t revision=1;
        int target=2048,depth=8,per_frame=1;
        float exposure=0.f,gain=2.f,environment=builtin?0.f:.3f,lod=1.f;
        double sync_ms=0.;
        bool profile=false;
        const uint32_t reference_seed=0x9d872b31u,candidate_seed=0x43f629adu;
        while(!window.should_close()){
            window.prepare_frame();
            auto prev_pos=camera.pos;float prev_yaw=camera.yaw,prev_pitch=camera.pitch;
            if(reference_hover||experiment_hover){camera.update();
                if(ImGui::IsKeyDown(ImGuiKey_Space)&&!ImGui::GetIO().WantTextInput)
                    camera.pos.y+=camera.radius*.35f*ImGui::GetIO().DeltaTime;
            }
            bool reset=prev_pos.x!=camera.pos.x||prev_pos.y!=camera.pos.y||prev_pos.z!=camera.pos.z||
                       prev_yaw!=camera.yaw||prev_pitch!=camera.pitch;
            ImGui::SetNextWindowPos({5,345},ImGuiCond_FirstUseEver);
            ImGui::SetNextWindowSize({400,370},ImGuiCond_FirstUseEver);
            ImGui::Begin("Research controls");
            ImGui::Text("%s",builtin?"Cornell box":path);
            ImGui::Text("%u x %u | %.1f FPS",size.x,size.y,ImGui::GetIO().Framerate);
            ImGui::Text("Triangles: %zu | BVH nodes: %zu",triangle_count,node_count);
            ImGui::Text("Emitter triangles: %zu | GPU geometry: %.1f MiB",light_count,scene.bytes/1048576.);
            ImGui::Text("Reference: %u SPP | revision %llu",spp,(unsigned long long)revision);
            if(unsupported)ImGui::TextWrapped("Warning: %zu triangles use metallic/transparent materials; reference treats these as diffuse opaque.",unsupported);
            ImGui::Checkbox("Pause reference",&paused);
            if(ImGui::Checkbox("Independent reference self-check",&self_check)){
                check_spp=0;slots[0]->valid=false;have_metrics=false;
            }
            ImGui::SliderInt("Reference SPP target",&target,1,16384);
            ImGui::SliderInt("SPP per frame",&per_frame,1,16);
            reset|=ImGui::SliderInt("Maximum path depth",&depth,1,64);
            reset|=ImGui::SliderFloat("Environment radiance",&environment,0.f,4.f);
            ImGui::SliderFloat("Exposure (EV)",&exposure,-8.f,8.f);
            ImGui::SliderFloat("Error gain",&gain,.1f,32.f);
            reset|=ImGui::Button("Reset reference and experiment");
            ImGui::Checkbox("Nanite geometry preview",&show_nanite);
            if(ImGui::SliderFloat("Nanite LOD",&lod,.5f,16.f)&&nanite)nanite_set_lod_pixels(nanite.get(),lod);
            ImGui::Checkbox("Synchronous integrator timings",&profile);
            if(profile)ImGui::Text("Reference batch (CPU+GPU): %.3f ms",sync_ms);
            ImGui::Text("Camera: %.3f %.3f %.3f",camera.pos.x,camera.pos.y,camera.pos.z);
            ImGui::Text("Yaw %.3f | pitch %.3f",camera.yaw,camera.pitch);
            ImGui::TextWrapped("Hover a render window; right mouse to look, WASD to move, Space to rise.");
            ImGui::End();
            if(reset){spp=0;check_spp=0;++revision;for(auto &slot:slots)slot->valid=false;have_metrics=false;}
            auto view=camera.view();auto f=camera.forward(),r=camera.right(),u=cross3(r,f);
            auto &clear_target=window.framebuffer();
            stream << clear(clear_target).dispatch(clear_target.size());
            if(!paused&&spp<uint32_t(target)){
                if(profile)stream.synchronize();
                auto start=std::chrono::steady_clock::now();
                for(int i=0;i<per_frame&&spp<uint32_t(target);++i){
                    stream << trace(reference,camera.pos,f,r,u,view.tan_half_fov_y,spp,reference_seed,uint32_t(depth),environment).dispatch(size);
                    ++spp;
                }
                if(profile){stream.synchronize();sync_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();}
            }
            if(self_check&&!paused&&check_spp<uint32_t(target)){
                auto &slot=*slots[0];
                if(profile)stream.synchronize();
                auto start=std::chrono::steady_clock::now();
                for(int i=0;i<per_frame&&check_spp<uint32_t(target);++i){
                    stream << trace(slot.hdr,camera.pos,f,r,u,view.tan_half_fov_y,check_spp,candidate_seed,uint32_t(depth),environment).dispatch(size);
                    ++check_spp;
                }
                slot.valid=true;
                if(profile){stream.synchronize();slot.synchronized_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();}
            }
            for(size_t i=1;i<slots.size();++i){
                auto &slot=*slots[i];
                lab::Frame inputs{camera.pos,f,r,u,view.tan_half_fov_y,environment,revision,frame,candidate_seed+uint32_t(i)*0x9e3779b9u,uint32_t(depth)};
                if(profile)stream.synchronize();
                auto start=std::chrono::steady_clock::now();
                slot.valid=slot.algorithm->render(stream,inputs,slot.hdr);
                if(profile){stream.synchronize();slot.synchronized_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();}
            }
            if(spp)stream << display(reference,reference_view.display,exposure).dispatch(size);
            for(auto &slot:slots)if(slot->valid)stream << display(slot->hdr,slot->view.display,exposure).dispatch(size);
            ImGui::SetNextWindowPos({5,5},ImGuiCond_FirstUseEver);
            ImGui::SetNextWindowSize({620,335},ImGuiCond_FirstUseEver);
            bool ref_open=ImGui::Begin("Reference | Path tracing");
            reference_hover=ImGui::IsWindowHovered();
            if(ref_open){
                ImGui::Text("%u SPP | diffuse, NEE, MIS",spp);
                if(spp)image(reference_view.texture,size);else ImGui::TextUnformatted("No samples for current revision.");
            }
            ImGui::End();
            experiment_hover=false;
            if(slots.size()==1){
                ImGui::SetNextWindowPos({630,5},ImGuiCond_FirstUseEver);
                ImGui::SetNextWindowSize({645,335},ImGuiCond_FirstUseEver);
                if(ImGui::Begin("Realtime | Experiment"))
                    ImGui::TextWrapped("No experimental GI on main. Branch from this commit and register an Experiment.");
                ImGui::End();
            }
            for(size_t i=0;i<slots.size();++i){
                auto &slot=*slots[i];
                if(i==0&&!self_check)continue;
                std::string label=(i==0?"Validation | ":i==1?"Realtime | ":"Comparison | ")+std::string(slot.name())+"###algorithm"+std::to_string(i);
                ImGui::SetNextWindowPos(i==1?ImVec2(630,5):ImVec2(430+float(i%3)*25,355+float(i%3)*20),ImGuiCond_FirstUseEver);
                ImGui::SetNextWindowSize({620,335},ImGuiCond_FirstUseEver);
                bool opened=ImGui::Begin(label.c_str());
                experiment_hover|=ImGui::IsWindowHovered();
                if(opened){
                    if(i==0)ImGui::Text("%u independent SPP (variance check only)",check_spp);
                    if(profile)ImGui::Text("Synchronized batch (CPU+GPU): %.3f ms",slot.synchronized_ms);
                    if(slot.valid)image(slot.view.texture,size);
                    else ImGui::TextUnformatted("No current output.");
                }
                ImGui::End();
            }
            ImGui::SetNextWindowPos({410,345},ImGuiCond_FirstUseEver);
            ImGui::SetNextWindowSize({865,370},ImGuiCond_FirstUseEver);
            if(ImGui::Begin("Error | Linear HDR")){
                if(ImGui::BeginCombo("Compared to reference",slots[error_slot]->name())){
                    for(size_t i=0;i<slots.size();++i){
                        if(ImGui::Selectable(slots[i]->name(),error_slot==int(i))){
                            error_slot=int(i);have_metrics=false;
                        }
                    }
                    ImGui::EndCombo();
                }
                auto &slot=*slots[error_slot];
                if(spp&&slot.valid){
                    stream << error(reference,slot.hdr,error_view.display,gain).dispatch(size);
                    if(ImGui::Button("Measure current images")){
                        std::vector<float4> a(size_t(size.x)*size.y),b(a.size());
                        stream << reference.copy_to(a.data()) << slot.hdr.copy_to(b.data()) << lc::synchronize();
                        metrics=lab::compare(a.data(),b.data(),a.size());have_metrics=true;
                        measured_frame=frame;measured_spp=spp;
                    }
                    if(have_metrics){
                        ImGui::Text("Measured frame %u | reference %u SPP",measured_frame,measured_spp);
                        ImGui::Text("RMSE %.6g | MSE %.6g",metrics.rmse,metrics.mse);
                        ImGui::Text("Relative RMSE %.3f%% | bias %.3f%%",metrics.relative_rmse*100.,metrics.relative_bias*100.);
                        ImGui::Text("Invalid pixels: %zu / %zu",metrics.invalid,metrics.valid+metrics.invalid);
                    }
                    image(error_view.texture,size);
                }else ImGui::TextWrapped("Comparison unavailable. Enable independent reference self-check or register a candidate; both images must match the current revision.");
            }
            ImGui::End();
            if(show_nanite){
                if(!nanite&&nanite_error_message.empty()){
                    try{
                        nanite=make_nanite(data,gpu,stream,size);
                        nanite_set_lod_pixels(nanite.get(),lod);
                        auto buffers=nanite_get_buffers(nanite.get());
                        auto &ids=*static_cast<lc::Buffer<uint32_t>*>(buffers.id);
                        auto &clusters=*static_cast<lc::Buffer<luisa::uint4>*>(buffers.clusters);
                        nanite_shader=gpu.compile<2>([&](lc::ImageFloat out){
                            auto xy=lc::dispatch_id().xy();
                            lc::UInt id=ids->read(xy.y*buffers.width+xy.x);
                            lc::Float3 rgb=lc::make_float3(.025f);
                            lc::if_(id!=NANITE_INVALID_ID,[&]{
                                auto c=clusters->read(id/NANITE_CLUSTER_TRIANGLES);
                                lc::UInt h=c.x*0x9e3779b9u+c.y+1u;
                                h^=h>>16u;h*=0x7feb352du;h^=h>>15u;
                                rgb=lc::make_float3(lc::cast<float>(h&255u),lc::cast<float>((h>>8u)&255u),lc::cast<float>((h>>16u)&255u))/255.f*.8f+.2f;
                            });
                            out.write(xy,lc::make_float4(rgb,1.f));
                        });
                    }catch(const std::exception &e){nanite_error_message=e.what();}
                }
                if(ImGui::Begin("Nanite | Cluster visibility",&show_nanite)){
                    if(nanite&&nanite_error_message.empty()){
                        model::check(nanite_render(nanite.get(),&view));
                        stream << nanite_shader(nanite_view.display).dispatch(size);
                        image(nanite_view.texture,size);
                        if(frame%4u==0u)model::check(nanite_service(nanite.get()));
                    }else ImGui::TextWrapped("%s",nanite_error_message.c_str());
                }
                ImGui::End();
            }
            window.render_frame();++frame;
        }
        stream.synchronize();
        return 0;
    }catch(const std::exception &e){std::fprintf(stderr,"Luillumination: %s\n",e.what());return 1;}
}
