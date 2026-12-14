#include "sources/init.h"
#include "sources/model.h"
#include "sources/cam.h"
#include "sources/experiment.h"
#include "sources/research_metrics.h"
#include <luisa/gui/imgui_window.h>
#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#include <imgui.h>
#include <algorithm>
#include <chrono>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace lcompute = luisa::compute;

template<typename... Args>
struct Shader
{
    const char *name = nullptr;
    lcompute::Image<float> viewport_image;
    uint64_t viewport_texture = 0;
    lcompute::Shader2D<lcompute::Image<float>, Args...> viewport_shader;

    template<typename... Values>
    auto dispatch(Values &&...values)
    {
        return viewport_shader(viewport_image, std::forward<Values>(values)...)
            .dispatch(viewport_image.size());
    }

    void unregister(lcompute::ImGuiWindow *&window)
    {
        if (viewport_texture != 0)
            window->unregister_texture(viewport_texture);

        viewport_texture = 0;
    }
};

typedef struct Nanite {
    nanite_scene_info info{};
    nanite_config config{};
    nanite_renderer *renderer = nullptr;

} Nanite;

typedef struct Reference {
    lcompute::Image<float> image;
    uint32_t spp = 0;
    int target = 2048;
    int per_frame = 1;
    int depth = 8;
    bool paused = true;
    double milliseconds = 0.0;

} Reference;

typedef struct Experiment {
    std::string name;
    std::unique_ptr<research::Experiment> algorithm;
    lcompute::Image<float> image;
    Shader<lcompute::Image<float>, float, uint32_t> shader;
    bool valid = false;
    double milliseconds = 0.0;

} Experiment;

typedef struct Comparison {
    int selected = 0;
    bool measured = false;
    uint32_t frame = 0;
    uint32_t spp = 0;
    research::Metrics metrics{};

} Comparison;

namespace init
{
    static lcompute::Context *CONTEXT = nullptr;
    static lcompute::Device GPU;
    static lcompute::Stream STREAM;
    static lcompute::ImGuiWindow::Config CONFIG;
    static lcompute::ImGuiWindow *WINDOW = nullptr;

    static const char *MODEL_PATH = nullptr;
    static luisa::uint2 RESOLUTION;

    static constexpr int MAX_SHADER_COUNT = 2;
    static Shader<> SHADERS[MAX_SHADER_COUNT];
    static Shader<lcompute::Image<float>, float> REFERENCE_SHADER;
    static Shader<lcompute::Image<float>, lcompute::Image<float>, float> ERROR_SHADER;

    using PathShader = decltype(research::reference_shader(
        std::declval<lcompute::Device &>(), std::declval<research::GpuScene &>()
    ));

    static PathShader PATH_SHADER;
    static Nanite *NANITE = nullptr;
    static void nanite();

    static uint32_t env_uint(
        const char *name, uint32_t fallback, uint32_t lo, uint32_t hi)
    {
        const char *value = std::getenv(name);
        if (!value || !*value) return fallback;

        char *end = nullptr;
        unsigned long parsed = std::strtoul(value, &end, 10);

        if (end == value || *end != '\0' || parsed < lo || parsed > hi)
            throw std::runtime_error(std::string("Invalid ") + name);

        return static_cast<uint32_t>(parsed);
    }

    static void luisa(char **argv)
    {
        CONTEXT = new lcompute::Context(argv[0]);
        GPU = device::create_device(*CONTEXT);
        STREAM = GPU.create_stream(lcompute::StreamTag::GRAPHICS);

        RESOLUTION = luisa::make_uint2(
            env_uint("LUILLUMINATION_WIDTH", 1280u, 16u, 3840u),
            env_uint("LUILLUMINATION_HEIGHT", 720u, 16u, 2160u)
        );
    }

    static void imgui()
    {
        CONFIG.size = luisa::make_uint2(1280u, 720u);
        CONFIG.vsync = false;
        CONFIG.resizable = true;
        CONFIG.dpi_aware = false;
        CONFIG.docking = false;
        CONFIG.multi_viewport = false;

        WINDOW = new lcompute::ImGuiWindow(GPU, STREAM, "Luillumination", CONFIG);

        glfwMaximizeWindow(WINDOW->handle());

        WINDOW->with_context([] {
            ImGui::GetIO().ConfigWindowsResizeFromEdges = true;
        });
    }

    template<typename... Args, typename F>
    static Shader<Args...> shader(const char *name, F img_func)
    {
        lcompute::Image<float> image{};
        uint64_t texture = 0;

        if (name != nullptr)
            image = GPU.create_image<float>(lcompute::PixelStorage::BYTE4, RESOLUTION);

        // Compile before registering the texture.
        auto program = GPU.compile<2>(img_func);

        if (name != nullptr)
            texture = WINDOW->register_texture(
                image, lcompute::Sampler::linear_point_edge()
            );

        return Shader<Args...>{
            .name = name,
            .viewport_image = std::move(image),
            .viewport_texture = texture,
            .viewport_shader = std::move(program),
        };
    }
}

namespace renderer
{
    static model::Scene *SCENE = nullptr;
    static research::GpuScene *GEOMETRY = nullptr;
    static nanite_scene_info SCENE_INFO{};
    static Camera *CAMERA = nullptr;
    static Reference REFERENCE;
    static std::vector<std::unique_ptr<Experiment>> EXPERIMENTS;
    static Comparison COMPARISON;

    static size_t TRIANGLES = 0, NODES = 0, UNSUPPORTED = 0;
    static uint32_t FRAME = 0, CHECK_SPP = 0;
    static uint64_t REVISION = 1;
    static constexpr uint32_t REFERENCE_SEED = 0x9d872b31u;
    static constexpr uint32_t CANDIDATE_SEED = 0x43f629adu;

    static bool SELF_CHECK = false;
    static bool SHOW_REFERENCE = false, SHOW_NANITE = false;
    static bool RASTER = true, RASTER_FRAME = false, CAMERA_HOVERED = false, PROFILE = false;
    static int VIEW_MODE=0, MATERIAL_MODE=1, REFLECTION_SLOT=0, REFLECTION_MESH=0;
    static bool PARALLAX=true, RASTER_CAPTURE=true, LIT_CAPTURE=true;
    static bool DEPTH_REFLECTIONS=true,LEGACY_REFLECTION_FALLBACK=false,EXACT_REFLECTION_VISIBILITY=true;
    static bool ROUGHNESS_OVERRIDE=true, REFLECTIVITY_OVERRIDE=true, ASSIGN_ALL=false;
    static float ROUGHNESS=0.f, REFLECTIVITY=.673f;
    static uint32_t CAPTURE_SERIAL=0u,REMOVE_SERIAL=0u,ASSIGNMENT_SERIAL=0u,REBAKE_SERIAL=0u;
    static float BOX_MIN[4][3]{},BOX_MAX[4][3]{};
    static luisa::float3 INITIAL_PROBE{};
    static float EXPOSURE = 0.f, ERROR_GAIN = 2.f, ENVIRONMENT = .3f;
    static bool SUN_ENABLED=true, SKY_ENABLED=true, EMITTERS_ENABLED=true;
    static float SUN_COLOR[3]={1.f,1.f,1.f},SKY_COLOR[3]={1.f,1.f,1.f},EMITTER_COLOR[3]={1.f,1.f,1.f};
    static float SUN_STRENGTH=2.f,EMITTER_STRENGTH=1.f,SUN_AZIMUTH=35.f,SUN_ELEVATION=65.f;
    static uint64_t LIGHTING_REVISION=0u;
    static float LOD = 1.0f;
    static std::string NANITE_ERROR;

    static void reset()
    {
        REFERENCE.spp = 0;
        CHECK_SPP = 0;
        ++REVISION;

        for (auto &experiment : EXPERIMENTS)
            experiment->valid = false;

        COMPARISON.measured = false;
    }

    static void update_camera()
    {
        if (!CAMERA_HOVERED) return;

        auto pos = CAMERA->pos;
        float yaw = CAMERA->yaw, pitch = CAMERA->pitch;

        CAMERA->update();

        if (ImGui::IsKeyDown(ImGuiKey_Space) && !ImGui::GetIO().WantTextInput)
            CAMERA->pos.y += CAMERA->radius * .35f * ImGui::GetIO().DeltaTime;

        if (pos.x != CAMERA->pos.x || pos.y != CAMERA->pos.y ||
            pos.z != CAMERA->pos.z || yaw != CAMERA->yaw || pitch != CAMERA->pitch)
            reset();
    }

    static void controls()
    {
        auto display = ImGui::GetIO().DisplaySize;
        ImGui::SetNextWindowPos({5, 5}, ImGuiCond_Once);
        ImGui::SetNextWindowSize({350, std::max(200.f, display.y - 10.f)}, ImGuiCond_Once);
        if (ImGui::Begin("Direct lighting controls"))
        {
            ImGui::TextWrapped("%s", init::MODEL_PATH);
            ImGui::Text("%u x %u | %.1f FPS",
                init::RESOLUTION.x, init::RESOLUTION.y, ImGui::GetIO().Framerate);
            ImGui::Text("Triangles: %zu | BVH nodes: %zu", TRIANGLES, NODES);
            ImGui::TextUnformatted("Direct lighting + filtered reflections | no GI");
            ImGui::Text("Emissive triangles: %u", GEOMETRY->light_count);
            ImGui::Text("Loaded diffuse textures: %u", GEOMETRY->texture_count);
            bool lighting_changed=false;
            if(ImGui::CollapsingHeader("Sun",ImGuiTreeNodeFlags_DefaultOpen)){
                lighting_changed|=ImGui::Checkbox("Enable sun",&SUN_ENABLED);
                lighting_changed|=ImGui::ColorEdit3("Sun color",SUN_COLOR);
                lighting_changed|=ImGui::SliderFloat("Sun strength",&SUN_STRENGTH,0.f,20.f);
                lighting_changed|=ImGui::SliderFloat("Sun azimuth",&SUN_AZIMUTH,0.f,360.f,"%.1f deg");
                lighting_changed|=ImGui::SliderFloat("Sun elevation",&SUN_ELEVATION,0.f,90.f,"%.1f deg");
            }
            if(ImGui::CollapsingHeader("Environment illumination",ImGuiTreeNodeFlags_DefaultOpen)){
                lighting_changed|=ImGui::Checkbox("Enable environment",&SKY_ENABLED);
                lighting_changed|=ImGui::ColorEdit3("Environment color",SKY_COLOR);
                lighting_changed|=ImGui::SliderFloat("Environment strength",&ENVIRONMENT,0.f,4.f);
            }
            if(ImGui::CollapsingHeader("Emissive geometry",ImGuiTreeNodeFlags_DefaultOpen)){
                lighting_changed|=ImGui::Checkbox("Enable emissive geometry",&EMITTERS_ENABLED);
                lighting_changed|=ImGui::ColorEdit3("Emissive tint",EMITTER_COLOR);
                lighting_changed|=ImGui::SliderFloat("Emissive strength",&EMITTER_STRENGTH,0.f,20.f);
            }
            if(lighting_changed){++LIGHTING_REVISION;reset();}
            ImGui::Checkbox("Rasterized primary visibility",&RASTER);
            ImGui::Combo("View",&VIEW_MODE,"Direct + reflections\0Reflections only\0Unlit materials\0Filtered cubemap faces\0Direct lighting only\0World normals\0Direct sky only\0Emissive lighting only\0Sun only\0Reflection hit coverage\0Captured radial depth\0Captured geometric normals\0Captured triangle IDs\0");
            ImGui::Combo("Materials",&MATERIAL_MODE,"Model materials\0Random per-mesh materials\0");
            ImGui::Checkbox("Override roughness",&ROUGHNESS_OVERRIDE);
            ImGui::SliderFloat("Roughness",&ROUGHNESS,0.f,1.f);
            ImGui::Checkbox("Override reflectivity",&REFLECTIVITY_OVERRIDE);
            ImGui::SliderFloat("Reflectivity",&REFLECTIVITY,0.f,1.f);
            ImGui::Checkbox("Parallax correction",&PARALLAX);
            ImGui::Checkbox("Depth-aware reflections",&DEPTH_REFLECTIONS);
            ImGui::Checkbox("Exact reflection visibility",&EXACT_REFLECTION_VISIBILITY);
            if(EXACT_REFLECTION_VISIBILITY&&DEPTH_REFLECTIONS&&PARALLAX)
                ImGui::TextWrapped("Closest-hit visibility + validated GGX cubemaps. Hidden surfaces use direct shading.");
            ImGui::Checkbox("Legacy box fallback for missing hits",&LEGACY_REFLECTION_FALLBACK);
            if(VIEW_MODE==9){
                ImGui::TextColored({.05f,.85f,.1f,1.f},"Green: validated cubemap radiance");
                ImGui::TextColored({1.f,.65f,.04f,1.f},"Amber: legacy projection");
                ImGui::TextColored({.95f,.03f,.03f,1.f},"Red: unresolved geometry");
                ImGui::TextColored({.05f,.55f,.95f,1.f},"Blue: environment / sky");
                ImGui::TextColored({.65f,.2f,.95f,1.f},"Purple: exact hit / direct radiance");
                ImGui::TextUnformatted("Gray: no ready probe");
            }
            ImGui::Checkbox("Capture direct-lit geometry",&LIT_CAPTURE);
            ImGui::Checkbox("Rasterized cubemap capture",&RASTER_CAPTURE);
            if(ImGui::CollapsingHeader("Reflection probes",ImGuiTreeNodeFlags_DefaultOpen)){
                ImGui::SliderInt("Cubemap slot",&REFLECTION_SLOT,0,3);
                ImGui::SliderInt("Source mesh ID",&REFLECTION_MESH,0,int(std::max(GEOMETRY->mesh_count,1u)-1u));
                if(ImGui::Button("Assign mesh to selected cubemap")){ASSIGN_ALL=false;++ASSIGNMENT_SERIAL;}
                if(ImGui::Button("Assign all meshes")){ASSIGN_ALL=true;++ASSIGNMENT_SERIAL;}
                ImGui::DragFloat3("Proxy box min",BOX_MIN[REFLECTION_SLOT],.1f);
                ImGui::DragFloat3("Proxy box max",BOX_MAX[REFLECTION_SLOT],.1f);
                if(ImGui::Button("Reset proxy to scene bounds")){
                    for(int a=0;a<3;++a){
                        BOX_MIN[REFLECTION_SLOT][a]=GEOMETRY->scene_min[a]-.001f;
                        BOX_MAX[REFLECTION_SLOT][a]=GEOMETRY->scene_max[a]+.001f;
                    }
                }
                if(ImGui::Button("Capture at camera"))++CAPTURE_SERIAL;
                if(ImGui::Button("Rebake selected cubemap"))++REBAKE_SERIAL;
                ImGui::SameLine();
                if(ImGui::Button("Remove cubemap"))++REMOVE_SERIAL;
            }
            if(EXPERIMENTS.size()>1){
                auto &e=*EXPERIMENTS[1]->algorithm;
                ImGui::Text("Source shadow maps: %u / %u",e.ready_shadow_maps(),e.total_shadow_maps());
                ImGui::Text("Sky visibility: %u / %u",e.ready_sky_samples(),e.total_sky_samples());
                ImGui::Text("Reflection cubemaps: %u / %u",e.ready_probes(),e.capacity_probes());
                auto p=e.probe_position(uint32_t(REFLECTION_SLOT));
                ImGui::Text("Capture: %.2f %.2f %.2f",p.x,p.y,p.z);
                if(e.ready_shadow_maps()<e.total_shadow_maps())ImGui::TextUnformatted("Building static source shadow maps");
                else if(e.ready_sky_samples()<e.total_sky_samples())ImGui::TextUnformatted("Baking direct sky visibility");
                else if(e.baking())ImGui::TextUnformatted("Filtering reflection cubemap");
                else ImGui::TextUnformatted("Static lighting and reflections ready");
                if(!e.raster_probes())ImGui::TextWrapped("Native raster unavailable; using exact BVH capture.");
            }
            if (!NANITE_ERROR.empty())
                ImGui::TextWrapped("Raster fallback: %s", NANITE_ERROR.c_str());
            ImGui::SliderFloat("Exposure (EV)", &EXPOSURE, -8.f, 8.f);
            if (ImGui::CollapsingHeader("Reference tools"))
            {
                ImGui::TextWrapped("Original reference: uniform white environment and imported emissive materials. New sun and source tints are not included.");
                ImGui::Checkbox("Show reference", &SHOW_REFERENCE);
                ImGui::Checkbox("Pause reference", &REFERENCE.paused);
                ImGui::Checkbox("Independent reference self-check", &SELF_CHECK);
                ImGui::SliderInt("Reference SPP target", &REFERENCE.target, 1, 16384);
                ImGui::SliderInt("SPP per frame", &REFERENCE.per_frame, 1, 16);
                ImGui::SliderInt("Maximum path depth", &REFERENCE.depth, 1, 64);
                ImGui::SliderFloat("Error gain", &ERROR_GAIN, .1f, 32.f);
                if (ImGui::Button("Reset reference")) reset();
            }
            ImGui::Checkbox("Nanite geometry preview", &SHOW_NANITE);

            if (ImGui::SliderFloat("Nanite LOD", &LOD, .5f, 16.f) && init::NANITE && init::NANITE->renderer)
                nanite_set_lod_pixels(init::NANITE->renderer, LOD);

            ImGui::Checkbox("Isolated stage timings (sync)", &PROFILE);
            if (PROFILE)
                ImGui::Text("Reference batch (CPU+GPU): %.3f ms", REFERENCE.milliseconds);

            ImGui::Text("Camera: %.3f %.3f %.3f", CAMERA->pos.x, CAMERA->pos.y, CAMERA->pos.z);
            ImGui::Text("Yaw %.3f | pitch %.3f", CAMERA->yaw, CAMERA->pitch);
        }
        ImGui::End();
    }

    static void update()
    {
        update_camera();
        controls();
    }

    static research::Frame frame(uint32_t seed)
    {
        auto forward = CAMERA->forward();
        auto right = CAMERA->right();

        return {
            CAMERA->pos, forward, right, cross3(right, forward),
            CAMERA->view().tan_half_fov_y, ENVIRONMENT,
            REVISION, FRAME, seed, static_cast<uint32_t>(REFERENCE.depth),
            RASTER, RASTER_CAPTURE, MATERIAL_MODE==0, PARALLAX, LIT_CAPTURE,
            ROUGHNESS_OVERRIDE, REFLECTIVITY_OVERRIDE, ASSIGN_ALL,
            ROUGHNESS, REFLECTIVITY, uint32_t(VIEW_MODE), uint32_t(REFLECTION_SLOT), uint32_t(REFLECTION_MESH),
            CAPTURE_SERIAL, REMOVE_SERIAL, ASSIGNMENT_SERIAL, REBAKE_SERIAL,
            luisa::make_float3(BOX_MIN[REFLECTION_SLOT][0],BOX_MIN[REFLECTION_SLOT][1],BOX_MIN[REFLECTION_SLOT][2]),
            luisa::make_float3(BOX_MAX[REFLECTION_SLOT][0],BOX_MAX[REFLECTION_SLOT][1],BOX_MAX[REFLECTION_SLOT][2]),
            INITIAL_PROBE,luisa::make_float3(BOX_MIN[0][0],BOX_MIN[0][1],BOX_MIN[0][2]),
            luisa::make_float3(BOX_MAX[0][0],BOX_MAX[0][1],BOX_MAX[0][2]),
            SUN_ENABLED,SKY_ENABLED,EMITTERS_ENABLED,
            luisa::make_float3(SUN_COLOR[0],SUN_COLOR[1],SUN_COLOR[2]),
            luisa::make_float3(SKY_COLOR[0],SKY_COLOR[1],SKY_COLOR[2]),
            luisa::make_float3(EMITTER_COLOR[0],EMITTER_COLOR[1],EMITTER_COLOR[2]),
            SUN_STRENGTH,EMITTER_STRENGTH,SUN_AZIMUTH,SUN_ELEVATION,LIGHTING_REVISION,
            DEPTH_REFLECTIONS,LEGACY_REFLECTION_FALLBACK,EXACT_REFLECTION_VISIBILITY
        };
    }

    template<typename F>
    static void timed(double &milliseconds, F function)
    {
        if (PROFILE) init::STREAM.synchronize();
        auto start = std::chrono::steady_clock::now();

        function();

        if (PROFILE)
        {
            init::STREAM.synchronize();
            milliseconds = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start
            ).count();
        }
    }

    static void path_trace(
        lcompute::Image<float> &image, uint32_t &spp, uint32_t seed, double &milliseconds)
    {
        if (!SHOW_REFERENCE || REFERENCE.paused || spp >= static_cast<uint32_t>(REFERENCE.target))
            return;

        auto input = frame(seed);

        timed(milliseconds, [&] {
            for (int i = 0; i < REFERENCE.per_frame &&
                spp < static_cast<uint32_t>(REFERENCE.target); ++i)
            {
                init::STREAM << init::PATH_SHADER(
                    image, input.position, input.forward, input.right, input.up,
                    input.tan_half_fov, spp, input.seed, input.max_depth, input.environment
                ).dispatch(init::RESOLUTION);

                ++spp;
            }
        });
    }

    static void luisa()
    {
        auto &target = init::WINDOW->framebuffer();
        init::STREAM << init::SHADERS[0].viewport_shader(target).dispatch(target.size());

        RASTER_FRAME = false;
        if (SHOW_NANITE && NANITE_ERROR.empty())
        {
            try
            {
                if (!init::NANITE)
                {
                    init::nanite();
                }
                if (SHOW_NANITE)
                {
                    auto view = CAMERA->view();
                    model::check(nanite_render(init::NANITE->renderer, &view));
                    RASTER_FRAME = true;
                }
            }
            catch (const std::exception &error)
            {
                NANITE_ERROR = error.what();
            }
        }

        path_trace(REFERENCE.image, REFERENCE.spp, REFERENCE_SEED, REFERENCE.milliseconds);

        if (SELF_CHECK)
        {
            auto &check = *EXPERIMENTS[0];
            path_trace(check.image, CHECK_SPP, CANDIDATE_SEED, check.milliseconds);
            check.valid = CHECK_SPP != 0;
        }

        for (size_t i = 1; i < EXPERIMENTS.size(); ++i)
        {
            auto &experiment = *EXPERIMENTS[i];

            timed(experiment.milliseconds, [&] {
                auto input = frame(CANDIDATE_SEED + uint32_t(i) * 0x9e3779b9u);
                input.raster = RASTER;
                experiment.valid = experiment.algorithm->render(
                    init::STREAM, input,
                    experiment.image
                );
            });
        }
    }

    template<typename... Args>
    static void image(Shader<Args...> &shader)
    {
        auto size = shader.viewport_image.size();
        auto avail = ImGui::GetContentRegionAvail();
        float width = std::min(avail.x, avail.y * float(size.x) / float(size.y));

        if (width > 0.f)
            ImGui::Image(static_cast<ImTextureID>(shader.viewport_texture),
                {width, width * float(size.y) / float(size.x)});
    }

    static void reference()
    {
        auto &shader = init::REFERENCE_SHADER;

        ImGui::SetNextWindowPos({5, 5}, ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize({620, 335}, ImGuiCond_FirstUseEver);

        bool opened = ImGui::Begin(shader.name);
        CAMERA_HOVERED |= ImGui::IsWindowHovered();

        if (opened)
        {
            ImGui::Text("%u SPP | diffuse, NEE, MIS", REFERENCE.spp);

            if (REFERENCE.spp)
            {
                init::STREAM << shader.dispatch(REFERENCE.image, EXPOSURE);
                image(shader);
            }
            else ImGui::TextUnformatted("No samples for current revision.");
        }
        ImGui::End();
    }

    static const char *experiment_name(size_t index)
    {
        return index == 0 ? "Reference self-check" : EXPERIMENTS[index]->algorithm->name();
    }

    static void experiments()
    {
        if (EXPERIMENTS.size() == 1)
        {
            ImGui::SetNextWindowPos({630, 5}, ImGuiCond_FirstUseEver);
            ImGui::SetNextWindowSize({645, 335}, ImGuiCond_FirstUseEver);
            if (ImGui::Begin("Realtime | Experiment"))
                ImGui::TextUnformatted("No experiment available.");
            ImGui::End();
        }

        for (size_t i = 0; i < EXPERIMENTS.size(); ++i)
        {
            if (i == 0 && (!SHOW_REFERENCE || !SELF_CHECK)) continue;

            auto &experiment = *EXPERIMENTS[i];
            auto &shader = experiment.shader;

            auto display = ImGui::GetIO().DisplaySize;
            if (i == 1)
            {
                ImGui::SetNextWindowPos({360, 5}, ImGuiCond_Once);
                ImGui::SetNextWindowSize({std::max(320.f, display.x - 365.f),
                    std::max(200.f, display.y - 10.f)}, ImGuiCond_Once);
            }
            else
            {
                ImGui::SetNextWindowPos({430, 355}, ImGuiCond_FirstUseEver);
                ImGui::SetNextWindowSize({620, 335}, ImGuiCond_FirstUseEver);
            }

            bool opened = ImGui::Begin(shader.name);
            CAMERA_HOVERED |= ImGui::IsWindowHovered();

            if (opened)
            {
                if (i == 0) ImGui::Text("%u independent SPP", CHECK_SPP);
                if (PROFILE) ImGui::Text("CPU+GPU: %.3f ms", experiment.milliseconds);

                if (experiment.valid)
                {
                    uint32_t display_mode=uint32_t(VIEW_MODE);
                    init::STREAM << shader.dispatch(experiment.image, EXPOSURE, display_mode);
                    image(shader);
                }
                else ImGui::TextUnformatted("No current output.");
            }
            ImGui::End();
        }
    }

    static void compare(Experiment &experiment)
    {
        auto count = size_t(init::RESOLUTION.x) * init::RESOLUTION.y;
        std::vector<luisa::float4> reference(count), candidate(count);

        init::STREAM << REFERENCE.image.copy_to(reference.data())
            << experiment.image.copy_to(candidate.data()) << lcompute::synchronize();

        COMPARISON.metrics = research::compare(reference.data(), candidate.data(), count);
        COMPARISON.frame = FRAME;
        COMPARISON.spp = REFERENCE.spp;
        COMPARISON.measured = true;
    }

    static void error()
    {
        auto &shader = init::ERROR_SHADER;
        ImGui::SetNextWindowPos({410, 345}, ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize({865, 370}, ImGuiCond_FirstUseEver);

        if (ImGui::Begin(shader.name))
        {
            if (ImGui::BeginCombo("Compared to reference", experiment_name(COMPARISON.selected)))
            {
                for (size_t i = 0; i < EXPERIMENTS.size(); ++i)
                {
                    if (ImGui::Selectable(experiment_name(i), COMPARISON.selected == int(i)))
                    {
                        COMPARISON.selected = int(i);
                        COMPARISON.measured = false;
                    }
                }
                ImGui::EndCombo();
            }

            auto &experiment = *EXPERIMENTS[COMPARISON.selected];

            bool matching_sources=(!SUN_ENABLED||SUN_STRENGTH==0.f)&&SKY_ENABLED&&EMITTERS_ENABLED&&
                EMITTER_STRENGTH==1.f&&SKY_COLOR[0]==1.f&&SKY_COLOR[1]==1.f&&SKY_COLOR[2]==1.f&&
                EMITTER_COLOR[0]==1.f&&EMITTER_COLOR[1]==1.f&&EMITTER_COLOR[2]==1.f;
            if (COMPARISON.selected != 0 && (VIEW_MODE != 4 || MATERIAL_MODE!=0 || !matching_sources))
                ImGui::TextWrapped("For a meaningful reference comparison use direct lighting only, model materials, sun disabled, white environment and original emissive settings. The original reference can still contain indirect bounces.");
            else if (REFERENCE.spp && experiment.valid)
            {
                init::STREAM << shader.dispatch(REFERENCE.image, experiment.image, ERROR_GAIN);

                if (ImGui::Button("Measure current images")) compare(experiment);

                if (COMPARISON.measured)
                {
                    auto &m = COMPARISON.metrics;
                    ImGui::Text("Measured frame %u | reference %u SPP", COMPARISON.frame, COMPARISON.spp);
                    ImGui::Text("RMSE %.6g | MSE %.6g", m.rmse, m.mse);
                    ImGui::Text("Relative RMSE %.3f%% | bias %.3f%%", m.relative_rmse * 100., m.relative_bias * 100.);
                    ImGui::Text("Invalid pixels: %zu / %zu", m.invalid, m.valid + m.invalid);
                }
                image(shader);
            }
            else ImGui::TextWrapped("Comparison unavailable. Enable independent reference self-check or register an experiment.");
        }
        ImGui::End();
    }
}

namespace init
{
    static void renderer()
    {
        ::renderer::SCENE = new model::Scene(model::load_scene(MODEL_PATH));

        {
            auto data = ::renderer::SCENE->data();
            research::Geometry cpu_geometry(data,
                env_uint("LUILLUMINATION_MAX_TRIANGLES", 4000000u, 1u, 10000000u));

            ::renderer::TRIANGLES = cpu_geometry.triangles.size();
            ::renderer::NODES = cpu_geometry.nodes.size();
            ::renderer::UNSUPPORTED = cpu_geometry.unsupported_material_triangles;

            auto &info = ::renderer::SCENE_INFO;
            std::copy(cpu_geometry.lo.begin(), cpu_geometry.lo.end(), info.bounds_min);
            std::copy(cpu_geometry.hi.begin(), cpu_geometry.hi.end(), info.bounds_max);

            ::renderer::GEOMETRY = new research::GpuScene(GPU, STREAM, cpu_geometry);

            ::renderer::CAMERA = new Camera(::renderer::SCENE_INFO);
            auto &camera = *::renderer::CAMERA;
            auto &geometry = *::renderer::GEOMETRY;
            ::renderer::INITIAL_PROBE=(geometry.scene_min+geometry.scene_max)*.5f;
            for(int slot=0;slot<4;++slot)for(int a=0;a<3;++a){
                ::renderer::BOX_MIN[slot][a]=geometry.scene_min[a]-.001f;
                ::renderer::BOX_MAX[slot][a]=geometry.scene_max[a]+.001f;
            }
            std::string path = MODEL_PATH;
            std::transform(path.begin(), path.end(), path.begin(), [](unsigned char c) {
                return char(std::tolower(c));
            });
            const auto start = luisa::make_float3(10.481f, 1.821f, -.126f);
            bool inside = true;
            for (int a = 0; a < 3; ++a)
                inside &= start[a] > geometry.scene_min[a] && start[a] < geometry.scene_max[a];
            if (path.find("sponza") != std::string::npos && inside)
            {
                camera.pos = start;
                camera.yaw = -1.556f;
                camera.pitch = .09f;
                ::renderer::INITIAL_PROBE.y=start.y;::renderer::INITIAL_PROBE.z=start.z;
            }
        }
        ::renderer::REFERENCE.image = GPU.create_image<float>(lcompute::PixelStorage::FLOAT4, RESOLUTION);
    }

    static void shaders()
    {
        SHADERS[0] = shader(nullptr, [](lcompute::ImageFloat image) {
            image.write(lcompute::dispatch_id().xy(), lcompute::make_float4(.03f, .03f, .03f, 1.f));
        });

        PATH_SHADER = research::reference_shader(GPU, *::renderer::GEOMETRY);

        REFERENCE_SHADER = shader<lcompute::Image<float>, float>(
            "Reference | Path tracing", [](lcompute::ImageFloat image, lcompute::ImageFloat source, lcompute::Float exposure) {
                research::display(image, source, exposure);
            }
        );

        ERROR_SHADER = shader<lcompute::Image<float>, lcompute::Image<float>, float>(
            "Error | Linear HDR", [](lcompute::ImageFloat image, lcompute::ImageFloat reference,
                lcompute::ImageFloat candidate, lcompute::Float gain) {
                research::error(image, reference, candidate, gain);
            }
        );
    }

    static void experiments()
    {
        auto algorithms = research::make_experiments(GPU, *::renderer::GEOMETRY, RESOLUTION);
        algorithms.insert(algorithms.begin(), std::unique_ptr<research::Experiment>{});

        for (auto &algorithm : algorithms)
        {
            auto index = ::renderer::EXPERIMENTS.size();
            if (index != 0 && !algorithm) continue;

            auto experiment = std::make_unique<Experiment>();
            experiment->algorithm = std::move(algorithm);
            experiment->name = index == 0 ? "Validation | Reference self-check" :
                std::string(index == 1 ? "Realtime | " : "Comparison | ") +
                experiment->algorithm->name();

            experiment->name += "###algorithm" + std::to_string(index);
            experiment->image = GPU.create_image<float>(lcompute::PixelStorage::FLOAT4, RESOLUTION);

            experiment->shader = shader<lcompute::Image<float>, float, uint32_t>(
                experiment->name.c_str(), [index](lcompute::ImageFloat image, lcompute::ImageFloat source, lcompute::Float exposure,lcompute::UInt mode) {
                    if (index == 0) { research::display(image, source, exposure); return; }
                    using namespace lcompute;
                    if_((mode==0u)|(mode==1u)|(mode==3u)|(mode==4u)|(mode==6u)|(mode==7u)|(mode==8u),[&]{research::display(image,source,exposure);}).else_([&]{
                        auto xy=dispatch_id().xy();
                        auto rgb=research::safe_radiance(source.read(xy).xyz(),make_float3(0.f));
                        image.write(xy,make_float4(clamp(rgb,make_float3(0.f),make_float3(1.f)),1.f));
                    });
                }
            );

            ::renderer::EXPERIMENTS.push_back(std::move(experiment));
        }

        ::renderer::COMPARISON.selected = ::renderer::EXPERIMENTS.size() > 1 ? 1 : 0;
    }

    static void nanite()
    {
        if (NANITE) return;

        NANITE = new Nanite();
        auto &config = NANITE->config;
        config = nanite_default_config();
        config.width = RESOLUTION.x;
        config.height = RESOLUTION.y;
        config.page_pool_mib = 64;
        config.lod_pixels = ::renderer::LOD;

        auto scene = ::renderer::SCENE->get();
        model::check(nanite_get_scene_info(scene, &NANITE->info));

        NANITE->renderer = nanite_create(scene, &GPU, &STREAM, &config);
        model::check(bool(NANITE->renderer));
        ::renderer::SCENE->reset();

        auto buffers = nanite_get_buffers(NANITE->renderer);
        auto &ids = *static_cast<lcompute::Buffer<uint32_t> *>(buffers.id);
        auto &clusters = *static_cast<lcompute::Buffer<luisa::uint4> *>(buffers.clusters);

        SHADERS[1] = shader("Nanite | Cluster visibility", [&](lcompute::ImageFloat image) {
            auto xy = lcompute::dispatch_id().xy();
            lcompute::UInt id = ids->read(xy.y * buffers.width + xy.x);
            lcompute::Float3 rgb = lcompute::make_float3(.025f);

            lcompute::if_(id != NANITE_INVALID_ID, [&] {
                auto cluster = clusters->read(id / NANITE_CLUSTER_TRIANGLES);
                lcompute::UInt hash = cluster.x * 0x9e3779b9u + cluster.y + 1u;

                hash ^= hash >> 16u;
                hash *= 0x7feb352du;
                hash ^= hash >> 15u;

                rgb = lcompute::make_float3(
                    lcompute::cast<float>(hash & 255u),
                    lcompute::cast<float>((hash >> 8u) & 255u),
                    lcompute::cast<float>((hash >> 16u) & 255u)
                ) / 255.f * .8f + .2f;
            });

            image.write(xy, lcompute::make_float4(rgb, 1.f));
        });
    }
}

namespace renderer
{
    static void nanite()
    {
        if (!SHOW_NANITE) return;

        if (!init::NANITE && NANITE_ERROR.empty())
        {
            try
            {
                init::nanite();
            }
            catch (const std::exception &error)
            {
                NANITE_ERROR = error.what();
            }
        }

        if (ImGui::Begin("Nanite | Cluster visibility", &SHOW_NANITE))
        {
            CAMERA_HOVERED |= ImGui::IsWindowHovered();

            if (NANITE_ERROR.empty() && init::NANITE && init::NANITE->renderer)
            {
                auto &shader = init::SHADERS[1];

                if (RASTER_FRAME)
                {
                    init::STREAM << shader.dispatch();
                    image(shader);
                }
            }
            else ImGui::TextWrapped("%s", NANITE_ERROR.c_str());
        }
        ImGui::End();
    }

    static void imgui()
    {
        CAMERA_HOVERED = false;
        if (SHOW_REFERENCE) reference();
        experiments();
        if (SHOW_REFERENCE) error();
        nanite();
        if (RASTER_FRAME && FRAME % 4u == 0u)
            model::check(nanite_service(init::NANITE->renderer));
    }
}

namespace init
{
    static void shutdown()
    {
        if (STREAM) STREAM.synchronize();

        if (WINDOW)
        {
            for (auto &shader : SHADERS) shader.unregister(WINDOW);
            REFERENCE_SHADER.unregister(WINDOW);
            ERROR_SHADER.unregister(WINDOW);

            for (auto &experiment : ::renderer::EXPERIMENTS)
                experiment->shader.unregister(WINDOW);
        }

        ::renderer::EXPERIMENTS.clear();
        for (auto &shader : SHADERS) shader = {};
        REFERENCE_SHADER = {};
        ERROR_SHADER = {};
        PATH_SHADER = {};
        ::renderer::REFERENCE.image = {};

        if (NANITE)
        {
            if (NANITE->renderer) nanite_destroy(NANITE->renderer);
            delete NANITE;
            NANITE = nullptr;
        }

        delete ::renderer::GEOMETRY;
        delete ::renderer::SCENE;
        delete ::renderer::CAMERA;
        delete WINDOW;

        WINDOW = nullptr;
        ::renderer::GEOMETRY = nullptr;
        ::renderer::SCENE = nullptr;
        ::renderer::CAMERA = nullptr;

        STREAM = {};
        GPU = {};
        delete CONTEXT;
        CONTEXT = nullptr;
    }
}

int main(int argc, char **argv)
{
    if (argc != 2 || !argv[1][0])
    {
        std::fprintf(stderr, "Usage: %s <model.usd|model.usda|model.usdc>\n", argv[0]);
        return 1;
    }

    try
    {
        init::MODEL_PATH = argv[1];

        init::luisa(argv);
        init::imgui();
        model::register_usd_plugins(argv[0]);
        init::renderer();
        init::shaders();
        init::experiments();

        while (!init::WINDOW->should_close())
        {
            init::WINDOW->prepare_frame();

            renderer::update();
            renderer::luisa();
            renderer::imgui();

            init::WINDOW->render_frame();
            ++renderer::FRAME;
        }

        init::shutdown();
        return 0;
    }
    catch (const std::exception &error)
    {
        std::fprintf(stderr, "%s\n", error.what());
        init::shutdown();
        return 1;
    }
}
