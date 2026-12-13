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
    static bool SHOW_REFERENCE = false, MATERIAL_COLORS = false;
    static bool SHOW_NANITE = false;
    static bool RASTER = true;
    static bool RASTER_CAPTURE = true;
    static bool BAKE_PAUSED = false;
    static float BAKE_BUDGET = 3.f;
    static bool PARALLAX = true;
    static bool ROUGHNESS_OVERRIDE = true, ASSIGN_ALL = false;
    static int REFLECTION_MESH = 0;
    static uint32_t ASSIGNMENT_SERIAL = 0u, REBAKE_SERIAL = 0u;
    static int REFLECTION_MODE = 8, REFLECTION_SLOT = 0;
    static int GI_BOUNCES = 1;
    static float GI_INTENSITY = 1.f;
    static float REFLECTION_ROUGHNESS = .35f;
    static uint32_t CAPTURE_SERIAL = 0u, REMOVE_SERIAL = 0u;
    static float BOX_MIN[4][3]{}, BOX_MAX[4][3]{};
    static bool BOX_INITIALIZED = false;
    static bool RASTER_FRAME = false;
    static float REFLECTIVITY = .08f;
    static bool CAMERA_HOVERED = false;
    static bool PROFILE = false;
    static float EXPOSURE = 0.0f;
    static float ERROR_GAIN = 2.0f;
    static float ENVIRONMENT = .025f;
    static float LIGHT_ENVIRONMENT = .3f;
    static luisa::float3 INITIAL_PROBE{};
    static bool AUTO_COVERAGE=true;
    static uint32_t COVERAGE_COUNT=0u;
    static std::array<luisa::float3,3> COVERAGE_ORIGINS{};
    static research::EnergyStats ENERGY_STATS{};
    static bool ENERGY_VALID=false;
    static bool AUTO_COMPARE=false;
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
        if (ImGui::Begin("Reflection controls"))
        {
            ImGui::TextWrapped("%s", init::MODEL_PATH);
            ImGui::Text("%u x %u | %.1f FPS",
                init::RESOLUTION.x, init::RESOLUTION.y, ImGui::GetIO().Framerate);
            ImGui::Text("Triangles: %zu | BVH nodes: %zu", TRIANGLES, NODES);
            ImGui::TextUnformatted("Depth-reprojected cubemap GI");
            ImGui::TextUnformatted("Static captures | no screen accumulation");
            ImGui::SliderFloat("Diffuse GI intensity", &GI_INTENSITY, 0.f, 2.f);
            ImGui::SliderInt("Diffuse bounces", &GI_BOUNCES, 1, 2);
            ImGui::SliderFloat("Bake budget (ms, adaptive)", &BAKE_BUDGET, .5f, 16.f);
            ImGui::Checkbox("Pause cubemap baking", &BAKE_PAUSED);
            ImGui::Checkbox("Automatic stationary coverage", &AUTO_COVERAGE);
            ImGui::Text("Coverage-selected probes: %u", COVERAGE_COUNT);
            ImGui::Text("Emissive triangles: %u | source samples: %u", GEOMETRY->light_count,GEOMETRY->direct_count);
            ImGui::TextUnformatted("12 directional sky visibility maps");
            if (ImGui::SliderFloat("Environment radiance (main)", &LIGHT_ENVIRONMENT, 0.f, 4.f)) reset();
            ImGui::Text("Loaded diffuse textures: %u", GEOMETRY->texture_count);
            ImGui::Checkbox("Use imported material colors", &MATERIAL_COLORS);
            ImGui::SliderFloat("Background", &ENVIRONMENT, 0.f, 1.f);
            if (ImGui::SliderFloat("Scene reflectivity", &REFLECTIVITY, 0.f, 1.f))
                COMPARISON.measured = false;
            ImGui::Checkbox("Rasterized primary visibility (full geometry)", &RASTER);
            ImGui::Checkbox("Rasterized cubemap capture", &RASTER_CAPTURE);
            ImGui::Checkbox("Parallax correction", &PARALLAX);
            ImGui::Checkbox("Override material roughness", &ROUGHNESS_OVERRIDE);
            ImGui::SliderFloat("Reflection roughness (override / cube preview)", &REFLECTION_ROUGHNESS, 0.f, 1.f);
            ImGui::Combo("Reflection view", &REFLECTION_MODE,
                "Unlit + filtered reflections\0Reflections only\0Unlit geometry\0Filtered radiance cube\0Cubemap radial depth\0Cubemap world normals\0Direct reflected radiance cube\0Independent direct lighting\0Depth GI + lit reflections\0Cosine IBL only\0Depth GI only (12 samples)\0Final reflected radiance cube\0Validated GI only (no fallback)\0Depth query coverage\0Probe selection\0Cubemap material albedo\0Cubemap mesh IDs\0Emissive source shadow cube\0Sky shadow maps\0");
            ImGui::SliderInt("Cubemap slot", &REFLECTION_SLOT, 0, 3);
            ImGui::SliderInt("Source mesh ID", &REFLECTION_MESH, 0, int(std::max(1u, GEOMETRY->mesh_count) - 1u));
            if (ImGui::Button("Assign mesh to selected cubemap")) { ASSIGN_ALL = false; ++ASSIGNMENT_SERIAL; }
            if (ImGui::Button("Assign all meshes to selected cubemap")) { ASSIGN_ALL = true; ++ASSIGNMENT_SERIAL; }
            ImGui::DragFloat3("Proxy box min", BOX_MIN[REFLECTION_SLOT], .1f);
            ImGui::DragFloat3("Proxy box max", BOX_MAX[REFLECTION_SLOT], .1f);
            if (ImGui::Button("Reset proxy to scene bounds"))
            {
                for (int a = 0; a < 3; ++a)
                {
                    BOX_MIN[REFLECTION_SLOT][a] = GEOMETRY->scene_min[a] - GEOMETRY->extent * .025f;
                    BOX_MAX[REFLECTION_SLOT][a] = GEOMETRY->scene_max[a] + GEOMETRY->extent * .025f;
                }
            }
            if (ImGui::Button("Capture at camera")) ++CAPTURE_SERIAL;
            if (ImGui::Button("Rebake selected cubemap")) ++REBAKE_SERIAL;
            ImGui::SameLine();
            if (ImGui::Button("Remove cubemap")) ++REMOVE_SERIAL;
            if (EXPERIMENTS.size() > 1)
            {
                auto &reflection = *EXPERIMENTS[1]->algorithm;
                auto p = reflection.probe_position(uint32_t(REFLECTION_SLOT));
                ImGui::Text("Capture origin: %.2f %.2f %.2f", p.x, p.y, p.z);
                ImGui::Text("Cubemaps: %u / %u | 256 x 256 x 6", reflection.ready_probes(), reflection.capacity_probes());
                ImGui::Text("GI ready: %u / %u", reflection.ready_gi(), reflection.ready_probes());
                ImGui::Text("Stage: %s | slot %u", reflection.bake_stage(),reflection.active_probe());
                if(reflection.baking()) ImGui::ProgressBar(std::clamp(reflection.bake_progress(),0.f,1.f),ImVec2(-1,0));
                if(ImGui::Button("Measure selected cube radiance"))
                    ENERGY_VALID=reflection.measure_energy(init::STREAM,uint32_t(REFLECTION_SLOT),ENERGY_STATS);
                if(ENERGY_VALID){
                    ImGui::Text("Samples %u | invalid %u",ENERGY_STATS.samples,ENERGY_STATS.invalid);
                    ImGui::Text("Direct mean / peak %.4g / %.4g",ENERGY_STATS.direct_mean,ENERGY_STATS.direct_peak);
                    ImGui::Text("Baked feedback mean / peak %.4g / %.4g",ENERGY_STATS.indirect_mean,ENERGY_STATS.indirect_peak);
                    ImGui::Text("Transport peak / bound %.4g / %.4g",ENERGY_STATS.transport_peak,ENERGY_STATS.transport_bound);
                    ImGui::Text("Bound violations: %u",ENERGY_STATS.bound_violations);
                }
                ImGui::TextUnformatted(reflection.baking() ? "Baking (direct lighting first)" : "Static captures ready");
                if (ImGui::CollapsingHeader("Stage timings"))
                {
                    ImGui::TextUnformatted(PROFILE ? "Isolated CPU + GPU (synchronized)" : "Bake completion latency (incl. queue)");
                    for (uint32_t i = 0; i < reflection.timing_count(); ++i)
                    {
                        double ms = reflection.timing_ms(i);
                        if (ms > 0.0) ImGui::Text("%s: %.3f ms", reflection.timing_name(i), ms);
                    }
                }
            }
            if (!NANITE_ERROR.empty())
                ImGui::TextWrapped("Raster fallback: %s", NANITE_ERROR.c_str());
            ImGui::SliderFloat("Exposure (EV)", &EXPOSURE, -8.f, 8.f);
            if (ImGui::CollapsingHeader("Reference tools"))
            {
                if(ImGui::Button("Configure diffuse reference comparison")){
                    SHOW_REFERENCE=true; REFERENCE.paused=false; REFLECTION_MODE=8; REFLECTIVITY=0.f;
                    GI_INTENSITY=1.f; REFERENCE.depth=GI_BOUNCES+2; AUTO_COMPARE=true;
                    COMPARISON.selected=EXPERIMENTS.size()>1?1:0; reset();
                }
                ImGui::Checkbox("Automatic energy comparison at target SPP", &AUTO_COMPARE);
                if(AUTO_COMPARE&&COMPARISON.measured)ImGui::Text("Reference-relative energy bias: %.2f%%",COMPARISON.metrics.relative_bias*100.0);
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
        if (!BOX_INITIALIZED)
        {
            for (int slot = 0; slot < 4; ++slot)
                for (int a = 0; a < 3; ++a)
                {
                    BOX_MIN[slot][a] = GEOMETRY->scene_min[a] - GEOMETRY->extent * .025f;
                    BOX_MAX[slot][a] = GEOMETRY->scene_max[a] + GEOMETRY->extent * .025f;
                }
            BOX_INITIALIZED = true;
        }
        auto forward = CAMERA->forward();
        auto right = CAMERA->right();

        return {
            CAMERA->pos, forward, right, cross3(right, forward),
            CAMERA->view().tan_half_fov_y, ENVIRONMENT,
            REVISION, FRAME, seed, static_cast<uint32_t>(REFERENCE.depth),
            REFLECTIVITY, RASTER, RASTER_CAPTURE, MATERIAL_COLORS, REFLECTION_ROUGHNESS, PARALLAX,
            uint32_t(REFLECTION_MODE), uint32_t(REFLECTION_SLOT), CAPTURE_SERIAL, REMOVE_SERIAL,
            luisa::make_float3(BOX_MIN[REFLECTION_SLOT][0], BOX_MIN[REFLECTION_SLOT][1], BOX_MIN[REFLECTION_SLOT][2]),
            luisa::make_float3(BOX_MAX[REFLECTION_SLOT][0], BOX_MAX[REFLECTION_SLOT][1], BOX_MAX[REFLECTION_SLOT][2]),
            ROUGHNESS_OVERRIDE, uint32_t(REFLECTION_MESH), ASSIGNMENT_SERIAL, REBAKE_SERIAL, ASSIGN_ALL, INITIAL_PROBE, LIGHT_ENVIRONMENT, GI_INTENSITY, uint32_t(GI_BOUNCES), BAKE_BUDGET, BAKE_PAUSED, PROFILE, AUTO_COVERAGE, COVERAGE_COUNT, COVERAGE_ORIGINS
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
                    input.tan_half_fov, spp, input.seed, input.max_depth, input.light_environment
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
                ImGui::TextUnformatted("No reflection experiment available.");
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
                    uint32_t display_mode=uint32_t(REFLECTION_MODE);
                    if(i==1 && display_mode==8u && experiment.algorithm->ready_gi()==0u)
                        display_mode=experiment.algorithm->ready_direct()?7u:2u;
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
        if(AUTO_COMPARE&&!COMPARISON.measured&&REFERENCE.spp>=uint32_t(REFERENCE.target)&&
            COMPARISON.selected>0&&REFLECTION_MODE==8&&REFLECTIVITY<=.0001f&&std::abs(GI_INTENSITY-1.f)<=.0001f){
            auto &candidate=*EXPERIMENTS[COMPARISON.selected];
            if(candidate.valid&&candidate.algorithm&&candidate.algorithm->ready_gi()>0u&&!candidate.algorithm->baking())compare(candidate);
        }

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

            if (COMPARISON.selected != 0 && (REFLECTION_MODE != 8 || REFLECTIVITY > .0001f || std::abs(GI_INTENSITY-1.f)>.0001f || !experiment.algorithm || experiment.algorithm->ready_gi()==0u))
                ImGui::TextWrapped("Use the complete GI mode, zero reflectivity, GI intensity 1 and a ready bake for the diffuse reference comparison.");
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
    // Fit the startup room proxy once from the original geometry. A missing
    // wall falls back to the scene bounds; this never runs during rendering.
    static float proxy_distance(const research::Geometry &geometry, research::V origin, int axis, float sign)
    {
        research::V direction{};
        direction[axis] = sign;
        float best = std::numeric_limits<float>::infinity();
        uint32_t node = 0u;
        while (node < geometry.nodes.size())
        {
            const auto &n = geometry.nodes[node];
            bool intersects = true;
            for (int a = 0; a < 3; ++a)
                if (a != axis)
                    intersects &= origin[a] >= n.lo[a] && origin[a] <= n.hi[a];
            float near_t = (n.lo[axis] - origin[axis]) * sign;
            float far_t = (n.hi[axis] - origin[axis]) * sign;
            if (near_t > far_t) std::swap(near_t, far_t);
            if (!intersects || far_t <= 0.f || near_t > best)
            {
                node = n.escape;
                continue;
            }
            if (!n.count) { ++node; continue; }
            for (uint32_t i = n.first; i < n.first + n.count; ++i)
            {
                const auto &t = geometry.triangles[i];
                auto e1 = research::sub(t.b, t.a), e2 = research::sub(t.c, t.a);
                auto q = research::cross(direction, e2);
                float det = research::dot(e1, q);
                if (std::abs(det) < 1e-12f) continue;
                auto d = research::sub(origin, t.a);
                auto h = research::cross(d, e1);
                float u = research::dot(d, q) / det;
                float v = research::dot(direction, h) / det;
                float distance = research::dot(e2, h) / det;
                if (u >= 0.f && v >= 0.f && u + v <= 1.f && distance > .0001f)
                    best = std::min(best, distance);
            }
            node = n.escape;
        }
        return best;
    }

    // Coverage planning is independent of the model name. Score stationary
    // positions by newly visible area-weighted representative surface points.
    static bool coverage_visible(const research::Geometry &g,research::V o,research::V target)
    {
        auto d=research::sub(target,o);
        float len=std::sqrt(research::dot(d,d));
        if(len<.01f)return false;
        d=research::scale(d,1.f/len);
        float far=std::max(0.f,len-std::max(.003f,len*.0002f));
        uint32_t node=0u;
        while(node<g.nodes.size()){
            const auto &n=g.nodes[node];float lo=0.f,hi=far;bool hit=true;
            for(int a=0;a<3;++a){
                if(std::abs(d[a])<1e-12f){hit&=o[a]>=n.lo[a]&&o[a]<=n.hi[a];continue;}
                float t0=(n.lo[a]-o[a])/d[a],t1=(n.hi[a]-o[a])/d[a];
                lo=std::max(lo,std::min(t0,t1));hi=std::min(hi,std::max(t0,t1));
            }
            if(!hit||hi<lo){node=n.escape;continue;}
            if(!n.count){++node;continue;}
            for(uint32_t i=n.first;i<n.first+n.count;++i){
                const auto &t=g.triangles[i];auto e1=research::sub(t.b,t.a),e2=research::sub(t.c,t.a);
                auto q=research::cross(d,e2);float det=research::dot(e1,q);
                if(std::abs(det)<1e-12f)continue;
                auto delta=research::sub(o,t.a),h=research::cross(delta,e1);
                float u=research::dot(delta,q)/det,v=research::dot(d,h)/det,t0=research::dot(e2,h)/det;
                if(u>=0.f&&v>=0.f&&u+v<=1.f&&t0>.0001f&&t0<far)return false;
            }
            node=n.escape;
        }
        return true;
    }

    static void plan_coverage(const research::Geometry &g,float extent)
    {
        using research::V;
        constexpr size_t N=192u;
        struct Target{V p,n;};
        std::vector<Target> targets;
        double area=0.0;
        auto triangle_area=[](const research::Triangle &t){
            auto n=research::cross(research::sub(t.b,t.a),research::sub(t.c,t.a));
            return .5*std::sqrt(double(research::dot(n,n)));
        };
        for(const auto &t:g.triangles)area+=triangle_area(t);
        if(!(area>0.0))return;
        double prefix=0.0;
        for(const auto &t:g.triangles){
            prefix+=triangle_area(t);
            while(targets.size()<N&&prefix>=area*(double(targets.size())+.5)/double(N)){
                auto n=research::cross(research::sub(t.b,t.a),research::sub(t.c,t.a));
                float l=std::sqrt(research::dot(n,n));
                if(l<=1e-12f)break;
                // Sample distinct barycentric points even when a large
                // triangle spans several area strata.
                unsigned k=unsigned(targets.size())+1u;
                auto radical=[](unsigned v,unsigned base){float r=0.f,f=1.f/float(base);while(v){r+=float(v%base)*f;v/=base;f/=float(base);}return r;};
                float u=std::sqrt(radical(k,2u)),v=radical(k,3u);
                auto point=research::add(t.a,research::add(research::scale(research::sub(t.b,t.a),u*(1.f-v)),research::scale(research::sub(t.c,t.a),u*v)));
                targets.push_back({point,research::scale(n,1.f/l)});
            }
        }
        if(targets.empty())return;
        auto p=::renderer::INITIAL_PROBE;
        V origin{p.x,p.y,p.z};
        std::vector<V> candidates;
        auto extent3=research::sub(g.hi,g.lo);
        float clearance=std::max(.03f,extent*.003f);
        // Sample multiple heights and both sides of the scene; reject
        // positions inside walls and positions exposed on too many axes.
        for(int z=0;z<3;++z)for(int y=0;y<4;++y)for(int x=0;x<5;++x){
            V q{g.lo[0]+extent3[0]*(float(x)+.5f)/5.f,
                g.lo[1]+extent3[1]*(float(y)+.5f)/4.f,
                g.lo[2]+extent3[2]*(float(z)+.5f)/3.f};
            int closed=0;bool clear=true;
            for(int a=0;a<3;++a)for(float sign:{-1.f,1.f}){
                float d=proxy_distance(g,q,a,sign);
                clear&=d>clearance;closed+=std::isfinite(d);
            }
            if(clear&&closed>=4&&proxy_distance(g,q,1,-1.f)<extent*.4f)candidates.push_back(q);
        }
        // Target-derived candidates help narrow corridors missed by the grid.
        for(size_t i=0;i<targets.size();i+=8){
            for(float sign:{-1.f,1.f}){
                auto q=research::add(targets[i].p,research::scale(targets[i].n,sign*std::max(.2f,extent*.025f)));
                bool inside=true;
                for(int a=0;a<3;++a)inside&=q[a]>g.lo[a]+clearance&&q[a]<g.hi[a]-clearance;
                if(!inside||!coverage_visible(g,q,targets[i].p))continue;
                int closed=0;bool clear=true;
                for(int a=0;a<3;++a)for(float side:{-1.f,1.f}){
                    float d=proxy_distance(g,q,a,side);clear&=d>clearance;closed+=std::isfinite(d);
                }
                if(clear&&closed>=4)candidates.push_back(q);
            }
        }
        // A visible target gets a quality score, not just a hit bit: oblique,
        // distant captures cover less useful angular area than nearby ones.
        auto score=[&](V q,const Target &t){
            auto delta=research::sub(q,t.p);float dist=std::sqrt(research::dot(delta,delta));
            if(dist<clearance||!coverage_visible(g,q,t.p))return 0.f;
            float facing=std::abs(research::dot(t.n,delta))/dist;
            return std::clamp(facing*extent/std::max(dist*3.f,clearance),0.f,1.f);
        };
        std::vector<float> covered(targets.size());
        for(size_t j=0;j<targets.size();++j)covered[j]=score(origin,targets[j]);
        std::vector<std::vector<float>> values(candidates.size(),std::vector<float>(targets.size()));
        for(size_t i=0;i<candidates.size();++i)for(size_t j=0;j<targets.size();++j)values[i][j]=score(candidates[i],targets[j]);
        ::renderer::COVERAGE_COUNT=0u;
        for(unsigned slot=0;slot<3u;++slot){
            size_t best=candidates.size();float gain=.25f;
            for(size_t i=0;i<candidates.size();++i){
                float sum=0.f;
                for(size_t j=0;j<targets.size();++j)sum+=std::max(0.f,values[i][j]-covered[j]);
                if(sum>gain){best=i;gain=sum;}
            }
            if(best==candidates.size())break;
            auto q=candidates[best];
            ::renderer::COVERAGE_ORIGINS[::renderer::COVERAGE_COUNT++]=luisa::make_float3(q[0],q[1],q[2]);
            for(size_t j=0;j<targets.size();++j)covered[j]=std::max(covered[j],values[best][j]);
        }
    }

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
            ::renderer::INITIAL_PROBE = (geometry.scene_min + geometry.scene_max) * .5f;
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
                ::renderer::INITIAL_PROBE.y = start.y;
                ::renderer::INITIAL_PROBE.z = start.z;
            }
            // Initialize before the first controls frame, not after user edits.
            for (int slot = 0; slot < 4; ++slot)
                for (int a = 0; a < 3; ++a)
                {
                    ::renderer::BOX_MIN[slot][a] = geometry.scene_min[a] - geometry.extent * .025f;
                    ::renderer::BOX_MAX[slot][a] = geometry.scene_max[a] + geometry.extent * .025f;
                }
            if (path.find("sponza") != std::string::npos && inside)
            {
                auto p = ::renderer::INITIAL_PROBE;
                research::V origin{p.x, p.y, p.z};
                float padding = std::max(.002f, geometry.extent * .0005f);
                for (int axis = 0; axis < 3; ++axis)
                {
                    float negative = proxy_distance(cpu_geometry, origin, axis, -1.f);
                    float positive = proxy_distance(cpu_geometry, origin, axis, 1.f);
                    // Reject a nearby ornament or a wall that excludes the test camera.
                    if (std::isfinite(negative) && negative > padding * 5.f &&
                        start[axis] >= p[axis] - negative - padding)
                        ::renderer::BOX_MIN[0][axis] = p[axis] - negative - padding;
                    if (std::isfinite(positive) && positive > padding * 5.f &&
                        start[axis] <= p[axis] + positive + padding)
                        ::renderer::BOX_MAX[0][axis] = p[axis] + positive + padding;
                }
            }
            plan_coverage(cpu_geometry,geometry.extent);
            ::renderer::BOX_INITIALIZED = true;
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
                    // Preserve exact unlit, depth and normal diagnostics. All
                    // physical radiance modes use the same HDR display as reference.
                    if_((mode==1u)|(mode==3u)|((mode>=6u)&(mode<=12u)),[&]{research::display(image,source,exposure);}).else_([&]{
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
