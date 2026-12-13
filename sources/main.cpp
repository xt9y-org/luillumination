#include "sources/init.h"
#include "sources/model.h"
#include "sources/cam.h"
#include "sources/experiment.h"
#include "sources/interactive_path.h"
#include "sources/research_metrics.h"
#include "sources/ray_benchmark.h"
#include <luisa/gui/imgui_window.h>
#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#include <imgui.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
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
    int depth = 3;
    bool paused = true;
    double milliseconds = 0.0;

} Reference;

typedef struct Experiment {
    std::string name;
    std::unique_ptr<research::Experiment> algorithm;
    lcompute::Image<float> image;
    Shader<lcompute::Image<float>, float> shader;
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
            env_uint("LUILLUMINATION_WIDTH", 640u, 16u, 3840u),
            env_uint("LUILLUMINATION_HEIGHT", 360u, 16u, 2160u)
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
    static research::SoftwareScene *SOFTWARE_GEOMETRY = nullptr;
    static nanite_scene_info SCENE_INFO{};
    static Camera *CAMERA = nullptr;
    static Reference REFERENCE;
    static std::vector<std::unique_ptr<Experiment>> EXPERIMENTS;
    static Comparison COMPARISON;

    static size_t TRIANGLES = 0, NODES = 0, UNSUPPORTED = 0;
    static uint32_t FRAME = 0, CHECK_SPP = 0;
    static uint64_t REVISION = 1, CACHE_EPOCH = 1;
    static constexpr uint32_t REFERENCE_SEED = 0x9d872b31u;
    static constexpr uint32_t CANDIDATE_SEED = 0x43f629adu;

    static bool SELF_CHECK = false;
    static bool RUN_EXPERIMENTS = true;
    static int CANDIDATE_SPP = 16, ACTIVE_SPP = 16;
    static bool DYNAMIC_BUDGET = false;
    static float TARGET_MS = 16.67f, SMOOTHED_MS = 0.f;
    static bool DENOISE = false, PROFILE_RAYS = false, WAVEFRONT = false;
    static bool HIERARCHICAL_LIGHTS = true, ADAPTIVE = false, REORDER = false, FUSED_WAVEFRONT = true, DENSE_WAVEFRONT = false;
    static bool SOLID_ANGLE = false, ENVIRONMENT_NEE = false;
    static bool FAST_RAW = true, PRIMARY_BEAMS = true;
    static int SAMPLE_GROUP_LIMIT = 4;
    static bool SURFACE_PROBES = false, PROBE_RECONSTRUCT = true;
    static bool SPLIT_PATH = true;
    static int SPLIT_SPP = 16;
    static bool PERFORMANCE_ONLY = true;
    static bool RESPONSIVE_SPLIT = true, GPU_PAUSED = false;
    static int REGION_SIDE = 32;
    static std::unique_ptr<research::InteractiveSplit> INTERACTIVE;
    static bool DEFERRED_PATH = false, RADIANCE_CACHE = false, COMPACT_BVH = false, RASTER_PRIMARY = false, VOXEL_DDA = false;
    static int DEFERRED_DIRECT = 2, DEFERRED_INDIRECT = 2, DIRECT_PROPOSALS = 4, DEFERRED_COVERAGE = 1;
    static bool NORMAL_LIGHTS = false, DEFERRED_ADAPTIVE = false, PACKET_SHADOWS = false, PERSISTENT_WAVEFRONT = false, FAR_CONES = false;
    static int PROBE_SPACING = 4, DIRECT_SPP = 4;
    static bool SHOW_NANITE = false;
    static bool CAMERA_HOVERED = false;
    static bool PROFILE = false;
    static float EXPOSURE = 0.0f;
    static float ERROR_GAIN = 2.0f;
    static float ENVIRONMENT = .3f;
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

    // Actual full-frame path tracing preset, not the navigation preview.
    static void performance_preset(int spp = 16)
    {
        PERFORMANCE_ONLY = true; REFERENCE.paused = true; RUN_EXPERIMENTS = true;
        RESPONSIVE_SPLIT = false;
        if (INTERACTIVE) INTERACTIVE->cancel();
        SELF_CHECK = SHOW_NANITE = PROFILE_RAYS = PROFILE = false;
        WAVEFRONT = DENOISE = ADAPTIVE = SOLID_ANGLE = ENVIRONMENT_NEE = false;
        DEFERRED_PATH = SURFACE_PROBES = RADIANCE_CACHE = FAR_CONES = RASTER_PRIMARY = false;
        SPLIT_PATH = FAST_RAW = PRIMARY_BEAMS = COMPACT_BVH = NORMAL_LIGHTS = HIERARCHICAL_LIGHTS = true;
        VOXEL_DDA = DYNAMIC_BUDGET = false;
        DIRECT_PROPOSALS = 2; SAMPLE_GROUP_LIMIT = 4;
        SPLIT_SPP = CANDIDATE_SPP = ACTIVE_SPP = spp;
        REFERENCE.depth = 3;
        reset();
    }

    static void update_camera()
    {
        if (!CAMERA_HOVERED) return;

        auto pos = CAMERA->pos;
        float yaw = CAMERA->yaw, pitch = CAMERA->pitch;

        CAMERA->update();

        if (ImGui::IsKeyDown(ImGuiKey_Space) && !ImGui::GetIO().WantTextInput)
            CAMERA->pos.y += CAMERA->radius * .35f * std::clamp(ImGui::GetIO().DeltaTime, 0.f, .1f);

        if (pos.x != CAMERA->pos.x || pos.y != CAMERA->pos.y ||
            pos.z != CAMERA->pos.z || yaw != CAMERA->yaw || pitch != CAMERA->pitch)
            reset();
    }

    static void controls()
    {
        ImGui::SetNextWindowPos({5, 345}, ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize({400, 370}, ImGuiCond_FirstUseEver);
        if (ImGui::Begin("Research controls"))
        {
            if (ImGui::Button(GPU_PAUSED ? "Resume rendering (F8)" : "Pause all rendering (F8)"))
                GPU_PAUSED = !GPU_PAUSED;
            ImGui::SameLine();
            if (ImGui::Button("Reset camera to spawn")) { CAMERA->reset_spawn(); reset(); }
            if (ImGui::Button("Frame model")) { CAMERA->frame_scene(); reset(); }
            if (ImGui::Checkbox("Responsive split scheduling", &RESPONSIVE_SPLIT))
            {
                if (INTERACTIVE) INTERACTIVE->cancel();
                reset();
            }
            if (RESPONSIVE_SPLIT)
            {
                ImGui::SliderInt("Render region edge (px)", &REGION_SIDE, 8, 64);
                ImGui::TextWrapped("One region per UI frame. Move camera for a geometry preview. Full image is published at the selected SPP; no image history.");
                if (!SPLIT_PATH || DEFERRED_PATH || WAVEFRONT || DENOISE || SURFACE_PROBES ||
                    ADAPTIVE || SOLID_ANGLE || ENVIRONMENT_NEE || REFERENCE.depth != 3 || PROFILE || PROFILE_RAYS)
                    ImGui::TextWrapped("Selected mode requires full-frame scheduling. Disable responsive scheduling to run it (may stall UI).");
                ImGui::TextWrapped("Reference rendering is paused in responsive mode. Disable responsive scheduling to compare live.");
            }
            else ImGui::TextWrapped("Full-frame scheduling can block input until GPU work finishes.");
            ImGui::TextWrapped("%s", init::MODEL_PATH);
            ImGui::Text("%u x %u | %.1f UI FPS",
                init::RESOLUTION.x, init::RESOLUTION.y, ImGui::GetIO().Framerate);
            ImGui::Text("Triangles: %zu | BVH nodes: %zu", TRIANGLES, NODES);
            ImGui::Text("Emitters: %u | GPU geometry: %.1f MiB",
                GEOMETRY->light_count, GEOMETRY->bytes / 1048576.0);
            ImGui::Text("Software BVH4: %u nodes | %.1f MiB",
                SOFTWARE_GEOMETRY->wide_count, SOFTWARE_GEOMETRY->bytes / 1048576.0);
            ImGui::Text("SAH build + upload: %.1f ms", SOFTWARE_GEOMETRY->build_ms);
            ImGui::Text("Triangle storage: %s | compact BVH8: %u nodes",
                SOFTWARE_GEOMETRY->instanced_vertices ? "shared mesh vertices" :
                (SOFTWARE_GEOMETRY->packed_vertices ? "lossless indexed" : "flat"), SOFTWARE_GEOMETRY->compact_count);
            if (SOFTWARE_GEOMETRY->instance_bvh.ready)
                ImGui::Text("Instance BVH: %u BLAS / %u instances | %.1f MiB extra",
                    SOFTWARE_GEOMETRY->instance_bvh.mesh_count, SOFTWARE_GEOMETRY->instance_bvh.instance_count,
                    SOFTWARE_GEOMETRY->instance_bvh.bytes / 1048576.0);
            ImGui::Text("Voxel grid: %s | empty-space skip: %s",
                SOFTWARE_GEOMETRY->voxel_ready ? "ready" : "BVH fallback",
                SOFTWARE_GEOMETRY->distance_skip ? "on" : "off");
            ImGui::Text("Reference: %u SPP | revision %llu",
                REFERENCE.spp, (unsigned long long)REVISION);

            if (UNSUPPORTED)
                ImGui::TextWrapped("Warning: %zu triangles use unsupported metallic/transparent materials.", UNSUPPORTED);

            if (ImGui::Checkbox("Candidate-only performance mode", &PERFORMANCE_ONLY))
            {
                if (PERFORMANCE_ONLY)
                {
                    REFERENCE.paused = true; SELF_CHECK = false; SHOW_NANITE = false;
                    PROFILE_RAYS = false; PROFILE = false; RUN_EXPERIMENTS = true;
                }
                SMOOTHED_MS = 0.f;
            }
            if (ImGui::Button("Full-resolution performance preset"))
                performance_preset();
            ImGui::Checkbox("Pause reference", &REFERENCE.paused);
            ImGui::Checkbox("Run realtime path tracer", &RUN_EXPERIMENTS);
            if (ImGui::Checkbox("Independent reference self-check", &SELF_CHECK))
            {
                CHECK_SPP = 0;
                EXPERIMENTS[0]->valid = false;
                COMPARISON.measured = false;
            }

            ImGui::SliderInt("Reference SPP target", &REFERENCE.target, 1, 16384);
            ImGui::SliderInt("Reference SPP per frame", &REFERENCE.per_frame, 1, 64);
            if (ImGui::SliderInt("Realtime SPP per frame", &CANDIDATE_SPP, 1, 64))
                COMPARISON.measured = false;
            if (ImGui::Checkbox("Spatial denoising (no history)", &DENOISE))
            {
                if (DENOISE) { WAVEFRONT = false; SPLIT_PATH = false; DEFERRED_PATH = false; SURFACE_PROBES = false; }
                COMPARISON.measured = false;
            }
            if (ImGui::Checkbox("Compact wavefront (raw only)", &WAVEFRONT))
            {
                if (WAVEFRONT) { DENOISE = false; ADAPTIVE = false; SPLIT_PATH = false; DEFERRED_PATH = false; SURFACE_PROBES = false; }
                COMPARISON.measured = false;
            }
            if (WAVEFRONT)
            {
                if (ImGui::Checkbox("Fixed-slot wavefront (no queue atomics)", &DENSE_WAVEFRONT))
                    COMPARISON.measured = false;
                if (!DENSE_WAVEFRONT && ImGui::Checkbox("Persistent GPU queue workers", &PERSISTENT_WAVEFRONT))
                    COMPARISON.measured = false;
                if (!DENSE_WAVEFRONT && ImGui::Checkbox("Sort wavefront rays (origin + direction)", &REORDER))
                    COMPARISON.measured = false;
                if (!DENSE_WAVEFRONT && ImGui::Checkbox("Fuse wavefront shadow queries", &FUSED_WAVEFRONT))
                    COMPARISON.measured = false;
                if (ImGui::Checkbox("Wavefront compressed BVH8", &COMPACT_BVH))
                    COMPARISON.measured = false;
                if (ImGui::Checkbox("Wavefront voxel DDA", &VOXEL_DDA))
                    COMPARISON.measured = false;
                if (!DENSE_WAVEFRONT && !FUSED_WAVEFRONT && !COMPACT_BVH && !VOXEL_DDA && !ENVIRONMENT_NEE)
                    if (ImGui::Checkbox("Four-ray shadow packets (BVH4)", &PACKET_SHADOWS))
                        COMPARISON.measured = false;
            }
            if (ImGui::Checkbox("Spatial light cache", &HIERARCHICAL_LIGHTS))
                COMPARISON.measured = false;
            if (ImGui::Checkbox("Deferred path lighting", &DEFERRED_PATH))
            {
                if (DEFERRED_PATH) { SURFACE_PROBES = false; SPLIT_PATH = false; DENOISE = false; WAVEFRONT = false; ADAPTIVE = false; SOLID_ANGLE = false; ENVIRONMENT_NEE = false; PROFILE_RAYS = false; }
                COMPARISON.measured = false;
            }
            if (DEFERRED_PATH)
            {
                if (ImGui::SliderInt("Deferred direct SPP", &DEFERRED_DIRECT, 1, 16))
                    COMPARISON.measured = false;
                if (ImGui::SliderInt("Deferred indirect SPP", &DEFERRED_INDIRECT, 1, 16))
                    COMPARISON.measured = false;
                if (ImGui::SliderInt("Primary coverage samples", &DEFERRED_COVERAGE, 1, 4))
                    COMPARISON.measured = false;
                if (ImGui::Checkbox("Adaptive direct samples (independent pilot)", &DEFERRED_ADAPTIVE))
                    COMPARISON.measured = false;
                if (ImGui::SliderInt("Direct light proposals / sample", &DIRECT_PROPOSALS, 1, 4))
                    COMPARISON.measured = false;
                if (ImGui::Checkbox("Normal-aware primary emitters", &NORMAL_LIGHTS))
                    COMPARISON.measured = false;
                if (ImGui::Checkbox("Tile raster primary visibility", &RASTER_PRIMARY))
                    COMPARISON.measured = false;
                if (ImGui::Checkbox("Exact voxel DDA (BVH fallback)", &VOXEL_DDA))
                    COMPARISON.measured = false;
                if (ImGui::Checkbox("Compressed BVH8 (experimental)", &COMPACT_BVH))
                    COMPARISON.measured = false;
                if (ImGui::Checkbox("World-space secondary radiance cache", &RADIANCE_CACHE))
                {
                    if (RADIANCE_CACHE) FAR_CONES = false;
                    COMPARISON.measured = false;
                }
                if (SOFTWARE_GEOMETRY->voxel_ready)
                {
                    if (ImGui::Checkbox("Far-field cones (approximate, experimental)", &FAR_CONES))
                    {
                        if (FAR_CONES) RADIANCE_CACHE = false;
                        COMPARISON.measured = false;
                    }
                }
                else FAR_CONES = false;
                ImGui::TextWrapped("Independent primary coverage samples; direct and indirect budgets apply to each. Optional cache reuses secondary lighting, not images.");
            }
            if (ImGui::Checkbox("Full-resolution split lighting", &SPLIT_PATH))
            {
                if (SPLIT_PATH) { DEFERRED_PATH = false; SURFACE_PROBES = false; DENOISE = false; WAVEFRONT = false; ADAPTIVE = false; SOLID_ANGLE = false; ENVIRONMENT_NEE = false; PROFILE_RAYS = false; }
                COMPARISON.measured = false;
            }
            if (SPLIT_PATH)
            {
                if (ImGui::SliderInt("Split samples / pixel", &SPLIT_SPP, 1, 16))
                    COMPARISON.measured = false;
                if (ImGui::Checkbox("Split compressed BVH8", &COMPACT_BVH))
                    COMPARISON.measured = false;
                if (ImGui::Checkbox("Split exact voxel DDA", &VOXEL_DDA))
                    COMPARISON.measured = false;
                if (ImGui::Checkbox("Split normal-aware emitters", &NORMAL_LIGHTS))
                    COMPARISON.measured = false;
                if (ImGui::SliderInt("Split light proposals", &DIRECT_PROPOSALS, 1, 4))
                    COMPARISON.measured = false;
            }
            if (ImGui::Checkbox("Surface probes (approximate GI)", &SURFACE_PROBES))
            {
                if (SURFACE_PROBES) { SPLIT_PATH = false; DEFERRED_PATH = false; WAVEFRONT = false; DENOISE = false; ADAPTIVE = false; SOLID_ANGLE = false; ENVIRONMENT_NEE = false; }
                COMPARISON.measured = false;
            }
            if (SURFACE_PROBES)
            {
                if (ImGui::SliderInt("Probe spacing (px)", &PROBE_SPACING, 2, 16))
                    COMPARISON.measured = false;
                if (ImGui::SliderInt("Direct samples / pixel", &DIRECT_SPP, 1, 16))
                    COMPARISON.measured = false;
                if (ImGui::Checkbox("Reconstruct probe lighting", &PROBE_RECONSTRUCT))
                    COMPARISON.measured = false;
                ImGui::TextWrapped("Full-resolution center visibility, fresh indirect paths per probe. Four light proposals per direct sample. Other tracing modes require probes off.");
            }
            if (ImGui::Checkbox("Fast raw kernel (3 bounces)", &FAST_RAW))
                COMPARISON.measured = false;
            if (FAST_RAW)
            {
                if (ImGui::Checkbox("Primary beam cache", &PRIMARY_BEAMS))
                    COMPARISON.measured = false;
                const char *group_names[] = {"1", "2", "4", "8", "16"};
                int group = SAMPLE_GROUP_LIMIT == 16 ? 4 : SAMPLE_GROUP_LIMIT == 8 ? 3 :
                    SAMPLE_GROUP_LIMIT == 4 ? 2 : SAMPLE_GROUP_LIMIT == 2 ? 1 : 0;
                if (ImGui::Combo("Sample group limit", &group, group_names, 5))
                {
                    SAMPLE_GROUP_LIMIT = 1 << group;
                    COMPARISON.measured = false;
                }
            }
            if (ImGui::Checkbox("Solid-angle emitter sampling", &SOLID_ANGLE))
            {
                if (SOLID_ANGLE) { SPLIT_PATH = false; DEFERRED_PATH = false; SURFACE_PROBES = false; }
                COMPARISON.measured = false;
            }
            if (ImGui::Checkbox("Environment NEE", &ENVIRONMENT_NEE))
            {
                if (ENVIRONMENT_NEE) { SPLIT_PATH = false; DEFERRED_PATH = false; SURFACE_PROBES = false; }
                COMPARISON.measured = false;
            }
            if (ImGui::Checkbox("Adaptive SPP budget (independent pilot)", &ADAPTIVE))
            {
                if (ADAPTIVE) { WAVEFRONT = false; SPLIT_PATH = false; DEFERRED_PATH = false; SURFACE_PROBES = false; }
                COMPARISON.measured = false;
            }
            if (ImGui::Checkbox("Dynamic frame-time budget", &DYNAMIC_BUDGET))
            {
                ACTIVE_SPP = CANDIDATE_SPP;
                SMOOTHED_MS = 0.f;
                COMPARISON.measured = false;
            }
            if (DYNAMIC_BUDGET)
            {
                ImGui::SliderFloat("Target frame time (ms)", &TARGET_MS, 8.f, 50.f);
                ImGui::Text("Active budget: %d / %d SPP", ACTIVE_SPP, CANDIDATE_SPP);
                if (!REFERENCE.paused || PROFILE || PROFILE_RAYS || SHOW_NANITE || SELF_CHECK)
                    ImGui::TextWrapped("Budget adjustment requires paused reference and diagnostics off.");
            }
            ImGui::Checkbox(DEFERRED_PATH ? "Read back cache counters (slow)" : "Read back ray counters (slow)", &PROFILE_RAYS);

            bool changed = ImGui::SliderInt("Maximum path depth", &REFERENCE.depth, 1, 64);
            bool lighting_changed = ImGui::SliderFloat("Environment radiance", &ENVIRONMENT, 0.f, 4.f);
            bool reset_requested = ImGui::Button("Reset reference and experiment");
            changed |= lighting_changed || reset_requested;
            if (lighting_changed || reset_requested) ++CACHE_EPOCH;
            if (changed)
            {
                if (REFERENCE.depth != 3) { SPLIT_PATH = false; DEFERRED_PATH = false; SURFACE_PROBES = false; }
                reset();
            }

            ImGui::SliderFloat("Exposure (EV)", &EXPOSURE, -8.f, 8.f);
            ImGui::SliderFloat("Error gain", &ERROR_GAIN, .1f, 32.f);
            ImGui::Checkbox("Nanite geometry preview", &SHOW_NANITE);

            if (ImGui::SliderFloat("Nanite LOD", &LOD, .5f, 16.f) && init::NANITE && init::NANITE->renderer)
                nanite_set_lod_pixels(init::NANITE->renderer, LOD);

            ImGui::Checkbox("Synchronous integrator timings", &PROFILE);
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
        if (ImGui::IsKeyPressed(ImGuiKey_F8, false)) GPU_PAUSED = !GPU_PAUSED;
        controls();
        if (RESPONSIVE_SPLIT) REFERENCE.paused = true;
        if (PERFORMANCE_ONLY)
        {
            REFERENCE.paused = true; SELF_CHECK = false; SHOW_NANITE = false;
            PROFILE_RAYS = false; PROFILE = false;
        }
        if (!DYNAMIC_BUDGET)
        {
            ACTIVE_SPP = CANDIDATE_SPP;
            SMOOTHED_MS = 0.f;
        }
        else
        {
            ACTIVE_SPP = std::clamp(ACTIVE_SPP, 1, CANDIDATE_SPP);
            if (RUN_EXPERIMENTS && REFERENCE.paused && !PROFILE && !PROFILE_RAYS && !SHOW_NANITE && !SELF_CHECK)
            {
                float ms = ImGui::GetIO().DeltaTime * 1000.f;
                if (ms > 0.f && ms < 1000.f)
                {
                    SMOOTHED_MS = SMOOTHED_MS > 0.f ? .85f * SMOOTHED_MS + .15f * ms : ms;
                    if (FRAME % 8u == 0u)
                    {
                        if (SMOOTHED_MS > TARGET_MS * 1.10f)
                            ACTIVE_SPP = std::max(1, int(float(ACTIVE_SPP) * std::clamp(TARGET_MS / SMOOTHED_MS, .5f, .95f)));
                        else if (SMOOTHED_MS < TARGET_MS * .85f)
                            ACTIVE_SPP = std::min(CANDIDATE_SPP, ACTIVE_SPP + 1);
                    }
                }
            }
        }
    }

    static research::Frame frame(uint32_t seed)
    {
        auto forward = CAMERA->forward();
        auto right = CAMERA->right();

        return {
            CAMERA->pos, forward, right, cross3(right, forward),
            CAMERA->view().tan_half_fov_y, ENVIRONMENT,
            REVISION, FRAME, seed, static_cast<uint32_t>(REFERENCE.depth),
            static_cast<uint32_t>(ACTIVE_SPP), DENOISE, PROFILE_RAYS, WAVEFRONT,
            HIERARCHICAL_LIGHTS, ADAPTIVE, REORDER, SOLID_ANGLE, ENVIRONMENT_NEE, PROFILE, FAST_RAW,
            PRIMARY_BEAMS, static_cast<uint32_t>(SAMPLE_GROUP_LIMIT), SURFACE_PROBES, PROBE_RECONSTRUCT,
            static_cast<uint32_t>(PROBE_SPACING), static_cast<uint32_t>(DIRECT_SPP),
            SPLIT_PATH, static_cast<uint32_t>(SPLIT_SPP), 3u, DEFERRED_PATH, RADIANCE_CACHE,
            static_cast<uint32_t>(DEFERRED_DIRECT), static_cast<uint32_t>(DEFERRED_INDIRECT), COMPACT_BVH, RASTER_PRIMARY, VOXEL_DDA, static_cast<uint32_t>(DIRECT_PROPOSALS), NORMAL_LIGHTS, FUSED_WAVEFRONT, DENSE_WAVEFRONT, DEFERRED_ADAPTIVE, PACKET_SHADOWS, PERSISTENT_WAVEFRONT, static_cast<uint32_t>(DEFERRED_COVERAGE), FAR_CONES, CACHE_EPOCH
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
        if (REFERENCE.paused || spp >= static_cast<uint32_t>(REFERENCE.target))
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

        if (GPU_PAUSED) return;

        if (RESPONSIVE_SPLIT && INTERACTIVE)
        {
            if (EXPERIMENTS.size() <= 1u) return;
            auto &experiment = *EXPERIMENTS[1];
            auto input = frame(CANDIDATE_SEED + 0x9e3779b9u);
            if (!research::InteractiveSplit::compatible(input))
            {
                INTERACTIVE->cancel(); experiment.valid = false;
                return;
            }
            if (RUN_EXPERIMENTS)
                experiment.valid = INTERACTIVE->step(init::STREAM, input, experiment.image,
                    static_cast<uint32_t>(REGION_SIDE));
            return;
        }

        path_trace(REFERENCE.image, REFERENCE.spp, REFERENCE_SEED, REFERENCE.milliseconds);

        if (SELF_CHECK)
        {
            auto &check = *EXPERIMENTS[0];
            path_trace(check.image, CHECK_SPP, CANDIDATE_SEED, check.milliseconds);
            check.valid = CHECK_SPP != 0;
        }

        for (size_t i = 1; RUN_EXPERIMENTS && i < EXPERIMENTS.size(); ++i)
        {
            auto &experiment = *EXPERIMENTS[i];

            timed(experiment.milliseconds, [&] {
                experiment.valid = experiment.algorithm->render(
                    init::STREAM, frame(CANDIDATE_SEED + uint32_t(i) * 0x9e3779b9u),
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
                ImGui::TextUnformatted("No experimental GI on main.");
            ImGui::End();
        }

        for (size_t i = 0; i < EXPERIMENTS.size(); ++i)
        {
            if (i == 0 && !SELF_CHECK) continue;

            auto &experiment = *EXPERIMENTS[i];
            auto &shader = experiment.shader;

            ImGui::SetNextWindowPos(i == 1 ? ImVec2(630, 5) : ImVec2(430, 355),
                ImGuiCond_FirstUseEver);
            ImGui::SetNextWindowSize({620, 335}, ImGuiCond_FirstUseEver);

            bool opened = ImGui::Begin(shader.name);
            CAMERA_HOVERED |= ImGui::IsWindowHovered();

            if (opened)
            {
                if (i == 1 && RESPONSIVE_SPLIT && INTERACTIVE)
                {
                    ImGui::Text("Responsive split | %u SPP target | no history", INTERACTIVE->samples());
                    ImGui::Text("Software | %u sample groups | %.1f MiB scratch",
                        INTERACTIVE->sample_groups(), INTERACTIVE->bytes() / 1048576.0);
                    if (GPU_PAUSED || !RUN_EXPERIMENTS) ImGui::TextUnformatted("Rendering paused.");
                    else if (!research::InteractiveSplit::compatible(frame(CANDIDATE_SEED)))
                        ImGui::TextUnformatted("Mode incompatible with responsive split scheduling.");
                    else
                    {
                        ImGui::Text("Regions: %u / %u", INTERACTIVE->completed_regions(), INTERACTIVE->total_regions());
                        if (INTERACTIVE->frame_ms() > 0.)
                            ImGui::Text("Last full-image build: %.1f ms (%.2f images/s, approx.)",
                                INTERACTIVE->frame_ms(), 1000. / INTERACTIVE->frame_ms());
                    }
                    if (experiment.valid)
                    {
                        init::STREAM << shader.dispatch(experiment.image, EXPOSURE);
                        image(shader);
                    }
                    else if (INTERACTIVE->has_preview())
                    {
                        ImGui::TextUnformatted("Navigation preview (geometry only; not path-traced lighting)");
                        INTERACTIVE->show_preview(init::STREAM, shader.viewport_image, EXPOSURE);
                        image(shader);
                    }
                    else ImGui::TextUnformatted("No current output.");
                    ImGui::End();
                    continue;
                }
                if (i == 0) ImGui::Text("%u independent SPP", CHECK_SPP);
                else if (experiment.valid)
                    ImGui::Text("%u %s/frame | no history%s", experiment.algorithm->samples(),
                        SURFACE_PROBES && REFERENCE.depth == 3 ? "paths/probe" : (ADAPTIVE ? "max SPP" : "SPP"),
                        RUN_EXPERIMENTS ? "" : " | paused");
                if (PROFILE) ImGui::Text("CPU+GPU: %.3f ms%s", experiment.milliseconds,
                    PROFILE_RAYS && i != 0 ? " (includes counters/readback)" : "");
                if (i != 0)
                {
                    bool deferred_active = DEFERRED_PATH && REFERENCE.depth == 3 && !SURFACE_PROBES &&
                        !WAVEFRONT && !DENOISE && !ADAPTIVE && !SOLID_ANGLE && !ENVIRONMENT_NEE;
                    bool split_active = !deferred_active && SPLIT_PATH && REFERENCE.depth == 3 && !SURFACE_PROBES &&
                        !WAVEFRONT && !DENOISE && !ADAPTIVE && !SOLID_ANGLE && !ENVIRONMENT_NEE;
                    ImGui::Text("Software | %s | %.1f MiB scratch",
                        SURFACE_PROBES && REFERENCE.depth == 3 ? "surface probes" :
                        (deferred_active ? (RADIANCE_CACHE ? "deferred + radiance cache" : (FAR_CONES ? "deferred + far-field cones" : "deferred exact lighting")) :
                        (split_active ? "full-resolution split" : (WAVEFRONT ? "wavefront" : (DENOISE ? "spatial denoise" : "raw HDR")))), experiment.algorithm->working_bytes() / 1048576.0);
                    if (SURFACE_PROBES && REFERENCE.depth == 3)
                        ImGui::Text("Probe spacing %d px | direct %d SPP", PROBE_SPACING, DIRECT_SPP);
                    else ImGui::Text("Sample groups: %u", experiment.algorithm->sample_groups());
                    if (PROFILE && experiment.valid)
                    {
                        auto ms = experiment.algorithm->pass_times();
                        if (deferred_active)
                            ImGui::Text("Visibility %.2f | direct %.2f | indirect %.2f | cache update %.2f ms", ms[0], ms[1], ms[2], ms[3]);
                        else ImGui::Text("Trace %.2f | filter %.2f | compose %.2f ms", ms[0], ms[1], ms[2]);
                        if ((FAST_RAW || split_active) && PRIMARY_BEAMS && !SURFACE_PROBES)
                            ImGui::Text("Primary beam rebuild %.2f ms | %u px tiles",
                                experiment.algorithm->cache_time(), experiment.algorithm->cache_tile_size());
                        if (PROFILE_RAYS) ImGui::Text("Counter readback %.2f ms", ms[3]);
                    }
                    if (PROFILE_RAYS && experiment.valid && deferred_active)
                    {
                        auto r = experiment.algorithm->radiance_cache_counts();
                        ImGui::Text("Secondary cache: %.1f%% hits (%llu / %llu)", r[0] + r[1] ? 100. * r[0] / (r[0] + r[1]) : 0.,
                            (unsigned long long)r[0], (unsigned long long)(r[0] + r[1]));
                    }
                    else if (PROFILE_RAYS && experiment.valid && !(SURFACE_PROBES && REFERENCE.depth == 3))
                    {
                        auto counts = experiment.algorithm->ray_counts();
                        ImGui::Text("Path %.2f M | shadow %.2f M",
                            counts[0] / 1e6, counts[1] / 1e6);
                        ImGui::Text("Boxes %.2f M | triangles %.2f M",
                            counts[2] / 1e6, counts[3] / 1e6);
                    }
                }

                if (experiment.valid)
                {
                    init::STREAM << shader.dispatch(experiment.image, EXPOSURE);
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

        COMPARISON.metrics = research::compare(reference.data(), candidate.data(), count, init::RESOLUTION.x);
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

            if (REFERENCE.spp && experiment.valid)
            {
                init::STREAM << shader.dispatch(REFERENCE.image, experiment.image, ERROR_GAIN);

                if (ImGui::Button("Measure current images"))
                    compare(experiment);

                if (COMPARISON.measured)
                {
                    auto &m = COMPARISON.metrics;
                    ImGui::Text("Measured frame %u | reference %u SPP", COMPARISON.frame, COMPARISON.spp);
                    ImGui::Text("RMSE %.6g | MSE %.6g", m.rmse, m.mse);
                    ImGui::Text("Relative RMSE %.3f%% | bias %.3f%%", m.relative_rmse * 100., m.relative_bias * 100.);
                    ImGui::Text("Gradient error %.2f%% | energy %.2f x", m.gradient_rmse * 100., m.gradient_energy_ratio);
                    ImGui::Text("16px block lighting error %.2f%%", m.block_rmse * 100.);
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
            research::Geometry geometry(data,
                env_uint("LUILLUMINATION_MAX_TRIANGLES", 4000000u, 1u, 10000000u));

            ::renderer::TRIANGLES = geometry.triangles.size();
            ::renderer::NODES = geometry.nodes.size();
            ::renderer::UNSUPPORTED = geometry.unsupported_material_triangles;

            auto &info = ::renderer::SCENE_INFO;
            std::copy(geometry.lo.begin(), geometry.lo.end(), info.bounds_min);
            std::copy(geometry.hi.begin(), geometry.hi.end(), info.bounds_max);

            ::renderer::GEOMETRY = new research::GpuScene(GPU, STREAM, geometry);
            ::renderer::SOFTWARE_GEOMETRY = new research::SoftwareScene(GPU, STREAM, geometry, &data);
        }

        ::renderer::CAMERA = new Camera(::renderer::SCENE_INFO);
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
        auto algorithms = research::make_experiments(GPU, *::renderer::SOFTWARE_GEOMETRY, RESOLUTION);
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

            experiment->shader = shader<lcompute::Image<float>, float>(
                experiment->name.c_str(), [](lcompute::ImageFloat image, lcompute::ImageFloat source, lcompute::Float exposure) {
                    research::display(image, source, exposure);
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
                auto view = CAMERA->view();
                auto &shader = init::SHADERS[1];

                model::check(nanite_render(init::NANITE->renderer, &view));
                init::STREAM << shader.dispatch();
                image(shader);

                if (FRAME % 4u == 0u)
                    model::check(nanite_service(init::NANITE->renderer));
            }
            else ImGui::TextWrapped("%s", NANITE_ERROR.c_str());
        }
        ImGui::End();
    }

    // Isolate candidate execution from reference, presentation, and debug
    // windows. Emit one line per configuration, never log inside a frame.
    static void benchmark(uint32_t samples)
    {
        auto &experiment = *EXPERIMENTS[1];
        auto input = frame(CANDIDATE_SEED + 0x9e3779b9u);
        input.max_depth = 3u;
        input.samples_per_frame = 16u;
        input.denoise = input.profile_rays = input.wavefront = input.adaptive = false;
        input.reorder = input.solid_angle = input.environment_nee = input.profile_time = false;
        input.fast_raw = input.hierarchical_lights = true;

        struct Case { const char *name; bool beams; uint32_t groups; bool rebuild; uint32_t spacing = 0u, spp = 16u, direct = 2u; bool reconstruct = true; bool split = false; uint32_t stage = 3u; bool deferred = false, cache = false, compact = false, raster = false, voxel = false; uint32_t proposals = 4u; bool oriented = false; bool wave = false, sort = false, fused = false, dense = false, deferred_adaptive = false, packet = false, persistent = false; uint32_t coverage = 1u; bool cones = false; };
        const Case cases[] = {
            {"full-bvh", false, 4u, false},
            {"beam-1", true, 1u, false},
            {"beam-4", true, 4u, false},
            {"beam-8", true, 8u, false},
            {"beam-rebuild", true, 4u, true},
            {"surface-2", false, 1u, false, 2u},
            {"surface-4", false, 1u, false, 4u},
            {"surface-8", false, 1u, false, 8u},
            {"surface-4-d4", false, 1u, false, 4u, 16u, 4u},
            {"surface-4-raw", false, 1u, false, 4u, 16u, 4u, false},
            {"exact-2spp", false, 2u, false, 0u, 2u},
            {"split-4", false, 4u, false, 0u, 4u, 2u, false, true},
            {"split-8", false, 4u, false, 0u, 8u, 2u, false, true},
            {"split-16", false, 4u, false, 0u, 16u, 2u, false, true},
            {"split-bvh8-16", false, 4u, false, 0u, 16u, 2u, false, true, 3u, false, false, true},
            {"split-normal-16", false, 4u, false, 0u, 16u, 2u, false, true, 3u, false, false, true, false, false, 1u, true},
            {"split-primary", false, 4u, false, 0u, 8u, 2u, false, true, 0u},
            {"split-direct", false, 4u, false, 0u, 8u, 2u, false, true, 1u},
            {"split-bounce1", false, 4u, false, 0u, 8u, 2u, false, true, 2u},
            {"split-beam8", true, 4u, false, 0u, 8u, 2u, false, true},
            {"split-beam-move", true, 4u, true, 0u, 8u, 2u, false, true},
            {"deferred-2", true, 1u, false, 0u, 2u, 2u, false, false, 3u, true, false},
            {"deferred-4", true, 1u, false, 0u, 4u, 4u, false, false, 3u, true, false},
            {"deferred-cache", true, 1u, false, 0u, 2u, 2u, false, false, 3u, true, true},
            {"deferred-bvh8", true, 1u, false, 0u, 2u, 2u, false, false, 3u, true, false, true},
            {"deferred-bvh8-cache", true, 1u, false, 0u, 2u, 2u, false, false, 3u, true, true, true},
            {"deferred-raster", true, 1u, false, 0u, 2u, 2u, false, false, 3u, true, false, false, true},
            {"deferred-raster-move", true, 1u, true, 0u, 2u, 2u, false, false, 3u, true, false, false, true},
            {"deferred-voxel", true, 1u, false, 0u, 2u, 2u, false, false, 3u, true, false, false, false, true},
            {"deferred-voxel8", true, 1u, false, 0u, 2u, 2u, false, false, 3u, true, false, true, false, true},
            {"deferred-normal1", true, 1u, false, 0u, 2u, 2u, false, false, 3u, true, false, false, false, false, 1u, true},
            {"deferred-normal2", true, 1u, false, 0u, 2u, 2u, false, false, 3u, true, false, false, false, false, 2u, true},
            {"wavefront-16", false, 1u, false, 0u, 16u, 2u, false, false, 3u, false, false, false, false, false, 4u, false, true, false, false},
            {"wavefront-fused16", false, 1u, false, 0u, 16u, 2u, false, false, 3u, false, false, false, false, false, 4u, false, true, false, true},
            {"wavefront-sorted16", false, 1u, false, 0u, 16u, 2u, false, false, 3u, false, false, false, false, false, 4u, false, true, true, true},
            {"wavefront-bvh8-16", false, 1u, false, 0u, 16u, 2u, false, false, 3u, false, false, true, false, false, 4u, false, true, true, true},
            {"wavefront-dense16", false, 1u, false, 0u, 16u, 2u, false, false, 3u, false, false, false, false, false, 4u, false, true, false, true, true},
            {"wavefront-dense8-bvh", false, 1u, false, 0u, 16u, 2u, false, false, 3u, false, false, true, false, false, 4u, false, true, false, true, true},
            {"wavefront-shadow-sort16", false, 1u, false, 0u, 16u, 2u, false, false, 3u, false, false, true, false, false, 4u, false, true, true, false},
            {"wavefront-packet16", false, 1u, false, 0u, 16u, 2u, false, false, 3u, false, false, false, false, false, 4u, false, true, true, false, false, false, true},
            {"wavefront-persistent16", false, 1u, false, 0u, 16u, 2u, false, false, 3u, false, false, true, false, false, 4u, false, true, false, true, false, false, false, true},
            {"deferred-direct16", true, 1u, false, 0u, 16u, 16u, false, false, 3u, true, false, true, false, false, 2u, true},
            {"deferred-adaptive16", true, 1u, false, 0u, 16u, 16u, false, false, 3u, true, false, true, false, false, 2u, true, false, false, false, false, true},
            {"deferred-coverage4", true, 1u, false, 0u, 4u, 4u, false, false, 3u, true, false, true, true, false, 2u, true, false, false, false, false, false, false, false, 4u},
            {"deferred-cones4", true, 1u, false, 0u, 4u, 4u, false, false, 3u, true, false, true, false, false, 2u, true, false, false, false, false, false, false, false, 1u, true}
        };
        auto size = experiment.image.size();
        std::printf("[path-bench] %ux%u, depth 3, software, %u measured frames/case\n",
            size.x, size.y, samples);
        uint32_t reference_spp = init::env_uint("LUILLUMINATION_BENCHMARK_REFERENCE_SPP", 0u, 0u, 4096u);
        std::vector<luisa::float4> truth, candidate;
        if (reference_spp)
        {
            truth.resize(size_t(size.x) * size.y);
            candidate.resize(truth.size());
            for (uint32_t i = 0u; i < reference_spp; ++i)
            {
                init::STREAM << init::PATH_SHADER(REFERENCE.image, input.position, input.forward,
                    input.right, input.up, input.tan_half_fov, i, REFERENCE_SEED,
                    input.max_depth, input.environment).dispatch(size);
                if ((i & 15u) == 15u) init::STREAM.synchronize();
            }
            init::STREAM << REFERENCE.image.copy_to(truth.data()) << lcompute::synchronize();
            std::printf("[path-bench] quality reference: %u SPP (finite-sample reference)\n", reference_spp);
        }
        const char *case_filter = std::getenv("LUILLUMINATION_BENCHMARK_CASE");
        uint32_t cache_warmup = init::env_uint("LUILLUMINATION_CACHE_WARMUP", 48u, 3u, 512u);
        for (uint32_t k = 0u; k < sizeof(cases) / sizeof(cases[0]); ++k)
        {
            const auto &test = cases[k];
            if (case_filter && *case_filter && std::string(test.name).find(case_filter) == std::string::npos) continue;
            input.primary_beams = test.beams;
            input.group_limit = test.groups;
            input.surface_probes = test.spacing != 0u;
            input.split_path = test.split;
            input.split_spp = test.spp;
            input.split_stage = test.stage;
            input.deferred = test.deferred;
            input.radiance_cache = test.cache;
            input.compact_bvh = test.compact;
            input.raster_primary = test.raster;
            input.voxel_dda = test.voxel;
            input.direct_proposals = test.proposals;
            input.normal_lights = test.oriented;
            input.wavefront = test.wave;
            input.reorder = test.sort;
            input.fused_wavefront = test.fused;
            input.dense_wavefront = test.dense;
            input.deferred_adaptive = test.deferred_adaptive;
            input.packet_shadows = test.packet;
            input.persistent_wavefront = test.persistent;
            input.deferred_coverage = test.coverage;
            input.far_cones = test.cones;
            input.cache_epoch = uint64_t(k) + 1u;
            if (test.cones && !SOFTWARE_GEOMETRY->voxel_ready) continue;
            input.deferred_direct = test.direct;
            input.deferred_indirect = test.spp;
            input.probe_spacing = test.spacing;
            input.direct_spp = test.direct;
            input.probe_reconstruct = test.reconstruct;
            input.samples_per_frame = test.spp;
            double quality_rmse = 0., quality_bias = 0., gradient = 0., energy = 0., block_error = 0.;
            size_t invalid = 0u, quality_count = 0u;
            std::vector<double> times;
            times.reserve(samples);
            uint32_t warmup = test.cache ? cache_warmup : 3u;
            for (uint32_t i = 0u; i < samples + warmup; ++i)
            {
                input.frame = i;
                input.revision = 1000000ull + uint64_t(k) * 10000ull + (test.rebuild ? i : 0u);
                init::STREAM.synchronize();
                auto start = std::chrono::steady_clock::now();
                experiment.algorithm->render(init::STREAM, input, experiment.image);
                init::STREAM.synchronize();
                auto end = std::chrono::steady_clock::now();
                if (i >= warmup)
                {
                    times.push_back(std::chrono::duration<double, std::milli>(end - start).count());
                    if (reference_spp && test.stage == 3u)
                    {
                        // Readback is intentionally outside the timing interval.
                        init::STREAM << experiment.image.copy_to(candidate.data()) << lcompute::synchronize();
                        auto m = research::compare(truth.data(), candidate.data(), truth.size(), size.x);
                        quality_rmse += m.relative_rmse;
                        quality_bias += m.relative_bias;
                        gradient += m.gradient_rmse; energy += m.gradient_energy_ratio; block_error += m.block_rmse;
                        invalid += m.invalid;
                        ++quality_count;
                    }
                }
            }
            double sum = 0.;
            for (double ms : times) sum += ms;
            std::sort(times.begin(), times.end());
            size_t p95 = (times.size() * 95u + 99u) / 100u - 1u;
            double median = times[times.size() / 2u];
            if (times.size() % 2u == 0u)
                median = .5 * (median + times[times.size() / 2u - 1u]);
            std::printf("[path-bench] %-14s samples=%u/%s direct=%u groups=%u mean=%.3f ms median=%.3f ms p95=%.3f ms equivalent=%.2f FPS",
                test.name, test.spp, test.spacing ? "probe" : (test.deferred ? "indirect" : "pixel"), (test.spacing || test.deferred) ? test.direct : test.spp,
                experiment.algorithm->sample_groups(), sum / times.size(),
                median, times[p95], 1000. * times.size() / sum);
            if (quality_count)
                std::printf(" relRMSE=%.3f%% bias=%.3f%% gradient=%.3f%% energy=%.3fx block16=%.3f%% invalid=%zu",
                    100. * quality_rmse / quality_count, 100. * quality_bias / quality_count,
                    100. * gradient / quality_count, energy / quality_count, 100. * block_error / quality_count, invalid);
            std::printf("\n");
            if (test.split)
            {
                // Diagnostic pass is outside all timing and quality intervals.
                input.profile_rays = true;
                experiment.algorithm->render(init::STREAM, input, experiment.image);
                auto r = experiment.algorithm->ray_counts();
                input.profile_rays = false;
                double rays = double(r[0] + r[1]);
                std::printf("[path-count] %-14s path=%llu shadow=%llu boxes=%llu triangles=%llu boxes/ray=%.2f tris/ray=%.2f\n",
                    test.name, (unsigned long long)r[0], (unsigned long long)r[1],
                    (unsigned long long)r[2], (unsigned long long)r[3],
                    rays ? r[2] / rays : 0., rays ? r[3] / rays : 0.);
            }
            if (test.deferred)
            {
                input.profile_time = true;
                input.profile_rays = false;
                experiment.algorithm->render(init::STREAM, input, experiment.image);
                auto ms = experiment.algorithm->pass_times();
                std::printf("[path-stage] %-14s primary=%.3f ms direct=%.3f ms indirect=%.3f ms update=%.3f ms beam=%.3f ms\n",
                    test.name, ms[0], ms[1], ms[2], ms[3], experiment.algorithm->cache_time());
                input.profile_time = false;
            }
            if (test.cache)
            {
                input.profile_rays = true;
                experiment.algorithm->render(init::STREAM, input, experiment.image);
                auto r = experiment.algorithm->radiance_cache_counts();
                input.profile_rays = false;
                std::printf("[path-cache] %-14s hits=%llu misses=%llu hit-rate=%.2f%% warmup=%u\n",
                    test.name, (unsigned long long)r[0], (unsigned long long)r[1],
                    r[0] + r[1] ? 100. * r[0] / (r[0] + r[1]) : 0., warmup);
            }
            std::fflush(stdout);
        }
        std::fflush(stdout);
    }

    static void imgui()
    {
        CAMERA_HOVERED = false;
        if (!PERFORMANCE_ONLY) reference();
        experiments();
        if (!PERFORMANCE_ONLY && !RESPONSIVE_SPLIT && !GPU_PAUSED) { error(); nanite(); }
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

        ::renderer::INTERACTIVE.reset();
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

        delete ::renderer::SOFTWARE_GEOMETRY;
        delete ::renderer::GEOMETRY;
        delete ::renderer::SCENE;
        delete ::renderer::CAMERA;
        delete WINDOW;

        WINDOW = nullptr;
        ::renderer::SOFTWARE_GEOMETRY = nullptr;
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
        if (uint32_t count = init::env_uint("LUILLUMINATION_RAY_BENCHMARK", 0u, 0u, 256u))
        {
            auto input = renderer::frame(0u);
            research::benchmark_queries(init::GPU, init::STREAM, *renderer::SOFTWARE_GEOMETRY,
                init::RESOLUTION, input.position, input.forward, input.right, input.up,
                input.tan_half_fov, count,
                init::env_uint("LUILLUMINATION_RAY_COUNT", 262144u, 1024u, 1048576u),
                init::env_uint("LUILLUMINATION_RAY_KIND", 3u, 0u, 3u));
            init::shutdown();
            return 0;
        }
        init::shaders();
        init::experiments();

        if (uint32_t count = init::env_uint("LUILLUMINATION_BENCHMARK", 0u, 0u, 256u))
        {
            renderer::benchmark(count);
            init::shutdown();
            return 0;
        }

        renderer::INTERACTIVE = std::make_unique<research::InteractiveSplit>(init::GPU,
            *renderer::SOFTWARE_GEOMETRY, init::RESOLUTION);

        if (init::env_uint("LUILLUMINATION_REALTIME", 0u, 0u, 1u))
        {
            renderer::performance_preset(int(init::env_uint("LUILLUMINATION_SPP", 16u, 1u, 16u)));
            renderer::COMPACT_BVH = init::env_uint("LUILLUMINATION_BVH8", 1u, 0u, 1u) != 0u;
            renderer::PRIMARY_BEAMS = init::env_uint("LUILLUMINATION_BEAMS", 1u, 0u, 1u) != 0u;
            renderer::NORMAL_LIGHTS = init::env_uint("LUILLUMINATION_NORMAL_LIGHTS", 1u, 0u, 1u) != 0u;
            renderer::VOXEL_DDA = init::env_uint("LUILLUMINATION_VOXEL_DDA", 0u, 0u, 1u) != 0u;
            renderer::DIRECT_PROPOSALS = int(init::env_uint("LUILLUMINATION_LIGHT_PROPOSALS", 2u, 1u, 4u));
            renderer::SAMPLE_GROUP_LIMIT = int(init::env_uint("LUILLUMINATION_SAMPLE_GROUPS", 4u, 1u, 16u));
        }
        renderer::GPU_PAUSED = init::env_uint("LUILLUMINATION_START_PAUSED", 0u, 0u, 1u) != 0u;

        while (!init::WINDOW->should_close())
        {
            init::WINDOW->prepare_frame();

            renderer::update();
            renderer::luisa();
            renderer::imgui();

            init::WINDOW->render_frame();
            // Bound queued work as well as dispatch size. At most one
            // responsive region and its GUI presentation may be in flight.
            // Never wait on an entire path-traced image in this mode.
            if (renderer::RESPONSIVE_SPLIT || renderer::GPU_PAUSED || renderer::PERFORMANCE_ONLY)
                init::STREAM.synchronize();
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
