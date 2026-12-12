# Luillumination

A shared LuisaCompute illumination research lab. **main contains no experimental GI algorithm.** It contains the reference integrator, geometry import, a Nanite preview, and an independent experiment/comparison host.

## Build and run

The build follows the existing Luisa project's C BuildSystem (cbuild) and pinned OpenUSD/LuisaCompute SDK scripts. You need the cbuild command, a C++20 compiler, CMake, Git, and a working Vulkan installation (MoltenVK on macOS).

```sh
git clone https://github.com/xt9y-org/luillumination.git
cd luillumination
c build run -- Sponza/NewSponza_Main_USD_Yup_003.usda
```

Sponza is the reference scene. Supply the USD model path as the executable's only argument. There is no built-in scene, default model path, or scene environment-variable fallback. The Sponza assets must be present locally. The initial resolution is 640x360; the window is 1280x720. Use WASD, right mouse look and Space to rise while hovering a render viewport. Independent reference self-check enables the error window without an experimental algorithm.

```sh
LUILLUMINATION_WIDTH=1280 LUILLUMINATION_HEIGHT=720 c build run -- Sponza/NewSponza_Main_USD_Yup_003.usda
```

The first build initializes only the LuisaCompute dependencies required by Vulkan, ImGui and the system STL, plus OpenUSD, then configures/builds the SDKs. Disabled HIPRT, TVM and other backend dependencies are not initialized or repaired. Do not use a plain recursive clone: LuisaCompute's pinned SPIRV-Headers fork is unavailable, so the build script redirects it to the Khronos repository without changing its pinned commit. macOS accepts LUISA_VULKAN_LIBRARY pointing to libMoltenVK.dylib.

## Research windows

- **Reference | Path tracing:** progressive floating-point radiance; one or more fresh samples per frame, configurable sample target, depth, and pause/reset.
- **Realtime | Experiment:** first registered experimental integrator, empty on main.
- **Comparison | ...:** independent additional algorithms, each with its own HDR image and history.
- **Error | Linear HDR:** selected candidate versus current reference; absolute-error heatmap, explicit readback of MSE/RMSE, normalized RMSE, signed RGB energy bias and nonfinite pixel count. No comparison across different camera/scene revisions.
- **Research controls:** synchronized camera, environment, exposure, reference sample budget, and optional synchronized CPU+GPU timing.
- **Nanite | Cluster visibility:** optional virtual-geometry preview from the same USD source geometry.

## Application conventions

Follow the existing Luisa project's main.cpp: PascalCase resource structs/classes, uppercase static namespace state, named init::shader() construction, static renderer functions, four-space indentation and braces on their own lines for functions and namespaces. Keep the main frame loop limited to prepare_frame, renderer update/dispatch/UI, and render_frame. Keep shared reference transport independent from algorithm branches.

## Branch policy

```sh
git switch main
git pull --ff-only
git switch -c research/restir-pt-enhanced
```

Implement integrators in separate headers or translation units and register them from sources/experiment.h. The first experiment is the realtime window; additional experiments are separate comparison windows. All use the same camera, resolution, source geometry and environment. Each owns its own history. Candidates must write linear HDR radiance, not exposure-adjusted or denoised display bytes. The reference must never read candidate output or experimental caches.

Do not change reference transport to improve the appearance or benchmark numbers of an experiment. Common infrastructure fixes can be promoted to main after validation. See [validation and limitations](docs/validation.md).

## Current status

Initial source implementation, **not yet compiled or GPU-validated**. The baseline uses original triangles and a software BVH, Lambertian reflection, two-sided triangle emission, next-event estimation, power-heuristic MIS, Russian roulette, constant environment radiance, and progressive FP32 accumulation. No temporal reuse, GI caches, reservoir sampling, denoising, or upscaling.

Nanite/OpenUSD were imported from xt9y/luisa main at 04c046c40a62d4753ff0ff9e38375792ebb5113f, rather than its experimental nanite-p0-runtime branch. The current exact-triangle reference flattens mesh instances and enforces a default limit of 4,000,000 triangles; it is not a large-world ray-streaming solution. The Nanite preview does not supply reference intersections. See docs/openusd.md for the inherited importer notes.
