# Reference validation

The reference is the authority for comparing experimental estimators, but it is not yet a certified complete path tracer.

## Current transport contract

- World-space original triangles, two-sided surfaces, geometric normals.
- Linear RGB Lambertian BRDF, opaque materials, two-sided area emitters.
- Uniform emitter-triangle selection, uniform triangle-area sampling, conversion to solid-angle PDF.
- Cosine-weighted BSDF continuation, NEE, shadow visibility, power-heuristic MIS, compensated Russian roulette.
- Constant RGB-neutral environment, sampled by BSDF escape.
- Finite maximum depth; increasing the depth is required to assess truncation bias.
- FP32 accumulation and geometric ray offsets have finite precision limits.
- A single source scene is shared with the optional Nanite preview, but the reference never traces decimated/streamed visual LODs.

USD constant emissiveColor is imported from UsdPreviewSurface. Textures, USD light prims, transparency, dielectric and glossy BSDFs, directional normal maps and participating media are not implemented in the reference. Imported metallic and transparent materials are currently treated as opaque diffuse and reported in the UI. Do not use this baseline for general material-accuracy claims.

The exact-triangle BVH expands instances: LUILLUMINATION_MAX_TRIANGLES defaults to 1000000, can be raised to at most 10000000 at the operator's own memory risk. This cap is checked after USD import, so the USD importer itself may allocate significant memory for a large scene. Future work requires shared BLAS/TLAS, instance-aware materials and independent ray-tracing residency.

## Validation gate before ReSTIR research

1. Build on Windows/Vulkan and macOS/MoltenVK. Confirm Cornell renders and the GPU backend compiles all kernels.
2. Check camera resets, independent seed self-check, pause, depth changes, and zero-error comparison of identical HDR images.
3. Validate BVH intersections against brute-force intersections with random rays, edge cases, and transformed instances.
4. Compare Cornell against a trusted offline renderer using identical geometry/materials/emission/camera; verify convergence across seeds, energy and depth.
5. Add and independently validate physically based BSDFs, textures, normals, light import, and suitable reference scenes before claiming complete material support.
6. Measure synchronized integrator timings separately (CPU+GPU wall-clock, not GPU timestamps), then add native GPU timestamps for reliable profiling. Benchmark memory and traversal on both target GPUs; do not assume real-time performance.
7. For candidate research, freeze a high-SPP reference, keep camera/resolution/environment/transport contract fixed, and compare HDR MSE/RMSE, relative RMSE, bias, temporal stability, invalid pixels, and frame time. Repeat across independent seeds.
8. Add controlled moving-camera/geometry/lighting test cases before assessing temporal reuse.

The independent-reference self-check can reveal sampling variance and UI/comparison failures. It cannot detect errors shared by both runs and is not a substitute for an independent renderer.

## Branching

Create research/restir-pt-enhanced only after the required reference validation gate passes. Keep experiment resources isolated, and report a candidate invalid until it has written complete output for the current Frame revision.
