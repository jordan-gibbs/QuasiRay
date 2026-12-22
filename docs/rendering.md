# How QuasiRay renders a frame

A camera orbit changes which surface you see and which way a reflection points. Most of the diffuse light falling on a stationary table stays put. QuasiRay treats those two kinds of change separately. That decision explains both the speed of an orbit and many of the artifacts you can encounter.

For the optional dynamic path, see [moving lights and persistent transport](relighting.md). The default SDK settings and kitchen continue to use standard lighting.

## Follow a frame through the code

| Stage | What happens | Start reading |
| --- | --- | --- |
| Scene upload | Sample the mesh surfaces, build a hierarchy of oriented Gaussian samples and index nearby samples in a spatial hash. Build a separate triangle acceleration structure and texture atlases for ray hits. | [Surface sampling](../src/proxy/meshToGaussianProxy.ts) · [Triangle data and atlases](../src/experiments/gpuSceneBvh.ts) |
| Visibility | Three.js rasterizes the jittered camera view. Multiple render targets store material properties, normals, emission and depth. The compute path reconstructs world positions using depth and the corresponding camera matrices. | [Hybrid pass](../src/pipelines/labPipelines.ts) · [Position reconstruction](../src/experiments/shaders/reconstructPos32.wgsl) |
| Light transport | Compute shaders walk the triangle hierarchy to test visibility. The surface cache accumulates indirect illumination. Reflections and glass also sample geometry and materials along secondary rays. | [Cache update](../src/experiments/shaders/updateSurfelCache.wgsl) · [Surface hits](../src/experiments/shaders/surfaceHit.wgsl) · [Glass](../src/experiments/shaders/glassTrace.wgsl) |
| Reuse | A scheduler selects work for stable regions. Temporal filtering combines compatible samples across frames. An edge-aware spatial filter reduces noise. | [Scheduler](../src/experiments/shaders/adaptiveSchedule.wgsl) · [Temporal filter](../src/experiments/shaders/svgfTemporal.wgsl) · [Spatial filter](../src/experiments/shaders/svgfAtrous.wgsl) |
| Display | Resolve the lighting and apply enabled effects such as subsurface scattering, exposure, focus and temporal reconstruction. Convert to the chosen display curve. | [Pass order and resources](../src/experiments/hybridGaussianPtEngine.ts) · [Display pass](../src/pipelines/labPipelines.ts) |

The Gaussian samples come from the input mesh. A scan, training pass or saved splat file is unnecessary. Rasterization determines primary visibility. The WGSL code performs ray traversal itself, so an application can use the browser's WebGPU API without a separate ray tracing extension.

The [opaque trace shader](../src/experiments/shaders/hybridTrace.wgsl) runs twice on the same scheduled pixels. The first dispatch traces reflections for both checkerboards. It stores each result at full precision in the first four values of the pixel’s pending GI reservoir. The second dispatch reads that result before writing the complete reservoir. It samples a diffuse bounce or an explicit light according to the scheduled job. Both stages derive the sample count from the same inputs. A miss, glass surface or reused history can skip reflection work because its lighting path never reads that temporary value.

The [SDK](../src/sdk/QuasiRayRenderer.ts), [kitchen](../src/showcaseMain.ts) and [lab](../src/main.ts) share the same hybrid engine, material pass, jitter and display pipeline. [Shared defaults](../src/pipelines/hybridSettings.ts) keep their starting settings aligned. The kitchen disables caustics and extra glass samples for its opaque subject. The lab also has comparison modes and scene-specific controls. Match lighting, camera, exposure, material preparation and quality before comparing images between the three.

## Loading a scene without spoiling the first frame

The [kitchen packer](../scripts/pack-kitchen.mjs) leaves the four foreground base-color images intact, reduces supporting maps and embeds each scan in one GLB. It averages linear radiance before encoding the smaller environment so a bright window retains its energy. The lab keeps the original sources. For close inspections of a sharp environment reflection, try the full HDRI before changing the shader.

[ShowcaseLoad](../src/showcaseLoad.ts) counts bytes while five models and the environment download. The renderer compiles pipelines concurrently. Finishing a download does not mean an interactive frame is ready. The demo waits for decoding, scene upload and several warmup frames. A one-time queue fence keeps the initial exposure transition out of view. Adding that same wait inside every animation frame would force the CPU to idle behind the GPU.

## Lessons from camera motion

**Give diffuse lighting and reflections different histories.** Repeatedly resampling an already converged diffuse field can make broad reflections drift. QuasiRay can hold that field stable while continuing to shade the camera-dependent view. Moving a light, blocker or participating particle can invalidate the assumption. For a light drag, use `notifyLightGliding()` as it moves and `notifyLightChanged()` at release.

**Check the last few pixels of an orbit.** Motion may appear to stop before a damped camera has settled. A hard transition to stationary filtering can produce a visible change in gloss. The renderer eases the reflection history back toward a stationary view. For a sudden camera cut, reset history explicitly.

**Keep the camera's unjittered projection.** The material pass jitters at the render resolution. Reconstructing with the wrong inverse matrix, leaving the view offset on the camera, or applying a second jitter in the application can make lettering and silhouettes swim. The shared pipeline restores the projection and view for controls and overlays.

## Work out which pixels cost time

- **Display** is the drawing buffer the user sees. In the SDK, your app controls device pixel ratio and canvas dimensions.
- **Render** is the raster and material pass. At 1920 × 1080, `tsr-quality` targets 1440 × 810 after warmup. `dlaa` keeps the native grid.
- **Trace** is the ray workload. A half-resolution tier can trace at 720 × 405 for that same 1440 × 810 material pass. The reservoir memory limit can force a smaller trace grid even on a high tier.

Read `gi.getStats().resolution` after several frames to see actual sizes. Sampling mode controls how often eligible pixels refresh. `sampling: 'full'` alone cannot force native resolution. Reducing the render size once caused the trace pass to cross a memory threshold and **increase** work. The engine now tests the reservoir limit against display size so this transition stays predictable.

Use `quality: 'balanced'` and a bounded canvas to start on a new device. Try `high` when reflections or contact detail are under-resolved. Try `tsr-balanced` when raster cost dominates. Give the governor time to settle and log the active tier with any measurement. GPU timings require device support. A frame rate by itself cannot tell you whether a change came from the renderer or a different pixel budget.

## Reproduce a rendering problem

1. Start Vite and open the [Cornell roughness test](http://localhost:5173/?mode=lab&scene=cornell-classic&tier=high&sampling=full&upscale=off&ae=off&bokeh=off). This fixes several variables that can hide the cause of a shading difference.
2. Compare the live result with a path-traced capture from the same camera. Let the reference accumulate and keep lights fixed. Check contact shadows, light leaking across walls and the widths of specular highlights separately.
3. Repeat with [temporal reconstruction](http://localhost:5173/?mode=lab&scene=cornell-classic&tier=high&sampling=full&upscale=tsr-quality&ae=off&bokeh=off). Orbit and stop. If a defect appears only in motion, inspect reprojection, view-dependent shading and history rejection before changing material parameters.
4. Enable automatic exposure and lens effects one at a time. A change in brightness or focus can look like a lighting error. Record the scene, preset, canvas size, tier and adapter when reporting it.

## Current limits

- The surface cache is sparse. Thin partitions, small contact gaps and large differences in scene scale can confuse nearby samples. Use the [thin-wall scene](http://localhost:5173/?mode=lab&scene=cornell-torture) to look for leaks.
- Secondary rays use bounded triangle and texture storage. The albedo atlas indexes up to 64 textures. Overflow can lose detail even when the raster view looks sharp. Check the triangle count and atlas dimensions before increasing ray counts.
- The SDK discovers up to eight supported analytic lights and up to fifteen moving rigid roots. Changes to vertex positions require a rebuild. Per-frame topology changes or a dense crowd of independently moving objects are poor fits.
- Transmissive surfaces, sharp caustics and newly visible regions can diverge from a converged path trace. The lab reference is useful for controlled comparisons. The optional [motion tool](../tools/motion.cjs) measures settling against the renderer's own held pose, which answers a different question.
