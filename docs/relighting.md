# QuasiRay dynamic lighting

The 0.2 alpha adds an opt-in lighting path for moving lights and rigid objects. Run `npm ci` and `npm run dev`, then open either example on the port Vite prints.

- [Dusk Court](http://localhost:5173/examples/relighting/court.html) starts with three moving lights. Pause them, orbit the glass, clear the lights and drop one beside the sphere. The bright patch on the floor should move as the light bounces.
- [Fruit Studio](http://localhost:5173/examples/relighting/studio.html) starts with an adjustable studio light. Rotate it and vary its power. Switch to balls to see the same scans under moving colored lights.

Add `?stats` to either URL for the tier, display and trace sizes, average frame rate and 95th percentile interval between submitted frames. The window covers up to 180 visible frames and restarts on resize and visibility changes. These examples build into the lab. The standalone kitchen build keeps its existing entry point.

The same camera and models under two different lighting setups, captured through the built SDK.

| Rotating key | Three bouncing lights |
| --- | --- |
| [![White studio key](gallery/09-studio-key.webp)](gallery/09-studio-key.webp) | [![Moving lights](gallery/08-fruit-studio.webp)](gallery/08-fruit-studio.webp) |

## Using the SDK

Set `lighting: 'dynamic'` when constructing the renderer. Use a Three.js point light and [setLightSphere](../src/sdk/setLightSphere.ts) for a visible source. The [SDK guide](sdk.md) has a complete loop. Move rigid objects by tagging roots with `userData.dynamicGI` before initialization. The SDK supports up to 15 moving roots and reads up to eight active lights.

The [world transport pass](../src/experiments/worldTransport.ts) stores 64 sampled directions per fixed receiver. Moving lights change the light transported along these connections. Moving blockers update affected visibility. Rigid roots are excluded from the fixed receivers. `getStats().worldLighting` reports a link count when this path is active. When the scene has no fixed receivers or the link storage exceeds its budget, it uses live rays. Check the first frame and several frames after stopping motion in both paths.

## Reproduce the checks

Use Node 24. The ordinary `npm run check` needs no GPU. It includes simulation and frame pacing tests as well as package, type, asset and build checks. For the full run use a native WebGPU adapter and install the extra tools once.

```sh
npm ci
npm ci --prefix tools
npm run test:release
```

The release run builds the SDK, exercises its original public example, switches reconstruction modes on a live renderer, tests both lighting modes, replays the two demos through the built package and tests each source glTF. Run one GPU process at a time. The suite keeps compact JSON reports and WebP previews in the ignored `artifacts/` directory. No raw frames are written.

| Workload | What it checks |
| --- | --- |
| [Lifecycle](../tools/sdk-lifecycle.mjs) | Seven reconstruction modes on two lighting paths, landscape and portrait buffers, odd widths, environment changes, light insertion and removal, hidden objects, tier changes and disposal |
| [Fixture matrix](../tools/lighting-fixtures.mjs) | 24 variations of a common 384 × 256 setup at four quality tiers on each lighting path. Covers glass, rough and polished surfaces, textures, cutouts, skin, scale, up to eight lights and moving geometry |
| [Light-only step](../tools/sdk-matrix.mjs) | At fixed camera and geometry, change light power and color. First and later responses must both exceed three times the held-view change and the image must shift warmer |
| [Showcase](../tools/sdk-showcase.mjs) | 1920 × 1080 Ultra offscreen replay with a 640 × 360 ray grid. Camera orbit, moving studio key and three bouncing emitters in both scenes |

Run `npm run test:scans` to repeat the check of all 25 source glTF models in [one common rig](../tools/sdk-scans.mjs). This renders 40 frames per asset at 640 × 432 on High. It caps texture dimensions at 1024 pixels, keeps the camera fixed, moves one area light, then moves the model. It checks the mean RGB change in a central crop against a held view and saves a WebP contact sheet. The scans come from this repository. They are a material compatibility test, and the rig does not reproduce the original scene compositions.

Run `npm run test:gpu` for a shorter check. After a build, `node tools/sdk-matrix.mjs --sheet` saves an Ultra contact sheet. Add `--standard` for the standard path. `npm run test:showcase` saves ten WebP frames, including moving and held views. Use `REPLAY_FRAMES=360` for a longer replay. The optional `--pace` switch on `node tools/sdk-showcase.mjs` sleeps briefly while waiting for GPU completion to check sensitivity to Node's polling. Both timings include stalls and the final queue drain. Neither includes browser presentation.

To compare a previous package, unpack its SDK archive under `artifacts/` so it uses the same installed Three.js. Set `QUASIRAY_REFERENCE` to its extracted `package/index.js` for a single invocation of `node tools/sdk-matrix.mjs --standard --report`. Unset it before testing the candidate.

## Reading the results

`afterStop` is the mean absolute change per RGB channel on a 0–255 scale between the last moving frame and the seventh held frame. It includes residual lighting changes and changes in temporal reconstruction. A frozen, blurry or inaccurate frame can also score well. Inspect the images and the isolated light response alongside the metric. These checks do not measure distance to a Cycles reference or guarantee performance on another GPU.

## Local validation of 0.2.0-alpha.1

Tested on Windows with an NVIDIA GeForce RTX 5070 Ti, driver 610.88, Node 24.11.1, Three.js 0.187.0 and Dawn through `webgpu` 0.6.2. The comparison uses 24 fixture variations at four fixed tiers. All rows use the same output size and camera path. Each lighting mode uses its own sampling and reconstruction defaults.

| Mean absolute change after stopping | 0.1 standard | 0.2 standard | 0.2 dynamic |
| --- | ---: | ---: | ---: |
| All 96 fixture and tier pairs | 3.641 | 3.005 | 1.277 |
| Clear, amber, paired and moving glass, 16 pairs | 6.738 | 6.182 | 0.522 |

Dynamic mode had lower post-stop change than 0.1 in all 96 pairs. In the separate light-only step, its first-frame response was at least 11.7 times the held-view change in every pair. The largest difference between the first and twelfth relit frames was 5.62 in an all-moving scene with no static receivers, compared with a maximum of 1.24 in the remaining cases. Treat the live-ray fallback as a separate quality target.

### 1080p replay

Each row covers 360 timed frames. The camera orbit includes three moving lights. The last two rows use the scanned fruit. The replay excludes model loading, shader preparation and readback. It allows two outstanding submissions and drains the last one. Display and render sizes are 1920 × 1080 with a 640 × 360 trace grid throughout.

| Workload | Default FPS | Default p95, ms | Paced polling FPS | Paced p95, ms |
| --- | ---: | ---: | ---: | ---: |
| Court orbit | 56.4 | 17.20 | 64.3 | 16.10 |
| Court lights | 56.3 | 17.57 | 63.8 | 16.11 |
| Studio key | 80.4 | 15.07 | 69.2 | 16.12 |
| Studio lights | 86.7 | 12.19 | 68.6 | 16.06 |

Both polling methods produced matching opening, moving and held frame hashes. The difference reflects sensitivity to the host loop. Even with paced polling each run had a long frame between 110 and 227 ms. Preparing the scenes through the first six frames took roughly 19–21 seconds per example. Profile startup and tail latency before promising a minimum frame rate.

The final release check repeated the default replay for 180 frames per workload after isolating the standard tier budgets. Court orbit and court lights averaged 57.2 and 54.6 FPS. Studio key and studio lights averaged 85.1 and 86.6 FPS. The worst interval was 331 ms in the court lights replay.

The desktop in-app browser reported about 57 FPS in each example over 180 submitted frames. At a 1920 × 1080 viewport its automatic Ultra budget selected a 1713 × 963 drawing buffer. Browser checks covered orbit, clearing, color changes, pausing, three lights, a rotating key light and a phone-width layout. A resized desktop window provides no evidence about mobile GPU performance. Test integrated graphics, actual phones and additional browser engines before making cross-device claims.
