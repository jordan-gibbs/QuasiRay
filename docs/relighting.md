# QuasiRay dynamic lighting

Try the [live demo](https://quasiray.pages.dev/). The 0.2 alpha adds an opt-in lighting path for moving lights and rigid objects. For local development, run `npm ci` and `npm run dev`, then open the [viewer](http://localhost:5173/examples/relighting/studio.html) on the port Vite prints.

- [Studio](https://quasiray.pages.dev/#studio) starts with a white light. Change its color, direction and brightness, or play the rotation. The default key dims when the first orb arrives. Use **Light** to bring it back up or reset the scene.
- [Dusk](https://quasiray.pages.dev/#dusk) opens with three bouncing lights. Pause them, drag one around the glass and look for the moving patch of light on the ground.
- [Daylight](https://quasiray.pages.dev/#daylight) opens on the same geometry. **Sun** changes direction, elevation, brightness and color. Switching between dusk and daylight preserves your view, orb positions and pause state.

Drag to orbit, Shift-drag to pan, and pinch or scroll to zoom. Tap an open surface to drop an orb, or choose **Orbs** and a color for the next drop. Up to three lights can be active at once. Use **T** for a trio, **F** to pause or resume, **C** to clear and **R** to reset.

Add `?stats` before the hash, as in [the court with statistics](https://quasiray.pages.dev/?stats#dusk), for the tier, display and trace sizes, average frame rate and 95th percentile interval between submitted frames. The window covers up to 180 visible frames and restarts on resize and visibility changes. The lab also has a [standalone court example](http://localhost:5173/examples/relighting/court.html).

| Dusk with orbs | Daylight without orbs |
| --- | --- |
| [![Dusk court](gallery/07-dusk-court.webp)](gallery/07-dusk-court.webp) | [![Daylight court](gallery/10-daylight-court.webp)](gallery/10-daylight-court.webp) |

The same camera and models under two different lighting setups, captured through the built SDK.

| Rotating key | Three bouncing lights |
| --- | --- |
| [![White studio key](gallery/09-studio-key.webp)](gallery/09-studio-key.webp) | [![Moving lights](gallery/08-fruit-studio.webp)](gallery/08-fruit-studio.webp) |

## Using the SDK

Set `lighting: 'dynamic'` when constructing the renderer. Use a Three.js point light and [setLightSphere](../src/sdk/setLightSphere.ts) for a visible source. The [SDK guide](sdk.md) has a complete loop. Move rigid objects by tagging roots with `userData.dynamicGI` before initialization. The SDK supports up to 15 moving roots and reads up to eight active lights.

The [world transport pass](../src/experiments/worldTransport.ts) stores 64 sampled directions per receiver. Moving lights change the light transported along these connections. Moving blockers update affected visibility. A receiver is a small patch of surface that samples incoming light.

In this branch, [rigid receivers](../src/experiments/mobileReceivers.ts) keep their coordinates relative to the object. They follow its transform and retain the same identity when it stops moving. Small triangles use a compact list of nearby patches. A lookup grid scaled to the mesh handles broad triangles and primary hits. Surface orientation and depth checks limit reuse across layers. This works even when the scene has no fixed floor or walls.

Mixed scenes add up to 384 rigid samples. Entirely movable scenes use up to 1,536 within the requested sample budget. Dense meshes can receive fewer samples to fit the allocation. Mirrors, glass and emitters can interact with the field but do not supply diffuse patches. The renderer uses live rays when no eligible receivers fit. Check `getStats().worldLighting` for the active path and link count.

On the first frame and when a surface comes into view, the [diffuse lighting filter](../src/experiments/shaders/svgfTemporal.wgsl) blends the current rays with the nearby receiver estimates. Under a broad sky, it gives more weight to current rays when several samples on the same surface agree. It keeps the usual receiver weight where samples are sparse or inconsistent and under a concentrated environment light. This uses the samples already available to the filter.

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
| [Fixture matrix](../tools/lighting-fixtures.mjs) | 25 variations of a common 384 × 256 setup at four quality tiers on each lighting path. Covers clear, tinted and frosted glass, rough and polished surfaces, textures, cutouts, skin, scale, up to eight lights and moving geometry |
| [Polished glass](../tools/sdk-matrix.mjs) | For clear, tinted, paired and moving glass on Ultra, compare a 51 × 51 region inside the sphere at startup and after motion. The report records mean absolute differences per RGB channel on a 0–255 scale. |
| [Frosted glass](../tools/sdk-frosted.mjs) | Check startup and post-motion drift across the visible glass, including its rim, in six moving views at 1280 × 720. |
| [Light-only step](../tools/sdk-matrix.mjs) | At fixed camera and geometry, change light power and color. First and later responses must both exceed three times the held-view change and the image must shift warmer |
| [Glass replay](../tools/sdk-optics.mjs) | Fresh tracing and cached tracing must match on each frame as lights, materials, glass, camera and path depth change |
| [Showcase](../tools/sdk-showcase.mjs) | 1920 × 1080 Ultra offscreen replay with a 640 × 360 ray grid. Camera orbit, moving studio key and three bouncing emitters in both scenes |

Run `npm run test:scans` to repeat the check of all 25 source glTF models in [one common rig](../tools/sdk-scans.mjs). This renders 40 frames per asset at 640 × 432 on High. It caps texture dimensions at 1024 pixels, keeps the camera fixed, moves one area light, then moves the model. It checks the mean RGB change in a central crop against a held view and saves a WebP contact sheet. The scans come from this repository. They are a material compatibility test, and the rig does not reproduce the original scene compositions.

Run `npm run test:gpu` for a shorter check. After a build, `node tools/sdk-matrix.mjs --sheet` saves an Ultra contact sheet. Add `--standard` for the standard path. `npm run test:showcase` saves ten WebP frames, including moving and held views. Run `node tools/sdk-showcase.mjs --preview --daylight` for a daylight orbit without orbs followed by the same courtyard with moving emitters. Use `REPLAY_FRAMES=360` for a longer replay. The optional `--pace` switch on `node tools/sdk-showcase.mjs` sleeps briefly while waiting for GPU completion to check sensitivity to Node's polling. Both timings include stalls and the final queue drain. Neither includes browser presentation.

Run [the eight-light check](../tools/sdk-emitters.mjs) with `node tools/sdk-emitters.mjs` after building the SDK. It switches point lights between sharp and soft shadows beside two rectangular lights. Two visibilities share a single texture channel. The test verifies that filtering a soft shadow leaves every hard sample intact, even when the sources share storage.

Run [the shadow isolation check](../tools/sdk-shadow-isolation.mjs) with `node tools/sdk-shadow-isolation.mjs`. Two 16-frame lamp sweeps start at the same sample index. One glass object stays outside the view on the left. The other moves off camera, either on the left or on the right. Both stay clear of the shadow being measured. The test verifies that the shadow responds to the lamp and stays stable between sweeps. `largeChanges` counts pre-filter visibility samples that differ by more than 0.10. `rgbChanges` counts output pixels where any channel changes by more than three 8-bit levels. Both counts include all 16 frame pairs. Set `QUASIRAY_REFERENCE` to a previous SDK entry to measure it alongside the current build.

To compare a previous package, unpack its SDK archive under `artifacts/` so it uses the same installed Three.js. Set `QUASIRAY_REFERENCE` to its extracted `package/index.js` for a single invocation of `node tools/sdk-matrix.mjs --standard --report`. Unset it before testing the candidate.

For an exact comparison against a compatible SDK, set `QUASIRAY_REFERENCE` to the previous entry and run `node tools/sdk-matrix.mjs --compare-motion`. Add `--standard` to repeat with standard lighting. Both builds run on the same device and use identical scene preparation. The runner checks the uncompressed display pixels by digest after every draw, including tier changes, the first moving frame and the light switch. It retains no frame files. This mode measures output consistency, so keep it separate from timing and contact sheet runs.

Use `node tools/sdk-matrix.mjs --compare-motion --lens` to exercise the depth-of-field path. The test sets a nonzero lens radius and checks that temporal lens sampling is active. It runs clear, tinted, paired, moving and frosted glass at all four tiers. Add `--standard` to repeat on the standard renderer.

In the standard renderer, the first draw after uploading solid glass with a pinhole camera propagates indirect light through the Gaussian cache twice before the visible solve. The cache samples 16 directions per surface point on the first two frames and eight thereafter. The dynamic renderer uses its existing links between surfaces. The glass test reports the difference between the first and seventh frames (`glassOpening`), then compares the last moving frame to the next draw (`glassNext`) and to the seventh held draw (`glassStop`). These measure settling. Accuracy against Cycles requires a separate reference.

### Profiling moving scans at 1080p

After building the SDK, run `node tools/sdk-scans.mjs --motion --sheet` for one asset at a time or `node tools/sdk-scans.mjs --groups --sheet` for scenes with multiple moving objects. Both use Ultra with 1920 × 1080 rendering and a 640 × 360 ray grid, the same texture size limit as the smaller check, and the [offscreen timer](../tools/measure-replay.mjs) used by the showcase. These modes require GPU timestamp queries.

The grouped replay interleaves sorted asset paths. With the current 25 models, five scenes each have five independent moving subjects, a moving glass sphere, two moving colored emitters and a swinging softbox. The final scene repeats the five highest-triangle subjects with an additional faceted glass object and moving sun. These are synthetic arrangements of the bundled scans. They test interaction between materials and lights on one rig.

The default is 30 warmup frames, 90 timed frames and 12 held frames per scene. Set `REPLAY_FRAMES` to change the timed length. The scripts write `artifacts/scans-motion.json` or `artifacts/scans-groups.json`. Set `QUASIRAY_REFERENCE` to an older SDK entry to generate a separate report ending in `-reference.json`. The optional sheet shows the last moving frame. Opening, moving and held image hashes are sampled outside the timer. Compare the same replay length and adapter.

For a frame-by-frame regression check, set `QUASIRAY_REFERENCE` to a separate previous SDK entry and run `node tools/sdk-scans.mjs --groups --compare-motion`. Omit `--groups` to test each asset individually. Both SDKs replay on the same device. The runner compares a SHA-256 digest of the uncompressed pixels after every draw, including the first 30 and the final 12. It stores only the reference digests in memory. Run timing and contact sheets separately because per-frame readback serializes GPU work.

- `fps` includes CPU submission, fence waits, host stalls and final queue drain. `late` counts wall intervals over 1/60 s. The optional `--pace` control includes its sleep time.
- Add `--poll-backoff` to a showcase or scan motion command on Node 24 to check for stalls from Dawn's event polling. While timing, the runner pauses the CPU for 100 microseconds per event-loop turn. This diagnostic consumes CPU and is mutually exclusive with `--pace`. It records the target delay and number of backoff ticks, keeps all queue waits in the measurement and leaves the SDK and browser unchanged. Compare the hashes, GPU times and wall intervals of the same run with and without this option.
- `measuredSpanMs` measures time from the first to the last GPU timestamp of each frame. Its `late` count includes samples over 1/60 s. Check `n` against `frames` before comparing percentiles.
- `completionMs` measures time between the last GPU timestamps of consecutive frames, including gaps between submissions. Missing timestamps break the sequence. A complete run of 180 frames has 179 intervals. Of those that exceed 1/60 s (`late`), `lateWithGap` counts the ones where the current frame's measured GPU work fit within the budget. A gap can have several causes. These offscreen measurements exclude presentation.
- `stop` measures mean absolute RGB change in a central crop between the last moving frame and the twelfth held frame, on a 0–255 scale. A small mean can hide a localized artifact.

Add `--settle` to either motion test for a longer stop. For example, run `node tools/sdk-scans.mjs --groups --settle --sheet`. The `-settle.json` report compares the last moving frame and held frames 1, 4 and 12 against held frame 36. Each `drift` entry includes the full-frame mean, rounded 99th percentile, number of pixels above 12 levels and the largest mean change on a grid of 16 × 16 blocks. Changes are absolute RGB differences averaged over the three channels, on a 0–255 scale. The last frame is a stability reference. An incorrect image that never changes will also score zero.

Run `node tools/sdk-scans.mjs --groups --glide` to look for flicker during slow movement. The camera, objects and lights advance together by 0.011% of the trajectory per draw, in three separate stretches. After 16 warm-up draws, each stretch uses 25 frames. For each interior frame, `mean` measures how far RGB channels go outside the interval between their two neighbors in time. `over12` counts pixel excursions above 12 levels across the 23 windows. `peak` locates the worst block and `travel` measures total image change between endpoints. Genuine moving highlights can also cause excursions. Compare the same trajectories and check that the image still responds. The `-glide.json` report contains no frames or timing results.

Add `--reverse` to `--groups --glide` to cross three different stretches in the opposite direction at 0.027% per draw. Each uses 10 warm-up draws and 19 measured frames. Compare the `-glide-reverse.json` report against a baseline with the same flags. The two paths cover different positions and numbers of frames.

Add `--settle` to either glide to hold the camera, objects and lights for 36 draws at the end of **each** stretch. Each curve's `drift` compares the final moving draw and held draws 1, 4 and 12 with draw 36. The intermediate draws also report excursions outside the range of the two endpoints. The report ends in `-glide-settle.json` or `-glide-reverse-settle.json`. Compare runs with identical flags because the extra draws advance the sampling sequence before the next stretch. Only summary measurements are saved.

An intermediate frame can briefly get brighter or darker than both endpoints. The held entries include `overshoot` to catch this. It measures how far each channel falls outside the range between the last moving frame and frame 36, using the same units and block sizes as `drift`. A gradual fade can have high drift and zero overshoot.

With `--sheet`, the extra PNG shows the last moving frame and held frames 1, 4, 12 and 36 in that order. Each row follows the patch with the largest change from frame 36 across all four comparisons. The coordinates can move between runs if the worst region changes. No raw frame sequence is written.

### Testing moving surfaces

Run `npm run test:rigid` for the [paired replay](../tools/sdk-rigid.mjs) and the scan suite with a movable floor and wall. The replay runs six 768 × 512 Ultra scenes twice. First the room is fixed, then every mesh can move. A blocker, object, camera and lights move together. After stopping, the key changes power and color in one frame. Finally the entire movable scene translates together with the lights and camera, so relative positions should stay the same.

- `stop` compares the last moving frame with the twelfth held frame. `settle` compares the first and twelfth frames after the light switch. Both use mean absolute RGB change on a 0–255 scale.
- `edgeRatio` compares signed contrast at the same strong edges in the two held frames. A value near 1 indicates similar contrast. This check can also respond to changed shadows or brightness.
- `translation` and `translationHeld` measure drift from the relit image during and after the shared translation. Sampling and reprojection can still produce differences.
- The contact sheet in `artifacts/rigid-transport/candidate.webp` shows the fixed room, movable room and first relit frame side by side. The adjacent JSON file contains per-case measurements. To compare a local build, set `QUASIRAY_REFERENCE` to its SDK entry file for a single run of `node tools/sdk-rigid.mjs --preview`.

For browser timing, run `npm run dev` and use the printed port. Open the [fixed shell](http://localhost:5173/tools/browser-replay.html?mixed), [movable shell](http://localhost:5173/tools/browser-replay.html?rigid), [daylight](http://localhost:5173/tools/browser-replay.html?daylight), [moving column](http://localhost:5173/tools/browser-replay.html?column) or [bouncing lights](http://localhost:5173/tools/browser-replay.html?lights) replay. The last two use a fixed camera. Keep one tab visible until the report appears. Hiding the tab during measurement invalidates the run.

The [five-scan replay](http://localhost:5173/tools/browser-replay.html?scans) uses the moving lights, camera and overlapping glass from the densest group in the scan test. It loads five local glTFs through the browser loader. Node caps source textures at 1024 pixels and the browser uses the original images. Compare performance within each host. Use the same host and loader for exact image comparisons.

The [changing lights replay](http://localhost:5173/tools/browser-replay.html?shadows) isolates startup and shadow updates on opaque geometry. The camera, subject and sun move while the number of spherical lights changes every 60 frames. It uses generated geometry with no model or environment downloads. Compare startup times on the same machine and separate cold launches from reloads that reuse compiled shaders. The SDK lifecycle test also checks that these edits use one contact shader prepared before the first draw.

The browser report separates scene setup (including local glTF loading), SDK initialization and the wait for the first completed GPU draw. The combined time starts after the test module loads. The replay also reports time from SDK initialization for comparison with earlier runs. If progress stalls, check the adapter and animation callback count. A browser can throttle callbacks even with an idle GPU. Compare the completed frame rate with the paused browser cadence and the GPU timings before attributing a slowdown to the renderer.

The 1080p replay records 360 submissions after 30 warmup frames. FPS includes the final queue drain. The first-frame timer starts before SDK initialization and excludes page and module downloads. After draining, the page stops rendering for 45 animation intervals to measure the browser’s own callback rate. Those intervals are excluded from FPS. A similar rate with and without rendering can indicate a scheduling limit. It does not prove the GPU could sustain a higher display rate.

To isolate the browser's animation cadence, append `&throughput` to the same replay URL. Try the [moving court](http://localhost:5173/tools/browser-replay.html?mixed&throughput) or [overlapping lenses](http://localhost:5173/tools/browser-replay.html?scans&throughput). After the last warmup draw completes, the benchmark submits the same poses as soon as the GPU queue has room, with at most two draws in flight. The reported rate counts completed draws per second including the final drain. Chrome can present fewer frames than it renders. Use the regular replay to check animation pacing.

If timestamp queries are available, the browser and `node tools/sdk-showcase.mjs --profile` use the same pass and completion statistics. The browser lists the five most expensive passes by median with their 95th percentiles. A late completion with a GPU span inside the 60 Hz budget includes a gap between instrumented spans. The gap can include other GPU work as well as waiting for the next submission.

The browser lists the three longest intervals between submissions, ending at the indicated frame (counted from zero). CPU time covers the preceding draw. The callback gap is the longest wait between animation callbacks in that interval, including callbacks that skipped a draw because both queue slots were full. Slot delay measures how long after the previous draw started that the browser reported a slot available. The GPU gap runs from the preceding frame’s last timestamp to this frame’s first. Long task shows the largest overlap with a browser-reported main thread task of at least 50 ms. These durations overlap. A dash means the data was unavailable. A long callback gap with an available slot and zero skips warrants investigating browser scheduling and presentation before changing the renderer’s queue depth.

Use `--lights`, `--column` or `--mixed` for a single dusk replay with 30 warmup frames and 360 timed frames. All three advance the same bouncing lights. The first keeps the camera and geometry still. The second moves an opaque column while holding the camera and glass still. The third moves the camera, column and glass along the [shared trajectory](../tools/court-motion.mjs). Compare opening, moving and held frame hashes on the same adapter. The offscreen runner reads the opening image after six frames and takes the other two samples outside the timing interval.

The profile reports `initMs` through SDK initialization and `firstFrameMs` through completion of the first submitted frame, both measured from the start of initialization. The original `prepMs` also includes scene creation and five more frames. In each timed replay, `passMs` reports the distribution for each recorded GPU pass. Explicit skips contribute zero. The sample count can fall below the frame count for optional passes and missed readbacks. Per-pass medians cannot be summed to recover a frame percentile. Use `measuredSpanMs` to see the GPU span and `betweenSpansMs` for gaps. `gcMs` is the time overlapping Node garbage collection, reported for the entire replay and for individual stalls. It can overlap GPU work and stays in the wall-clock frame times.

Run `node tools/sdk-showcase.mjs --startup` to time initialization and the opening frames. The report includes separate hashes of frames one and six. Add `--lights` for the court alone, `--daylight` for the same geometry in daylight or `--studio` for just the scanned models. Set `QUASIRAY_REFERENCE` to an earlier SDK entry to run its startup sequence. Use a fresh process per run, alternate builds and compare several runs on the same device. Driver caches can persist across processes.

The studio loads models during `init({ loadScene })`. Use `--serial-assets` for the original order. The reference loads models first by default. Pass `--async-scene` to exercise `loadScene` on both builds when the reference supports it. For the court, this option creates the rig ahead of time and attaches its contents inside the callback. If the geometry arrives before shared compilation finishes, the renderer queues just the trace pair selected by its materials. If shared compilation finishes first, the renderer starts the opaque pair during the remaining download. An incoming glass model still gets its full trace shaders before the first draw.

Compare `totalFirstMs` from the start of scene setup to the first GPU completion. This includes model loading in both orders. `firstFrameMs` starts at SDK initialization, so it excludes model loading in the sequential case. In the studio, `assetMs` measures model work including the collision tree. In the asynchronous court test, it covers the wait and attachment inside the callback. Set `ASSET_DELAY_MS=4000` to simulate a four-second delay before loading the studio models or attaching the court. Neither timing includes the pixel readback or the page download.

Dynamic startup warms the geometry pass with scene lights masked exactly as they are during a real draw. The pass restores each light's layer selection afterward. The lighting shaders evaluate those lights separately. The primary shadow sampler, reflected metal paths and glass visibility now reuse traversal loops across channels, bounce depths or sample pairs. The finite disk guide computes both opposite directions before entering one shared transmission loop. Moving the angle arithmetic into the loop can change floating-point rounding on moving shadows.

The SDK builds only the live display path. It retains all four tone maps, lens settings, exposure and dithering. The lab also builds the reference, split, error and diagnostic views. In the ray passes, each diffuse or reflected hit picks its cache support and material response separately. Hits that need direct lighting reuse one visibility loop per path type. This reduces repeated traversal code in the compiled shaders.

For soft point lights in glass scenes, the renderer tests the cone from a receiver to the light against one bound for static glass and one per visible rigid glass root. Keeping the roots separate prevents a large region of empty space between objects from switching to sampled transmission. Each root still encloses all its glass surfaces, so an object with distant glass parts can be conservative.

The GPU collects eligible opaque projections and transmission samples into separate lists. Each group of 64 threads can sample 21 glass connections, with three threads per connection and a fixed summation order. The lists reuse the previous frame's ReSTIR buffer after the current frame has read it and written fresh history to its partner. Only the counters need clearing. No CPU readback is required to launch the workers.

To compare every frame, set `QUASIRAY_REFERENCE` to an earlier SDK entry outside `dist-sdk` before running `node tools/sdk-showcase.mjs --compare-motion`. The runner uses both the court and the studio by default. Add `--lights`, `--column`, `--mixed` or `--daylight` to select a court replay. Set `REPLAY_FRAMES` to choose the length of each motion. Both builds render on the same device at 1080p Ultra. The runner compares a SHA-256 digest of each uncompressed output through initialization, warmup, movement and 24 stationary frames after each motion. It keeps only digests and reports the first mismatched scene, phase and frame. GPU readback changes frame pacing, so run the timing test separately. A match checks consistency with the earlier build. Use the Cycles replay to measure physical agreement.

### Thin surfaces during relighting

On thin geometry, only a few of the surrounding rays may hit the same surface. A single bright ray can then set a narrow range for the lighting estimate and force a valid previous value up to that range. During small glides, the temporal filter relaxes this limit and reduces the weight of the new sample on a matched surface with little support. Diffuse light and rough reflections use separate sample counts. The reflection correction respects the same confidence because it uses the same rays.

The extra history weight fades with motion and sample count. It is disabled for cuts, rejected reprojections, glass and mirrors. Check the peak blocks in both glide directions, then repeat with `--settle` to check for lag. Direct shadows use their own update.

### Diffuse lighting under rectangular emitters

Several screen samples can miss a bright panel in succession. Previously the diffuse filter faded out its world estimate after eight observations. A second fade applied only during motion, so releasing a light could change the balance again.

With rectangular emitters, the filter now retains 75% of the initial **weight** of the current world estimate after eight observations. This is a multiplier on the confidence of the estimate. Surface agreement, contact evidence and fresh rays still control how much that estimate contributes. The filter uses the same weighting rule during a glide and after release. Mature pixels can need extra receiver lookups under panel lighting.

To check this transition, run `node tools/sdk-scans.mjs --groups --settle` and `node tools/sdk-scans.mjs --groups --glide`. The first command measures the change from the last moving draw to the held pose. The second measures brief excursions during slow motion. For a separate accuracy check, use the Cycles comparisons below with `crossing --studio-hdri --area-key`. Compare both the motion replay and `--startup --settle --pose=35`. A small change on release can coexist with a weak response to the light.

### Following indirect shadows

For an opaque rigid object moving along a surface, the patch of reduced bounce light can move while the receiver stays still. The dynamic renderer projects the blocker’s displacement onto the receiver plane. It checks the previous frame for matching geometry, depth and normals at the displaced location. It applies that estimate to diffuse light and its moments. Direct shadows, specular reflections and the mesh itself retain their usual tests.

Motion away from a surface, conflicting motion nearby, large transform changes and missing samples reduce or eliminate this correction. The estimate uses the object’s bounds center, so a rotating or articulated shape can still leave residual error. No additional texture or ray pass is required.

On a rounded object resting on a plane, the lowest visible point can be well above the point of contact. The full-resolution lighting pass fits a local arc to nearby positions and normals. It also looks farther along the projected surface normal to catch contacts that extend beyond the immediate neighbors. The projected step scales with resolution and perspective. If both fits work, the stronger estimate sets a single limit on diffuse bounce light.

The estimate fades as the surface covers less of the receiving hemisphere or the second sample approaches a silhouette. Flat or concave surfaces, weak fits, changes in surface identity, emitters and transmissive blockers skip the adjustment. The method relies on visible geometry. It can miss contacts near the edge of the screen or behind another object.

Run `npm run test:rigid` to build the SDK and run the rigid motion tests, or `node tools/sdk-contact.mjs` after a build for just the 768 × 512 contact tests. The latter checks fast, slow and simultaneous motions. Only the mixed case sends light notifications. The test fails if at least 3% of pixels differ from the independently held pose by 10 or more levels on average across RGB. `drift` compares the last moving frame with the seventh held frame. `error` compares it with the same pose after a history reset and 48 fresh frames. `control` measures the next 12 held frames. Each reports mean absolute RGB error in 8-bit levels and the percentage of pixels with an average absolute channel difference of at least 10. To repeat with a previous build, set `QUASIRAY_REFERENCE` to its SDK entry file.

### Rough solid glass

Use the [frosted court replay](http://localhost:5173/tools/browser-replay.html?glass-roughness=0.32) for a moving camera, objects and lights. On any court replay, the `glass-roughness` query parameter accepts the same 0 to 1 range as the Cycles comparison.

With a pinhole camera, the renderer computes reflection and transmission weights for the current view on every draw. For rough solid glass it distributes four directions in the GGX distribution across neighboring pixels. The rear face rotates that pattern to sample another set of slopes. Each path estimates how much of a spherical emitter it sees, including partial coverage near the edge.

The existing wavelet passes combine those directions within a single frame. A material ID in the unused glass portion of the hit-distance channel tells the temporal filter to skip history for these paths. The refracted background can move independently of the glass. The spatial filter checks the material, rigid object, surface angle and depth, and limits the influence of very bright samples. Thin panes use separate sampling. Small highlights and steeply curved rims can still differ from Cycles, particularly when a lens occupies only a few pixels on the trace grid.

The table compares `10cf299` with this change on an RTX 5070 Ti. Each pair gives the previous and new mean absolute RGB error on visible glass, relative to the same 128-sample denoised Cycles images. Lower is closer. These are 960 × 540 Ultra dynamic renders. The first draw uses pose 6 without warmup. Live and held average six poses each. Change measures the error in the difference between successive live poses.

| Cycles replay arguments | First draw | Live | Change | Held |
| --- | ---: | ---: | ---: | ---: |
| `open --glass-roughness=0.145` | 11.97 → 5.99 | 9.25 → 5.73 | 6.29 → 2.72 | 8.58 → 5.73 |
| `open --glass-roughness=0.32 --studio-hdri --area-key` | 38.09 → 4.59 | 14.37 → 4.05 | 16.22 → 1.82 | 6.25 → 4.05 |
| `room --glass-roughness=0.4` | 15.34 → 6.33 | 7.88 → 7.73 | 10.48 → 6.24 | 5.76 → 7.73 |

The smaller lens in the enclosed room lost accuracy when held. The fixed samples softened bright reflections near the rim. These three cases informed the filter design, so they measure the tradeoff on those inputs only.

The [rough glass regression test](../tools/sdk-frosted.mjs) moves the camera, objects and lights over a checkerboard. A knot, stacked panes, a carafe, a crystal and two draw orders for a backed pane exercise different paths. At 1280 × 720 it measures only visible glass, including the rim. It compares the first and fifteenth draws, then the last moving draw with the next draw and with the same pose after 14 more draws. Each mean absolute RGB change must stay below one level and fewer than 1% of glass pixels may change by more than 12 levels. This checks stability and a visible motion response. Run `node tools/sdk-frosted.mjs` after the SDK build or include it in `npm run test:release`.

### Reusing optical intersections

In dynamic mode, a fixed view with centered native samples can reuse glass intersections while lights change. The renderer records up to four ray intersections per eligible pixel. Each hit retains the triangle, rigid instance, contact flag, distance and barycentric coordinates. The GPU shades the endpoints again with the current lighting. If the first light is a directional source with unchanged direction and radius, the renderer can also reuse that source's visibility at each endpoint.

The optical pass borrows the opaque sun history buffer. Each 8 × 8 tile with glass reserves five blocks for paths and endpoint visibility. Tiles that need a refined sun boundary can reserve a single block for the receiver, even if they also contain glass. A block holds one 16-byte record per pixel. The renderer rechecks the current shadow guide, light channel layout, sampling grid and caustic mode before reusing any boundary. It always evaluates moving local lights separately. A full buffer, a longer optical path or a moving view falls back to live traversal. Changing the projection, moving a glass object, rebuilding the scene or resetting history invalidates reuse. The separate caustic pass still responds to moving lights.

When only opaque objects move, the renderer tracks the rigid slots that changed since capture. A pixel can reuse a path if its center and four immediate neighbors show glass both at capture and now. For each cached ray segment, the GPU checks if its old hit moved, its endpoint involved a contact or any changed object's current bounds intersect the segment. On the first failed check it traces the rest of that pixel's path from there. A newly exposed pixel also traces fresh rays. Sun visibility updates throughout motion. The first still frame refreshes the pool, including any newly visible glass.

Both polished glass grids now estimate how much of a finite local light is visible at the reflected or refracted hit. Dim connections take one shadow ray. Brighter ones also test six points around the light, then six more if the first seven disagree. The sites stay fixed as the light moves. Visible spheres use the near surface as the end of each shadow ray. The shader evaluates the material response at the light center, so thin blockers between sites and narrow highlights can still differ from Cycles. Caustics use their own transport pass.

Direct shadows and binary visibility at glass endpoints share a local bound for each eligible rigid object. At scene preparation the renderer checks that every edge has an opposite partner, all faces contain the bounds center on the same side, and the triangles agree on whether they transmit light. It fits a pair of nested boxes or ellipsoids in that local frame. A segment that misses the outer volume skips the object. A segment that reaches the inner volume from outside has to cross the surface. A direct probe still sends glass crossings to the transmittance pass. All other cases test triangles, including segments entirely inside the outer volume, mixed materials, open meshes and objects over 65,536 faces. Closest hits, normals and refraction still come from triangles.

The trace uniform stores two four-component vectors per slot, 512 bytes for the 16 slots. Rigid motion reuses these bounds with the updated inverse transform. Replacing a scene clears unused slots. Face validation and the temporary adjacency tables only run during scene preparation.

Run `node tools/sdk-shadow-bounds.mjs` to compare the shader against exhaustive triangle tests on random finite segments. The checks exercise starts and ends inside the volumes, rays parallel to two axes, a box, stretched spheres and a faceted solid. On the RTX 5070 Ti the bounds decided 458,156 segments and left 64,717 to traversal. No decision disagreed with the triangle test. This distribution is synthetic.

Against `c5d6cca` at 1080p Ultra, median GPU time over 360 in-browser frames fell from 13.57 to 12.71 ms with bouncing lights and from 14.75 to 13.57 ms with the camera and objects moving as well. All 720 court samples stayed within 16.67 ms. Five scans with two overlapping lenses held at 15.14 ms median with 9 of 360 samples over budget. The browser scheduled about 57 callbacks per second even with rendering paused. First frame took 21.8 seconds on the initial court load. These numbers measure steady-state GPU work separately from startup and presentation.

The final highlight pass only reconstructs a metal highlight when the current pixel has a roughness tag in its four geometry samples. Without one it keeps the depth-resolved color. This prevents a neighboring surface from replacing a fully covered pixel near a bright reflection.

After building the SDK, run `node tools/sdk-optics.mjs` for the frame-by-frame check. Both runs use the same shaders by default. The control forces fresh intersections, clears the shadow bounds and traces against triangles. The test checks the packed slots on each scene change and retains only output hashes. The clear glass case moves two opaque boxes in front of and behind the lens, including hide and reveal events. The sequence also changes the sun radius, switches a local lamp between point, sphere and invisible finite source, varies its power and switches between one light and multiple lights while the camera holds still. Run `node tools/sdk-optics.mjs --shapes --sheet` for six more cases under moving lights and a contact sheet in `artifacts/optical-shapes.webp`. The last two put the glass exit face against an opaque backing with reversed insertion order. Add `--motion` and set `QUASIRAY_REFERENCE` to a previous SDK entry to check every moving frame against the earlier traversal.

At 1080p Ultra on the RTX 5070 Ti, median GPU time in the fixed-camera replay fell from 13.76 to 12.91 ms compared with `5bccd06`. The glass and shadow pass accounted for that change, from 2.43 to 1.57 ms. When the camera and objects moved together the cache was bypassed and the median stayed near 14.5 ms. Each run used 360 measured frames with `--profile`. Opening, moving and held image hashes matched between builds on both paths. GPU times exclude host stalls and browser presentation.

Use `--motion` on either glass replay to add 32 simultaneous camera, object and light updates to every scene. To check the candidate against a compatible earlier build, set `QUASIRAY_REFERENCE` to the earlier SDK entry. The control forces fresh traversal in the earlier build while the candidate uses its normal reuse decisions. The replay checks every frame and identifies the scene and frame on a mismatch.

Native glass detail depends on the approximate screen area of the frontmost polished glass. The renderer counts the visible interfaces on the ray grid before checking for reusable paths. Each sample contributes the number of render pixels in its cell. Offscreen or fully occluded objects cannot increase the count. Thin sheets and rough glass use their own paths. Up to 225,000 covered pixels get full detail, then the renderer blends toward the coarse result until the previous limit of a 670-pixel diameter disk. This estimates work from coverage. Expensive overlapping refractions can still take longer than a single interface with identical coverage.

When the native grid covers the entire glass result, the renderer also writes each aligned sample to the lower-resolution specular buffer. This avoids tracing the same interface twice and keeps usable light in the history for the next zoom. A separate pass still traces shadows through the glass. During the blend, both grids evaluate their own paths so the coarser estimate is available at full strength when needed. The GPU finishes the coverage count before either grid reads it.

Run `node tools/sdk-optics.mjs --coverage` to zoom through both thresholds at 1103 × 735. On selected frames a test shader checks the covered area and compares every shared specular sample with its native counterpart, including cells clipped by the image boundaries. The test also requires all three detail ranges, unchanged counts during lighting-only edits and identical pixels with fresh and reused paths. The demo never reads the counter back to the CPU.

### Caustics on curved and closely spaced surfaces

A photon that exits a lens deposits energy and an incoming direction on the surface it hits. The dynamic renderer looks up nearby cells using a mesh identifier as well as position and orientation. At a boundary between projections or depth slices, it blends the available estimates and their directions together. The blend favors brighter estimates. This is a reconstruction heuristic and can bias the result on dim surfaces.

The field lives in world space. The renderer compares the packed photon inputs bit for bit against the last submitted pass. A camera move, an exposure edit or a repeated light notification can reuse the field. A new light value, rigid transform, launch bound or photon budget rebuilds it in the same frame. Replacing the scene buffers invalidates it too. The fixed photon sequence has no frame history, so a held light does not need periodic refreshes.

The occupancy test tracks each signed projection and each grid separately. Its bins cover the filter footprint and the full depth range of a sloped surface. It shares the existing collision hints, so extra bits can only cause more work. The table address and the stored identity use different hashes. This keeps the photon budget and GPU buffer sizes unchanged. The renderer keeps one additional 2,880-byte CPU copy of the submitted inputs.

The opaque tag preserves the motion slot when rounded. Static meshes use IDs 1 through 2048. Within a moving root, the tag distinguishes the low six bits of the mesh ID. Subsurface materials carry their mesh ID in a separate channel. Overlapping surfaces on one mesh, repeated IDs in a moving group and instances sharing a mesh can still share light. The standard renderer and untagged static surfaces use the nearest projection and depth.

After building the SDK, run `node tools/sdk-receivers.mjs`. The test places opaque panels 4 mm apart under a glass lens. It reads the real raster tags, probes the photon field on both panels and checks continuity across a change of projection and both depth grids. It repeats with static panels, independent transforms, a shared transform and a subsurface material, including the first frame after each rebuild. It also checks reuse during camera motion and immediate updates after small light edits, object movement, budget changes and replacement of identical scene buffers.

### Checking rectangular lights and tinted shadows

For environment lighting, the dynamic renderer distributes samples across both axes of the HDRI lookup table. On a rough surface with few compatible reflection rays, a single sample can have zero measured variance. During a light glide, the filter reduces the influence of that estimate on a well-matched previous reflection. Fast camera motion, newly visible surfaces and abrupt light changes bypass this adjustment.

Dynamic lighting takes two complementary samples for each rectangular light with its own visibility channel. A fixed pattern distributes samples over neighboring pixels. Both points follow the same approximate distribution of incident light, using projected irradiance at the four corners. This gives the brighter side of a tilted panel more weight. The direct shadow filter combines samples on the same surface within the current frame. Moving a light or blocker updates the ray intersections immediately. The grouped channel for additional lights still uses the shared estimator.

A single panel can use all three color channels for tinted shadows. Multiple lights use scalar visibility per source. When a sample crosses glass, the renderer keeps the segment to the emitter for blocker tests and tracks the refracted direction for Fresnel losses and absorption. The distance correction assumes locally parallel interfaces. A curved lens can bend the actual path away from that segment. The separate caustic pass handles focused light.

`node tools/sdk-receivers.mjs` also measures direct visibility before exposure and display history. It moves a panel in twelve 0.4 mm steps, jumps it to a new position and holds it still. It compares the shadow, penumbra and fully lit strips with an independent 48 × 24 integration, first in air and then through a tinted pane. Three coincident red, green and blue panels repeat the test in air to check that each shadow channel updates on every frame.

### Inspecting wall lighting and the cover

Run `npm run test:walls` for fixed-camera 1280 × 720 replays with three bouncing lights and a moving sun. After building the SDK, use `node tools/sdk-walls.mjs --1080 --wide` for a larger view or add `--high` to compare tiers. The program samples 7 × 7 regions inside distant vertical surfaces. It excludes the projected paths of visible light spheres and records the largest channel difference between each frame and the midpoint of its two neighbors. Steady changes score near zero. Moving shadows can produce large values, so the daylight report also checks the sun visibility at the peak using CPU rays. `stop` measures change through 30 held frames and `response` measures the effect of the light movement.

The JSON reports are in `artifacts/walls/`. Add `--preview` to keep the peak, following, last moving and held frames. There are no per-frame files. Set `WALL_ID` to choose a run label and `QUASIRAY_REFERENCE` to compare the same path with another local SDK.

The hero and social card use a separate still capture. Run `node tools/sdk-cover.mjs` after building the SDK to reproduce them in `artifacts/cover/`. It renders the same court with a different camera and lighting, using nine subpixel projections at native ray resolution. Do not use this still to judge interactive frame rate.

### Measuring flicker and delay

In multi-light scenes with glass, the renderer can refine visibility across a spherical light's disk. During a continuous light edit the initial shadow rays keep their coordinates on that disk. Each cell still traces the current light position against the current scene. This keeps random changes to the input samples from switching which shadow edges get refined.

The first two shadow channels already cover every cell of the trace grid. The third usually samples opposite points on the disk at half the cells, alternating between frames. When that light moves and disk refinement is active, it takes one sample at every cell instead. This keeps the nominal number of primary rays the same and provides the refinement pass with a consistent grid. If a ray hits glass, the transmission pass uses the same disk coordinates. The usual sampling sequence resumes after the edit.

On a continuous light edit the renderer compares indirect light at matching surface samples in the current and previous lighting fields. Several nearby samples that change in the same direction can shift the pixel's color history immediately. The predictor caps the influence of any single path and reduces its weight when the samples disagree. A newly exposed rigid surface starts with its local lighting estimate. As it gathers reliable observations, those observations take over.

This prediction applies to diffuse bounce light where the same surface remains visible. Direct shadow visibility, reflections, refraction and abrupt light switches keep separate update rules. A fast moving light can still outrun the prediction.

Use `node tools/sdk-walls.mjs --dusk --checkpoints` to compare a 72-frame moving sequence with nine independently held light poses. Add `--room` for a separate colored interior, `--rigid` to put the entire shell in a movable root, or `--daylight` to exercise sun motion. Choose `WALL_ID` to retain separate runs.

The renderer finishes the continuous sequence before any hold. Each checkpoint renders 64 stationary frames. The report gives the mean and 99th percentile of absolute RGB error in display levels, the change from held frame 48 to 64, and the live offset with the smallest error. A positive offset means a later frame matched the requested lighting better. An offset of zero alone cannot exclude lag. The response magnitude, edge contrasts and visual playback matter too.

Use `--sweep --matched-samples` to repeat the hold at every position with the same starting sample index. Only the diagnostic holds reset that internal counter. The live sequence retains ordinary sampling. The sweep subtracts the stationary estimate at each pose before measuring frame-to-frame deviations from a linear change. `reference` measures the stationary sequence itself and `control` measures the residual change from frame 48 to 64. A large control score makes small differences inconclusive. The sweep keeps patch means in memory, with no full frame sequence on disk.

Run `node tools/sdk-walls.mjs --1080 --dusk --repeat` to play the same light positions again with a different sampling sequence, then in reverse. The `phase` result measures how much the forward repeats differ. The `back` result also includes light history from approaching a pose in the opposite direction. Both compare matching poses, report the worst patch and frame, and count individual channel differences over two display levels. Their `curvature` field scores sudden changes in that difference. A large reverse error can indicate delay. A small repeat error can still conceal a consistent bias, so check the held poses and Cycles too.

Add `--floor` to sample upward-facing surfaces such as floors, steps and block tops in place of distant walls. Moving shadows on those surfaces can produce large changes even with perfect sampling. Use the repeat comparisons to tell those changes apart from sampling noise.

Use `--staggered --floor --dusk --repeat` to stress overlapping shadows. This view looks diagonally across five staggered blocks in the enclosed room. The lamps are smaller, dimmer and move farther between frames. Check the worst excursion as well as counts and averages.

### Comparing with Blender Cycles

The optional [Cycles replay](../tools/sdk-cycles.mjs) uses Blender 4.5 in background mode. Install the tool dependencies and build the SDK first. Set `BLENDER_EXE` if Blender is outside the search path. `CYCLES_DEVICE` defaults to `CPU` and can select a configured Cycles backend such as `OPTIX`.

```sh
node tools/sdk-cycles.mjs open --generate
node tools/sdk-cycles.mjs open --preview
node tools/sdk-cycles.mjs open --rigid
node tools/sdk-cycles.mjs open --startup --pose=35
```

To compare rough glass with Cycles, add `--glass-roughness=0.32` to both generation and replay in `open`, `wide`, `gallery` or `room`. The value from 0 to 1 overrides the transmissive materials in both renderers. Each value gets a separate reference directory. Compare the first draw, live motion and held poses to catch both noise and excess blur.

Use `--startup` to upload a fixed reference pose before the first draw. Select pose 6 (default), 18, 27, 35, 51 or 70 with `--pose=`. The comparison scores draws 1, 2, 4, 6, 12, 24 and 64 against the same Cycles image with no warmup. The separate `drift` field compares the entire output with draw 64, including visible lamps. It reports mean absolute RGB change, the largest mean change in a 16 × 16 block and the count of pixels whose mean channel change exceeds 12 on the 0–255 scale. A stable image can still differ from the reference. The runner writes a JSON report and only saves the first and last images when you pass `--preview`.

Add `--settle` to `--startup` to check every draw through frame 64. `settling.worstStep` identifies the consecutive draws with the largest 16 × 16 block change. `settling.overshoot` measures each channel’s largest excursion outside its first-to-final range, so a brief flash between checkpoints still counts. Channels can peak at different times. These extra readbacks are for visual checks only. They keep running bounds in memory and write no frame sequence.

Choose `open`, `wide`, `gallery` or `room` for moving lights. Choose `contact` for three objects sliding, turning and lifting under a fixed sun. Choose `crossing` for the same motion under three moving colored lights at dusk. Both send the world matrices for each pose to Blender. After generation, add `--auto-motion` to the `contact` replay to test automatic detection of mesh motion without lighting notifications. The summary reports `ground` for mean absolute error on the visible floor and `groundChange` for error in lighting changes on ground pixels visible in both poses. The ground measurement excludes a two-pixel margin at object edges. `rim` reports the mean absolute RGB error on the floor in that margin where a neighboring sample belongs to a different rigid instance.

The wider shadow transition is scored on visible floor pixels within 14 pixels of the rim, excluding the rim itself. At the replay resolution of 960 × 540, this reaches about 16 pixels from the object. `band` gives mean absolute RGB error, `bandRms` emphasizes larger errors and a positive `bandBias` indicates excess brightness. `bandChange` compares changes in RGB against Cycles where the floor is visible outside the rim in both poses and in the band in either pose. This includes places where the object just arrived or moved away.

For these floor tests, `floorPattern` measures alternating error between neighboring shadow samples. The replay takes the signed mean RGB difference from Cycles at the secondary grid spacing, applies `[1, -2, 1] / 4` horizontally and vertically, and reports the RMS in 8-bit levels. All nine samples must be visible floor pixels outside the masked edges and lamps. A checkerboard of ±2 levels scores 2. A smooth ramp scores zero. Read it alongside `groundChange` and `rim` to catch lag and loss of contact detail.

Add `--studio-hdri` to both generation and replay to test a more concentrated light distribution. Both engines use the same 512 × 256 studio map at exposure 0.2. The sun, lamps and motion still come from the selected scene. The results go into a separate directory with a `-studio` suffix.

```sh
node tools/sdk-cycles.mjs crossing --studio-hdri --generate
node tools/sdk-cycles.mjs crossing --studio-hdri --preview
```

Add `--area-key` to both commands for a rectangular source in addition to the environment. It stays fixed while the other lights and objects follow the scene's trajectory. The SDK uses a 1.8 × 1.3 rectangle with radiance 6. Cycles uses an emitting plane with the same transform and front-face radiance. The plane transmits the background and casts no shadow. Results have a `-key` suffix.

Set `CYCLES_THREADS` to limit CPU rendering threads. Regenerate reference sets created with an earlier version of the Python script. The generator writes six 960 × 540 PNGs and a manifest under `artifacts/cycles/` per view. Each reference uses 128 samples, up to 18 bounces and Open Image Denoise. The helper verifies camera projection and uses a temporary EXR for one render at a time. The comparison checks the scene, reference script and PNG hashes before use. Set `QUASIRAY_REFERENCE` to select another built SDK and `REPLAY_LABEL` to keep distinct score files.

The SDK uses Ultra, fixed exposure, no bloom and no vignette. Both images use the same preview tone curve. Point lamps are invisible to primary camera rays in Cycles, so the score omits a padded projection of each luminous sphere in both images. Reflections and refractions remain in the comparison. The motion scores measure changes between consecutive selected poses on pixels present in both masks. `change` is absolute error in those RGB changes, `signal` is the corresponding Cycles change and `response` measures the projection of the SDK change onto the reference change. A value close to one indicates similar amplitude along that direction. `slope` measures the RMS difference in central image gradients. These diagnostics do not measure presentation speed.

For views with visible transmission, each scored frame also records the glass pixel count, mean absolute RGB error and RMS error. The mask uses the first visible surface and the same transmission threshold as the native glass shader. The summary averages `glassMae` over frames with glass and `glassChange` over consecutive poses with common glass pixels. These scores include the same lamp exclusions as the full frame. They isolate lighting seen through or reflected by glass from changes on nearby opaque surfaces.

In a local Ultra run with six moving-light poses per view, the finite emitter and highlight changes reduced the following errors against the same denoised Cycles frames. Values are absolute differences per RGB channel on a 0–255 scale, rounded to two decimals. The previous SDK was built from `4b25998`.

| View | Previous glass MAE | New glass MAE | Previous glass change error | New glass change error |
| --- | ---: | ---: | ---: | ---: |
| Open court | 5.17 | 4.88 | 3.13 | 2.66 |
| Gallery | 5.72 | 5.61 | 7.85 | 7.57 |
| Room | 2.81 | 2.74 | 2.46 | 2.35 |

The improvement is concentrated in glass. Full-frame MAE in the open court went from 3.171 to 3.151. These views are development fixtures. A lower change error measures agreement with the reference motion and does not rule out flicker between scored poses.

## Reading the results

`afterStop` is the mean absolute change per RGB channel on a 0–255 scale between the last moving frame and the seventh held frame. It includes residual lighting changes and changes in temporal reconstruction. A frozen, blurry or inaccurate frame can also score well. Inspect the images and the isolated light response alongside the metric. These checks do not measure distance to a Cycles reference or guarantee performance on another GPU.

## Motion checks for 0.2.0-alpha.2

This alpha updates moving shadows, glass, caustics and indirect light. To isolate the last filter change, we compared it with 5bebe96, the preceding build on the development branch. These measurements cover that change alone. Both SDKs used the same six scan groups at 1920 × 1080 on Ultra with a 640 × 360 trace grid.

| Camera, objects and lights moving together | Three-frame windows | Large excursions before | Large excursions after | Worst block before | Worst block after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forward glide | 414 | 82,315 | 40,173 | 9.596 | 8.337 |
| Reverse glide with stops | 306 | 92,787 | 59,891 | 10.332 | 10.332 |

The counts sum pixel excursions above 12 levels out of 255. Genuine motion can contribute, and a pixel can count more than once. Fine details seen through clear glass still shimmer. From the final moving draw to held draw 36, mean RGB drift fell from 0.3904 to 0.3846 on the reverse route and rose from 0.5994 to 0.6015 on the full-speed route.

In two 360-draw headless Chrome runs per case on an RTX 5070 Ti, the revised build averaged 70.2 completed draws/s in the mixed dusk court and 62.0 on five scans with two lenses. These use queue pacing. The regular scan replay averaged 57.2 fps with browser animation callbacks. Timing varies by machine and load. The [demo film](quasiray.mp4) uses fixed simulation steps and frame-by-frame capture.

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

An earlier release check repeated the default replay for 180 frames per workload after isolating the standard tier budgets. Court orbit and court lights averaged 57.2 and 54.6 FPS. Studio key and studio lights averaged 85.1 and 86.6 FPS. The worst interval was 331 ms in the court lights replay.

The desktop in-app browser reported about 57 FPS in each example over 180 submitted frames. At a 1920 × 1080 viewport its automatic Ultra budget selected a 1713 × 963 drawing buffer. Browser checks covered orbit, clearing, color changes, pausing, three lights, a rotating key light and a phone-width layout. A resized desktop window provides no evidence about mobile GPU performance. Test integrated graphics, actual phones and additional browser engines before making cross-device claims.
