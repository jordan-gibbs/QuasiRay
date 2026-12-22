# QuasiRay SDK

**Ray tracing approximation in your browser.**

QuasiRay is a real-time WebGPU renderer for Three.js. It traces rays against ordinary triangle meshes and uses **Gaussian splatting** to cache lighting on their surfaces. The SDK ships as an ES module with TypeScript declarations and embedded WGSL.

When you call `gi.init()`, QuasiRay generates oriented Gaussian splats from your meshes. Each splat stores an estimate of the light leaving a small patch of surface. You can use an ordinary Three.js scene or a GLB without training a model or loading a splat file.

On each `gi.render()` call, rasterization determines which surfaces are visible. The renderer traces rays for shadows, reflections and refraction, then blends nearby splats to estimate bounced light. Orbiting the camera changes the reflections while the lighting cache stays in place. Call `gi.rebuildScene()` when you add geometry or replace a material map. See [how QuasiRay renders a frame](https://github.com/jordan-gibbs/QuasiRay/blob/main/docs/rendering.md) for the individual passes.

## Install the local package

Download [quasiray-0.2.0-alpha.2.tgz](https://quasiray.pages.dev/quasiray-0.2.0-alpha.2.tgz) or build it from the [QuasiRay checkout](https://github.com/jordan-gibbs/QuasiRay) with Node 24. The renderer now accepts an optional `loadScene` callback during initialization, so model loading and shader compilation can overlap. Existing `await gi.init()` calls still work.

```sh
npm ci
npm run pack:sdk
```

Copy the resulting archive into a Vite app. From the app directory, substitute the actual archive name if the version has changed.

```sh
npm install ./quasiray-0.2.0-alpha.2.tgz three@0.187.0
npm install -D @types/three@0.186.0
```

The second command is for TypeScript. Use `moduleResolution: "bundler"` and include the DOM library. Import rendering classes from `three/webgpu` throughout the app. Keep one installed copy of Three.js so material and light type checks work across package boundaries. There is no dependency on the lab asset folder or a runtime shader loader.

## First frame

Put a `<canvas></canvas>` in the page. This example uses a procedural environment and creates its own mesh, so you can isolate setup issues before importing a model. Serve the app on localhost or HTTPS.

```ts
import * as THREE from 'three/webgpu';
import { QuasiRayRenderer } from 'quasiray';

const canvas = document.querySelector('canvas')!;
const renderer = new THREE.WebGPURenderer({ canvas, antialias: true });
renderer.setSize(800, 500);
const camera = new THREE.PerspectiveCamera(35, 800 / 500, 0.05, 50);
camera.position.set(0, 0, 3);
const scene = new THREE.Scene();
const material = new THREE.MeshStandardMaterial({
  color: 0x9b4934, roughness: 0.32,
});
const mesh = new THREE.Mesh(new THREE.SphereGeometry(0.6, 64, 32), material);
scene.add(mesh);

const gi = new QuasiRayRenderer(renderer, scene, camera, {
  quality: 'auto',
  hdri: 'studio',
  upscaleMode: 'tsr-quality',
});
await gi.init();
renderer.setAnimationLoop(() => gi.render());
```

Check `navigator.gpu` and handle a rejected `init()` in a production app. Initialization starts the Three.js renderer, compiles the compute pipelines, builds the scene acceleration structures and uploads the surface samples. When temporal upscaling is supported and enabled, initialization also waits for its pipelines so the opening frame uses the requested render grid. QuasiRay draws the whole frame. Call `gi.render()` once per animation frame, after controls and object updates. A second call to `renderer.render(scene, camera)` would overwrite that result.

For the full example with orbit controls, resizing and disposal, see [examples/basic/main.ts](https://github.com/jordan-gibbs/QuasiRay/blob/main/examples/basic/main.ts). Its relative import points at the SDK source in the checkout. Change that import to `'quasiray'` in your application.

## Move a light

For scenes with moving lights, add `lighting: 'dynamic'` to the constructor above and omit `upscaleMode` to use the native reconstruction path. Choose this before calling `init()`. The default `'standard'` mode keeps the original lighting path available.

The following code replaces the animation loop above. A finite light shines on the same mesh as it orbits. Its visible sphere has a radius in scene units. The light itself needs no mesh, dynamic tag or geometry rebuild.

```ts
import { setLightSphere } from 'quasiray';

const light = new THREE.PointLight(0xffbf76, 2);
setLightSphere(light, 0.09);
scene.add(light);
gi.notifyLightChanged();
renderer.setAnimationLoop(time => {
  const angle = time * 0.001;
  light.position.set(Math.sin(angle), 0.55, Math.cos(angle));
  gi.notifyLightGliding();
  gi.render();
});
```

Call `gi.notifyLightChanged()` once after stopping, removing or recoloring a light. `setLightSphere(light, 0)` restores an ordinary point light. The renderer reads up to eight active lights in scene traversal order. Dynamic mode caches connections on fixed surfaces and on eligible rigid meshes. An entirely movable scene can keep this cache. When there are no supported diffuse receivers or the allocation exceeds its limit, the renderer falls back to live rays. Check `gi.getStats().worldLighting` after rendering. `gaussiansL0` counts the uploaded surface samples, including those attached to rigid roots.

## Bring your own model

If your scene is already populated, use `await gi.init()`. For a GLB that still needs to download, use `await gi.init({ loadScene })` in the setup above with a loader like this one. QuasiRay starts preparing WebGPU pipelines while the loader adds geometry and maps to the same scene. The loader must resolve with visible triangles in the scene.

```ts
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

async function loadScene(target: THREE.Scene) {
  const { scene: model } = await new GLTFLoader().loadAsync('/models/chair.glb');
  target.add(model);
  const bounds = new THREE.Box3().setFromObject(model);
  const center = bounds.getCenter(new THREE.Vector3());
  const radius = Math.max(0.01, bounds.getBoundingSphere(new THREE.Sphere()).radius);
  camera.position.copy(center).addScaledVector(new THREE.Vector3(0, 0.4, 3.8), radius);
  camera.near = radius / 100;
  camera.far = radius * 100;
  camera.lookAt(center);
  camera.updateProjectionMatrix();
}
```

QuasiRay calls the first initialization request's loader once. Concurrent calls wait for the same initialization. Finish adding meshes and setting up materials before the loader resolves. The renderer then builds the acceleration structures and prepares the material passes for the loaded geometry. A rejected loader rejects initialization and disposes the SDK renderer. The application owns the scene and its assets.

If the SDK is already running, call `gi.rebuildScene()` after adding the model. Rebuilds extract geometry and textures on the CPU and upload new GPU data. Batch your edits. Keep camera motion in the render loop.

## Choose what to update

| Change | API |
| --- | --- |
| Orbit or zoom | Update camera or controls before `gi.render()`. The lighting cache stays resident. |
| Camera cut or a large projection jump | Call `gi.resetHistory()` to discard the old frame history. |
| Resize | Call `renderer.setSize(w, h)`, set `camera.aspect = w / h` and call `camera.updateProjectionMatrix()`. The SDK follows the drawing buffer. |
| Move a rigid object | Tag the root with `root.userData.dynamicGI = true` before initialization or pass `dynamicObjects: [root]`. The SDK detects matrix changes and refits the acceleration structure. |
| Add, remove or deform geometry, replace maps, change a baked material property | Call `gi.rebuildScene()` once the edit is complete. Moving vertices inside a skinned mesh differs from moving a rigid root. |
| Swap the whole scene | Call `gi.setScene(nextScene, [movingRoot])`. Omit the array for a static scene. The camera stays the same. Use `await gi.prepareScene()` after switching to prepare scene-specific pipelines before a visible frame. Dynamic lighting prepares shadow, caustic and reflection passes according to the uploaded materials. If the app frequently swaps materials, `gi.prepareScene({ allMaterials: true })` can warm the remaining variants in the background once the first scene is visible. It leaves the current scene intact and uses additional compilation time and memory. |
| Move a light continuously | Update the light and call `gi.notifyLightGliding()` during motion. |
| Toggle a light, change its color, or end a drag | Call `gi.notifyLightChanged()` so indirect lighting catches up. |
| Replace the environment | Use `await gi.setHdri('/light/studio.hdr')`. Pass `null` to clear the SDK environment. |

## Options and controls

| Option | Behavior |
| --- | --- |
| `quality` | `auto` by default. Use `gi.setQuality('eco' \| 'balanced' \| 'high' \| 'ultra' \| 'auto')` to change it. The tier controls trace work. Your app owns canvas size. |
| `upscaleMode` | Standard defaults to `tsr-quality` with sharpness 0.12. Dynamic defaults to `dlaa` with sharpness 0.42 and a trace grid one third of each render dimension. Other modes are `tsr-fine`, `tsr-balanced`, `tsr-perf`, `legacy-taa` and `off`. |
| `sampling` | `auto`, `full` or `adaptive`. Full refresh and native resolution are independent choices. |
| `proxyBudget` | Requested surface sample count. By default the initial tier chooses a budget. Larger values cost memory and update work. |
| `hdri`, `hdriExposure` | Use `studio`, `sunset`, `conservatory`, Radiance HDR bytes, a URL or parsed data. The environment multiplier starts at 1. |
| `toneMapping`, `autoExposure` | `preview` and automatic exposure by default. Other display curves are `agx`, `agx-neutral` and `aces`. `previewExposureEV` adjusts the preview in stops. |
| `dof` | For example, `{ lensRadius: 0.0023, autofocus: true, focusDistance: 1 }`. Radius and distance use scene units. For a fixed pixel aperture use `gi.setDof(3, 1)`. |
| `trackEnvironmentReflections` | Enabled by default. Keeps glossy reflections responsive during camera movement. |
| `onTierChange` | Receives the tier name, configuration and reason. Use the new pixel budget to resize the host canvas if needed. |

To rotate a panorama before upload, use `parseRadianceHDR(bytes, 'Window', Math.PI / 2)` from `quasiray` and pass the result to `setHdri`. A Three.js background texture alone does not populate the ray sampler. Cross-origin maps must allow the app to read their pixels.

`gi.focusAtNdc(x, y)` accepts normalized device coordinates from −1 to 1 with positive Y up. It returns camera-space depth or `null` on a miss. With autofocus enabled, set `gi.settings.afManualLockZ = 0` to release the lock. Use `gi.setBloom(strength, threshold)`, `gi.setLensOptics(vignette, chromaticAberration)` and `gi.setParticles({ mode: 'off' })` for optional effects.

## Inspect and release resources

`gi.getStats()` reports the adapter, tier, triangle count, surface samples, atlas dimensions and frame resolutions. Read `resolution` after the first frame. While temporal shaders warm up, the render width can equal the display width. GPU time requires timestamp support. `est3060Ms` is a modeled estimate and should never be reported as a measured benchmark.

On teardown, stop the loop and release resources in ownership order.

```ts
renderer.setAnimationLoop(null);
gi.dispose();
mesh.geometry.dispose();
material.dispose();
renderer.dispose();
```

Dispose any controls and textures your application created too. The original `GaussianGIRenderer`, `GaussianGIOptions` and `GaussianGIStats` exports remain aliases for existing consumers.
