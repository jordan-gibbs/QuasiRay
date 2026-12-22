# QuasiRay

**Ray tracing approximation in your browser.**

QuasiRay is a real-time WebGPU renderer for Three.js. It traces rays against ordinary triangle meshes and uses **Gaussian splatting** to cache lighting on their surfaces. As you move the camera, the renderer reuses that light while updating reflections for the new view.

[![QuasiRay. Ray tracing approximation in your browser. Pink and cyan orbs illuminate a glass sphere at dusk.](docs/hero.png)](https://quasiray.pages.dev/#dusk)

[Live lighting demo](https://quasiray.pages.dev/) · [Watch the 18-second demo](https://quasiray.pages.dev/quasiray.mp4) · [Download the SDK](https://quasiray.pages.dev/quasiray-0.2.0-alpha.2.tgz) · [SDK guide](docs/sdk.md) · [Dynamic lighting](docs/relighting.md) · [How it works](docs/rendering.md) · [Scene notes](docs/scenes.md) · [Hosting](docs/hosting.md)

## Try moving the lights

Open the [white studio](https://quasiray.pages.dev/) and click the board to drop a light. Pause it, then drag it past the lime. In the [courtyard](https://quasiray.pages.dev/#dusk), switch to [daylight](https://quasiray.pages.dev/#daylight) and move the sun. The camera and orbs stay in place so you can see how shadows, reflections and bounced light change.

Both scenes use the SDK's optional `lighting: 'dynamic'` mode. **0.2.0-alpha.2** improves how reflections, contact shadows and bounced light respond as objects move. The studio now loads models while WebGPU prepares shaders.

The [demo video in this repo](docs/quasiray.mp4) runs through both scenes at 1080p. It was captured frame by frame with the Ultra preset and encoded for 60 fps playback. See [how we measure browser performance](docs/relighting.md) for live timing.

Each pair shows the same view with different lighting. Select an image to see it at full resolution.

| White studio light | Three colored orbs |
| --- | --- |
| [![Fruit and a wooden board under a white studio light](docs/gallery/09-studio-key.webp)](docs/gallery/09-studio-key.webp) | [![Three colored lights reflected in the apple and wood](docs/gallery/08-fruit-studio.webp)](docs/gallery/08-fruit-studio.webp) |

| [Daylight](https://quasiray.pages.dev/#daylight) | [Dusk](https://quasiray.pages.dev/#dusk) |
| --- | --- |
| [![A glass sphere focuses sunlight on the courtyard floor](docs/gallery/10-daylight-court.webp)](docs/gallery/10-daylight-court.webp) | [![Amber, pink and cyan lights around the same glass sphere](docs/gallery/07-dusk-court.webp)](docs/gallery/07-dusk-court.webp) |

## How QuasiRay uses Gaussian splatting

QuasiRay [generates Gaussian splats directly from the mesh](src/proxy/meshToGaussianProxy.ts). Each splat covers a small patch of surface and stores an estimate of the light leaving it. The original triangles still define the visible geometry. No training step or precomputed splat file is required.

Rasterization determines what the camera sees. WebGPU shaders trace rays for shadows, reflections and refraction. To estimate light bouncing between surfaces, QuasiRay [blends nearby splats](src/experiments/shaders/updateSurfelCache.wgsl), giving more weight to samples that are close to the ray hit and face the same way. This lets many rays reuse the same lighting estimate instead of tracing every bounce from scratch.

With caustics enabled, the renderer also [traces photons through glass](src/experiments/shaders/causticSplats.wgsl). Where a photon lands, it distributes its energy across nearby splats to capture patterns of focused light.

Orbit the [kitchen](https://quasiray.pages.dev/kitchen) and watch the highlight move across the apple while the soft light beneath it stays in place. In the local lab, press **G** to see the splats or **7** to compare the scene with a progressive path tracer.

## Run it locally

Use Node.js 24 and a WebGPU browser. The repository includes the scenes, HDR environments and textures. The first run packs the kitchen assets locally. There are no separate downloads or API keys for the renderer.

```sh
git clone https://github.com/jordan-gibbs/QuasiRay.git
cd QuasiRay
npm ci
npm run dev
```

Open the URL Vite prints. The default port is 5173.

| Start here | What to try |
| --- | --- |
| [Dusk Court](http://localhost:5173/examples/relighting/court.html) | Choose a color and click to drop a light. Press T for three lights, Space to pause, and R to reset. |
| [Lighting demo](http://localhost:5173/examples/relighting/studio.html) | Rotate the studio light, drop orbs and switch between dusk and daylight in the courtyard. |
| [Material study](http://localhost:5173/examples/basic/) | Start with a [small SDK example](examples/basic/main.ts) built from three spheres, a floor and one area light. |
| [Kitchen](http://localhost:5173/showcase.html) | Drag to orbit, scroll or pinch to zoom, double-click or press Home to reset. |
| [Lab](http://localhost:5173/?mode=lab&scene=leica-hero) | Choose a scene, adjust lighting or compare the hybrid renderer to a reference. Drop in a self-contained GLB or a Radiance HDR file. |

The lighting demo and kitchen show still previews when WebGPU is unavailable. For the lab and SDK, run from localhost or HTTPS with a working WebGPU adapter.

## Add it to a Three.js project

Download [QuasiRay 0.2.0-alpha.2](https://quasiray.pages.dev/quasiray-0.2.0-alpha.2.tgz) or build a local npm archive with `npm run pack:sdk`. Install the `.tgz` in your app alongside Three.js r187. The archive includes JavaScript, WGSL and type declarations. Scene assets stay in this repository.

```ts
import { QuasiRayRenderer } from 'quasiray';

// renderer is a THREE.WebGPURenderer. Load your meshes before init().
const gi = new QuasiRayRenderer(renderer, scene, camera, {
  hdri: 'studio',
  quality: 'auto',
});
await gi.init();

renderer.setAnimationLoop(() => {
  controls.update();
  gi.render();
});
```

The [SDK guide](docs/sdk.md) covers installation, lighting, moving objects, resizing, debugging and cleanup. Start with the [material study](examples/basic/main.ts) for a complete scene.

## What the scenes test

| [![Lounge lit by a window](docs/gallery/01-lounge.webp)](docs/gallery/01-lounge.webp) | [![Rangefinder camera with a polished lens](docs/gallery/02-rangefinder.webp)](docs/gallery/02-rangefinder.webp) |
| --- | --- |
| Daylight and indirect light in an enclosed room | Glass, brushed metal and fine markings |
| [![Amber glass dragon against checkered cloth](docs/gallery/06-glass-dragon.webp)](docs/gallery/06-glass-dragon.webp) | [![White studio still life](docs/gallery/04-white-studio.webp)](docs/gallery/04-white-studio.webp) |
| Refraction and absorption in amber glass | Contact shadows and diffuse shading |

The [scene notes](docs/scenes.md) cover these materials and the [bronze lion](docs/gallery/05-bronze-detail.webp). See the [Stanford dragon credits](THIRD_PARTY.md#glass-dragon) for the model source and usage terms. The [rendering notes](docs/rendering.md) explain where the approximation breaks down and how to compare a change.

## Builds

For a prebuilt copy, open the latest successful [main build](https://github.com/jordan-gibbs/QuasiRay/actions/workflows/ci.yml?query=branch%3Amain). Under **Artifacts**, download the SDK `.tgz` to install in a Three.js app or `quasiray-demo.zip` to serve the demo from that build. These files are kept for seven days. You can also build them locally.

| Command | Result |
| --- | --- |
| `npm test` | Type-check the sources and example, validate model buffers, textures and credits. |
| `npm run build:demo` | Portable lighting demo and kitchen in `dist-demo/` with its own assets and notices. |
| `npm run zip:demo` | Verified upload archive at `artifacts/quasiray-demo.zip`. |
| `npm run build:lab` | Full lab, kitchen, both lighting demos and the SDK example in `dist/`. |
| `npm run build:sdk` | Standalone ES module package in `dist-sdk/`. |
| `npm run pack:sdk` | Installable SDK archive in the project root. |
| `npm run check` | Run tests, build all three targets and compile the example against the built declarations. |
| `npm run test:release` | Run the full build and [native WebGPU checks](docs/relighting.md). Run `npm ci --prefix tools` first. |

For hosting at a subpath, see [the deployment guide](docs/hosting.md). For a native GPU smoke test or a change to the shaders, see [Contributing](CONTRIBUTING.md).

## License

[MIT](LICENSE) for QuasiRay code and documentation. The included scans, HDRIs and materials have their own [credits and licenses](THIRD_PARTY.md).
