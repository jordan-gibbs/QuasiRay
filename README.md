# QuasiRay

[![QuasiRay — Ray tracing approximation in your browser. An apple, lime and pomegranate on a sunlit cutting board.](docs/hero.png)](https://jordangibbs.xyz/quasiray/)

[Live kitchen demo](https://jordangibbs.xyz/quasiray/) · [SDK guide](docs/sdk.md) · [How it works](docs/rendering.md) · [Scene notes](docs/scenes.md) · [Hosting](docs/hosting.md)

QuasiRay is an experimental real-time renderer for Three.js and WebGPU. Drag the kitchen scene to see reflections move across the apple while the soft light under the fruit stays in place.

QuasiRay rasterizes the visible surfaces of ordinary triangle meshes. Compute shaders trace rays through the scene and reuse indirect lighting stored at points on those surfaces. The camera can move without rebuilding the lighting cache. The lab includes a progressive path tracer for comparison.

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
| [Material study](http://localhost:5173/examples/basic/) | Start with a [small SDK example](examples/basic/main.ts) built from three spheres, a floor and one area light. |
| [Kitchen](http://localhost:5173/showcase.html) | Drag to orbit, scroll or pinch to zoom, double-click or press Home to reset. |
| [Lab](http://localhost:5173/?mode=lab&scene=leica-hero) | Choose a scene, adjust lighting or compare the hybrid renderer to a reference. Drop in a self-contained GLB or a Radiance HDR file. |

The kitchen retains a still image when WebGPU is unavailable. For the lab and SDK, run from localhost or HTTPS with a working WebGPU adapter.

## Add it to a Three.js project

Build a local npm archive with `npm run pack:sdk`. Install the resulting `.tgz` in your app alongside Three.js r187. The archive includes JavaScript, WGSL and type declarations. Scene assets stay in this repository.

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

| [![Lounge lit by a window](docs/gallery/01-lounge.png)](docs/gallery/01-lounge.png) | [![Rangefinder camera with a polished lens](docs/gallery/02-rangefinder.png)](docs/gallery/02-rangefinder.png) |
| --- | --- |
| Daylight and indirect light in an enclosed room | Glass, brushed metal and fine markings |
| [![Glass bottles and labels](docs/gallery/03-bottles-in-the-loft.png)](docs/gallery/03-bottles-in-the-loft.png) | [![White studio still life](docs/gallery/04-white-studio.png)](docs/gallery/04-white-studio.png) |
| Transmission and printed labels | Contact shadows and diffuse shading |

Read the [scene notes](docs/scenes.md) for the material choices behind these images and the [bronze lion](docs/gallery/05-bronze-detail.png). The [rendering notes](docs/rendering.md) explain where the approximation breaks down and how to compare a change.

## Builds

For a prebuilt copy, open the latest successful [main build](https://github.com/jordan-gibbs/QuasiRay/actions/workflows/ci.yml?query=branch%3Amain). Under **Artifacts**, download the SDK `.tgz` to install in a Three.js app or `quasiray-demo.zip` to serve the kitchen. These files are kept for seven days. You can also build them locally.

| Command | Result |
| --- | --- |
| `npm test` | Type-check the sources and example, validate model buffers, textures and credits. |
| `npm run build:demo` | Portable kitchen site in `dist-demo/` with its own assets and notices. |
| `npm run zip:demo` | Verified upload archive at `artifacts/quasiray-demo.zip`. |
| `npm run build:lab` | Full lab, kitchen and SDK example in `dist/`. |
| `npm run build:sdk` | Standalone ES module package in `dist-sdk/`. |
| `npm run pack:sdk` | Installable SDK archive in the project root. |
| `npm run check` | Run tests, build all three targets and compile the example against the built declarations. |

For hosting at a subpath, see [the deployment guide](docs/hosting.md). For a native GPU smoke test or a change to the shaders, see [Contributing](CONTRIBUTING.md).

## License

[MIT](LICENSE) for QuasiRay code and documentation. The included scans, HDRIs and materials have their own [credits and licenses](THIRD_PARTY.md).
