# Contributing to QuasiRay

Use Node 24. Run `npm ci` at the root, then `npm run dev`. See the [rendering notes](docs/rendering.md) for the pipeline and [scene notes](docs/scenes.md) for reproducible cases.

## Pull requests

Open a pull request against `main`. Keep it up to date with the base branch, pass the `verify` check and resolve review conversations. [@jordan-gibbs](https://github.com/jordan-gibbs) reviews all contributions, including dependency updates. New code changes dismiss previous approvals.

Pin GitHub Actions to full commit hashes. The repository allows GitHub-owned actions and gives CI read access to the source.

## Where to change the renderer

- The public entry point is [src/sdk/index.ts](src/sdk/index.ts). Keep the material study working through this interface. Use the same names when testing the installed archive.
- The SDK, lab and kitchen share [the frame pipeline](src/pipelines/labPipelines.ts), [quality settings](src/pipelines/hybridSettings.ts) and [hybrid engine](src/experiments/hybridGaussianPtEngine.ts). Put changes shared by all three there. Keep subject-specific choices in the scene loaders.
- WGSL sources live in [src/experiments/shaders](src/experiments/shaders). Keep buffer layouts, bindings and TypeScript packing code synchronized. Check both the startup and warmed-up frames.
- Update [third-party notices](THIRD_PARTY.md) when adding a dependency or asset. Keep source links and redistribution terms with each asset. Exclude local credentials, model weights, caches and generated output from commits.

## Check a change

Run `npm run check`. It checks types, validates file names and glTF dependencies, verifies license copies, builds all three targets and compiles the example and SDK guide against the emitted types. CI also builds a mounted demo and installs the SDK archive in an isolated app. Successful builds on `main` retain the SDK and demo archives as workflow artifacts for seven days. CI requires no GPU and does not deploy the site or publish to npm.

The first dev, type-check or browser build runs [the demo packer](scripts/pack-kitchen.mjs). It generates `public/assets/orbit/` and `src/showcaseFiles.json` from the checked-in source files. Both are ignored by Git. Use `npm run pack:demo` to force a refresh after changing a scan, then restart Vite. The manifest records the byte sizes used by the loading screen.

For GPU changes, use a machine with a native WebGPU adapter.

```sh
npm ci --prefix tools
npm run test:gpu
```

This renders through the built SDK, moves a rigid object, switches quality and reads back the final image. It verifies that temporal reconstruction reaches the expected resolution. A machine with only a software adapter may take longer to compile the shaders.

For SDK or shader changes, run `npm run test:release` on a native adapter. See [dynamic lighting checks](docs/relighting.md) for coverage, comparison steps and the optional 1080p replays.

For a camera-motion investigation, run `node tools/motion.cjs Kitchen` and then `node tools/motion.cjs Kitchen --fixed` to compare automatic and fixed exposure. The other scenes are `Camera`, `Loft`, `Lion`, `Wine` and `Still`. The tool writes PNGs and JSON under `artifacts/`. It compares an orbit stop to the same renderer after settling. Do not interpret the difference as error against a physical reference.

For a visual change, include the scene, camera preset, browser, adapter, drawing-buffer dimensions, tier, sampling mode and reproduction steps. Include one moving view and one held view when addressing temporal artifacts. Prefer a small reproduction over a full capture archive.

## Packaging

Run `npm run pack:sdk` to rebuild and pack locally. Verify that the example compiles using the installed package and one copy of Three.js. The root and generated package have npm's private flag set. A public source repository can retain both flags. The [hosting guide](docs/hosting.md) covers the independent static builds.
