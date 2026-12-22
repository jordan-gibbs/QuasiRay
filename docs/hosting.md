# Hosting QuasiRay

The [lighting demo](https://quasiray.pages.dev/) runs as a static site on Cloudflare Pages. The root opens the white fruit studio. The [dusk](https://quasiray.pages.dev/#dusk) and [daylight](https://quasiray.pages.dev/#daylight) links use the same HTML page and select the initial lighting in the browser. The [original kitchen](https://quasiray.pages.dev/kitchen) is available separately as `kitchen.html`. It serves its own models, textures and shaders over HTTPS. No server process, authentication or third-party asset service is required at runtime.

## Standalone site

For a ready-to-serve build, download `quasiray-demo.zip` from the artifacts on a [successful main build](https://github.com/jordan-gibbs/QuasiRay/actions/workflows/ci.yml?query=branch%3Amain). To build and preview the same site locally, run the following commands.

```sh
npm ci
npm run build:demo
npm run preview:demo
```

Open the URL printed by Vite. The white loading screen tracks completed studio assets and estimates stage times using previous visits on the device. The scene appears after GPU warmup. On High and Ultra, the viewer starts preparing the other scene’s shaders in the background after the first scene appears. The first switch can still take time. WebGPU errors or an unavailable adapter bring up a still preview.

The first build generates five self-contained GLB files and a 2K HDR environment from the full-resolution local inputs. The kitchen uses their exact byte counts for loading progress. Opening the court directly skips the kitchen and fruit models. Keep the generated manifest and assets together by releasing the entire build. Avoid host-side image optimization that rewrites HDR or GLB files. The lab retains the original scans and 4K environment.

Upload **the contents of `dist-demo/`**, with `index.html` at the root. On a Git-connected static host use Node 24, the build command `npm ci && npm run build:demo` and the publish directory `dist-demo`.

For the live site, set `SITE_ORIGIN=https://quasiray.pages.dev` when building at the root. This sets the canonical link and the absolute social preview URL. For other deployments, use your own HTTPS origin or leave it unset for a portable build.

Run `npm run build:pages` for the public QuasiRay deployment. It builds the viewer and stages the [demo film](https://quasiray.pages.dev/quasiray.mp4) and the versioned SDK archive in `dist-demo/`. The viewer loads neither file on startup. The standalone `build:demo` and `zip:demo` commands omit both downloads.

The studio and both courtyard links share one preview because they use the same HTML page. The kitchen has its own card. The build adds a content hash to each image URL so changing a card gives link previews a fresh URL.

For [Cloudflare Pages direct upload](https://developers.cloudflare.com/pages/get-started/direct-upload/), run `npm run zip:demo` and upload `artifacts/quasiray-demo.zip`. The builder checks the [25 MiB per-file limit](https://developers.cloudflare.com/pages/platform/limits/) and the dashboard file count. The zip command verifies each file after extraction.

## Inside an existing site

```sh
npm run build:demo -- --mount quasiray
```

Copy the contents of `dist-site/` into your site's `quasiray/` directory. This build writes absolute asset paths under `/quasiray/` and omits root-wide headers and redirects. The mount name is a single directory. Substitute your own name as needed.

Set the optional `SITE_ORIGIN` environment variable to the HTTPS origin before building if you want absolute social metadata and a canonical link. Use the origin of the site that hosts your subdirectory.

On a host with a single-page app fallback, put the exact redirect from `/quasiray` to `/quasiray/` before the fallback. Make sure `/quasiray/assets/*` serves real files. An HTML response with status 200 for a missing shader bundle or HDR file will break startup.

## Full lab

Run `npm run build:lab` and serve `dist/` at the origin root. The lab uses root-relative URLs. Open `/` for the lab, `/showcase.html` for the kitchen and `/examples/basic/` for the material study. Run `npm run preview` for a local check.

## Before sharing a URL

- Confirm the progress estimate, title and initial render on desktop and a narrow viewport. Check the still fallback on a device without WebGPU.
- Orbit, zoom and reset. Pause and drag a light. Switch dusk to daylight and confirm the camera stays fixed. Open the kitchen and check the link back to the studio.
- Check that JS is served as JavaScript, glTF files as JSON or `model/gltf+json`, and `.hdr` and `.bin` as binary data. A file opened directly from disk cannot provide the same loading environment.
- Retain `LICENSE.txt`, `THIRD_PARTY.txt` and the credits. Cache hashed bundles for a long time only if their URLs change on each build. Keep unversioned models, textures and HTML revalidatable.
- For a subpath, test both spellings of the URL and the parent site's homepage after copying the build.
