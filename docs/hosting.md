# Hosting QuasiRay

The kitchen demo is a static site. It serves its own models, textures and shaders over HTTPS. No server process, authentication or third-party asset service is required at runtime.

## Standalone site

```sh
npm ci
npm run build:demo
npm run preview:demo
```

Open the URL printed by Vite. The home page must show the kitchen, and the controls should appear after the models and shaders finish loading. The first download includes a 4K HDR environment. The poster is also the fallback if WebGPU cannot start.

Upload **the contents of `dist-demo/`**, with `index.html` at the root. On a Git-connected static host use Node 24, the build command `npm ci && npm run build:demo` and the publish directory `dist-demo`. For [Cloudflare Pages direct upload](https://developers.cloudflare.com/pages/get-started/direct-upload/), zip the contents with no enclosing folder. The builder checks the [25 MiB per-file limit](https://developers.cloudflare.com/pages/platform/limits/) and the dashboard file count.

## Inside an existing site

```sh
npm run build:demo -- --mount quasiray
```

Copy the contents of `dist-site/` into your site's `quasiray/` directory. This build writes absolute asset paths under `/quasiray/` and omits root-wide headers and redirects. The mount name is a single directory. Substitute your own name as needed.

Set the optional `SITE_ORIGIN` environment variable to the HTTPS origin before building if you want absolute social metadata and a canonical link. For example, use `https://jordangibbs.xyz` with the mount above. Without it the build stays portable.

On a host with a single-page app fallback, put the exact redirect from `/quasiray` to `/quasiray/` before the fallback. Make sure `/quasiray/assets/*` serves real files. An HTML response with status 200 for a missing shader bundle or HDR file will break startup.

## Full lab

Run `npm run build:lab` and serve `dist/` at the origin root. The lab uses root-relative URLs. Open `/` for the lab, `/showcase.html` for the kitchen and `/examples/basic/` for the material study. Run `npm run preview` for a local check.

## Before sharing a URL

- Confirm the title, poster and initial render on desktop and a narrow viewport. Check the still fallback on a device without WebGPU.
- Orbit, zoom and reset. The title should fade when the camera moves.
- Check that JS is served as JavaScript, glTF files as JSON or `model/gltf+json`, and `.hdr` and `.bin` as binary data. A file opened directly from disk cannot provide the same loading environment.
- Retain `LICENSE.txt`, `THIRD_PARTY.txt` and the credits. Cache hashed bundles for a long time only if their URLs change on each build. Keep unversioned models, textures and HTML revalidatable.
- For a subpath, test both spellings of the URL and the parent site's homepage after copying the build.
