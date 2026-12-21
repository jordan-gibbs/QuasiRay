import { copyFile, readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from 'vite';

const root = fileURLToPath(new URL('../', import.meta.url));
const out = resolve(root, 'dist-sdk');
const pkg = JSON.parse(await readFile(resolve(root, 'package.json'), 'utf8'));

// Bundle WGSL strings and our implementation. Keep Three.js external so that
// meshes, materials and render targets share a single Three.js module instance.
await build({
  configFile: false,
  root,
  publicDir: false,
  build: {
    lib: { entry: resolve(root, 'src/sdk/index.ts'), formats: ['es'], fileName: () => 'index.js' },
    target: 'es2022',
    outDir: out,
    emptyOutDir: true,
    // Do not embed source module paths in the standalone package.
    rolldownOptions: { experimental: { attachDebugInfo: 'none' }, external: [/^three(?:\/|$)/, /^@pmndrs\/upscaler\//] },
  },
});

const manifest = {
  name: pkg.name,
  version: pkg.version,
  description: pkg.description,
  license: pkg.license,
  repository: pkg.repository,
  private: true,
  type: 'module',
  main: './index.js',
  types: './index.d.ts',
  exports: { '.': { types: './index.d.ts', import: './index.js' } },
  dependencies: { '@pmndrs/upscaler': pkg.dependencies['@pmndrs/upscaler'], '@webgpu/types': pkg.devDependencies['@webgpu/types'] },
  peerDependencies: { three: pkg.dependencies.three, '@types/three': pkg.devDependencies['@types/three'] },
  peerDependenciesMeta: { '@types/three': { optional: true } },
};
await writeFile(resolve(out, 'package.json'), JSON.stringify(manifest, null, 2) + '\n');
await writeFile(resolve(out, 'index.d.ts'), '/// <reference types="@webgpu/types" />\nexport * from "./types/sdk/index.js";\n');
await copyFile(resolve(root, 'LICENSE'), resolve(out, 'LICENSE'));
// The shared pipeline adapts the path tracer's reflection normal correction.
await copyFile(resolve(root, 'third-party/three-gpu-pathtracer.LICENSE'), resolve(out, 'THIRD_PARTY.txt'));
await copyFile(resolve(root, 'docs/sdk.md'), resolve(out, 'README.md'));
