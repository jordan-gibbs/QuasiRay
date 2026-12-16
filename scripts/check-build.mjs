import assert from 'node:assert/strict';
import { readFile, readdir, stat } from 'node:fs/promises';
import * as THREE from 'three/webgpu';
import ts from 'typescript';
import { QuasiRayRenderer, GaussianGIRenderer, buildProceduralHdri, classifyGpuAdapter } from '../dist-sdk/index.js';

const text = path => readFile(path, 'utf8');
const root = JSON.parse(await text('package.json'));
const manifest = JSON.parse(await text('dist-sdk/package.json'));
assert.equal(manifest.version, root.version);
assert.equal(manifest.license, 'MIT');
assert.equal(manifest.private, true);
assert.equal(manifest.peerDependencies.three, root.dependencies.three);
assert.equal(QuasiRayRenderer, GaussianGIRenderer);
assert.equal(classifyGpuAdapter('software').initialTier, 'eco');
assert.equal(buildProceduralHdri('none').totalLuminance, 0);
assert(buildProceduralHdri('studio').totalLuminance > 0);
const files = await readdir('dist-sdk', { recursive: true });
assert(!files.some(f => /\.(png|webp|jpg|bin|gltf|hdr|wgsl|onnx|map)$/.test(f)));
assert(!/\.wgsl\?raw|three-gpu-pathtracer\/webgpu/.test(await text('dist-sdk/index.js')));

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(45, 1, 0.05, 50);
camera.position.z = 3;
scene.add(new THREE.Mesh(new THREE.BoxGeometry(), new THREE.MeshStandardMaterial()));
// No GPU is needed to exercise the public controls before initialization.
const gi = new QuasiRayRenderer({}, scene, camera);
assert.equal(gi.getStats().version, root.version);
assert.equal(gi.settings.upscaleMode, 'tsr-quality');
assert.equal(gi.settings.enableAutoExposure, true);
assert.equal(gi.focusAtNdc(0, 0), 2.5);
assert.equal(gi.settings.afManualLockZ, 2.5);
gi.setToneMapping('agx-neutral');
assert.equal(gi.getStats().toneMapping, 'agx-neutral');
gi.dispose();
await assert.rejects(gi.init(), /disposed/);

// Compile the actual example against the emitted declarations, with no source fallback.
const sample = (await text('examples/basic/main.ts')).replace("'../../src/sdk/index'", "'quasiray'");
assert(sample.includes("from 'quasiray'"));
const options = {
  noEmit: true, strict: true, skipLibCheck: false, target: ts.ScriptTarget.ES2022,
  module: ts.ModuleKind.ESNext, moduleResolution: ts.ModuleResolutionKind.Bundler,
  paths: { quasiray: [process.cwd() + '/dist-sdk/index.d.ts'] }, types: [],
};
const host = ts.createCompilerHost(options);
const readFileTS = host.readFile.bind(host);
host.readFile = path => path.endsWith('consumer.ts') ? sample : readFileTS(path);
const program = ts.createProgram(['consumer.ts'], options, host);
const diagnostics = ts.getPreEmitDiagnostics(program);
if (diagnostics.length) throw new Error(ts.formatDiagnosticsWithColorAndContext(diagnostics, host));

for (const dir of ['dist', 'dist-demo']) {
  for (const name of ['LICENSE.txt', 'THIRD_PARTY.txt', 'index.html']) {
    assert((await stat(dir + '/' + name)).size > 0);
  }
}
for (const page of ['dist/showcase.html', 'dist/examples/basic/index.html', 'dist-demo/index.html']) {
  assert((await text(page)).includes('QuasiRay'));
}
const demo = await readdir('dist-demo/assets', { recursive: true });
assert.equal(demo.filter(f => f.endsWith('.glb')).length, 5);
assert.equal(demo.filter(f => f.endsWith('.hdr')).length, 1);
assert(!demo.some(f => f.endsWith('.gltf') || f.endsWith('.bin')));
assert((await text('dist-demo/index.html')).includes('id="load-progress"'));
assert(!(await readdir('dist-demo/assets')).includes('sunlit_loft'));
console.log('SDK interface, TypeScript example, lab and portable demo passed.');
