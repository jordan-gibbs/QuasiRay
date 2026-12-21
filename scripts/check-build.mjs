import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile, readdir, stat } from 'node:fs/promises';
import sharp from 'sharp';
import * as THREE from 'three/webgpu';
import ts from 'typescript';
import { QuasiRayRenderer, GaussianGIRenderer, setLightSphere, buildProceduralHdri, classifyGpuAdapter } from '../dist-sdk/index.js';

const text = path => readFile(path, 'utf8');
const root = JSON.parse(await text('package.json'));
const manifest = JSON.parse(await text('dist-sdk/package.json'));
assert.equal(manifest.version, root.version);
assert.equal(manifest.description, root.description);
assert.equal(await text('dist-sdk/README.md'), await text('docs/sdk.md'));
assert.equal(manifest.license, 'MIT');
assert.equal(manifest.private, true);
assert.equal(manifest.peerDependencies.three, root.dependencies.three);
assert.equal(QuasiRayRenderer, GaussianGIRenderer);
const emitter = new THREE.PointLight();
setLightSphere(emitter, 0.16);
assert.equal(emitter.userData.visibleSphere, true);
assert.equal(emitter.userData.shadowRadius, 0.16);
for (const bad of [NaN, Infinity, -0.01]) assert.throws(() => setLightSphere(emitter, bad), RangeError);
assert.throws(() => setLightSphere(new THREE.DirectionalLight(), 1), TypeError);
setLightSphere(emitter, 0);
assert.equal(emitter.userData.visibleSphere, false);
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

// Compile the example and the documented snippets against the emitted declarations.
const sample = (await text('examples/basic/main.ts')).replace("'../../src/sdk/index'", "'quasiray'");
assert(sample.includes("from 'quasiray'"));
function snippets(markdown) {
  return [...markdown.matchAll(/^```ts\r?\n([\s\S]*?)^```/gm)].map(match => match[1]);
}
const guide = snippets(await text('dist-sdk/README.md'));
const quickstart = snippets(await text('README.md'));
assert.equal(guide.length, 4, 'Check setup, dynamic lights, scene import and teardown together');
assert.equal(quickstart.length, 1);
const examples = new Map([
  ['consumer.ts', sample],
  ['sdk-guide.ts', guide.join('\n')],
  ['quickstart.ts', `
    import type * as THREE from 'three/webgpu';
    declare const renderer: THREE.WebGPURenderer;
    declare const camera: THREE.PerspectiveCamera;
    declare const scene: THREE.Scene;
    declare const controls: { update(): void };
    ${quickstart[0]}
  `],
]);
const options = {
  noEmit: true, strict: true, skipLibCheck: false, target: ts.ScriptTarget.ES2022,
  module: ts.ModuleKind.ESNext, moduleResolution: ts.ModuleResolutionKind.Bundler,
  paths: { quasiray: [process.cwd() + '/dist-sdk/index.d.ts'] }, types: [],
};
const host = ts.createCompilerHost(options);
const readFileTS = host.readFile.bind(host);
host.readFile = path => examples.get(path) ?? readFileTS(path);
const program = ts.createProgram([...examples.keys()], options, host);
const diagnostics = ts.getPreEmitDiagnostics(program);
if (diagnostics.length) throw new Error(ts.formatDiagnosticsWithColorAndContext(diagnostics, host));

for (const dir of ['dist', 'dist-demo']) {
  for (const name of ['LICENSE.txt', 'THIRD_PARTY.txt', 'index.html']) {
    assert((await stat(dir + '/' + name)).size > 0);
  }
}
for (const page of ['dist/showcase.html', 'dist/examples/basic/index.html',
    'dist/examples/relighting/court.html', 'dist/examples/relighting/studio.html', 'dist-demo/index.html']) {
  assert((await text(page)).includes('QuasiRay'));
}
const demo = await readdir('dist-demo/assets', { recursive: true });
assert.equal(demo.filter(f => f.endsWith('.glb')).length, 5);
assert.equal(demo.filter(f => f.endsWith('.hdr')).length, 1);
assert(!demo.some(f => f.endsWith('.gltf') || f.endsWith('.bin')));
const viewer = await text('dist-demo/index.html');
const kitchen = await text('dist-demo/kitchen.html');
for (const token of ['id="load-progress"', 'href="#studio"', 'href="#daylight"', 'href="#dusk"',
    'id="balls"', 'id="elevation"', 'id="direction"', 'href="./kitchen.html"']) {
  assert(viewer.includes(token), 'Missing control or route ' + token);
}
assert(kitchen.includes('id="showcase-canvas"'));
assert(kitchen.includes('href="./"'));
assert(demo.includes('quasiray-studio.webp'));
const previewBase = process.env.SITE_ORIGIN ? new URL(process.env.SITE_ORIGIN).origin + '/' : './';
for (const [page, file] of [[viewer, 'quasiray-social.png'], [kitchen, 'quasiray-kitchen.png']]) {
  const data = await readFile('dist-demo/assets/' + file);
  const version = createHash('sha256').update(data).digest('hex').slice(0, 12);
  const url = previewBase + 'assets/' + file + '?v=' + version;
  assert(page.includes('property="og:image" content="' + url + '"'), 'Wrong Open Graph image for ' + file);
  assert(page.includes('name="twitter:image" content="' + url + '"'), 'Wrong card image for ' + file);
  assert.match(page, /property="og:image:alt" content="[^"]+"/);
  assert.match(page, /name="twitter:image:alt" content="[^"]+"/);
  const { format, width, height } = await sharp(data).metadata();
  assert.deepEqual([format, width, height], ['png', 1280, 640]);
  assert(page.includes('property="og:image:width" content="' + width + '"'));
  assert(page.includes('property="og:image:height" content="' + height + '"'));
}
const card = await readFile('docs/social-preview.png');
assert(card.length < 1024 * 1024, 'Keep the repository preview under 1 MiB');
assert(card.equals(await readFile('dist-demo/assets/quasiray-social.png')), 'Site and repository cards differ');
for (const look of ['07-dusk-court', '09-studio-key', '10-daylight-court']) {
  assert(demo.some(file => file.startsWith(look) && file.endsWith('.webp')), 'Missing preview for ' + look);
}
assert(!(await readdir('dist-demo/assets')).includes('sunlit_loft'));
console.log('SDK interface, TypeScript example, documentation snippets, lab and portable demo passed.');
