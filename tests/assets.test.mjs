import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile, readdir, stat } from 'node:fs/promises';
import { posix, sep } from 'node:path';

const read = file => readFile(file, 'utf8');
const paths = async root => (await readdir(root, { recursive: true })).map(p => p.split(sep).join('/'));
const assets = new Set(await paths('public'));
const credits = await read('THIRD_PARTY.md');

test('all scene assets are present using the exact on-disk case', async () => {
  const sources = (await paths('src')).filter(p => p.endsWith('.ts')).map(p => 'src/' + p);
  const references = new Set();
  for (const source of [...sources, 'index.html', 'showcase.html', 'examples/relighting/studio.html']) {
    for (const [, file] of (await read(source)).matchAll(/["']\/(assets\/[\w./-]+)["']/g)) {
      assert(assets.has(file), source + ' points to missing ' + file);
      references.add(file);
    }
  }
  for (const file of assets) {
    if (!file.startsWith('assets/orbit/') && /\.(gltf|hdr)$/.test(file)) assert(references.has(file), 'Unreferenced ' + file);
  }
  assert(references.size > 0);
});

test('the download progress manifest matches the packed HDR and self-contained GLBs', async () => {
  const manifest = JSON.parse(await read('src/showcaseFiles.json'));
  assert.equal(Object.keys(manifest).length, 6);
  for (const [key, { path, bytes }] of Object.entries(manifest)) {
    assert(assets.has(path.slice(1)), path);
    const data = await readFile('public' + path);
    assert.equal(data.length, bytes, key);
    if (key === 'lighting') {
      assert(data.subarray(0, 10).toString().startsWith('#?RADIANCE'));
      continue;
    }
    assert.equal(data.toString('ascii', 0, 4), 'glTF');
    assert.equal(data.readUInt32LE(4), 2);
    assert.equal(data.readUInt32LE(8), bytes);
    const model = JSON.parse(data.toString('utf8', 20, 20 + data.readUInt32LE(12)));
    assert(model.images.every(im => !im.uri && model.bufferViews[im.bufferView]));
    assert(model.buffers.every(buf => !buf.uri));
  }
});

test('each glTF buffer and image resolves locally and each model is credited', async () => {
  for (const file of assets) {
    if (!file.endsWith('.gltf')) continue;
    const json = JSON.parse(await read('public/' + file));
    const folder = posix.dirname(file);
    assert(credits.includes('polyhaven.com/a/' + posix.basename(folder) + ')'), 'Check credit for ' + file);
    for (const resource of [...json.buffers, ...(json.images ?? [])]) {
      if (!resource.uri || resource.uri.startsWith('data:')) continue;
      const path = posix.join(folder, decodeURIComponent(resource.uri));
      assert(path.startsWith('assets/') && assets.has(path), file + ' points to ' + path);
      const info = await stat('public/' + path);
      assert(info.isFile() && info.size > 0, 'Empty file ' + path);
      if (resource.byteLength) assert.equal(info.size, resource.byteLength, path);
    }
  }
});

test('runtime license copies match the installed packages', async () => {
  for (const name of ['three', 'three-mesh-bvh', 'three-gpu-pathtracer', '@pmndrs/upscaler']) {
    const saved = 'third-party/' + name.replace('@', '').replace('/', '-') + '.LICENSE';
    const normalize = s => s.replaceAll('\r\n', '\n').trim();
    assert.equal(normalize(await read(saved)), normalize(await read('node_modules/' + name + '/LICENSE')), name);
  }
});
