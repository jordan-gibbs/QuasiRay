import { mkdir, readFile, readdir, writeFile } from 'node:fs/promises';
import { join, relative, resolve, sep } from 'node:path';
import { unzipSync, zipSync } from 'fflate';
import assert from 'node:assert/strict';

const root = resolve(import.meta.dirname, '..');
const input = join(root, 'dist-demo');
const output = join(root, 'artifacts');
const files = {};
for (const item of await readdir(input, { recursive: true, withFileTypes: true })) {
  if (!item.isFile()) continue;
  const path = join(item.parentPath, item.name);
  const name = relative(input, path).split(sep).join('/');
  files[name] = new Uint8Array(await readFile(path));
}
assert(files['index.html'] && files['LICENSE.txt'] && files['THIRD_PARTY.txt']);
const zip = zipSync(files, { level: 5 });
const unpacked = unzipSync(zip);
for (const [name, data] of Object.entries(files)) assert.deepEqual(unpacked[name], data, name);
await mkdir(output, { recursive: true });
await writeFile(join(output, 'quasiray-demo.zip'), zip);
console.log('Verified artifacts/quasiray-demo.zip with', Object.keys(files).length, 'files.');
