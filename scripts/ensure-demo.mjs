// Generate the six transport files locally. Only the unmodified source assets
// belong in git. Check timestamps so dev, tests and builds reuse a single pack.
import { readdir, readFile, stat } from 'node:fs/promises';
import { join, resolve } from 'node:path';

const root = resolve(import.meta.dirname, '..');
const assets = join(root, 'public/assets');
const manifest = join(root, 'src/showcaseFiles.json');

async function current() {
  try {
    const stamp = (await stat(manifest)).mtimeMs;
    const entries = Object.values(JSON.parse(await readFile(manifest, 'utf8')));
    if (entries.length !== 6) return false;
    for (const file of entries) {
      if (!file.path.startsWith('/assets/orbit/') || file.path.includes('..')) return false;
      if ((await stat(join(root, 'public', file.path))).size !== file.bytes) return false;
    }
    const still = join(assets, 'still_life');
    const inputs = [join(assets, 'studio_country_hall_4k.hdr'), join(root, 'scripts/pack-kitchen.mjs'),
      join(root, 'package-lock.json'), ...(await readdir(still, { recursive: true })).map(p => join(still, p))];
    return (await Promise.all(inputs.map(p => stat(p)))).every(info => info.mtimeMs <= stamp);
  } catch (error) {
    if (error.code === 'ENOENT' || error instanceof SyntaxError) return false;
    throw error;
  }
}

if (!await current()) await import('./pack-kitchen.mjs');
