// Add opt-in downloads to the Pages site. The interactive viewer and the
// portable demo archive have no dependency on the film or the SDK archive.
import { copyFile, readFile, stat } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';

const root = fileURLToPath(new URL('../', import.meta.url));
const { name, version } = JSON.parse(await readFile(join(root, 'package.json'), 'utf8'));
const archive = `${name}-${version}.tgz`;
for (const [source, target] of [['docs/quasiray.mp4', 'quasiray.mp4'], [archive, archive]]) {
  const file = join(root, source);
  const { size } = await stat(file);
  if (!size || size > 25 * 1024 * 1024) throw new Error('Invalid Pages file size for ' + source);
  await copyFile(file, join(root, 'dist-demo', target));
  console.log(target, size, 'bytes');
}
