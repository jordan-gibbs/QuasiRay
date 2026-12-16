import { copyFile, readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';

const root = resolve(import.meta.dirname, '..');

export async function includeNotices(output, credits) {
  await copyFile(resolve(root, 'LICENSE'), resolve(output, 'LICENSE.txt'));
  const names = ['three', 'three-mesh-bvh', 'three-gpu-pathtracer', '@pmndrs/upscaler'];
  const texts = await Promise.all(names.map(async name =>
    name + '\n' + await readFile(resolve(root, 'node_modules', name, 'LICENSE'), 'utf8')));
  texts.push('Google Sans (Google Fonts)\n' + await readFile(resolve(root, 'src/fonts/OFL.txt'), 'utf8'));
  texts.push(await readFile(resolve(root, credits), 'utf8'));
  await writeFile(resolve(output, 'THIRD_PARTY.txt'), texts.join('\n\n'));
}

if (process.argv[1] && resolve(process.argv[1]) === import.meta.filename && process.argv[2] === 'dist') {
  await includeNotices(resolve(root, 'dist'), 'THIRD_PARTY.md');
}
