// Build the interactive viewer and the original kitchen. Vite normally copies the entire lab asset library.
import { createHash } from 'node:crypto';
import { copyFile, mkdir, readFile, readdir, rename, stat, writeFile } from 'node:fs/promises';
import { dirname, join, posix, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { build, loadConfigFromFile } from 'vite';
import { includeNotices } from './notices.mjs';

const root = fileURLToPath(new URL('../', import.meta.url));
// Relative by default, so one folder works at / or at /some-folder/.
// A named build also works at the slashless URL on sites that serve it directly.
const args = process.argv.slice(2);
const mount = args[1];
if (args.length && (args.length !== 2 || args[0] !== '--mount' ||
    !/^[a-zA-Z0-9_-]+$/.test(mount))) {
  throw new Error('Usage: npm run build:demo -- --mount <folder-name>');
}
const base = mount ? '/' + mount + '/' : './';
const output = join(root, mount ? 'dist-site' : 'dist-demo');
const read = file => readFile(file, 'utf8');
const { config } = await loadConfigFromFile(
  { command: 'build', mode: 'production' }, resolve(root, 'vite.config.ts')
);
await build({
  ...config,
  base,
  root,
  configFile: false,
  build: {
    ...config.build,
    copyPublicDir: false,
    outDir: output,
    rollupOptions: {
      ...config.build.rollupOptions,
      input: [join(root, 'showcase.html'), join(root, 'examples/relighting/studio.html')],
    },
  },
});
const index = join(output, 'index.html');
const site = process.env.SITE_ORIGIN ? new URL(process.env.SITE_ORIGIN).origin : '';
if (site && !site.startsWith('https://')) throw new Error('SITE_ORIGIN needs an HTTPS origin.');
const shareBase = site && !mount ? '/' : base;
const kitchen = join(output, 'kitchen.html');
await rename(join(output, 'showcase.html'), kitchen);
await rename(join(output, 'examples/relighting/studio.html'), index);
async function metadata(source, path) {
  // Vite prefixes the public URL with either a relative path or the configured mount.
  const image = source.match(/<meta property="og:image" content="[^"]*\/(assets\/[\w-]+\.png)"/)?.[1];
  if (!image) throw new Error('Missing share image for ' + (path || 'studio'));
  const data = await readFile(join(root, 'public', image));
  const version = createHash('sha256').update(data).digest('hex').slice(0, 12);
  const url = site + shareBase + image + '?v=' + version;
  const entry = source.replace(/(<meta (?:property="og:image"|name="twitter:image") content=")[^"]+/g, '$1' + url);
  return site ? entry.replace('</head>', '  <link rel="canonical" href="' + site + shareBase + path + '" />\n  </head>') : entry;
}
const studio = (await read(index))
  .replaceAll('../../assets/', base + 'assets/')
  .replace('href="../../showcase.html"', 'href="' + base + 'kitchen.html"');
await writeFile(index, await metadata(studio, ''));
const original = (await read(kitchen)).replace('href="./examples/relighting/studio.html"', 'href="' + base + '"');
await writeFile(kitchen, await metadata(original, 'kitchen'));
await copyFile(join(root, 'docs/gallery/09-studio-key.webp'), join(output, 'assets/quasiray-studio.webp'));

// The viewer maps the lab's glTF identifiers to one embedded GLB per scan.
const manifest = JSON.parse(await read(join(root, 'src/showcaseFiles.json')));
const files = new Set();
for (const source of ['showcase.html', 'examples/relighting/studio.html', 'src/showcaseMain.ts']) {
  const text = await read(join(root, source));
  for (const match of text.matchAll(/["']\/(assets\/[\w./-]+)["']/g)) files.add(match[1]);
}
for (const { path, bytes } of Object.values(manifest)) {
  const file = path.replace(/^\//, '');
  if ((await stat(join(root, 'public', file))).size !== bytes) {
    throw new Error('Run npm run pack:demo to regenerate ' + file);
  }
  files.add(file);
}
for (const file of files) {
  if (!file.startsWith('assets/') || file.includes('..') || file.includes('\\')) {
    throw new Error('Expected a local scene asset: ' + file);
  }
  const src = join(root, 'public', file);
  const dst = join(output, file);
  await mkdir(dirname(dst), { recursive: true });
  await copyFile(src, dst);
}

await includeNotices(output, 'public/assets/still_life/ORBIT_CREDITS.txt');
// Keep site-wide routing and cache policy under the host site's control.
if (!mount) {
  await writeFile(join(output, '_headers'), `/*
  X-Content-Type-Options: nosniff
  Referrer-Policy: strict-origin-when-cross-origin

/assets/*
  Cache-Control: public, max-age=86400, must-revalidate
`);
  await writeFile(join(output, '_redirects'), '/showcase.html /kitchen 302\n/showcase /kitchen 302\n');
}

// Check the production bundle too, in case an asset moves to another source file.
for (const name of ['index.html', 'kitchen.html', ...(await readdir(join(output, 'assets')))
  .filter(name => /\.(js|css)$/.test(name)).map(name => 'assets/' + name)]) {
  const source = await read(join(output, name));
  // JavaScript builds runtime paths by prefixing /assets/... with the same base.
  const normalized = source.replaceAll(base + 'assets/', '/assets/');
  for (const [, asset] of normalized.matchAll(/["']\/(assets\/[\w./-]+)["']/g)) {
    if (asset.endsWith('.gltf') && manifest[posix.basename(asset)]) continue;
    if (!(await stat(join(output, asset))).isFile()) throw new Error('Missing ' + asset);
  }
}

// HTML entry points must stay in the chosen directory, including the
// responsive posters shown before WebGPU starts.
const html = (await read(index)) + (await read(kitchen));
const documentURL = new URL(base, 'https://example.invalid/test-folder/');
for (const [, ref] of html.matchAll(/(?:src|srcset|href)="([^"]+)"/g)) {
  if (/^(https?:|data:|#)/.test(ref) || ref === base || ref === base + 'kitchen.html') continue;
  const url = new URL(ref, documentURL);
  if (!url.href.startsWith(documentURL.href + 'assets/') ||
      !(await stat(join(output, url.pathname.slice(documentURL.pathname.length)))).isFile()) {
    throw new Error('Invalid viewer URL at ' + base + ': ' + ref);
  }
}

const sizes = [];
for (const name of await readdir(output, { recursive: true })) {
  const info = await stat(join(output, name));
  if (!info.isFile()) continue;
  if (info.size > 25 * 1024 ** 2) throw new Error('Over the Cloudflare Pages file limit: ' + name);
  sizes.push(info.size);
}
if (sizes.length > 1000) throw new Error('Too many files for Pages dashboard upload.');
const mib = bytes => (bytes / 1024 ** 2).toFixed(2);
console.log('Built ' + base + ' in ' + output + ' with ' + sizes.length + ' files, ' + mib(sizes.reduce((a,b) => a+b,0)) +
  ' MiB total, largest file ' + mib(Math.max(...sizes)) + ' MiB.');
