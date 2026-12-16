// Prepare deployment-only textures and embed each scan in its own GLB.
// Run via npm run pack:demo when the source scans or environment change.
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import sharp from 'sharp';
import { FloatType } from 'three';
import { HDRLoader } from 'three/addons/loaders/HDRLoader.js';

const root = fileURLToPath(new URL('../', import.meta.url));
const base = join(root, 'public/assets');
const output = join(base, 'orbit');
const files = {};
await mkdir(output, { recursive: true });

function u32(n) {
  const data = Buffer.alloc(4);
  data.writeUInt32LE(n);
  return data;
}

const pad = (b, fill = 0) => Buffer.concat([b, Buffer.alloc((4 - b.length % 4) % 4, fill)]);

async function model(name) {
  const dir = join(base, 'still_life', name);
  const json = JSON.parse(await readFile(join(dir, name + '_4k.gltf'), 'utf8'));
  if (json.buffers.length !== 1) throw new Error('Expected one geometry buffer per scan');
  let bin = pad(await readFile(join(dir, json.buffers[0].uri)));
  for (const im of json.images) {
    const source = await readFile(join(dir, im.uri));
    const color = im.uri.includes('_diff_');
    const table = name === 'wooden_table_02';
    // Keep the four foreground albedos byte-for-byte. Avoid decoding a
    // gigabyte of RGBA data on startup for scalar and normal maps.
    const size = table && !color ? 1536 : 2048;
    const content = color && !table ? source : await sharp(source)
      .resize(size, size, { fit: 'inside', withoutEnlargement: true })
      .jpeg({ quality: color ? 92 : 94, chromaSubsampling: color ? '4:2:0' : '4:4:4' })
      .toBuffer();
    im.bufferView = json.bufferViews.length;
    json.bufferViews.push({buffer: 0, byteOffset: bin.length, byteLength: content.length});
    im.mimeType = 'image/jpeg';
    delete im.uri;
    bin = Buffer.concat([bin, pad(content)]);
  }
  json.buffers[0] = {byteLength: bin.length};
  const text = pad(Buffer.from(JSON.stringify(json)), 32);
  return Buffer.concat([Buffer.from('glTF'), u32(2), u32(28 + text.length + bin.length),
    u32(text.length), Buffer.from('JSON'), text, u32(bin.length), u32(0x004e4942), bin]);
}

// Average radiance before encoding, so small bright sources keep their energy.
// The public viewer uses a defocused background. Leave the lab HDRI untouched.
async function light() {
  const src = await readFile(join(base, 'studio_country_hall_4k.hdr'));
  const {width, height, data} = new HDRLoader().setDataType(FloatType)
    .parse(src.buffer.slice(src.byteOffset, src.byteOffset + src.byteLength));
  const w = width / 2, h = height / 2;
  if (w !== 2048 || h !== 1024) throw new Error('Expected the original 4K environment');
  const output = Buffer.alloc(w * h * 5);
  let p = 0;
  const row = Buffer.alloc(w * 4);
  for (let y = 0; y < h; ++y) {
    for (let x = 0; x < w; ++x) {
      const i = (2 * y * width + 2 * x) * 4;
      const j = i + 4 * width;
      const avg = k => (data[i+k] + data[i+4+k] + data[j+k] + data[j+4+k]) / 4;
      const r = avg(0), g = avg(1), b = avg(2);
      const exp = Math.max(-127, Math.ceil(Math.log2(Math.max(r, g, b))));
      const scale = 255 * 2 ** -exp;
      row[x] = Math.round(r * scale);
      row[w+x] = Math.round(g * scale);
      row[2*w+x] = Math.round(b * scale);
      row[3*w+x] = 128 + exp;
    }
    output.writeUInt32BE(0x02020000 + w, p);
    p += 4;
    // Radiance scanline encoding. Never cross a channel boundary.
    for (let c = 0; c < 4; ++c) {
      let n = c * w;
      const end = n + w;
      while (n < end) {
        let run = 1;
        while (run < 127 && n+run < end && row[n+run] === row[n]) ++run;
        if (run >= 4) {
          output[p++] = 128 + run;
          output[p++] = row[n];
          n += run;
        } else {
          const start = n++;
          while (n < end && n-start < 128) {
            if (n+3 < end && row[n] === row[n+1] && row[n] === row[n+2] && row[n] === row[n+3]) break;
            ++n;
          }
          output[p++] = n-start;
          p += row.copy(output, p, start, n);
        }
      }
    }
  }
  return Buffer.concat([Buffer.from('#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y '+h+' +X '+w+'\n'), output.subarray(0,p)]);
}

async function save(key, filename, data) {
  await writeFile(join(output, filename), data);
  files[key] = {path: '/assets/orbit/' + filename, bytes: data.length};
}
await save('lighting', 'kitchen.hdr', await light());
for (const name of ['food_apple_01', 'food_lime_01', 'food_pomegranate_01', 'wooden_cutting_board', 'wooden_table_02']) {
  await save(name + '_4k.gltf', name + '.glb', await model(name));
}
await writeFile(join(root, 'src/showcaseFiles.json'), JSON.stringify(files, null, 2) + '\n');
console.log('Packaged demo assets', files);
