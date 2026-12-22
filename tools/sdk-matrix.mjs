// Exercise the built ESM entry on actual WebGPU. Only one render target
// and one GPU readback buffer are live at a time. No per-frame files.
import { cases, fixture } from './lighting-fixtures.mjs';
import { mkdirSync, writeFileSync } from 'node:fs';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { createCanvas, ImageData } from '@napi-rs/canvas';
import { pathToFileURL } from 'node:url';
import { gpuTarget } from './gpu-target.mjs';
const previous = process.env.QUASIRAY_REFERENCE;
const compare = process.argv.includes('--compare-motion');
const lens = process.argv.includes('--lens');
const glassCases = ['clear-glass', 'amber-glass', 'two-lenses', 'moving-glass', 'frosted-glass'];
const quick = process.argv.includes('--quick');
const groups = process.argv.slice(2).filter(k => !k.startsWith('--'));
const mode = process.argv.includes('--standard') ? 'standard' : 'dynamic';
const width = 384, height = 256;

async function run() {
  if (lens) assert(compare, 'Use --lens with --compare-motion to compare jittered glass paths');
  if (previous && !compare) assert.equal(mode, 'standard', 'Older SDK comparison requires --standard');
  const current = new URL('../dist-sdk/index.js', import.meta.url).href;
  const prior = previous && pathToFileURL(previous).href;
  if (compare) {
    assert(prior && prior !== current, 'Set QUASIRAY_REFERENCE to a different, compatible SDK for --compare-motion');
    assert(!process.argv.some(v => ['--sheet', '--report', '--json'].includes(v)), 'Run reports separately from --compare-motion');
  }
  const gpu = await gpuTarget(width, height, { timestamps: false, minimumLimits: true });
  try {
    if (!compare) return await replay(gpu, prior || current, !!prior);
    // Keep just the reference digests. Both builds use the same device,
    // including the very first frame after a scene or tier change.
    const expected = new Map();
    await replay(gpu, prior, false, (label, digest) => expected.set(label, digest));
    const total = expected.size;
    assert(total > 0);
    await replay(gpu, current, false, (label, digest) => {
      assert.equal(digest, expected.get(label), 'Pixel mismatch at ' + label);
      expected.delete(label);
    });
    assert.equal(expected.size, 0, 'Missing candidate frames');
    console.log('Matched', total, mode, 'frames against', previous);
  } finally {
    gpu.dispose();
  }
}

async function replay(gpu, url, legacy, check) {
  const { QuasiRayRenderer } = await import(url);
  const rows = [];
  const { errors, pixels: read } = gpu;
  const renderer = gpu.newRenderer();

  function warmth(data) {
    const r = gpu.bgra ? 2 : 0;
    let total = 0;
    for (let j = 0; j < data.length; j+=4) total+=data[j+r]-data[j+2-r];
    return Math.round(4000*total/data.length)/1000;
  }
  const test = groups.length ? groups : lens ? glassCases : quick ? ['plaster', 'clear-glass', 'transparent-sheet', 'skin', 'dynamic-only'] : cases;
  let gi, prev, camera;
  let count = 0, caseName = '';
  async function draw() {
    await gpu.renderFrame(gi);
    count++;
    if (check) {
      const label = [caseName, 'frame', count].join(' ');
      check(label, createHash('sha256').update(await read()).digest('hex'));
    }
  }
  const tiers = quick ? ['ultra', 'balanced'] : ['ultra', 'high', 'balanced', 'eco'];
  const cols = Math.min(test.length, 4);
  if (process.argv.includes('--sheet')) mkdirSync('artifacts', { recursive: true });
  const sheet = process.argv.includes('--sheet') && createCanvas(cols*192, Math.ceil(test.length/cols)*128);
  try {
    for (const [i, name] of test.entries()) {
      const f = fixture(name);
      console.log('Testing', mode, name);
      if (!gi) {
        camera = f.camera;
        gi = new QuasiRayRenderer(renderer, f.scene, camera, {
          lighting: mode, quality: 'ultra', proxyBudget: 4096, autoExposure: false, hdri: 'studio',
          dof: lens ? { lensRadius: .012, focusDistance: 2.5 } : undefined,
        });
        await gi.init();
      } else {
        camera.copy(f.camera);
        gi.setScene(f.scene);
        if (!legacy) await gi.prepareScene();
        prev.dispose();
      }
      prev = f;
      gi.settings.hdriExposure = name === 'dark' ? .018 : .28;
      const view = t => {
        f.pose(t);
        if (f.camera !== camera) camera.copy(f.camera);
      };
      for (const tier of tiers) {
        caseName = name + ' ' + tier;
        gi.setQuality(tier);
        const expectedPasses = mode === 'dynamic' || tier === 'ultra' || tier === 'high' ? 3 : 2;
        assert.equal(gi.settings.atrousPasses, expectedPasses);
        if (tier === 'ultra') assert.equal(gi.settings.causticPhotons, mode === 'dynamic' ? 16384 : 8192);
        view(0);
        gi.notifyLightChanged();
        gi.resetHistory();
        const checkGlass = !legacy && !compare && tier === 'ultra' && glassCases.includes(name);
        const ball = f.model.children[0];
        await draw();
        const firstGlass = checkGlass ? glassCore(await read(), ball, camera) : null;
        for (let k = 1; k < 7; k++) await draw();
        const start = await read();
        const startGlass = checkGlass ? glassCore(start, ball, camera) : null;
        for (let k = 1; k <= 8; k++) {
          view(k / 8);
          gi.notifyLightGliding();
          await draw();
        }
        const moving = await read();
        gi.notifyLightChanged();
        await draw();
        const stopGlass = checkGlass ? glassCore(await read(), ball, camera) : null;
        for (let k = 1; k < 7; k++) await draw();
        const held = await read();
        const stats = gi.getStats();
        const grid = stats.resolution;
        if (!legacy) assert.equal(stats.lighting, mode);
        assert.equal(stats.activeTier, tier);
        assert(stats.triangles > 0 && stats.gaussiansL0 > 0 && stats.instanceCount >= 2);
        assert.equal(grid.displayW, width);
        assert.equal(grid.displayH, height);
        if (lens) {
          assert(gi.settings.lensRadius > 0 && gi.engine.isTemporalUpscalerReady());
          assert(!gi.engine.nativeFootprints && grid.mode !== 'off' && grid.mode !== 'legacy-taa');
        }
        if (mode === 'dynamic') {
          const stride = lens ? 2 : 3;
          assert.equal(grid.traceW, Math.ceil(width / stride));
          assert.equal(grid.traceH, Math.ceil(height / stride));
          assert.equal(grid.mode, 'dlaa');
          if (!compare && tier === 'ultra' && (name === 'alpha-cutout' || name === 'transparent-sheet')) {
            assert.equal(gi.engine.nativeFootprints, name === 'alpha-cutout', 'Unexpected sampling mode for ' + name);
          }
          assert(stats.worldLighting.startsWith('world'), stats.worldLighting);
        }
        const entry = { name, tier, lighting: stats.worldLighting, trace: [grid.traceW,grid.traceH],
          start: summary(start), moving: summary(moving), held: summary(held),
          response: delta(start, moving), afterStop: delta(moving, held) };
        assert(entry.response > .45, 'Frozen output ' + JSON.stringify(entry));
        if (checkGlass) {
          entry.glassOpening = delta(firstGlass, startGlass);
          const lastGlass = glassCore(moving, ball, camera);
          entry.glassNext = delta(lastGlass, stopGlass);
          entry.glassStop = delta(lastGlass, glassCore(held, ball, camera));
          assert(entry.glassOpening < 12 && entry.glassNext < 12 && entry.glassStop < 10,
            'Unstable glass on first draw or after motion '+JSON.stringify(entry));
          if (mode === 'dynamic' && name === 'frosted-glass') {
            assert(Math.max(entry.glassOpening, entry.glassNext, entry.glassStop) < 2,
              'Frosted glass needed extra draws to settle '+JSON.stringify(entry));
          }
        }
        if (mode === 'dynamic' && !quick) {
          // Lock camera and geometry. Rendering a held view supplies a noise
          // control. Only change light flux and color in the following pass.
          for (let k = 0; k < 12; k++) await draw();
          const control = await read();
          const lamps = [f.source, ...f.emitters];
          const initial = lamps.map(l => [l.intensity, l.color.clone()]);
          for (const lamp of lamps) {
            lamp.intensity *= 3;
            lamp.color.setHex(0xff4522);
          }
          gi.notifyLightChanged();
          await draw();
          const first = await read();
          for (let k = 0; k < 11; k++) await draw();
          const relit = await read();
          entry.holdDelta = delta(held, control);
          entry.firstResponse = delta(first, control);
          entry.relight = delta(relit, control);
          entry.lateDelta = delta(first, relit);
          entry.warmShift = +(warmth(relit) - warmth(control)).toFixed(3);
          assert(entry.firstResponse > 3 * entry.holdDelta && entry.relight > 3 * entry.holdDelta && entry.warmShift > 0,
            'No isolated relighting response ' + JSON.stringify(entry));
          lamps.forEach((l,j) => { l.intensity = initial[j][0]; l.color.copy(initial[j][1]); });
          gi.notifyLightChanged();
        }
        rows.push(entry);
        if (sheet && tier === 'ultra') {
          if (gpu.bgra) {
            for (let j = 0; j < moving.length; j+=4) [moving[j], moving[j+2]] = [moving[j+2], moving[j]];
          }
          const source = createCanvas(width,height);
          source.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(moving),width,height),0,0);
          sheet.getContext('2d').drawImage(source,192*(i%cols),128*Math.floor(i/cols),192,128);
        }
      }
    }
    assert.equal(rows.length, test.length * tiers.length);
    const label = legacy ? 'reference' : mode;
    if (sheet) writeFileSync('artifacts/lighting-'+label+'.webp',sheet.toBuffer('image/webp', 92));
    const report = {adapter: gpu.adapter, version: gi.getStats().version, mode, frames:count, rows};
    if (process.argv.includes('--report')) {
      mkdirSync('artifacts', {recursive:true});
      writeFileSync('artifacts/lighting-'+label+'.json',JSON.stringify(report,null,2)+'\n');
    }
    const mean = rows.reduce((n,row) => n+row.afterStop,0) / rows.length;
    console.log('Passed',rows.length,'cases in',count,'frames. Mean post-stop RGB change',mean.toFixed(3));
    if (process.argv.includes('--json')) console.log(JSON.stringify(report));
  } finally {
    gi?.dispose();
    prev?.dispose();
    renderer.dispose();
  }
  assert.deepEqual(errors, []);
}
function summary(data) {
  let total = 0, lo = 255, hi = 0;
  const colors = new Set();
  for (let i = 0; i < data.length; i+=4) {
    const c = (data[i]+data[i+1]+data[i+2])/3;
    total += c;
    lo = Math.min(c,lo);
    hi = Math.max(c,hi);
    if (colors.size < 256) colors.add((data[i]<<16)|(data[i+1]<<8)|data[i+2]);
  }
  const mean = total * 4 / data.length;
  assert(mean > 1 && mean < 254 && hi-lo>12 && colors.size>64, 'Flat image '+[lo,mean,hi,colors.size]);
  return +mean.toFixed(3);
}
// The static background dominates whole-image scores. Follow the main
// sphere and stay inside its rim so edge coverage cannot mask noisy paths.
function glassCore(pixels, ball, camera) {
  const p = ball.getWorldPosition(ball.position.clone()).project(camera);
  const side = Math.floor(height/5);
  const x = Math.round((width*(1+p.x)-side)/2);
  const y = Math.round((height*(1-p.y)-side)/2);
  assert(x>=0 && y>=0 && x+side<=width && y+side<=height);
  const core = new Uint8Array(4*side*side);
  for (let j=0;j<side;j++) {
    const i = 4*((y+j)*width+x);
    core.set(pixels.subarray(i,i+4*side),4*j*side);
  }
  return core;
}

function delta(a,b) {
  let sum = 0;
  for (let i = 0; i<a.length; i+=4) {
    sum += Math.abs(a[i]-b[i])+Math.abs(a[i+1]-b[i+1])+Math.abs(a[i+2]-b[i+2]);
  }
  return +(sum*4/(a.length*3)).toFixed(3);
}
run().then(()=>process.exit(0),err=>{console.error(err);process.exit(1)});
