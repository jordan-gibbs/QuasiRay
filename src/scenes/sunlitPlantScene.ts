import * as THREE from 'three/webgpu';
import { LabSceneHandle, SceneLightDescriptor } from './sceneTypes';

// ============================================================================
// Deterministic PRNG & 2D Procedural Noise Utilities
// ============================================================================

function createRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hash2i(ix: number, iy: number, seed: number): number {
  let n = Math.imul(ix, 374761393) + Math.imul(iy, 668265263) + Math.imul(seed, 1442695041);
  n = (n ^ (n >>> 13)) >>> 0;
  n = Math.imul(n, 1274126177) >>> 0;
  return ((n ^ (n >>> 16)) >>> 0) / 4294967296;
}

function tileableValueNoise(
  x: number,
  y: number,
  periodX: number,
  periodY: number,
  seed: number
): number {
  const xi = Math.floor(x);
  const yi = Math.floor(y);
  const fx = x - xi;
  const fy = y - yi;
  const u = fx * fx * (3 - 2 * fx);
  const v = fy * fy * (3 - 2 * fy);

  const x0 = ((xi % periodX) + periodX) % periodX;
  const x1 = (x0 + 1) % periodX;
  const y0 = ((yi % periodY) + periodY) % periodY;
  const y1 = (y0 + 1) % periodY;

  const a = hash2i(x0, y0, seed);
  const b = hash2i(x1, y0, seed);
  const c = hash2i(x0, y1, seed);
  const d = hash2i(x1, y1, seed);

  return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v;
}

function tileableFbm(
  u: number,
  v: number,
  basePeriodX: number,
  basePeriodY: number,
  octaves: number,
  seed: number
): number {
  let sum = 0;
  let amp = 0.5;
  let norm = 0;
  let px = basePeriodX;
  let py = basePeriodY;
  for (let o = 0; o < octaves; o++) {
    sum += amp * tileableValueNoise(u * px, v * py, px, py, seed + o * 97);
    norm += amp;
    amp *= 0.5;
    px *= 2;
    py *= 2;
  }
  return sum / norm;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp01((x - edge0) / (edge1 - edge0));
  return t * t * (3 - 2 * t);
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function makeCanvas(w: number, h: number): HTMLCanvasElement {
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  return canvas;
}

function finalizeCanvasTexture(
  canvas: HTMLCanvasElement,
  isSRGB: boolean,
  repeatX = 1,
  repeatY = 1,
  clampEdge = false
): THREE.CanvasTexture {
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = isSRGB ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  tex.wrapS = clampEdge ? THREE.ClampToEdgeWrapping : THREE.RepeatWrapping;
  tex.wrapT = clampEdge ? THREE.ClampToEdgeWrapping : THREE.RepeatWrapping;
  if (repeatX !== 1 || repeatY !== 1) {
    tex.repeat.set(repeatX, repeatY);
  }
  tex.anisotropy = 16;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Converts a scalar heightfield [0..1] into a tangent-space normal map CanvasTexture.
 * Uses Sobel gradients with +Y mapped upward in UV space (matching Three.js normalMap convention).
 */
function buildNormalTextureFromHeight(
  height: Float32Array,
  w: number,
  h: number,
  strength: number,
  tileable: boolean,
  repeatX = 1,
  repeatY = 1
): THREE.CanvasTexture {
  const canvas = makeCanvas(w, h);
  const ctx = canvas.getContext('2d')!;
  const img = ctx.createImageData(w, h);
  const out = img.data;

  const sample = (x: number, y: number): number => {
    const sx = tileable ? ((x % w) + w) % w : Math.max(0, Math.min(w - 1, x));
    const sy = tileable ? ((y % h) + h) % h : Math.max(0, Math.min(h - 1, y));
    return height[sy * w + sx];
  };

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const tl = sample(x - 1, y - 1);
      const tc = sample(x, y - 1);
      const tr = sample(x + 1, y - 1);
      const ml = sample(x - 1, y);
      const mr = sample(x + 1, y);
      const bl = sample(x - 1, y + 1);
      const bc = sample(x, y + 1);
      const br = sample(x + 1, y + 1);

      const dX = (tr + 2 * mr + br) - (tl + 2 * ml + bl);
      // Canvas y increases downward while UV v increases upward (flipY=true)
      const dY = (tl + 2 * tc + tr) - (bl + 2 * bc + br);

      let nx = -dX * strength;
      let ny = -dY * strength;
      let nz = 1.0;
      const invLen = 1.0 / Math.hypot(nx, ny, nz);
      nx *= invLen;
      ny *= invLen;
      nz *= invLen;

      const idx = (y * w + x) * 4;
      out[idx] = Math.round((nx * 0.5 + 0.5) * 255);
      out[idx + 1] = Math.round((ny * 0.5 + 0.5) * 255);
      out[idx + 2] = Math.round((nz * 0.5 + 0.5) * 255);
      out[idx + 3] = 255;
    }
  }

  ctx.putImageData(img, 0, 0);
  return finalizeCanvasTexture(canvas, false, repeatX, repeatY, !tileable);
}

// ============================================================================
// Procedural 512x512 Canvas Texture Generators
// ============================================================================

interface PbrTextureSet {
  map: THREE.CanvasTexture;
  normalMap: THREE.CanvasTexture;
  roughnessMap?: THREE.CanvasTexture;
}

/**
 * 1. Warm Honey Oak Plank Wood (512x512 albedo + normal + roughness)
 *    Rich grain rings, fine elongated medullary pores, plank seams, satin varnish roughness.
 */
function createOakWoodTextures(textures: THREE.Texture[]): PbrTextureSet {
  const W = 512;
  const H = 512;
  const albCanvas = makeCanvas(W, H);
  const albCtx = albCanvas.getContext('2d')!;
  const albImg = albCtx.createImageData(W, H);

  const rghCanvas = makeCanvas(W, H);
  const rghCtx = rghCanvas.getContext('2d')!;
  const rghImg = rghCtx.createImageData(W, H);

  const height = new Float32Array(W * H);

  const numPlanks = 5;
  const plankOffsets = [0.13, 0.47, 0.81, 0.29, 0.64];
  const plankTints = [1.03, 0.94, 1.06, 0.97, 0.91];

  for (let y = 0; y < H; y++) {
    const v = y / H;
    const plankF = v * numPlanks;
    const plankIdx = Math.min(numPlanks - 1, Math.floor(plankF));
    const pv = plankF - plankIdx;
    const seed = 101 + plankIdx * 37;
    const uShift = plankOffsets[plankIdx];
    const tint = plankTints[plankIdx];

    // Crisp micro-bevel seam between oak planks
    const edgeDist = Math.min(pv, 1.0 - pv);
    const seamFactor = smoothstep(0.0, 0.022, edgeDist);

    for (let x = 0; x < W; x++) {
      const u = (x / W + uShift) % 1.0;

      // Sweeping cathedral wood-ring distortion along plank length
      const warp = tileableFbm(u, pv * 0.5, 4, 4, 4, seed) * 2.1;
      const fine = tileableFbm(u, v, 32, 8, 3, seed + 500);
      const poreNoise = tileableValueNoise(u * 128, v * 32, 128, 32, seed + 900);

      const ringPhase = (pv * 5.8 + warp * 1.45 + Math.sin(u * Math.PI * 2.0) * 0.35) * Math.PI * 2.0;
      const ringWave = 0.5 + 0.5 * Math.sin(ringPhase);
      const earlyLate = Math.pow(ringWave, 0.65);

      // Elongated fine oak vessel fibers
      const streak = tileableValueNoise(u * 16, v * 192, 16, 192, seed + 1300);
      const poreMask = smoothstep(0.76, 0.96, poreNoise) * 0.45;

      // Subtle warm honey-oak palette
      const baseR = lerp(138, 206, earlyLate) * tint;
      const baseG = lerp(89, 149, earlyLate) * tint;
      const baseB = lerp(47, 88, earlyLate) * tint;

      const microMod = 0.92 + 0.14 * streak + 0.08 * (fine - 0.5) - poreMask * 0.24;
      const seamDark = lerp(0.42, 1.0, seamFactor);

      const r = clamp01((baseR * microMod * seamDark) / 255);
      const g = clamp01((baseG * microMod * seamDark) / 255);
      const b = clamp01((baseB * microMod * seamDark) / 255);

      const idx = (y * W + x) * 4;
      albImg.data[idx] = Math.round(r * 255);
      albImg.data[idx + 1] = Math.round(g * 255);
      albImg.data[idx + 2] = Math.round(b * 255);
      albImg.data[idx + 3] = 255;

      // Heightfield: plank seams + subtle wood grain ridges + open pores
      const hVal = seamFactor * (0.62 + 0.18 * earlyLate + 0.12 * streak - 0.26 * poreMask);
      height[y * W + x] = hVal;

      // Satin-varnished oak roughness multiplier (effective roughness = mat.roughness 0.44 * [0.62..1.00] = 0.27..0.44)
      const rgh = clamp01(0.62 + (1.0 - earlyLate) * 0.16 + poreMask * 0.28 + (1.0 - seamFactor) * 0.32);
      const rghByte = Math.round(rgh * 255);
      rghImg.data[idx] = rghByte;
      rghImg.data[idx + 1] = rghByte;
      rghImg.data[idx + 2] = rghByte;
      rghImg.data[idx + 3] = 255;
    }
  }

  albCtx.putImageData(albImg, 0, 0);
  rghCtx.putImageData(rghImg, 0, 0);

  const map = finalizeCanvasTexture(albCanvas, true, 1, 1, false);
  const normalMap = buildNormalTextureFromHeight(height, W, H, 1.85, true, 1, 1);
  const roughnessMap = finalizeCanvasTexture(rghCanvas, false, 1, 1, false);
  textures.push(map, normalMap, roughnessMap);
  return { map, normalMap, roughnessMap };
}

/**
 * 2. High-Resolution Botanical Leaf (512x512 albedo + normal + roughness)
 *    UV contract: u=0.5 is central midrib, v=0 (canvas bottom) is petiole base, v=1 (canvas top) is tip.
 *    Deep chlorophyll green, lighter translucent midrib, curved pinnate branching veins, waxy cuticle roughness.
 */
function createBotanicalLeafTextures(textures: THREE.Texture[]): PbrTextureSet {
  const W = 512;
  const H = 512;
  const albCanvas = makeCanvas(W, H);
  const albCtx = albCanvas.getContext('2d')!;
  const albImg = albCtx.createImageData(W, H);

  const rghCanvas = makeCanvas(W, H);
  const rghCtx = rghCanvas.getContext('2d')!;
  const rghImg = rghCtx.createImageData(W, H);

  const height = new Float32Array(W * H);

  // Define 9 pairs of curved pinnate lateral veins emerging from central midrib
  const veinRoots: number[] = [];
  const veinCount = 9;
  for (let i = 0; i < veinCount; i++) {
    veinRoots.push(0.06 + (i / (veinCount - 1)) * 0.78);
  }

  for (let y = 0; y < H; y++) {
    // flipY=true -> canvas top (y=0) is v=1 (tip), canvas bottom (y=H-1) is v=0 (base)
    const v = 1.0 - y / (H - 1);

    for (let x = 0; x < W; x++) {
      const u = x / (W - 1);
      const s = u * 2.0 - 1.0; // [-1, +1]
      const absS = Math.abs(s);

      // Organic chlorophyll mottling & cellular micro-variation
      const mottle = tileableFbm(u, v, 6, 6, 4, 411);
      const cellMicro = tileableFbm(u, v, 32, 32, 2, 733);

      // 1. Central midrib tapering gracefully from base to tip
      const midribHalfW = lerp(0.036, 0.006, Math.pow(v, 0.72));
      const midribDist = absS / Math.max(0.003, midribHalfW);
      const midribMask = 1.0 - smoothstep(0.45, 1.15, midribDist);
      const midribRidge = Math.max(0, 1.0 - midribDist * midribDist);

      // 2. Curved pinnate lateral veins arching upward & outward from midrib
      let lateralMask = 0.0;
      let lateralRidge = 0.0;
      let subVeinMask = 0.0;

      for (let i = 0; i < veinCount; i++) {
        // Subtle natural bilateral offset between left and right sides
        const rootV = veinRoots[i] + (s >= 0 ? 0.0 : 0.016);
        const span = lerp(0.24, 0.11, rootV);
        // Arch upward toward tip as vein approaches outer margin
        const expectedV = rootV + span * Math.pow(absS, 0.78) + 0.055 * absS * absS;
        const veinHalfW = lerp(0.012, 0.0035, absS) * lerp(1.15, 0.55, rootV);
        const dv = Math.abs(v - expectedV);
        const m = (1.0 - smoothstep(veinHalfW * 0.4, veinHalfW * 1.45, dv)) * smoothstep(0.0, 0.06, absS);
        if (m > lateralMask) lateralMask = m;

        const r = Math.max(0, 1.0 - (dv / Math.max(0.002, veinHalfW * 1.35)) ** 2) * smoothstep(0.0, 0.05, absS);
        if (r > lateralRidge) lateralRidge = r;
      }

      // 3. Fine tertiary reticulate vein network
      const netA = Math.abs(Math.sin((v * 26.0 - absS * 12.0 + mottle * 1.4) * Math.PI));
      const netB = Math.abs(Math.sin((v * 18.0 + absS * 22.0 + cellMicro * 1.2) * Math.PI));
      subVeinMask = (1.0 - smoothstep(0.0, 0.14, Math.min(netA, netB))) * 0.28 * (1.0 - midribMask);

      // Inter-vein lamina pillowing (subtle lush botanical quilting)
      const quiltWave = 0.5 + 0.5 * Math.sin((v * 9.0 - absS * 2.6) * Math.PI * 2.0);
      const quiltHeight = quiltWave * 0.22 * (1.0 - midribMask) * smoothstep(0.0, 0.15, absS);

      // Rich botanical chlorophyll palette:
      // Deep lush forest green in mature center -> slightly lighter fresh sunlit chlorophyll toward tip & margins
      const tipBright = smoothstep(0.15, 0.92, v) * 0.18 + smoothstep(0.55, 0.98, absS) * 0.10;
      const mottleTone = (mottle - 0.5) * 0.22;

      let r = lerp(29, 52, clamp01(0.38 + tipBright + mottleTone));
      let g = lerp(74, 128, clamp01(0.45 + tipBright + mottleTone * 1.15));
      let b = lerp(24, 38, clamp01(0.35 + tipBright * 0.5 + mottleTone * 0.5));

      // Blend fine reticulate venation (subtle pale chartreuse glow)
      r = lerp(r, 82, subVeinMask);
      g = lerp(g, 146, subVeinMask);
      b = lerp(b, 42, subVeinMask);

      // Blend lateral veins (translucent bright sap-green)
      const latStrength = lateralMask * 0.72;
      r = lerp(r, 114, latStrength);
      g = lerp(g, 174, latStrength);
      b = lerp(b, 54, latStrength);

      // Blend central midrib (luminous pale yellow-green vascular stem)
      const midStrength = midribMask * 0.92;
      r = lerp(r, 144, midStrength);
      g = lerp(g, 196, midStrength);
      b = lerp(b, 74, midStrength);

      // Subtle darker chlorophyll line right along leaf outer margin rim
      const marginDark = 1.0 - 0.14 * smoothstep(0.88, 1.0, absS);
      const microTone = 0.96 + 0.08 * (cellMicro - 0.5);

      const idx = (y * W + x) * 4;
      albImg.data[idx] = Math.round(clamp01((r * marginDark * microTone) / 255) * 255);
      albImg.data[idx + 1] = Math.round(clamp01((g * marginDark * microTone) / 255) * 255);
      albImg.data[idx + 2] = Math.round(clamp01((b * marginDark * microTone) / 255) * 255);
      albImg.data[idx + 3] = 255;

      // Embossed heightfield: strong midrib + crisp lateral veins + subtle inter-vein quilt + micro cells
      const hVal =
        0.30 +
        midribRidge * 0.48 +
        lateralRidge * 0.24 +
        subVeinMask * 0.08 +
        quiltHeight * 0.16 +
        cellMicro * 0.06;
      height[y * W + x] = clamp01(hVal);

      // Glossy waxy cuticle multiplier (effective = mat.roughness 0.36 * [0.62..1.00] = 0.22..0.36, matte veins)
      const veinMatte = Math.max(midribMask * 0.30, lateralMask * 0.22);
      const rgh = clamp01(0.62 + mottle * 0.14 + cellMicro * 0.08 + veinMatte);
      const rghByte = Math.round(rgh * 255);
      rghImg.data[idx] = rghByte;
      rghImg.data[idx + 1] = rghByte;
      rghImg.data[idx + 2] = rghByte;
      rghImg.data[idx + 3] = 255;
    }
  }

  albCtx.putImageData(albImg, 0, 0);
  rghCtx.putImageData(rghImg, 0, 0);

  const map = finalizeCanvasTexture(albCanvas, true, 1, 1, true);
  const normalMap = buildNormalTextureFromHeight(height, W, H, 2.4, false, 1, 1);
  const roughnessMap = finalizeCanvasTexture(rghCanvas, false, 1, 1, true);
  textures.push(map, normalMap, roughnessMap);
  return { map, normalMap, roughnessMap };
}

/**
 * 3. Hand-Thrown Tuscan Terracotta Clay (512x512 albedo + porous normal + matte roughness)
 *    Warm earthy clay with subtle pottery wheel striations, mineral salt-bloom patina, porous grog.
 */
function createTerracottaTextures(textures: THREE.Texture[]): PbrTextureSet {
  const W = 512;
  const H = 512;
  const albCanvas = makeCanvas(W, H);
  const albCtx = albCanvas.getContext('2d')!;
  const albImg = albCtx.createImageData(W, H);

  const rghCanvas = makeCanvas(W, H);
  const rghCtx = rghCanvas.getContext('2d')!;
  const rghImg = rghCtx.createImageData(W, H);

  const height = new Float32Array(W * H);

  for (let y = 0; y < H; y++) {
    const v = 1.0 - y / (H - 1);
    // Horizontal pottery wheel throwing ridges
    const wheelWave =
      0.5 * Math.sin(v * Math.PI * 52.0) +
      0.3 * Math.sin(v * Math.PI * 118.0 + 1.2) +
      0.2 * Math.sin(v * Math.PI * 24.0);

    // Subtle aged mineral patina near damp base & sculpted rolled Tuscan rim lip
    const patinaBand =
      smoothstep(0.22, 0.04, v) * 0.34 +
      smoothstep(0.56, 0.72, v) * smoothstep(0.90, 0.72, v) * 0.30;

    for (let x = 0; x < W; x++) {
      const u = x / W;
      const cloud = tileableFbm(u, v, 6, 6, 4, 809);
      const grain = tileableFbm(u, v, 32, 32, 3, 1217);
      const pore = tileableValueNoise(u * 128, v * 128, 128, 128, 1607);
      const speck = tileableValueNoise(u * 96, v * 96, 96, 96, 1993);

      const pitMask = smoothstep(0.84, 0.99, pore);
      const grogLight = smoothstep(0.88, 0.98, speck);

      // Rich Tuscan terracotta clay base
      let r = lerp(164, 206, cloud) + wheelWave * 5.0;
      let g = lerp(80, 114, cloud) + wheelWave * 3.0;
      let b = lerp(52, 78, cloud) + wheelWave * 2.0;

      // Subtle mineral efflorescence (chalky warm ivory salt bloom)
      const patina = clamp01(patinaBand * smoothstep(0.38, 0.80, cloud) * 0.75);
      r = lerp(r, 214, patina);
      g = lerp(g, 194, patina);
      b = lerp(b, 174, patina);

      // Fine sandy clay grog & dark firing pores
      const micro = 0.92 + 0.16 * grain - pitMask * 0.18 + grogLight * 0.10;

      const idx = (y * W + x) * 4;
      albImg.data[idx] = Math.round(clamp01((r * micro) / 255) * 255);
      albImg.data[idx + 1] = Math.round(clamp01((g * micro) / 255) * 255);
      albImg.data[idx + 2] = Math.round(clamp01((b * micro) / 255) * 255);
      albImg.data[idx + 3] = 255;

      height[y * W + x] = clamp01(
        0.55 + wheelWave * 0.08 + (grain - 0.5) * 0.24 - pitMask * 0.34 + grogLight * 0.14
      );

      // Unglazed matte porous terracotta multiplier (effective = mat.roughness 0.84 * [0.90..1.00] = 0.76..0.84)
      const rgh = clamp01(0.90 + (1.0 - cloud) * 0.05 + pitMask * 0.06 + patina * 0.05);
      const rghByte = Math.round(rgh * 255);
      rghImg.data[idx] = rghByte;
      rghImg.data[idx + 1] = rghByte;
      rghImg.data[idx + 2] = rghByte;
      rghImg.data[idx + 3] = 255;
    }
  }

  albCtx.putImageData(albImg, 0, 0);
  rghCtx.putImageData(rghImg, 0, 0);

  const map = finalizeCanvasTexture(albCanvas, true, 1, 1, false);
  const normalMap = buildNormalTextureFromHeight(height, W, H, 2.2, true, 1, 1);
  const roughnessMap = finalizeCanvasTexture(rghCanvas, false, 1, 1, false);
  textures.push(map, normalMap, roughnessMap);
  return { map, normalMap, roughnessMap };
}

/**
 * 4. Rich Organic Potting Soil (256x256 albedo + bumpy normal)
 */
function createSoilTextures(textures: THREE.Texture[]): PbrTextureSet {
  const W = 256;
  const H = 256;
  const albCanvas = makeCanvas(W, H);
  const albCtx = albCanvas.getContext('2d')!;
  const albImg = albCtx.createImageData(W, H);
  const height = new Float32Array(W * H);

  for (let y = 0; y < H; y++) {
    const v = y / H;
    for (let x = 0; x < W; x++) {
      const u = x / W;
      const clump = tileableFbm(u, v, 8, 8, 4, 2111);
      const grit = tileableFbm(u, v, 32, 32, 3, 2417);
      const perlite = tileableValueNoise(u * 64, v * 64, 64, 64, 2719);
      const bark = tileableValueNoise(u * 24, v * 48, 24, 48, 2903);

      const isPerlite = smoothstep(0.92, 0.985, perlite);
      const isBark = smoothstep(0.78, 0.90, bark) * (1.0 - isPerlite);

      let r = lerp(24, 54, clump * 0.65 + grit * 0.35);
      let g = lerp(17, 39, clump * 0.65 + grit * 0.35);
      let b = lerp(12, 27, clump * 0.65 + grit * 0.35);

      // Warm reddish-brown pine bark chips
      r = lerp(r, 82, isBark * 0.7);
      g = lerp(g, 52, isBark * 0.7);
      b = lerp(b, 32, isBark * 0.7);

      // Tiny pale mineral perlite grains
      r = lerp(r, 178, isPerlite * 0.75);
      g = lerp(g, 170, isPerlite * 0.75);
      b = lerp(b, 156, isPerlite * 0.75);

      const idx = (y * W + x) * 4;
      albImg.data[idx] = Math.round(clamp01(r / 255) * 255);
      albImg.data[idx + 1] = Math.round(clamp01(g / 255) * 255);
      albImg.data[idx + 2] = Math.round(clamp01(b / 255) * 255);
      albImg.data[idx + 3] = 255;

      height[y * W + x] = clamp01(clump * 0.55 + grit * 0.35 + isBark * 0.14 + isPerlite * 0.12);
    }
  }

  albCtx.putImageData(albImg, 0, 0);
  const map = finalizeCanvasTexture(albCanvas, true, 2, 2, false);
  const normalMap = buildNormalTextureFromHeight(height, W, H, 3.2, true, 2, 2);
  textures.push(map, normalMap);
  return { map, normalMap };
}

/**
 * 5. Conservatory Warm Limestone & Pale Terracotta Floor Tiles (512x512 albedo + normal + roughness)
 */
function createLimestoneTileTextures(textures: THREE.Texture[]): PbrTextureSet {
  const W = 512;
  const H = 512;
  const albCanvas = makeCanvas(W, H);
  const albCtx = albCanvas.getContext('2d')!;
  const albImg = albCtx.createImageData(W, H);

  const rghCanvas = makeCanvas(W, H);
  const rghCtx = rghCanvas.getContext('2d')!;
  const rghImg = rghCtx.createImageData(W, H);

  const height = new Float32Array(W * H);
  const tiles = 4;

  for (let y = 0; y < H; y++) {
    const v = y / H;
    const ty = Math.floor(v * tiles);
    const tv = v * tiles - ty;

    for (let x = 0; x < W; x++) {
      const u = x / W;
      const tx = Math.floor(u * tiles);
      const tu = u * tiles - tx;

      const tileSeed = 3100 + tx * 31 + ty * 127;
      const tileTone = hash2i(tx, ty, 3331);
      const tileWarmth = hash2i(tx + 7, ty + 13, 3571);

      const dEdge = Math.min(Math.min(tu, 1.0 - tu), Math.min(tv, 1.0 - tv));
      const groutMask = smoothstep(0.012, 0.032, dEdge);

      const stone = tileableFbm(u, v, 8, 8, 4, tileSeed);
      const vein = tileableFbm(u * 1.5 + stone * 0.25, v * 0.8, 12, 12, 3, tileSeed + 99);
      const grain = tileableValueNoise(u * 96, v * 96, 96, 96, 3779);

      // Subtle warm honed travertine-limestone with faint terracotta blush
      const baseR = lerp(198, 222, tileTone) + lerp(-4, 8, tileWarmth);
      const baseG = lerp(180, 204, tileTone) + lerp(-5, 3, tileWarmth);
      const baseB = lerp(158, 182, tileTone) + lerp(-7, 2, tileWarmth);

      const stoneMod = 0.90 + 0.14 * stone + 0.08 * (vein - 0.5) + 0.03 * (grain - 0.5);

      // Recessed warm mortar grout
      const r = lerp(142, baseR * stoneMod, groutMask);
      const g = lerp(131, baseG * stoneMod, groutMask);
      const b = lerp(117, baseB * stoneMod, groutMask);

      const idx = (y * W + x) * 4;
      albImg.data[idx] = Math.round(clamp01(r / 255) * 255);
      albImg.data[idx + 1] = Math.round(clamp01(g / 255) * 255);
      albImg.data[idx + 2] = Math.round(clamp01(b / 255) * 255);
      albImg.data[idx + 3] = 255;

      height[y * W + x] = clamp01(groutMask * (0.72 + 0.16 * stone + 0.06 * grain) + (1 - groutMask) * 0.18);

      // Honed stone multiplier (effective = mat.roughness 0.78 * [0.72..1.00] = 0.56..0.78)
      const rgh = lerp(1.0, clamp01(0.72 + (1.0 - stone) * 0.16 + grain * 0.06), groutMask);
      const rghByte = Math.round(rgh * 255);
      rghImg.data[idx] = rghByte;
      rghImg.data[idx + 1] = rghByte;
      rghImg.data[idx + 2] = rghByte;
      rghImg.data[idx + 3] = 255;
    }
  }

  albCtx.putImageData(albImg, 0, 0);
  rghCtx.putImageData(rghImg, 0, 0);

  const map = finalizeCanvasTexture(albCanvas, true, 3.0, 3.2, false);
  const normalMap = buildNormalTextureFromHeight(height, W, H, 1.4, true, 3.0, 3.2);
  const roughnessMap = finalizeCanvasTexture(rghCanvas, false, 3.0, 3.2, false);
  textures.push(map, normalMap, roughnessMap);
  return { map, normalMap, roughnessMap };
}

/**
 * 6. Warm Sunlit Venetian Lime-Plaster Wall (512x512 albedo + delicate trowel normal)
 */
function createPlasterTextures(textures: THREE.Texture[]): PbrTextureSet {
  const W = 512;
  const H = 512;
  const albCanvas = makeCanvas(W, H);
  const albCtx = albCanvas.getContext('2d')!;
  const albImg = albCtx.createImageData(W, H);
  const height = new Float32Array(W * H);

  for (let y = 0; y < H; y++) {
    const v = y / H;
    for (let x = 0; x < W; x++) {
      const u = x / W;
      const wash = tileableFbm(u, v, 4, 4, 4, 4111);
      const trowel = tileableFbm(u + wash * 0.18, v - wash * 0.12, 8, 6, 3, 4447);
      const tooth = tileableValueNoise(u * 128, v * 128, 128, 128, 4801);

      const tone = 0.94 + 0.08 * (wash - 0.5) + 0.05 * (trowel - 0.5) + 0.02 * (tooth - 0.5);
      const r = 238 * tone;
      const g = 227 * tone;
      const b = 210 * tone;

      const idx = (y * W + x) * 4;
      albImg.data[idx] = Math.round(clamp01(r / 255) * 255);
      albImg.data[idx + 1] = Math.round(clamp01(g / 255) * 255);
      albImg.data[idx + 2] = Math.round(clamp01(b / 255) * 255);
      albImg.data[idx + 3] = 255;

      height[y * W + x] = clamp01(0.5 + (trowel - 0.5) * 0.35 + (tooth - 0.5) * 0.18);
    }
  }

  albCtx.putImageData(albImg, 0, 0);
  const map = finalizeCanvasTexture(albCanvas, true, 2.0, 1.8, false);
  const normalMap = buildNormalTextureFromHeight(height, W, H, 0.75, true, 2.0, 1.8);
  textures.push(map, normalMap);
  return { map, normalMap };
}

// ============================================================================
// Procedural Geometry Builders (Botanical Leaves, Tapered Stems, Vessels)
// ============================================================================

interface LeafSculptParams {
  length: number;
  width: number;
  archDroop: number;
  tipCurl: number;
  midribFold: number;
  lobeDepth: number;
  edgeWaveAmp: number;
  edgeWaveFreq: number;
  edgeWavePhase: number;
  asymmetry: number;
}

/**
 * Builds a custom sculpted parametric tropical Monstera/Ficus leaf BufferGeometry:
 *  - Heart-lanceolate cordate silhouette with rounded basal lobes & acuminate drip-tip
 *  - Central midrib dihedral fold + convex lamina pillowing + subtle vein ribs
 *  - Arched longitudinal droop, soft tip curl, asymmetric organic margin waves
 *  - Clean (u, v) mapping matching createBotanicalLeafTextures() & smooth computeVertexNormals()
 */
function createBotanicalLeafGeometry(p: LeafSculptParams): THREE.BufferGeometry {
  const segU = 8;
  const segV = 10;
  const cols = segU + 1;
  const rows = segV + 1;
  const vertCount = cols * rows;

  const positions = new Float32Array(vertCount * 3);
  const uvs = new Float32Array(vertCount * 2);
  const indices: number[] = [];

  for (let iv = 0; iv <= segV; iv++) {
    const v = iv / segV;

    // Heart-lanceolate silhouette: rapid rounded cordate swell peaking near v~0.29,
    // full convex mid-blade, tapering cleanly to an acuminate drip-tip at v=1
    const rawW = Math.sin(Math.pow(v, 0.56) * Math.PI);
    const tipPinch = 1.0 - 0.18 * Math.pow(v, 3.0);
    const marginRuffle = 1.0 + 0.032 * Math.sin(v * Math.PI * 6.0) * Math.sin(v * Math.PI);
    const minHalfW = v < 0.5 ? 0.0022 : 0.0009;
    const halfW = Math.max(minHalfW, 0.5 * p.width * rawW * tipPinch * marginRuffle);

    // Smooth cordate basal sinus envelope (0 at petiole attachment v=0, peaks at basal lobes v~0.12)
    const lobeEnv = Math.sin(Math.min(1.0, v / 0.36) * Math.PI) * Math.exp(-v * 2.4);

    // Longitudinal spine arch & graceful tip curl
    const zSpine = v * p.length * (1.0 - 0.13 * p.archDroop * v * v);
    const tipT = Math.max(0.0, (v - 0.56) / 0.44);
    const ySpine =
      p.length *
      (0.085 * Math.sin(v * Math.PI * 0.85) -
        p.archDroop * 0.44 * Math.pow(v, 2.05) -
        p.tipCurl * 0.24 * Math.pow(tipT, 2.2));

    const envV = Math.sin(v * Math.PI);

    for (let iu = 0; iu <= segU; iu++) {
      const u = iu / segU;
      const s = u * 2.0 - 1.0; // [-1, +1]
      const absS = Math.abs(s);

      // Lateral blade position with subtle natural asymmetric sweep
      const x = s * halfW + p.asymmetry * p.length * v * v;

      // Cordate basal lobes tuck gracefully behind petiole attachment
      const basalSinus = -p.lobeDepth * p.length * lobeEnv * Math.sin(absS * Math.PI * 0.82);
      const z = zSpine + basalSinus;

      // Cross-sectional midrib fold (upward V-cup near midrib, convex pillowing out to margin)
      const midribCup =
        p.midribFold * p.length * (0.42 * Math.pow(absS, 0.82) - 0.24 * absS * absS) * envV;

      // Subtle sculpted lateral vein corrugation catching oblique afternoon sun
      const veinCoord = v * 9.0 - absS * 2.2;
      const veinPillow =
        0.0042 * p.length * Math.sin(veinCoord * Math.PI * 2.0) * Math.sin(absS * Math.PI) * envV;

      // Asymmetric organic edge wave strongest along outer margins
      const wavePhase = s >= 0 ? p.edgeWavePhase : p.edgeWavePhase + 1.65;
      const edgeWave =
        p.edgeWaveAmp *
        p.length *
        (absS * absS) *
        Math.sin(v * p.edgeWaveFreq * Math.PI + wavePhase) *
        envV;

      const y = ySpine + midribCup + veinPillow + edgeWave;

      const vi = iv * cols + iu;
      positions[vi * 3] = x;
      positions[vi * 3 + 1] = y;
      positions[vi * 3 + 2] = z;
      uvs[vi * 2] = u;
      uvs[vi * 2 + 1] = v;
    }
  }

  // Winding order (a, b, d) and (b, c, d) yields upward (+Y) top-cuticle normals
  for (let iv = 0; iv < segV; iv++) {
    for (let iu = 0; iu < segU; iu++) {
      const a = iv * cols + iu;
      const b = (iv + 1) * cols + iu;
      const c = (iv + 1) * cols + (iu + 1);
      const d = iv * cols + (iu + 1);
      indices.push(a, b, d);
      indices.push(b, c, d);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Builds a naturally tapered botanical petiole stem using THREE.TubeGeometry along a 3D CatmullRomCurve3.
 */
function createTaperedStemGeometry(
  curve: THREE.CatmullRomCurve3,
  tubularSegments: number,
  radialSegments: number,
  radiusBase: number,
  radiusTip: number
): THREE.BufferGeometry {
  const geo = new THREE.TubeGeometry(curve, tubularSegments, radiusBase, radialSegments, false);
  const posAttr = geo.getAttribute('position') as THREE.BufferAttribute;
  const ringStride = radialSegments + 1;
  const center = new THREE.Vector3();
  const vert = new THREE.Vector3();

  for (let i = 0; i <= tubularSegments; i++) {
    const t = i / tubularSegments;
    curve.getPointAt(t, center);
    // Smooth botanical taper with subtle collar swell at base
    const scale = lerp(1.0, radiusTip / radiusBase, Math.pow(t, 0.85));
    for (let j = 0; j <= radialSegments; j++) {
      const idx = i * ringStride + j;
      vert.fromBufferAttribute(posAttr, idx);
      vert.sub(center).multiplyScalar(scale).add(center);
      posAttr.setXYZ(idx, vert.x, vert.y, vert.z);
    }
  }
  posAttr.needsUpdate = true;
  geo.computeVertexNormals();
  return geo;
}

/**
 * Builds the Tuscan terracotta saucer dish (LatheGeometry, base flush at local y = 0).
 */
function createTerracottaSaucerGeometry(): THREE.LatheGeometry {
  const pts: THREE.Vector2[] = [
    new THREE.Vector2(0.0, 0.0),
    new THREE.Vector2(0.145, 0.0),
    new THREE.Vector2(0.162, 0.003),
    new THREE.Vector2(0.178, 0.012),
    new THREE.Vector2(0.194, 0.025),
    new THREE.Vector2(0.206, 0.036),
    new THREE.Vector2(0.208, 0.043),
    new THREE.Vector2(0.201, 0.046),
    new THREE.Vector2(0.192, 0.042),
    new THREE.Vector2(0.180, 0.030),
    new THREE.Vector2(0.164, 0.019),
    new THREE.Vector2(0.142, 0.0145),
    new THREE.Vector2(0.0, 0.0145),
  ];
  const geo = new THREE.LatheGeometry(pts, 32);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Builds the flared curved Tuscan terracotta pot with a sculpted rolled rim lip
 * (local y = 0.014 resting cleanly inside saucer -> local y = 0.460 => world y = 1.240).
 */
function createTerracottaPotGeometry(): THREE.LatheGeometry {
  const pts: THREE.Vector2[] = [
    // Flat bottom resting inside saucer
    new THREE.Vector2(0.0, 0.014),
    new THREE.Vector2(0.128, 0.014),
    new THREE.Vector2(0.138, 0.022),
    // Graceful swelling terracotta body
    new THREE.Vector2(0.150, 0.055),
    new THREE.Vector2(0.166, 0.110),
    new THREE.Vector2(0.184, 0.175),
    new THREE.Vector2(0.201, 0.245),
    new THREE.Vector2(0.214, 0.310),
    new THREE.Vector2(0.223, 0.365),
    // Classic collar shoulder groove beneath rolled rim
    new THREE.Vector2(0.225, 0.392),
    new THREE.Vector2(0.220, 0.402),
    // Sculpted thick rolled Tuscan rim lip
    new THREE.Vector2(0.236, 0.408),
    new THREE.Vector2(0.246, 0.422),
    new THREE.Vector2(0.248, 0.440),
    new THREE.Vector2(0.243, 0.454),
    new THREE.Vector2(0.233, 0.460), // Top peak at local y = 0.460 -> world y = 1.240
    new THREE.Vector2(0.220, 0.458),
    new THREE.Vector2(0.211, 0.448),
    // Inner pot wall descending past soil mound line
    new THREE.Vector2(0.208, 0.425),
    new THREE.Vector2(0.203, 0.388),
    new THREE.Vector2(0.194, 0.340),
    new THREE.Vector2(0.0, 0.340),
  ];
  const geo = new THREE.LatheGeometry(pts, 36);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Builds the hand-blown sea-glass watering carafe (closed watertight LatheGeometry manifold
 * for crisp Beer-Lambert glass refraction & focused spectral caustics on the oak table).
 */
function createSeaGlassCarafeGeometry(): THREE.LatheGeometry {
  const pts: THREE.Vector2[] = [
    // Slightly raised punty base (0.5mm clearance above tabletop y=0.78 avoids coplanar grazing)
    new THREE.Vector2(0.0, 0.0006),
    new THREE.Vector2(0.054, 0.0006),
    new THREE.Vector2(0.066, 0.006),
    // Plump hand-blown bulbous belly (acts as a crisp optical lens for turquoise caustics)
    new THREE.Vector2(0.080, 0.022),
    new THREE.Vector2(0.092, 0.046),
    new THREE.Vector2(0.098, 0.074),
    new THREE.Vector2(0.099, 0.100),
    new THREE.Vector2(0.094, 0.126),
    // Sweeping botanical decanter shoulder
    new THREE.Vector2(0.082, 0.152),
    new THREE.Vector2(0.065, 0.175),
    new THREE.Vector2(0.048, 0.196),
    new THREE.Vector2(0.036, 0.216),
    // Graceful slender pouring neck
    new THREE.Vector2(0.031, 0.236),
    new THREE.Vector2(0.030, 0.256),
    new THREE.Vector2(0.033, 0.274),
    // Flared hand-blown pouring lip
    new THREE.Vector2(0.039, 0.292),
    new THREE.Vector2(0.045, 0.306),
    new THREE.Vector2(0.044, 0.313),
    new THREE.Vector2(0.038, 0.315),
    // Smooth optical meniscus cap closing the mouth cleanly
    new THREE.Vector2(0.030, 0.308),
    new THREE.Vector2(0.023, 0.296),
    new THREE.Vector2(0.015, 0.289),
    new THREE.Vector2(0.007, 0.286),
    new THREE.Vector2(0.0, 0.285),
  ];
  const geo = new THREE.LatheGeometry(pts, 52);
  geo.computeVertexNormals();
  return geo;
}

// ============================================================================
// Helper: Clean Shadow-Configured Box Builder
// ============================================================================

function addBox(
  parent: THREE.Object3D,
  w: number,
  h: number,
  d: number,
  x: number,
  y: number,
  z: number,
  mat: THREE.Material,
  name: string,
  castShadow = true,
  receiveShadow = true
): THREE.Mesh {
  const geo = new THREE.BoxGeometry(w, h, d);
  const mesh = new THREE.Mesh(geo, mat);
  mesh.name = name;
  mesh.position.set(x, y, z);
  mesh.castShadow = castShadow;
  mesh.receiveShadow = receiveShadow;
  parent.add(mesh);
  return mesh;
}

// ============================================================================
// Main Scene Factory: Sunlit Conservatory Potted Plant
// ============================================================================

/**
 * Museum-grade procedural sunlit conservatory corner scene:
 *  - Warm sunlit Venetian plaster room with limestone/terracotta tile floor
 *  - Recessed architectural left window with deep sill, timber frame & 2x2 mullions
 *  - Warm honey-oak conservatory table with procedural wood grain & satin clearcoat
 *  - Sculpted Tuscan terracotta pot & saucer, organic soil mound & 14 smooth river pebbles
 *  - 28 manually sculpted, backlit-SSS Monstera/Ficus leaves on tapered curved stems (dynamic breeze!)
 *  - Hand-blown sea-glass watering carafe with Beer-Lambert refraction & spectral caustics
 */
export function createSunlitPlantScene(): LabSceneHandle {
  const scene = new THREE.Scene();
  // Luminous pale golden-blue afternoon sky visible through the conservatory window mullions
  scene.background = new THREE.Color(0xdbe9f7);

  const createdTextures: THREE.Texture[] = [];
  const rng = createRng(20260417);

  // --------------------------------------------------------------------------
  // Procedural 512x512 Canvas PBR Textures & Materials
  // --------------------------------------------------------------------------
  const oakTex = createOakWoodTextures(createdTextures);
  const leafTex = createBotanicalLeafTextures(createdTextures);
  const terraTex = createTerracottaTextures(createdTextures);
  const soilTex = createSoilTextures(createdTextures);
  const floorTex = createLimestoneTileTextures(createdTextures);
  const plasterTex = createPlasterTextures(createdTextures);

  const plasterMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: plasterTex.map,
    normalMap: plasterTex.normalMap,
    normalScale: new THREE.Vector2(0.32, 0.32),
    roughness: 0.88,
    metalness: 0.0,
  });

  const trimPlasterMat = new THREE.MeshStandardMaterial({
    color: 0xf4ede0,
    roughness: 0.80,
    metalness: 0.0,
  });

  const floorMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: floorTex.map,
    normalMap: floorTex.normalMap,
    normalScale: new THREE.Vector2(0.55, 0.55),
    roughnessMap: floorTex.roughnessMap,
    roughness: 0.78,
    metalness: 0.0,
  });

  // Warm weathered cedar/walnut architectural window frame & cross mullions
  const mullionWoodMat = new THREE.MeshStandardMaterial({
    color: 0x866144,
    map: oakTex.map,
    normalMap: oakTex.normalMap,
    normalScale: new THREE.Vector2(0.45, 0.45),
    roughness: 0.62,
    metalness: 0.0,
  });

  // Honey-oak conservatory table with satin varnish clearcoat
  const oakTableMat = new THREE.MeshPhysicalMaterial({
    color: 0xffffff,
    map: oakTex.map,
    normalMap: oakTex.normalMap,
    normalScale: new THREE.Vector2(0.55, 0.55),
    roughnessMap: oakTex.roughnessMap,
    roughness: 0.72,
    metalness: 0.0,
    clearcoat: 0.34,
    clearcoatRoughness: 0.18,
  });

  // Warm slightly darker oak for table apron & legs
  const oakLegMat = new THREE.MeshPhysicalMaterial({
    color: 0xe6d3bc,
    map: oakTex.map,
    normalMap: oakTex.normalMap,
    normalScale: new THREE.Vector2(0.45, 0.45),
    roughnessMap: oakTex.roughnessMap,
    roughness: 0.48,
    metalness: 0.0,
    clearcoat: 0.22,
    clearcoatRoughness: 0.22,
  });

  const brassFerruleMat = new THREE.MeshStandardMaterial({
    color: 0xd4ad62,
    roughness: 0.28,
    metalness: 0.88,
  });

  // Hand-thrown porous terracotta clay
  const terracottaMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: terraTex.map,
    normalMap: terraTex.normalMap,
    normalScale: new THREE.Vector2(0.85, 0.85),
    roughnessMap: terraTex.roughnessMap,
    roughness: 0.84,
    metalness: 0.0,
  });

  // Rich organic potting soil
  const soilMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: soilTex.map,
    normalMap: soilTex.normalMap,
    normalScale: new THREE.Vector2(1.35, 1.35),
    roughness: 0.94,
    metalness: 0.0,
  });

  // Botanical stem material (fleshy semi-waxy chlorophyll petiole)
  const stemMat = new THREE.MeshPhysicalMaterial({
    color: 0x3b6e26,
    roughness: 0.48,
    metalness: 0.0,
    clearcoat: 0.22,
    clearcoatRoughness: 0.28,
  });
  stemMat.userData.sss = { profile: 'foliage', weight: 0.55, thickness: 0.35, color: [0.42, 0.82, 0.14] };

  // Botanical leaf materials across 3 natural age tiers (all sharing one 512x512 atlas texture!)
  const makeLeafMat = (tintHex: number, clearcoat = 0.45): THREE.MeshPhysicalMaterial => {
    const mat = new THREE.MeshPhysicalMaterial({
      color: tintHex,
      map: leafTex.map,
      normalMap: leafTex.normalMap,
      normalScale: new THREE.Vector2(0.85, 0.85),
      roughnessMap: leafTex.roughnessMap,
      roughness: 0.70,
      metalness: 0.0,
      clearcoat: Math.min(1.0, clearcoat + 0.08),
      clearcoatRoughness: 0.14,
      side: THREE.DoubleSide,
    });
    // V9 Real-Time Backlit Subsurface Scattering tag
    mat.userData.sss = { profile: 'foliage', weight: 0.88, thickness: 0.28, color: [0.42, 0.86, 0.12] };
    return mat;
  };

  const matureLeafMat = makeLeafMat(0xe5f0e2, 0.42); // Tier 1: deep rich mature leaves
  const crownLeafMat = makeLeafMat(0xf7fff4, 0.45);  // Tier 2: vibrant lush crown leaves
  const youngLeafMat = makeLeafMat(0xf8ffd8, 0.50);  // Tier 3: tender sunlit young shoots

  // Natural river pebble mineral palette (4 varied smooth stones)
  const pebbleMats = [
    new THREE.MeshStandardMaterial({ color: 0x7c766d, roughness: 0.46, metalness: 0.02 }),
    new THREE.MeshStandardMaterial({ color: 0xb5aa98, roughness: 0.52, metalness: 0.0 }),
    new THREE.MeshStandardMaterial({ color: 0x4b4a48, roughness: 0.38, metalness: 0.04 }),
    new THREE.MeshStandardMaterial({ color: 0x9b866d, roughness: 0.56, metalness: 0.0 }),
  ];

  // Hand-blown sea-glass watering carafe material (Beer-Lambert turquoise volume + crisp refraction)
  const seaGlassMat = new THREE.MeshPhysicalMaterial({
    color: 0xffffff,
    transmission: 1.0,
    ior: 1.48,
    roughness: 0.03,
    metalness: 0.0,
    attenuationColor: new THREE.Color(0x7be0cf),
    attenuationDistance: 0.38,
    thickness: 0.18,
  });

  // --------------------------------------------------------------------------
  // 1. Sunlit Conservatory Corner Room + Recessed Window & Cross Mullions
  // --------------------------------------------------------------------------
  const roomGroup = new THREE.Group();
  roomGroup.name = 'conservatory-room';
  scene.add(roomGroup);

  const wallT = 0.18;
  const roomH = 4.2;
  const xMin = -2.2;
  const xMax = 2.6;
  const zMin = -2.2;
  const zMax = 3.0;
  const roomW = xMax - xMin; // 4.8
  const roomD = zMax - zMin; // 5.2
  const roomCX = (xMin + xMax) * 0.5; // +0.2
  const roomCZ = (zMin + zMax) * 0.5; // +0.4

  // Floor (top flush at y = 0.0) & High Ceiling (bottom flush at y = 4.2)
  addBox(roomGroup, roomW + wallT * 2, 0.16, roomD + wallT, roomCX, -0.08, roomCZ - wallT * 0.5, floorMat, 'conservatory-floor', false, true);
  addBox(roomGroup, roomW + wallT * 2, 0.16, roomD + wallT, roomCX, roomH + 0.08, roomCZ - wallT * 0.5, plasterMat, 'conservatory-ceiling', true, true);

  // Back plaster wall (inner face z = -2.2) & Right plaster wall (inner face x = +2.6)
  addBox(roomGroup, roomW + wallT * 2, roomH, wallT, roomCX, roomH * 0.5, zMin - wallT * 0.5, plasterMat, 'back-plaster-wall');
  addBox(roomGroup, wallT, roomH, roomD, xMax + wallT * 0.5, roomH * 0.5, roomCZ, plasterMat, 'right-plaster-wall');

  // Left Wall (inner face x = -2.2) built from 4 clean box segments framing the recessed window
  // Clear sunlit glazed opening: y in [0.85, 3.35], z in [-1.25, +1.15]
  // Outer wood casing sits in a 0.04m collar surrounding the clear opening (zero overlap!)
  const frameW = 0.04;
  const winY0 = 0.85;
  const winY1 = 3.35;
  const winZ0 = -1.25;
  const winZ1 = 1.15;

  const roughY0 = winY0 - frameW; // 0.81
  const roughY1 = winY1 + frameW; // 3.39
  const roughZ0 = winZ0 - frameW; // -1.29
  const roughZ1 = winZ1 + frameW; // +1.19
  const leftWallCX = xMin - wallT * 0.5; // -2.29

  // Segment 1: Below window sill (y in [0, 0.81])
  addBox(roomGroup, wallT, roughY0, roomD, leftWallCX, roughY0 * 0.5, roomCZ, plasterMat, 'left-wall-bottom');
  // Segment 2: Above window lintel (y in [3.39, 4.20])
  const topSegH = roomH - roughY1;
  addBox(roomGroup, wallT, topSegH, roomD, leftWallCX, roughY1 + topSegH * 0.5, roomCZ, plasterMat, 'left-wall-top');
  // Segment 3: Back wall pier (z in [-2.20, -1.29])
  const backPierD = roughZ0 - zMin;
  const midSegH = roughY1 - roughY0;
  const midSegCY = (roughY0 + roughY1) * 0.5;
  addBox(roomGroup, wallT, midSegH, backPierD, leftWallCX, midSegCY, zMin + backPierD * 0.5, plasterMat, 'left-wall-back-pier');
  // Segment 4: Front wall pier (z in [+1.19, +3.00])
  const frontPierD = zMax - roughZ1;
  addBox(roomGroup, wallT, midSegH, frontPierD, leftWallCX, midSegCY, roughZ1 + frontPierD * 0.5, plasterMat, 'left-wall-front-pier');

  // Deep recessed architectural plaster sill projecting gently inward into the conservatory
  const sillH = 0.04;
  const sillD = (roughZ1 - roughZ0) + 0.14;
  const sillCZ = (winZ0 + winZ1) * 0.5;
  addBox(roomGroup, wallT + 0.16, sillH, sillD, xMin - wallT * 0.5 + 0.04, roughY0 + sillH * 0.5, sillCZ, trimPlasterMat, 'window-deep-sill');

  // Outer wooden window casing frame recessed within the left wall reveal
  const frameDepth = 0.08;
  const frameCX = xMin - wallT * 0.62; // recessed 7cm behind inner plaster face for authentic shadow reveal
  const winW = winZ1 - winZ0; // 2.40
  const winH = winY1 - winY0; // 2.50

  // Top wooden head casing
  addBox(roomGroup, frameDepth, frameW, winW + frameW * 2, frameCX, winY1 + frameW * 0.5, sillCZ, mullionWoodMat, 'window-frame-top');
  // Back & front wooden side jambs
  addBox(roomGroup, frameDepth, winH, frameW, frameCX, (winY0 + winY1) * 0.5, winZ0 - frameW * 0.5, mullionWoodMat, 'window-frame-back');
  addBox(roomGroup, frameDepth, winH, frameW, frameCX, (winY0 + winY1) * 0.5, winZ1 + frameW * 0.5, mullionWoodMat, 'window-frame-front');
  // Thin timber sill bead atop the plaster sill
  addBox(roomGroup, frameDepth, 0.022, winW, frameCX, winY0 + 0.011, sillCZ, mullionWoodMat, 'window-frame-bottom-bead');

  // Crisp Cross Mullions (2 vertical + 2 horizontal timber muntin bars dividing window into 3x3 panes)
  const muntinThick = 0.032;
  const muntinDepth = 0.048;
  const vMullionZs = [-0.45, 0.35];
  const hMullionYs = [1.68, 2.52];

  // 2 continuous vertical mullions
  vMullionZs.forEach((mz, idx) => {
    addBox(
      roomGroup,
      muntinDepth,
      winH - 0.022,
      muntinThick,
      frameCX,
      winY0 + 0.022 + (winH - 0.022) * 0.5,
      mz,
      mullionWoodMat,
      `window-mullion-v-${idx}`
    );
  });

  // 2 horizontal mullions split cleanly across the 3 bays (zero intersection z-fighting!)
  const hSpans: [number, number][] = [
    [winZ0, vMullionZs[0] - muntinThick * 0.5],
    [vMullionZs[0] + muntinThick * 0.5, vMullionZs[1] - muntinThick * 0.5],
    [vMullionZs[1] + muntinThick * 0.5, winZ1],
  ];
  hMullionYs.forEach((my, rowIdx) => {
    hSpans.forEach(([zA, zB], colIdx) => {
      addBox(
        roomGroup,
        muntinDepth,
        muntinThick,
        zB - zA,
        frameCX,
        my,
        (zA + zB) * 0.5,
        mullionWoodMat,
        `window-mullion-h-${rowIdx}-${colIdx}`
      );
    });
  });

  // Subtle architectural baseboard & ceiling crown moldings
  const baseH = 0.11;
  const baseT = 0.022;
  addBox(roomGroup, roomW, baseH, baseT, roomCX, baseH * 0.5, zMin + baseT * 0.5, trimPlasterMat, 'baseboard-back', false, true);
  addBox(roomGroup, baseT, baseH, roomD - baseT, xMax - baseT * 0.5, baseH * 0.5, roomCZ + baseT * 0.5, trimPlasterMat, 'baseboard-right', false, true);
  addBox(roomGroup, baseT, baseH, roomD - baseT, xMin + baseT * 0.5, baseH * 0.5, roomCZ + baseT * 0.5, trimPlasterMat, 'baseboard-left', false, true);

  const crownH = 0.075;
  const crownT = 0.036;
  addBox(roomGroup, roomW, crownH, crownT, roomCX, roomH - crownH * 0.5, zMin + crownT * 0.5, trimPlasterMat, 'crown-back', false, true);
  addBox(roomGroup, crownT, crownH, roomD - crownT, xMax - crownT * 0.5, roomH - crownH * 0.5, roomCZ + crownT * 0.5, trimPlasterMat, 'crown-right', false, true);

  // --------------------------------------------------------------------------
  // 2. Warm Honey-Oak Conservatory Table (top strictly at y = 0.78)
  // --------------------------------------------------------------------------
  const tableGroup = new THREE.Group();
  tableGroup.name = 'oak-conservatory-table';
  scene.add(tableGroup);

  const tableCX = 0.05;
  const tableCZ = -0.05;
  const tableTopY = 0.78;
  const topW = 1.80;
  const topH = 0.07;
  const topD = 1.10;

  // Main oak plank tabletop (1.8 x 0.07 x 1.1, top flush at y = 0.78)
  addBox(tableGroup, topW, topH, topD, tableCX, tableTopY - topH * 0.5, tableCZ, oakTableMat, 'oak-tabletop');

  // Recessed apron frame under tabletop (y in [0.635, 0.710])
  const apronH = 0.075;
  const apronT = 0.028;
  const apronCY = tableTopY - topH - apronH * 0.5;
  const legOffX = 0.76;
  const legOffZ = 0.41;

  addBox(tableGroup, legOffX * 2 - 0.04, apronH, apronT, tableCX, apronCY, tableCZ - legOffZ, oakLegMat, 'table-apron-back');
  addBox(tableGroup, legOffX * 2 - 0.04, apronH, apronT, tableCX, apronCY, tableCZ + legOffZ, oakLegMat, 'table-apron-front');
  addBox(tableGroup, apronT, apronH, legOffZ * 2 - 0.04, tableCX - legOffX, apronCY, tableCZ, oakLegMat, 'table-apron-left');
  addBox(tableGroup, apronT, apronH, legOffZ * 2 - 0.04, tableCX + legOffX, apronCY, tableCZ, oakLegMat, 'table-apron-right');

  // 4 Tapered Oak Legs resting cleanly on y = 0.00 with subtle brushed-brass foot ferrules
  const ferruleH = 0.04;
  const legWoodH = tableTopY - topH - ferruleH; // 0.67
  const legGeo = new THREE.CylinderGeometry(0.033, 0.0205, legWoodH, 16);
  const ferruleGeo = new THREE.CylinderGeometry(0.0208, 0.0185, ferruleH, 16);

  const legCorners: [number, number][] = [
    [tableCX - legOffX, tableCZ - legOffZ],
    [tableCX + legOffX, tableCZ - legOffZ],
    [tableCX - legOffX, tableCZ + legOffZ],
    [tableCX + legOffX, tableCZ + legOffZ],
  ];

  legCorners.forEach(([lx, lz], idx) => {
    const leg = new THREE.Mesh(legGeo, oakLegMat);
    leg.name = `oak-table-leg-${idx}`;
    leg.position.set(lx, ferruleH + legWoodH * 0.5, lz);
    leg.castShadow = true;
    leg.receiveShadow = true;
    tableGroup.add(leg);

    const ferrule = new THREE.Mesh(ferruleGeo, brassFerruleMat);
    ferrule.name = `oak-table-ferrule-${idx}`;
    ferrule.position.set(lx, ferruleH * 0.5, lz);
    ferrule.castShadow = true;
    ferrule.receiveShadow = true;
    tableGroup.add(ferrule);
  });

  // --------------------------------------------------------------------------
  // 3. Sculpted Terracotta Pot, Saucer, Soil Mound & 14 River Pebbles
  // --------------------------------------------------------------------------
  const potX = 0.05;
  const potY = tableTopY; // 0.78
  const potZ = -0.05;

  const potGroup = new THREE.Group();
  potGroup.name = 'terracotta-planter-group';
  potGroup.position.set(potX, potY, potZ);
  scene.add(potGroup);

  const saucerMesh = new THREE.Mesh(createTerracottaSaucerGeometry(), terracottaMat);
  saucerMesh.name = 'terracotta-saucer';
  saucerMesh.castShadow = true;
  saucerMesh.receiveShadow = true;
  potGroup.add(saucerMesh);

  const potMesh = new THREE.Mesh(createTerracottaPotGeometry(), terracottaMat);
  potMesh.name = 'terracotta-pot';
  potMesh.castShadow = true;
  potMesh.receiveShadow = true;
  potGroup.add(potMesh);

  // Rich organic potting soil mound nestled inside pot rim (rim top is local y = 0.460)
  const soilGeo = new THREE.SphereGeometry(0.205, 32, 16, 0, Math.PI * 2, 0, Math.PI * 0.54);
  const soilPos = soilGeo.getAttribute('position') as THREE.BufferAttribute;
  for (let i = 0; i < soilPos.count; i++) {
    const sx = soilPos.getX(i);
    const sy = soilPos.getY(i);
    const sz = soilPos.getZ(i);
    const radial = Math.hypot(sx, sz) / 0.205;
    // Flatten into a gentle mound and add organic lumpy soil clod relief
    const bump =
      (Math.sin(sx * 48.0 + sz * 31.0) * 0.0045 +
        Math.cos(sx * 73.0 - sz * 59.0) * 0.003) *
      (1.0 - radial * 0.45);
    soilPos.setY(i, sy * 0.24 + bump);
  }
  soilPos.needsUpdate = true;
  soilGeo.computeVertexNormals();

  const soilMesh = new THREE.Mesh(soilGeo, soilMat);
  soilMesh.name = 'potting-soil-mound';
  soilMesh.position.set(0, 0.396, 0); // dome rises smoothly to local y ~ 0.445 (world 1.225)
  soilMesh.castShadow = false;
  soilMesh.receiveShadow = true;
  potGroup.add(soilMesh);

  // 14 smooth rounded river pebbles tucked organically into the potting soil surface
  const basePebbleGeo = new THREE.SphereGeometry(1.0, 12, 8);
  const pebbleCount = 14;
  const goldenAngle = 2.399963229728653;

  for (let i = 0; i < pebbleCount; i++) {
    const theta = i * goldenAngle + (rng() - 0.5) * 0.42;
    const rad = 0.088 + (i / pebbleCount) * 0.088 + (rng() - 0.5) * 0.015;
    const clampedRad = Math.min(0.172, Math.max(0.068, rad));
    const px = Math.cos(theta) * clampedRad;
    const pz = Math.sin(theta) * clampedRad;

    // Height matching the flattened dome profile of the soil mound
    const domeRatio = clamp01(1.0 - (clampedRad / 0.205) ** 2);
    const soilSurfaceY = 0.396 + Math.sqrt(domeRatio) * (0.205 * 0.24);

    const rx = 0.017 + rng() * 0.015;
    const ry = 0.009 + rng() * 0.007;
    const rz = 0.014 + rng() * 0.014;

    const pebble = new THREE.Mesh(basePebbleGeo, pebbleMats[i % pebbleMats.length]);
    pebble.name = `river-pebble-${i}`;
    pebble.scale.set(rx, ry, rz);
    // Tucked ~35% into soil so pebbles sit grounded naturally
    pebble.position.set(px, soilSurfaceY + ry * 0.55, pz);
    pebble.rotation.set((rng() - 0.5) * 0.35, rng() * Math.PI * 2, (rng() - 0.5) * 0.35);
    pebble.castShadow = true;
    pebble.receiveShadow = true;
    potGroup.add(pebble);
  }

  // --------------------------------------------------------------------------
  // 4. Dynamic Foliage Group: 28 Sculpted Botanical Leaves & Tapered Stems
  //    Pivot placed right inside the potting soil so wind sway keeps roots grounded!
  // --------------------------------------------------------------------------
  const plantFoliageGroup = new THREE.Group();
  plantFoliageGroup.name = 'plant-foliage-dynamic';
  plantFoliageGroup.position.set(potX, potY + 0.40, potZ); // world (0.05, 1.18, -0.05)
  scene.add(plantFoliageGroup);

  interface LeafSpec {
    tier: 1 | 2 | 3;
    azimuth: number;
    rootR: number;
    stemHeight: number;
    radialReach: number;
    windowLeanX: number;
    leafLen: number;
    leafWid: number;
    pitchDown: number;
    roll: number;
    archDroop: number;
    tipCurl: number;
  }

  const leafSpecs: LeafSpec[] = [];

  // Tier 1: 10 Low Arching Mature Leaves cascading gracefully past the terracotta pot rim
  for (let i = 0; i < 10; i++) {
    const az = i * goldenAngle + 0.22 + (rng() - 0.5) * 0.20;
    const cosA = Math.cos(az);
    const sinA = Math.sin(az);
    // Gently lift leaves pointing toward the sea-glass carafe (+x, +z) so they hover cleanly above it
    const nearCarafe = cosA > 0.45 && sinA > -0.15 && sinA < 0.72;
    const carafeLift = nearCarafe ? 0.11 : 0.0;

    leafSpecs.push({
      tier: 1,
      azimuth: az,
      rootR: 0.050 + rng() * 0.048,
      stemHeight: 0.26 + rng() * 0.14 + carafeLift,
      radialReach: 0.30 + rng() * 0.15,
      windowLeanX: -0.04 - rng() * 0.04,
      leafLen: 0.29 + rng() * 0.08,
      leafWid: 0.21 + rng() * 0.06,
      pitchDown: 0.36 + rng() * 0.30 - carafeLift * 1.4,
      roll: (rng() - 0.5) * 0.34,
      archDroop: 0.28 + rng() * 0.15,
      tipCurl: 0.14 + rng() * 0.09,
    });
  }

  // Tier 2: 11 Mid Lush Crown Leaves forming the rich sunlit canopy
  for (let i = 0; i < 11; i++) {
    const az = (i + 10) * goldenAngle + 0.55 + (rng() - 0.5) * 0.22;
    leafSpecs.push({
      tier: 2,
      azimuth: az,
      rootR: 0.025 + rng() * 0.040,
      stemHeight: 0.42 + rng() * 0.20,
      radialReach: 0.20 + rng() * 0.17,
      windowLeanX: -0.07 - rng() * 0.06,
      leafLen: 0.26 + rng() * 0.08,
      leafWid: 0.19 + rng() * 0.06,
      pitchDown: 0.14 + rng() * 0.28,
      roll: (rng() - 0.5) * 0.32,
      archDroop: 0.22 + rng() * 0.14,
      tipCurl: 0.10 + rng() * 0.08,
    });
  }

  // Tier 3: 7 Tall Young Shoots reaching perkily upward toward the left conservatory sun
  for (let i = 0; i < 7; i++) {
    const az = (i + 21) * goldenAngle + 0.90 + (rng() - 0.5) * 0.26;
    leafSpecs.push({
      tier: 3,
      azimuth: az,
      rootR: 0.008 + rng() * 0.026,
      stemHeight: 0.66 + rng() * 0.28,
      radialReach: 0.12 + rng() * 0.14,
      windowLeanX: -0.11 - rng() * 0.10, // subtle natural phototropism toward left window (-x)
      leafLen: 0.20 + rng() * 0.07,
      leafWid: 0.14 + rng() * 0.05,
      pitchDown: -0.22 + rng() * 0.32,
      roll: (rng() - 0.5) * 0.26,
      archDroop: 0.16 + rng() * 0.12,
      tipCurl: 0.07 + rng() * 0.07,
    });
  }

  const worldUp = new THREE.Vector3(0, 1, 0);
  const tipPos = new THREE.Vector3();
  const tipTan = new THREE.Vector3();
  const leafForward = new THREE.Vector3();
  const leafRight = new THREE.Vector3();
  const leafUp = new THREE.Vector3();
  const basisMat = new THREE.Matrix4();
  const localAdjustQ = new THREE.Quaternion();
  const localEuler = new THREE.Euler();

  leafSpecs.forEach((spec, idx) => {
    const dx = Math.cos(spec.azimuth);
    const dz = Math.sin(spec.azimuth);

    // 5-point organic S-arch 3D CatmullRomCurve3 emerging smoothly from potting soil
    const p0 = new THREE.Vector3(dx * spec.rootR, -0.025, dz * spec.rootR);
    const p1 = new THREE.Vector3(
      dx * (spec.rootR + spec.radialReach * 0.16) + spec.windowLeanX * 0.15,
      spec.stemHeight * 0.34,
      dz * (spec.rootR + spec.radialReach * 0.16)
    );
    const p2 = new THREE.Vector3(
      dx * (spec.rootR + spec.radialReach * 0.52) + spec.windowLeanX * 0.55,
      spec.stemHeight * 0.74,
      dz * (spec.rootR + spec.radialReach * 0.52)
    );
    const p3 = new THREE.Vector3(
      dx * (spec.rootR + spec.radialReach * 0.86) + spec.windowLeanX * 0.88,
      spec.stemHeight * 0.98,
      dz * (spec.rootR + spec.radialReach * 0.86)
    );
    const p4 = new THREE.Vector3(
      dx * (spec.rootR + spec.radialReach) + spec.windowLeanX,
      spec.stemHeight * (spec.tier === 1 ? 0.94 : 1.02),
      dz * (spec.rootR + spec.radialReach)
    );

    const curve = new THREE.CatmullRomCurve3([p0, p1, p2, p3, p4]);
    const rBase = spec.tier === 1 ? 0.0082 : spec.tier === 2 ? 0.0072 : 0.0058;
    const rTip = spec.tier === 1 ? 0.0038 : spec.tier === 2 ? 0.0034 : 0.0028;

    const stemGeo = createTaperedStemGeometry(curve, 10, 5, rBase, rTip);
    const stemMesh = new THREE.Mesh(stemGeo, stemMat);
    stemMesh.name = `plant-stem-${idx}`;
    stemMesh.castShadow = true;
    stemMesh.receiveShadow = true;
    plantFoliageGroup.add(stemMesh);

    // Sculpted parametric leaf attached cleanly at the exact tip of the petiole curve
    const leafGeo = createBotanicalLeafGeometry({
      length: spec.leafLen,
      width: spec.leafWid,
      archDroop: spec.archDroop,
      tipCurl: spec.tipCurl,
      midribFold: 0.065 + rng() * 0.045,
      lobeDepth: 0.085 + rng() * 0.055,
      edgeWaveAmp: 0.016 + rng() * 0.014,
      edgeWaveFreq: 2.2 + rng() * 1.4,
      edgeWavePhase: rng() * Math.PI * 2,
      asymmetry: (rng() - 0.5) * 0.075,
    });

    const leafMat =
      spec.tier === 1 ? matureLeafMat : spec.tier === 2 ? crownLeafMat : youngLeafMat;

    const leafMesh = new THREE.Mesh(leafGeo, leafMat);
    leafMesh.name = `plant-leaf-${idx}`;
    leafMesh.castShadow = true;
    leafMesh.receiveShadow = true;

    curve.getPointAt(1.0, tipPos);
    curve.getTangentAt(1.0, tipTan);

    // Orient leaf blade outward along radial + horizontal stem tangent, gently angled toward sunlight
    leafForward.set(dx * 0.78 + tipTan.x * 0.35 - 0.14, 0.0, dz * 0.78 + tipTan.z * 0.35);
    if (leafForward.lengthSq() < 1e-4) leafForward.set(1, 0, 0);
    leafForward.normalize();

    leafRight.crossVectors(worldUp, leafForward).normalize();
    leafUp.crossVectors(leafForward, leafRight).normalize();

    // Basis aligns local +Z along leafForward, +Y along leafUp, +X along leafRight
    basisMat.makeBasis(leafRight, leafUp, leafForward);
    leafMesh.position.copy(tipPos);
    leafMesh.quaternion.setFromRotationMatrix(basisMat);

    // Apply botanical pitch (droop/perky rise) and natural organic roll (phototropic sun-tilt)
    const sunBank = dz * 0.14; // subtle tilt angling leaf face slightly toward the left window (-x)
    localEuler.set(spec.pitchDown, (rng() - 0.5) * 0.18, spec.roll + sunBank, 'YXZ');
    localAdjustQ.setFromEuler(localEuler);
    leafMesh.quaternion.multiply(localAdjustQ);

    plantFoliageGroup.add(leafMesh);
  });

  // --------------------------------------------------------------------------
  // 5. Hand-Blown Sea-Glass Watering Carafe (at (0.62, 0.78, 0.18))
  // --------------------------------------------------------------------------
  const carafeMesh = new THREE.Mesh(createSeaGlassCarafeGeometry(), seaGlassMat);
  carafeMesh.name = 'sea-glass-watering-carafe';
  carafeMesh.position.set(0.62, tableTopY, 0.18);
  carafeMesh.castShadow = true;
  carafeMesh.receiveShadow = true;
  scene.add(carafeMesh);

  // --------------------------------------------------------------------------
  // 6. Lighting: Golden Afternoon Sun (Single Crisp Shadow Caster + Conservatory HDRI + Real Multi-Bounce GI!)
  // --------------------------------------------------------------------------
  const sun = new THREE.DirectionalLight(0xffe5bd, 15.0);
  sun.name = 'afternoon-sun';
  sun.position.set(-14.0, 9.2, 4.3);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.camera.left = -4.5;
  sun.shadow.camera.right = 4.5;
  sun.shadow.camera.top = 4.5;
  sun.shadow.camera.bottom = -4.5;
  sun.shadow.camera.near = 6.0;
  sun.shadow.camera.far = 28.0;
  sun.shadow.bias = -0.0004;
  sun.shadow.normalBias = 0.015;
  scene.add(sun);

  const lights: SceneLightDescriptor[] = [
    {
      kind: 'directional',
      light: sun,
      basePosition: sun.position.clone(),
      baseIntensity: sun.intensity,
      baseColor: sun.color.clone(),
      radius: 0.85,
    },
  ];

  scene.updateMatrixWorld(true);
  const bounds = new THREE.Box3(
    new THREE.Vector3(-2.5, -0.2, -2.5),
    new THREE.Vector3(2.85, 4.45, 3.15)
  );

  // --------------------------------------------------------------------------
  // 7. LabSceneHandle Assembly
  // --------------------------------------------------------------------------
  const handle: LabSceneHandle = {
    id: 'sunlit-plant',
    name: 'Sunlit Conservatory Plant',
    scene,
    cameraPresets: [
      {
        name: 'Sunlit Hero',
        position: [0.55, 1.72, 2.55],
        target: [0.05, 1.38, -0.05],
        fov: 44,
      },
      {
        name: 'Backlit Leaves',
        position: [1.35, 1.62, 0.85],
        target: [-0.05, 1.52, -0.08],
        fov: 42,
      },
      {
        name: 'Pot & Carafe',
        position: [0.35, 1.22, 1.65],
        target: [0.32, 1.02, 0.08],
        fov: 42,
      },
    ],
    lights,
    dynamicBlocker: plantFoliageGroup,
    stepLightBoosted: false,
    bounds,
    update(timeSec, animateLight, animateBlocker) {
      let lightMoved = false;
      let geometryMoved = false;

      if (animateLight) {
        const ySun = 10.5 + Math.sin(timeSec * 0.45) * 2.8;
        const zSun = 4.5 + Math.sin(timeSec * 0.35) * 4.0;
        sun.position.set(-14.0, ySun, zSun);
        sun.updateMatrixWorld(true);
        lightMoved = true;
      }

      if (animateBlocker) {
        plantFoliageGroup.rotation.z = Math.sin(timeSec * 1.4) * 0.045;
        plantFoliageGroup.rotation.x = Math.cos(timeSec * 1.1) * 0.03;
        plantFoliageGroup.updateMatrixWorld(true);
        geometryMoved = true;
      }

      return { lightMoved, geometryMoved };
    },
    triggerLightStep() {
      handle.stepLightBoosted = !handle.stepLightBoosted;
      if (handle.stepLightBoosted) {
        // Dramatic golden-hour low amber sunset step
        sun.position.set(-14.0, 6.2, 6.8);
        sun.color.setHex(0xff9e4a);
        sun.intensity = 18.0;
      } else {
        sun.position.copy(lights[0].basePosition);
        sun.color.copy(lights[0].baseColor);
        sun.intensity = lights[0].baseIntensity;
      }
      sun.updateMatrixWorld(true);
    },
    dispose() {
      const disposedGeos = new Set<THREE.BufferGeometry>();
      const disposedMats = new Set<THREE.Material>();

      scene.traverse((obj) => {
        if ((obj as THREE.Mesh).isMesh) {
          const m = obj as THREE.Mesh;
          if (m.geometry && !disposedGeos.has(m.geometry)) {
            disposedGeos.add(m.geometry);
            m.geometry.dispose();
          }
          const mats = Array.isArray(m.material) ? m.material : [m.material];
          for (const mt of mats) {
            if (mt && !disposedMats.has(mt)) {
              disposedMats.add(mt);
              mt.dispose();
            }
          }
        }
      });

      for (const tex of createdTextures) {
        tex.dispose();
      }
      createdTextures.length = 0;
    },
  };

  return handle;
}
