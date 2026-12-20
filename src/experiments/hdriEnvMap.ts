/**
 * GPU HDRI Environment Map Loader, Procedural Studio/Daylight/Sunset Generator,
 * and Spherical 2D Marginal/Conditional CDF Importance Sampler for WebGPU MIS.
 *
 * Equirectangular UV <-> World Direction Convention (Right-Handed Y-Up, WebGPU top-down V):
 *   u = atan2(dir.z, dir.x) / (2 * PI) + 0.5   in [0, 1]  (wraps horizontally via 'repeat')
 *   v = acos(clamp(dir.y, -1, 1)) / PI         in [0, 1]  (v=0 zenith +Y, v=1 nadir -Y, 'clamp-to-edge')
 *
 * Inverse:
 *   phi   = (u - 0.5) * 2 * PI
 *   theta = v * PI
 *   dir   = (sin(theta) * cos(phi), cos(theta), sin(theta) * sin(phi))
 *
 * 2D CDF Solid-Angle MIS PDF:
 *   totalLuminance = integral_{S^2} lum(omega) dOmega  (resolution-independent, units: lum * sr)
 *   p(omega)       = lum(omega) / totalLuminance
 */

import * as THREE from 'three/webgpu';

export type HdriPreset =
  | 'none'
  | 'conservatory'
  | 'studio'
  | 'sunset'
  | 'studio-08-hdr'
  | 'kloofendal-sky-hdr'
  | 'kitchen-country-hdr'
  | 'custom';

export interface HdriEnvData {
  name: string;
  width: number;
  height: number;
  /** Half-float (IEEE-754 f16 packed in Uint16Array) RGBA data ready for WebGPU `rgba16float` upload! */
  rgba16f: Uint16Array;
  /** Importance-sampled top directional lights or 2D CDF for shader MIS (marginal + conditional CDF) */
  marginalCdf: Float32Array; // length = height
  conditionalCdf: Float32Array; // length = width * height
  totalLuminance: number;
  sunDir: [number, number, number];
}

export interface HdriGpuResources {
  texture: GPUTexture;
  sampler: GPUSampler;
  /** V15.2 O(1) Vose Alias Table rgba32float texture [cdfW, cdfH]: R=prob, G=aliasIdx, B=pdfSelf, A=pdfAlias -> 1 fetch instead of 20 binary searches! */
  cdfTex: GPUTexture;
  marginalBuf: GPUBuffer;
  conditionalBuf: GPUBuffer;
  width: number;
  height: number;
  cdfWidth: number;
  cdfHeight: number;
  totalLuminance: number;
  peakToMean: number;
  sunDir: [number, number, number];
  destroy: () => void;
}

const PI = Math.PI;
const TWO_PI = Math.PI * 2;
const MAX_HALF_FLOAT = 65504;
const HALF_ONE = 0x3c00; // IEEE-754 binary16 exact 1.0
const MAX_HDR_WIDTH = 4096;
const MAX_HDR_HEIGHT = 2048;

// Shared scratch views for allocation-free IEEE-754 bit inspection
const _f32Scratch = new Float32Array(1);
const _u32Scratch = new Uint32Array(_f32Scratch.buffer);

// Precomputed Radiance RGBE exponent scale LUT: e === 0 ? 0 : 2^(e - 128) / 255
const RGBE_EXP_SCALE = new Float64Array(256);
for (let e = 1; e < 256; e++) {
  RGBE_EXP_SCALE[e] = Math.pow(2, e - 128) / 255;
}

/**
 * Exact IEEE-754 binary32 -> binary16 packer with round-to-nearest-even.
 * Clamps cleanly to [-65504, 65504], maps NaN to 0, and handles zero and subnormals cleanly
 * so `rgba16float` WebGPU textures work with hardware linear filtering on 100% of devices.
 */
export function floatToHalf(v: number): number {
  if (!(v === v)) return 0; // NaN -> 0 (never poison hardware linear filter)
  if (v >= MAX_HALF_FLOAT) return 0x7bff;
  if (v <= -MAX_HALF_FLOAT) return 0xfbff;

  _f32Scratch[0] = v;
  const x = _u32Scratch[0];
  const sign = (x >>> 16) & 0x8000;
  const exp = (x >>> 23) & 0xff;
  const mant = x & 0x007fffff;

  // Normal f16 range: unbiased exponent in [-14, 15] -> f32 biased exp in [113, 142]
  if (exp >= 113) {
    const hExp = exp - 112;
    const roundBias = 0x0fff + ((mant >>> 13) & 1);
    return sign | ((hExp << 10) + ((mant + roundBias) >>> 13));
  }

  // Underflow to signed zero: |v| < 2^-25 (halfway to smallest f16 subnormal 2^-24)
  if (exp < 102) {
    return sign;
  }

  // Subnormal f16 range: exp in [102, 112], shift in [24, 14]
  const sig = mant | 0x00800000;
  const shift = 126 - exp;
  const roundBias = (1 << (shift - 1)) - 1 + ((sig >>> shift) & 1);
  return sign | ((sig + roundBias) >>> shift);
}

/**
 * Exact IEEE-754 binary16 -> JavaScript number decoder (handy for inspection/verification).
 */
export function halfToFloat(h: number): number {
  const s = (h & 0x8000) !== 0 ? -1 : 1;
  const exp = (h >>> 10) & 0x1f;
  const mant = h & 0x03ff;
  if (exp === 0) {
    return s * Math.pow(2, -14) * (mant / 1024);
  }
  if (exp === 31) {
    return mant === 0 ? s * Infinity : NaN;
  }
  return s * Math.pow(2, exp - 15) * (1 + mant / 1024);
}

/** Convert equirectangular UV in [0, 1]^2 (v=0 zenith +Y) to unit 3D world direction. */
export function equirectUvToDir(u: number, v: number): [number, number, number] {
  const phi = (u - 0.5) * TWO_PI;
  const theta = v * PI;
  const sinT = Math.sin(theta);
  return [sinT * Math.cos(phi), Math.cos(theta), sinT * Math.sin(phi)];
}

/** Convert unit 3D world direction to equirectangular UV in [0, 1]^2 (v=0 zenith +Y). */
export function dirToEquirectUv(dx: number, dy: number, dz: number): [number, number] {
  const u = Math.atan2(dz, dx) / TWO_PI + 0.5;
  const clampedY = dy < -1 ? -1 : dy > 1 ? 1 : dy;
  const v = Math.acos(clampedY) / PI;
  return [u, v];
}

function clamp01(x: number): number {
  return x < 0 ? 0 : x > 1 ? 1 : x;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp01((x - edge0) / (edge1 - edge0));
  return t * t * (3 - 2 * t);
}

function mix(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function normalize3(x: number, y: number, z: number): [number, number, number] {
  const inv = 1 / (Math.hypot(x, y, z) || 1);
  return [x * inv, y * inv, z * inv];
}

function luminance(r: number, g: number, b: number): number {
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

/**
 * Shared finalizer: clamps linear HDR RGB to [0, 65504], packs `rgba16f`,
 * builds exact spherical `sin(theta)`-weighted 2D Marginal & Conditional CDFs,
 * computes resolution-independent `totalLuminance`, and extracts the brightest `sunDir`.
 */
function finalizeHdriData(
  name: string,
  width: number,
  height: number,
  rgb: Float32Array,
  overrideSunDir?: [number, number, number],
): HdriEnvData {
  const pixelCount = width * height;
  const rgba16f = new Uint16Array(pixelCount * 4);
  const marginalCdf = new Float32Array(height);
  const conditionalCdf = new Float32Array(pixelCount);

  const rowLumSums = new Float64Array(height);
  const rowWeights = new Float64Array(height);
  const sinThetas = new Float64Array(height);
  const lumMap = new Float32Array(pixelCount);

  let totalWeight = 0;
  let peakLum = -1;
  let peakX = 0;
  let peakY = 0;

  for (let y = 0; y < height; y++) {
    const v = (y + 0.5) / height;
    const sinT = Math.sin(v * PI);
    sinThetas[y] = sinT;

    let rowSum = 0;
    const rowOff = y * width;

    for (let x = 0; x < width; x++) {
      const pIdx = rowOff + x;
      const srcOff = pIdx * 3;
      const dstOff = pIdx * 4;

      let r = rgb[srcOff];
      let g = rgb[srcOff + 1];
      let b = rgb[srcOff + 2];

      // Sanitize negative/NaN/Inf and clamp to f16 finite max so CDF matches texture values
      r = r > 0 ? (r > MAX_HALF_FLOAT ? MAX_HALF_FLOAT : r) : 0;
      g = g > 0 ? (g > MAX_HALF_FLOAT ? MAX_HALF_FLOAT : g) : 0;
      b = b > 0 ? (b > MAX_HALF_FLOAT ? MAX_HALF_FLOAT : b) : 0;

      rgba16f[dstOff] = floatToHalf(r);
      rgba16f[dstOff + 1] = floatToHalf(g);
      rgba16f[dstOff + 2] = floatToHalf(b);
      rgba16f[dstOff + 3] = HALF_ONE;

      const lum = luminance(r, g, b);
      lumMap[pIdx] = lum;
      rowSum += lum;

      if (lum > peakLum) {
        peakLum = lum;
        peakX = x;
        peakY = y;
      }
    }

    rowLumSums[y] = rowSum;
    const rw = rowSum * sinT;
    rowWeights[y] = rw;
    totalWeight += rw;

    // Conditional CDF along row y (inclusive cumulative distribution in [0, 1])
    if (rowSum > 0) {
      const invRow = 1 / rowSum;
      let acc = 0;
      for (let x = 0; x < width; x++) {
        acc += lumMap[rowOff + x];
        conditionalCdf[rowOff + x] = acc * invRow;
      }
      conditionalCdf[rowOff + width - 1] = 1.0;
    } else {
      const invW = 1 / width;
      for (let x = 0; x < width; x++) {
        conditionalCdf[rowOff + x] = (x + 1) * invW;
      }
      conditionalCdf[rowOff + width - 1] = 1.0;
    }
  }

  // Marginal CDF across rows (inclusive cumulative distribution in [0, 1])
  if (totalWeight > 0) {
    const invTotal = 1 / totalWeight;
    let mAcc = 0;
    for (let y = 0; y < height; y++) {
      mAcc += rowWeights[y];
      marginalCdf[y] = mAcc * invTotal;
    }
    marginalCdf[height - 1] = 1.0;
  } else {
    // Fallback spherical sin(theta) marginal CDF for black / empty maps
    let sinSum = 0;
    for (let y = 0; y < height; y++) sinSum += sinThetas[y];
    const invSin = sinSum > 0 ? 1 / sinSum : 1 / height;
    let mAcc = 0;
    for (let y = 0; y < height; y++) {
      mAcc += sinSum > 0 ? sinThetas[y] : 1;
      marginalCdf[y] = mAcc * invSin;
    }
    marginalCdf[height - 1] = 1.0;
  }

  // Exact spherical luminance integral over 4*PI steradians:
  // dOmega = sin(theta) * (PI / height) * (2*PI / width) = sin(theta) * (2*PI^2 / (width * height))
  const totalLuminance = totalWeight * ((2 * PI * PI) / pixelCount);

  // Extract brightest sun/key direction via solid-angle luminance centroid in a local cone around peak
  let sunDir: [number, number, number];
  if (overrideSunDir) {
    sunDir = normalize3(overrideSunDir[0], overrideSunDir[1], overrideSunDir[2]);
  } else if (peakLum <= 1e-8) {
    sunDir = [0, 1, 0];
  } else {
    const peakDir = equirectUvToDir((peakX + 0.5) / width, (peakY + 0.5) / height);
    const thresh = peakLum * 0.45;
    let sx = 0;
    let sy = 0;
    let sz = 0;

    // Precompute trig along X to keep centroid refinement fast even at 1024x512
    const cosPhi = new Float32Array(width);
    const sinPhi = new Float32Array(width);
    for (let x = 0; x < width; x++) {
      const phi = ((x + 0.5) / width - 0.5) * TWO_PI;
      cosPhi[x] = Math.cos(phi);
      sinPhi[x] = Math.sin(phi);
    }

    for (let y = 0; y < height; y++) {
      const theta = ((y + 0.5) / height) * PI;
      const sinT = sinThetas[y];
      const cosT = Math.cos(theta);
      const rowOff = y * width;

      // Skip rows that cannot possibly fall inside the cone dot(dir, peakDir) > 0.94
      const maxRowDot = sinT * Math.hypot(peakDir[0], peakDir[2]) + cosT * peakDir[1];
      if (maxRowDot < 0.94) continue;

      for (let x = 0; x < width; x++) {
        const lum = lumMap[rowOff + x];
        if (lum < thresh) continue;
        const dx = sinT * cosPhi[x];
        const dy = cosT;
        const dz = sinT * sinPhi[x];
        const d = dx * peakDir[0] + dy * peakDir[1] + dz * peakDir[2];
        if (d > 0.94) {
          const w = lum * sinT;
          sx += dx * w;
          sy += dy * w;
          sz += dz * w;
        }
      }
    }

    const len = Math.hypot(sx, sy, sz);
    sunDir = len > 1e-8 ? [sx / len, sy / len, sz / len] : peakDir;
  }

  return {
    name,
    width,
    height,
    rgba16f,
    marginalCdf,
    conditionalCdf,
    totalLuminance,
    sunDir,
  };
}

/**
 * Pure-TypeScript Radiance `.hdr` (RGBE / XYZE) parser.
 * Supports `#?RADIANCE` / `#?RGBE` headers, both modern adaptive per-channel RLE scanlines
 * (`[2, 2, w>>8, w&255]`) and legacy/uncompressed RGBE scanlines, energy-preserving streaming
 * area-box downsampling to max `1024x512`, `rgba16f` packing, and 2D spherical CDF generation.
 */
export function parseRadianceHDR(buffer: ArrayBuffer, name = 'Custom HDRI', yawRadians = 0): HdriEnvData {
  const bytes = new Uint8Array(buffer);
  const len = bytes.length;
  let pos = 0;

  const readLine = (): string | null => {
    if (pos >= len) return null;
    const start = pos;
    while (pos < len && bytes[pos] !== 0x0a) {
      pos++;
    }
    let end = pos;
    if (end > start && bytes[end - 1] === 0x0d) {
      end--; // Strip CR from CRLF
    }
    if (pos < len && bytes[pos] === 0x0a) {
      pos++;
    }
    let s = '';
    for (let i = start; i < end; i++) {
      s += String.fromCharCode(bytes[i]);
    }
    return s;
  };

  // 1. Validate magic header (#?RADIANCE, #?RGBE, or generic #?...)
  const magic = readLine();
  if (magic === null || !magic.startsWith('#?')) {
    throw new Error('Invalid Radiance HDR file: missing "#?RADIANCE" or "#?RGBE" header.');
  }

  // 2. Parse header key-value lines until blank line or resolution line
  let isXYZE = false;
  let resMatch: RegExpMatchArray | null = null;
  const resolutionRe = /^\s*([+-][XY])\s+(\d+)\s+([+-][XY])\s+(\d+)\s*$/;

  while (pos < len) {
    const line = readLine();
    if (line === null) break;
    const trimmed = line.trim();
    if (trimmed.length === 0) {
      // Blank line terminates the header; resolution string follows next
      break;
    }
    if (trimmed.startsWith('#')) continue;

    if (trimmed.startsWith('FORMAT=')) {
      const fmt = trimmed.slice(7).trim().toLowerCase();
      if (fmt === '32-bit_rle_xyze') {
        isXYZE = true;
      } else if (fmt !== '32-bit_rle_rgbe') {
        throw new Error(`Unsupported Radiance HDR format: "${fmt}"`);
      }
      continue;
    }

    const directRes = trimmed.match(resolutionRe);
    if (directRes) {
      resMatch = directRes;
      break;
    }
  }

  // 3. Parse resolution string (typically `-Y <height> +X <width>`)
  while (!resMatch && pos < len) {
    const line = readLine();
    if (line === null) break;
    const trimmed = line.trim();
    if (trimmed.length === 0) continue;
    resMatch = trimmed.match(resolutionRe);
    if (!resMatch) {
      throw new Error(`Invalid Radiance HDR resolution line: "${trimmed}"`);
    }
  }

  if (!resMatch) {
    throw new Error('Invalid Radiance HDR file: missing resolution line (e.g. "-Y <h> +X <w>").');
  }

  const axis0 = resMatch[1];
  const dim0 = parseInt(resMatch[2], 10);
  const axis1 = resMatch[3];
  const dim1 = parseInt(resMatch[4], 10);

  if (dim0 <= 0 || dim1 <= 0 || !Number.isFinite(dim0) || !Number.isFinite(dim1)) {
    throw new Error(`Invalid Radiance HDR dimensions: ${dim0}x${dim1}`);
  }

  let srcW: number;
  let srcH: number;
  let flipX = false;
  let flipY = false;
  let transposed = false;

  if (axis0[1] === 'Y' && axis1[1] === 'X') {
    srcH = dim0;
    srcW = dim1;
    flipY = axis0[0] === '+';
    flipX = axis1[0] === '-';
  } else if (axis0[1] === 'X' && axis1[1] === 'Y') {
    srcW = dim0;
    srcH = dim1;
    flipX = axis0[0] === '-';
    flipY = axis1[0] === '+';
    transposed = true;
  } else {
    throw new Error(`Invalid Radiance HDR axis orientation: ${axis0} ${axis1}`);
  }

  const scanLen = dim1;
  const numScans = dim0;

  // 4. Target dimensions (energy-preserving downsample if > 1024x512 for <20ms GPU upload)
  let dstW = srcW;
  let dstH = srcH;
  if (srcW > MAX_HDR_WIDTH || srcH > MAX_HDR_HEIGHT) {
    const scale = Math.min(MAX_HDR_WIDTH / srcW, MAX_HDR_HEIGHT / srcH);
    dstW = Math.max(1, Math.round(srcW * scale));
    dstH = Math.max(1, Math.round(srcH * scale));
  }
  const needsDownsample = dstW !== srcW || dstH !== srcH;

  // Precompute exact horizontal area-box mapping for streaming downsampling
  let xDx0: Int32Array | null = null;
  let xW0: Float32Array | null = null;
  let xW1: Float32Array | null = null;
  const invScaleX = dstW / srcW;
  const invScaleY = dstH / srcH;

  if (needsDownsample) {
    xDx0 = new Int32Array(srcW);
    xW0 = new Float32Array(srcW);
    xW1 = new Float32Array(srcW);
    for (let sx = 0; sx < srcW; sx++) {
      const u0 = sx * invScaleX;
      const u1 = (sx + 1) * invScaleX;
      const dx0 = Math.min(dstW - 1, Math.floor(u0));
      xDx0[sx] = dx0;
      const boundary = dx0 + 1;
      if (u1 <= boundary || boundary >= dstW) {
        xW0[sx] = u1 - u0;
        xW1[sx] = 0;
      } else {
        xW0[sx] = boundary - u0;
        xW1[sx] = u1 - boundary;
      }
    }
  }

  const rgb = new Float32Array(dstW * dstH * 3);
  const scanRgbe = new Uint8Array(scanLen * 4);

  // Detect strictly flat uncompressed payload so dark (1,1,1,e) pixels aren't mistaken for legacy RLE
  const remainingBytes = len - pos;
  const firstIsModernRle =
    scanLen >= 8 &&
    scanLen <= 0x7fff &&
    pos + 4 <= len &&
    bytes[pos] === 2 &&
    bytes[pos + 1] === 2 &&
    ((bytes[pos + 2] << 8) | bytes[pos + 3]) === scanLen;
  const isFlatUncompressed = remainingBytes === scanLen * numScans * 4 && !firstIsModernRle;

  // 5. Stream-decode every scanline (modern adaptive RLE, legacy RLE, or flat uncompressed)
  for (let scan = 0; scan < numScans; scan++) {
    if (isFlatUncompressed) {
      const byteCount = scanLen * 4;
      scanRgbe.set(bytes.subarray(pos, pos + byteCount));
      pos += byteCount;
    } else {
      const isModernRle =
        scanLen >= 8 &&
        scanLen <= 0x7fff &&
        pos + 4 <= len &&
        bytes[pos] === 2 &&
        bytes[pos + 1] === 2 &&
        ((bytes[pos + 2] << 8) | bytes[pos + 3]) === scanLen;

      if (isModernRle) {
        pos += 4;
        for (let ch = 0; ch < 4; ch++) {
          let x = 0;
          while (x < scanLen) {
            if (pos >= len) {
              throw new Error(`Unexpected EOF in Radiance HDR adaptive RLE at scanline ${scan}`);
            }
            const code = bytes[pos++];
            if (code > 128) {
              const count = code - 128;
              if (pos >= len || x + count > scanLen) {
                throw new Error(`Corrupt Radiance HDR RLE run at scanline ${scan}`);
              }
              const val = bytes[pos++];
              for (let k = 0; k < count; k++) {
                scanRgbe[(x + k) * 4 + ch] = val;
              }
              x += count;
            } else {
              const count = code;
              if (count === 0 || pos + count > len || x + count > scanLen) {
                throw new Error(`Corrupt Radiance HDR RLE literal at scanline ${scan}`);
              }
              for (let k = 0; k < count; k++) {
                scanRgbe[(x + k) * 4 + ch] = bytes[pos++];
              }
              x += count;
            }
          }
        }
      } else {
        // Legacy Radiance RLE & uncompressed scanline fallback
        let x = 0;
        let rshift = 0;
        while (x < scanLen) {
          if (pos + 4 > len) {
            throw new Error(`Unexpected EOF in Radiance HDR scanline ${scan}`);
          }
          const r = bytes[pos++];
          const g = bytes[pos++];
          const b = bytes[pos++];
          const e = bytes[pos++];

          if (r === 1 && g === 1 && b === 1 && x > 0) {
            const count = e << rshift;
            const prevOff = (x - 1) * 4;
            const pr = scanRgbe[prevOff];
            const pg = scanRgbe[prevOff + 1];
            const pb = scanRgbe[prevOff + 2];
            const pe = scanRgbe[prevOff + 3];
            const end = Math.min(x + count, scanLen);
            for (let k = x; k < end; k++) {
              const o = k * 4;
              scanRgbe[o] = pr;
              scanRgbe[o + 1] = pg;
              scanRgbe[o + 2] = pb;
              scanRgbe[o + 3] = pe;
            }
            x = end;
            rshift += 8;
          } else {
            const o = x * 4;
            scanRgbe[o] = r;
            scanRgbe[o + 1] = g;
            scanRgbe[o + 2] = b;
            scanRgbe[o + 3] = e;
            x++;
            rshift = 0;
          }
        }
      }
    }

    // 6. Convert RGBE -> linear float RGB and accumulate/store into destination image
    if (!transposed) {
      const srcY = flipY ? srcH - 1 - scan : scan;

      if (!needsDownsample) {
        const rowBase = srcY * dstW * 3;
        for (let col = 0; col < srcW; col++) {
          const o = col * 4;
          const e = scanRgbe[o + 3];
          let r = 0;
          let g = 0;
          let b = 0;
          if (e !== 0) {
            const s = RGBE_EXP_SCALE[e];
            r = scanRgbe[o] * s;
            g = scanRgbe[o + 1] * s;
            b = scanRgbe[o + 2] * s;
            if (isXYZE) {
              const X = r;
              const Y = g;
              const Z = b;
              r = Math.max(0, 3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z);
              g = Math.max(0, -0.969266 * X + 1.8760108 * Y + 0.041556 * Z);
              b = Math.max(0, 0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z);
            }
          }
          const sx = flipX ? srcW - 1 - col : col;
          const dOff = rowBase + sx * 3;
          rgb[dOff] = r;
          rgb[dOff + 1] = g;
          rgb[dOff + 2] = b;
        }
      } else {
        const v0 = srcY * invScaleY;
        const v1 = (srcY + 1) * invScaleY;
        const dy0 = Math.min(dstH - 1, Math.floor(v0));
        const yBound = dy0 + 1;
        const wy0 = v1 <= yBound || yBound >= dstH ? v1 - v0 : yBound - v0;
        const wy1 = v1 <= yBound || yBound >= dstH ? 0 : v1 - yBound;
        const row0Base = dy0 * dstW * 3;
        const row1Base = (dy0 + 1) * dstW * 3;

        for (let col = 0; col < srcW; col++) {
          const o = col * 4;
          const e = scanRgbe[o + 3];
          if (e === 0) continue;

          const s = RGBE_EXP_SCALE[e];
          let r = scanRgbe[o] * s;
          let g = scanRgbe[o + 1] * s;
          let b = scanRgbe[o + 2] * s;
          if (isXYZE) {
            const X = r;
            const Y = g;
            const Z = b;
            r = Math.max(0, 3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z);
            g = Math.max(0, -0.969266 * X + 1.8760108 * Y + 0.041556 * Z);
            b = Math.max(0, 0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z);
          }

          const sx = flipX ? srcW - 1 - col : col;
          const dx0 = xDx0![sx];
          const wx0 = xW0![sx];
          const wx1 = xW1![sx];

          const w00 = wx0 * wy0;
          const off00 = row0Base + dx0 * 3;
          rgb[off00] += r * w00;
          rgb[off00 + 1] += g * w00;
          rgb[off00 + 2] += b * w00;

          if (wx1 > 0) {
            const w10 = wx1 * wy0;
            const off10 = off00 + 3;
            rgb[off10] += r * w10;
            rgb[off10 + 1] += g * w10;
            rgb[off10 + 2] += b * w10;
          }

          if (wy1 > 0) {
            const w01 = wx0 * wy1;
            const off01 = row1Base + dx0 * 3;
            rgb[off01] += r * w01;
            rgb[off01 + 1] += g * w01;
            rgb[off01 + 2] += b * w01;

            if (wx1 > 0) {
              const w11 = wx1 * wy1;
              const off11 = off01 + 3;
              rgb[off11] += r * w11;
              rgb[off11 + 1] += g * w11;
              rgb[off11 + 2] += b * w11;
            }
          }
        }
      }
    } else {
      // Rare column-major (`±X <w> ±Y <h>`) orientation
      const srcX = flipX ? srcW - 1 - scan : scan;
      for (let row = 0; row < srcH; row++) {
        const o = row * 4;
        const e = scanRgbe[o + 3];
        if (e === 0) continue;

        const s = RGBE_EXP_SCALE[e];
        let r = scanRgbe[o] * s;
        let g = scanRgbe[o + 1] * s;
        let b = scanRgbe[o + 2] * s;
        if (isXYZE) {
          const X = r;
          const Y = g;
          const Z = b;
          r = Math.max(0, 3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z);
          g = Math.max(0, -0.969266 * X + 1.8760108 * Y + 0.041556 * Z);
          b = Math.max(0, 0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z);
        }

        const srcY = flipY ? srcH - 1 - row : row;
        if (!needsDownsample) {
          const dOff = (srcY * dstW + srcX) * 3;
          rgb[dOff] = r;
          rgb[dOff + 1] = g;
          rgb[dOff + 2] = b;
        } else {
          const dx0 = xDx0![srcX];
          const wx0 = xW0![srcX];
          const wx1 = xW1![srcX];
          const v0 = srcY * invScaleY;
          const v1 = (srcY + 1) * invScaleY;
          const dy0 = Math.min(dstH - 1, Math.floor(v0));
          const yBound = dy0 + 1;
          const wy0 = v1 <= yBound || yBound >= dstH ? v1 - v0 : yBound - v0;
          const wy1 = v1 <= yBound || yBound >= dstH ? 0 : v1 - yBound;

          const off00 = (dy0 * dstW + dx0) * 3;
          rgb[off00] += r * wx0 * wy0;
          rgb[off00 + 1] += g * wx0 * wy0;
          rgb[off00 + 2] += b * wx0 * wy0;

          if (wx1 > 0) {
            rgb[off00 + 3] += r * wx1 * wy0;
            rgb[off00 + 4] += g * wx1 * wy0;
            rgb[off00 + 5] += b * wx1 * wy0;
          }
          if (wy1 > 0) {
            const off01 = ((dy0 + 1) * dstW + dx0) * 3;
            rgb[off01] += r * wx0 * wy1;
            rgb[off01 + 1] += g * wx0 * wy1;
            rgb[off01 + 2] += b * wx0 * wy1;
            if (wx1 > 0) {
              rgb[off01 + 3] += r * wx1 * wy1;
              rgb[off01 + 4] += g * wx1 * wy1;
              rgb[off01 + 5] += b * wx1 * wy1;
            }
          }
        }
      }
    }
  }

  // Rotate about world +Y by shifting longitude once before producing
  // the GPU texture, importance distributions and dominant light direction.
  // Positive yaw decreases atan2(z, x). Offset the source by that fraction of a turn.
  const shift = Math.round((yawRadians / TWO_PI) * dstW);
  const offset = ((shift % dstW) + dstW) % dstW;
  if (offset !== 0) {
    const stride = dstW * 3;
    const prefix = new Float32Array(offset * 3);
    for (let row = 0; row < rgb.length; row += stride) {
      prefix.set(rgb.subarray(row, row + prefix.length));
      rgb.copyWithin(row, row + prefix.length, row + stride);
      rgb.set(prefix, row + stride - prefix.length);
    }
  }
  return finalizeHdriData(name, dstW, dstH, rgb);
}

/** Lightweight seamless 3D trigonometric fBm for subtle sky wisps & organic ground variation. */
function skyFbm2(px: number, pz: number): number {
  const n1 = Math.sin(px * 1.15 + Math.cos(pz * 0.92)) * Math.cos(pz * 1.08 - Math.sin(px * 0.76));
  const n2 = Math.sin(px * 2.41 - pz * 1.87 + 1.3) * Math.cos(px * 1.63 + pz * 2.29 - 0.7);
  const n3 = Math.sin(px * 4.73 + pz * 3.91 + 2.4) * Math.cos(px * 3.17 - pz * 4.43);
  return 0.5 + 0.28 * n1 + 0.14 * n2 + 0.08 * n3;
}

interface StudioSoftbox {
  dir: [number, number, number];
  tangent: [number, number, number];
  bitangent: [number, number, number];
  halfW: number;
  halfH: number;
  cornerR: number;
  feather: number;
  color: [number, number, number];
  intensity: number;
  haloPower: number;
  haloStrength: number;
}

function makeSoftbox(
  dirRaw: [number, number, number],
  halfW: number,
  halfH: number,
  cornerR: number,
  feather: number,
  color: [number, number, number],
  intensity: number,
  haloPower: number,
  haloStrength: number,
): StudioSoftbox {
  const dir = normalize3(dirRaw[0], dirRaw[1], dirRaw[2]);
  // Stable reference up so horizontal softbox axes stay level with the studio floor
  const refUp: [number, number, number] = Math.abs(dir[1]) > 0.92 ? [0, 0, -1] : [0, 1, 0];
  // tangent = normalize(cross(refUp, dir))
  const tx = refUp[1] * dir[2] - refUp[2] * dir[1];
  const ty = refUp[2] * dir[0] - refUp[0] * dir[2];
  const tz = refUp[0] * dir[1] - refUp[1] * dir[0];
  const tangent = normalize3(tx, ty, tz);
  // bitangent = cross(dir, tangent)
  const bx = dir[1] * tangent[2] - dir[2] * tangent[1];
  const by = dir[2] * tangent[0] - dir[0] * tangent[2];
  const bz = dir[0] * tangent[1] - dir[1] * tangent[0];
  const bitangent = normalize3(bx, by, bz);

  return {
    dir,
    tangent,
    bitangent,
    halfW,
    halfH,
    cornerR,
    feather,
    color,
    intensity,
    haloPower,
    haloStrength,
  };
}

function evalSoftbox(box: StudioSoftbox, dx: number, dy: number, dz: number): number {
  const nd = dx * box.dir[0] + dy * box.dir[1] + dz * box.dir[2];
  if (nd <= 0.04) return 0;

  let val = Math.pow(nd, box.haloPower) * box.haloStrength;

  // Gnomonic projection onto the tangent plane of the softbox
  const invNd = 1 / nd;
  const px = (dx * box.tangent[0] + dy * box.tangent[1] + dz * box.tangent[2]) * invNd;
  const py = (dx * box.bitangent[0] + dy * box.bitangent[1] + dz * box.bitangent[2]) * invNd;

  const qx = Math.abs(px) - (box.halfW - box.cornerR);
  const qy = Math.abs(py) - (box.halfH - box.cornerR);
  const sd = Math.hypot(Math.max(qx, 0), Math.max(qy, 0)) + Math.min(Math.max(qx, qy), 0) - box.cornerR;

  if (sd < box.feather) {
    const mask = 1 - smoothstep(-box.feather, box.feather, sd);
    // Realistic silk-diffuser hotspot falloff (brighter warm center, gently feathered edges)
    const uNorm = px / box.halfW;
    const vNorm = py / box.halfH;
    const silkFalloff = 0.74 + 0.26 * Math.exp(-1.15 * (uNorm * uNorm + vNorm * vNorm));
    val += mask * silkFalloff * box.intensity;
  }

  return val;
}

/**
 * Generates one of the built-in procedural HDRI presets at `512x256` (or `4x2` black dummy for `'none'`).
 * All lighting features are evaluated directly in 3D world-direction space for zero seam or pole artifacts.
 */
export function buildProceduralHdri(preset: Exclude<HdriPreset, 'custom'>): HdriEnvData {
  if (preset === 'none') {
    const w = 4;
    const h = 2;
    const rgb = new Float32Array(w * h * 3); // all zeros
    return finalizeHdriData('None (Black)', w, h, rgb, [0, 1, 0]);
  }

  const width = 512;
  const height = 256;
  const rgb = new Float32Array(width * height * 3);

  // Precompute azimuth sin/cos table
  const cosPhi = new Float32Array(width);
  const sinPhi = new Float32Array(width);
  for (let x = 0; x < width; x++) {
    const phi = ((x + 0.5) / width - 0.5) * TWO_PI;
    cosPhi[x] = Math.cos(phi);
    sinPhi[x] = Math.sin(phi);
  }

  if (preset === 'conservatory') {
    // Crisp Mediterranean sky dome with bright sun disk + Mie aureole + terracotta/greenery ground bounce
    const sunDir = normalize3(-0.78, 0.52, 0.34);
    const sunHx = sunDir[0] / (Math.hypot(sunDir[0], sunDir[2]) || 1);
    const sunHz = sunDir[2] / (Math.hypot(sunDir[0], sunDir[2]) || 1);

    for (let y = 0; y < height; y++) {
      const theta = ((y + 0.5) / height) * PI;
      const sinT = Math.sin(theta);
      const dy = Math.cos(theta);
      const rowOff = y * width * 3;

      for (let x = 0; x < width; x++) {
        const dx = sinT * cosPhi[x];
        const dz = sinT * sinPhi[x];

        const sunDot = dx * sunDir[0] + dy * sunDir[1] + dz * sunDir[2];
        const sunCos = sunDot > 0 ? sunDot : 0;
        const horizSun = clamp01(0.5 + 0.5 * (cosPhi[x] * sunHx + sinPhi[x] * sunHz));

        // Upper Mediterranean sky dome
        const up = dy > 0 ? dy : 0;
        const tZenith = Math.pow(up, 0.48);

        // Deep Mediterranean azure zenith -> cerulean mid-sky -> warm sunlit cream horizon
        const horizonWarmth = 0.85 + 0.28 * horizSun;
        const horR = 1.38 * horizonWarmth;
        const horG = 1.24 * (0.92 + 0.14 * horizSun);
        const horB = 1.04 * (1.06 - 0.1 * horizSun);

        let skyR = mix(horR, 0.1, tZenith);
        let skyG = mix(horG, 0.33, tZenith);
        let skyB = mix(horB, 0.9, tZenith);

        // Crisp atmospheric horizon band
        const hazeBand = Math.exp(-up * 9.0) * (0.22 + 0.25 * horizSun);
        skyR += 1.0 * hazeBand;
        skyG += 0.92 * hazeBand;
        skyB += 0.78 * hazeBand;

        // Subtle high-altitude Mediterranean wispy cirrus clouds (projected seamlessly onto dome)
        if (dy > 0.03) {
          const projScale = 1.35 / (dy + 0.22);
          const cloudVal = skyFbm2(dx * projScale + 0.6, dz * projScale - 0.4);
          const cloudMask = smoothstep(0.58, 0.86, cloudVal) * smoothstep(0.03, 0.24, dy) * (1 - 0.35 * up);
          const cloudLit = 0.28 + 0.32 * sunCos;
          skyR += cloudMask * cloudLit * 1.12;
          skyG += cloudMask * cloudLit * 1.07;
          skyB += cloudMask * cloudLit * 0.98;
        }

        // Physical Mie aureole + tight solar corona + crisp warm sun disk
        const mieBroad = Math.pow(sunCos, 6) * 0.44;
        const mieMid = Math.pow(sunCos, 48) * 1.75;
        const corona = Math.pow(sunCos, 360) * 9.5;
        const sunDisk = smoothstep(0.9989, 0.9997, sunDot) * 95.0;

        skyR += mieBroad * 1.0 + mieMid * 1.0 + corona * 1.0 + sunDisk * 1.0;
        skyG += mieBroad * 0.88 + mieMid * 0.92 + corona * 0.95 + sunDisk * 0.96;
        skyB += mieBroad * 0.7 + mieMid * 0.76 + corona * 0.83 + sunDisk * 0.85;

        // Soft sunlit Mediterranean greenery & terracotta ground bounce hemisphere
        const down = dy < 0 ? -dy : 0;
        const foliagePattern = smoothstep(0.36, 0.68, skyFbm2(dx * 2.2 - 0.5, dz * 2.2 + 0.9));
        const sunBounce = 0.72 + 0.42 * horizSun;
        const nadirFade = 1 - 0.42 * Math.pow(down, 0.7);

        // Blend warm terracotta courtyard stone with sunlit olive/cypress greenery
        const terraR = 0.42;
        const terraG = 0.26;
        const terraB = 0.16;
        const greenR = 0.16;
        const greenG = 0.27;
        const greenB = 0.12;

        const gndR = mix(terraR, greenR, foliagePattern * 0.62) * sunBounce * nadirFade + 0.05 * (1 - down);
        const gndG = mix(terraG, greenG, foliagePattern * 0.62) * sunBounce * nadirFade + 0.05 * (1 - down);
        const gndB = mix(terraB, greenB, foliagePattern * 0.62) * sunBounce * nadirFade + 0.045 * (1 - down);

        // Smooth landscape horizon blend so glossy reflections show a natural horizon line
        const skyBlend = smoothstep(-0.045, 0.025, dy);
        const off = rowOff + x * 3;
        rgb[off] = mix(gndR, skyR, skyBlend);
        rgb[off + 1] = mix(gndG, skyG, skyBlend);
        rgb[off + 2] = mix(gndB, skyB, skyBlend);
      }
    }

    return finalizeHdriData('Mediterranean Conservatory', width, height, rgb, sunDir);
  }

  if (preset === 'studio') {
    // High-contrast pro photography studio HDRI:
    // - Rich neutral-charcoal studio walls & subtle cyclorama cove
    // - Large warm overhead softbox (intensity 14)
    // - Warm amber key softbox on left (intensity 11)
    // - Cool cyan rim strip light on right (intensity 9)
    // - Subtle warm-neutral studio floor bounce
    const overheadBox = makeSoftbox(
      [0.0, 0.98, 0.2],
      0.54,
      0.34,
      0.07,
      0.055,
      [1.0, 0.94, 0.85],
      14.0,
      8,
      0.18,
    );
    const leftAmberKey = makeSoftbox(
      [-0.84, 0.28, 0.46],
      0.34,
      0.4,
      0.055,
      0.05,
      [1.0, 0.74, 0.44],
      11.0,
      9,
      0.16,
    );
    const rightCyanRim = makeSoftbox(
      [0.86, 0.24, -0.45],
      0.13,
      0.52,
      0.035,
      0.04,
      [0.42, 0.86, 1.0],
      9.0,
      10,
      0.14,
    );

    const boxes = [overheadBox, leftAmberKey, rightCyanRim];

    for (let y = 0; y < height; y++) {
      const theta = ((y + 0.5) / height) * PI;
      const sinT = Math.sin(theta);
      const dy = Math.cos(theta);
      const rowOff = y * width * 3;

      for (let x = 0; x < width; x++) {
        const dx = sinT * cosPhi[x];
        const dz = sinT * sinPhi[x];

        // Rich neutral-charcoal studio cyclorama walls + subtle cove band + dark ceiling
        const coveGlow = Math.exp(-Math.pow((dy - 0.03) * 4.5, 2));
        let r = mix(0.042, 0.078, coveGlow);
        let g = mix(0.045, 0.081, coveGlow);
        let b = mix(0.052, 0.089, coveGlow);

        // Subtle studio wall indirect spill (warm left wall tint, cool right wall tint)
        const leftWall = clamp01(-dx) * (1 - Math.abs(dy));
        const rightWall = clamp01(dx) * (1 - Math.abs(dy));
        r += leftWall * 0.055 + rightWall * 0.015;
        g += leftWall * 0.038 + rightWall * 0.038;
        b += leftWall * 0.02 + rightWall * 0.055;

        // Subtle studio floor bounce hemisphere (soft reflection of overhead + key/rim on matte sweep)
        if (dy < 0.08) {
          const floorMask = 1 - smoothstep(-0.08, 0.08, dy);
          const down = dy < 0 ? -dy : 0;
          const centerBounce = Math.pow(down, 0.65) * 0.075 + (1 - down) * 0.035;
          const flR = 0.036 + centerBounce * 1.06 + clamp01(-dx) * 0.022;
          const flG = 0.037 + centerBounce * 1.0 + clamp01(dx) * 0.014;
          const flB = 0.041 + centerBounce * 0.94 + clamp01(dx) * 0.024;
          r = mix(r, flR, floorMask);
          g = mix(g, flG, floorMask);
          b = mix(b, flB, floorMask);
        }

        // Accumulate crisp rectangular studio softboxes & strip light
        for (let i = 0; i < boxes.length; i++) {
          const box = boxes[i];
          const w = evalSoftbox(box, dx, dy, dz);
          if (w > 0) {
            r += box.color[0] * w;
            g += box.color[1] * w;
            b += box.color[2] * w;
          }
        }

        const off = rowOff + x * 3;
        rgb[off] = r;
        rgb[off + 1] = g;
        rgb[off + 2] = b;
      }
    }

    return finalizeHdriData('Pro Photography Studio', width, height, rgb, overheadBox.dir);
  }

  // Preset: 'sunset' — Golden-hour twilight sky
  // Intense molten gold-orange sun low near horizon, magenta/peach twilight band,
  // deep cobalt-indigo zenith, and subtle dark warm horizon glow!
  const sunDir = normalize3(0.84, 0.125, -0.528);
  const sunHx = sunDir[0] / (Math.hypot(sunDir[0], sunDir[2]) || 1);
  const sunHz = sunDir[2] / (Math.hypot(sunDir[0], sunDir[2]) || 1);

  for (let y = 0; y < height; y++) {
    const theta = ((y + 0.5) / height) * PI;
    const sinT = Math.sin(theta);
    const dy = Math.cos(theta);
    const rowOff = y * width * 3;

    for (let x = 0; x < width; x++) {
      const dx = sinT * cosPhi[x];
      const dz = sinT * sinPhi[x];

      const sunDot = dx * sunDir[0] + dy * sunDir[1] + dz * sunDir[2];
      const sunCos = sunDot > 0 ? sunDot : 0;
      const horizSun = clamp01(0.5 + 0.5 * (cosPhi[x] * sunHx + sinPhi[x] * sunHz));
      const sunAzFocus = Math.pow(horizSun, 2.2);

      const up = dy > 0 ? dy : 0;

      // Deep cobalt-indigo zenith transitioning down through twilight indigo-violet
      const tZenith = Math.pow(up, 0.42);
      const baseHorR = mix(0.24, 2.45, sunAzFocus);
      const baseHorG = mix(0.13, 0.88, sunAzFocus);
      const baseHorB = mix(0.32, 0.3, sunAzFocus);

      let skyR = mix(baseHorR, 0.032, tZenith);
      let skyG = mix(baseHorG, 0.062, tZenith);
      let skyB = mix(baseHorB, 0.27, tZenith);

      // Luminous magenta / peach twilight band arching above the horizon
      const twilightBand = Math.exp(-Math.pow((up - 0.145) / 0.145, 2));
      const peachWeight = smoothstep(0.25, 0.85, horizSun);
      const bandR = mix(0.76, 1.48, peachWeight);
      const bandG = mix(0.22, 0.56, peachWeight);
      const bandB = mix(0.46, 0.32, peachWeight);
      skyR += bandR * twilightBand * 0.72;
      skyG += bandG * twilightBand * 0.72;
      skyB += bandB * twilightBand * 0.72;

      // Subtle underlit twilight cloud wisps (fiery amber near sun, dusty magenta away)
      if (dy > 0.02) {
        const projScale = 1.4 / (dy + 0.16);
        const cloudVal = skyFbm2(dx * projScale - 1.1, dz * projScale + 0.7);
        const cloudMask = smoothstep(0.55, 0.85, cloudVal) * smoothstep(0.02, 0.18, dy) * (1 - 0.55 * up);
        const rimLit = 0.22 + 0.95 * Math.pow(sunCos, 3);
        skyR += cloudMask * rimLit * mix(0.65, 1.85, peachWeight);
        skyG += cloudMask * rimLit * mix(0.2, 0.68, peachWeight);
        skyB += cloudMask * rimLit * mix(0.38, 0.22, peachWeight);
      }

      // Intense molten gold-orange sun low near the horizon + blazing Mie forward scatter
      const mieBroad = Math.pow(sunCos, 5) * 1.15;
      const mieMid = Math.pow(sunCos, 34) * 4.4;
      const corona = Math.pow(sunCos, 240) * 18.0;
      const sunDisk = smoothstep(0.9986, 0.9996, sunDot) * 115.0;

      skyR += mieBroad * 1.0 + mieMid * 1.0 + corona * 1.0 + sunDisk * 1.0;
      skyG += mieBroad * 0.44 + mieMid * 0.56 + corona * 0.72 + sunDisk * 0.79;
      skyB += mieBroad * 0.12 + mieMid * 0.17 + corona * 0.26 + sunDisk * 0.34;

      // Lower hemisphere: subtle dark warm twilight horizon glow fading to deep shadow nadir
      const down = dy < 0 ? -dy : 0;
      const warmEdge = Math.exp(-down * 8.5);
      const specularWaterPath = Math.pow(sunAzFocus, 2.5) * Math.exp(-down * 5.0);
      const gndR = 0.032 + warmEdge * (0.065 + 0.32 * sunAzFocus) + specularWaterPath * 0.55;
      const gndG = 0.022 + warmEdge * (0.035 + 0.13 * sunAzFocus) + specularWaterPath * 0.22;
      const gndB = 0.028 + warmEdge * (0.048 + 0.05 * sunAzFocus) + specularWaterPath * 0.08;

      const skyBlend = smoothstep(-0.035, 0.02, dy);
      const off = rowOff + x * 3;
      rgb[off] = mix(gndR, skyR, skyBlend);
      rgb[off + 1] = mix(gndG, skyG, skyBlend);
      rgb[off + 2] = mix(gndB, skyB, skyBlend);
    }
  }

  return finalizeHdriData('Golden Hour Sunset', width, height, rgb, sunDir);
}

// Split very bright compact sources out of the low-sample GGX convolution.
// Each 2x2-ish angular cell retains the RGB flux (radiance * solid angle)
// and luminance centroid of its excess. Integrate that flux analytically
// below. This avoids missing the sun, or sampling it once at 50x its weight.
// Neither the sharp mips nor the importance-sampling distribution is changed.
type BrightCell = { x: number; y: number; z: number; r: number; g: number; b: number };
function separateEmitters(src: Float32Array, w: number, h: number): { residual: Float32Array; lights: BrightCell[] } {
  const lum = new Float32Array(w * h);
  let threshold = 14;
  for (let i = 0; i < lum.length; ++i) {
    lum[i] = src[i * 3] * 0.2126 + src[i * 3 + 1] * 0.7152 + src[i * 3 + 2] * 0.0722;
  }
  // Broad bright areas are well sampled already. Bound the sparse work even
  // on overexposed user-supplied maps, without discarding their radiance.
  const cell = Math.max(1, Math.round(w / 256));
  for (;;) {
    let count = 0;
    for (let i = 0; i < lum.length; i++) if (lum[i] > threshold) count++;
    if (!count) return { residual: src, lights: [] };
    if (count <= 80 * cell * cell) break;
    threshold *= 2;
  }
  const residual = src.slice();
  const cells = new Map<number, BrightCell>();
  for (let y = 0; y < h; ++y) {
    const theta = (y + 0.5) * PI / h;
    const area = TWO_PI / w * (Math.cos(y * PI / h) - Math.cos((y + 1) * PI / h));
    for (let x = 0; x < w; ++x) {
      const i = y * w + x;
      if (lum[i] <= threshold) continue;
      const key = Math.floor(y / cell) * w + Math.floor(x / cell);
      let c = cells.get(key);
      if (!c) {
        c = { x: 0, y: 0, z: 0, r: 0, g: 0, b: 0 };
        cells.set(key, c);
      }
      const phi = ((x + 0.5) / w - 0.5) * TWO_PI;
      const power = area * (lum[i] - threshold);
      c.x += power * Math.sin(theta) * Math.cos(phi);
      c.y += power * Math.cos(theta);
      c.z += power * Math.sin(theta) * Math.sin(phi);
      const j = i * 3;
      const excess = power / lum[i];
      c.r += src[j] * excess;
      c.g += src[j + 1] * excess;
      c.b += src[j + 2] * excess;
      const scale = threshold / lum[i];
      residual[j] *= scale;
      residual[j + 1] *= scale;
      residual[j + 2] *= scale;
    }
  }
  const lights = Array.from(cells.values());
  for (const c of lights) {
    const len = Math.hypot(c.x, c.y, c.z) || 1;
    c.x /= len; c.y /= len; c.z /= len;
  }
  return { residual, lights };
}

/**
 * Uploads an `HdriEnvData` map and its 2D MIS CDFs to WebGPU:
 * - `rgba16float` `GPUTexture` (`TEXTURE_BINDING | COPY_DST`)
 * - Linear-filtered `GPUSampler` (`repeat` in U, `clamp-to-edge` in V)
 * - `marginalCdf` and `conditionalCdf` storage buffers (`STORAGE | COPY_DST`)
 */
export function uploadHdriToGpu(device: GPUDevice, data: HdriEnvData): HdriGpuResources {
  const width = Math.max(1, data.width);
  const height = Math.max(1, data.height);
  // Build up to 8 hardware prefiltered mip levels (Mips 0..2 sharp/tent, Mips 3..7 exact spherical GGX PMREM convolution!)
  const mipLevelCount = Math.min(8, Math.floor(Math.log2(Math.max(width, height))) + 1);

  const texture = device.createTexture({
    label: `HDRI:${data.name}`,
    size: { width, height, depthOrArrayLayers: 1 },
    mipLevelCount,
    format: 'rgba16float',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });

  device.queue.writeTexture(
    { texture, mipLevel: 0 },
    data.rgba16f.buffer as ArrayBuffer,
    {
      offset: data.rgba16f.byteOffset,
      bytesPerRow: width * 8, // 4 x f16 = 8 bytes per pixel
      rowsPerImage: height,
    },
    { width, height, depthOrArrayLayers: 1 },
  );

  // Seamless U-wrapped prefiltered mip pyramid:
  //   - Mips 1..2: fast 4x4 separable tent filter (crisp semi-gloss roughness 0.08..0.16)
  //   - Mips 3..7: EXACT spherical GGX importance-sampled PMREM convolution (Karis / Cycles split-sum!)
  //     matching target roughness [0.28, 0.44, 0.62, 0.80, 0.98] -> kills 100% of wet-tar hotspots on matte/rubber!
  if (mipLevelCount > 1) {
    let prevW = width;
    let prevH = height;
    let prevRgb = new Float32Array(prevW * prevH * 3);
    for (let i = 0, p = 0; i < prevW * prevH; i++, p += 4) {
      prevRgb[i * 3 + 0] = halfToFloat(data.rgba16f[p + 0]);
      prevRgb[i * 3 + 1] = halfToFloat(data.rgba16f[p + 1]);
      prevRgb[i * 3 + 2] = halfToFloat(data.rgba16f[p + 2]);
    }

    // Keep a compact <= 1024x512 RGB level for fast Vose Alias CDF + <= 512x256 for GGX PMREM convolution
    let ggxSrcW = prevW;
    let ggxSrcH = prevH;
    let ggxSrcRgb: Float32Array = prevRgb;
    let brightCells: BrightCell[] = [];
    let cdfSrcW = prevW;
    let cdfSrcH = prevH;
    let cdfSrcRgb = prevRgb;

    const radicalInverseVdC = (bitsIn: number): number => {
      let bits = bitsIn >>> 0;
      bits = ((bits << 16) | (bits >>> 16)) >>> 0;
      bits = (((bits & 0x55555555) << 1) | ((bits & 0xaaaaaaaa) >>> 1)) >>> 0;
      bits = (((bits & 0x33333333) << 2) | ((bits & 0xcccccccc) >>> 2)) >>> 0;
      bits = (((bits & 0x0f0f0f0f) << 4) | ((bits & 0xf0f0f0f0) >>> 4)) >>> 0;
      bits = (((bits & 0x00ff00ff) << 8) | ((bits & 0xff00ff00) >>> 8)) >>> 0;
      return bits * 2.3283064365386963e-10;
    };

    const sampleBilin = (rgb: Float32Array, sw: number, sh: number, uIn: number, vIn: number): [number, number, number] => {
      const u = ((uIn % 1) + 1) % 1;
      const v = vIn < 0 ? 0 : vIn > 1 ? 1 : vIn;
      const fx = u * sw - 0.5;
      const fy = v * sh - 0.5;
      const x0 = ((Math.floor(fx) % sw) + sw) % sw;
      const x1 = (x0 + 1) % sw;
      const y0 = Math.max(0, Math.min(sh - 1, Math.floor(fy)));
      const y1 = Math.max(0, Math.min(sh - 1, y0 + 1));
      const tx = fx - Math.floor(fx);
      const ty = fy - Math.floor(fy);
      const w00 = (1 - tx) * (1 - ty);
      const w10 = tx * (1 - ty);
      const w01 = (1 - tx) * ty;
      const w11 = tx * ty;
      const i00 = (y0 * sw + x0) * 3;
      const i10 = (y0 * sw + x1) * 3;
      const i01 = (y1 * sw + x0) * 3;
      const i11 = (y1 * sw + x1) * 3;
      return [
        rgb[i00] * w00 + rgb[i10] * w10 + rgb[i01] * w01 + rgb[i11] * w11,
        rgb[i00 + 1] * w00 + rgb[i10 + 1] * w10 + rgb[i01 + 1] * w01 + rgb[i11 + 1] * w11,
        rgb[i00 + 2] * w00 + rgb[i10 + 2] * w10 + rgb[i01 + 2] * w01 + rgb[i11 + 2] * w11,
      ];
    };

    const GGX_MIP_ROUGHNESS = [0.0, 0.08, 0.16, 0.28, 0.44, 0.62, 0.80, 0.98];
    const GGX_MIP_SAMPLES = width > 2048
      ? [0, 0, 0, 20, 40, 64, 88, 96]
      : width > 1024
        ? [0, 0, 0, 32, 64, 96, 112, 112]
        : [0, 0, 0, 48, 96, 128, 128, 128];

    for (let mip = 1; mip < mipLevelCount; mip++) {
      const nextW = Math.max(1, prevW >> 1);
      const nextH = Math.max(1, prevH >> 1);
      const nextRgb = new Float32Array(nextW * nextH * 3);
      const nextHalf = new Uint16Array(nextW * nextH * 4);

      if (mip <= 2) {
        // Fast seamless 4x4 separable tent filter for crisp low-roughness mips 1 & 2
        for (let y = 0; y < nextH; y++) {
          const sy0 = Math.min(prevH - 1, y * 2);
          const sy1 = Math.min(prevH - 1, sy0 + 1);
          const syM = Math.max(0, sy0 - 1);
          const syP = Math.min(prevH - 1, sy1 + 1);
          for (let x = 0; x < nextW; x++) {
            const sx0 = (x * 2) % prevW;
            const sx1 = (sx0 + 1) % prevW;
            const sxM = (sx0 - 1 + prevW) % prevW;
            const sxP = (sx1 + 1) % prevW;

            const xs = [sxM, sx0, sx1, sxP];
            const ys = [syM, sy0, sy1, syP];
            const ws = [1, 3, 3, 1];
            let r = 0, g = 0, b = 0;
            for (let ky = 0; ky < 4; ky++) {
              const rowOff = ys[ky] * prevW;
              const wy = ws[ky];
              for (let kx = 0; kx < 4; kx++) {
                const w = wy * ws[kx];
                const idx = (rowOff + xs[kx]) * 3;
                r += prevRgb[idx + 0] * w;
                g += prevRgb[idx + 1] * w;
                b += prevRgb[idx + 2] * w;
              }
            }
            const invW = 1.0 / 64.0;
            r *= invW; g *= invW; b *= invW;
            const dst3 = (y * nextW + x) * 3;
            nextRgb[dst3 + 0] = r;
            nextRgb[dst3 + 1] = g;
            nextRgb[dst3 + 2] = b;
            const dst4 = (y * nextW + x) * 4;
            nextHalf[dst4 + 0] = floatToHalf(r);
            nextHalf[dst4 + 1] = floatToHalf(g);
            nextHalf[dst4 + 2] = floatToHalf(b);
            nextHalf[dst4 + 3] = HALF_ONE;
          }
        }
        ggxSrcW = nextW;
        ggxSrcH = nextH;
        ggxSrcRgb = nextRgb;
        if (nextW <= 1024 && nextH <= 512 && cdfSrcW > 1024) {
          cdfSrcW = nextW;
          cdfSrcH = nextH;
          cdfSrcRgb = nextRgb;
        }
      } else {
        if (mip === 3) {
          const split = separateEmitters(ggxSrcRgb, ggxSrcW, ggxSrcH);
          ggxSrcRgb = split.residual;
          brightCells = split.lights;
        }
        const rgh = GGX_MIP_ROUGHNESS[mip] ?? 0.95;
        const alpha = rgh * rgh;
        const a2 = alpha * alpha;
        const numSamp = GGX_MIP_SAMPLES[mip] ?? 96;
        // For V=N, p(L)=D(H)/4 and H.N squared = (1+N.L)/2. Normalize
        // p(L) * max(N.L,0) over the hemisphere, including the rough limit.
        const b2 = 1 - a2;
        const norm = b2 < 1e-5 ? 0.25 : (b2 + 2 * a2 * Math.log(2 * a2 / (1 + a2))) / (b2 * b2);
        const kernelScale = a2 / (4 * PI * norm);

        // Precompute local GGX half-vectors (hx, hy, hz) in tangent space once per mip level
        const hxs = new Float32Array(numSamp);
        const hys = new Float32Array(numSamp);
        const hzs = new Float32Array(numSamp);
        for (let s = 0; s < numSamp; s++) {
          const u1 = (s + 0.5) / numSamp;
          const u2 = radicalInverseVdC(s);
          const phi = TWO_PI * u1;
          const cosT = Math.sqrt(Math.max(0, (1.0 - u2) / (1.0 + (a2 - 1.0) * u2)));
          const sinT = Math.sqrt(Math.max(0, 1.0 - cosT * cosT));
          hxs[s] = Math.cos(phi) * sinT;
          hys[s] = Math.sin(phi) * sinT;
          hzs[s] = cosT;
        }

        const invTwoPi = 1.0 / TWO_PI;
        const invPi = 1.0 / PI;
        for (let y = 0; y < nextH; y++) {
          const vTex = (y + 0.5) / nextH;
          const theta = vTex * PI;
          const sinT = Math.sin(theta);
          const cosT = Math.cos(theta);
          for (let x = 0; x < nextW; x++) {
            const uTex = (x + 0.5) / nextW;
            const phi = (uTex - 0.5) * TWO_PI;
            const nx = sinT * Math.cos(phi);
            const ny = cosT;
            const nz = sinT * Math.sin(phi);

            // Orthonormal basis (T, B, N)
            let ux = 0, uy = 1, uz = 0;
            if (Math.abs(ny) > 0.999) { ux = 1; uy = 0; uz = 0; }
            let tx = uy * nz - uz * ny;
            let ty = uz * nx - ux * nz;
            let tz = ux * ny - uy * nx;
            const tInv = 1.0 / (Math.hypot(tx, ty, tz) || 1);
            tx *= tInv; ty *= tInv; tz *= tInv;
            const bx = ny * tz - nz * ty;
            const by = nz * tx - nx * tz;
            const bz = nx * ty - ny * tx;

            let rAcc = 0, gAcc = 0, bAcc = 0, wAcc = 0;
            for (let s = 0; s < numSamp; s++) {
              const lx = hxs[s], ly = hys[s], lz = hzs[s];
              const hx = tx * lx + bx * ly + nx * lz;
              const hy = ty * lx + by * ly + ny * lz;
              const hz = tz * lx + bz * ly + nz * lz;
              const ndh = nx * hx + ny * hy + nz * hz;
              // L = reflect(-N, H) = 2 * (N.H) * H - N
              const ldx = 2.0 * ndh * hx - nx;
              const ldy = 2.0 * ndh * hy - ny;
              const ldz = 2.0 * ndh * hz - nz;
              const ndl = nx * ldx + ny * ldy + nz * ldz;
              if (ndl > 0.0) {
                const su = Math.atan2(ldz, ldx) * invTwoPi + 0.5;
                const clampedY = ldy < -1 ? -1 : ldy > 1 ? 1 : ldy;
                const sv = Math.acos(clampedY) * invPi;
                const [sr, sg, sb] = sampleBilin(ggxSrcRgb, ggxSrcW, ggxSrcH, su, sv);
                rAcc += sr * ndl;
                gAcc += sg * ndl;
                bAcc += sb * ndl;
                wAcc += ndl;
              }
            }
            const invW = wAcc > 1e-5 ? 1.0 / wAcc : 0.0;
            let r = rAcc * invW;
            let g = gAcc * invW;
            let b = bAcc * invW;
            for (const c of brightCells) {
              const cosine = nx * c.x + ny * c.y + nz * c.z;
              if (cosine <= 0) continue;
              const den = 1 - 0.5 * (1 + cosine) * b2;
              const k = kernelScale * cosine / (den * den);
              r += c.r * k;
              g += c.g * k;
              b += c.b * k;
            }
            const dst3 = (y * nextW + x) * 3;
            nextRgb[dst3 + 0] = r;
            nextRgb[dst3 + 1] = g;
            nextRgb[dst3 + 2] = b;
            const dst4 = (y * nextW + x) * 4;
            nextHalf[dst4 + 0] = floatToHalf(r);
            nextHalf[dst4 + 1] = floatToHalf(g);
            nextHalf[dst4 + 2] = floatToHalf(b);
            nextHalf[dst4 + 3] = HALF_ONE;
          }
        }
      }

      device.queue.writeTexture(
        { texture, mipLevel: mip },
        nextHalf.buffer as ArrayBuffer,
        {
          offset: 0,
          bytesPerRow: nextW * 8,
          rowsPerImage: nextH,
        },
        { width: nextW, height: nextH, depthOrArrayLayers: 1 },
      );

      prevW = nextW;
      prevH = nextH;
      prevRgb = nextRgb;
    }
  }

  const sampler = device.createSampler({
    label: `HDRISampler:${data.name}`,
    addressModeU: 'repeat',
    addressModeV: 'clamp-to-edge',
    magFilter: 'linear',
    minFilter: 'linear',
    mipmapFilter: 'linear',
  });

  const marginalSize = Math.max(16, (data.marginalCdf.byteLength + 3) & ~3);
  const marginalBuf = device.createBuffer({
    label: `HDRIMarginalCdf:${data.name}`,
    size: marginalSize,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  if (data.marginalCdf.byteLength > 0) {
    device.queue.writeBuffer(
      marginalBuf,
      0,
      data.marginalCdf.buffer as ArrayBuffer,
      data.marginalCdf.byteOffset,
      data.marginalCdf.byteLength,
    );
  }

  const conditionalSize = Math.max(16, (data.conditionalCdf.byteLength + 3) & ~3);
  const conditionalBuf = device.createBuffer({
    label: `HDRIConditionalCdf:${data.name}`,
    size: conditionalSize,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  if (data.conditionalCdf.byteLength > 0) {
    device.queue.writeBuffer(
      conditionalBuf,
      0,
      data.conditionalCdf.buffer as ArrayBuffer,
      data.conditionalCdf.byteOffset,
      data.conditionalCdf.byteLength,
    );
  }

  // V15.2/V45 O(1) Vose Alias Table for 2D Spherical HDRI Importance Sampling (capped at <=1024x512 -> 8MB VRAM & <10ms build even for 4K HDRIs!):
  // Layout per texel i = y * cdfW + x: [probThreshold, f32(aliasIdx), pdfOmega(self), pdfOmega(alias)]
  const cdfW = Math.min(width, 1024);
  const cdfH = Math.min(height, 512);
  const totalN = cdfW * cdfH;
  const pdfOmega = new Float32Array(totalN);
  const scaled = new Float64Array(totalN);
  const prob = new Float32Array(totalN);
  const alias = new Int32Array(totalN);
  const scaleX = width / cdfW;
  const scaleY = height / cdfH;
  const dPhiCdf = TWO_PI / cdfW;
  const dThetaCdf = PI / cdfH;
  let totalLumCdf = 0.0;
  let peakLum = 0.0;
  let totalW = 0.0;

  for (let y = 0; y < cdfH; y++) {
    const sinT = Math.sin(((y + 0.5) / cdfH) * PI);
    const solidAngle = sinT * dPhiCdf * dThetaCdf;
    const sy = Math.min(height - 1, Math.floor((y + 0.5) * scaleY));
    const rowOff = y * cdfW;
    const srcRow = sy * width;
    for (let x = 0; x < cdfW; x++) {
      const idx = rowOff + x;
      const sx = Math.min(width - 1, Math.floor((x + 0.5) * scaleX));
      const p4 = (srcRow + sx) * 4;
      const r = halfToFloat(data.rgba16f[p4 + 0]);
      const g = halfToFloat(data.rgba16f[p4 + 1]);
      const b = halfToFloat(data.rgba16f[p4 + 2]);
      const lum = Math.max(0.0, 0.2126 * r + 0.7152 * g + 0.0722 * b);
      peakLum = Math.max(peakLum, lum);
      pdfOmega[idx] = lum;
      totalLumCdf += lum * solidAngle;
      const w = lum * sinT;
      scaled[idx] = w;
      totalW += w;
    }
  }
  const invTotalLum = 1.0 / Math.max(totalLumCdf > 1e-6 ? totalLumCdf : data.totalLuminance, 1e-6);
  for (let i = 0; i < totalN; i++) {
    pdfOmega[i] *= invTotalLum;
  }

  if (totalW > 1e-12) {
    const normScale = totalN / totalW;
    const small = new Int32Array(totalN);
    const large = new Int32Array(totalN);
    let sTop = 0;
    let lTop = 0;
    for (let i = 0; i < totalN; i++) {
      const p = scaled[i] * normScale;
      scaled[i] = p;
      if (p < 1.0) small[sTop++] = i;
      else large[lTop++] = i;
    }
    while (sTop > 0 && lTop > 0) {
      const s = small[--sTop];
      const l = large[--lTop];
      prob[s] = scaled[s];
      alias[s] = l;
      scaled[l] = (scaled[l] + scaled[s]) - 1.0;
      if (scaled[l] < 1.0) small[sTop++] = l;
      else large[lTop++] = l;
    }
    while (lTop > 0) {
      const l = large[--lTop];
      prob[l] = 1.0;
      alias[l] = l;
    }
    while (sTop > 0) {
      const s = small[--sTop];
      prob[s] = 1.0;
      alias[s] = s;
    }
  } else {
    for (let i = 0; i < totalN; i++) {
      prob[i] = 1.0;
      alias[i] = i;
    }
  }

  const aliasTexData = new Float32Array(totalN * 4);
  for (let i = 0; i < totalN; i++) {
    const aIdx = alias[i];
    const o = i * 4;
    aliasTexData[o + 0] = prob[i];
    aliasTexData[o + 1] = aIdx;
    aliasTexData[o + 2] = pdfOmega[i];
    aliasTexData[o + 3] = pdfOmega[aIdx];
  }

  const cdfTex = device.createTexture({
    label: `HDRIAliasTex:${data.name}`,
    size: { width: cdfW, height: cdfH, depthOrArrayLayers: 1 },
    format: 'rgba32float',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  device.queue.writeTexture(
    { texture: cdfTex },
    aliasTexData.buffer as ArrayBuffer,
    {
      offset: 0,
      bytesPerRow: cdfW * 16,
      rowsPerImage: cdfH,
    },
    { width: cdfW, height: cdfH, depthOrArrayLayers: 1 },
  );

  let destroyed = false;
  const destroy = (): void => {
    if (destroyed) return;
    destroyed = true;
    texture.destroy();
    cdfTex.destroy();
    marginalBuf.destroy();
    conditionalBuf.destroy();
  };

  return {
    texture,
    sampler,
    cdfTex,
    marginalBuf,
    conditionalBuf,
    width,
    height,
    cdfWidth: cdfW,
    cdfHeight: cdfH,
    totalLuminance: totalLumCdf > 1e-6 ? totalLumCdf : data.totalLuminance,
    // The CDF of large maps is subsampled and could have missed a small bright emitter.
    peakToMean: cdfW === width && cdfH === height ? peakLum * 4 * PI * invTotalLum : Infinity,
    sunDir: [data.sunDir[0], data.sunDir[1], data.sunDir[2]],
    destroy,
  };
}

/**
 * Converts an `HdriEnvData` (top-down row 0 = zenith) into a `THREE.DataTexture`
 * (`HalfFloatType`, `EquirectangularReflectionMapping`) so Three.js raster, SSGI, VXGI,
 * and `three-gpu-pathtracer` (Capture Reference) share the exact same HDRI environment!
 */
export function createThreeEnvTextureFromHdri(data: HdriEnvData): THREE.DataTexture {
  const tex = new THREE.DataTexture(
    data.rgba16f,
    data.width,
    data.height,
    THREE.RGBAFormat,
    THREE.HalfFloatType
  );
  tex.mapping = THREE.EquirectangularReflectionMapping;
  tex.colorSpace = THREE.LinearSRGBColorSpace;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = false;
  tex.flipY = true; // HdriEnvData row 0 is zenith (+Y); Three.js DataTexture expects bottom-up unless flipY=true
  tex.needsUpdate = true;
  return tex;
}
