import { LeakProbeConfig } from '../scenes/sceneTypes';

export interface ImageErrorMetrics {
  /** Perceptual alternating-image error (FLIP-inspired Lab + spatial gradient, [0..1], lower = better) */
  meanFlip: number;
  /** Relative Mean Squared Error: mean((I - R)^2 / (R^2 + eps)), lower = better */
  relMSE: number;
  /** Peak Signal-to-Noise Ratio in dB, higher = better */
  psnr: number;
  /** Luminance SSIM in [0..1], higher = better */
  ssim: number;
}

export interface LeakMeasurement {
  darkLum: number;
  litLum: number;
  leakPercent: number;
}

export interface StepResponseMetrics {
  active: boolean;
  firstResponseFrames: number | null;
  settledMs: number | null;
  currentDeltaPct: number;
}

function srgbToLinear(c: number): number {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

/** Fast linear RGB -> CIE Lab (D65) for FLIP-like perceptual color difference */
function rgbToLab(r: number, g: number, b: number): [number, number, number] {
  const x = (r * 0.4124564 + g * 0.3575761 + b * 0.1804375) / 0.95047;
  const y = (r * 0.2126729 + g * 0.7151522 + b * 0.0721750) / 1.00000;
  const z = (r * 0.0193339 + g * 0.1191920 + b * 0.9503041) / 1.08883;
  const f = (t: number) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  const fx = f(x);
  const fy = f(y);
  const fz = f(z);
  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
}

/**
 * Downsamples an HTMLCanvasElement into linear Float32 RGB [w * h * 3] for fast numeric evaluation.
 */
export class CanvasMetricSampler {
  private offCanvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  public readonly width: number;
  public readonly height: number;

  constructor(width = 256, height = 144) {
    this.width = width;
    this.height = height;
    this.offCanvas = document.createElement('canvas');
    this.offCanvas.width = width;
    this.offCanvas.height = height;
    const ctx = this.offCanvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) throw new Error('2D canvas context unavailable');
    this.ctx = ctx;
  }

  public sampleLinearRGB(sourceCanvas: HTMLCanvasElement): Float32Array {
    this.ctx.drawImage(sourceCanvas, 0, 0, this.width, this.height);
    const data = this.ctx.getImageData(0, 0, this.width, this.height).data;
    const n = this.width * this.height;
    const out = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      out[i * 3 + 0] = srgbToLinear(data[i * 4 + 0] / 255);
      out[i * 3 + 1] = srgbToLinear(data[i * 4 + 1] / 255);
      out[i * 3 + 2] = srgbToLinear(data[i * 4 + 2] / 255);
    }
    return out;
  }

  public sampleSrgbImageData(sourceCanvas: HTMLCanvasElement): ImageData {
    this.ctx.drawImage(sourceCanvas, 0, 0, this.width, this.height);
    return this.ctx.getImageData(0, 0, this.width, this.height);
  }
}

/**
 * Computes FLIP-inspired perceptual difference, relMSE, PSNR, and global/windowed SSIM
 * between a live frame and a captured path-traced reference (both linear Float32 RGB).
 */
export function computeImageMetrics(
  live: Float32Array,
  ref: Float32Array,
  width: number,
  height: number
): ImageErrorMetrics {
  const n = width * height;
  let sumRelMSE = 0;
  let sumMSE = 0;
  let sumFlip = 0;

  // Precompute luminance for spatial feature/edge difference & SSIM
  const lumL = new Float32Array(n);
  const lumR = new Float32Array(n);

  for (let i = 0; i < n; i++) {
    const lr = live[i * 3 + 0];
    const lg = live[i * 3 + 1];
    const lb = live[i * 3 + 2];
    const rr = ref[i * 3 + 0];
    const rg = ref[i * 3 + 1];
    const rb = ref[i * 3 + 2];

    lumL[i] = 0.2126 * lr + 0.7152 * lg + 0.0722 * lb;
    lumR[i] = 0.2126 * rr + 0.7152 * rg + 0.0722 * rb;

    const dr = lr - rr;
    const dg = lg - rg;
    const db = lb - rb;
    const sqErr = (dr * dr + dg * dg + db * db) / 3;
    const refEnergy = (rr * rr + rg * rg + rb * rb) / 3 + 0.0025;
    sumRelMSE += sqErr / refEnergy;
    sumMSE += sqErr;

    // Color difference in perceptual CIE Lab space (FLIP color pipeline approximation)
    const [L1, a1, b1] = rgbToLab(lr, lg, lb);
    const [L2, a2, b2] = rgbToLab(rr, rg, rb);
    const dE = Math.sqrt((L1 - L2) ** 2 + (a1 - a2) ** 2 + (b1 - b2) ** 2);
    // HyAB / FLIP nonlinear compression into [0, 1]
    const dc = 1.0 - Math.exp(-Math.pow(dE / 36.0, 1.35));
    sumFlip += dc;
  }

  // Add spatial edge/feature difference term (central Sobel luminance gradients)
  let sumFeature = 0;
  for (let y = 1; y < height - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      const i = y * width + x;
      const gxL = lumL[i + 1] - lumL[i - 1];
      const gyL = lumL[i + width] - lumL[i - width];
      const gxR = lumR[i + 1] - lumR[i - 1];
      const gyR = lumR[i + width] - lumR[i - width];
      const df = Math.min(1.0, Math.sqrt((gxL - gxR) ** 2 + (gyL - gyR) ** 2) * 1.4);
      sumFeature += df;
    }
  }

  // 8x8 block SSIM on luminance
  const blockSize = 8;
  let ssimSum = 0;
  let blockCount = 0;
  const C1 = 0.01 * 0.01;
  const C2 = 0.03 * 0.03;
  for (let by = 0; by + blockSize <= height; by += blockSize) {
    for (let bx = 0; bx + blockSize <= width; bx += blockSize) {
      let mL = 0;
      let mR = 0;
      for (let dy = 0; dy < blockSize; dy++) {
        const row = (by + dy) * width + bx;
        for (let dx = 0; dx < blockSize; dx++) {
          mL += lumL[row + dx];
          mR += lumR[row + dx];
        }
      }
      const inv = 1 / (blockSize * blockSize);
      mL *= inv;
      mR *= inv;
      let vL = 0;
      let vR = 0;
      let cov = 0;
      for (let dy = 0; dy < blockSize; dy++) {
        const row = (by + dy) * width + bx;
        for (let dx = 0; dx < blockSize; dx++) {
          const a = lumL[row + dx] - mL;
          const b = lumR[row + dx] - mR;
          vL += a * a;
          vR += b * b;
          cov += a * b;
        }
      }
      vL *= inv;
      vR *= inv;
      cov *= inv;
      const num = (2 * mL * mR + C1) * (2 * cov + C2);
      const den = (mL * mL + mR * mR + C1) * (vL + vR + C2);
      ssimSum += num / Math.max(den, 1e-8);
      blockCount++;
    }
  }

  const meanColorFlip = sumFlip / n;
  const meanFeature = sumFeature / Math.max(1, (width - 2) * (height - 2));
  // Combined FLIP-style perceptual score
  const meanFlip = Math.min(1.0, Math.pow(meanColorFlip, 1 - meanFeature * 0.45) * 0.85 + meanFeature * 0.15);
  const mse = sumMSE / n;
  const psnr = mse < 1e-9 ? 99.0 : 10 * Math.log10(1.0 / mse);

  return {
    meanFlip,
    relMSE: sumRelMSE / n,
    psnr,
    ssim: blockCount > 0 ? ssimSum / blockCount : 1.0,
  };
}

/**
 * Measures thin-wall light leak: ratio of average luminance in the sealed dark chamber
 * to average luminance in the lit chamber. Pass mark from pmndrs/gi spec: <= 1.0%.
 */
export function measureThinWallLeak(
  liveLinearRGB: Float32Array,
  width: number,
  height: number,
  probe: LeakProbeConfig
): LeakMeasurement {
  const avgLumRect = (rect: [number, number, number, number]) => {
    const x0 = Math.max(0, Math.floor(rect[0] * width));
    const y0 = Math.max(0, Math.floor(rect[1] * height));
    const x1 = Math.min(width, Math.ceil(rect[2] * width));
    const y1 = Math.min(height, Math.ceil(rect[3] * height));
    let sum = 0;
    let cnt = 0;
    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) {
        const i = (y * width + x) * 3;
        sum += 0.2126 * liveLinearRGB[i] + 0.7152 * liveLinearRGB[i + 1] + 0.0722 * liveLinearRGB[i + 2];
        cnt++;
      }
    }
    return cnt > 0 ? sum / cnt : 0;
  };

  const litLum = avgLumRect(probe.litRect);
  const darkLum = avgLumRect(probe.darkRect);
  const leakPercent = litLum > 1e-5 ? (darkLum / litLum) * 100.0 : 0;
  return { darkLum, litLum, leakPercent };
}

/**
 * Tracks temporal response speed after a step change in scene lighting.
 * Pass mark from pmndrs/gi spec: visible next frame, within 5% of settled in <= 500 ms.
 */
export class LightStepLagTracker {
  private active = false;
  private startTimeMs = 0;
  private startFrame = 0;
  private baselineLum = 0;
  private prevLum = 0;
  private firstResponseFrames: number | null = null;
  private settledMs: number | null = null;
  private stableFrames = 0;
  private currentDeltaPct = 0;

  public start(frameIndex: number, nowMs: number, currentMeanLum: number): void {
    this.active = true;
    this.startFrame = frameIndex;
    this.startTimeMs = nowMs;
    this.baselineLum = currentMeanLum;
    this.prevLum = currentMeanLum;
    this.firstResponseFrames = null;
    this.settledMs = null;
    this.stableFrames = 0;
    this.currentDeltaPct = 0;
  }

  public tick(frameIndex: number, nowMs: number, currentMeanLum: number): StepResponseMetrics {
    if (!this.active) {
      return {
        active: false,
        firstResponseFrames: this.firstResponseFrames,
        settledMs: this.settledMs,
        currentDeltaPct: this.currentDeltaPct,
      };
    }

    const df = frameIndex - this.startFrame;
    const changeFromBaseline = Math.abs(currentMeanLum - this.baselineLum) / Math.max(this.baselineLum, 1e-4);
    const frameToFramePct = (Math.abs(currentMeanLum - this.prevLum) / Math.max(currentMeanLum, 1e-4)) * 100;
    this.currentDeltaPct = frameToFramePct;

    if (this.firstResponseFrames === null && df >= 1 && changeFromBaseline > 0.015) {
      this.firstResponseFrames = df;
    }

    if (this.firstResponseFrames !== null && this.settledMs === null) {
      if (frameToFramePct < 1.2) {
        this.stableFrames++;
        if (this.stableFrames >= 3) {
          this.settledMs = nowMs - this.startTimeMs;
          this.active = false;
        }
      } else {
        this.stableFrames = 0;
      }
    }

    if (nowMs - this.startTimeMs > 3000) {
      this.active = false;
    }

    this.prevLum = currentMeanLum;
    return {
      active: this.active,
      firstResponseFrames: this.firstResponseFrames,
      settledMs: this.settledMs,
      currentDeltaPct: this.currentDeltaPct,
    };
  }
}
