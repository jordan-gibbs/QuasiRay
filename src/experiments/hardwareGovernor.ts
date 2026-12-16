/**
 * v0.1 Hardware-Adaptive Quality Tier & Zero-Pulse Hysteretic Performance Governor.
 *
 * Classifies the WebGPU adapter & limits at boot (discrete flagship, mid-range, entry dGPU,
 * integrated Apple/Intel/AMD iGPU, or software fallback) and smoothly adapts compute workloads
 * on the fly without shader recompilation, history nuking, or camera-release pulsing.
 */

export type QualityTier = 'ultra' | 'high' | 'balanced' | 'eco';
export type QualityMode = 'auto' | QualityTier;

export const QUALITY_TIER_ORDER: readonly QualityTier[] = ['eco', 'balanced', 'high', 'ultra'] as const;

export interface TierConfig {
  tier: QualityTier;
  label: string;
  shortDesc: string;
  halfResTrace: boolean;
  atrousPasses: 2 | 3;
  /** 0 = 4/2 RIS (Ultra), 1 = 2/2 RIS (High/Balanced), 2 = 1-cand O(1) Alias (Eco) */
  hdriCandMode: 0 | 1 | 2;
  /** World-space surfel/caustic update stride once converged (instantly 1 on light/blocker motion) */
  surfelStride: number;
  causticPhotons: number;
  allowSecondMetalBounce: boolean;
  enableGlassDoubling: boolean;
  enableMicroShadows: boolean;
  /** 0 = 2/4 spatial ReSTIR taps, 1 = 2/3 lean spatial ReSTIR taps */
  restirSpatialMode: 0 | 1;
  dprCap: number;
  maxPixels: number;
  recommendedProxyBudget: number;
}

export const QUALITY_TIERS: Record<QualityTier, TierConfig> = {
  ultra: {
    tier: 'ultra',
    label: 'ULTRA',
    shortDesc: 'Full-Res GI · 3× A-Trous · O(1) Alias RIS · 8K Caustics · Multi-Element Glass',
    halfResTrace: false,
    atrousPasses: 3,
    hdriCandMode: 1,
    surfelStride: 2,
    causticPhotons: 8192,
    allowSecondMetalBounce: true,
    enableGlassDoubling: true,
    enableMicroShadows: true,
    restirSpatialMode: 0,
    dprCap: 1.25,
    maxPixels: 1_650_000,
    recommendedProxyBudget: 4096,
  },
  high: {
    tier: 'high',
    label: 'HIGH',
    shortDesc: 'Full-Res GI · 3× A-Trous · 2-Cand RIS · 4K Caustics · Multi-Element Glass',
    halfResTrace: false,
    atrousPasses: 3,
    hdriCandMode: 1,
    surfelStride: 2,
    causticPhotons: 4096,
    allowSecondMetalBounce: true,
    enableGlassDoubling: true,
    enableMicroShadows: true,
    restirSpatialMode: 0,
    // V52.6 Match Ultra dprCap/maxPixels so stepping Ultra -> High NEVER upsizes canvas or wipes temporal history!
    dprCap: 1.25,
    maxPixels: 1_650_000,
    recommendedProxyBudget: 4096,
  },
  balanced: {
    tier: 'balanced',
    label: 'BALANCED',
    shortDesc: 'Half-Res GI + Full-Res 4K PBR/TAA · 2× A-Trous · 2-Cand RIS · 4K Caustics',
    halfResTrace: true,
    atrousPasses: 2,
    hdriCandMode: 1,
    surfelStride: 3,
    causticPhotons: 4096,
    allowSecondMetalBounce: false,
    enableGlassDoubling: true,
    enableMicroShadows: true,
    restirSpatialMode: 1,
    dprCap: 1.15,
    maxPixels: 1_450_000,
    recommendedProxyBudget: 3072,
  },
  eco: {
    tier: 'eco',
    label: 'ECO',
    shortDesc: 'iGPU / Entry HW · Half-Res GI + Full-Res Direct PBR · 1-Cand O(1) Alias · 1× DPR',
    halfResTrace: true,
    atrousPasses: 2,
    hdriCandMode: 2,
    surfelStride: 4,
    causticPhotons: 0,
    allowSecondMetalBounce: false,
    enableGlassDoubling: false,
    enableMicroShadows: false,
    restirSpatialMode: 1,
    dprCap: 1.0,
    maxPixels: 1_150_000,
    recommendedProxyBudget: 2048,
  },
};

export interface AdapterClassification {
  initialTier: QualityTier;
  hardwareClass: 'flagship' | 'midrange' | 'entry-dgpu' | 'igpu' | 'software' | 'unknown';
  adapterLabel: string;
  maxSafeTriangles: number;
}

/**
 * Classifies a WebGPU adapter & device limits into a safe starting quality tier and triangle budget.
 */
export function classifyGpuAdapter(
  adapterLabel: string,
  limits?: GPUSupportedLimits | null,
  isFallbackAdapter = false
): AdapterClassification {
  const d = adapterLabel.toLowerCase();

  // Compute safe triangle budget strictly inside maxStorageBufferBindingSize (TriShade = 96B/tri; keep 15% headroom)
  const maxStorageBytes = Math.min(
    limits?.maxStorageBufferBindingSize ?? 134_217_728,
    limits?.maxBufferSize ?? 268_435_456
  );
  // Each TriShade = 96 bytes (24 floats); reserve 80% of maxStorageBufferBindingSize, capped at 900k tris for fast load
  const maxSafeTriangles = Math.max(
    65_536,
    Math.min(900_000, Math.floor((maxStorageBytes * 0.80) / 96))
  );

  // Software / CPU renderers
  if (
    isFallbackAdapter ||
    d.includes('swiftshader') ||
    d.includes('llvmpipe') ||
    d.includes('microsoft basic') ||
    d.includes('warp') ||
    d.includes('software')
  ) {
    return { initialTier: 'eco', hardwareClass: 'software', adapterLabel, maxSafeTriangles: Math.min(maxSafeTriangles, 250_000) };
  }

  // Flagship discrete / workstation GPUs
  if (
    d.includes('5090') || d.includes('5080') || d.includes('5070') ||
    d.includes('4090') || d.includes('4080') || d.includes('4070') ||
    d.includes('3090') || d.includes('3080') ||
    d.includes('rx 7900') || d.includes('rx 7800') || d.includes('rx 9070') || d.includes('rx 6900') || d.includes('rx 6800') ||
    d.includes('m3 max') || d.includes('m4 max') || d.includes('m4 pro') || d.includes('m2 max') ||
    d.includes('rtx ada') || d.includes('a6000') || d.includes('a5000') || d.includes('l40')
  ) {
    return { initialTier: 'ultra', hardwareClass: 'flagship', adapterLabel, maxSafeTriangles };
  }

  // Mid-range discrete GPUs & Pro Apple Silicon
  if (
    d.includes('4060') || d.includes('4050') ||
    d.includes('3070') || d.includes('3060') ||
    d.includes('2080') || d.includes('2070') || d.includes('2060') ||
    d.includes('rx 7700') || d.includes('rx 7600') || d.includes('rx 6700') || d.includes('rx 6600') ||
    d.includes('arc a7') || d.includes('arc b5') ||
    d.includes('m3 pro') || d.includes('m2 pro') || d.includes('m4')
  ) {
    return { initialTier: 'high', hardwareClass: 'midrange', adapterLabel, maxSafeTriangles };
  }

  // Entry discrete GPUs & modern integrated GPUs (M1/M2/M3 base, Iris Xe, Radeon 680M/780M, GTX 16xx, RTX 3050)
  if (
    d.includes('3050') || d.includes('2050') ||
    d.includes('1660') || d.includes('1650') || d.includes('1080') || d.includes('1070') || d.includes('1060') ||
    d.includes('rx 6500') || d.includes('rx 6400') || d.includes('rx 5') ||
    d.includes('iris xe') || d.includes('arc a3') || d.includes('arc a5') || d.includes('arc graphics') ||
    d.includes('780m') || d.includes('680m') || d.includes('890m') ||
    d.includes('apple m1') || d.includes('apple m2') || d.includes('apple m3') || d.includes('apple gpu')
  ) {
    return { initialTier: 'balanced', hardwareClass: 'entry-dgpu', adapterLabel, maxSafeTriangles };
  }

  // Low-power integrated / mobile GPUs
  if (
    d.includes('uhd') || d.includes('hd graphics') || d.includes('iris plus') || d.includes('intel') ||
    d.includes('vega') || (d.includes('radeon') && !d.includes('rx ')) ||
    d.includes('adreno') || d.includes('mali') || d.includes('powervr') || d.includes('gtx 1050') || d.includes('mx')
  ) {
    return { initialTier: 'eco', hardwareClass: 'igpu', adapterLabel, maxSafeTriangles };
  }

  // Unknown / privacy-masked adapter string (e.g. generic "WebGPU" or "NVIDIA" without SKU):
  // Start at Ultra if generous limits so showcase machines open at peak quality; the zero-pulse governor
  // smoothly steps down within ~1.8s if GPU/frame budget exceeds 60 FPS headroom.
  const initialTier: QualityTier = maxStorageBytes >= 134_217_728 ? 'ultra' : 'balanced';
  return { initialTier, hardwareClass: 'unknown', adapterLabel, maxSafeTriangles };
}

export interface GovernorUpdateResult {
  tierChanged: boolean;
  dprChanged: boolean;
  activeTier: QualityTier;
  config: TierConfig;
  reason: string | null;
}

/**
 * Closed-loop Zero-Pulse Hysteretic Auto-Governor:
 * - Governs on true GPU timestamp ms when `timestamp-query` is supported (immune to 60Hz VSync ceiling!).
 * - Falls back cleanly to CPU rAF frame-time EMA when `timestamp-query` is unavailable (Safari / Firefox / older drivers).
 * - Never oscillates or pulses on camera release (strict step-down/step-up hysteresis + cooldown).
 */
export class HardwareGovernor {
  private mode: QualityMode = 'auto';
  private activeTier: QualityTier;
  private emaGpuMs = 0;
  private emaCpuMs = 16.6;
  private overBudgetSec = 0;
  private underBudgetSec = 0;
  private cooldownSec = 1.5; // settle 1.5s after boot/scene load before first auto adjustment
  private downshiftCount = 0;
  private displayMs = 1000 / 60;

  constructor(initialTier: QualityTier) {
    this.activeTier = initialTier;
  }

  /** Auto aims for the display cadence, capped at 120 Hz. */
  public setDisplayFrameTime(ms: number): void {
    if (Number.isFinite(ms) && ms >= 3) {
      this.displayMs = Math.min(1000 / 60, Math.max(1000 / 120, ms));
    }
  }

  public getMode(): QualityMode {
    return this.mode;
  }

  public getActiveTier(): QualityTier {
    return this.activeTier;
  }

  public getConfig(): TierConfig {
    return QUALITY_TIERS[this.activeTier];
  }

  public getMetrics(): { emaGpuMs: number; emaCpuMs: number; usingGpuTimers: boolean } {
    return {
      emaGpuMs: this.emaGpuMs,
      emaCpuMs: this.emaCpuMs,
      usingGpuTimers: this.emaGpuMs > 0.05,
    };
  }

  public setMode(nextMode: QualityMode): GovernorUpdateResult {
    const prevTier = this.activeTier;
    const prevDpr = QUALITY_TIERS[prevTier].dprCap;
    this.mode = nextMode;
    this.overBudgetSec = 0;
    this.underBudgetSec = 0;
    this.cooldownSec = 2.0;

    if (nextMode !== 'auto') {
      this.activeTier = nextMode;
    }

    const cfg = QUALITY_TIERS[this.activeTier];
    return {
      tierChanged: this.activeTier !== prevTier,
      dprChanged: cfg.dprCap !== prevDpr || cfg.maxPixels !== QUALITY_TIERS[prevTier].maxPixels,
      activeTier: this.activeTier,
      config: cfg,
      reason: this.activeTier !== prevTier ? `Manual tier -> ${cfg.label}` : null,
    };
  }

  /** Call after loading a new scene so one-time BVH/shader-compile hitches don't trigger a false downshift. */
  public notifySceneLoaded(): void {
    this.overBudgetSec = 0;
    this.underBudgetSec = 0;
    this.cooldownSec = 2.0;
    this.emaGpuMs = 0;
  }

  /**
   * Advances the governor one frame. Returns whether the active tier changed.
   */
  public tick(
    dtMs: number,
    gpuGiMs: number,
    gpuTimersSupported: boolean,
    cameraMoving: boolean,
    isHybridMode: boolean
  ): GovernorUpdateResult {
    const cfgNow = QUALITY_TIERS[this.activeTier];
    // Ignore tab-backgrounding stalls (> 95 ms) and non-hybrid modes
    if (!isHybridMode || dtMs <= 0 || dtMs > 95) {
      return { tierChanged: false, dprChanged: false, activeTier: this.activeTier, config: cfgNow, reason: null };
    }

    const dtSec = dtMs * 0.001;
    this.emaCpuMs = this.emaCpuMs * 0.94 + dtMs * 0.06;
    const hasGpuSample = gpuTimersSupported && gpuGiMs > 0.05 && gpuGiMs < 200;
    if (hasGpuSample) {
      this.emaGpuMs = this.emaGpuMs <= 0.05 ? gpuGiMs : this.emaGpuMs * 0.92 + gpuGiMs * 0.08;
    }

    if (this.mode !== 'auto') {
      return { tierChanged: false, dprChanged: false, activeTier: this.activeTier, config: cfgNow, reason: null };
    }

    if (this.cooldownSec > 0) {
      this.cooldownSec = Math.max(0, this.cooldownSec - dtSec);
      return { tierChanged: false, dprChanged: false, activeTier: this.activeTier, config: cfgNow, reason: null };
    }

    const idx = QUALITY_TIER_ORDER.indexOf(this.activeTier);
    let wantsDown = false;
    let wantsUp = false;

    // High and Ultra launch four times the GI pixels of Balanced. Reserve
    // time for presentation, and require headroom for the resolution jump.
    // Keep Balanced's material features until even 60 Hz is at risk.
    const fullBudget = Math.min(15.2, this.displayMs * 0.92);
    const gpuBudget = cfgNow.halfResTrace ? 15.2 : fullBudget;
    const promoteBelow = this.activeTier === 'balanced'
      ? fullBudget / 3
      : Math.min(5.8, fullBudget * 0.75);
    const cpuBudget = cfgNow.halfResTrace ? 22 : Math.min(22, this.displayMs * 1.32);

    if (hasGpuSample) {
      if (this.emaGpuMs > gpuBudget) {
        this.overBudgetSec += dtSec;
        this.underBudgetSec = 0;
        const delay = gpuBudget < 14 ? 1.2 : 2.6;
        if (this.overBudgetSec >= delay && idx > 0) wantsDown = true;
      } else if (this.emaGpuMs < promoteBelow && !cameraMoving) {
        this.underBudgetSec += dtSec;
        this.overBudgetSec = 0;
        const requiredIdle = this.downshiftCount > 0 ? 6.5 : 4.2;
        if (this.underBudgetSec >= requiredIdle && idx < QUALITY_TIER_ORDER.length - 1) wantsUp = true;
      } else {
        this.overBudgetSec = Math.max(0, this.overBudgetSec - dtSec * 0.5);
        this.underBudgetSec = Math.max(0, this.underBudgetSec - dtSec * 0.5);
      }
    } else {
      // Without GPU timestamps a vsync-limited frame gives no evidence
      // that four times as many pixels will fit.
      if (this.emaCpuMs > cpuBudget) {
        this.overBudgetSec += dtSec;
        this.underBudgetSec = 0;
        if (this.overBudgetSec >= 2.0 && idx > 0) wantsDown = true;
      } else if (this.emaCpuMs < this.displayMs * 0.9 && !cameraMoving && this.downshiftCount > 0) {
        this.underBudgetSec += dtSec;
        this.overBudgetSec = 0;
        if (this.underBudgetSec >= 6.5 && idx < QUALITY_TIER_ORDER.length - 1) wantsUp = true;
      } else {
        this.overBudgetSec = Math.max(0, this.overBudgetSec - dtSec * 0.5);
        this.underBudgetSec = Math.max(0, this.underBudgetSec - dtSec * 0.5);
      }
    }

    if (wantsDown) {
      const prevCfg = cfgNow;
      // Ultra -> High retains the same trace resolution. Skip that step
      // when full-resolution tracing is well outside the frame budget.
      const msRatio = hasGpuSample ? this.emaGpuMs / gpuBudget : this.emaCpuMs / cpuBudget;
      const nextTier = this.activeTier === 'ultra' && msRatio > 1.16
        ? 'balanced' : QUALITY_TIER_ORDER[idx - 1];
      const nextCfg = QUALITY_TIERS[nextTier];
      this.activeTier = nextTier;
      this.overBudgetSec = 0;
      this.underBudgetSec = 0;
      this.cooldownSec = 6.0;
      this.downshiftCount++;
      const metricStr = hasGpuSample ? `${this.emaGpuMs.toFixed(1)}ms GPU` : `${(1000 / this.emaCpuMs).toFixed(0)} FPS`;
      return {
        tierChanged: true,
        dprChanged: nextCfg.dprCap !== prevCfg.dprCap || nextCfg.maxPixels !== prevCfg.maxPixels,
        activeTier: nextTier,
        config: nextCfg,
        reason: `Auto-Governor -> ${nextCfg.label} (${metricStr})`,
      };
    }

    if (wantsUp) {
      const prevCfg = cfgNow;
      const nextTier = QUALITY_TIER_ORDER[idx + 1];
      const nextCfg = QUALITY_TIERS[nextTier];
      this.activeTier = nextTier;
      this.overBudgetSec = 0;
      this.underBudgetSec = 0;
      this.cooldownSec = 7.0;
      const metricStr = hasGpuSample ? `${this.emaGpuMs.toFixed(1)}ms GPU` : `${(1000 / this.emaCpuMs).toFixed(0)} FPS`;
      return {
        tierChanged: true,
        dprChanged: nextCfg.dprCap !== prevCfg.dprCap || nextCfg.maxPixels !== prevCfg.maxPixels,
        activeTier: nextTier,
        config: nextCfg,
        reason: `Auto-Governor -> ${nextCfg.label} (${metricStr})`,
      };
    }

    return { tierChanged: false, dprChanged: false, activeTier: this.activeTier, config: cfgNow, reason: null };
  }
}
