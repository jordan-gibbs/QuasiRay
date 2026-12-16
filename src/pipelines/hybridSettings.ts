import type { TierConfig } from '../experiments/hardwareGovernor';
import type { HybridPtSettings } from '../experiments/hybridGaussianPtEngine';

// The kitchen uses no caustics or doubled glass rays. Preserve that choice
// across governor changes without overriding lens, exposure or material settings.
export function tierSettings(tier: TierConfig, kitchen = false) {
  return {
    halfResTrace: tier.halfResTrace,
    atrousPasses: tier.atrousPasses,
    hdriCandMode: tier.hdriCandMode,
    surfelStride: tier.surfelStride,
    causticPhotons: kitchen ? 0 : tier.causticPhotons,
    enableCaustics: !kitchen && tier.causticPhotons > 0,
    allowSecondMetalBounce: tier.allowSecondMetalBounce,
    enableGlassDoubling: !kitchen && tier.enableGlassDoubling,
    enableMicroShadows: tier.enableMicroShadows,
    restirSpatialMode: tier.restirSpatialMode,
  };
}

export function hybridDefaults(tier: TierConfig, kitchen = false): HybridPtSettings {
  return {
    ...tierSettings(tier, kitchen),
    giGain: 1, multiBounce: 1, specGain: 1,
    dynamicMotionScale: false, temporalAlpha: 0.2, denoiseStrength: 1,
    enableGodRays: false, hdriExposure: 1, postMicroDetail: 0, postFilmGrain: 0,
    dofAperture: 0, dofFocusDist: 1, enableSss: true, enableAutoExposure: true,
    bloomStrength: 0, bloomThreshold: 1.15, particleMode: 'off',
    upscaleMode: 'tsr-quality', upscaleSharpness: 0.12,
  };
}
