export { setLightSphere } from './setLightSphere';
export { QuasiRayRenderer, QuasiRayRenderer as GaussianGIRenderer } from './QuasiRayRenderer';
export type {
  QuasiRayOptions, QuasiRayStats,
  QuasiRayOptions as GaussianGIOptions, QuasiRayStats as GaussianGIStats,
} from './QuasiRayRenderer';
export type { ParticleMode, UpscaleMode, HybridPtSettings } from '../experiments/hybridGaussianPtEngine';
export type { ToneMapperMode } from '../pipelines/labPipelines';
export type { InteriorApertureDescriptor } from '../scenes/sceneTypes';
export { enhancePhotometricMaterial } from '../experiments/textureEnhancer';
export type { TextureEnhanceOptions, TextureEnhancePreset } from '../experiments/textureEnhancer';
export { QUALITY_TIERS, classifyGpuAdapter, HardwareGovernor } from '../experiments/hardwareGovernor';
export type { QualityMode, QualityTier, TierConfig, AdapterClassification } from '../experiments/hardwareGovernor';
export type { HdriEnvData, HdriPreset } from '../experiments/hdriEnvMap';
export { buildProceduralHdri, parseRadianceHDR } from '../experiments/hdriEnvMap';
