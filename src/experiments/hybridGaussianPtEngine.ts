import * as THREE from 'three/webgpu';
import { UpscalerCore } from '@pmndrs/upscaler/core';
import { GAUSSIAN_BYTES, GaussianProxyHierarchy } from '../proxy/meshToGaussianProxy';
import {
  buildGaussianHashGrid,
  buildGpuSceneBvh,
  commitDynamicPrevMatrices,
  DYN_MOTION_FLOATS,
  EMISSIVE_TRI_FLOATS,
  GaussianHashGridData,
  GpuSceneBvhData,
  HASH_TABLE_SIZE,
  MAX_ATLAS_TEXTURES,
  MAX_TLAS_INSTANCES,
  packDynamicMotionUniforms,
  refitDynamicInstances,
  TLAS_INSTANCE_FLOATS,
} from './gpuSceneBvh';
import {
  buildProceduralHdri,
  HdriEnvData,
  HdriGpuResources,
  uploadHdriToGpu,
} from './hdriEnvMap';
import { InteriorApertureDescriptor, SceneLightDescriptor } from '../scenes/sceneTypes';
import { WebGPUTimestampProfiler } from '../metrics/gpuTimer';

import { RectAreaLightTexturesLib } from 'three/addons/lights/RectAreaLightTexturesLib.js';
import scatteringWGSL from './shaders/scattering.wgsl?raw';
import surfaceHitWGSL from './shaders/surfaceHit.wgsl?raw';
import traceDielectricWGSL from './shaders/traceDielectric.wgsl?raw';
import bvhCommonWGSL from './shaders/bvhCommon.wgsl?raw';
import reconstructPos32WGSL from './shaders/reconstructPos32.wgsl?raw';
import updateSurfelWGSL from './shaders/updateSurfelCache.wgsl?raw';
import causticSplatsWGSL from './shaders/causticSplats.wgsl?raw';
import hybridTraceWGSL from './shaders/hybridTrace.wgsl?raw';
import adaptiveCacheWGSL from './shaders/adaptiveCache.wgsl?raw';
import adaptiveScheduleWGSL from './shaders/adaptiveSchedule.wgsl?raw';
import glassTraceWGSL from './shaders/glassTrace.wgsl?raw';
import restirGiWGSL from './shaders/restirGi.wgsl?raw';
import svgfTemporalWGSL from './shaders/svgfTemporal.wgsl?raw';
import svgfAtrousWGSL from './shaders/svgfAtrous.wgsl?raw';
import volumetricFogWGSL from './shaders/volumetricFog.wgsl?raw';
import upsampleTaaWGSL from './shaders/upsampleAndTaa.wgsl?raw';
import sssBlurWGSL from './shaders/sssBlur.wgsl?raw';
import autoFocusWGSL from './shaders/autoFocus.wgsl?raw';
import dofBokehWGSL from './shaders/dofBokeh.wgsl?raw';
import autoExposureWGSL from './shaders/autoExposure.wgsl?raw';
import opticalBloomWGSL from './shaders/opticalBloom.wgsl?raw';
import particleSimWGSL from './shaders/particleSim.wgsl?raw';
import particleRenderWGSL from './shaders/particleRender.wgsl?raw';

export type ParticleMode = 'off' | 'sunbeam-dust' | 'embers' | 'mist';
export type UpscaleMode = 'dlaa' | 'tsr-quality' | 'tsr-balanced' | 'tsr-perf' | 'legacy-taa' | 'off';

export function getUpscaleRenderScale(mode: UpscaleMode): number {
  switch (mode) {
    case 'tsr-quality': return 0.75;
    case 'tsr-balanced': return 0.6667;
    case 'tsr-perf': return 0.58;
    default: return 1.0;
  }
}

export function getUpscaleRenderSize(
  displayW: number,
  displayH: number,
  mode: UpscaleMode
): { width: number; height: number } {
  const s = getUpscaleRenderScale(mode);
  if (s >= 0.999) return { width: Math.max(2, displayW), height: Math.max(2, displayH) };
  return {
    width: Math.max(2, Math.floor((displayW * s) / 2) * 2),
    height: Math.max(2, Math.floor((displayH * s) / 2) * 2),
  };
}

const MAX_GPU_PARTICLES = 8192;
const PARTICLE_BYTES = 64; // 4 x vec4<f32>
const PARTICLE_LIGHTS_BYTES = 512; // 16 lights x 2 x vec4<f32>

export interface HybridPtSettings {
  giGain: number;
  multiBounce: number;
  specGain: number;
  halfResTrace: boolean;
  dynamicMotionScale: boolean;
  temporalAlpha: number;
  denoiseStrength: number;
  enableCaustics: boolean;
  enableMicroShadows: boolean;
  enableGodRays: boolean;
  hdriExposure: number;
  postMicroDetail: number;
  postFilmGrain: number;
  /** v0.1 Hardware-Adaptive Tier parameters (zero shader recompiles!) */
  atrousPasses: 2 | 3;
  hdriCandMode: 0 | 1 | 2;
  surfelStride: number;
  causticPhotons: number;
  allowSecondMetalBounce: boolean;
  enableGlassDoubling: boolean;
  /** Shared total path depth. The lab matches its six-bounce reference by default. */
  maxPathBounces?: number;
  restirSpatialMode: 0 | 1;
  /** v1.0 Physical Thin-Lens Bokeh Depth of Field (0 = off / 0.00ms pinhole; >0 = CoC blur strength in px) */
  dofAperture?: number;
  dofFocusDist?: number;
  /** Explicit entrance pupil radius in scene units for a camera preset. */
  lensRadius?: number;
  /** V47 GPU Dual-Pixel Front-Edge Center Auto-Focus (>0 enables live GPU AF-C: 1.0 = f/2.0, 0.48 = f/4.0) */
  afLensScale?: number;
  /** V47 Optional Manual Focus planar Z-depth override in meters (>0 locks focus, 0 = automatic front-edge AF) */
  afManualLockZ?: number;
  /** V47 Force immediate 0-lag focus snap on this frame (e.g. camera preset switch) */
  afSnapImmediate?: boolean;
  /** V20 Karis-Weighted Two-Lobe Optical HDR Bloom (0 = off / 0.00ms; 0.03..0.12 = Summilux photographic halation) */
  bloomStrength?: number;
  bloomThreshold?: number;
  /** V46 Real-Time 2-Pass Separable Screen-Space Subsurface Scattering on organic/marble SSS materials */
  enableSss?: boolean;
  /** V46 Physical GPU Center-Weighted Auto-Exposure Sensor Adaptation (auto-bypassed in FLIP mode!) */
  enableAutoExposure?: boolean;
  /** V21 GPU Ray-Shadowed, GI-Lit & World-Illuminating Volumetric Particles ('off' = 0.00ms!) */
  particleMode?: ParticleMode;
  particleCount?: number;
  particleIntensity?: number;
  particleSize?: number;
  particleBoundsMin?: [number, number, number];
  particleBoundsMax?: [number, number, number];
  /** V52 WebGPU DLAA / TSR Temporal Super-Resolution mode */
  upscaleMode?: UpscaleMode;
  /** V52 HDR-safe RCAS sharpening [0..1] for DLAA / TSR modes (0 = pure unsharpened temporal reconstruction) */
  upscaleSharpness?: number;
  sampling?: 'full' | 'adaptive' | 'auto';
}

const RESERVOIR_BYTES = 48; // 3 x vec4<f32>
const CAUSTIC_PHOTON_COUNT = 8192;

// 16-sample Halton(2, 3) low-discrepancy sub-pixel jitter sequence for film-grade TAA
const HALTON_16: [number, number][] = [
  [0.5, 0.333333], [0.25, 0.666667], [0.75, 0.111111], [0.125, 0.444444],
  [0.625, 0.777778], [0.375, 0.222222], [0.875, 0.555556], [0.0625, 0.888889],
  [0.5625, 0.037037], [0.3125, 0.37037], [0.8125, 0.703704], [0.1875, 0.148148],
  [0.6875, 0.481481], [0.4375, 0.814815], [0.9375, 0.259259], [0.03125, 0.592593],
];

/**
 * V5 + V6 ENGINE:
 *   0.  Exact FP32 WorldPos from hardware depth32float
 *   1.  8-Ray Surfel Radiance Cache + Explicit Emissive-Triangle CDF NEE
 *   1b. V6 Stochastic Caustic Photon Splatting into O(1) Gaussian Surfel Cache (when glass present!)
 *   2.  Shadow-Demodulated RGB Transmittance + 6-Bounce Snell Glass Refraction + Beer-Lambert + GPU Albedo Atlas
 *   3.  Exact-Velocity ReSTIR GI Spatiotemporal + Emissive NEE Compositing
 *   4.  Zero-Wobble Split SVGF Temporal + Curvature-Aware 3x A-Trous (Glass Zero-Blur!)
 *   5.  100% Native Full-Res Direct N.L + GGX + 4-Step Contact Micro-Shadows + aoMap + Caustic Field + Luma-TAA + Depth-Masked RCAS!
 */
export class HybridGaussianPtEngine {
  private device: GPUDevice;
  public readonly profiler: WebGPUTimestampProfiler;
  public readonly ready: Promise<void>;
  public pipelineCompileMs = 0;
  private pipelinesReady = false;

  private reconstructPipeline!: GPUComputePipeline;
  private surfelPipeline!: GPUComputePipeline;
  private causticTracePipeline!: GPUComputePipeline;
  private causticResolvePipeline!: GPUComputePipeline;
  private ticketBuffer: GPUBuffer | null = null;
  private schedulePipeline!: GPUComputePipeline;
  private traceJobs: GPUTexture | null = null;
  private settledFrames = 0;
  private lightingAge = 0;
  private refreshStride = 1;
  private traceEvenPipeline!: GPUComputePipeline;
  private traceOddPipeline!: GPUComputePipeline;
  private glassPipeline!: GPUComputePipeline;
  private restirPipeline!: GPUComputePipeline;
  private temporalPipeline!: GPUComputePipeline;
  private atrousPipeline!: GPUComputePipeline;
  private volumetricPipeline!: GPUComputePipeline;
  private taaPipeline!: GPUComputePipeline;
  private lightingOnlyPipeline!: GPUComputePipeline;
  private sssPipeline!: GPUComputePipeline;
  private autoFocusPipeline!: GPUComputePipeline;
  private dofPipeline!: GPUComputePipeline;
  private lensPrefilterPipeline!: GPUComputePipeline;
  private lensSamplePipeline!: GPUComputePipeline;
  private aePipeline!: GPUComputePipeline;
  private bloomExtractPipeline!: GPUComputePipeline;
  private bloomBlurPipeline!: GPUComputePipeline;
  private bloomCompositePipeline!: GPUComputePipeline;
  private particleSimPipeline!: GPUComputePipeline;
  private particleRenderPipeline!: GPURenderPipeline;

  // Scene GPU BVH + Emissive Light Table + Gaussian Hash Grid + Albedo Atlas + Caustic Splat buffers
  private bvhNodesBuf: GPUBuffer | null = null;
  private triGeomBuf: GPUBuffer | null = null;
  private triShadeBuf: GPUBuffer | null = null;
  private emissiveBuf: GPUBuffer | null = null;
  private gaussianBufPair: [GPUBuffer, GPUBuffer] | null = null;
  private hashMetaBuf: GPUBuffer | null = null;
  private hashIndicesBuf: GPUBuffer | null = null;
  private causticAccumBuf: GPUBuffer | null = null;
  private causticSmoothBuf: GPUBuffer | null = null;
  private albedoAtlasTex: GPUTexture | null = null;
  private surfaceAtlasTex: GPUTexture | null = null;
  private surfaceMaterialsBuf: GPUBuffer | null = null;
  private atlasSampler: GPUSampler;
  private hdriGpu: HdriGpuResources;
  private hasHdriEnv = false;
  private hdriName = 'Scene Default';
  private lightsBuf: GPUBuffer;
  private ltcBuf: GPUBuffer;
  private static tables: ReturnType<typeof RectAreaLightTexturesLib.init> | null = null;
  private rectData = new Float32Array(64);
  private prevRectData = new Float32Array(64);
  private lightAxisU = new THREE.Vector3();
  private lightAxisV = new THREE.Vector3();
  private particlesBuf: GPUBuffer;
  private particleLightsBuf: GPUBuffer;

  // ReSTIR GI reservoir buffers (candidate + ping-pong temporal pair)
  private candResBuf: GPUBuffer | null = null;
  private resBufPair: [GPUBuffer, GPUBuffer] | null = null;

  // Uniform buffers
  private reconstructUniformBuf: GPUBuffer;
  private surfelUniformBuf: GPUBuffer;
  private causticUniformBuf: GPUBuffer;
  private traceUniformBuf: GPUBuffer;
  private restirUniformBuf: GPUBuffer;
  private temporalUniformBuf: GPUBuffer;
  private atrousUniformBufs: GPUBuffer[];
  private volumetricUniformBuf: GPUBuffer;
  private taaUniformBuf: GPUBuffer;
  private sssUniformBufs: [GPUBuffer, GPUBuffer];
  private afUniformBuf: GPUBuffer;
  private afStateBuf: GPUBuffer;
  private afReadbackBuf: GPUBuffer;
  private dofUniformBuf: GPUBuffer;
  private aeUniformBuf: GPUBuffer;
  private aeStateBuf: GPUBuffer;
  private bloomUniformBufs: GPUBuffer[];
  private particleSimUniformBuf: GPUBuffer;
  private particleRenderUniformBuf: GPUBuffer;

  // Resolution-dependent textures (V52 Decoupled Display D, Render R = fullW/fullH, Trace T)
  private displayW = 0;
  private displayH = 0;
  private fullW = 0;
  private fullH = 0;
  private allocTraceW = 0;
  private allocTraceH = 0;
  private autoHalf = false;
  private traceW = 0;
  private traceH = 0;
  private volW = 0;
  private volH = 0;
  private bloomW = 0;
  private bloomH = 0;
  private scaleDiv = 1;
  private prevScaleDiv = 1;

  // V52 @pmndrs/upscaler/core pure-WGSL FSR2/TSR/DLAA temporal super-resolution core
  private temporalUpscaler: UpscalerCore<GPUTexture> | null = null;
  private upscalerDispW = 0;
  private upscalerDispH = 0;
  private upscalerRenW = 0;
  private upscalerRenH = 0;
  private upscalerReady = false;
  private upscalerPrepGen = 0;
  private activeUpscaleMode: UpscaleMode = 'legacy-taa';

  // V28 Zero-Copy Ping-Pong Exact FP32 world-space position & precomputed geometric normals (eliminates 31MB/frame VRAM copy!)
  private worldPos32Pair: [GPUTexture, GPUTexture] | null = null;
  private geomNormPair: [GPUTexture, GPUTexture] | null = null;
  private prevPosPredTex: GPUTexture | null = null;
  private velocityTex: GPUTexture | null = null;

  private rawDirectTex: GPUTexture | null = null;
  private rawDirectGlassTex: GPUTexture | null = null;
  private rawEmiNeeTex: GPUTexture | null = null;
  private rawIndirectTex: GPUTexture | null = null;
  private rawSpecTex: GPUTexture | null = null;
  private rawSpecGlassTex: GPUTexture | null = null;

  // Split SVGF temporal ping-pong buffers
  private tempDirPair: [GPUTexture, GPUTexture] | null = null;
  private tempIndPair: [GPUTexture, GPUTexture] | null = null;
  private tempSpecPair: [GPUTexture, GPUTexture] | null = null;
  private momentsPair: [GPUTexture, GPUTexture] | null = null;

  // Split SVGF A-Trous ping-pong buffers (3 crisp passes: step = 1, 2, 4)
  private atrousDirPair: [GPUTexture, GPUTexture] | null = null;
  private atrousIndPair: [GPUTexture, GPUTexture] | null = null;
  private atrousSpecPair: [GPUTexture, GPUTexture] | null = null;

  // V9 Volumetric sunbeam god-ray ping-pong buffers (half-res)
  private volFogPair: [GPUTexture, GPUTexture] | null = null;

  // Render-res TAA / lighting-resolve / SSSS / reactive + Display-res DoF/Bloom/Final HDR output
  private taaHistPair: [GPUTexture, GPUTexture] | null = null;
  private renderHdrTex: GPUTexture | null = null;
  private renderSssOutTex: GPUTexture | null = null;
  private reactiveTex: GPUTexture | null = null;
  private sssTempTex: GPUTexture | null = null;
  private dofSrcTex: GPUTexture | null = null;
  private bloomTightTex: GPUTexture | null = null;
  private bloomTempTex: GPUTexture | null = null;
  private bloomWideTex: GPUTexture | null = null;
  public finalLinearTex: GPUTexture | null = null;
  public finalRawGiTex: GPUTexture | null = null;
  public finalLinearThreeTex: THREE.ExternalTexture | null = null;
  public finalRawGiThreeTex: THREE.ExternalTexture | null = null;

  public bvhData: GpuSceneBvhData | null = null;
  public hashData: GaussianHashGridData | null = null;
  private l0Count = 0;
  private emissiveCount = 0;
  private atlasTexCount = 0;
  private hasTransmissive = 0;
  private hasSssMaterials = false;
  private aeResetNext = true;
  private lastAeTimeMs = 0;
  private atlasRects = new Float32Array(MAX_ATLAS_TEXTURES * 4);
  private transCenter = new THREE.Vector3();
  private transRadius = 0;
  private instanceCount = 1;
  private instanceUniformData = new Float32Array(MAX_TLAS_INSTANCES * TLAS_INSTANCE_FLOATS);
  private interiorAperture: InteriorApertureDescriptor | null = null;

  private surfelPing = 0;
  private resPing = 0;
  private tempPing = 0;
  private volPing = 0;
  private stableFogFrames = 0;
  private taaPing = 0;
  private gbufPing = 0;
  private frameIndex = 0;
  private staticLightFrames = 0;
  private stableSurfelPasses = 0;
  private prevMultiBounce = -1;
  private forceResetHistory = true;
  private prevLensBeforeSr = false;
  private lensSampleCount = 0;
  private prevLensFocus = 0;
  private prevLensRadius = 0;
  private lightChangedFrames = 0;
  private lightGlideFrames = 0;
  private nvtReactiveBoost = 0.0;
  private prevViewProj = new THREE.Matrix4();
  private prevCamPos = new THREE.Vector3();
  private hasPrevViewProj = false;
  private motionCooldownFrames = 0;
  private reflectionMotion = 0;
  private jitterBlend = 1.0;
  private lastStaticFullResMs = 0;
  private staticFullResFrames = 0;
  private sceneDiag = 6.0;
  private sceneBoundsMin = new THREE.Vector3(-1.5, 0.0, -1.5);
  private sceneBoundsMax = new THREE.Vector3(1.5, 2.0, 1.5);
  private particleResetFlag = true;
  private lastParticleNowMs = 0;
  private particleTimeSec = 0;

  // V15 Zero-Allocation Pre-Cached Texture Views, BindGroups & Persistent Uniform Scratch Buffers (0 GC allocs/frame!)
  private viewCache = new WeakMap<GPUTexture, GPUTextureView>();
  private bgCache = new Map<string, GPUBindGroup>();
  private cachedGbufRefs: [GPUTexture | null, GPUTexture | null, GPUTexture | null, GPUTexture | null, GPUTexture | null] = [
    null, null, null, null, null,
  ];
  private scratchLightData = new Float32Array(8 * 8);
  private prevLightData = new Float32Array(8 * 8);
  private prevLightCount = -1;
  private prevHdriExp = -1;
  private scratchTmpPos = new THREE.Vector3();
  private scratchTmpFwd = new THREE.Vector3();
  private liveAfFocusZ = 1.2;
  private liveAfTargetZ = 1.2;
  private liveAfAperturePx = 0.0;
  private liveAfHits = 0;
  private afReadbackInFlight = false;
  private isDisposed = false;
  private scratchReconstructAb = new ArrayBuffer(304 + (MAX_TLAS_INSTANCES - 1) * DYN_MOTION_FLOATS * 4);
  private scratchSurfelAb = new ArrayBuffer(3152);
  private scratchCausticAb = new ArrayBuffer(2880);
  private scratchTraceAb = new ArrayBuffer(4272);
  private scratchRestirAb = new ArrayBuffer(2752);
  private scratchTemporalAb = new ArrayBuffer(208);
  private scratchAtrousAb = new ArrayBuffer(48);
  private scratchVolAb = new ArrayBuffer(3088);
  private scratchTaaAb = new ArrayBuffer(848);
  private scratchSssAb = new ArrayBuffer(32);
  private scratchAfAb = new ArrayBuffer(64);
  private scratchDofAb = new ArrayBuffer(80);
  private scratchAeAb = new ArrayBuffer(32);
  private scratchBloomAb = new ArrayBuffer(48);
  private scratchParticleSimAb = new ArrayBuffer(2928);
  private scratchParticleRenderAb = new ArrayBuffer(128);

  private getView(tex: GPUTexture): GPUTextureView {
    let v = this.viewCache.get(tex);
    if (!v) {
      v = tex.createView();
      this.viewCache.set(tex, v);
    }
    return v;
  }

  private getBg(key: string, build: () => GPUBindGroup): GPUBindGroup {
    let bg = this.bgCache.get(key);
    if (!bg) {
      bg = build();
      this.bgCache.set(key, bg);
    }
    return bg;
  }

  private invalidateBindGroups(): void {
    this.bgCache.clear();
  }

  constructor(device: GPUDevice) {
    this.device = device;
    this.profiler = new WebGPUTimestampProfiler(device, 36);

    if (UpscalerCore.isSupported(device)) {
      this.temporalUpscaler = new UpscalerCore<GPUTexture>({
        device,
        allocateTexture: (desc) => {
          const usage =
            GPUTextureUsage.TEXTURE_BINDING |
            GPUTextureUsage.STORAGE_BINDING |
            GPUTextureUsage.COPY_SRC |
            GPUTextureUsage.COPY_DST |
            (desc.format === 'rgba16float' ? GPUTextureUsage.RENDER_ATTACHMENT : 0);
          const tex = device.createTexture({
            label: desc.label,
            size: [desc.width, desc.height, 1],
            format: desc.format,
            usage,
          });
          return { gpu: tex, handle: tex, destroy: () => tex.destroy() };
        },
      });
      this.temporalUpscaler.settings.autoExposure = false;
      this.temporalUpscaler.settings.exposure = 1.0;
      this.temporalUpscaler.settings.sharpness = 0.12;
      // V52.1 FSR_RCAS_DENOISE: suppresses sharpening on lone 1px GI/specular outliers so moving walls & thin moldings never sparkle!
      this.temporalUpscaler.settings.rcasDenoise = true;
      this.temporalUpscaler.settings.lockThinFeatures = true;
      this.temporalUpscaler.settings.detectShadingChanges = true;
    }

    const makeModule = (label: string, code: string) => {
      const module = device.createShaderModule({ label, code });
      if (typeof module.getCompilationInfo === 'function') {
        module.getCompilationInfo().then((info) => {
          const errs = info.messages.filter((m) => m.type === 'error');
          if (errs.length > 0) {
            const detail = errs
              .map((m) => `${label}:${m.lineNum}:${m.linePos} ${m.message}`)
              .join(' | ');
            console.error('[WGSL COMPILE ERROR]', detail);
          }
        });
      }
      return module;
    };

    const makePipeAsync = (label: string, code: string, entryPoint = 'main') => {
      const module = makeModule(label, code);
      return device.createComputePipelineAsync({
        label,
        layout: 'auto',
        compute: { module, entryPoint },
      });
    };

    const tPipe0 = performance.now();
    const causticModule = makeModule('HybridCausticSplatsV9', bvhCommonWGSL + '\n' + causticSplatsWGSL);
    const commonTrace = [bvhCommonWGSL, surfaceHitWGSL, traceDielectricWGSL, ''].join('\n');
    const glassModule = makeModule('GlassTransport', commonTrace + glassTraceWGSL);
    const traceModule = makeModule('Hybrid1BounceTraceV15', commonTrace + scatteringWGSL + '\n' + hybridTraceWGSL + '\n' + adaptiveCacheWGSL);
    const taaModule = makeModule('HybridUpsampleTaaV10', bvhCommonWGSL + '\n' + scatteringWGSL + '\n' + upsampleTaaWGSL);
    const bloomModule = makeModule('HybridOpticalBloomV20', opticalBloomWGSL);
    const particleRenderModule = makeModule('HybridParticleRenderV21', particleRenderWGSL);

    // V25 Parallel Async WebGPU Pipeline Compilation: compiles all 18 compute/render shaders concurrently
    // on Dawn worker threads WHILE scene GLTF/HDRI assets stream over the network!
    this.ready = Promise.all([
      makePipeAsync('AdaptiveRaySchedule', adaptiveScheduleWGSL),
      makePipeAsync('HybridDepthPos32V5', reconstructPos32WGSL),
      makePipeAsync('HybridSurfelCacheV9', bvhCommonWGSL + '\n' + updateSurfelWGSL),
      device.createComputePipelineAsync({ label: 'HybridCausticTraceV9', layout: 'auto', compute: { module: causticModule, entryPoint: 'traceCaustics' } }),
      device.createComputePipelineAsync({ label: 'HybridCausticResolveV9', layout: 'auto', compute: { module: causticModule, entryPoint: 'resolveCaustics' } }),
      device.createComputePipelineAsync({ label: 'HybridTraceEvenV15', layout: 'auto', compute: { module: traceModule, entryPoint: 'mainEven' } }),
      device.createComputePipelineAsync({ label: 'HybridTraceOddV15', layout: 'auto', compute: { module: traceModule, entryPoint: 'mainOdd' } }),
      device.createComputePipelineAsync({ label: 'TraceGlass', layout: 'auto', compute: { module: glassModule, entryPoint: 'main' } }),
      makePipeAsync('HybridRestirGiV9', bvhCommonWGSL + '\n' + restirGiWGSL),
      makePipeAsync('HybridSvgfTemporalV9', svgfTemporalWGSL),
      makePipeAsync('HybridSvgfAtrousV5', svgfAtrousWGSL),
      makePipeAsync('HybridVolumetricFogV9', bvhCommonWGSL + '\n' + volumetricFogWGSL),
      device.createComputePipelineAsync({ label: 'HybridUpsampleTaaV10', layout: 'auto', compute: { module: taaModule, entryPoint: 'main' } }),
      device.createComputePipelineAsync({ label: 'HybridLightingOnlyV52', layout: 'auto', compute: { module: taaModule, entryPoint: 'main_lighting_only' } }),
      makePipeAsync('HybridSssBlurV46', scatteringWGSL + '\n' + sssBlurWGSL),
      makePipeAsync('HybridAutoFocusV47', autoFocusWGSL),
      makePipeAsync('HybridDofBokehV10', dofBokehWGSL),
      makePipeAsync('LensPrefilter', dofBokehWGSL, 'prefilterLens'),
      makePipeAsync('LensSamples', dofBokehWGSL, 'resolveLensSamples'),
      makePipeAsync('HybridAutoExposureV46', autoExposureWGSL),
      device.createComputePipelineAsync({ label: 'HybridBloomExtractV20', layout: 'auto', compute: { module: bloomModule, entryPoint: 'bloomExtract' } }),
      device.createComputePipelineAsync({ label: 'HybridBloomBlurV20', layout: 'auto', compute: { module: bloomModule, entryPoint: 'bloomBlur' } }),
      device.createComputePipelineAsync({ label: 'HybridBloomCompositeV20', layout: 'auto', compute: { module: bloomModule, entryPoint: 'bloomComposite' } }),
      makePipeAsync('HybridParticleSimV21', bvhCommonWGSL + '\n' + particleSimWGSL),
      device.createRenderPipelineAsync({
        label: 'HybridParticleRenderPipeV21',
        layout: 'auto',
        vertex: { module: particleRenderModule, entryPoint: 'vsMain' },
        fragment: {
          module: particleRenderModule,
          entryPoint: 'fsMain',
          targets: [
            {
              format: 'rgba16float',
              blend: {
                color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
                alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
              },
            },
          ],
        },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
      }),
    ]).then((pipes) => {
      [
        this.schedulePipeline,
        this.reconstructPipeline,
        this.surfelPipeline,
        this.causticTracePipeline,
        this.causticResolvePipeline,
        this.traceEvenPipeline,
        this.traceOddPipeline,
        this.glassPipeline,
        this.restirPipeline,
        this.temporalPipeline,
        this.atrousPipeline,
        this.volumetricPipeline,
        this.taaPipeline,
        this.lightingOnlyPipeline,
        this.sssPipeline,
        this.autoFocusPipeline,
        this.dofPipeline,
        this.lensPrefilterPipeline,
        this.lensSamplePipeline,
        this.aePipeline,
        this.bloomExtractPipeline,
        this.bloomBlurPipeline,
        this.bloomCompositePipeline,
        this.particleSimPipeline,
        this.particleRenderPipeline,
      ] = pipes;
      this.pipelinesReady = true;
      this.pipelineCompileMs = performance.now() - tPipe0;
    });

    this.atlasSampler = device.createSampler({
      label: 'HybridAtlasSampler',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });

    this.hdriGpu = uploadHdriToGpu(device, buildProceduralHdri('none'));

    // Three also compiles RectAreaLightNode while building the material MRT.
    // Register LTC before the first draw, then share its data with compute.
    const tables = HybridGaussianPtEngine.tables ??= RectAreaLightTexturesLib.init();
    THREE.RectAreaLightNode.setLTC(tables);
    // Resolve already uses all 16 sampled textures. Pack both 64x64 LTC
    // tables in a single buffer, looked up only by the rectangle branch.
    this.ltcBuf = device.createBuffer({
      label: 'RectAreaLight LTC', size: 2 * 64 * 64 * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const ltc = new Float32Array(64 * 64 * 8);
    ltc.set(tables.LTC_FLOAT_1.image.data as unknown as Float32Array);
    ltc.set(tables.LTC_FLOAT_2.image.data as unknown as Float32Array, 64 * 64 * 4);
    this.device.queue.writeBuffer(this.ltcBuf, 0, ltc);
    this.lightsBuf = device.createBuffer({
      size: 8 * 32,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.particlesBuf = device.createBuffer({
      label: 'HybridGpuParticlesV21',
      size: MAX_GPU_PARTICLES * PARTICLE_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.particleLightsBuf = device.createBuffer({
      label: 'HybridParticleLightsV21',
      size: PARTICLE_LIGHTS_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.reconstructUniformBuf = device.createBuffer({
      size: 304 + (MAX_TLAS_INSTANCES - 1) * DYN_MOTION_FLOATS * 4,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    // Surfel, trace and resolve include 8 x 32 bytes of rectangular emitter axes.
    this.surfelUniformBuf = device.createBuffer({ size: 3152, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.causticUniformBuf = device.createBuffer({ size: 2880, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.traceUniformBuf = device.createBuffer({ size: 4272, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.restirUniformBuf = device.createBuffer({ size: 2752, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.temporalUniformBuf = device.createBuffer({ size: 208, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.atrousUniformBufs = [0, 1, 2].map(() =>
      device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
    );
    this.volumetricUniformBuf = device.createBuffer({ size: 3088, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.taaUniformBuf = device.createBuffer({ size: 848, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.sssUniformBufs = [
      device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }),
      device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }),
    ];
    this.afUniformBuf = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.afStateBuf = device.createBuffer({
      label: 'HybridAutoFocusStateV47',
      size: 48,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    device.queue.writeBuffer(this.afStateBuf, 0, new Float32Array([1.2, 1.2, 0.0, 0.0, 0, 0, 0, 0, 0, 0, -1, 0]));
    this.afReadbackBuf = device.createBuffer({
      label: 'HybridAutoFocusReadbackV47',
      size: 16,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    this.dofUniformBuf = device.createBuffer({ size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.aeUniformBuf = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.aeStateBuf = device.createBuffer({
      label: 'HybridAutoExposureStateV46',
      size: 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this.aeStateBuf, 0, new Float32Array([1.0, 0.25, 1.0, 0.0]));
    this.bloomUniformBufs = [0, 1, 2, 3, 4, 5].map(() =>
      device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
    );
    this.particleSimUniformBuf = device.createBuffer({ size: 2928, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.particleRenderUniformBuf = device.createBuffer({ size: 128, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  }

  public getLiveAfMetrics(): { focusZ: number; targetZ: number; aperturePx: number; hits: number } {
    return {
      focusZ: this.liveAfFocusZ,
      targetZ: this.liveAfTargetZ,
      aperturePx: this.liveAfAperturePx,
      hits: this.liveAfHits,
    };
  }

  public setHdriEnv(data: HdriEnvData | null): void {
    this.hdriGpu.destroy();
    if (!data || data.totalLuminance <= 1e-6) {
      this.hdriGpu = uploadHdriToGpu(this.device, buildProceduralHdri('none'));
      this.hasHdriEnv = false;
      this.hdriName = 'Scene Default';
    } else {
      this.hdriGpu = uploadHdriToGpu(this.device, data);
      this.hasHdriEnv = true;
      this.hdriName = data.name;
    }
    this.invalidateBindGroups();
    this.notifyLightChanged();
    this.resetHistory();
  }

  public getHdriName(): string {
    return this.hdriName;
  }

  public isHdriActive(): boolean {
    return this.hasHdriEnv;
  }

  public isCameraMoving(): boolean {
    return this.motionCooldownFrames > 0;
  }

  /** Returns smoothly ramped sub-pixel Halton jitter (tight 0.52px sub-pixel span keeps 4K pores/albedo razor-sharp with silky AA!) */
  public setInteriorAperture(aperture: InteriorApertureDescriptor | null): void {
    this.interiorAperture = aperture;
  }

  public getHaltonJitter(): [number, number] {
    const h = HALTON_16[this.frameIndex & 15];
    // V52 Full [-0.5, +0.5] pixel Halton subpixel footprint continuously (never starve temporal coverage during motion!)
    return [h[0] - 0.5, h[1] - 0.5];
  }

  public isTemporalUpscalerReady(): boolean {
    return this.upscalerReady && Boolean(this.temporalUpscaler?.isReady);
  }

  public getResolutionInfo(): {
    displayW: number;
    displayH: number;
    renderW: number;
    renderH: number;
    traceW: number;
    traceH: number;
    refreshStride: number;
    mode: UpscaleMode;
  } {
    return {
      displayW: this.displayW,
      displayH: this.displayH,
      renderW: this.fullW,
      renderH: this.fullH,
      traceW: this.traceW,
      traceH: this.traceH,
      refreshStride: this.refreshStride,
      mode: this.activeUpscaleMode,
    };
  }

  /** Compile during asset loading so the first frames use the final trace grid. */
  public prepareUpscaler(dW: number, dH: number, mode: UpscaleMode): void {
    if (!this.temporalUpscaler || mode === 'off' || mode === 'legacy-taa') return;
    const desired = getUpscaleRenderSize(dW, dH, mode);
    if (
      this.upscalerDispW !== dW ||
      this.upscalerDispH !== dH ||
      this.upscalerRenW !== desired.width ||
      this.upscalerRenH !== desired.height
    ) {
      this.upscalerDispW = dW;
      this.upscalerDispH = dH;
      this.upscalerRenW = desired.width;
      this.upscalerRenH = desired.height;
      this.temporalUpscaler.configure({
        displayWidth: dW,
        displayHeight: dH,
        renderWidth: desired.width,
        renderHeight: desired.height,
        path: 'temporal',
        depthMode: 'hardware',
        jitter: true,
      });
      this.invalidateBindGroups();
      this.forceResetHistory = true;
      if (!this.temporalUpscaler.isReady) {
        this.upscalerReady = false;
        const gen = ++this.upscalerPrepGen;
        void this.temporalUpscaler.prepare().then(() => {
          if (!this.isDisposed && gen === this.upscalerPrepGen) {
            this.upscalerReady = true;
            this.forceResetHistory = true;
          }
        });
      } else {
        this.upscalerReady = true;
      }
    }
  }

  /**
   * V52 Decoupled Frame Preparation: configures @pmndrs/upscaler/core for (D, R) and returns exact
   * per-frame subpixel jitter. When the upscaler is compiling on the first 1-2 frames, keeps R = D cleanly!
   */
  public beginHybridFrame(
    displayW: number,
    displayH: number,
    mode: UpscaleMode
  ): { renderW: number; renderH: number; jx: number; jy: number; useViewOffset: boolean } {
    this.activeUpscaleMode = mode;
    const dW = Math.max(2, Math.floor(displayW));
    const dH = Math.max(2, Math.floor(displayH));
    const wantsSr = mode === 'dlaa' || mode === 'tsr-quality' || mode === 'tsr-balanced' || mode === 'tsr-perf';

    if (!wantsSr || !this.temporalUpscaler) {
      if (mode === 'off') {
        return { renderW: dW, renderH: dH, jx: 0, jy: 0, useViewOffset: false };
      }
      const [jx, jy] = this.getHaltonJitter();
      return { renderW: dW, renderH: dH, jx, jy, useViewOffset: false };
    }

    this.prepareUpscaler(dW, dH, mode);

    if (!this.upscalerReady || !this.temporalUpscaler.isReady) {
      const [jx, jy] = this.getHaltonJitter();
      return { renderW: dW, renderH: dH, jx, jy, useViewOffset: false };
    }

    const jit = this.temporalUpscaler.beginFrame();
    return {
      renderW: this.upscalerRenW,
      renderH: this.upscalerRenH,
      jx: jit?.x ?? 0,
      jy: jit?.y ?? 0,
      useViewOffset: true,
    };
  }

  public uploadSceneAndProxy(
    scene: THREE.Scene,
    hierarchy: GaussianProxyHierarchy,
    dynamicRoot?: THREE.Object3D | THREE.Object3D[] | null,
    maxSafeTriangles?: number
  ): { bvhMs: number; hashMs: number } {
    const limitTris =
      maxSafeTriangles ??
      Math.max(65_536, Math.min(900_000, Math.floor((this.device.limits.maxStorageBufferBindingSize * 0.8) / 96)));
    const maxAtlasDim = Math.min(4096, this.device.limits.maxTextureDimension2D || 2048);
    const bvh = buildGpuSceneBvh(scene, dynamicRoot ?? null, limitTris, maxAtlasDim);
    const hash = buildGaussianHashGrid(hierarchy);
    this.bvhData = bvh;
    this.hashData = hash;
    this.l0Count = hierarchy.l0Count;
    this.emissiveCount = bvh.emissiveCount;
    this.atlasTexCount = bvh.atlasTexCount;
    this.atlasRects.set(bvh.atlasRects);
    this.hasTransmissive = bvh.transmissiveTriCount > 0 ? 1 : 0;
    let foundSss = false;
    scene.traverseVisible((obj) => {
      if (foundSss || !(obj as THREE.Mesh).isMesh) return;
      const mats = Array.isArray((obj as THREE.Mesh).material)
        ? ((obj as THREE.Mesh).material as THREE.Material[])
        : [(obj as THREE.Mesh).material as THREE.Material];
      for (const m of mats) {
        if ((m as any)?.userData?.sss?.weight > 0.05) {
          foundSss = true;
          break;
        }
      }
    });
    this.hasSssMaterials = foundSss;
    this.aeResetNext = true;
    this.transCenter.copy(bvh.transmissiveBoundsCenter);
    this.transRadius = bvh.transmissiveBoundsRadius;
    this.instanceCount = bvh.instanceCount;
    this.instanceUniformData.set(bvh.instanceUniformData);
    this.interiorAperture = null;
    this.sceneDiag = Math.max(1.0, bvh.boundsMax.distanceTo(bvh.boundsMin));
    this.sceneBoundsMin.copy(bvh.boundsMin);
    this.sceneBoundsMax.copy(bvh.boundsMax);
    this.particleResetFlag = true;

    this.bvhNodesBuf?.destroy();
    this.triGeomBuf?.destroy();
    this.triShadeBuf?.destroy();
    this.emissiveBuf?.destroy();
    this.gaussianBufPair?.[0].destroy();
    this.gaussianBufPair?.[1].destroy();
    this.hashMetaBuf?.destroy();
    this.hashIndicesBuf?.destroy();
    this.causticAccumBuf?.destroy();
    this.causticSmoothBuf?.destroy();
    this.albedoAtlasTex?.destroy();
    this.surfaceAtlasTex?.destroy();
    this.surfaceMaterialsBuf?.destroy();

    const uploadRaw = (label: string, ab: ArrayBufferLike, byteOffset: number, byteLength: number) => {
      const size = Math.max(32, byteLength);
      const buf = this.device.createBuffer({ label, size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      if (byteLength > 0) this.device.queue.writeBuffer(buf, 0, ab as ArrayBuffer, byteOffset, byteLength);
      return buf;
    };

    this.bvhNodesBuf = uploadRaw('HybridBvhNodes', bvh.nodesBuf, 0, bvh.nodesBuf.byteLength);
    this.triGeomBuf = uploadRaw('HybridTriGeom', bvh.triGeomData.buffer, bvh.triGeomData.byteOffset, bvh.triGeomData.byteLength);
    this.triShadeBuf = uploadRaw('HybridTriShade', bvh.triShadeData.buffer, bvh.triShadeData.byteOffset, bvh.triShadeData.byteLength);
    this.emissiveBuf = uploadRaw(
      'HybridEmissiveTris',
      bvh.emissiveTriData.buffer,
      bvh.emissiveTriData.byteOffset,
      Math.max(EMISSIVE_TRI_FLOATS * 4, bvh.emissiveTriData.byteLength)
    );

    const gSize = Math.max(GAUSSIAN_BYTES, hierarchy.l0Data.byteLength);
    const gA = this.device.createBuffer({ label: 'HybridGaussA', size: gSize, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const gB = this.device.createBuffer({ label: 'HybridGaussB', size: gSize, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    if (hierarchy.l0Data.byteLength > 0) {
      this.device.queue.writeBuffer(gA, 0, hierarchy.l0Data.buffer, hierarchy.l0Data.byteOffset, hierarchy.l0Data.byteLength);
      this.device.queue.writeBuffer(gB, 0, hierarchy.l0Data.buffer, hierarchy.l0Data.byteOffset, hierarchy.l0Data.byteLength);
    }
    this.gaussianBufPair = [gA, gB];

    this.hashMetaBuf = uploadRaw('HybridHashMeta', hash.bucketMeta.buffer, hash.bucketMeta.byteOffset, hash.bucketMeta.byteLength);
    this.hashIndicesBuf = uploadRaw('HybridHashIdx', hash.indices.buffer, hash.indices.byteOffset, hash.indices.byteLength);

    // V6 Caustic Splatting buffers (zero-initialized -> safe even when hasTransmissive == 0)
    const causticByteSize = Math.max(16, this.l0Count * 16);
    this.causticAccumBuf = this.device.createBuffer({
      label: 'HybridCausticAccum',
      size: causticByteSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.causticSmoothBuf = this.device.createBuffer({
      label: 'HybridCausticSmooth',
      size: causticByteSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    // The packed normal XY, roughness G and metalness B are linear data.
    // Reuse the albedo sampler. Neither resource is bound during shadow-only passes.
    const surface = bvh.surfaceAtlas;
    this.surfaceAtlasTex = this.device.createTexture({
      label: 'HybridSurfaceAtlas',
      size: [surface.width, surface.height, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.device.queue.writeTexture(
      { texture: this.surfaceAtlasTex }, surface.pixels.buffer as ArrayBuffer,
      { offset: surface.pixels.byteOffset, bytesPerRow: surface.width * 4 },
      [surface.width, surface.height, 1]
    );
    this.surfaceMaterialsBuf = this.device.createBuffer({
      label: 'HybridSurfaceMaterials', size: surface.materials.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.surfaceMaterialsBuf, 0, surface.materials.buffer as ArrayBuffer);

    // V5 GPU Albedo Texture Atlas (rgba8unorm-srgb -> hardware sRGB->linear decode!)
    this.albedoAtlasTex = this.device.createTexture({
      label: 'HybridAlbedoAtlas',
      size: [bvh.atlasWidth, bvh.atlasHeight, 1],
      format: 'rgba8unorm-srgb',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.device.queue.writeTexture(
      { texture: this.albedoAtlasTex },
      bvh.atlasData.buffer as ArrayBuffer,
      {
        offset: bvh.atlasData.byteOffset,
        bytesPerRow: bvh.atlasWidth * 4,
        rowsPerImage: bvh.atlasHeight,
      },
      [bvh.atlasWidth, bvh.atlasHeight, 1]
    );

    this.surfelPing = 0;
    this.resPing = 0;
    this.frameIndex = 0;
    this.lastStaticFullResMs = 0;
    this.staticFullResFrames = 0;
    this.prevLightCount = -1;
    this.prevHdriExp = -1;
    this.invalidateBindGroups();
    this.resetHistory();
    return { bvhMs: bvh.buildMs, hashMs: hash.buildMs };
  }

  /** v1.0 Zero-Rebuild (<0.15 ms) Multi-Object 16-Instance Dynamic TLAS Refit! */
  public refitDynamicScene(): void {
    if (!this.bvhData || this.bvhData.dynamicInstances.length === 0) return;
    refitDynamicInstances(this.bvhData);
    this.instanceCount = this.bvhData.instanceCount;
    this.instanceUniformData.set(this.bvhData.instanceUniformData);
    this.transCenter.copy(this.bvhData.transmissiveBoundsCenter);
    this.transRadius = this.bvhData.transmissiveBoundsRadius;
    if (this.bvhData.dynamicEmissiveCount > 0 && this.emissiveBuf && this.bvhData.emissiveTriData.byteLength > 0) {
      this.device.queue.writeBuffer(
        this.emissiveBuf,
        0,
        this.bvhData.emissiveTriData.buffer as ArrayBuffer,
        this.bvhData.emissiveTriData.byteOffset,
        this.bvhData.emissiveTriData.byteLength
      );
    }
    // Smooth continuous dynamic motion uses gentle glide tracking (preserves ReSTIR M=6 -> zero GI boiling!)
    this.lightGlideFrames = Math.max(this.lightGlideFrames, 3);
  }

  public notifyLightChanged(): void {
    this.lightChangedFrames = 12;
  }

  /** Smooth continuous light/exposure animation (e.g. scroll sun-arc): responsive tracking without nuking temporal GI! */
  public notifyLightGliding(): void {
    this.lightGlideFrames = Math.max(this.lightGlideFrames, 4);
  }

  public resetHistory(): void {
    this.forceResetHistory = true;
    this.hasPrevViewProj = false;
    this.motionCooldownFrames = 0;
    if (this.temporalUpscaler && this.upscalerDispW > 0) {
      this.temporalUpscaler.resetHistory();
    }
  }

  /** V42: Reactive TAA pulse when a freshly synthesized 16K/32K NVT page is published. */
  public pulseNvtReactive(): void {
    this.nvtReactiveBoost = 1.0;
  }

  public ensureTargets(renderW: number, renderH: number, displayW = renderW, displayH = renderH): void {
    if (
      renderW === this.fullW &&
      renderH === this.fullH &&
      displayW === this.displayW &&
      displayH === this.displayH &&
      this.finalLinearTex
    ) {
      return;
    }

    const safeMaxResBytes = Math.min(
      120 * 1024 * 1024,
      Math.floor(this.device.limits.maxStorageBufferBindingSize * 0.92)
    );
    const maxResPixels = Math.floor(safeMaxResBytes / RESERVOIR_BYTES);
    // V52 Astra Perf-Trap Fix: check reservoir cap against DISPLAY pixels so lowering R (e.g. 0.75x TSR Quality)
    // NEVER accidentally switches T from half-res to full-res (which would trace 1.78-2.25x MORE rays!)
    const autoHalf = displayW * displayH > maxResPixels;
    const allocDiv = autoHalf ? 2 : 1;
    const allocW = Math.max(2, Math.ceil(renderW / allocDiv));
    const allocH = Math.max(2, Math.ceil(renderH / allocDiv));
    // Quarter-res smooth volumetric god-ray buffer (Render R/4) + Bloom pyramid (Display D/4)
    const volW = Math.max(2, Math.ceil(renderW / 4));
    const volH = Math.max(2, Math.ceil(renderH / 4));
    const bloomW = Math.max(2, Math.ceil(displayW / 4));
    const bloomH = Math.max(2, Math.ceil(displayH / 4));

    this.displayW = displayW;
    this.displayH = displayH;
    this.fullW = renderW;
    this.fullH = renderH;
    this.autoHalf = autoHalf;
    this.allocTraceW = allocW;
    this.allocTraceH = allocH;
    this.traceW = allocW;
    this.traceH = allocH;
    this.volW = volW;
    this.volH = volH;
    this.bloomW = bloomW;
    this.bloomH = bloomH;
    this.scaleDiv = allocDiv;
    this.prevScaleDiv = allocDiv;
    this.lastStaticFullResMs = 0;
    this.staticFullResFrames = 0;

    // Destroy old resolution-dependent resources
    this.candResBuf?.destroy();
    this.resBufPair?.[0].destroy();
    this.resBufPair?.[1].destroy();
    this.worldPos32Pair?.[0].destroy(); this.worldPos32Pair?.[1].destroy();
    this.geomNormPair?.[0].destroy(); this.geomNormPair?.[1].destroy();
    this.prevPosPredTex?.destroy();
    this.velocityTex?.destroy();
    this.ticketBuffer?.destroy(); this.ticketBuffer = null;
    this.traceJobs?.destroy();
    this.rawDirectTex?.destroy();
    this.rawDirectGlassTex?.destroy();
    this.rawEmiNeeTex?.destroy();
    this.rawIndirectTex?.destroy();
    this.rawSpecTex?.destroy();
    this.rawSpecGlassTex?.destroy();
    this.tempDirPair?.[0].destroy(); this.tempDirPair?.[1].destroy();
    this.tempIndPair?.[0].destroy(); this.tempIndPair?.[1].destroy();
    this.tempSpecPair?.[0].destroy(); this.tempSpecPair?.[1].destroy();
    this.momentsPair?.[0].destroy(); this.momentsPair?.[1].destroy();
    this.atrousDirPair?.[0].destroy(); this.atrousDirPair?.[1].destroy();
    this.atrousIndPair?.[0].destroy(); this.atrousIndPair?.[1].destroy();
    this.atrousSpecPair?.[0].destroy(); this.atrousSpecPair?.[1].destroy();
    this.volFogPair?.[0].destroy(); this.volFogPair?.[1].destroy();
    this.taaHistPair?.[0].destroy(); this.taaHistPair?.[1].destroy();
    this.renderHdrTex?.destroy();
    this.renderSssOutTex?.destroy();
    this.reactiveTex?.destroy();
    this.sssTempTex?.destroy();
    this.dofSrcTex?.destroy();
    this.bloomTightTex?.destroy();
    this.bloomTempTex?.destroy();
    this.bloomWideTex?.destroy();
    this.finalLinearTex?.destroy();
    this.finalRawGiTex?.destroy();

    const resByteSize = allocW * allocH * RESERVOIR_BYTES;
    const mkRes = (label: string) =>
      this.device.createBuffer({ label, size: resByteSize, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.candResBuf = mkRes('RestirCandRes');
    this.resBufPair = [mkRes('RestirResA'), mkRes('RestirResB')];

    const rw = GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST;
    const mk = (label: string, w: number, h: number, format: GPUTextureFormat = 'rgba16float') =>
      this.device.createTexture({ label, size: [w, h, 1], format, usage: rw });

    this.worldPos32Pair = [
      mk('HybridWorldPos32A', renderW, renderH, 'rgba32float'),
      mk('HybridWorldPos32B', renderW, renderH, 'rgba32float'),
    ];
    this.geomNormPair = [
      mk('HybridGeomNormA', renderW, renderH, 'rgba16float'),
      mk('HybridGeomNormB', renderW, renderH, 'rgba16float'),
    ];
    this.gbufPing = 0;
    this.prevPosPredTex = mk('HybridPrevPosPred32', renderW, renderH, 'rgba32float');
    this.velocityTex = mk('HybridVelocityNdc', renderW, renderH, 'rgba16float');

    // The full-rate kernel shares the binding layout, but needs no queue.
    this.traceJobs = mk('TraceJobsPlaceholder', 1, 1, 'rg32uint');
    this.rawDirectTex = mk('HybridRawDirect', allocW, allocH);
    this.rawDirectGlassTex = mk('HybridRawDirectGlass', allocW, allocH);
    this.rawEmiNeeTex = mk('HybridRawEmiNee', allocW, allocH);
    this.rawIndirectTex = mk('HybridRawIndirect', allocW, allocH);
    this.rawSpecTex = mk('HybridRawSpec', allocW, allocH);
    this.rawSpecGlassTex = mk('HybridRawSpecGlass', allocW, allocH);

    this.tempDirPair = [mk('SvgfTempDirA', allocW, allocH), mk('SvgfTempDirB', allocW, allocH)];
    this.tempIndPair = [mk('SvgfTempIndA', allocW, allocH), mk('SvgfTempIndB', allocW, allocH)];
    this.tempSpecPair = [mk('SvgfTempSpecA', allocW, allocH), mk('SvgfTempSpecB', allocW, allocH)];
    this.momentsPair = [mk('SvgfMomentsA', allocW, allocH), mk('SvgfMomentsB', allocW, allocH)];

    this.atrousDirPair = [mk('SvgfAtrousDirA', allocW, allocH), mk('SvgfAtrousDirB', allocW, allocH)];
    this.atrousIndPair = [mk('SvgfAtrousIndA', allocW, allocH), mk('SvgfAtrousIndB', allocW, allocH)];
    this.atrousSpecPair = [mk('SvgfAtrousSpecA', allocW, allocH), mk('SvgfAtrousSpecB', allocW, allocH)];
    this.volFogPair = [mk('HybridVolFogA', volW, volH), mk('HybridVolFogB', volW, volH)];

    this.taaHistPair = [mk('HybridTaaHistA', renderW, renderH), mk('HybridTaaHistB', renderW, renderH)];
    this.renderHdrTex = mk('HybridRenderHdr', renderW, renderH, 'rgba16float');
    this.renderSssOutTex = mk('HybridRenderSssOut', renderW, renderH, 'rgba16float');
    this.reactiveTex = mk('HybridReactiveMask', renderW, renderH, 'rgba8unorm');
    const rwRt = rw | GPUTextureUsage.RENDER_ATTACHMENT;
    this.sssTempTex = mk('HybridSssTemp', renderW, renderH);
    this.dofSrcTex = this.device.createTexture({ label: 'HybridDofSrc', size: [displayW, displayH, 1], format: 'rgba16float', usage: rwRt });
    this.bloomTightTex = mk('HybridBloomTight', bloomW, bloomH);
    this.bloomTempTex = mk('HybridBloomTemp', bloomW, bloomH);
    this.bloomWideTex = mk('HybridBloomWide', bloomW, bloomH);
    this.finalLinearTex = this.device.createTexture({ label: 'HybridFinalLinear', size: [displayW, displayH, 1], format: 'rgba16float', usage: rwRt });
    this.finalRawGiTex = mk('HybridFinalRawGi', renderW, renderH);

    this.finalLinearThreeTex = new THREE.ExternalTexture(this.finalLinearTex);
    this.finalLinearThreeTex.minFilter = THREE.LinearFilter;
    this.finalLinearThreeTex.magFilter = THREE.LinearFilter;
    this.finalLinearThreeTex.needsUpdate = true;

    this.finalRawGiThreeTex = new THREE.ExternalTexture(this.finalRawGiTex);
    this.finalRawGiThreeTex.minFilter = THREE.LinearFilter;
    this.finalRawGiThreeTex.magFilter = THREE.LinearFilter;
    this.finalRawGiThreeTex.needsUpdate = true;

    this.invalidateBindGroups();
    this.resetHistory();
  }

  public executeFrame(
    emissiveGPU: GPUTexture,
    depthGPU: GPUTexture,
    worldNormGPU: GPUTexture,
    albedoMetGPU: GPUTexture,
    matExtraGPU: GPUTexture,
    camera: THREE.PerspectiveCamera,
    unjitteredProj: THREE.Matrix4,
    jitteredProj: THREE.Matrix4,
    lights: SceneLightDescriptor[],
    skyColor: THREE.Color,
    skyIntensity: number,
    bgColor: THREE.Color,
    settings: HybridPtSettings,
    writeRawGi = false,
    displayWidth?: number,
    displayHeight?: number,
    trackEnvironmentReflections = false
  ): void {
    if (
      !this.pipelinesReady ||
      !this.bvhNodesBuf || !this.triGeomBuf || !this.triShadeBuf || !this.emissiveBuf ||
      !this.gaussianBufPair || !this.hashMetaBuf || !this.hashIndicesBuf || !this.hashData ||
      !this.causticAccumBuf || !this.causticSmoothBuf || !this.albedoAtlasTex ||
      !this.surfaceAtlasTex || !this.surfaceMaterialsBuf ||
      this.l0Count === 0
    ) {
      return;
    }

    const dispW = Math.max(2, Math.floor(displayWidth ?? depthGPU.width));
    const dispH = Math.max(2, Math.floor(displayHeight ?? depthGPU.height));
    this.ensureTargets(depthGPU.width, depthGPU.height, dispW, dispH);
    if (
      !this.candResBuf || !this.resBufPair ||
      !this.worldPos32Pair || !this.geomNormPair || !this.prevPosPredTex || !this.velocityTex ||
      !this.rawDirectTex || !this.rawDirectGlassTex || !this.rawEmiNeeTex || !this.rawIndirectTex || !this.rawSpecTex || !this.rawSpecGlassTex ||
      !this.tempDirPair || !this.tempIndPair || !this.tempSpecPair || !this.momentsPair ||
      !this.atrousDirPair || !this.atrousIndPair || !this.atrousSpecPair || !this.volFogPair ||
      !this.taaHistPair || !this.renderHdrTex || !this.renderSssOutTex || !this.reactiveTex ||
      !this.sssTempTex || !this.dofSrcTex || !this.finalLinearTex || !this.finalRawGiTex
    ) {
      return;
    }

    // 1. Upload dynamic lights (zero per-frame heap allocation)
    const lightData = this.scratchLightData;
    lightData.fill(0);
    const numLights = Math.min(8, lights.length);
    const tmpPos = this.scratchTmpPos;
    const axes = this.rectData;
    axes.fill(0);
    for (let i = 0; i < numLights; i++) {
      const ld = lights[i];
      ld.light.getWorldPosition(tmpPos);
      const o = i * 8;
      if (ld.kind === 'directional') {
        const target = (ld.light as THREE.DirectionalLight).target;
        if (target) tmpPos.sub(target.getWorldPosition(this.lightAxisU));
        tmpPos.normalize();
        lightData[o + 0] = tmpPos.x; lightData[o + 1] = tmpPos.y; lightData[o + 2] = tmpPos.z; lightData[o + 3] = 1.0;
        lightData[o + 4] = ld.light.color.r * ld.light.intensity;
        lightData[o + 5] = ld.light.color.g * ld.light.intensity;
        lightData[o + 6] = ld.light.color.b * ld.light.intensity;
        lightData[o + 7] = Math.max(0, ld.shadowRadius ?? 0);
      } else if (ld.kind === 'rect') {
        const rl = ld.light as THREE.RectAreaLight;
        const u = this.lightAxisU.setFromMatrixColumn(rl.matrixWorld, 0).normalize().multiplyScalar(rl.width * 0.5);
        const v = this.lightAxisV.setFromMatrixColumn(rl.matrixWorld, 1).normalize().multiplyScalar(rl.height * 0.5);
        const area = Math.max(1e-7, rl.width * rl.height);
        u.toArray(axes, o); v.toArray(axes, o + 4);
        axes[o + 3] = 1 / area;
        tmpPos.toArray(lightData, o);
        lightData[o + 3] = -1;
        const flux = area * rl.intensity;
        lightData[o + 4] = rl.color.r * flux;
        lightData[o + 5] = rl.color.g * flux;
        lightData[o + 6] = rl.color.b * flux;
      } else {
        lightData[o + 0] = tmpPos.x; lightData[o + 1] = tmpPos.y; lightData[o + 2] = tmpPos.z; lightData[o + 3] = 0.0;
        lightData[o + 4] = ld.light.color.r * ld.light.intensity;
        lightData[o + 5] = ld.light.color.g * ld.light.intensity;
        lightData[o + 6] = ld.light.color.b * ld.light.intensity;
        lightData[o + 7] = Math.max(0, ld.shadowRadius ?? 0);
      }
    }
    this.device.queue.writeBuffer(this.lightsBuf, 0, lightData);

    // V20 Zero-Config Automatic Smooth-vs-Step Light-Motion Classifier:
    // Automatically distinguishes gentle continuous light/HDRI glides (e.g. scroll sun-arcs, time-of-day)
    // from sudden discrete light switches without any manual SDK boilerplate!
    const curHdriExpForDetect = Math.max(0.004, settings.hdriExposure);
    const filterEnv = trackEnvironmentReflections && this.hasHdriEnv;
    if (filterEnv && this.frameIndex > 0 && this.prevMultiBounce !== settings.multiBounce) this.notifyLightChanged();
    this.prevMultiBounce = settings.multiBounce;
    if (this.prevLightCount >= 0) {
      if (numLights !== this.prevLightCount) {
        this.lightChangedFrames = Math.max(this.lightChangedFrames, 10);
      } else {
        let maxRelDelta = Math.abs(curHdriExpForDetect - this.prevHdriExp) / Math.max(0.05, this.prevHdriExp);
        for (let i = 0; i < numLights * 8; i++) {
          const d = Math.abs(lightData[i] - this.prevLightData[i]);
          const ref = Math.max(0.5, Math.abs(this.prevLightData[i]));
          const rel = Math.max(d / ref, Math.abs(axes[i] - this.prevRectData[i]));
          if (rel > maxRelDelta) maxRelDelta = rel;
        }
        if (maxRelDelta > 0.38) {
          this.lightChangedFrames = Math.max(this.lightChangedFrames, 10);
        } else if (maxRelDelta > 1e-4) {
          this.lightGlideFrames = Math.max(this.lightGlideFrames, 3);
        }
      }
    }
    this.prevRectData.set(axes);
    this.prevLightData.set(lightData);
    this.prevLightCount = numLights;
    this.prevHdriExp = curHdriExpForDetect;

    const tableMask = HASH_TABLE_SIZE - 1;
    const cellSize = this.hashData.cellSize;
    const planeSigma = Math.max(0.022, this.sceneDiag * 0.0045);
    // 0 = static converged, 1 = discrete light step snap, 2 = smooth continuous light/object glide (zero flicker!)
    // A newly uploaded scene has no old lighting to flush. In particular,
    // setting the initial HDRI must not discard the first 12 frames of history.
    if (this.frameIndex === 0) {
      this.lightChangedFrames = 0;
      this.lightGlideFrames = 0;
    }
    const lightChanged = this.lightChangedFrames > 0 ? 1 : (this.lightGlideFrames > 0 ? 2 : 0);
    if (this.lightChangedFrames > 0) this.lightChangedFrames--;
    if (this.lightGlideFrames > 0) this.lightGlideFrames--;

    const curViewProj = new THREE.Matrix4().multiplyMatrices(unjitteredProj, camera.matrixWorldInverse);
    const invCurViewProj = curViewProj.clone().invert();
    const invJitteredViewProj = new THREE.Matrix4().multiplyMatrices(jitteredProj, camera.matrixWorldInverse).invert();
    const camPos = camera.getWorldPosition(tmpPos);
    const camFwd = camera.getWorldDirection(this.scratchTmpFwd).normalize();
    if (!this.hasPrevViewProj) {
      this.prevViewProj.copy(curViewProj);
      this.prevCamPos.copy(camPos);
    }
    const curM = curViewProj.elements;
    const invCurM = invCurViewProj.elements;
    const prevM = this.prevViewProj.elements;
    const invJitM = invJitteredViewProj.elements;

    // Smooth Zero-Pulse Camera Motion Detection:
    // Threshold 4e-4 ignores invisible OrbitControls damping tails (preventing a delayed lock-in pulse 0.8s after release!)
    let maxMatDiff = 0;
    if (this.hasPrevViewProj) {
      for (let i = 0; i < 16; i++) {
        const d = Math.abs(curM[i] - prevM[i]);
        if (d > maxMatDiff) maxMatDiff = d;
      }
    }
    const cameraMoved = maxMatDiff > 4e-4;
    if (cameraMoved) {
      this.motionCooldownFrames = 3;
    } else if (this.motionCooldownFrames > 0) {
      this.motionCooldownFrames--;
    }
    this.jitterBlend = 1.0;

    // Track EMA of static Full-Res GPU GI time (scaleDiv === 1)
    if (this.motionCooldownFrames === 0 && !cameraMoved && this.prevScaleDiv === 1) {
      this.staticFullResFrames++;
      const gpuMs = this.profiler.getTotalMs();
      if (gpuMs > 0) {
        if (this.lastStaticFullResMs <= 0 && this.staticFullResFrames >= 4) {
          this.lastStaticFullResMs = gpuMs;
        } else if (
          this.lastStaticFullResMs > 0 &&
          (this.staticFullResFrames >= 6 || (this.staticFullResFrames >= 4 && gpuMs > this.lastStaticFullResMs))
        ) {
          this.lastStaticFullResMs = this.lastStaticFullResMs * 0.75 + gpuMs * 0.25;
        }
      }
    } else {
      this.staticFullResFrames = 0;
    }

    // Zero-Pulse Dynamic Orbit Scaling: ONLY drop to half-res if static full-res genuinely exceeds 18ms (<55 FPS),
    // so 60-120 FPS interactive scenes NEVER flip resolution or nuke temporal history when you let go of the mouse!
    let div: number;
    if (settings.halfResTrace) {
      div = 2;
    } else if (settings.dynamicMotionScale && this.motionCooldownFrames > 0 && this.lastStaticFullResMs > 18.0) {
      div = 2;
    } else {
      div = this.autoHalf ? 2 : 1;
    }

    this.scaleDiv = div;
    this.traceW = Math.min(this.allocTraceW, Math.max(2, Math.ceil(this.fullW / div)));
    this.traceH = Math.min(this.allocTraceH, Math.max(2, Math.ceil(this.fullH / div)));

    // Reset ONLY trace-resolution history when switching scaleDiv; keep full-res taaHistPair intact for zero flicker!
    const traceHistoryReset = this.forceResetHistory || div !== this.prevScaleDiv ? 1 : 0;
    this.prevScaleDiv = div;

    let geometryMoved = false;
    // 2. Upload uniforms for all V5 + V20 + V52 stages (pre-allocated zero-GC scratch buffers)
    {
      const ab = this.scratchReconstructAb;
      const dynOut = new Float32Array(ab, 304, (MAX_TLAS_INSTANCES - 1) * DYN_MOTION_FLOATS);
      const numMovingDyn = this.hasPrevViewProj ? packDynamicMotionUniforms(this.bvhData, dynOut) : 0;
      geometryMoved = numMovingDyn > 0;
      new Uint32Array(ab, 0, 4).set([this.fullW, this.fullH, numMovingDyn, this.hasPrevViewProj ? 1 : 0]);
      new Float32Array(ab, 16, 16).set(invJitM);
      new Float32Array(ab, 80, 16).set(curM);
      new Float32Array(ab, 144, 16).set(prevM);
      new Float32Array(ab, 208, 16).set(invCurM);
      new Float32Array(ab, 272, 4).set([camPos.x, camPos.y, camPos.z, 0]);
      new Float32Array(ab, 288, 4).set([this.prevCamPos.x, this.prevCamPos.y, this.prevCamPos.z, 0]);
      this.device.queue.writeBuffer(this.reconstructUniformBuf, 0, ab);
    }

    const hdriFlag = this.hasHdriEnv ? 1.0 : 0.0;
    // A window reflected in a glossy surface moves independently of the
    // surface. Use the unjittered change in view to shorten specular history
    // during the orbit. Keep spatial filtering independent of camera speed.
    const trackReflections = filterEnv &&
      !traceHistoryReset && !lightChanged && !geometryMoved;
    const viewMotion = trackReflections ? Math.min(1, maxMatDiff * this.fullH * 0.45) : 0;
    this.reflectionMotion = trackReflections ? Math.max(viewMotion, this.reflectionMotion * 0.82) : 0;
    if (this.reflectionMotion < 0.004) this.reflectionMotion = 0;
    // Keep both temporal stages responsive through the last subpixel motion,
    // then ease back to the full static sample count for quiet highlights.
    const recentOrbit = Math.min(1, this.reflectionMotion * 16);
    const hdriExp = Math.max(0.004, settings.hdriExposure);

    // V21 GPU Ray-Shadowed, GI-Lit & World-Illuminating Volumetric Particle parameters (0.00 ms when mode === 'off'!)
    const pModeStr = settings.particleMode ?? 'off';
    const particleModeId = pModeStr === 'sunbeam-dust' ? 1 : pModeStr === 'embers' ? 2 : pModeStr === 'mist' ? 3 : 0;
    const particleCount = particleModeId > 0 ? Math.max(0, Math.min(MAX_GPU_PARTICLES, Math.round(settings.particleCount ?? 2048))) : 0;
    const particlesActive = particleModeId > 0 && particleCount > 0;
    // The display and G-buffer stay at the same resolution. Only mature
    // stable pixels enter the lower-rate queues. Clear all reuse on cuts,
    // moving occluders, light changes, resizes and trace scale transitions.
    const complex = this.instanceCount >= 5 || (this.bvhData?.triCount ?? 0) >= 120000;
    const adaptive = settings.sampling === 'adaptive' ||
      (settings.sampling !== 'full' && complex && (div === 1 || (this.autoHalf && !settings.halfResTrace)));
    if (adaptive && this.traceJobs?.width === 1) {
      // Allocate once during warmup. Keep the queue through transient changes
      // in motion scale so we never reallocate it mid-orbit.
      this.traceJobs.destroy();
      this.traceJobs = this.device.createTexture({
        label: 'TraceJobs',
        size: [Math.ceil(this.allocTraceW / 32) * 32, Math.ceil(this.allocTraceH / 8) * 8],
        format: 'rg32uint',
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
      });
      this.invalidateBindGroups();
    }
    const invalid = !adaptive || traceHistoryReset !== 0 || lightChanged !== 0 || geometryMoved || particlesActive;
    this.lightingAge = invalid ? 0 : Math.min(28, this.lightingAge + 1);
    this.settledFrames = invalid || maxMatDiff > 1e-6 ? 0 : Math.min(40, this.settledFrames + 1);
    const refreshRate = this.lightingAge < 28 ? 0 : this.settledFrames >= 40 ? 3 : 2;
    this.refreshStride = refreshRate === 0 ? 1 : refreshRate === 2 ? 7 : 11;

    // The diffuse surfel field is view independent. Once it has enough
    // samples, resampling unchanged lighting makes large reflections drift.
    // Count completed updates. View-dependent shading still runs every frame.
    const stableWorld = filterEnv && !lightChanged && !geometryMoved && !particlesActive;
    if (!stableWorld || this.frameIndex === 0) this.stableSurfelPasses = 0;

    const numParticleLights = particlesActive && particleModeId === 2 ? Math.min(16, particleCount) : 0;

    if (particlesActive) {
      const nowMs = performance.now();
      const dtSec = this.lastParticleNowMs > 0 ? Math.min(0.05, Math.max(0.001, (nowMs - this.lastParticleNowMs) * 0.001)) : 0.016;
      this.lastParticleNowMs = nowMs;
      this.particleTimeSec += dtSec;

      let bMinX: number, bMinY: number, bMinZ: number;
      let bMaxX: number, bMaxY: number, bMaxZ: number;
      if (settings.particleBoundsMin && settings.particleBoundsMax) {
        [bMinX, bMinY, bMinZ] = settings.particleBoundsMin;
        [bMaxX, bMaxY, bMaxZ] = settings.particleBoundsMax;
      } else {
        const cx = 0.5 * (this.sceneBoundsMin.x + this.sceneBoundsMax.x);
        const cy = 0.5 * (this.sceneBoundsMin.y + this.sceneBoundsMax.y);
        const cz = 0.5 * (this.sceneBoundsMin.z + this.sceneBoundsMax.z);
        const hx = Math.min(3.2, Math.max(0.38, 0.5 * (this.sceneBoundsMax.x - this.sceneBoundsMin.x)));
        const hy = Math.min(2.6, Math.max(0.35, 0.5 * (this.sceneBoundsMax.y - this.sceneBoundsMin.y)));
        const hz = Math.min(3.2, Math.max(0.38, 0.5 * (this.sceneBoundsMax.z - this.sceneBoundsMin.z)));
        bMinX = cx - hx; bMaxX = cx + hx;
        bMinY = Math.max(this.sceneBoundsMin.y + 0.02, cy - hy); bMaxY = Math.min(this.sceneBoundsMax.y, cy + hy);
        bMinZ = cz - hz; bMaxZ = cz + hz;
      }

      const simAb = this.scratchParticleSimAb;
      new Uint32Array(simAb, 0, 8).set([
        particleCount, particleModeId, this.frameIndex, this.particleResetFlag ? 1 : 0,
        numLights, tableMask, this.instanceCount, this.hasHdriEnv ? 1 : 0,
      ]);
      const pIntensity = Math.max(0.05, settings.particleIntensity ?? 1.0);
      const pSize = Math.max(0.25, settings.particleSize ?? 1.0);
      const focusD = Math.max(0.15, settings.dofFocusDist ?? Math.max(0.6, camPos.length()));
      new Float32Array(simAb, 32, 20).set([
        dtSec, this.particleTimeSec, pIntensity, pSize,
        camPos.x, camPos.y, camPos.z, cellSize,
        bMinX, bMinY, bMinZ, hdriExp,
        bMaxX, bMaxY, bMaxZ, skyIntensity,
        skyColor.r, skyColor.g, skyColor.b, focusD,
      ]);
      new Float32Array(simAb, 112, 64).set(lightData);
      new Float32Array(simAb, 368, MAX_TLAS_INSTANCES * TLAS_INSTANCE_FLOATS).set(this.instanceUniformData);
      this.device.queue.writeBuffer(this.particleSimUniformBuf, 0, simAb);

      const renAb = this.scratchParticleRenderAb;
      const cm = camera.matrixWorld.elements;
      const rLen = Math.hypot(cm[0], cm[1], cm[2]) || 1;
      const uLen = Math.hypot(cm[4], cm[5], cm[6]) || 1;
      const bokehStrength = particleModeId === 1 ? 3.2 : particleModeId === 2 ? 2.4 : 0.0;
      new Float32Array(renAb, 0, 16).set(curM);
      new Float32Array(renAb, 64, 16).set([
        camPos.x, camPos.y, camPos.z, focusD,
        cm[0] / rLen, cm[1] / rLen, cm[2] / rLen, bokehStrength,
        cm[4] / uLen, cm[5] / uLen, cm[6] / uLen, this.displayW / Math.max(1, this.displayH),
        this.displayW, this.displayH, particleModeId, particleModeId === 2 ? 1.0 : 0.0,
      ]);
      this.device.queue.writeBuffer(this.particleRenderUniformBuf, 0, renAb);
      this.particleResetFlag = false;
    }

    {
      const ab = this.scratchSurfelAb;
      new Uint32Array(ab, 0, 8).set([
        this.l0Count, numLights, tableMask, this.frameIndex,
        this.emissiveCount, lightChanged, this.frameIndex < 2 ? 1 : 0, numParticleLights,
      ]);
      new Float32Array(ab, 32, 8).set([
        cellSize, settings.multiBounce, skyIntensity, hdriFlag,
        skyColor.r, skyColor.g, skyColor.b, hdriExp,
      ]);
      new Float32Array(ab, 64, 64).set(lightData);
      new Uint32Array(ab, 320, 4).set([
        this.instanceCount, geometryMoved ? 1 : 0, adaptive ? 1 : 0, this.stableSurfelPasses,
      ]);
      new Float32Array(ab, 336, MAX_TLAS_INSTANCES * TLAS_INSTANCE_FLOATS).set(this.instanceUniformData);
      new Float32Array(ab, 2896, 64).set(axes);
      this.device.queue.writeBuffer(this.surfelUniformBuf, 0, ab);
    }

    const effectiveCausticPhotons = settings.enableCaustics
      ? Math.max(0, Math.min(CAUSTIC_PHOTON_COUNT, settings.causticPhotons | 0))
      : 0;
    const causticsActive =
      this.hasTransmissive !== 0 &&
      effectiveCausticPhotons > 0 &&
      numLights > 0 &&
      this.transRadius > 0.075 &&
      (this.transRadius > 0.24 || this.sceneDiag < 4.5);
    if (causticsActive) {
      const ab = this.scratchCausticAb;
      new Uint32Array(ab, 0, 8).set([
        effectiveCausticPhotons, numLights, tableMask, this.frameIndex,
        this.l0Count, lightChanged, this.frameIndex < 2 ? 1 : 0, this.instanceCount,
      ]);
      new Float32Array(ab, 32, 8).set([
        this.transCenter.x, this.transCenter.y, this.transCenter.z, this.transRadius,
        cellSize, 2.35, 0, 0,
      ]);
      new Float32Array(ab, 64, 64).set(lightData);
      new Float32Array(ab, 320, MAX_TLAS_INSTANCES * TLAS_INSTANCE_FLOATS).set(this.instanceUniformData);
      this.device.queue.writeBuffer(this.causticUniformBuf, 0, ab);
    }

    // The G-buffer covers +/-0.5 render pixels per jitter cycle. At half
    // trace resolution sample the other half of each axis too, by stepping
    // one pixel opposite the jitter on half the frames (R2 sequence).
    // Bits 24..25 and 26..27 encode x and y as 0 = stay, 1 = +1, 2 = -1.
    const lensJitter = (settings.lensRadius ?? 0) > 0 &&
      this.activeUpscaleMode !== 'off' && this.activeUpscaleMode !== 'legacy-taa' &&
      this.isTemporalUpscalerReady() ? this.temporalUpscaler!.jitter : null;
    let glassSample = 0;
    if (lensJitter && div === 2) {
      const dx = (this.frameIndex * 0.754877666) % 1 < 0.5 ? (lensJitter.x < 0 ? 1 : 2) : 0;
      const dy = (this.frameIndex * 0.569840291) % 1 < 0.5 ? (lensJitter.y < 0 ? 1 : 2) : 0;
      glassSample = (dx << 24) | (dy << 26);
    }
    const traceFlags = glassSample |
      (refreshRate << 16) | (this.settledFrames >= 20 ? 0x40000 : 0) | (this.refreshStride << 19) |
      (this.hasTransmissive ? 1 : 0) |
      ((settings.hdriCandMode & 3) << 1) |
      (settings.allowSecondMetalBounce ? 8 : 0) |
      (settings.enableGlassDoubling ? 16 : 0) |
      (filterEnv ? 64 : 0) | // Guide glossy reflections toward the HDR environment.
      (lightChanged !== 0 || this.frameIndex < 4 ? 32 : 0) |
      (Math.round(Math.min(21, Math.max(4, settings.maxPathBounces ?? 6))) << 8);

    {
      const ab = this.scratchTraceAb;
      new Uint32Array(ab, 0, 12).set([
        this.traceW, this.traceH, this.fullW, this.fullH,
        numLights, tableMask, this.frameIndex, this.scaleDiv,
        this.emissiveCount, this.atlasTexCount, traceFlags, this.instanceCount,
      ]);
      new Float32Array(ab, 48, 16).set([
        camPos.x, camPos.y, camPos.z, cellSize,
        settings.giGain, settings.specGain, skyIntensity, hdriFlag,
        skyColor.r, skyColor.g, skyColor.b, hdriExp,
        this.transCenter.x, this.transCenter.y, this.transCenter.z, this.transRadius,
      ]);
      new Float32Array(ab, 112, 64).set(lightData);
      new Float32Array(ab, 368, MAX_ATLAS_TEXTURES * 4).set(this.atlasRects);
      new Float32Array(ab, 1392, MAX_TLAS_INSTANCES * TLAS_INSTANCE_FLOATS).set(this.instanceUniformData);
      const hasCdf = this.hasHdriEnv && this.hdriGpu.totalLuminance > 1e-5 ? 1.0 : 0.0;
      new Float32Array(ab, 3952, 4).set([
        this.hdriGpu.cdfWidth,
        this.hdriGpu.cdfHeight,
        Math.max(this.hdriGpu.totalLuminance, 1e-5),
        hasCdf,
      ]);
      const ap = this.interiorAperture;
      if (ap) {
        new Float32Array(ab, 3968, 12).set([
          ap.roomMin[0], ap.roomMin[1], ap.roomMin[2], 1.0,
          ap.roomMax[0], ap.roomMax[1], ap.roomMax[2], ap.planeX,
          ap.boundsYZ[0], ap.boundsYZ[1], ap.boundsYZ[2], ap.boundsYZ[3],
        ]);
      } else {
        new Float32Array(ab, 3968, 12).fill(0);
      }
      new Float32Array(ab, 4016, 64).set(axes);
      this.device.queue.writeBuffer(this.traceUniformBuf, 0, ab);
    }

    {
      const ab = this.scratchRestirAb;
      new Uint32Array(ab, 0, 8).set([
        this.traceW, this.traceH, this.fullW, this.fullH,
        this.scaleDiv, traceHistoryReset, lightChanged, this.frameIndex,
      ]);
      const f = new Float32Array(ab, 32, 36);
      f[0] = planeSigma;
      f[1] = settings.giGain;
      f[2] = this.scaleDiv === 1 ? 8.5 : 6.0;
      f[3] = 24.0;
      for (let k = 0; k < 16; k++) f[4 + k] = curM[k];
      for (let k = 0; k < 16; k++) f[20 + k] = prevM[k];
      new Uint32Array(ab, 176, 4).set([this.instanceCount, settings.restirSpatialMode & 1, this.interiorAperture ? 1 : 0, 0]);
      new Float32Array(ab, 192, MAX_TLAS_INSTANCES * TLAS_INSTANCE_FLOATS).set(this.instanceUniformData);
      this.device.queue.writeBuffer(this.restirUniformBuf, 0, ab);
    }

    {
      const ab = this.scratchTemporalAb;
      // Only try to seed newly exposed surfaces during adaptive camera motion.
      const recover = adaptive && cameraMoved && !invalid;
      new Uint32Array(ab, 0, 8).set([
        this.traceW, this.traceH, this.fullW, this.fullH,
        this.scaleDiv, traceHistoryReset, lightChanged, recover ? this.frameIndex : 0,
      ]);
      const f = new Float32Array(ab, 32, 44);
      // v1.1 Ultra-stable 64-frame static diffuse convergence (kills enclosed-room wall GI swimming while instant-tracking motion!)
      f[0] = Math.max(0.014, settings.temporalAlpha * 0.11);
      f[1] = Math.max(0.025, settings.temporalAlpha * 0.18);
      f[2] = planeSigma;
      f[3] = 64.0;
      for (let k = 0; k < 16; k++) f[4 + k] = curM[k];
      for (let k = 0; k < 16; k++) f[20 + k] = prevM[k];
      // V17 NVIDIA NRD Virtual Hit-Point Specular Reprojection: cameraPos.xyz + numLights at offset 176..191
      f[36] = camPos.x;
      f[37] = camPos.y;
      f[38] = camPos.z;
      f[39] = numLights;
      f[40] = viewMotion;
      f[41] = this.reflectionMotion;
      f[42] = filterEnv ? 1 : 0;
      f[43] = recentOrbit;
      this.device.queue.writeBuffer(this.temporalUniformBuf, 0, ab);
    }

    // A third filter pass on the small GI buffer reduces noise on large
    // interior surfaces while the primary materials stay at raster resolution.
    const interiorHalfRes = this.interiorAperture !== null && this.scaleDiv > 1;
    const atrousCount = settings.atrousPasses === 2 && !interiorHalfRes ? 2 : 3;
    // Exact hole-free wavelet steps: 2-pass [1,3] tiles [-4..+4] with zero grid ringing (step 4 after 1 skipped +-2!),
    // 3-pass [1,2,5] tiles [-8..+8] hole-free (5 <= 7) for velvet-smooth shadowed interior plaster!
    const stepSizes = atrousCount === 2 ? [1, 3] : [1, 2, 5];
    const phiIndirect = 3.1 * settings.denoiseStrength;
    // Gently broaden shadow-edge wavelet during smooth light glide so moving soft penumbras are velvet-smooth on Frame 1!
    const phiDirect = (lightChanged === 2 ? 2.25 : 1.45) * settings.denoiseStrength;
    for (let p = 0; p < atrousCount; p++) {
      const ab = this.scratchAtrousAb;
      new Uint32Array(ab, 0, 8).set([
        this.traceW, this.traceH, this.fullW, this.fullH,
        stepSizes[p], this.scaleDiv, p, 0,
      ]);
      new Float32Array(ab, 32, 4).set([phiIndirect, planeSigma, filterEnv ? 1 : 0, phiDirect]);
      this.device.queue.writeBuffer(this.atrousUniformBufs[p], 0, ab);
    }

    const godRaysActive = settings.enableGodRays && numLights > 0;
    if (!godRaysActive || maxMatDiff > 1e-6 || lightChanged !== 0 || this.forceResetHistory) {
      this.stableFogFrames = 0;
    }
    // Still camera, unchanged geometry and lights. Keep converging at a
    // lower cadence after the first 32 full updates. A stride of three
    // keeps all phases of the temporal sampling sequence.
    const updateFog = godRaysActive && (this.stableFogFrames < 32 || this.frameIndex % 3 === 0);
    if (godRaysActive) this.stableFogFrames++;
    if (updateFog) {
      const isGrandScene = this.sceneDiag > 12.0;
      const volDensity = isGrandScene ? 0.032 : 0.11;
      const volPhaseG = isGrandScene ? 0.66 : 0.56;
      const volMaxDist = isGrandScene ? Math.min(20.0, this.sceneDiag * 1.1) : 9.0;
      const volIntensity = isGrandScene ? 0.65 : 0.85;
      const ab = this.scratchVolAb;
      new Uint32Array(ab, 0, 8).set([
        this.volW, this.volH, this.fullW, this.fullH,
        numLights, this.frameIndex, this.instanceCount, this.forceResetHistory ? 1 : 0,
      ]);
      new Float32Array(ab, 32, 12).set([
        camPos.x, camPos.y, camPos.z, 4.0,
        volDensity, volPhaseG, volMaxDist, volIntensity,
        1.0, 0.94, 0.82, 0.0,
      ]);
      new Float32Array(ab, 80, 16).set(invCurM);
      new Float32Array(ab, 144, 16).set(curM);
      new Float32Array(ab, 208, 16).set(prevM);
      new Float32Array(ab, 272, 64).set(lightData);
      new Float32Array(ab, 528, MAX_TLAS_INSTANCES * TLAS_INSTANCE_FLOATS).set(this.instanceUniformData);
      this.device.queue.writeBuffer(this.volumetricUniformBuf, 0, ab);
    }

    const reqUpscaleMode: UpscaleMode = settings.upscaleMode ?? 'legacy-taa';
    const wantsTemporalSr =
      reqUpscaleMode === 'dlaa' ||
      reqUpscaleMode === 'tsr-quality' ||
      reqUpscaleMode === 'tsr-balanced' ||
      reqUpscaleMode === 'tsr-perf';
    const useTemporalSr =
      wantsTemporalSr &&
      this.upscalerReady &&
      Boolean(this.temporalUpscaler?.isReady) &&
      this.upscalerDispW === this.displayW &&
      this.upscalerDispH === this.displayH &&
      this.upscalerRenW === this.fullW &&
      this.upscalerRenH === this.fullH;
    const useSplitLighting = useTemporalSr || reqUpscaleMode === 'off';
    // Project the lens radius onto the focus plane at the display resolution.
    const focus = Math.max(0.05, settings.dofFocusDist ?? 1.2);
    const lensRadius = Math.max(0, settings.lensRadius ?? 0);
    const dofAperturePx = lensRadius > 0
      ? lensRadius * this.displayH * unjitteredProj.elements[5] * 0.5 / focus
      : Math.max(0, settings.dofAperture ?? 0);

    const afLensScale = Math.max(0, settings.afLensScale ?? 0);
    const gpuAfActive = afLensScale > 0.01;
    const dofActive = gpuAfActive || dofAperturePx > 0.05;
    // Keep preset lens coverage on the same jittered grid as depth and materials.
    // A nearest depth lookup after SR reintroduces moving steps at silhouettes.
    const lensBeforeSr = useTemporalSr && dofActive && lensRadius > 0;
    const lensChanged = lensBeforeSr !== this.prevLensBeforeSr ||
      (lensBeforeSr && lensRadius !== this.prevLensRadius);
    this.prevLensBeforeSr = lensBeforeSr;
    const lensW = lensBeforeSr ? this.fullW : this.displayW;
    const lensH = lensBeforeSr ? this.fullH : this.displayH;
    const lensScale = lensH / this.displayH;
    // A focus pull changes the near/far coverage even with a static camera.
    // The GPU evaluates the lens directly. Readback only gates history reuse.
    const pullingFocus = gpuAfActive && (settings.afSnapImmediate ||
      Math.abs(this.liveAfFocusZ - this.liveAfTargetZ) > 0.008 * this.liveAfFocusZ);
    const reuseBackdrop = lensBeforeSr && !lensChanged && !pullingFocus && !this.forceResetHistory &&
      !lightChanged && !geometryMoved && !particlesActive && !writeRawGi &&
      Math.abs(focus - this.prevLensFocus) < 1e-5 &&
      maxMatDiff * lensH < 3;
    this.prevLensFocus = writeRawGi ? 0 : focus;
    this.prevLensRadius = lensRadius;

    // The display history below has no motion vectors. Let TSR handle
    // movement, then allow a few jitter phases to settle after each reset.
    const stableLens = reuseBackdrop && maxMatDiff < 1e-7 && !traceHistoryReset && this.nvtReactiveBoost <= 0.02;
    this.lensSampleCount = stableLens ? Math.min(this.lensSampleCount + 1, 105) : 0;
    const lensSamples = Math.max(0, this.lensSampleCount - 9);
    const opaqueLens = lensBeforeSr && filterEnv && !this.hasTransmissive;

    // Glass parallax needs fast updates during movement, but at rest the
    // same refracted paths can accumulate like any other stable surface.
    const glassReactive = lensBeforeSr && !geometryMoved && !particlesActive
      ? Math.min(0.52, maxMatDiff * 22)
      : 0.52;

    {
      const ab = this.scratchTaaAb;
      new Uint32Array(ab, 0, 12).set([
        this.fullW, this.fullH, this.traceW, this.traceH,
        this.scaleDiv, this.forceResetHistory || lensChanged ? 1 : 0,
        lensBeforeSr ? 2 : reqUpscaleMode === 'off' ? 0 : 1, this.frameIndex,
        numLights, tableMask, causticsActive ? 1 : 0, settings.enableMicroShadows ? 1 : 0,
      ]);
      // tuning (48..63), bgColor (64..79), cameraPos (80..95), envTuning (96..111)
      // V45 Physical Optical Lens Background Bokeh Radius (rad) coupled to Auto-Focus lens!
      const usePreviousAf = gpuAfActive && !this.forceResetHistory && !settings.afSnapImmediate;
      const focDist = usePreviousAf ? Math.max(0.05, this.liveAfFocusZ) : focus;
      const effDofAp = lensRadius > 0 ? dofAperturePx * focus / focDist
        : usePreviousAf ? this.liveAfAperturePx : dofAperturePx;
      const bgBlurRad = this.hasHdriEnv
        ? (effDofAp > 0.45
            ? Math.min(0.115, Math.max(0.006, (effDofAp / Math.max(this.displayH, 600)) * 1.85))
            : (focDist < 1.2 && !gpuAfActive ? 0.018 : 0.006))
        : 0.0;
      const baseTaaAlpha = lightChanged === 1 ? 0.45 : (lightChanged === 2 ? 0.11 : 0.085);
      const legacyTaaAlpha = Math.max(baseTaaAlpha, this.nvtReactiveBoost * 0.58);
      const srGlobalReactive = Math.max(
        lightChanged === 1 ? 0.72 : (lightChanged === 2 ? 0.12 : 0.0),
        this.nvtReactiveBoost * 0.48
      );
      this.nvtReactiveBoost = this.nvtReactiveBoost > 0.02 ? this.nvtReactiveBoost * 0.72 : 0.0;
      const legacySharpAmt = settings.upscaleSharpness !== undefined ? Math.max(0, Math.min(1, settings.upscaleSharpness)) : 0.34;
      new Float32Array(ab, 48, 16).set([
        planeSigma, useSplitLighting ? srGlobalReactive : legacyTaaAlpha,
        useSplitLighting ? glassReactive : legacySharpAmt, cellSize,
        bgColor.r, bgColor.g, bgColor.b, godRaysActive ? 1.0 : 0.0,
        camPos.x, camPos.y, camPos.z, hdriFlag,
        hdriExp, this.volW, this.volH, bgBlurRad,
      ]);
      // curViewProj (112..175), prevViewProj (176..239), invCurViewProj (240..303), lights[8] (304..559), postTuning (560..575)
      new Float32Array(ab, 112, 16).set(curM);
      new Float32Array(ab, 176, 16).set(prevM);
      new Float32Array(ab, 240, 16).set(invCurM);
      new Float32Array(ab, 304, 64).set(lightData);
      new Float32Array(ab, 560, 4).set([
        settings.postMicroDetail,
        settings.postFilmGrain,
        writeRawGi ? 1.0 : 0.0,
        numParticleLights,
      ]);
      new Float32Array(ab, 576, 64).set(axes);
      new Float32Array(ab, 832, 4).set([viewMotion, this.reflectionMotion, filterEnv ? 1 : 0, 0]);
      this.device.queue.writeBuffer(this.taaUniformBuf, 0, ab);
    }

    const sssActive = this.hasSssMaterials && settings.enableSss !== false && !writeRawGi;
    if (sssActive) {
      const projScale = (0.5 * this.fullH) / Math.max(Math.tan(((camera.fov || 46) * Math.PI) / 360.0), 0.15);
      for (let axis = 0; axis < 2; axis++) {
        const ab = this.scratchSssAb;
        new Uint32Array(ab, 0, 4).set([this.fullW, this.fullH, axis, 0]);
        new Float32Array(ab, 16, 4).set([camPos.x, camPos.y, camPos.z, projScale]);
        this.device.queue.writeBuffer(this.sssUniformBufs[axis], 0, ab);
      }
    }

    const nowMsFrame = performance.now();
    const dtFrameSec = this.lastAeTimeMs > 0 ? Math.min(0.1, Math.max(0.004, (nowMsFrame - this.lastAeTimeMs) * 0.001)) : 0.016;
    this.lastAeTimeMs = nowMsFrame;

    if (gpuAfActive) {
      const ab = this.scratchAfAb;
      const resetAf = this.forceResetHistory || settings.afSnapImmediate === true ? 1 : 0;
      const staticView = maxMatDiff < 1e-7 && !geometryMoved;
      new Uint32Array(ab, 0, 4).set([this.fullW, this.fullH, resetAf, staticView ? 1 : 0]);
      new Float32Array(ab, 16, 12).set([
        camPos.x, camPos.y, camPos.z, dtFrameSec,
        camFwd.x, camFwd.y, camFwd.z, afLensScale,
        Math.max(0, settings.afManualLockZ ?? 0), Math.max(0.25, settings.dofFocusDist ?? 1.2), 4.2, 10.5,
      ]);
      this.device.queue.writeBuffer(this.afUniformBuf, 0, ab);
    }
    if (dofActive) {
      // Fade reuse as the projected view changes. Keep the response short
      // even on a subpixel pan and ignore history after larger movements.
      const backdropWeight = reuseBackdrop ? 0.9 / (1 + maxMatDiff * lensH) : 0;
      const ab = this.scratchDofAb;
      new Uint32Array(ab, 0, 4).set([lensW, lensH, this.frameIndex, gpuAfActive ? 1 : 0]);
      new Float32Array(ab, 16, 12).set([
        camPos.x, camPos.y, camPos.z, focus,
        camFwd.x, camFwd.y, camFwd.z, 1.45,
        dofAperturePx * lensScale, 24.0 * lensScale, lensRadius > 0 ? backdropWeight : 0.18, lensRadius,
      ]);
      new Float32Array(ab, 64, 4).set([lensJitter?.x ?? 0, lensJitter?.y ?? 0, lensSamples, opaqueLens ? 1 : 0]);
      this.device.queue.writeBuffer(this.dofUniformBuf, 0, ab);
    }

    // Pass 8 (V20/V46): Optical HDR Bloom + GPU Center-Weighted Auto-Exposure Adaptation (Display Res D!)
    const bloomStrength = Math.max(0.0, Math.min(0.35, settings.bloomStrength ?? 0.0));
    const bloomThreshold = Math.max(0.4, Math.min(4.0, settings.bloomThreshold ?? 1.15));
    const bloomActive = bloomStrength > 0.0005;
    const aeActive = settings.enableAutoExposure === true;
    const post8Active = bloomActive || aeActive;
    const dtAeSec = dtFrameSec;
    if (aeActive) {
      const ab = this.scratchAeAb;
      new Uint32Array(ab, 0, 4).set([this.displayW, this.displayH, this.aeResetNext ? 1 : 0, 1]);
      new Float32Array(ab, 16, 4).set([dtAeSec, 0.26, 0.62, 2.15]);
      this.device.queue.writeBuffer(this.aeUniformBuf, 0, ab);
      this.aeResetNext = false;
    }

    if (post8Active) {
      const ab = this.scratchBloomAb;
      const u32 = new Uint32Array(ab, 0, 4);
      const f32 = new Float32Array(ab, 16, 8);
      u32.set([this.displayW, this.displayH, this.bloomW, this.bloomH]);
      const cfgs: [number, number, number][] = [
        [1.0, 0.0, 0.0], // 0: extract
        [1.0, 1.0, 0.0], // 1: tight H
        [1.0, 0.0, 1.0], // 2: tight V
        [2.35, 1.0, 0.0], // 3: wide H
        [2.35, 0.0, 1.0], // 4: wide V
        [1.0, 0.0, 0.0], // 5: composite (+ AE gain!)
      ];
      for (let i = 0; i < 6; i++) {
        const [stepScale, dx, dy] = cfgs[i];
        f32.set([bloomThreshold, 0.55, bloomStrength, stepScale, dx, dy, 14.0, aeActive ? 1.0 : 0.0]);
        this.device.queue.writeBuffer(this.bloomUniformBufs[i], 0, ab);
      }
    }

    // 3. Encode all V15 compute passes with per-pass GPU timestamps + Zero-Allocation BindGroup Cache!
    if (
      this.cachedGbufRefs[0] !== emissiveGPU ||
      this.cachedGbufRefs[1] !== depthGPU ||
      this.cachedGbufRefs[2] !== worldNormGPU ||
      this.cachedGbufRefs[3] !== albedoMetGPU ||
      this.cachedGbufRefs[4] !== matExtraGPU
    ) {
      this.cachedGbufRefs[0] = emissiveGPU;
      this.cachedGbufRefs[1] = depthGPU;
      this.cachedGbufRefs[2] = worldNormGPU;
      this.cachedGbufRefs[3] = albedoMetGPU;
      this.cachedGbufRefs[4] = matExtraGPU;
      this.invalidateBindGroups();
    }

    // V15/V27 Adaptive Converged World-Space Surfel & Caustic Cadence:
    // World-space surfels stay 100% valid across camera motion; once static lighting converges (>48 frames, no particles),
    // stepping stride to 6 cuts Pass 1 BVH4 surfel ray cost by ~67% with instant 1-frame wake on ANY light change!
    if (lightChanged !== 0 || this.forceResetHistory || particlesActive) {
      this.staticLightFrames = 0;
    } else {
      this.staticLightFrames++;
    }
    const baseStride = Math.max(1, settings.surfelStride | 0);
    const surfelStride = this.staticLightFrames > 48 ? Math.max(baseStride, 6) : baseStride;
    const surfelDue = this.frameIndex < 24 || lightChanged !== 0 ||
      (filterEnv && geometryMoved) || (this.frameIndex % surfelStride) === 0;
    const runSurfelPass = surfelDue && this.stableSurfelPasses < 64;
    const runCausticPass = causticsActive && (this.frameIndex < 32 || lightChanged !== 0 || (this.frameIndex % surfelStride) === 0);
    const gIn = this.gaussianBufPair[this.surfelPing];
    const gActiveIdx = runSurfelPass ? 1 - this.surfelPing : this.surfelPing;
    const gOut = this.gaussianBufPair[gActiveIdx];
    const rRead = this.resBufPair[this.resPing];
    const rWrite = this.resBufPair[1 - this.resPing];
    const tRead = this.tempPing;
    const tWrite = 1 - this.tempPing;
    const volRead = this.volPing;
    const volWrite = 1 - this.volPing;
    const taaRead = this.taaPing;
    const taaWrite = 1 - this.taaPing;
    const gCur = this.gbufPing;
    const gPrev = 1 - this.gbufPing;
    const curWorldPosTex = this.worldPos32Pair[gCur];
    const prevWorldPosTex = this.worldPos32Pair[gPrev];
    const curGeomNormTex = this.geomNormPair[gCur];
    const prevGeomNormTex = this.geomNormPair[gPrev];

    const enc = this.device.createCommandEncoder({ label: 'HybridGaussianPTV15' });
    this.profiler.beginFrame();

    // Pass 0 (V20): Shared-Memory 10x10 Tile -> FP32 WorldPos + Precomputed GeomNorm + Per-Object Rigid Motion Predictor!
    {
      const bg = this.getBg(`p0_${gCur}`, () =>
        this.device.createBindGroup({
          layout: this.reconstructPipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.reconstructUniformBuf } },
            { binding: 1, resource: this.getView(depthGPU) },
            { binding: 2, resource: this.getView(worldNormGPU) },
            { binding: 3, resource: this.getView(curWorldPosTex) },
            { binding: 4, resource: this.getView(curGeomNormTex) },
            { binding: 5, resource: this.getView(this.prevPosPredTex!) },
            { binding: 6, resource: this.getView(this.velocityTex!) },
            { binding: 7, resource: this.getView(matExtraGPU) },
            { binding: 8, resource: this.getView(albedoMetGPU) },
          ],
        })
      );
      const pass = enc.beginComputePass({
        label: 'DepthPosGeomMotionV20',
        timestampWrites: this.profiler.timestampWritesFor('0. Depth -> Pos32/GeomN/Motion'),
      });
      pass.setPipeline(this.reconstructPipeline);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil(this.fullW / 8), Math.ceil(this.fullH / 8));
      pass.end();
    }

    // Pass 0b (V21): GPU Curl-Noise Particle Sim + 2-Level Dynamic BVH4 Shadow Rays + O(1) Surfel GI + Radiant Ember Light Injection!
    // Runs right after Pass 0 so Pass 1 (Surfel Multi-Bounce GI) & Pass 6 (Full-Res GGX Specular) get zero-latency ember lights!
    if (particlesActive) {
      const bg = this.getBg(`p0b_part_${this.surfelPing}`, () =>
        this.device.createBindGroup({
          layout: this.particleSimPipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.particleSimUniformBuf } },
            { binding: 1, resource: { buffer: this.particlesBuf } },
            { binding: 2, resource: { buffer: this.particleLightsBuf } },
            { binding: 3, resource: { buffer: this.bvhNodesBuf! } },
            { binding: 4, resource: { buffer: this.triGeomBuf! } },
            { binding: 5, resource: { buffer: gIn } },
            { binding: 6, resource: { buffer: this.hashMetaBuf! } },
            { binding: 7, resource: { buffer: this.hashIndicesBuf! } },
            { binding: 8, resource: this.getView(this.hdriGpu.texture) },
            { binding: 9, resource: this.hdriGpu.sampler },
          ],
        })
      );
      const pass = enc.beginComputePass({
        label: 'GpuParticleSimV21',
        timestampWrites: this.profiler.timestampWritesFor('0b. GPU GI Particle Sim (BVH4)'),
      });
      pass.setPipeline(this.particleSimPipeline);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil(particleCount / 64));
      pass.end();
    }

    // Pass 1: Flicker-Free Surfel Radiance Cache (8-ray multi-bounce + explicit Emissive NEE, half-rate once converged!)
    if (runSurfelPass) {
      const bg = this.getBg(`p1_${this.surfelPing}`, () =>
        this.device.createBindGroup({
          layout: this.surfelPipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.surfelUniformBuf } },
            { binding: 1, resource: { buffer: this.bvhNodesBuf! } },
            { binding: 2, resource: { buffer: this.triGeomBuf! } },
            { binding: 3, resource: { buffer: this.triShadeBuf! } },
            { binding: 4, resource: { buffer: gIn } },
            { binding: 5, resource: { buffer: gOut } },
            { binding: 6, resource: { buffer: this.hashMetaBuf! } },
            { binding: 7, resource: { buffer: this.hashIndicesBuf! } },
            { binding: 8, resource: { buffer: this.emissiveBuf! } },
            { binding: 9, resource: this.getView(this.hdriGpu.texture) },
            { binding: 10, resource: this.hdriGpu.sampler },
            { binding: 11, resource: { buffer: this.particleLightsBuf } },
          ],
        })
      );
      const pass = enc.beginComputePass({
        label: 'SurfelCacheV15',
        timestampWrites: this.profiler.timestampWritesFor('1. Surfel Cache (8-ray + NEE)'),
      });
      pass.setPipeline(this.surfelPipeline);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil(this.l0Count / 64));
      pass.end();
    } else {
      this.profiler.recordSkippedPass('1. Surfel Cache (8-ray + NEE)');
    }

    // Pass 1b (V15): Spectral Caustic Photon Splatting into O(1) Gaussian Surfel Cache (half-rate once converged!)
    if (runCausticPass) {
      const traceBg = this.getBg(`p1bt_${gActiveIdx}`, () =>
        this.device.createBindGroup({
          layout: this.causticTracePipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.causticUniformBuf } },
            { binding: 1, resource: { buffer: this.bvhNodesBuf! } },
            { binding: 2, resource: { buffer: this.triGeomBuf! } },
            { binding: 3, resource: { buffer: this.triShadeBuf! } },
            { binding: 4, resource: { buffer: this.hashMetaBuf! } },
            { binding: 5, resource: { buffer: this.hashIndicesBuf! } },
            { binding: 6, resource: { buffer: this.causticAccumBuf! } },
            { binding: 7, resource: { buffer: gOut } },
          ],
        })
      );
      const resolveBg = this.getBg('p1br', () =>
        this.device.createBindGroup({
          layout: this.causticResolvePipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.causticUniformBuf } },
            { binding: 6, resource: { buffer: this.causticAccumBuf! } },
            { binding: 8, resource: { buffer: this.causticSmoothBuf! } },
          ],
        })
      );
      const pass = enc.beginComputePass({
        label: 'CausticSplatsV15',
        timestampWrites: this.profiler.timestampWritesFor('1b. Caustic Photons -> Surfels'),
      });
      pass.setPipeline(this.causticTracePipeline);
      pass.setBindGroup(0, traceBg);
      pass.dispatchWorkgroups(Math.ceil(effectiveCausticPhotons / 64));
      pass.setPipeline(this.causticResolvePipeline);
      pass.setBindGroup(0, resolveBg);
      pass.dispatchWorkgroups(Math.ceil(this.l0Count / 64));
      pass.end();
    } else if (causticsActive) {
      this.profiler.recordSkippedPass('1b. Caustic Photons -> Surfels');
    }

    if (refreshRate > 0) {
      this.ticketBuffer ??= this.device.createBuffer({
        label: 'Ray queue counters', size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
      });
      enc.clearBuffer(this.ticketBuffer);
      const bg = this.getBg(`schedule_${gCur}_${tRead}`, () =>
        this.device.createBindGroup({
          layout: this.schedulePipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.traceUniformBuf } },
            { binding: 1, resource: this.getView(curWorldPosTex) },
            { binding: 2, resource: this.getView(worldNormGPU) },
            { binding: 3, resource: this.getView(albedoMetGPU) },
            { binding: 4, resource: this.getView(matExtraGPU) },
            { binding: 5, resource: this.getView(curGeomNormTex) },
            { binding: 6, resource: this.getView(this.velocityTex!) },
            { binding: 7, resource: this.getView(prevWorldPosTex) },
            { binding: 8, resource: this.getView(prevGeomNormTex) },
            { binding: 9, resource: this.getView(this.momentsPair![tRead]) },
            { binding: 10, resource: this.getView(this.tempDirPair![tRead]) },
            { binding: 11, resource: this.getView(this.traceJobs!) },
            { binding: 12, resource: { buffer: this.ticketBuffer! } },
          ],
        })
      );
      const pass = enc.beginComputePass({
        label: 'AdaptiveRaySchedule',
        timestampWrites: this.profiler.timestampWritesFor('1c. Adaptive ray scheduling'),
      });
      pass.setPipeline(this.schedulePipeline);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil(this.traceW / 32), Math.ceil(this.traceH / 8), 2);
      pass.end();
    }

    // Pass 2 (V15.5): Zero-Barrier Single-Pass Half-Width Checkerboard Split (0 GPU drain stalls, 1x G-Buffer read!)
    {
      const halfW = Math.ceil(this.traceW / 2);
      const wgX = refreshRate > 0 ? Math.ceil(halfW / 16) * 2 : Math.ceil(halfW / 8);
      const wgY = Math.ceil(this.traceH / 8);
      const bgEven = this.getBg(`p2e_${gActiveIdx}_${gCur}_${tRead}`, () =>
        this.device.createBindGroup({
          layout: this.traceEvenPipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.traceUniformBuf } },
            { binding: 1, resource: this.getView(curWorldPosTex) },
            { binding: 2, resource: this.getView(worldNormGPU) },
            { binding: 3, resource: this.getView(albedoMetGPU) },
            { binding: 4, resource: this.getView(matExtraGPU) },
            { binding: 5, resource: this.getView(this.albedoAtlasTex!) },
            { binding: 6, resource: this.atlasSampler },
            { binding: 22, resource: this.getView(this.surfaceAtlasTex!) },
            { binding: 23, resource: { buffer: this.surfaceMaterialsBuf! } },
            { binding: 24, resource: this.getView(emissiveGPU) },
            { binding: 7, resource: { buffer: this.bvhNodesBuf! } },
            { binding: 8, resource: { buffer: this.triGeomBuf! } },
            { binding: 9, resource: { buffer: this.triShadeBuf! } },
            { binding: 10, resource: { buffer: gOut } },
            { binding: 11, resource: { buffer: this.hashMetaBuf! } },
            { binding: 12, resource: { buffer: this.hashIndicesBuf! } },
            { binding: 14, resource: { buffer: this.candResBuf! } },
            { binding: 15, resource: this.getView(this.rawDirectTex!) },
            { binding: 16, resource: this.getView(this.rawSpecTex!) },
            { binding: 17, resource: this.getView(this.rawEmiNeeTex!) },
            { binding: 18, resource: this.getView(this.hdriGpu.texture) },
            { binding: 19, resource: this.hdriGpu.sampler },
            { binding: 21, resource: this.getView(curGeomNormTex) },
            { binding: 25, resource: this.getView(this.traceJobs!) },
            { binding: 26, resource: this.getView(this.tempIndPair![tRead]) },
            { binding: 27, resource: this.getView(this.tempDirPair![tRead]) },
            { binding: 28, resource: this.getView(this.tempSpecPair![tRead]) },
          ],
        })
      );
      const bgOdd = this.getBg(`p2o_${gActiveIdx}_${gCur}_${tRead}`, () =>
        this.device.createBindGroup({
          layout: this.traceOddPipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.traceUniformBuf } },
            { binding: 1, resource: this.getView(curWorldPosTex) },
            { binding: 2, resource: this.getView(worldNormGPU) },
            { binding: 3, resource: this.getView(albedoMetGPU) },
            { binding: 4, resource: this.getView(matExtraGPU) },
            { binding: 5, resource: this.getView(this.albedoAtlasTex!) },
            { binding: 6, resource: this.atlasSampler },
            { binding: 22, resource: this.getView(this.surfaceAtlasTex!) },
            { binding: 23, resource: { buffer: this.surfaceMaterialsBuf! } },
            { binding: 24, resource: this.getView(emissiveGPU) },
            { binding: 7, resource: { buffer: this.bvhNodesBuf! } },
            { binding: 8, resource: { buffer: this.triGeomBuf! } },
            { binding: 9, resource: { buffer: this.triShadeBuf! } },
            { binding: 10, resource: { buffer: gOut } },
            { binding: 11, resource: { buffer: this.hashMetaBuf! } },
            { binding: 12, resource: { buffer: this.hashIndicesBuf! } },
            { binding: 13, resource: { buffer: this.emissiveBuf! } },
            { binding: 14, resource: { buffer: this.candResBuf! } },
            { binding: 15, resource: this.getView(this.rawDirectTex!) },
            { binding: 16, resource: this.getView(this.rawSpecTex!) },
            { binding: 17, resource: this.getView(this.rawEmiNeeTex!) },
            { binding: 18, resource: this.getView(this.hdriGpu.texture) },
            { binding: 19, resource: this.hdriGpu.sampler },
            { binding: 20, resource: this.getView(this.hdriGpu.cdfTex) },
            { binding: 21, resource: this.getView(curGeomNormTex) },
            { binding: 25, resource: this.getView(this.traceJobs!) },
            { binding: 26, resource: this.getView(this.tempIndPair![tRead]) },
            { binding: 27, resource: this.getView(this.tempDirPair![tRead]) },
            { binding: 28, resource: this.getView(this.tempSpecPair![tRead]) },
          ],
        })
      );
      const pass = enc.beginComputePass({
        label: 'HybridTraceV15Split',
        timestampWrites: this.profiler.timestampWritesFor('2. Opaque/SSS Trace + RIS + TLAS'),
      });
      pass.setPipeline(this.traceEvenPipeline);
      pass.setBindGroup(0, bgEven);
      pass.dispatchWorkgroups(wgX, wgY);
      pass.setPipeline(this.traceOddPipeline);
      pass.setBindGroup(0, bgOdd);
      pass.dispatchWorkgroups(wgX, wgY);
      pass.end();
    }

    // Pass 2b. Trace only glass and tagged light paths.
    let effectiveRawDirect = this.rawDirectTex;
    let effectiveRawSpec = this.rawSpecTex;
    if (this.hasTransmissive !== 0) {
      const bg = this.getBg(`p2b_${gActiveIdx}_${gCur}`, () =>
        this.device.createBindGroup({
          layout: this.glassPipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.traceUniformBuf } },
            { binding: 1, resource: this.getView(curWorldPosTex) },
            { binding: 2, resource: this.getView(worldNormGPU) },
            { binding: 3, resource: this.getView(albedoMetGPU) },
            { binding: 4, resource: this.getView(matExtraGPU) },
            { binding: 5, resource: this.getView(this.albedoAtlasTex!) },
            { binding: 6, resource: this.atlasSampler },
            { binding: 22, resource: this.getView(this.surfaceAtlasTex!) },
            { binding: 23, resource: { buffer: this.surfaceMaterialsBuf! } },
            { binding: 7, resource: this.getView(this.rawDirectTex!) },
            { binding: 8, resource: this.getView(this.rawSpecTex!) },
            { binding: 9, resource: { buffer: this.bvhNodesBuf! } },
            { binding: 10, resource: { buffer: this.triGeomBuf! } },
            { binding: 11, resource: { buffer: this.triShadeBuf! } },
            { binding: 12, resource: { buffer: gOut } },
            { binding: 13, resource: { buffer: this.hashMetaBuf! } },
            { binding: 14, resource: { buffer: this.hashIndicesBuf! } },
            { binding: 15, resource: this.getView(this.rawDirectGlassTex!) },
            { binding: 16, resource: this.getView(this.rawSpecGlassTex!) },
            { binding: 17, resource: this.getView(this.hdriGpu.texture) },
            { binding: 18, resource: this.hdriGpu.sampler },
          ],
        })
      );
      const pass = enc.beginComputePass({
        label: 'GlassTraceV15',
        timestampWrites: this.profiler.timestampWritesFor('2b. Glass Refraction + Shadows'),
      });
      pass.setPipeline(this.glassPipeline);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil(this.traceW / 8), Math.ceil(this.traceH / 8));
      pass.end();
      effectiveRawDirect = this.rawDirectGlassTex;
      effectiveRawSpec = this.rawSpecGlassTex;
    }

    // Pass 3: Exact-Velocity ReSTIR GI Spatiotemporal + Dual-Parity NEE Reconstruction
    {
      const bg = this.getBg(`p3_${this.resPing}_${gCur}`, () =>
        this.device.createBindGroup({
          layout: this.restirPipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.restirUniformBuf } },
            { binding: 1, resource: this.getView(curWorldPosTex) },
            { binding: 2, resource: this.getView(worldNormGPU) },
            { binding: 3, resource: this.getView(prevWorldPosTex) },
            { binding: 4, resource: this.getView(prevGeomNormTex) },
            { binding: 5, resource: { buffer: this.bvhNodesBuf! } },
            { binding: 6, resource: { buffer: this.triGeomBuf! } },
            { binding: 7, resource: { buffer: this.candResBuf! } },
            { binding: 8, resource: { buffer: rRead } },
            { binding: 9, resource: { buffer: rWrite } },
            { binding: 10, resource: this.getView(this.rawIndirectTex!) },
            { binding: 11, resource: this.getView(this.rawEmiNeeTex!) },
            { binding: 12, resource: this.getView(curGeomNormTex) },
            { binding: 13, resource: this.getView(this.prevPosPredTex!) },
          ],
        })
      );
      const pass = enc.beginComputePass({
        label: 'RestirGiV15',
        timestampWrites: this.profiler.timestampWritesFor('3. ReSTIR GI (Exact Vel)'),
      });
      pass.setPipeline(this.restirPipeline);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil(this.traceW / 8), Math.ceil(this.traceH / 8));
      pass.end();
    }

    // Pass 4: Zero-Wobble Split SVGF Temporal
    {
      // In enclosed rooms, reuse the previous frame's second wavelet result
      // for indirect light only. Slot 1 is still intact here. Pass 5 will
      // overwrite it after temporal reprojection. Never feed back the broadest
      // filter or mix filtered specular and direct light into history.
      const filteredHistory = !!this.interiorAperture && atrousCount === 3;
      const indirectHistory = filteredHistory ? this.atrousIndPair[1] : this.tempIndPair[tRead];
      const bg = this.getBg(`p4_${tRead}_${this.hasTransmissive}_${gCur}_${filteredHistory}`, () =>
        this.device.createBindGroup({
          layout: this.temporalPipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.temporalUniformBuf } },
            { binding: 1, resource: this.getView(curWorldPosTex) },
            { binding: 2, resource: this.getView(worldNormGPU) },
            { binding: 3, resource: this.getView(effectiveRawDirect) },
            { binding: 4, resource: this.getView(this.rawIndirectTex!) },
            { binding: 5, resource: this.getView(effectiveRawSpec) },
            { binding: 6, resource: this.getView(prevWorldPosTex) },
            { binding: 7, resource: this.getView(prevGeomNormTex) },
            { binding: 8, resource: this.getView(this.tempDirPair![tRead]) },
            { binding: 9, resource: this.getView(indirectHistory) },
            { binding: 10, resource: this.getView(this.tempSpecPair![tRead]) },
            { binding: 11, resource: this.getView(this.momentsPair![tRead]) },
            { binding: 12, resource: this.getView(this.tempDirPair![tWrite]) },
            { binding: 13, resource: this.getView(this.tempIndPair![tWrite]) },
            { binding: 14, resource: this.getView(this.tempSpecPair![tWrite]) },
            { binding: 15, resource: this.getView(this.momentsPair![tWrite]) },
            { binding: 16, resource: this.getView(curGeomNormTex) },
            { binding: 17, resource: this.getView(this.prevPosPredTex!) },
          ],
        })
      );
      const pass = enc.beginComputePass({
        label: 'SvgfTemporalV15',
        timestampWrites: this.profiler.timestampWritesFor('4. Zero-Wobble SVGF Temporal'),
      });
      pass.setPipeline(this.temporalPipeline);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil(this.traceW / 8), Math.ceil(this.traceH / 8));
      pass.end();
    }

    // Pass 5: Curvature-Adaptive 2-Pass (High/Balanced/Eco) or 3-Pass (Ultra) Split A-Trous Wavelet (Zero Blur on Glass & Mirrors!)
    let curDirSrc = this.tempDirPair[tWrite];
    let curIndSrc = this.tempIndPair[tWrite];
    let curSpecSrc = this.tempSpecPair[tWrite];
    let lastDirDst = this.atrousDirPair[0];
    let lastIndDst = this.atrousIndPair[0];
    let lastSpecDst = this.atrousSpecPair[0];

    {
      const pass = enc.beginComputePass({
        label: 'SvgfAtrousV15',
        timestampWrites: this.profiler.timestampWritesFor(
          atrousCount === 2 ? '5. Split 2x A-Trous Wavelet' : '5. Split 3x A-Trous Wavelet'
        ),
      });
      pass.setPipeline(this.atrousPipeline);
      for (let p = 0; p < atrousCount; p++) {
        const dstIdx = p & 1;
        const dDir = this.atrousDirPair[dstIdx];
        const dInd = this.atrousIndPair[dstIdx];
        const dSpec = this.atrousSpecPair[dstIdx];
        const sDir = curDirSrc;
        const sInd = curIndSrc;
        const sSpec = curSpecSrc;
        const bg = this.getBg(`p5_${p}_${p === 0 ? tWrite : 0}_${gCur}`, () =>
          this.device.createBindGroup({
            layout: this.atrousPipeline.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: this.atrousUniformBufs[p] } },
              { binding: 1, resource: this.getView(curWorldPosTex) },
              { binding: 2, resource: this.getView(worldNormGPU) },
              { binding: 3, resource: this.getView(sDir) },
              { binding: 4, resource: this.getView(sInd) },
              { binding: 5, resource: this.getView(sSpec) },
              { binding: 6, resource: this.getView(dDir) },
              { binding: 7, resource: this.getView(dInd) },
              { binding: 8, resource: this.getView(dSpec) },
              { binding: 9, resource: this.getView(curGeomNormTex) },
            ],
          })
        );
        pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(this.traceW / 8), Math.ceil(this.traceH / 8));
        // Pass 2 (p === 2) skips direct shadows while running indirect GI + rough metallic specular (r > 0.38)!
        curIndSrc = dInd;
        lastIndDst = dInd;
        curSpecSrc = dSpec;
        lastSpecDst = dSpec;
        curDirSrc = dDir;
        lastDirDst = dDir;
      }
      pass.end();
    }

    const lastAtrousIdx = (atrousCount - 1) & 1;

    // Pass 5b (V9): Raymarched Volumetric Sunbeam God Rays through 2-Level Dynamic BVH (Quarter-Res)
    let volForTaa = volRead;
    if (updateFog) {
      const bg = this.getBg(`p5b_${volRead}_${gCur}`, () =>
        this.device.createBindGroup({
          layout: this.volumetricPipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.volumetricUniformBuf } },
            { binding: 1, resource: this.getView(curWorldPosTex) },
            { binding: 2, resource: this.getView(this.volFogPair![volRead]) },
            { binding: 3, resource: { buffer: this.bvhNodesBuf! } },
            { binding: 4, resource: { buffer: this.triGeomBuf! } },
            { binding: 5, resource: this.getView(this.volFogPair![volWrite]) },
          ],
        })
      );
      const pass = enc.beginComputePass({
        label: 'VolumetricFogV15',
        timestampWrites: this.profiler.timestampWritesFor('5b. Volumetric God Rays'),
      });
      pass.setPipeline(this.volumetricPipeline);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil(this.volW / 8), Math.ceil(this.volH / 8));
      pass.end();
      volForTaa = volWrite;
    } else if (godRaysActive) {
      this.profiler.recordSkippedPass('5b. Volumetric God Rays');
    }

    // =========================================================================
    // Render grid: lighting, SSS, optional preset lens, then DLAA/TSR to display size.
    //                         OR Legacy TAA (R == D)
    // =========================================================================
    const otherPostTex = (t: GPUTexture): GPUTexture => (t === this.finalLinearTex ? this.dofSrcTex! : this.finalLinearTex!);
    const postTag = (t: GPUTexture): number =>
      t === this.finalLinearTex ? 0 : t === this.dofSrcTex ? 1 : 2;

    let scheduleAfReadback = false;
    const encodeDof = (dofInTex: GPUTexture, dofOutTex: GPUTexture) => {
      // Reuse the idle legacy history pair for quarter-size background
      // coverage in TSR. Legacy TAA needs its own history, so in that mode
      // use the spare lighting target and never blend previous tiles.
      const backdrop = lensBeforeSr ? this.taaHistPair![taaWrite]
        : dofInTex === this.renderHdrTex ? this.renderSssOutTex! : this.renderHdrTex!;
      const sourceId = dofInTex === this.renderHdrTex ? 'hdr'
        : dofInTex === this.renderSssOutTex ? 'sss' : postTag(dofInTex);
      const lensSource = lensBeforeSr ? `${sourceId}_${taaWrite}` : sourceId;
      const bgAf = gpuAfActive
        ? this.getBg(`p7_af_${gCur}`, () =>
            this.device.createBindGroup({
              layout: this.autoFocusPipeline.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: this.afUniformBuf } },
                { binding: 1, resource: this.getView(curWorldPosTex) },
                { binding: 2, resource: this.getView(depthGPU) },
                { binding: 3, resource: { buffer: this.afStateBuf } },
              ],
            })
          )
        : null;
      if (lensRadius > 0) {
        const bgPrefilter = this.getBg(`lens_prefilter_${sourceId}_${lensBeforeSr}_${taaRead}_${gCur}`, () =>
          this.device.createBindGroup({
            layout: this.lensPrefilterPipeline.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: this.dofUniformBuf } },
              { binding: 1, resource: this.getView(dofInTex) },
              { binding: 2, resource: this.getView(curWorldPosTex) },
              { binding: 4, resource: this.getView(backdrop) },
              { binding: 5, resource: { buffer: this.afStateBuf } },
              { binding: 7, resource: this.getView(this.taaHistPair![taaRead]) },
            ],
          })
        );
        const reduce = enc.beginComputePass({
          label: 'LensPrefilter',
          timestampWrites: this.profiler.timestampWritesFor('7. Lens prefilter'),
        });
        // Meter before either optical pass so both use this frame's plane.
        if (bgAf) {
          reduce.setPipeline(this.autoFocusPipeline);
          reduce.setBindGroup(0, bgAf);
          reduce.dispatchWorkgroups(1, 1);
        }
        reduce.setPipeline(this.lensPrefilterPipeline);
        reduce.setBindGroup(0, bgPrefilter);
        reduce.dispatchWorkgroups(Math.ceil(lensW / 32), Math.ceil(lensH / 32));
        reduce.end();
      }
      const bg = this.getBg(`p7_dof_${lensSource}_${postTag(dofOutTex)}_${gCur}`, () =>
        this.device.createBindGroup({
          layout: this.dofPipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.dofUniformBuf } },
            { binding: 1, resource: this.getView(dofInTex) },
            { binding: 2, resource: this.getView(curWorldPosTex) },
            { binding: 3, resource: this.getView(depthGPU) },
            { binding: 4, resource: this.getView(dofOutTex) },
            { binding: 5, resource: { buffer: this.afStateBuf } },
            { binding: 6, resource: this.getView(matExtraGPU) },
            { binding: 7, resource: this.getView(backdrop) },
            { binding: 8, resource: this.atlasSampler },
          ],
        })
      );
      const pass = enc.beginComputePass({
        label: 'DofBokehV47',
        timestampWrites: this.profiler.timestampWritesFor(lensRadius > 0 ? '7. Preset lens' : '7. GPU AF + 7-Blade Bokeh'),
      });
      if (bgAf && lensRadius === 0) {
        pass.setPipeline(this.autoFocusPipeline);
        pass.setBindGroup(0, bgAf);
        pass.dispatchWorkgroups(1, 1, 1);
      }
      pass.setPipeline(this.dofPipeline);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil(lensW / 8), Math.ceil(lensH / 8));
      pass.end();
      if (gpuAfActive && !this.afReadbackInFlight) {
        enc.copyBufferToBuffer(this.afStateBuf, 0, this.afReadbackBuf, 0, 16);
        scheduleAfReadback = true;
      }
    };

    let curPostTex: GPUTexture;

    if (useSplitLighting) {
      // Pass 6 (V52 Zero-Halo 1-Eval-Per-Pixel Lighting Resolve at Render Resolution R -> -26.56% lighting work!)
      {
        const bg = this.getBg(`p6lite_${tWrite}_${gActiveIdx}_${volForTaa}_${lastAtrousIdx}_${atrousCount}_${gCur}`, () =>
          this.device.createBindGroup({
            layout: this.lightingOnlyPipeline.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: this.taaUniformBuf } },
              { binding: 1, resource: this.getView(emissiveGPU) },
              { binding: 2, resource: this.getView(curWorldPosTex) },
              { binding: 3, resource: this.getView(worldNormGPU) },
              { binding: 4, resource: this.getView(albedoMetGPU) },
              { binding: 5, resource: this.getView(matExtraGPU) },
              { binding: 6, resource: { buffer: this.particleLightsBuf } },
              { binding: 7, resource: this.getView(lastDirDst) },
              { binding: 8, resource: this.getView(lastIndDst) },
              { binding: 9, resource: this.getView(lastSpecDst) },
              { binding: 10, resource: this.getView(this.momentsPair![tWrite]) },
              { binding: 15, resource: this.getView(this.renderHdrTex!) },
              { binding: 16, resource: this.getView(this.finalRawGiTex!) },
              { binding: 17, resource: { buffer: gOut } },
              { binding: 18, resource: { buffer: this.hashMetaBuf! } },
              { binding: 19, resource: { buffer: this.hashIndicesBuf! } },
              { binding: 20, resource: { buffer: this.causticSmoothBuf! } },
              { binding: 21, resource: this.getView(this.volFogPair![volForTaa]) },
              { binding: 22, resource: this.getView(this.hdriGpu.texture) },
              { binding: 23, resource: this.hdriGpu.sampler },
              { binding: 24, resource: this.getView(curGeomNormTex) },
              { binding: 25, resource: this.getView(this.prevPosPredTex!) },
              { binding: 27, resource: { buffer: this.ltcBuf } },
              { binding: 26, resource: this.getView(this.reactiveTex!) },
            ],
          })
        );
        const pass = enc.beginComputePass({
          label: 'LightingResolve1xV52',
          timestampWrites: this.profiler.timestampWritesFor('6. Lighting Resolve (1x/px)'),
        });
        pass.setPipeline(this.lightingOnlyPipeline);
        pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(this.fullW / 8), Math.ceil(this.fullH / 8));
        pass.end();
      }

      // Pass 6b (V46/V52): Separable SSSS at Render Resolution R (BEFORE Temporal SR so diffuse & spec match frame!)
      let srInputTex: GPUTexture = this.renderHdrTex!;
      if (sssActive) {
        const sssIn = this.renderHdrTex!;
        const sssOut = this.renderSssOutTex!;
        const bgH = this.getBg(`p6b_sr_h_${gCur}`, () =>
          this.device.createBindGroup({
            layout: this.sssPipeline.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: this.sssUniformBufs[0] } },
              { binding: 1, resource: this.getView(sssIn) },
              { binding: 2, resource: this.getView(sssIn) },
              { binding: 3, resource: this.getView(curWorldPosTex) },
              { binding: 5, resource: this.getView(albedoMetGPU) },
              { binding: 6, resource: this.getView(matExtraGPU) },
              { binding: 7, resource: this.getView(this.sssTempTex!) },
              { binding: 8, resource: this.getView(this.finalRawGiTex!) },
            ],
          })
        );
        const bgV = this.getBg(`p6b_sr_v_${gCur}`, () =>
          this.device.createBindGroup({
            layout: this.sssPipeline.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: this.sssUniformBufs[1] } },
              { binding: 1, resource: this.getView(this.sssTempTex!) },
              { binding: 2, resource: this.getView(sssIn) },
              { binding: 3, resource: this.getView(curWorldPosTex) },
              { binding: 5, resource: this.getView(albedoMetGPU) },
              { binding: 6, resource: this.getView(matExtraGPU) },
              { binding: 7, resource: this.getView(sssOut) },
              { binding: 8, resource: this.getView(this.finalRawGiTex!) },
            ],
          })
        );
        const pass = enc.beginComputePass({
          label: 'SeparableSssV46',
          timestampWrites: this.profiler.timestampWritesFor('6b. Separable SSSS'),
        });
        pass.setPipeline(this.sssPipeline);
        pass.setBindGroup(0, bgH);
        pass.dispatchWorkgroups(Math.ceil(this.fullW / 8), Math.ceil(this.fullH / 8));
        pass.setBindGroup(0, bgV);
        pass.dispatchWorkgroups(Math.ceil(this.fullW / 8), Math.ceil(this.fullH / 8));
        pass.end();
        srInputTex = sssOut;
      }

      if (lensBeforeSr) {
        // Both SSS passes have finished. Reuse the render-size intermediate.
        encodeDof(srInputTex, this.sssTempTex!);
        srInputTex = this.sssTempTex!;
      }

      // Pass 6c (V52): Pure-WGSL FSR2/DLAA/TSR Temporal Super-Resolution (R -> D) via @pmndrs/upscaler/core!
      let upscaledTex: GPUTexture;
      if (useTemporalSr && this.temporalUpscaler) {
        this.temporalUpscaler.settings.sharpness = Math.max(0.0, Math.min(1.0, settings.upscaleSharpness ?? 0.18));
        let srPassIdx = 0;
        const timedEnc = new Proxy(enc, {
          get: (target, prop, receiver) => {
            if (prop === 'beginComputePass') {
              return (desc?: GPUComputePassDescriptor) => {
                const label = desc?.label ? `6c. TSR: ${desc.label}` : `6c. TSR Pass ${srPassIdx}`;
                srPassIdx++;
                const ts = this.profiler.timestampWritesFor(label);
                return target.beginComputePass(ts ? { ...desc, timestampWrites: ts } : desc);
              };
            }
            const val = Reflect.get(target, prop, receiver);
            return typeof val === 'function' ? val.bind(target) : val;
          },
        });
        // Avoid a second long trail behind the denoised reflection.
        this.temporalUpscaler.settings.maxAccumulation = 32 - 16 * recentOrbit;
        this.temporalUpscaler.encode(
          timedEnc,
          {
            color: srInputTex,
            depth: depthGPU,
            velocity: this.velocityTex!,
            reactive: this.reactiveTex!,
            reset: this.forceResetHistory || lensChanged,
            deltaTime: dtFrameSec,
          },
          {
            near: camera.near,
            far: camera.far,
            perspective: true,
            reversedDepth: false,
          }
        );
        upscaledTex = this.temporalUpscaler.output;

        if (lensSamples > 0) {
          // Preserve the pre-exposure resolve in the spare display-size
          // DoF target. Neither the TSR history nor its color input changes.
          const bg = this.getBg('lens_samples_' + gCur, () => this.device.createBindGroup({
            layout: this.lensSamplePipeline.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: this.dofUniformBuf } },
              { binding: 1, resource: this.getView(this.sssTempTex!) },
              { binding: 2, resource: this.getView(curWorldPosTex) },
              { binding: 4, resource: this.getView(this.finalLinearTex!) },
              { binding: 6, resource: this.getView(matExtraGPU) },
              { binding: 5, resource: { buffer: this.afStateBuf } },
              { binding: 9, resource: this.getView(upscaledTex) },
              { binding: 10, resource: this.getView(this.dofSrcTex!) },
            ],
          }));
          const pass = enc.beginComputePass({
            label: 'LensSamples', timestampWrites: this.profiler.timestampWritesFor('6d. Lens Samples'),
          });
          pass.setPipeline(this.lensSamplePipeline);
          pass.setBindGroup(0, bg);
          pass.dispatchWorkgroups(Math.ceil(this.displayW / 8), Math.ceil(this.displayH / 8));
          pass.end();
          enc.copyTextureToTexture(
            { texture: this.finalLinearTex! }, { texture: this.dofSrcTex! }, [this.displayW, this.displayH, 1]
          );
          upscaledTex = post8Active ? this.dofSrcTex! : this.finalLinearTex!;
        }
      } else {
        upscaledTex = srInputTex;
      }

      // Route upscaledTex (D x D) cleanly into Pass 7 / 7b / 8 so final output ALWAYS lands in finalLinearTex!
      const displayPostFlips = (dofActive && !lensBeforeSr ? 1 : 0) + (post8Active ? 1 : 0);
      if (displayPostFlips === 0 && upscaledTex !== this.finalLinearTex) {
        enc.copyTextureToTexture(
          { texture: upscaledTex },
          { texture: this.finalLinearTex! },
          [this.displayW, this.displayH, 1]
        );
        curPostTex = this.finalLinearTex!;
      } else {
        curPostTex = upscaledTex;
      }
    } else {
      // Legacy TAA path (R === D):
      const totalPostFlips = (sssActive ? 1 : 0) + (dofActive ? 1 : 0) + (post8Active ? 1 : 0);
      const pass6ToDofSrc = (totalPostFlips & 1) === 1;
      curPostTex = pass6ToDofSrc ? this.dofSrcTex! : this.finalLinearTex!;
      {
        const pass6FinalOut = curPostTex;
        const bg = this.getBg(`p6_${tWrite}_${taaRead}_${gActiveIdx}_${volForTaa}_${lastAtrousIdx}_${atrousCount}_${pass6ToDofSrc ? 1 : 0}_${gCur}`, () =>
          this.device.createBindGroup({
            layout: this.taaPipeline.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: this.taaUniformBuf } },
              { binding: 1, resource: this.getView(emissiveGPU) },
              { binding: 2, resource: this.getView(curWorldPosTex) },
              { binding: 3, resource: this.getView(worldNormGPU) },
              { binding: 4, resource: this.getView(albedoMetGPU) },
              { binding: 5, resource: this.getView(matExtraGPU) },
              { binding: 6, resource: { buffer: this.particleLightsBuf } },
              { binding: 7, resource: this.getView(lastDirDst) },
              { binding: 8, resource: this.getView(lastIndDst) },
              { binding: 9, resource: this.getView(lastSpecDst) },
              { binding: 10, resource: this.getView(this.momentsPair![tWrite]) },
              { binding: 11, resource: this.getView(this.taaHistPair![taaRead]) },
              { binding: 12, resource: this.getView(prevWorldPosTex) },
              { binding: 13, resource: this.getView(prevGeomNormTex) },
              { binding: 14, resource: this.getView(this.taaHistPair![taaWrite]) },
              { binding: 15, resource: this.getView(pass6FinalOut!) },
              { binding: 16, resource: this.getView(this.finalRawGiTex!) },
              { binding: 17, resource: { buffer: gOut } },
              { binding: 18, resource: { buffer: this.hashMetaBuf! } },
              { binding: 19, resource: { buffer: this.hashIndicesBuf! } },
              { binding: 20, resource: { buffer: this.causticSmoothBuf! } },
              { binding: 21, resource: this.getView(this.volFogPair![volForTaa]) },
              { binding: 22, resource: this.getView(this.hdriGpu.texture) },
              { binding: 23, resource: this.hdriGpu.sampler },
              { binding: 24, resource: this.getView(curGeomNormTex) },
              { binding: 25, resource: this.getView(this.prevPosPredTex!) },
              { binding: 27, resource: { buffer: this.ltcBuf } },
            ],
          })
        );
        const pass = enc.beginComputePass({
          label: 'UpsampleTaaRcasV10',
          timestampWrites: this.profiler.timestampWritesFor('6. Full-Res Principled + TAA'),
        });
        pass.setPipeline(this.taaPipeline);
        pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(this.fullW / 16), Math.ceil(this.fullH / 16));
        pass.end();
      }

      // Pass 6b (V46): Real-Time 2-Pass Separable Screen-Space Subsurface Scattering (0.00 ms on non-SSS scenes!)
      if (sssActive) {
        const sssIn = curPostTex;
        const sssOut = otherPostTex(curPostTex);
        const sssTag = postTag(sssIn);
        const bgH = this.getBg(`p6b_h_${sssTag}_${gCur}`, () =>
          this.device.createBindGroup({
            layout: this.sssPipeline.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: this.sssUniformBufs[0] } },
              { binding: 1, resource: this.getView(sssIn) },
              { binding: 2, resource: this.getView(sssIn) },
              { binding: 3, resource: this.getView(curWorldPosTex) },
              { binding: 5, resource: this.getView(albedoMetGPU) },
              { binding: 6, resource: this.getView(matExtraGPU) },
              { binding: 7, resource: this.getView(this.sssTempTex!) },
              { binding: 8, resource: this.getView(this.finalRawGiTex!) },
            ],
          })
        );
        const bgV = this.getBg(`p6b_v_${sssTag}_${gCur}`, () =>
          this.device.createBindGroup({
            layout: this.sssPipeline.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: this.sssUniformBufs[1] } },
              { binding: 1, resource: this.getView(this.sssTempTex!) },
              { binding: 2, resource: this.getView(sssIn) },
              { binding: 3, resource: this.getView(curWorldPosTex) },
              { binding: 5, resource: this.getView(albedoMetGPU) },
              { binding: 6, resource: this.getView(matExtraGPU) },
              { binding: 7, resource: this.getView(sssOut) },
              { binding: 8, resource: this.getView(this.finalRawGiTex!) },
            ],
          })
        );
        const pass = enc.beginComputePass({
          label: 'SeparableSssV46',
          timestampWrites: this.profiler.timestampWritesFor('6b. Separable SSSS'),
        });
        pass.setPipeline(this.sssPipeline);
        pass.setBindGroup(0, bgH);
        pass.dispatchWorkgroups(Math.ceil(this.fullW / 8), Math.ceil(this.fullH / 8));
        pass.setBindGroup(0, bgV);
        pass.dispatchWorkgroups(Math.ceil(this.fullW / 8), Math.ceil(this.fullH / 8));
        pass.end();
        curPostTex = sssOut;
      }
    }

    // Lenses without a render-grid pass use display-space DoF.
    if (dofActive && !lensBeforeSr) {
      const dofOut = post8Active ? this.dofSrcTex! : this.finalLinearTex!;
      encodeDof(curPostTex, dofOut);
      curPostTex = dofOut;
    }

    // Pass 7b (V21): Hardware-Instanced Soft-Depth Optical Bokeh Particle Composite (in-place BEFORE Optical HDR Bloom!)
    if (particlesActive) {
      const partTarget = curPostTex;
      const bg = this.getBg(`p7b_part_ren_${gCur}`, () =>
        this.device.createBindGroup({
          layout: this.particleRenderPipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.particleRenderUniformBuf } },
            { binding: 1, resource: { buffer: this.particlesBuf } },
            { binding: 2, resource: this.getView(curWorldPosTex) },
          ],
        })
      );
      const rpass = enc.beginRenderPass({
        label: 'GpuParticleRenderV21',
        colorAttachments: [
          {
            view: this.getView(partTarget),
            loadOp: 'load',
            storeOp: 'store',
          },
        ],
        timestampWrites: this.profiler.timestampWritesFor('7b. Optical Bokeh Particles'),
      });
      rpass.setPipeline(this.particleRenderPipeline);
      rpass.setBindGroup(0, bg);
      rpass.draw(6, particleCount, 0, 0);
      rpass.end();
    }

    // Pass 8 (V20/V46/V52): GPU Center-Weighted Auto-Exposure + Karis Two-Lobe Optical HDR Bloom (Display Res D!)
    if (post8Active) {
      const p8In = curPostTex;
      const p8Out = this.finalLinearTex!;
      const p8Tag = postTag(p8In);
      const bwGroupsX = Math.ceil(this.bloomW / 8);
      const bwGroupsY = Math.ceil(this.bloomH / 8);

      const bgAe = aeActive
        ? this.getBg(`p8_ae_${p8Tag}`, () =>
            this.device.createBindGroup({
              layout: this.aePipeline.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: this.aeUniformBuf } },
                { binding: 1, resource: this.getView(p8In) },
                { binding: 2, resource: { buffer: this.aeStateBuf } },
              ],
            })
          )
        : null;

      const bgExt = bloomActive
        ? this.getBg(`p8_ext_${p8Tag}`, () =>
            this.device.createBindGroup({
              layout: this.bloomExtractPipeline.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: this.bloomUniformBufs[0] } },
                { binding: 1, resource: this.getView(p8In) },
                { binding: 2, resource: this.atlasSampler },
                { binding: 3, resource: this.getView(this.bloomTightTex!) },
              ],
            })
          )
        : null;
      const bgTH = bloomActive
        ? this.getBg('p8_th', () =>
            this.device.createBindGroup({
              layout: this.bloomBlurPipeline.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: this.bloomUniformBufs[1] } },
                { binding: 1, resource: this.getView(this.bloomTightTex!) },
                { binding: 2, resource: this.atlasSampler },
                { binding: 3, resource: this.getView(this.bloomTempTex!) },
              ],
            })
          )
        : null;
      const bgTV = bloomActive
        ? this.getBg('p8_tv', () =>
            this.device.createBindGroup({
              layout: this.bloomBlurPipeline.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: this.bloomUniformBufs[2] } },
                { binding: 1, resource: this.getView(this.bloomTempTex!) },
                { binding: 2, resource: this.atlasSampler },
                { binding: 3, resource: this.getView(this.bloomTightTex!) },
              ],
            })
          )
        : null;
      const bgWH = bloomActive
        ? this.getBg('p8_wh', () =>
            this.device.createBindGroup({
              layout: this.bloomBlurPipeline.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: this.bloomUniformBufs[3] } },
                { binding: 1, resource: this.getView(this.bloomTightTex!) },
                { binding: 2, resource: this.atlasSampler },
                { binding: 3, resource: this.getView(this.bloomTempTex!) },
              ],
            })
          )
        : null;
      const bgWV = bloomActive
        ? this.getBg('p8_wv', () =>
            this.device.createBindGroup({
              layout: this.bloomBlurPipeline.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: this.bloomUniformBufs[4] } },
                { binding: 1, resource: this.getView(this.bloomTempTex!) },
                { binding: 2, resource: this.atlasSampler },
                { binding: 3, resource: this.getView(this.bloomWideTex!) },
              ],
            })
          )
        : null;
      const bgComp = this.getBg(`p8_comp_${p8Tag}`, () =>
        this.device.createBindGroup({
          layout: this.bloomCompositePipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.bloomUniformBufs[5] } },
            { binding: 1, resource: this.getView(p8In) },
            { binding: 2, resource: this.atlasSampler },
            { binding: 3, resource: this.getView(p8Out) },
            { binding: 4, resource: this.getView(this.bloomTightTex!) },
            { binding: 5, resource: this.getView(this.bloomWideTex!) },
            { binding: 6, resource: { buffer: this.aeStateBuf } },
          ],
        })
      );
      const pass = enc.beginComputePass({
        label: 'OpticalBloomAeV46',
        timestampWrites: this.profiler.timestampWritesFor('8. Auto-Exp + Optical Bloom'),
      });
      if (bgAe) {
        pass.setPipeline(this.aePipeline);
        pass.setBindGroup(0, bgAe);
        pass.dispatchWorkgroups(1, 1, 1);
      }
      if (bloomActive && bgExt && bgTH && bgTV && bgWH && bgWV) {
        pass.setPipeline(this.bloomExtractPipeline);
        pass.setBindGroup(0, bgExt);
        pass.dispatchWorkgroups(bwGroupsX, bwGroupsY);
        pass.setPipeline(this.bloomBlurPipeline);
        pass.setBindGroup(0, bgTH);
        pass.dispatchWorkgroups(bwGroupsX, bwGroupsY);
        pass.setBindGroup(0, bgTV);
        pass.dispatchWorkgroups(bwGroupsX, bwGroupsY);
        pass.setBindGroup(0, bgWH);
        pass.dispatchWorkgroups(bwGroupsX, bwGroupsY);
        pass.setBindGroup(0, bgWV);
        pass.dispatchWorkgroups(bwGroupsX, bwGroupsY);
      }
      pass.setPipeline(this.bloomCompositePipeline);
      pass.setBindGroup(0, bgComp);
      pass.dispatchWorkgroups(Math.ceil(this.displayW / 8), Math.ceil(this.displayH / 8));
      pass.end();
      curPostTex = p8Out;
    }

    // V28 Zero-Copy Ping-Pong History Swap (eliminates 31.1 MB/frame VRAM copyTextureToTexture!)
    this.profiler.endFrame(enc);
    this.device.queue.submit([enc.finish()]);
    this.profiler.submitAndScheduleRead();
    if (scheduleAfReadback) {
      this.afReadbackInFlight = true;
      this.afReadbackBuf
        .mapAsync(GPUMapMode.READ)
        .then(() => {
          if (!this.isDisposed) {
            const view = new Float32Array(this.afReadbackBuf.getMappedRange(0, 16));
            if (Number.isFinite(view[0]) && view[0] > 0.01) this.liveAfFocusZ = view[0];
            if (Number.isFinite(view[1]) && view[1] > 0.01) this.liveAfTargetZ = view[1];
            if (Number.isFinite(view[2]) && view[2] >= 0.0) this.liveAfAperturePx = view[2];
            if (Number.isFinite(view[3])) this.liveAfHits = Math.round(view[3]);
          }
          try {
            this.afReadbackBuf.unmap();
          } catch {
            // already unmapped/destroyed
          }
          this.afReadbackInFlight = false;
        })
        .catch(() => {
          this.afReadbackInFlight = false;
        });
    }

    if (runSurfelPass) {
      this.surfelPing = 1 - this.surfelPing;
      if (stableWorld) this.stableSurfelPasses++;
    }
    this.resPing = 1 - this.resPing;
    this.tempPing = tWrite;
    if (updateFog) this.volPing = volWrite;
    this.taaPing = taaWrite;
    this.gbufPing = 1 - this.gbufPing;
    this.prevViewProj.copy(curViewProj);
    this.prevCamPos.copy(camPos);
    commitDynamicPrevMatrices(this.bvhData);
    this.hasPrevViewProj = true;
    this.forceResetHistory = false;
    this.frameIndex++;
  }

  public dispose(): void {
    this.isDisposed = true;
    this.invalidateBindGroups();
    this.profiler.dispose();
    this.temporalUpscaler?.dispose();
    this.temporalUpscaler = null;
    this.bvhNodesBuf?.destroy();
    this.triGeomBuf?.destroy();
    this.triShadeBuf?.destroy();
    this.emissiveBuf?.destroy();
    this.gaussianBufPair?.[0].destroy(); this.gaussianBufPair?.[1].destroy();
    this.hashMetaBuf?.destroy();
    this.hashIndicesBuf?.destroy();
    this.causticAccumBuf?.destroy();
    this.causticSmoothBuf?.destroy();
    this.albedoAtlasTex?.destroy();
    this.surfaceAtlasTex?.destroy();
    this.surfaceMaterialsBuf?.destroy();
    this.hdriGpu.destroy();
    this.ltcBuf.destroy();
    this.lightsBuf.destroy();
    this.particlesBuf.destroy();
    this.particleLightsBuf.destroy();
    this.candResBuf?.destroy();
    this.resBufPair?.[0].destroy(); this.resBufPair?.[1].destroy();
    this.reconstructUniformBuf.destroy();
    this.surfelUniformBuf.destroy();
    this.causticUniformBuf.destroy();
    this.traceUniformBuf.destroy();
    this.restirUniformBuf.destroy();
    this.temporalUniformBuf.destroy();
    this.atrousUniformBufs.forEach((b) => b.destroy());
    this.volumetricUniformBuf.destroy();
    this.taaUniformBuf.destroy();
    this.sssUniformBufs[0].destroy(); this.sssUniformBufs[1].destroy();
    this.afUniformBuf.destroy();
    this.afStateBuf.destroy();
    this.afReadbackBuf.destroy();
    this.dofUniformBuf.destroy();
    this.aeUniformBuf.destroy();
    this.aeStateBuf.destroy();
    this.bloomUniformBufs.forEach((b) => b.destroy());
    this.particleSimUniformBuf.destroy();
    this.particleRenderUniformBuf.destroy();
    this.worldPos32Pair?.[0].destroy(); this.worldPos32Pair?.[1].destroy();
    this.geomNormPair?.[0].destroy(); this.geomNormPair?.[1].destroy();
    this.prevPosPredTex?.destroy();
    this.velocityTex?.destroy();
    this.ticketBuffer?.destroy(); this.ticketBuffer = null;
    this.traceJobs?.destroy();
    this.rawDirectTex?.destroy(); this.rawDirectGlassTex?.destroy();
    this.rawEmiNeeTex?.destroy(); this.rawIndirectTex?.destroy();
    this.rawSpecTex?.destroy(); this.rawSpecGlassTex?.destroy();
    this.tempDirPair?.[0].destroy(); this.tempDirPair?.[1].destroy();
    this.tempIndPair?.[0].destroy(); this.tempIndPair?.[1].destroy();
    this.tempSpecPair?.[0].destroy(); this.tempSpecPair?.[1].destroy();
    this.momentsPair?.[0].destroy(); this.momentsPair?.[1].destroy();
    this.atrousDirPair?.[0].destroy(); this.atrousDirPair?.[1].destroy();
    this.atrousIndPair?.[0].destroy(); this.atrousIndPair?.[1].destroy();
    this.atrousSpecPair?.[0].destroy(); this.atrousSpecPair?.[1].destroy();
    this.volFogPair?.[0].destroy(); this.volFogPair?.[1].destroy();
    this.taaHistPair?.[0].destroy(); this.taaHistPair?.[1].destroy();
    this.renderHdrTex?.destroy();
    this.renderSssOutTex?.destroy();
    this.reactiveTex?.destroy();
    this.sssTempTex?.destroy();
    this.dofSrcTex?.destroy();
    this.bloomTightTex?.destroy();
    this.bloomTempTex?.destroy();
    this.bloomWideTex?.destroy();
    this.finalLinearTex?.destroy(); this.finalRawGiTex?.destroy();
  }
}
