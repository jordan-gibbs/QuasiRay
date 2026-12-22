import { ScenePipeline } from './scenePipeline';
import * as THREE from 'three/webgpu';
import { UpscalerCore } from '@pmndrs/upscaler/core';
const coverageOffsets=[
  {x:-1/16,y:-5/16},{x:1/16,y:5/16},{x:7/16,y:3/16},{x:-7/16,y:-3/16},
  {x:5/16,y:-1/16},{x:-5/16,y:1/16},{x:3/16,y:-7/16},{x:-3/16,y:7/16}
];
class PairedUpscaler extends UpscalerCore<GPUTexture>{
  paired=false;
  get jitter(){
    return this.paired ? coverageOffsets[this.jitterPhase%8] : super.jitter;
  }
  get jitterPrevious(){
    return this.paired ? coverageOffsets[(this.jitterPhase+7)%8] : super.jitterPrevious;
  }
}

import { buildGaussianProxyFromScene, GAUSSIAN_BYTES, GaussianProxyHierarchy } from '../proxy/meshToGaussianProxy';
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
import traversalStackWGSL from './shaders/traversalStack.wgsl?raw';
import traceDielectricWGSL from './shaders/traceDielectric.wgsl?raw';
import { VISIT_BYTES,packVisits } from './instancePackets';
import { SHADOW_BOUND_FLOATS } from './shadowBounds';
import instanceVisitsWGSL from './shaders/instanceVisits.wgsl?raw';
import bvhCommonWGSL from './shaders/bvhCommon.wgsl?raw';
import reconstructPos32WGSL from './shaders/reconstructPos32.wgsl?raw';
import updateSurfelWGSL from './shaders/updateSurfelCache.wgsl?raw';
import directFieldWGSL from './shaders/directField.wgsl?raw';
import { DirectField, fieldBinding } from './directField';
import worldTransportWGSL from './shaders/worldTransport.wgsl?raw';
import directionalStoreWGSL from './shaders/directionalStore.wgsl?raw';
import directionalLookupWGSL from './shaders/directionalLookup.wgsl?raw';
import sweptShadowWGSL from './shaders/sweptShadow.wgsl?raw';
import { WorldTransport, directionalStride, unchangedVisibility } from './worldTransport';
import causticGridWGSL from './shaders/causticGrid.wgsl?raw';
import causticSplatsWGSL from './shaders/causticSplats.wgsl?raw';
import reflectionBandWGSL from './shaders/reflectionBand.wgsl?raw';
import lensVisibilityWGSL from './shaders/lensVisibility.wgsl?raw';
import standardContactWGSL from './shaders/standardContact.wgsl?raw';
import hybridTraceWGSL from './shaders/hybridTrace.wgsl?raw';
import polishedMetalWGSL from './shaders/polishedMetal.wgsl?raw';
import shadowBoundsWGSL from './shaders/shadowBounds.wgsl?raw';
import sunHullWGSL from './shaders/sunHull.wgsl?raw';
import {SunHull} from './sunHull';
import {packAreaSources} from './areaVisibility';
import { SunHistory } from './sunHistory';
import { packContactMotion } from './contactMotion';
import sunHistoryWGSL from './shaders/sunHistory.wgsl?raw';
import contactVisibilityWGSL from './shaders/contactVisibility.wgsl?raw';
import coneVisibilityWGSL from './shaders/coneVisibility.wgsl?raw';
import casterMaskWGSL from './shaders/casterMask.wgsl?raw';
import { usesResolveEconomy,usesVisibilityPass,usesContactRays,usesCasterMask,usesRasterSlots,usesNativeSun,casterSource } from './lightingExperiment';
import primaryVisibilityWGSL from './shaders/primaryVisibility.wgsl?raw';
import {usesAreaGuide,usesWindowVisibility,usesReceiverRate,usesLayerCoverage,usesReconstruction,usesCone,usesReflectedField,usesMirrorDetail,usesOpticalPass} from './lightingExperiment';
import finiteGlossWGSL from './shaders/finiteGloss.wgsl?raw';
import metalResolveWGSL from './shaders/metalResolve.wgsl?raw';
import mirrorDetailWGSL from './shaders/mirrorDetail.wgsl?raw';
import reflectedFieldWGSL from './shaders/reflectedField.wgsl?raw';
import layerResolveWGSL from './shaders/layerResolve.wgsl?raw';
import creaseResolveWGSL from './shaders/creaseResolve.wgsl?raw';
import shadowTransferWGSL from './shaders/shadowTransfer.wgsl?raw';
import ringDetailWGSL from './shaders/ringDetail.wgsl?raw';
import additionalLightsWGSL from './shaders/additionalLights.wgsl?raw';
import windowVisibilityWGSL from './shaders/windowVisibility.wgsl?raw';
import nativeSunWGSL from './shaders/nativeSun.wgsl?raw';
import resolveSunWGSL from './shaders/resolveSun.wgsl?raw';
import adaptiveCacheWGSL from './shaders/adaptiveCache.wgsl?raw';
import sampleScheduleWGSL from './shaders/sampleSchedule.wgsl?raw';
import adaptiveScheduleWGSL from './shaders/adaptiveSchedule.wgsl?raw';
import glassTraceWGSL from './shaders/glassTrace.wgsl?raw';
import restirGiWGSL from './shaders/restirGi.wgsl?raw';
import svgfTemporalWGSL from './shaders/svgfTemporal.wgsl?raw';
import { changedDisks, lightingConstants, lightingFeatures, type LightingExperiment } from './lightingExperiment';
import { displayJitter, resolveFlags, usesGameResolve } from './nativeHistory';
import { usesInstanceMask,usesVisitPacket,usesFieldReuse,usesSolarCache,usesQuadLights,usesFilament,usesHull,parallelSource,usesSurfaceTiming,usesLightSlots,usesOpticalShadow,usesOpticalSweep } from './lightingExperiment';
import { SkyCoverage } from './skyCoverage';
import { usesDepthCoverage,usesPacedRefresh,usesPackedCaster,usesFieldChange } from './lightingExperiment';
import fieldChangeWGSL from './shaders/fieldChange.wgsl?raw';
import edgeHistoryWGSL from './shaders/edgeHistory.wgsl?raw';
import coverageLayersWGSL from './shaders/coverageLayers.wgsl?raw';
import coverageGeometryWGSL from './shaders/coverageGeometry.wgsl?raw';
import coverageResolveWGSL from './shaders/coverageResolve.wgsl?raw';
import depthCoverageWGSL from './shaders/depthCoverage.wgsl?raw';
import skyCoverageWGSL from './shaders/skyCoverage.wgsl?raw';
import { fieldFeatures, usesFastGather } from './lightingExperiment';
import { usesLocalMotion, usesCurrentDetail } from './lightingExperiment';
import { pointMotion } from './lightMotion';
import gameResolveWGSL from './shaders/gameResolve.wgsl?raw';
import stratifiedSampleWGSL from './shaders/stratifiedSample.wgsl?raw';
import pairedDiskWGSL from './shaders/pairedDisk.wgsl?raw';
import diffuseTilesWGSL from './shaders/diffuseTiles.wgsl?raw';
import { buildMobileGrid, buildMobileReceivers } from './mobileReceivers';
import rigidGridWGSL from './shaders/rigidGrid.wgsl?raw';
import mobileHelpersWGSL from './shaders/mobileLookup.wgsl?raw';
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
export type UpscaleMode = 'dlaa' | 'tsr-fine' | 'tsr-quality' | 'tsr-balanced' | 'tsr-perf' | 'legacy-taa' | 'off';

export function getUpscaleRenderScale(mode: UpscaleMode): number {
  switch (mode) {
    case 'tsr-fine': return 0.875;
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
  traceStride?: 2 | 3;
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
  /** Automatic foreground frame pressure. Only valid secondary histories are eligible. */
  workPressure?: number;
}

const RESERVOIR_BYTES = 48; // 3 x vec4<f32>
const CAUSTIC_PHOTON_COUNT = 16384;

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
  private readonly directField?: DirectField;
  private readonly solar?: SunHistory;
  private nativeVisibilityBuffer?: GPUBuffer;
  private hull?: SunHull;
  private fitPipeline?: ScenePipeline;
  private causticTracePipeline: ScenePipeline;
  private causticResolvePipeline: ScenePipeline;
  private ticketBuffer: GPUBuffer | null = null;
  private schedulePipeline!: GPUComputePipeline;
  private traceJobs: GPUTexture | null = null;
  private settledFrames = 0;
  private lightingAge = 0;
  private refreshStride = 1;
  private readonly traceFull: [ScenePipeline, ScenePipeline];
  private readonly traceOpaque: [ScenePipeline, ScenePipeline];
  private readonly glass: ScenePipeline;
  private readonly hullCapable: boolean;
  private restirPipeline!: GPUComputePipeline;
  private temporalPipeline!: GPUComputePipeline;
  private tilePipeline?: GPUComputePipeline;
  private diffuseTiles?: GPUBuffer;
  private readonly reconstructPlanes: boolean;
  private readonly quickResolve: boolean;
  private readonly diskFilter: boolean;
  private readonly continueDisks: boolean;
  private readonly gameResolveEnabled: boolean;
  private readonly coverage?: SkyCoverage;
  private readonly movingCoverage?: SkyCoverage;
  private gameResolveActive = false;
  private gameResolvePipeline?: GPUComputePipeline;
  private metalPipeline?: ScenePipeline;
  private mirrorPipeline?: ScenePipeline;
  private hasMirror=false;
  private hasGloss=false;
  private hasLocalPolish=false;
  private hasNativePolish=false;
  private readonly refineMetal:boolean;
  private readonly weave:boolean;
  // Only bias base-color gradients when the temporal sampler can combine
  // subpixel observations. The cutout and lens paths use their own scale.
  public textureFootprint(jittered:boolean,lens:number){
    return this.weave && jittered && !lens && !this.hasRefractor && !this.hasSssMaterials ? .54 : 1;
  }
  private readonly opticalPass:boolean;
  private contactPipeline?: ScenePipeline;
  private larchGuide?: ScenePipeline;
  private larchTable?:GPUBuffer;
  private reflectionLinks?: GPUComputePipeline;
  private linkCount=0;
  private visibilityPipeline?: GPUComputePipeline;
  private additionalPipeline?:GPUComputePipeline;
  private additionalFilter?:GPUComputePipeline;
  private finiteGuide?: ScenePipeline;
  private finiteProject?: ScenePipeline;
  private finiteSample?: ScenePipeline;
  private finiteGather?: ScenePipeline;
  private finiteReceiver?: ScenePipeline;
  private readonly quadLights:boolean;
  private readonly sourceLanes:number;
  private countGlass?: ScenePipeline;
  private traceWindows?: ScenePipeline;
  private windowPipeline?: ScenePipeline;
  private opticalValid=false;
  // Opaque TLAS slots changed since the glass paths were captured.
  private opticalEdits=0;
  private opticalDepthKey=0;
  private readonly opticalProjection=new THREE.Matrix4();
  private readonly layerCoverage:boolean;
  private readonly reconstructLayers:boolean;
  private readonly resolveEconomy:boolean;
  private readonly receiverRate:boolean;
  private readonly localMotion:boolean;
  private readonly guideWindows:boolean;
  private usingSkyMoment=false;
  private readonly wideReach:boolean;
  private readonly opticalSweep:boolean;
  private readonly edgeHistory:boolean;
  private readonly fastSweep:boolean;
  private readonly refreshOnMove:boolean;
  private readonly localCaster:boolean;
  private readonly packedCaster:boolean;
  private readonly inspection?:LightingExperiment['inspection'];
  private changePipeline?:GPUComputePipeline;
  private changeTable?:GPUBuffer;
  private readonly nativeSun:boolean;
  private readonly reflectedField:boolean;
  private readonly pacedRefresh:boolean;
  private gameResolveUniform?: GPUBuffer;
  private readonly gameResolveData = new ArrayBuffer(48);
  private gameFrames = 0;
  private recoveringDisks = 0;
  private diskRecoveryRemaining = 0;
  private readonly onLightFrame?: LightingExperiment['onLightFrame'];
  private readonly relightDelta: boolean;
  private previousField?: GPUBuffer;
  private readonly mobileEnabled: boolean;
  private mobileCount = 0;
  private atrousPipeline!: GPUComputePipeline;
  private volumetricPipeline!: GPUComputePipeline;
  private readonly legacyTaa: ScenePipeline;
  private upscalerPreparation?: Promise<void>;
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
  private temporalUpscaler: PairedUpscaler | null = null;
  private upscalerDispW = 0;
  private upscalerDispH = 0;
  private nativeFootprints=false;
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
  private haloBits:GPUBuffer|null=null;
  private reactiveTex: GPUTexture | null = null;
  private sssTempTex: GPUTexture | null = null;
  private dofSrcTex: GPUTexture | null = null;
  private bloomTightTex: GPUTexture | null = null;
  private bloomTempTex: GPUTexture | null = null;
  private bloomWideTex: GPUTexture | null = null;

  public hasForwardAlpha=false;
  public overlayColor?:GPUTexture;
  private overlayPipeline?:GPURenderPipeline;
  private boundOverlay?:GPUTexture;
  private overlayBinding?:GPUBindGroup;
  private blendForwardAlpha(enc:GPUCommandEncoder,out:GPUTexture){
    const tex=this.overlayColor;
    if(!tex||!this.hasForwardAlpha)return;
    if(tex.width!==out.width||tex.height!==out.height)throw Error('Transparency buffer size');
    const d=this.device;
    if(!this.overlayPipeline){
      const module=d.createShaderModule({label:'Blended surfaces',code:"\n@group(0) @binding(0) var layer:texture_2d<f32>;\n@vertex fn triangle(@builtin(vertex_index) v:u32)->@builtin(position) vec4f{\n  let p=array<vec2f,3>(vec2f(-1.,-1.),vec2f(3.,-1.),vec2f(-1.,3.));\n  return vec4f(p[v],0.,1.);\n}\n@fragment fn color(@builtin(position) p:vec4f)->@location(0) vec4f{\n  return textureLoad(layer,vec2i(p.xy),0);\n}\n"});
      this.overlayPipeline=d.createRenderPipeline({
        label:'Blended surfaces',layout:'auto',vertex:{module,entryPoint:'triangle'},
        fragment:{module,entryPoint:'color',targets:[{format:'rgba16float',writeMask:7,
           blend:{color:{srcFactor:'one',dstFactor:'one-minus-src-alpha'},alpha:{}}}]}
      });
    }
    if(this.boundOverlay!==tex){
      this.boundOverlay=tex;
      this.overlayBinding=d.createBindGroup({layout:this.overlayPipeline.getBindGroupLayout(0),
         entries:[{binding:0,resource:this.getView(tex)}]});
    }
    const pass=enc.beginRenderPass({label:'Transparent over opaque',colorAttachments:[
      {view:this.getView(out),loadOp:'load',storeOp:'store'}]});
    pass.setPipeline(this.overlayPipeline);
    pass.setBindGroup(0,this.overlayBinding!);
    pass.draw(3);
    pass.end();
  }
  public finalLinearTex: GPUTexture | null = null;
  public finalRawGiTex: GPUTexture | null = null;
  public finalLinearThreeTex: THREE.ExternalTexture | null = null;
  public finalRawGiThreeTex: THREE.ExternalTexture | null = null;

  public bvhData: GpuSceneBvhData | null = null;
  private rasterSlots?:WeakMap<THREE.Object3D,number>;
  public readonly rasterSlot?: (obj:THREE.Object3D)=>number;
  public hashData: GaussianHashGridData | null = null;
  private l0Count = 0;
  private emissiveCount = 0;
  private atlasTexCount = 0;
  private hasRefractor=false;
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
  private prevSky = new THREE.Color();
  private prevSkyIntensity = -1;
  private scratchTmpPos = new THREE.Vector3();
  private scratchTmpFwd = new THREE.Vector3();
  private liveAfFocusZ = 1.2;
  private liveAfTargetZ = 1.2;
  private liveAfAperturePx = 0.0;
  private liveAfHits = 0;
  private afReadbackInFlight = false;
  private isDisposed = false;
  private scratchReconstructAb = new ArrayBuffer(304 + (MAX_TLAS_INSTANCES - 1) * DYN_MOTION_FLOATS * 4);
  private readonly packetTraversal:boolean;
  private scratchSurfelAb = new ArrayBuffer(3200+VISIT_BYTES);
  private readonly causticWords = new Uint32Array(2880 / 4);
  private readonly causticFloats = new Float32Array(this.causticWords.buffer);
  private readonly submittedCaustics = new Uint32Array(this.causticWords.length);
  private scratchTraceAb = new ArrayBuffer(4288+VISIT_BYTES+16+MAX_TLAS_INSTANCES*(SHADOW_BOUND_FLOATS+4)*4);
  private readonly transmissionSpheres = new Float32Array(this.scratchTraceAb,
    4288 + VISIT_BYTES + 16 + MAX_TLAS_INSTANCES * SHADOW_BOUND_FLOATS * 4);
  private scratchRestirAb = new ArrayBuffer(2752+VISIT_BYTES);
  private scratchTemporalAb = new ArrayBuffer(288+MAX_TLAS_INSTANCES*32);
  private readonly temporalBoxes = new Float32Array(this.scratchTemporalAb,288);
  private scratchAtrousAb = new ArrayBuffer(96);
  private readonly areaSources?:Float32Array;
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
    this.world.invalidateBindings();
  }

  private world: WorldTransport;
  private readonly cosineTrial: boolean;
  public get worldSupported() { return this.world.planned; }
  public fitsWorld(receivers: number) { return this.world.fits(receivers); }
  public get receiverCount() { return this.l0Count; }
  public get worldStatus() { return this.world.status; }
  constructor(device: GPUDevice, worldLighting = false, experiment?: LightingExperiment, initialScene?: THREE.Scene) {
    this.device = device;
    const field=fieldFeatures(experiment?.variant);
    this.cosineTrial=field.diagnostic;
    this.world = new WorldTransport(device, worldLighting && field.table, worldLighting && usesFastGather(experiment?.variant));
    this.profiler = new WebGPUTimestampProfiler(device, 36);

    if (UpscalerCore.isSupported(device)) {
      this.temporalUpscaler = new PairedUpscaler({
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

    const constants = lightingConstants(experiment);
    this.inspection=experiment?.inspection;
    this.weave=experiment?.variant==='prismWeave';
    if(usesAreaGuide(experiment?.variant))this.areaSources=new Float32Array(this.scratchAtrousAb,48,12);
    if(usesFieldChange(experiment?.variant)){
      this.changeTable=device.createBuffer({label:'Receiver relighting flags',size:HASH_TABLE_SIZE*4,
        usage:GPUBufferUsage.STORAGE});
    }
    this.pacedRefresh=usesPacedRefresh(experiment?.variant);
    if (usesRasterSlots(experiment?.variant)) {
      this.rasterSlot = obj => this.rasterSlots?.get(obj) ?? 0;
    }
    this.reconstructPlanes = experiment?.variant === 'candidate' || experiment?.variant === 'combined';
    this.relightDelta = experiment?.variant==='delta';
    const features=lightingFeatures(experiment?.variant);
    this.diskFilter = features.disk;
    this.continueDisks = features.recover;
    this.gameResolveEnabled=features.nativeResolve;
    this.packedCaster=usesPackedCaster(experiment?.variant);
    this.layerCoverage=usesLayerCoverage(experiment?.variant);
    this.reconstructLayers=usesReconstruction(experiment?.variant);
    this.edgeHistory=experiment?.variant==='prismHold'||experiment?.variant==='prismAnchor'||experiment?.variant==='prismTrack'||usesLightSlots(experiment?.variant);
    if(field.sky){
      const variant=experiment?.variant;
      const adaptive=!this.layerCoverage && (variant==='motion'||variant==='motionFast'||variant==='motionBox'||this.pacedRefresh||this.packedCaster);
      const depth=usesDepthCoverage(variant);
      const spread=variant==='solid'||variant==='solidT'||adaptive||this.layerCoverage;
      const fiber=variant==='fiber'||usesCone(variant);
      const depthCode=this.reconstructLayers
        ? [coverageGeometryWGSL, 'const useCrease = '+fiber+';',
           'const fitLayers = '+(variant==='prismThread'||variant==='prismAnchor'||variant==='prismDepth'||variant==='prismSpan'||usesInstanceMask(variant))+';',
           'const keepEdge = '+(variant==='prismSeatEdge')+';',
           'const guideLayers = '+this.weave+';',
           'const classifyLayers = '+usesFilament(variant)+';',
           coverageLayersWGSL,
           this.edgeHistory?edgeHistoryWGSL:'fn stableOutput(p:vec2i,size:vec2i,base:vec3f)->vec3f{return base;}',
           'const useCurrent = '+usesCurrentDetail(variant)+';',
           'const useLightLayer = '+(variant==='prismLamp'||variant==='prismWalk'||variant==='prismGame'||variant==='prismStride'||variant==='prismRun'||usesSurfaceTiming(variant))+';',
           'const useTransfer = '+(variant==='prismWalk')+';', creaseResolveWGSL,
           this.weave ? shadowTransferWGSL : 'fn temporalSun(p:vec2i, base:vec3f)->vec3f{return base;}',
           fiber ? ringDetailWGSL : 'fn surfaceDetail(p:vec2i, original:vec3f)->vec3f{return original;}',
           this.weave?reflectionBandWGSL:'fn bandResolve(p:vec2i,size:vec2i,base:vec3f)->vec3f{return base;}',
           layerResolveWGSL].join('\n')
        :[coverageGeometryWGSL,'const spread = '+spread+';','const onlyMoving = '+adaptive+';',
        'const protectGlass = '+this.layerCoverage+';',depthCoverageWGSL,coverageResolveWGSL].join('\n');
      const skyCode=[coverageGeometryWGSL,skyCoverageWGSL,coverageResolveWGSL].join('\n');
      this.coverage=depth && !adaptive
        ?new SkyCoverage(device,depthCode,variant==='facetT'||variant==='solidT'||this.layerCoverage,1,true,this.weave)
        :new SkyCoverage(device,skyCode,variant==='subpixel',variant==='sky16'?2:1);
      if(adaptive)this.movingCoverage=new SkyCoverage(device,depthCode,false,1,true);
    }
    if(this.gameResolveEnabled){
      this.gameResolveUniform=device.createBuffer({label:'Native history settings',size:48,
        usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
    }
    this.onLightFrame=experiment?.onLightFrame;
    this.quickResolve = features.resolve;
    this.mobileEnabled = features.mobile;
    const makeModule = (label: string, code: string) => {
      const module = device.createShaderModule({ label, code: constants + code });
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
    // The references below are compile-time disabled in ordinary runs. Keep
    // the extra storage, workgroup arrays and final pipeline out of them.
    const storeSource = this.world.directional ? directionalStoreWGSL :
      'fn storeDirectionalGather(idx:u32, lane:u32, rgb:vec3f) {}';
    const lookupSource = this.world.directional ? directionalLookupWGSL :
      'var<private> cedarLess:bool; var<private> driftPair:bool; var<private> driftQuad:bool; fn driftCross(q:vec2f)->vec2f{return fract(q+vec2f(.5,.25));}  fn driftOther(q:vec2f)->vec2f{return vec2f(1.-q.x,fract(q.y+.5));} var<private> qrPrior: vec4f; fn mobileSkyMoment(p:vec3f,n:vec3f,slot:u32)->vec4f{return vec4f(0.0);} fn directionalCorrection(p:vec3f, n:vec3f, u:vec2f, key:f32, shading:vec3f) -> vec4f { return vec4f(0.0); }';
    if (worldLighting && usesFieldReuse(experiment?.variant)) {
      this.directField = new DirectField(experiment?.variant === 'prismBank' || experiment?.variant === 'prismStore');
    }
    const mobileLookupWGSL = rigidGridWGSL + '\n' + mobileHelpersWGSL;
    const surfelModule = makeModule('Surfel lighting', [bvhCommonWGSL,instanceVisitsWGSL,sweptShadowWGSL,fieldBinding(!!this.directField),directFieldWGSL,updateSurfelWGSL,
      worldLighting ? [mobileLookupWGSL,worldTransportWGSL,storeSource].join('\n') : ''].join('\n'));
    const causticModule = makeModule('HybridCausticSplatsV9', [bvhCommonWGSL, causticGridWGSL, causticSplatsWGSL].join('\n'));
    const commonTrace = [bvhCommonWGSL, instanceVisitsWGSL, surfaceHitWGSL, traceDielectricWGSL, traversalStackWGSL, shadowBoundsWGSL, ''].join('\n');
    const windows=usesWindowVisibility(experiment?.variant);
    this.packetTraversal=usesVisitPacket(experiment?.variant);
    const slots=usesLightSlots(experiment?.variant);
    this.quadLights=usesQuadLights(experiment?.variant);
    this.sourceLanes=parallelSource(experiment?.variant)?8:1;
    const hull=usesHull(experiment?.variant);
    this.hullCapable=hull;
    const noHull='fn hullVisits(node:u32,q:vec3f,z:f32)->vec4u{return vec4u(0u);}';
    const glassModule = makeModule('GlassTransport', commonTrace + noHull+'\n'+pairedDiskWGSL+'\n'+mobileLookupWGSL+'\n'+glassTraceWGSL+(windows?'':'\nfn shareOptical(n:vec4f,p:vec4f,am:vec4f)->bool{return false;}\nfn diskVisibility(o:vec3f,d:vec3f,r:f32,lo:f32,hi:f32,solar:bool,first:bool)->f32{return -1.;}\n')+
      (slots?'\n'+additionalLightsWGSL:'')+(windows?'\n'+(experiment?.variant==='prismWeave'?lensVisibilityWGSL:usesOpticalShadow(experiment?.variant) && (experiment?.variant==='prismDiskEdge'||experiment?.variant==='prismLink')?coneVisibilityWGSL:
        'fn diskVisibility(o:vec3f,d:vec3f,r:f32,lo:f32,hi:f32,solar:bool,first:bool)->f32{return -1.0;}')+'\n'+windowVisibilityWGSL:''));
    const contacts=usesContactRays(experiment?.variant);
    if(contacts && usesSolarCache(experiment?.variant)) this.solar=new SunHistory();
    const contactQuery=this.solar?sunHistoryWGSL:
      'fn contactQuery(i:u32,p:vec3f,n:vec3f,gn:vec3f,o:vec3f,c:vec2i)->f32 { return nativeShadow(i,p,n,gn,o,c); }';
    this.resolveEconomy=usesResolveEconomy(experiment?.variant);
    this.receiverRate=usesReceiverRate(experiment?.variant);
    this.localMotion=usesLocalMotion(experiment?.variant);
    this.refineMetal=usesFilament(experiment?.variant);
    this.guideWindows=experiment?.variant==='prismLuster'||this.refineMetal;
    this.wideReach=experiment?.variant==='prismStride';
    this.fastSweep=experiment?.variant==='prismRun'||usesSurfaceTiming(experiment?.variant);
    this.opticalSweep=usesOpticalSweep(experiment?.variant);
    this.reflectedField=usesReflectedField(experiment?.variant);
    this.refreshOnMove=experiment?.variant==='propFresh';
    this.localCaster=usesCasterMask(experiment?.variant)&&!this.packedCaster;
    this.nativeSun=usesNativeSun(experiment?.variant);
    const edgeSource=this.nativeSun?nativeSunWGSL:
      'fn nativeSunMask(c:vec2i,p:vec4f)->u32{return 0u;} fn contactEstimate(c:vec2i)->vec3f{return vec3f(1.0);}';
    const packSource=this.packedCaster?[bvhCommonWGSL,sweptShadowWGSL,casterMaskWGSL,''].join('\n'):
      'fn casterMask(p:vec3f)->u32 {return 0u;}\n';
    const changeSource=this.changeTable?`
      @group(0) @binding(9) var<storage,read> requery: array<u32>;
      fn fieldMask(p:vec3f,n:vec3f)->u32{
        if(caster.hi.w<0.5){return 0u;}
        let size=caster.prefix[1].x;
        let b=hashCell4(vec3i(floor(p/size)),normalBucket6(n),caster.counts.z);
        return requery[b];
      }`:'fn fieldMask(p:vec3f,n:vec3f)->u32{return 0u;}';
    const casterSourceWGSL=casterSource(experiment?.variant,sweptShadowWGSL,casterMaskWGSL);
    const mirrors=usesMirrorDetail(experiment?.variant);
    this.opticalPass=usesOpticalPass(experiment?.variant);
    const freshSupport=this.opticalPass?`
      @group(0) @binding(23) var finishAlbedo: texture_2d<f32>;
      fn usesGlossMean(p:vec2i,r:f32)->bool{
        return r<0.55 && textureLoad(finishAlbedo,p,0).w>0.12;
      }
    `:'fn usesGlossMean(p:vec2i,r:f32)->bool{return qr_freshLobe && r<0.55;}';
    const traceModule = makeModule('Hybrid1BounceTraceV15', [commonTrace, sampleScheduleWGSL,
      stratifiedSampleWGSL, pairedDiskWGSL, scatteringWGSL, polishedMetalWGSL, hybridTraceWGSL, mobileLookupWGSL, adaptiveCacheWGSL,
      lookupSource,hull?sunHullWGSL:noHull,contacts?(this.weave?contactVisibilityWGSL:standardContactWGSL)+'\n'+contactQuery:'',edgeSource,casterSourceWGSL,
      reflectedFieldWGSL,mirrors?mirrorDetailWGSL:'',
      contacts?(usesCone(experiment?.variant)?coneVisibilityWGSL:
        'fn diskVisibility(o:vec3f,d:vec3f,r:f32,lo:f32,hi:f32,solar:bool,first:bool)->f32{return -1.0;}'):'',
      usesVisibilityPass(experiment?.variant)?primaryVisibilityWGSL:''].join('\n'));
    // Binding 11 is unused by the split lighting entry point, while legacy
    // TAA needs the previous frame there. Only specialize the split path.
    const refineVisibility = contacts ? `
      fn contactVisibility(c: vec2i, v: vec3f, split: bool) -> vec3f {
        if (!split || params.cfg.x<2u) { return v; }
        let tap = textureLoad(taaHistTex,c,0);
        if (tap.a<0.) {return v;}
        if (qr_footprint && tap.a>=2.0) { return resolveSun(c,tap,v); }
        return select(v,mix(v,tap.rgb,tap.a),tap.rgb>=vec3f(0.0));
      }` : 'fn contactVisibility(c: vec2i, v: vec3f, split: bool) -> vec3f { return v; }';
    const noMirror = 'fn loadMirrorDetail(c:vec2i,v:vec3f)->vec3f{return v;}';
    const readMirror=mirrors?`// Angular footprint for glossy surfaces. Vary the gather radius inversely
// with the observed rate of change of the reflected direction. Reject
// other surface keys, layers, and samples exceeding the normal cone.
// Integrate a compact area in the prefiltered optical scratch. Contiguous
// two-by-two footprints prevent periodic undersampling on long, nearly flat
// receivers. Reject bilinear footprints that mix layers. Color belongs to
// the demodulated reflected signal, without the primary BRDF or local lights.
fn legacyRayFloor(c:vec2i,m:vec4f,original:vec3f)->vec3f{
  let size=vec2i(textureDimensions(prevWorldPosTex));
  let key=textureLoad(geomNormTex,c,0).w;
  let wn=textureLoad(worldNormTex,c,0);
  let P=textureLoad(worldPosTex,c,0).xyz;
  let z=-m.a-2.;
  let pixel=max(.00001,z/f32(size.y));
  let alpha=max(.003,wn.w*wn.w);
  let inv=1./vec2f(size);
  let scale=1./(alpha*alpha);
  let slope=.48*scale;
  let gain=.16;
  let y=vec3f(.2126,.7152,.0722);
  var signal=vec4f(m.rgb,1.)*(.46/(1.+gain*dot(m.rgb,y)));
  const extent=3;
  for(var j=-extent;j<extent;j++){
    for(var i=-extent;i<extent;i++){
      let lo=c+2*vec2i(i,j)+vec2i(i32(i<0),i32(j<0));
      if(any(lo<vec2i(0))||any(lo+1>=size)){continue;}
      let tap=lo+vec2i(i32(i<0),i32(j<0));
      let v=textureSampleLevel(prevWorldPosTex,envSampler,vec2f(lo+1)*inv,0.);
      if(v.w>=-2.||textureLoad(geomNormTex,tap,0).w!=key){continue;}
      let norm=textureLoad(worldNormTex,tap,0);
      if(abs(norm.w-wn.w)>.06){continue;}
      let delta=textureLoad(worldPosTex,tap,0).xyz-P;
      let off=vec2f(lo-c)+.5;
      let r2=dot(off,off);
      if(abs(dot(delta,norm.xyz+wn.xyz))>pixel*(1.+.15*sqrt(r2))){continue;}
      if(abs(v.w-m.w)>.009+pixel*(2.+sqrt(r2))*3.){continue;}
      let g=wn.xyz-norm.xyz;
      let d=dot(g,g)*slope;
      let w=1./(1.+d+.016*r2);
      signal+=vec4f(v.rgb,1.)*(w*w/(1.+gain*dot(v.rgb,y)));
    }
  }
  return signal.rgb/signal.w;
}

fn rayFloor(c:vec2i,m:vec4f,original:vec3f)->vec3f{
  let size=vec2i(textureDimensions(prevWorldPosTex));
  let key=textureLoad(geomNormTex,c,0).w;
  let wn=textureLoad(worldNormTex,c,0);
  let P=textureLoad(worldPosTex,c,0).xyz;
  let z=-m.a-2.;
  let pixel=max(.00001,z/f32(size.y));
  let alpha=max(.003,wn.w*wn.w);
  let inv=1./vec2f(size);
  let scale=1./(alpha*alpha);
  let slope=.48*scale;
  if(params.cameraPos.w<.5 || (u32(params.reflections.w)&1024u)==0u){return legacyRayFloor(c,m,original);}

  let axis=array<vec2f,8>(vec2f(-6.33333333,0.60000000),vec2f(-4.42857143,1.40000000),vec2f(-2.50000000,2.00000000),vec2f(-0.66666667,1.50000000),vec2f(0.66666667,1.50000000),vec2f(2.50000000,2.00000000),vec2f(4.42857143,1.40000000),vec2f(6.33333333,0.60000000));
   var signal=vec4f(0.);
   for(var j=0;j<8;j++){
     let y=axis[j];
     for(var i=0;i<8;i+=2){
{let x=axis[i+0];
       let shift=vec2f(x.x,y.x);
      let off=vec2i(round(shift));
      let p=c+off;
      let v=textureSampleLevel(prevWorldPosTex,envSampler,(vec2f(c)+.5+shift)*inv,0.);
      let id=textureLoad(geomNormTex,p,0).w;
      let norm=textureLoad(worldNormTex,p,0);
      let delta=textureLoad(worldPosTex,p,0).xyz-P;
      let rad=length(shift);
      let reject=any(p<vec2i(0)) || any(p>=size) || v.w>=-2. ||
         abs(v.w-m.w)>.009+pixel*(2.+rad)*3. || id!=key ||
         abs(norm.w-wn.w)>.06 || abs(dot(delta,norm.xyz+wn.xyz))>pixel*(1.+.15*rad);
      let g=wn.xyz-norm.xyz;
      let w=1./(1.+dot(g,g)*slope);
      signal+=select(vec4f(v.rgb,1.)*(x.y*y.y*w*w/(1.+.095*dot(v.rgb,vec3f(.2126,.7152,.0722)))),vec4f(0.),reject);}
{let x=axis[i+1];
       let shift=vec2f(x.x,y.x);
      let off=vec2i(round(shift));
      let p=c+off;
      let v=textureSampleLevel(prevWorldPosTex,envSampler,(vec2f(c)+.5+shift)*inv,0.);
      let id=textureLoad(geomNormTex,p,0).w;
      let norm=textureLoad(worldNormTex,p,0);
      let delta=textureLoad(worldPosTex,p,0).xyz-P;
      let rad=length(shift);
      let reject=any(p<vec2i(0)) || any(p>=size) || v.w>=-2. ||
         abs(v.w-m.w)>.009+pixel*(2.+rad)*3. || id!=key ||
         abs(norm.w-wn.w)>.06 || abs(dot(delta,norm.xyz+wn.xyz))>pixel*(1.+.15*rad);
      let g=wn.xyz-norm.xyz;
      let w=1./(1.+dot(g,g)*slope);
      signal+=select(vec4f(v.rgb,1.)*(x.y*y.y*w*w/(1.+.095*dot(v.rgb,vec3f(.2126,.7152,.0722)))),vec4f(0.),reject);}
    }
  }
  if(signal.w<.01){return m.rgb;}
  return signal.rgb/signal.w;
}
// Map an angular lobe into screen space using the inverse square root
// of the full normal metric. A separate eigenaxis for each curvature
// keeps anisotropy on inclined cylinders. Clamp the geometric footprint
// where the first-order model of the surface becomes unreliable.
fn rayDelta(p:vec2i,n:vec3f,d:vec2i,limit:vec2i)->vec3f{
  let a=textureLoad(worldNormTex,min(p+d,limit),0).xyz-n;
  let b=n-textureLoad(worldNormTex,max(p-d,vec2i(0)),0).xyz;
  let x=dot(a,a);
  let y=dot(b,b);
  if(max(x,y)<2.4*min(x,y)){return .5*(a+b);}
  return select(b,a,x<y);
}
fn angularOnly(c:vec2i,m:vec4f,original:vec3f)->vec3f{
  let limit=vec2i(textureDimensions(prevWorldPosTex))-1;
  let key=textureLoad(geomNormTex,c,0).w;
  let wn=textureLoad(worldNormTex,c,0);
  let P=textureLoad(worldPosTex,c,0).xyz;
  let depth=-m.a-2.;
  let pixel=max(.00001,depth/f32(limit.y+1));
  let alpha=max(.003,wn.w*wn.w);
  let gx=rayDelta(c,wn.xyz,vec2i(1,0),limit)/alpha;
  let gy=rayDelta(c,wn.xyz,vec2i(0,1),limit)/alpha;
  let xx=dot(gx,gx)+.025;
  let yy=dot(gy,gy)+.025;
  let xy=dot(gx,gy);
  if(max(xx,yy)<0.51){return rayFloor(c,m,original);}
  let det=sqrt(max(.000625,xx*yy-xy*xy));
  let factor=1.08/(det*sqrt(xx+yy+2.*det));
  let S=mat2x2f(yy+det,-xy,-xy,xx+det)*factor;
  let K=S*S+mat2x2f(0.29,0.,0.,0.29);
  let detK=sqrt(max(.001,K[0].x*K[1].y-K[0].y*K[1].x));
  let B=(K+mat2x2f(detK,0.,0.,detK))*inverseSqrt(K[0].x+K[1].y+2.*detK);
  var signal=vec4f(0.);
  const sampleCount=25u;
  let disk=array<vec3f,25>(
    vec3f(0.00000000,0.00000000,1.00000000),
    vec3f(0.551944494,0.259725362,0.864840925),
    vec3f(-0.0764532760,0.605189979,0.864840925),
    vec3f(-0.599195242,0.114302605,0.864840925),
    vec3f(-0.293869734,-0.534547091,0.864840925),
    vec3f(0.417573720,-0.444670856,0.864840925),
    vec3f(-1.19667339,0.602970004,0.570076048),
    vec3f(-1.27254009,-0.419811666,0.570076048),
    vec3f(-0.602970004,-1.19667339,0.570076048),
    vec3f(0.419811666,-1.27254009,0.570076048),
    vec3f(1.19667339,-0.602970004,0.570076048),
    vec3f(1.27254009,0.419811666,0.570076048),
    vec3f(0.602970004,1.19667339,0.570076048),
    vec3f(-0.419811666,1.27254009,0.570076048),
    vec3f(0.674763441,-2.28234410,0.295941353),
    vec3f(1.80157554,-1.55522525,0.295941353),
    vec3f(2.35640001,-0.334333539,0.295941353),
    vec3f(2.16308427,0.992706776,0.295941353),
    vec3f(1.28300440,2.00456977,0.295941353),
    vec3f(-0.00442018081,2.37999582,0.295941353),
    vec3f(-1.29044139,1.99979019,0.295941353),
    vec3f(-2.16675663,0.984665275,0.295941353),
    vec3f(-2.35514188,-0.343083918,0.295941353),
    vec3f(-1.79578626,-1.56190646,0.295941353),
    vec3f(-0.666281223,-2.28483462,0.295941353));
  for(var i=0u;i<sampleCount;i++){
    let rad=disk[i];
    let shift=B*rad.xy;
    let off=vec2i(round(shift));
    let tap=c+off;
    if(any(tap<vec2i(0)) || any(tap>limit)){continue;}
    var z=textureLoad(prevWorldPosTex,tap,0);
    if(z.a>=-2. || textureLoad(geomNormTex,tap,0).w!=key){continue;}
    let other=textureLoad(worldNormTex,tap,0);
    if(abs(wn.w-other.w)>.06){continue;}
    let delta=textureLoad(worldPosTex,tap,0).xyz-P;
    if(abs(dot(delta,wn.xyz+other.xyz))>pixel*(1.+.15*length(vec2f(off)))){continue;}

    let loc=clamp(vec2f(c)+shift,vec2f(0.),vec2f(limit));
    let sm=textureSampleLevel(prevWorldPosTex,envSampler,(loc+.5)/vec2f(limit+1),0.);
    if(abs(sm.w-z.w)<.006+depth*.003){z=sm;}
    let bend=wn.xyz-other.xyz;
    let lag=dot(bend,bend)/(alpha*alpha);
    let w=rad.z/(1.+.28*lag);
    signal+=vec4f(z.rgb,1.)*(w/(1.+.14*dot(z.rgb,vec3f(.2126,.7152,.0722))));
  }
  if(signal.w<.025){return m.rgb;}
  return signal.rgb/signal.w;
}

fn beamGather(c:vec2i,m:vec4f,original:vec3f)->vec3f{
  let limit=vec2i(textureDimensions(prevWorldPosTex))-1;
  let key=textureLoad(geomNormTex,c,0).w;
  let wn=textureLoad(worldNormTex,c,0);
  let P=textureLoad(worldPosTex,c,0).xyz;
  let depth=-m.a-2.;
  let pixel=max(.00001,depth/f32(limit.y+1));
  let alpha=max(.003,wn.w*wn.w);
  let gx=rayDelta(c,wn.xyz,vec2i(1,0),limit)/alpha;
  let gy=rayDelta(c,wn.xyz,vec2i(0,1),limit)/alpha;
  let xx=dot(gx,gx)+.025;
  let yy=dot(gy,gy)+.025;
  let xy=dot(gx,gy);

  let angular=angularOnly(c,m,original);
  let steep=max(xx,yy);
  let allowed=pixel*40.+.015;
  if(steep>=0.1540000 && steep<1.3780000 && xx*yy-xy*xy<0.2150000 && all(c>=vec2i(5)) && all(c<=limit-vec2i(5)) &&
        abs(textureLoad(prevWorldPosTex,c+vec2i(5,0),0).a-m.a)<allowed &&
         abs(textureLoad(prevWorldPosTex,c+vec2i(-5,0),0).a-m.a)<allowed &&
         abs(textureLoad(prevWorldPosTex,c+vec2i(0,5),0).a-m.a)<allowed &&
         abs(textureLoad(prevWorldPosTex,c+vec2i(0,-5),0).a-m.a)<allowed &&
         abs(textureLoad(prevWorldPosTex,c+vec2i(5,5),0).a-m.a)<allowed &&
         abs(textureLoad(prevWorldPosTex,c+vec2i(5,-5),0).a-m.a)<allowed &&
         abs(textureLoad(prevWorldPosTex,c+vec2i(-5,5),0).a-m.a)<allowed &&
         abs(textureLoad(prevWorldPosTex,c+vec2i(-5,-5),0).a-m.a)<allowed){
     let axis=array<f32,9>(0.6858666,0.8088813,0.9100388,0.9767085,1.0000000,0.9767085,0.9100388,0.8088813,0.6858666);
     let scale=(0.2390000+0.0000000*smoothstep(.35,1.0,steep))/(alpha*alpha);
     var total=vec4f(0.);
     for(var j=-4;j<=4;j++){
       let wy=axis[j+4];
       for(var q=1;q<=4;q++){
         {
        let x=q;
        let p=c+vec2i(x,j);
        let z=textureLoad(prevWorldPosTex,p,0);
        let other=textureLoad(worldNormTex,p,0);
        let key2=textureLoad(geomNormTex,p,0).w;
        let r2=f32(x*x+j*j);
        let delta=textureLoad(worldPosTex,p,0).xyz-P;
        let ok=abs(dot(delta,other.xyz+wn.xyz))<=pixel*(1.+.18*sqrt(r2));
        let visible=key2==key && z.a< -2. && abs(other.w-wn.w)<=.06 && ok;
        let g=other.xyz-wn.xyz;
        let w=1./(1.+dot(g,g)*scale);
        let weight=axis[x+4]*wy*w*w/(1.+dot(z.rgb,vec3f(.2126,.7152,.0722))*0.0870000);
        total+=select(vec4f(0.),vec4f(z.rgb,1.)*weight,visible);
      }
         {
        let x=-q;
        let p=c+vec2i(x,j);
        let z=textureLoad(prevWorldPosTex,p,0);
        let other=textureLoad(worldNormTex,p,0);
        let key2=textureLoad(geomNormTex,p,0).w;
        let r2=f32(x*x+j*j);
        let delta=textureLoad(worldPosTex,p,0).xyz-P;
        let ok=abs(dot(delta,other.xyz+wn.xyz))<=pixel*(1.+.18*sqrt(r2));
        let visible=key2==key && z.a< -2. && abs(other.w-wn.w)<=.06 && ok;
        let g=other.xyz-wn.xyz;
        let w=1./(1.+dot(g,g)*scale);
        let weight=axis[x+4]*wy*w*w/(1.+dot(z.rgb,vec3f(.2126,.7152,.0722))*0.0870000);
        total+=select(vec4f(0.),vec4f(z.rgb,1.)*weight,visible);
      }
       }
       {
        let x=0;
        let p=c+vec2i(x,j);
        let z=textureLoad(prevWorldPosTex,p,0);
        let other=textureLoad(worldNormTex,p,0);
        let key2=textureLoad(geomNormTex,p,0).w;
        let r2=f32(x*x+j*j);
        let delta=textureLoad(worldPosTex,p,0).xyz-P;
        let ok=abs(dot(delta,other.xyz+wn.xyz))<=pixel*(1.+.18*sqrt(r2));
        let visible=key2==key && z.a< -2. && abs(other.w-wn.w)<=.06 && ok;
        let g=other.xyz-wn.xyz;
        let w=1./(1.+dot(g,g)*scale);
        let weight=axis[x+4]*wy*w*w/(1.+dot(z.rgb,vec3f(.2126,.7152,.0722))*0.0870000);
        total+=select(vec4f(0.),vec4f(z.rgb,1.)*weight,visible);
      }
     }
     if(total.w>.001){return mix(angular,total.rgb/total.w,mix(select(.39,.31,steep>=.51),1.,1.-smoothstep(.0,.24,abs(steep-.51))));}
  }
  return angular;
}
// One ray per native glossy pixel. Pair adjacent samples on either side
// of the center so each texel in the 13x13 footprint contributes once.
// The singleton center row/column has half the mass of a bilinear pair.
fn glossFootprint(c:vec2i,m:vec4f)->vec3f{
  let size=vec2i(textureDimensions(prevWorldPosTex));
  let inv=1./vec2f(size);
  let key=textureLoad(geomNormTex,c,0).w;
  let wn=textureLoad(worldNormTex,c,0);
  let origin=textureLoad(worldPosTex,c,0).xyz;
  let pixel=max(.00001,(-m.a-2.)*inv.y);
  let alpha=max(.003,wn.w*wn.w);
  let slope=.26/(alpha*alpha);
  var sum=vec4f(0.);
  for(var y=-3;y<=3;y++){
    for(var x=-3;x<=3;x++){
      let pair=vec2i(x,y);
      let lo=2*pair-vec2i(pair>vec2i(0));
      let upper=lo+vec2i(pair!=vec2i(0));
      let offset=.5*vec2f(lo+upper);
      let uv=(vec2f(c)+.5+offset)*inv;
      let sample=textureSampleLevel(prevWorldPosTex,envSampler,uv,0.);
      let tap=c+lo+vec2i(pair<vec2i(0));
      let nn=textureLoad(worldNormTex,tap,0);
      let delta=textureLoad(worldPosTex,tap,0).xyz-origin;
      let visible=all(c+lo>=vec2i(0)) && all(c+upper<size) &&
        abs(sample.w-m.w)<.008+pixel*22. && abs(nn.w-wn.w)<.095 &&
        textureLoad(geomNormTex,tap,0).w==key &&
        abs(dot(delta,nn.xyz+wn.xyz))<=pixel*2.2;
      let dn=wn.xyz-nn.xyz;
      let w=1./(1.+dot(dn,dn)*slope+.014*dot(offset,offset));
      let mass=select(1.,.5,x==0)*select(1.,.5,y==0);
      let weight=mass*w*w/(1.+.095*dot(sample.rgb,vec3f(.2126,.7152,.0722)));
      sum+=select(vec4f(0.),vec4f(sample.rgb,1.)*weight,visible);
    }
  }
  // Keep a valid local reflection on isolated slivers and silhouettes.
  let center=mix(.55,0.,smoothstep(.045,.85,sum.w));
  return (sum.rgb+m.rgb*center)/(sum.w+center);
}
fn loadMirrorDetail(c:vec2i,v:vec3f)->vec3f{
      let m=textureLoad(prevWorldPosTex,c,0);
      // The negative depth tag identifies a curved metal sample. It cannot
      // mix with a mirror (-1), an unretraced pixel (0) or a different layer.
      if(qr_filament && m.a < -2.0){
        if((u32(params.reflections.w)&2048u)!=0u){return glossFootprint(c,m);}
        if((u32(params.reflections.w)&1024u)!=0u){
          let filtered=beamGather(c,m,v);
          if(filtered.x>=0.){return filtered;}
        }
        let z=-m.a-2.;
        var acc=vec4f(0.);
        for(var j=-1;j<=1;j++){
          for(var i=-1;i<=1;i++){
            let tap=c+vec2i(i,j);
            if(any(tap<vec2i(0)) || any(tap>=vec2i(textureDimensions(prevWorldPosTex)))){continue;}
            let t=textureLoad(prevWorldPosTex,tap,0);
            if(abs(t.a-m.a)>max(.004,z*.014)){continue;}
            let w=exp2(-.40*f32(i*i+j*j))/(1.+.18*dot(t.rgb,vec3f(.2126,.7152,.0722)));
            acc+=vec4f(t.rgb,1.)*w;
          }
        }
        return acc.rgb/max(acc.w,.00001);
      }
      // Retain some subpixel coverage on the newly sampled boundary.
      let edge=select(m.rgb,mix(m.rgb,v,.25),qr_prismAA || qr_prismEmitter || qr_motionPath);
      return select(v,edge,m.a<0.0);
    }` : noMirror;
    // Binding 13 holds previous normals only in the legacy entry point.
    const moreLight=slots?'fn additionalAt(p:vec2i)->vec4f{return textureLoad(prevGeomNormTex,p,0);}':
      'fn additionalAt(p:vec2i)->vec4f{return vec4f(1.,1.,1.,1023.);}';
    // Split lighting reuses slot 12 for filterable mirror detail. Legacy
    // reprojection binds rgba32float positions there. Even a runtime branch
    // guarded by 'split' makes WebGPU infer a filtering sampler for it.
    const assembleTaa = (mirror: string) => makeModule('HybridUpsampleTaaV10',
      [bvhCommonWGSL, scatteringWGSL, polishedMetalWGSL, finiteGlossWGSL, causticGridWGSL, upsampleTaaWGSL, moreLight,
       mirror, refineVisibility, casterSourceWGSL, contacts ? resolveSunWGSL : ''].join('\n'));
    const taaModule = assembleTaa(readMirror);
    const legacyModule = mirrors ? assembleTaa(noMirror) : taaModule;
    const bloomModule = makeModule('HybridOpticalBloomV20', opticalBloomWGSL);
    const particleRenderModule = makeModule('HybridParticleRenderV21', particleRenderWGSL);

    // The native shadow passes are mutually exclusive at draw time. Keep the
    // alternate descriptors available for edits without compiling both upfront.
    if (mirrors) this.mirrorPipeline = new ScenePipeline(device, 'Reflected edges', traceModule, 'mirrorDetail');
    if (this.refineMetal) this.metalPipeline = new ScenePipeline(device, 'Metal footprint',
      makeModule('MetalFootprint', metalResolveWGSL), 'metalResolve');
    if (windows) {
      this.countGlass = new ScenePipeline(device, 'Visible glass area', glassModule, 'countOptical');
      this.traceWindows = new ScenePipeline(device, 'Native refraction', glassModule, 'traceWindows');
      this.windowPipeline = new ScenePipeline(device, 'Sun transmittance', glassModule, 'windowVisibility');
      if (slots) {
        this.finiteGuide = new ScenePipeline(device, 'Classify disk receivers', glassModule, 'finiteGuide');
        this.finiteProject = new ScenePipeline(device, 'Project opaque disks', glassModule, 'finiteProject');
        this.finiteSample = new ScenePipeline(device, 'Sample through glass', glassModule, 'finiteSample');
        this.finiteGather = new ScenePipeline(device, 'Gather disk visibility', glassModule, 'finiteGather');
        this.finiteReceiver = new ScenePipeline(device, 'Disk reconstruction', glassModule, 'finiteReceiver');
      }
    }
    if (contacts) {
      this.contactPipeline = new ScenePipeline(device, 'Native contact visibility', traceModule, 'mainContact');
      if (this.weave) {
        this.larchGuide = new ScenePipeline(device, 'Classify shadow receivers', traceModule, 'larchGuide');
      }
    }
    if (hull) this.fitPipeline = new ScenePipeline(device, 'Fit sun hulls', traceModule, 'fitHulls');
    this.causticTracePipeline = new ScenePipeline(device, 'HybridCausticTraceV9', causticModule, 'traceCaustics');
    this.causticResolvePipeline = new ScenePipeline(device, 'HybridCausticResolveV9', causticModule, 'resolveCaustics');

    const pair = (constants?: Record<string, number>): [ScenePipeline, ScenePipeline] => [
      new ScenePipeline(device, 'Trace reflections', traceModule, 'tracePhase', { ...constants, traceGloss: 1 }),
      new ScenePipeline(device, 'Trace lighting', traceModule, 'tracePhase', constants)
    ];
    this.traceFull = pair();
    this.traceOpaque = this.weave ? pair({ opaqueBounceOnly: 1 }) : this.traceFull;
    this.glass = new ScenePipeline(device, 'TraceGlass', glassModule, 'main');
    this.legacyTaa = new ScenePipeline(device, 'HybridUpsampleTaaV10', legacyModule, 'main');

    // With a complete scene, start both trace stages before the BVH build.
    // An asynchronous load can add or remove glass. Give the upload a
    // chance to select the pair while the shared passes compile.
    let likelyGlass = !this.weave;
    if (!likelyGlass) initialScene?.traverseVisible(obj => {
      if (likelyGlass || !(obj as THREE.Mesh).isMesh) return;
      const m = (obj as THREE.Mesh).material;
      likelyGlass = (Array.isArray(m) ? m : [m]).some(mat =>
        (mat as THREE.MeshPhysicalMaterial)?.transmission > 0.05);
    });
    const initialPair = likelyGlass ? this.traceFull : this.traceOpaque;
    const initialPaths = this.weave && !initialScene ? Promise.resolve() : Promise.all([
      initialPair[0].prepare(), initialPair[1].prepare(),
      likelyGlass ? this.glass.prepare() : undefined,
      this.weave ? undefined : this.legacyTaa.prepare(),
    ]);
    this.ready = Promise.all([
      makePipeAsync('AdaptiveRaySchedule', [bvhCommonWGSL,sweptShadowWGSL,sampleScheduleWGSL,adaptiveScheduleWGSL].join('\n')),
      makePipeAsync('HybridDepthPos32V5', packSource+changeSource+'\n'+reconstructPos32WGSL),
      device.createComputePipelineAsync({label:'Surfel sources', layout:'auto', compute:{module:surfelModule,entryPoint:'main'}}),
      makePipeAsync('HybridRestirGiV9', [bvhCommonWGSL,instanceVisitsWGSL,traversalStackWGSL,sampleScheduleWGSL,restirGiWGSL].join('\n')),
      makePipeAsync('HybridSvgfTemporalV9', bvhCommonWGSL + '\n' + casterSourceWGSL + freshSupport + '\n' + rigidGridWGSL + '\n' + svgfTemporalWGSL),
      makePipeAsync('HybridSvgfAtrousV5', svgfAtrousWGSL),
      makePipeAsync('HybridVolumetricFogV9', bvhCommonWGSL + '\n' + volumetricFogWGSL),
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
      initialPaths,
      worldLighting ? this.world.init(surfelModule) : Promise.resolve(),
      this.reconstructPlanes ? makePipeAsync('Diffuse footprints',diffuseTilesWGSL).then(p=>{ this.tilePipeline=p; }) : Promise.resolve(),
      this.gameResolveEnabled ? makePipeAsync('Native history',gameResolveWGSL).then(p=>{this.gameResolvePipeline=p;}) : Promise.resolve(),
      this.coverage?.ready ?? Promise.resolve(),
      this.movingCoverage?.ready ?? Promise.resolve(),
      this.changeTable ? makePipeAsync('Irradiance changes',bvhCommonWGSL+'\n'+fieldChangeWGSL)
        .then(p=>{this.changePipeline=p;}) : Promise.resolve(),
      // In dynamic mode prepareScenePipelines queues these after the mesh upload.
      this.weave ? undefined : this.prepareMaterialPasses(true),
      slots ? device.createComputePipelineAsync({label:'Additional emitters',layout:'auto',
        compute:{module:glassModule,entryPoint:this.quadLights?'additionalQuad':'additionalVisibility'}}).then(p=>{this.additionalPipeline=p;}) : Promise.resolve(),
      slots ? device.createComputePipelineAsync({label:'Additional receiver',layout:'auto',
        compute:{module:glassModule,entryPoint:'additionalReceiver'}}).then(p=>{this.additionalFilter=p;}) : Promise.resolve(),
      worldLighting && this.world.directional ? device.createComputePipelineAsync({
       label:'Directional reflection integration',layout:'auto',compute:{module:surfelModule,entryPoint:'filterReflection'}
      }).then(p=>{this.reflectionLinks=p}) : Promise.resolve(),
      usesVisibilityPass(experiment?.variant) ? device.createComputePipelineAsync({label:'Primary visibility',layout:'auto',
        compute:{module:traceModule,entryPoint:'visibilityPass'}}).then(p=>{this.visibilityPipeline=p;}) : Promise.resolve(),
    ]).then((pipes) => {
      [
        this.schedulePipeline,
        this.reconstructPipeline,
        this.surfelPipeline,
        this.restirPipeline,
        this.temporalPipeline,
        this.atrousPipeline,
        this.volumetricPipeline,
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
    this.surfelUniformBuf = device.createBuffer({ size: this.scratchSurfelAb.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.causticUniformBuf = device.createBuffer({ size: this.causticWords.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.traceUniformBuf = device.createBuffer({ size: this.scratchTraceAb.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.restirUniformBuf = device.createBuffer({ size: this.scratchRestirAb.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.temporalUniformBuf = device.createBuffer({ size: this.scratchTemporalAb.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.atrousUniformBufs = [0, 1, 2].map(() =>
      device.createBuffer({ size: this.scratchAtrousAb.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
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
    if(this.gameResolveActive)return this.gameResolvePipeline!==undefined;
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

  /** Fill idle compiler time during a long asset download. Scene upload
   * still selects the actual trace pair, even if glass arrives later. */
  public async prepareOpaqueTraces(): Promise<void> {
    await Promise.all(this.traceOpaque.map(pass => pass.prepare()));
  }

  private tracePair() { return this.hasTransmissive ? this.traceFull : this.traceOpaque; }

  private async prepareMaterialPasses(allMaterials: boolean): Promise<void> {
    // Match the draw branches. A light edit can change the number of shadow
    // rays or activate caustics, so prepare every pass the materials can use.
    const glass = allMaterials || this.hasTransmissive;
    const contacts = allMaterials || !this.hasTransmissive || !this.windowPipeline;
    const reflect = allMaterials || this.hasMirror || this.hasGloss || this.hasLocalPolish;
    await Promise.all([
      ...(glass ? [this.countGlass, this.traceWindows, this.windowPipeline, this.finiteGuide,
        this.finiteProject, this.finiteSample, this.finiteGather, this.finiteReceiver] : []),
      ...(allMaterials || this.hasRefractor ? [this.causticTracePipeline, this.causticResolvePipeline] : []),
      ...(contacts ? [this.contactPipeline, this.larchGuide, this.fitPipeline] : []),
      reflect ? this.mirrorPipeline : undefined,
      allMaterials || this.hasGloss ? this.metalPipeline : undefined,
    ].map(pass => pass?.prepare()));
  }

  /** Wait for reconstruction and any material variants selected by a dynamic upload. */
  public async prepareScenePipelines(mode: UpscaleMode, allMaterials = false): Promise<void> {
    // setSize starts reconstruction separately from the common pipelines.
    // If it finishes after the first draw, the fallback grid and jitter
    // change mid-frame sequence and invalidate the accumulated history.
    const reconstruction = mode === 'legacy-taa' || mode === 'off' || !this.temporalUpscaler
      ? this.legacyTaa.prepare() : this.upscalerPreparation;
    if (!this.weave) return reconstruction;
    const traces = allMaterials ? [...this.traceOpaque, ...this.traceFull] : this.tracePair();
    await Promise.all([
      ...traces.map(pass => pass.prepare()),
      allMaterials || this.hasTransmissive ? this.glass.prepare() : undefined,
      this.prepareMaterialPasses(allMaterials),
      reconstruction,
    ]);
  }

  private useNativeSamples(mode:UpscaleMode,lensRadius:number):boolean {
    // Masked coverage already evaluates UV and discard at each of four
    // sample positions. A cutout elsewhere in the scene should not jitter
    // every primary ray or invalidate paths through unrelated glass.
    // Fractional opacity still uses the paired temporal samples below.
    return !!(!this.coverage?.hasBlendedMasks && this.weave && mode==='dlaa' && lensRadius===0 &&
      (!this.hasTransmissive || this.layerCoverage) && !this.hasSssMaterials && this.coverage?.hasDepthLayers);
  }

  // Temporal upscaling, particles and the forward overlay require hardware
  // depth. Use view-linear depth only when the native resolve owns every read.
  public useLinearDepth(camera:THREE.PerspectiveCamera,settings:HybridPtSettings):boolean {
    return this.useNativeSamples(settings.upscaleMode??'legacy-taa',settings.lensRadius??0) &&
      !this.hasForwardAlpha && (settings.particleMode??'off')==='off' &&
      camera.isPerspectiveCamera && !camera.reversedDepth && Number.isFinite(camera.far) && camera.far>0;
  }

  /** Compile during asset loading so the first frames use the final trace grid. */
  public prepareUpscaler(dW: number, dH: number, mode: UpscaleMode, lensRadius=0): void {
    this.selectGameResolve(mode,lensRadius);
    if(this.gameResolveActive)return;
    if (!this.temporalUpscaler || mode === 'off' || mode === 'legacy-taa') return;
    const desired = getUpscaleRenderSize(dW, dH, mode);
    const centered=this.useNativeSamples(mode,lensRadius);
    if (
      centered!==this.nativeFootprints || this.upscalerDispW !== dW ||
      this.upscalerDispH !== dH ||
      this.upscalerRenW !== desired.width ||
      this.upscalerRenH !== desired.height
    ) {
      this.nativeFootprints=centered;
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
        jitter: !centered,
      });
      this.invalidateBindGroups();
      this.forceResetHistory = true;
      if (!this.temporalUpscaler.isReady) {
        this.upscalerReady = false;
        const gen = ++this.upscalerPrepGen;
        this.upscalerPreparation = this.temporalUpscaler.prepare().then(() => {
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

  private selectGameResolve(mode:UpscaleMode,lensRadius:number){
    const active=usesGameResolve(this.gameResolveEnabled,mode,lensRadius);
    if(active!==this.gameResolveActive){
      this.gameResolveActive=active;
      // The native path borrows the existing pair of full-sized temporal
      // targets. The preset lens owns the same pair on its separate path.
      this.resetHistory();
    }
  }

  /**
   * V52 Decoupled Frame Preparation: configures @pmndrs/upscaler/core for (D, R) and returns exact
   * per-frame subpixel jitter. When the upscaler is compiling on the first 1-2 frames, keeps R = D cleanly!
   */
  public beginHybridFrame(
    displayW: number,
    displayH: number,
    mode: UpscaleMode,
    lensRadius=0
  ): { renderW: number; renderH: number; jx: number; jy: number; useViewOffset: boolean } {
    this.activeUpscaleMode = mode;
    const dW = Math.max(2, Math.floor(displayW));
    const dH = Math.max(2, Math.floor(displayH));
    this.selectGameResolve(mode,lensRadius);
    if(this.gameResolveActive){
      const [jx,jy]=displayJitter[this.gameFrames%displayJitter.length];
      return {renderW:dW,renderH:dH,jx,jy,useViewOffset:true};
    }
    const wantsSr = mode === 'dlaa' || mode === 'tsr-fine' || mode === 'tsr-quality' || mode === 'tsr-balanced' || mode === 'tsr-perf';

    if (!wantsSr || !this.temporalUpscaler) {
      if (mode === 'off') {
        return { renderW: dW, renderH: dH, jx: 0, jy: 0, useViewOffset: false };
      }
      const [jx, jy] = this.getHaltonJitter();
      return { renderW: dW, renderH: dH, jx, jy, useViewOffset: false };
    }

    this.prepareUpscaler(dW, dH, mode,lensRadius);

    if (!this.upscalerReady || !this.temporalUpscaler.isReady) {
      const [jx, jy] = this.getHaltonJitter();
      return { renderW: dW, renderH: dH, jx, jy, useViewOffset: false };
    }

    // Allocation resets the temporal clock. Finish it before selecting
    // a phase, or the first frame after resize uses two different offsets.
    if(this.weave)this.ensureTargets(this.upscalerRenW,this.upscalerRenH,dW,dH);
    this.temporalUpscaler.paired=!!(this.weave && this.coverage?.hasBlendedMasks && mode==='dlaa' &&
      lensRadius===0 && !this.hasSssMaterials && this.temporalUpscaler.jitterPhaseCount%8===0);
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
    maxSafeTriangles?: number,
    fallbackBudget?: number
  ): { bvhMs: number; hashMs: number } {
    const limitTris =
      maxSafeTriangles ??
      Math.max(65_536, Math.min(900_000, Math.floor((this.device.limits.maxStorageBufferBindingSize * 0.8) / 96)));
    const maxAtlasDim = Math.min(4096, this.device.limits.maxTextureDimension2D || 2048);
    const bvh = buildGpuSceneBvh(scene, dynamicRoot ?? null, limitTris, maxAtlasDim);
    // An all-rigid scene can have a full fallback proxy. Its positions are
    // from the initial pose, so never publish them in the static hash when
    // the solve is attached to the rigid bodies.
    const staticCount = bvh.instanceUniformData[39] > 0.5 ? hierarchy.l0Count : 0;
    const rigidOnly = staticCount === 0 && this.mobileEnabled && this.world.planned && bvh.instanceCount > 1;
    const prefix = rigidOnly ? { ...hierarchy, l0Count: 0, l0Data: new Float32Array(0),
      boundsMin: bvh.boundsMin, boundsMax: bvh.boundsMax } : hierarchy;
    const budget = rigidOnly ? Math.min(1536, Math.floor(fallbackBudget ?? hierarchy.l0Count)) : 384;
    let hash = buildGaussianHashGrid(prefix);
    const mobile = this.mobileEnabled && this.world.planned && (rigidOnly || this.world.fits(staticCount)) && bvh.instanceCount>1
      ? buildMobileReceivers(bvh,prefix.l0Data,hash.indices,budget, this.world.directional || this.reflectedField) : undefined;
    const limit = Math.min(this.device.limits.maxStorageBufferBindingSize,this.device.limits.maxBufferSize);
    const rowBytes = this.world.directional ? directionalStride + 288 : 0;
    let grid = (this.world.directional || this.reflectedField) && mobile?.count
      ? buildMobileGrid(bvh,mobile) : undefined;
    // The grid is part of the same binding as the hash and directional rows.
    // Never publish mobile IDs unless every lookup table can be uploaded.
    this.mobileCount = mobile && this.world.fits(staticCount+mobile.count) &&
      mobile.indices.byteLength<=limit && mobile.data.byteLength<=limit &&
      hash.bucketMeta.byteLength + rowBytes*(staticCount+mobile.count) + (grid?.byteLength ?? 0) <= limit
      ? mobile.count : 0;
    if (!this.mobileCount) grid = undefined;
    if (!this.mobileCount && (rigidOnly || fallbackBudget !== undefined)) {
      if (fallbackBudget !== undefined) hierarchy = buildGaussianProxyFromScene(scene, fallbackBudget, true);
      hash = buildGaussianHashGrid(hierarchy);
    }
    const rows = this.mobileCount ? mobile!.data : hierarchy.l0Data;
    const indices = this.mobileCount ? mobile!.indices : hash.indices;
    const receivers = staticCount + this.mobileCount;
    this.linkCount=receivers;
    const directionalBytes = receivers * rowBytes;
    const tailBytes = directionalBytes + (grid?.byteLength ?? 0);
    this.world.setScene(hash.bucketMeta.byteLength + tailBytes <= limit ? receivers : 0);
    this.bvhData = bvh;
    if (this.rasterSlot) {
      const owners = new WeakMap<THREE.Object3D,number>();
      for (const {root,slot} of bvh.dynamicInstances) {
        root.traverse(obj=>{ if(!owners.has(obj)) owners.set(obj,slot); });
      }
      this.rasterSlots = owners;
    }
    this.hashData = hash;
    this.l0Count = this.mobileCount ? receivers : hierarchy.l0Count;
    this.emissiveCount = bvh.emissiveCount;
    this.atlasTexCount = bvh.atlasTexCount;
    this.atlasRects.set(bvh.atlasRects);
    this.hasTransmissive = bvh.transmissiveTriCount > 0 ? 1 : 0;
    this.hasRefractor=bvh.hasRefractor??!!this.hasTransmissive;
    this.hasMirror=false;
    this.hasGloss=false;
    this.hasLocalPolish=false;
    this.hasNativePolish=false;
    let foundSss = false;
    let fieldRects = 0;
    this.hasForwardAlpha=false;
    let opaque=true;
    let masks:Float32Array|undefined;
    const needsAlpha=new Set<number>();
    let maskSupported=this.weave && !!this.coverage;
    const maskWrap=(mode:number)=>mode===THREE.ClampToEdgeWrapping?1:mode===THREE.MirroredRepeatWrapping?2:0;
    scene.traverseVisible((obj) => {
      if (this.directField && obj instanceof THREE.RectAreaLight) fieldRects++;
      if (!(obj as THREE.Mesh).isMesh) return;
      const mats = Array.isArray((obj as THREE.Mesh).material)
        ? ((obj as THREE.Mesh).material as THREE.Material[])
        : [(obj as THREE.Mesh).material as THREE.Material];
      for (const m of mats) {
        const metal=m as THREE.MeshStandardMaterial;
        if(this.refineMetal && metal.metalness>.35){
          if(metal.roughness<.41 || metal.roughnessMap)this.hasLocalPolish=true;
          if(metal.roughness<.58 || metal.roughnessMap)this.hasNativePolish=true;
        }
        if(this.refineMetal && metal.metalness>=.89 && (metal.roughness<.30 || metal.roughnessMap)) this.hasGloss=true;
        if(metal.metalness>=0.89 && (metal.roughness<=.056 || metal.roughnessMap)) this.hasMirror=true;
        if(forwardAlpha(m)){
        this.hasForwardAlpha=true;
        // Alpha surfaces have a separate forward pass. Never resolve the
        // underlying opaque surface using a guide from this layer.
        const id=m.userData?.__bvhMaterialId;
        if(id&&maskSupported&&!metal.alphaMap&&!metal.vertexColors&&(!metal.map||metal.map.channel===0)&&m.opacity>0&&(!!metal.map||m.opacity<1)){
          opaque=false;
          if(!masks){
            masks=new Float32Array(4*(64+256));
            masks.set(bvh.atlasRects);
          }
          masks.set([-1,0,0,0],256+id*4);
        }
      }else if(this.coverage && (m.transparent || m.alphaTest>0 || !m.visible || metal.alphaMap)){
          opaque=false;
          const id=m.userData?.__bvhMaterialId;
          const map=metal.map;
          if(!id || !m.visible || metal.alphaMap || m.alphaHash ||
              (m.transparent && m.blending!==THREE.NormalBlending) ||
              (map && (map.channel!==0 || !(obj as THREE.Mesh).geometry.attributes.uv)) ||
              (metal.vertexColors && (obj as THREE.Mesh).geometry.attributes.color?.itemSize===4)){
             maskSupported=false;
          }else if(maskSupported){
             if(!masks){
               masks=new Float32Array(4*(64+256));
               masks.set(bvh.atlasRects);
             }
             if(map)needsAlpha.add(id);
             masks.set([m.alphaTest>0?m.alphaTest:-1,m.opacity,map?maskWrap(map.wrapS):0,map?maskWrap(map.wrapT):0],256+id*4);
          }
        }
        if ((m as any)?.userData?.sss?.weight > 0.05) {
          foundSss = true;
        }
      }
    });
    this.hasSssMaterials = foundSss;

    if(masks && maskSupported){
      // An atlas can overflow. If a required alpha texture wasn't packed,
      // use the preexisting temporal path for this scene.
      for(let i=0;i<bvh.triCount;i++){
        const id=Math.abs(bvh.triShadeData[24*i+23])&255;
        if(bvh.triShadeData[24*i+18]<0 && needsAlpha.has(id)){
           maskSupported=false;
           break;
        }
      }
    }
    if(!maskSupported)masks=undefined;
    this.coverage?.setScene(bvh,(opaque||!!masks) && (!this.hasTransmissive || this.layerCoverage) && (!foundSss || (this.weave && this.reconstructLayers)));
    this.movingCoverage?.setScene(bvh,opaque && !this.hasTransmissive && !foundSss);
    this.aeResetNext = true;
    this.transCenter.copy(bvh.transmissiveBoundsCenter);
    this.transRadius = bvh.transmissiveBoundsRadius;
    this.instanceCount = bvh.instanceCount;
    this.instanceUniformData.set(bvh.instanceUniformData);
    this.refitPackets();
    // Local shadow bounds follow the existing emitter bounds. Refit changes
    // the ray transform only. Clear all 16 slots when replacing the scene.
    const shadowBounds = new Float32Array(this.scratchTraceAb, 4288 + VISIT_BYTES + 16,
      MAX_TLAS_INSTANCES * SHADOW_BOUND_FLOATS);
    shadowBounds.fill(0);
    for (const entry of bvh.dynamicInstances) {
      if (entry.shadowBound) shadowBounds.set(entry.shadowBound, entry.slot * SHADOW_BOUND_FLOATS);
    }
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

    const uploadRaw = (label: string, ab: ArrayBufferLike, byteOffset: number, byteLength: number, extra = 0, readback = false) => {
      const size = Math.max(32, byteLength + extra);
      const buf = this.device.createBuffer({ label, size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | (readback ? GPUBufferUsage.COPY_SRC : 0) });
      if (byteLength > 0) this.device.queue.writeBuffer(buf, 0, ab as ArrayBuffer, byteOffset, byteLength);
      return buf;
    };

    this.hull?.dispose();
    if(this.hullCapable)this.hull=new SunHull(this.device,bvh);
    this.bvhNodesBuf = uploadRaw('HybridBvhNodes', bvh.nodesBuf, 0, bvh.nodesBuf.byteLength);
    this.triGeomBuf = uploadRaw('HybridTriGeom', bvh.triGeomData.buffer, bvh.triGeomData.byteOffset, bvh.triGeomData.byteLength);
    this.triShadeBuf = uploadRaw('HybridTriShade', bvh.triShadeData.buffer, bvh.triShadeData.byteOffset, bvh.triShadeData.byteLength);
    this.emissiveBuf = uploadRaw(
      'HybridEmissiveTris',
      bvh.emissiveTriData.buffer,
      bvh.emissiveTriData.byteOffset,
      Math.max(EMISSIVE_TRI_FLOATS * 4, bvh.emissiveTriData.byteLength)
    );

    const gSize = Math.max(GAUSSIAN_BYTES, rows.byteLength);
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    const gA = this.device.createBuffer({ label: 'HybridGaussA', size: gSize, usage });
    const gB = this.device.createBuffer({ label: 'HybridGaussB', size: gSize, usage });
    if (rows.byteLength > 0) {
      this.device.queue.writeBuffer(gA, 0, rows.buffer, rows.byteOffset, rows.byteLength);
      this.device.queue.writeBuffer(gB, 0, rows.buffer, rows.byteOffset, rows.byteLength);
    }
    this.gaussianBufPair = [gA, gB];
    this.previousField?.destroy();
    this.previousField = (this.relightDelta || this.changeTable) && this.world.active && gSize <= 4*1024*1024 ?
      this.device.createBuffer({label:'Previous world irradiance',size:gSize,usage}) : undefined;
    // Mobile receiver rows for a slot are contiguous, independently of
    // triangle order. This table is constant over all rigid transforms.
    const ranges = new Uint32Array(this.scratchTemporalAb,224,16);
    ranges.fill(0);
    if(this.previousField && this.mobileCount){
      const rest=indices.length-4-this.mobileCount*8;
      for(let i=0;i<this.mobileCount;i++){
        const slot=indices[rest+i*8+3];
        if(!ranges[slot])ranges[slot]=staticCount+i;
        ranges[slot]+=65536;
      }
    }

    const fieldBytes = this.directField?.allocate(
      this.world.active ? receivers : 0,
      limit-hash.bucketMeta.byteLength-tailBytes,fieldRects,bvh.triGeomData) ?? 0;
    this.hashMetaBuf = uploadRaw('HybridHashMeta', hash.bucketMeta.buffer, hash.bucketMeta.byteOffset,
      hash.bucketMeta.byteLength, this.world.active ? tailBytes + fieldBytes : 0, !!fieldBytes);
    if (this.world.active && grid) {
      this.device.queue.writeBuffer(this.hashMetaBuf, hash.bucketMeta.byteLength + directionalBytes + fieldBytes, grid);
    }
    this.hashIndicesBuf = uploadRaw('HybridHashIdx', indices.buffer, indices.byteOffset, indices.byteLength);

    // V6 Caustic Splatting buffers (zero-initialized -> safe even when hasTransmissive == 0)
    const causticByteSize = this.hasRefractor ? 262144*32 : 16;
    this.causticAccumBuf = this.device.createBuffer({
      label: 'HybridCausticAccum',
      size: this.hasRefractor ? causticByteSize + causticByteSize / 8 : causticByteSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.causticSmoothBuf = this.device.createBuffer({
      label: 'HybridCausticSmooth',
      size: causticByteSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    // The field and its immutable triangle buffers share a scene lifetime.
    this.submittedCaustics[0] = 0; // active photon budgets are always positive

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
    this.coverage?.setMasks(masks,this.albedoAtlasTex);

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

  private refitPackets(){
    if (this.bvhData) this.transmissionSpheres.set(this.bvhData.transmissionSpheres);
    if(!this.packetTraversal)return;
    const rows=new Float32Array(this.scratchTraceAb,4288,VISIT_BYTES/4);
    packVisits(this.instanceUniformData,this.instanceCount,rows);
    new Float32Array(this.scratchRestirAb,2752,rows.length).set(rows);
    new Float32Array(this.scratchSurfelAb,3200,rows.length).set(rows);
  }

  /** v1.0 Zero-Rebuild (<0.15 ms) Multi-Object 16-Instance Dynamic TLAS Refit! */
  public refitDynamicScene(): void {
    if (!this.bvhData || this.bvhData.dynamicInstances.length === 0) return;
    refitDynamicInstances(this.bvhData);
    for (const entry of this.bvhData.dynamicInstances) {
      // A refit may update several roots, including one below the motion
      // threshold. Track every edit relative to the immutable capture.
      const active=entry.slot*TLAS_INSTANCE_FLOATS+39;
      if(this.opticalValid && (this.instanceUniformData[active]!==this.bvhData.instanceUniformData[active] ||
          !entry.curModelMatrix.equals(entry.prevModelMatrix))){
        if(entry.hasTransmissive)this.opticalValid=false;
        else this.opticalEdits|=1<<entry.slot;
      }
      this.world.moved(this.instanceUniformData, this.bvhData.instanceUniformData, entry.slot, entry.movedThisFrame);
    }
    this.instanceCount = this.bvhData.instanceCount;
    this.instanceUniformData.set(this.bvhData.instanceUniformData);
    this.refitPackets();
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
    if (!this.world.active) this.lightGlideFrames = Math.max(this.lightGlideFrames, 3);
  }

  public notifyLightChanged(): void {
    this.directField?.invalidate();
    this.lightChangedFrames = 12;
  }

  /** Smooth continuous light/exposure animation (e.g. scroll sun-arc): responsive tracking without nuking temporal GI! */
  public notifyLightGliding(): void {
    this.lightGlideFrames = Math.max(this.lightGlideFrames, 4);
  }

  // Photons use a fixed sequence and no view or frame history. Compare
  // the actual uniform bits, including small edits below motion thresholds.
  private causticsChanged(): boolean {
    for (let i = 0; i < this.causticWords.length; i++) {
      if (this.causticWords[i] !== this.submittedCaustics[i]) return true;
    }
    return false;
  }

  public resetHistory(): void {
    this.opticalValid=false;
    this.solar?.invalidate();
    this.directField?.invalidate();
    this.gameFrames=0;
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
    // The contact and through-glass kernels are mutually exclusive.
    // Reuse the sun history allocation. Two vec4s suffice for an unpopulated
    // optical pool on a target that exceeds the history budget.
    this.opticalValid=false;
    if(this.solar || this.windowPipeline){
      this.nativeVisibilityBuffer?.destroy();
      const size=this.solar?.resize(renderW,renderH,this.device.limits.maxStorageBufferBindingSize) ?? 0;
      this.nativeVisibilityBuffer=this.device.createBuffer({label:'Sun or glass visibility',size:Math.max(32,size),
        usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
    }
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
    this.larchTable?.destroy();this.larchTable=undefined; this.traceJobs?.destroy();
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
    this.haloBits?.destroy();this.haloBits=null; this.reactiveTex?.destroy();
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

    if(this.weave){
       const plan=this.device.createBuffer({label:'Lamp quadrature and 8x8 shadow ray budgets',size:400+4*Math.ceil(renderW/8)*Math.ceil(renderH/8),usage:GPUBufferUsage.STORAGE,mappedAtCreation:true})
       new Float32Array(plan.getMappedRange(),0,100).set([0,0,0.718999981880188,0,0,0.718999981880188,0,-0.718999981880188,-0.718999981880188,0,0.6146377921104431,0.2261039763689041,-0.4788261651992798,0.39788931608200073,-0.11208229511976242,-0.594136118888855,0.00026253220858052373,0.5592361688613892,-0.5741918683052063,-0.3710622787475586,0.5949975252151489,-0.2926483452320099,-0.6622200012207031,0.1787908375263214,0.1677931398153305,-0.5965344309806824,0.4560571610927582,0.43828284740448,-0.3557896912097931,-0.5582181811332703,0.5876251459121704,-0.04042864963412285,-0.31153687834739685,0.6258227825164795,0.4231889247894287,-0.5526416897773743,0.2208705097436905,0.6535634398460388,-0.5643547773361206,-0.07639705389738083,0.7278953790664673,0.12547169625759125,-0.6433642506599426,0.4253794550895691,-0.11523007601499557,-0.06657127290964127,0.1606389731168747,0.7110439538955688,-0.5147789120674133,-0.6002964973449707,0.3664886951446533,-0.5834510922431946,0.017028406262397766,0.11906710267066956,-0.7770841121673584,0.010867415927350521,0.5281315445899963,-0.48300859332084656,-0.2251424491405487,0.7271876931190491,-0.2606339454650879,-0.6849076151847839,0.6792206764221191,0.3511252701282501,-0.40834346413612366,0.16053391993045807,0.036435432732105255,-0.557669460773468,0.38846513628959656,0.29476219415664673,-0.7135166525840759,-0.3973959684371948,0.7225058078765869,-0.3343525826931,-0.08084151148796082,0.8232617378234863,-0.3894060552120209,-0.3720341622829437,0.41982173919677734,-0.13529756665229797,-0.10867563635110855,0.45453670620918274,0.24964244663715363,-0.7937657833099365,0.5931342840194702,0.5755543112754822,-0.7324904799461365,0.24097535014152527,0.10637632012367249,-0.14563997089862823,0.31251761317253113,0.6199313402175903,-0.6485792994499207,-0.17737019062042236,0.7778031826019287,-0.09525441378355026,-0.4465774893760681,0.573955237865448,-0.05137844756245613,-0.7976468801498413])
       plan.unmap()
       this.larchTable=plan
    }
    this.traceJobs = mk('TraceJobsPlaceholder', 1, 1, 'rg32uint');
    this.rawDirectTex = mk('HybridRawDirect', allocW, allocH);
    this.rawDirectGlassTex = mk('HybridRawDirectGlass', allocW, allocH);
    this.rawEmiNeeTex = mk('HybridRawEmiNee', allocW, allocH);
    this.rawIndirectTex = mk('HybridRawIndirect', allocW, allocH);
    if (this.reconstructPlanes) {
      this.diffuseTiles?.destroy();
      this.diffuseTiles = this.device.createBuffer({
        label:'Diffuse footprints', usage:GPUBufferUsage.STORAGE,
        size:64*Math.ceil(allocW/8)*Math.ceil(allocH/8)
      });
    }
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
    this.renderHdrTex=this.device.createTexture({label:'HybridRenderHdr',size:[renderW,renderH,1],format:'rgba16float',usage:rw|GPUTextureUsage.RENDER_ATTACHMENT});
    this.renderSssOutTex = mk('HybridRenderSssOut', renderW, renderH, 'rgba16float');
    this.haloBits=this.device.createBuffer({label:'Geometry boundaries',size:8*Math.ceil(renderW/8)*Math.ceil(renderH/8),usage:GPUBufferUsage.STORAGE});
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
    trackEnvironmentReflections = false,
    linearDepth = false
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
    // Only swap the two independent opaque channels. Keep grouped tails,
    // glass and the public ordering of the scene untouched.
    const swap = this.weave && numLights===2 && !this.hasTransmissive && !this.emissiveCount &&
      lights[0].kind==='point' && lights[1].kind==='directional';
    let hasAreaLight = this.emissiveCount > 0;
    const tmpPos = this.scratchTmpPos;
    let sphereMask=0;
    const axes = this.rectData;
    axes.fill(0);
    for (let i = 0; i < numLights; i++) {
      const ld = lights[swap?1-i:i];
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
        hasAreaLight = true;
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
        // RectFrame.v.w is reserved for finite point-light visibility.
        if(ld.kind==='point' && ld.light.userData.visibleSphere && (ld.shadowRadius??0)>0){
          axes[o+7]=1;
          sphereMask|=1<<i;
        }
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
    // A controllable area light may change the estimator on a broad sky.
    // Keep the directional data layout stable across those light switches.
    const broadEnvironment = this.world.active && this.hasHdriEnv && this.hdriGpu.peakToMean < 4 &&
      !this.emissiveCount && !this.interiorAperture && !this.hasSssMaterials &&
      settings.giGain>0.01;
    const pathGuide=(this.weave && this.world.active && this.world.directional && !this.hasHdriEnv && !this.interiorAperture && !this.hasTransmissive && !this.emissiveCount && !this.hasSssMaterials && !hasAreaLight && settings.multiBounce>0.001 && settings.giGain>0.001);
    const broadSky = broadEnvironment && !hasAreaLight;
    // Both trial arms measure E/pi with identical unit gains and no transported
    // samples. Unsupported scenes retain their configured lighting path.
    const cosineTrial = this.cosineTrial && broadSky;
    const multiBounce = cosineTrial ? 1 : settings.multiBounce;
    const giGain = cosineTrial ? 1 : settings.giGain;
    const curHdriExpForDetect = Math.max(0.004, settings.hdriExposure);
    const sameEnvironment = this.prevHdriExp===curHdriExpForDetect && this.prevMultiBounce===multiBounce;
    const filterEnv = trackEnvironmentReflections && this.hasHdriEnv;
    if ((filterEnv || this.world.active) && this.frameIndex > 0 && this.prevMultiBounce !== multiBounce) this.notifyLightChanged();
    if (this.world.active && !this.hasHdriEnv && this.frameIndex > 0 &&
        (this.prevSkyIntensity !== skyIntensity || !this.prevSky.equals(skyColor))) {
      this.lightGlideFrames = Math.max(this.lightGlideFrames, 1);
    }
    this.prevSky.copy(skyColor);
    this.prevSkyIntensity = skyIntensity;
    this.prevMultiBounce = multiBounce;
    let fastTranslation=false;
    let pointTravel=0;
    if (this.prevLightCount >= 0) {
      if (numLights !== this.prevLightCount) {
        this.lightChangedFrames = Math.max(this.lightChangedFrames, 10);
      } else {
        let maxRelDelta = Math.abs(curHdriExpForDetect - this.prevHdriExp) / Math.max(0.05, this.prevHdriExp);
        let travel=0;
        for (let i = 0; i < numLights * 8; i++) {
          if(this.localMotion && (i&7)===0 && lightData[i+3]===0 && this.prevLightData[i+3]===0){
            travel=Math.max(travel,pointMotion(lightData,this.prevLightData,i,this.sceneDiag,this.wideReach));
            i+=2;
            continue;
          }
          const d = Math.abs(lightData[i] - this.prevLightData[i]);
          const ref = Math.max(0.5, Math.abs(this.prevLightData[i]));
          const rel = Math.max(d / ref, Math.abs(axes[i] - this.prevRectData[i]));
          if (rel > maxRelDelta) maxRelDelta = rel;
        }
        // A quick lamp drag can invalidate transport without invalidating
        // the displayed silhouettes. Switches and jumps still clear both.
        pointTravel=travel;
        fastTranslation=this.fastSweep && travel>.38 && travel<=.76 && maxRelDelta<1e-4 &&
          this.lightChangedFrames===0;
        maxRelDelta=Math.max(maxRelDelta,travel);
        if (maxRelDelta > 0.38) {
          this.lightChangedFrames = Math.max(this.lightChangedFrames, 10);
        } else if (maxRelDelta > 1e-4) {
          this.lightGlideFrames = Math.max(this.lightGlideFrames, 3);
        }
      }
    }
    const unchangedShadows = this.world.active && (this.lightChangedFrames > 0 || (this.diskFilter && this.lightGlideFrames>0)) ?
      unchangedVisibility(numLights, this.prevLightCount, lightData, this.prevLightData, axes, this.prevRectData) : 0;
    // A large translation can legitimately flush temporal history. It is
    // still emitter motion for single-frame shadow sampling, even near a
    // coordinate origin where the relative light delta is very large.
    let sourceMotion=false;
    if(this.diskFilter && numLights===this.prevLightCount){
      for(let i=0;i<(this.edgeHistory?numLights:Math.min(3,numLights));i++){
        const o=i*8;
        if(lightData[o+3]!==this.prevLightData[o+3] || lightData[o+3]>=0.5 || lightData[o+3]<-0.5)continue;
        if(lightData[o]!==this.prevLightData[o] || lightData[o+1]!==this.prevLightData[o+1] ||
          lightData[o+2]!==this.prevLightData[o+2]) sourceMotion=true;
      }
    }
    const sunMoved=this.prevLightCount>0 && numLights>0 && lightData[3]===1 &&
      (this.prevLightData[3]!==1 || this.prevLightData[7]!==lightData[7] ||
       this.prevLightData[0]!==lightData[0] || this.prevLightData[1]!==lightData[1] || this.prevLightData[2]!==lightData[2]);
    let consistent = this.weave && this.world.active && this.frameIndex>1 && this.prevLightCount===numLights &&
       multiBounce>0 && multiBounce<=1 && Math.abs(curHdriExpForDetect-this.prevHdriExp)<1e-5;
    for(let i=0;consistent && i<numLights*8;i++){
      const k=i&7;
      const limit=k>=3?.00001:lightData[(i&~7)+3]>.5?.05:.3;
      if(Math.abs(lightData[i]-this.prevLightData[i])>limit || Math.abs(axes[i]-this.prevRectData[i])>.00001)consistent=false;
    }
    const fixedSun=lightData[3]===1 && !sunMoved && this.prevLightCount>0 && !this.interiorAperture;
    const panelSweep=consistent && steadyAreaRig(lightData,this.prevLightData,numLights);
    const relaySweep=consistent && broadSky && this.hasTransmissive &&
        slowSunTurn(lightData,this.prevLightData,numLights);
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
    const propOnly = !this.refreshOnMove && this.world.changed && this.lightChangedFrames === 0 &&
      this.lightGlideFrames === 0 && !this.bvhData?.dynamicEmissiveCount;
    const lightChanged = this.lightChangedFrames > 0 ? 1 : (this.lightGlideFrames > 0 || this.world.changed ? 2 : 0);
    // Linked light edits produce a full revision in this command buffer.
    // Flush previous radiance once, then accumulate on the new light.
    const lightingCut = this.world.active && lightChanged === 1;
    if (this.lightChangedFrames > 0) this.lightChangedFrames = lightingCut ? 0 : this.lightChangedFrames - 1;
    if (this.lightGlideFrames > 0) this.lightGlideFrames = this.world.active ? 0 : this.lightGlideFrames - 1;

    const curViewProj = new THREE.Matrix4().multiplyMatrices(unjitteredProj, camera.matrixWorldInverse);
    const invCurViewProj = curViewProj.clone().invert();
    // With linear Z, inverse projection at clip w=1 yields the view ray
    // at unit axial depth. Rotate it separately to avoid cancellation
    // between a distant camera and a very short near plane.
    const invJitteredViewProj = linearDepth
      ? camera.matrixWorldInverse.clone().invert().setPosition(0,0,0).multiply(jitteredProj.clone().invert())
      : new THREE.Matrix4().multiplyMatrices(jitteredProj, camera.matrixWorldInverse).invert();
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
      // Rasterize primary material samples independently from the spacing
      // of secondary rays. Lens jitter assumes exactly two source phases.
      div = settings.traceStride===3 && !(settings.lensRadius && settings.lensRadius>0) ? 3 : 2;
    } else if (settings.dynamicMotionScale && this.motionCooldownFrames > 0 && this.lastStaticFullResMs > 18.0) {
      div = 2;
    } else {
      div = this.autoHalf ? 2 : 1;
    }

    this.scaleDiv = div;
    this.traceW = Math.min(this.allocTraceW, Math.max(2, Math.ceil(this.fullW / div)));
    this.traceH = Math.min(this.allocTraceH, Math.max(2, Math.ceil(this.fullH / div)));

    // Reset ONLY trace-resolution history when switching scaleDiv; keep full-res taaHistPair intact for zero flicker!
    const hardReset = this.forceResetHistory || div !== this.prevScaleDiv;
    const traceHistoryReset = hardReset || lightingCut ? 1 : 0;
    this.prevScaleDiv = div;

    let geometryMoved = false;
    // 2. Upload uniforms for all V5 + V20 + V52 stages (pre-allocated zero-GC scratch buffers)
    {
      const ab = this.scratchReconstructAb;
      const dynOut = new Float32Array(ab, 304, (MAX_TLAS_INSTANCES - 1) * DYN_MOTION_FLOATS);
      const numMovingDyn = this.hasPrevViewProj ? packDynamicMotionUniforms(this.bvhData, dynOut) : 0;
      geometryMoved = numMovingDyn > 0 || this.world.changed;
      new Uint32Array(ab, 0, 4).set([this.fullW, this.fullH, numMovingDyn, this.hasPrevViewProj ? 1 : 0]);
      new Float32Array(ab, 16, 16).set(invJitM);
      new Float32Array(ab, 80, 16).set(curM);
      new Float32Array(ab, 144, 16).set(prevM);
      new Float32Array(ab, 208, 16).set(invCurM);
      new Float32Array(ab, 272, 4).set([camPos.x, camPos.y, camPos.z, linearDepth ? camera.far : 0]);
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
    // The broad-sky predictor and aperture guide share a directional table.
    // Always refresh boundary data when switching representations, even if a
    // change to material settings would otherwise skip the world pass.
    const skyGuide = this.guideWindows && this.localMotion && this.world.directional && this.world.active && !broadEnvironment && this.hasHdriEnv &&
      !this.hasRefractor && !this.hasSssMaterials && !this.interiorAperture && !particlesActive &&
      this.hdriGpu.peakToMean<6 && Math.abs(settings.giGain-1)<0.0001;
    const guideChanged = this.usingSkyMoment !== skyGuide;

    // A light and a rigid occluder can move in the same frame. Visibility
    // can still be preserved for unrelated lights outside the swept cone.
    // Keep the independent world-space irradiance refresh unconditional.
    const mixedEdit = this.packedCaster && !propOnly && this.world.changed &&
      !this.bvhData?.dynamicEmissiveCount && !particlesActive;
    const detectChange = !!(this.changeTable && this.previousField && this.world.active &&
      propOnly && !hardReset && !particlesActive && this.frameIndex>1);
    // The display and G-buffer stay at the same resolution. Only mature
    // stable pixels enter the lower-rate queues. Clear all reuse on cuts,
    // moving occluders, light changes, resizes and trace scale transitions.
    const complex = this.instanceCount >= 5 || (this.bvhData?.triCount ?? 0) >= 120000;
    const adaptive = !cosineTrial && (settings.sampling === 'adaptive' ||
      (settings.sampling !== 'full' && complex && (div === 1 || (this.autoHalf && !settings.halfResTrace))));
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
    const invalid = !adaptive || traceHistoryReset !== 0 ||
      (!propOnly && (lightChanged !== 0 || geometryMoved)) || particlesActive;
    this.lightingAge = invalid ? 0 : Math.min(28, this.lightingAge + 1);
    // As soon as the lamp stops, ordinary history is only a few frames
    // old. Keep paired observations until adaptive reuse takes over.
    // This does not mark the scene as edited or flush indirect history.
    if(this.continueDisks){
      if(hardReset || geometryMoved || particlesActive || !this.world.active){
        this.recoveringDisks=0;
        this.diskRecoveryRemaining=0;
      }else if(lightChanged!==0){
        this.recoveringDisks=changedDisks(lightData,numLights,unchangedShadows);
        this.diskRecoveryRemaining=7;
      }else if(this.diskRecoveryRemaining>0){
        this.diskRecoveryRemaining--;
      }else{
        this.recoveringDisks=0;
      }
    }
    this.settledFrames = invalid || geometryMoved || maxMatDiff > 1e-6 ? 0 : Math.min(40, this.settledFrames + 1);
    if(this.onLightFrame && (lightChanged || this.recoveringDisks)){
      this.onLightFrame(`frame ${this.frameIndex}, edit ${lightChanged}, moving ${+sourceMotion}, unchanged ${unchangedShadows}, geometry ${+geometryMoved}, reset ${+hardReset}, disks ${this.recoveringDisks}, left ${this.diskRecoveryRemaining}`);
    }
    const warmup = this.world.active ? 8 : 28;
    const refreshRate = this.lightingAge < warmup ? 0 : this.settledFrames >= 40 ? 3 : 2;
    // A fresh frame still has a mixed population of glossy and matte pixels.
    // Sort only when the adaptive queue already exists. Rate zero must stay
    // zero so reordering cannot enable history reads during a lighting edit.
    const groupLobes = this.weave && adaptive && refreshRate === 0;
    const useRayQueue = refreshRate > 0 || groupLobes;
    const pressure = this.world.active && refreshRate === 2 && cameraMoved
      ? Math.min(1, Math.max(0, settings.workPressure || 0)) : 0;
    // Six ticks alternate the two checkerboard phases on successive
    // refreshes, avoiding the exact same proposal every four frames.
    this.refreshStride = refreshRate === 0 ? 1 : propOnly ? (this.receiverRate?6:this.pacedRefresh?7:4) :
      refreshRate === 2 ? 7 + Math.round(4 * pressure) : 11;

    // The diffuse surfel field is view independent. Once it has enough
    // samples, resampling unchanged lighting makes large reflections drift.
    // Count completed updates. View-dependent shading still runs every frame.
    const stableWorld = (filterEnv || this.world.active) && !lightChanged && !geometryMoved && !particlesActive;
    if (!stableWorld || guideChanged || this.frameIndex === 0) this.stableSurfelPasses = 0;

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

    const lensJitter = (settings.lensRadius ?? 0) > 0 &&
      this.activeUpscaleMode !== 'off' && this.activeUpscaleMode !== 'legacy-taa' &&
      this.isTemporalUpscalerReady() ? this.temporalUpscaler!.jitter : null;
    // Smooth solid glass can resolve a deterministic endpoint on either
    // grid. Linked worlds already propagate light through the cache.
    const stableGlass = this.hasRefractor && !lensJitter;
    const opticalCache = stableGlass && !this.world.active && !this.weave && multiBounce > 0;
    {
      const ab = this.scratchSurfelAb;
      new Uint32Array(ab, 0, 8).set([
        this.l0Count, numLights, tableMask, this.frameIndex,
        this.emissiveCount, lightChanged, (this.frameIndex < 2 ? 1 : 0) | (opticalCache ? 2 : 0), numParticleLights,
      ]);
      new Float32Array(ab, 32, 8).set([
        cellSize, multiBounce, skyIntensity, hdriFlag,
        skyColor.r, skyColor.g, skyColor.b, hdriExp,
      ]);
      new Float32Array(ab, 64, 64).set(lightData);
      new Uint32Array(ab, 320, 4).set([
        this.instanceCount, geometryMoved ? 1 : 0, adaptive ? 1 : 0, this.stableSurfelPasses,
      ]);
      new Float32Array(ab, 336, MAX_TLAS_INSTANCES * TLAS_INSTANCE_FLOATS).set(this.instanceUniformData);
      new Float32Array(ab, 2896, 64).set(axes);
      this.world.uniforms(ab,this.mobileCount,skyGuide);
      new Float32Array(ab,3160,1)[0] = this.hasHdriEnv ? this.hdriGpu.totalLuminance : 0;
      new Uint32Array(ab,3164,1)[0] = propOnly && !particlesActive ? 1 : 0;
      new Float32Array(ab,3180,1)[0] = mixedEdit ? 1 : 0;
      new Float32Array(ab,3196,1)[0] = detectChange ? 1 : 0;
      this.directField?.prepare(ab,hardReset,particlesActive);
      if (this.directField) this.world.prepareGather(ab, this.directField.deterministicShadows && !particlesActive && !hardReset);
      const flags=new Uint32Array(ab,3228,1);
      const recycle=consistent && !geometryMoved && !hardReset && !particlesActive && !guideChanged;
      this.world.extra=(!recycle && this.weave && multiBounce>.8 && multiBounce<=1)?4:0;
      flags[0]=(flags[0]&~(1<<25))|(recycle?1<<25:0);
      this.device.queue.writeBuffer(this.surfelUniformBuf, 0, ab);
    }

    const effectiveCausticPhotons = settings.enableCaustics
      ? Math.max(0, Math.min(CAUSTIC_PHOTON_COUNT, settings.causticPhotons | 0))
      : 0;
    const causticsActive =
      this.hasRefractor &&
      effectiveCausticPhotons > 0 &&
      numLights > 0 &&
      this.transRadius > 0;
    let sunMask=0;
    let sunWidth=0;
    if(causticsActive){
      for(let k=0;k<numLights;k++){
        const b=8*k;
        if(lightData[b+3]<.5 || Math.max(lightData[b+4],lightData[b+5],lightData[b+6])<=0)continue;
        sunWidth=Math.max(sunWidth,lightData[b+7]);
        sunMask|=1<<k;
      }
    }
    const causticMask=sphereMask|(sunMask<<8);
    const shape=causticsActive && sunMask!==0?launchEllipse(this.bvhData,this.instanceUniformData,this.transRadius):null;
    const photonPitch = causticsActive ? Math.max(.003,(shape?.radius??this.transRadius)*Math.sqrt(36/Math.min(8192,effectiveCausticPhotons)+Math.min(.05,sunWidth)**2)) : 0;
    let runCausticPass = false;
    if (causticsActive) {
      this.causticWords.set([
        effectiveCausticPhotons, numLights, shape?.slot ?? 0, causticMask,
        this.l0Count, 0, 0, this.instanceCount,
      ]);
      this.causticFloats.set([
        this.transCenter.x, this.transCenter.y, this.transCenter.z, this.transRadius,
        photonPitch, shape?.photonAxes[0] ?? 1, shape?.photonAxes[1] ?? 0, shape?.photonAxes[2] ?? 0,
      ], 8);
      this.causticFloats.set(lightData, 16);
      this.causticFloats.set(this.instanceUniformData, 80);
      runCausticPass = this.causticsChanged();
      if (runCausticPass) this.device.queue.writeBuffer(this.causticUniformBuf, 0, this.causticWords);
    }

    // The G-buffer covers +/-0.5 render pixels per jitter cycle. At half
    // trace resolution sample the other half of each axis too, by stepping
    // one pixel opposite the jitter on half the frames (R2 sequence).
    // Bits 24..25 and 26..27 encode x and y as 0 = stay, 1 = +1, 2 = -1.
    let glassSample = 0;
    if (lensJitter && div === 2) {
      const dx = (this.frameIndex * 0.754877666) % 1 < 0.5 ? (lensJitter.x < 0 ? 1 : 2) : 0;
      const dy = (this.frameIndex * 0.569840291) % 1 < 0.5 ? (lensJitter.y < 0 ? 1 : 2) : 0;
      glassSample = (dx << 24) | (dy << 26);
    }
    // A correlated change requires the same visibility and camera. Fast
    // edits, new geometry and camera motion keep the responsive estimator.
    const forecast = lightChanged===2 && !!this.previousField && this.world.active && this.frameIndex>2 &&
      this.world.directional && broadSky && multiBounce>.001 && !guideChanged && (sourceMotion || sunMoved) &&
      consistent && !cameraMoved && !hardReset && sameEnvironment && !geometryMoved && !particlesActive;
    const canCorrect = this.relightDelta && this.previousField && this.world.active && this.frameIndex>2 && lightingCut &&
      !geometryMoved && !particlesActive && !hardReset && !cameraMoved && sameEnvironment &&
      !this.hasTransmissive && !this.hasSssMaterials && !this.interiorAperture && !hasAreaLight &&
      this.hasHdriEnv && multiBounce>0.001;
    const reqUpscaleMode: UpscaleMode = settings.upscaleMode ?? 'legacy-taa';
    const wantsTemporalSr =
      reqUpscaleMode === 'dlaa' ||
      reqUpscaleMode === 'tsr-fine' ||
      reqUpscaleMode === 'tsr-quality' ||
      reqUpscaleMode === 'tsr-balanced' ||
      reqUpscaleMode === 'tsr-perf';
    const useTemporalSr =
      !this.gameResolveActive && wantsTemporalSr &&
      this.upscalerReady &&
      Boolean(this.temporalUpscaler?.isReady) &&
      this.upscalerDispW === this.displayW &&
      this.upscalerDispH === this.displayH &&
      this.upscalerRenW === this.fullW &&
      this.upscalerRenH === this.fullH;
    // Stationary emissive geometry need not invalidate subpixel coverage
    // when an unrelated analytic lamp moves. Mesh edits still force an
    // update. The radiance path keeps the full lighting-cut invalidation.
    const fixedEmitters=this.edgeHistory && !geometryMoved && sameEnvironment;
    const rapidSweep=fastTranslation && sourceMotion && lightingCut && !hardReset &&
      !particlesActive && !this.hasSssMaterials && (!this.hasTransmissive || (this.opticalSweep && !lensJitter)) && (!this.emissiveCount || fixedEmitters);

    const skyPolish=broadSky && this.weave && this.world.directional && multiBounce>.001;
    const localPolish=(pathGuide || skyPolish) && !particlesActive && this.hasLocalPolish;
    const fineGloss=localPolish || (skyGuide && this.hasGloss);
    const useSplitLighting = this.gameResolveActive || useTemporalSr || reqUpscaleMode === 'off';
    // Keep the guided sky and local-light filters when available. For
    // other lighting, gather one ray per native polished metal pixel.
    const nativeMetal=!!(this.mirrorPipeline && this.opticalPass && div>1 && useSplitLighting &&
      this.nativeFootprints && !particlesActive && this.hasNativePolish && !pathGuide && !skyPolish && !skyGuide);
    const refineMirrors=this.mirrorPipeline && div>1 && (this.hasMirror || fineGloss);
    const separate=!!this.additionalPipeline && numLights>3 && useSplitLighting;
    // Count visible polished interfaces on the GPU before tracing their
    // native rays. A union of glass bounds includes empty space, hidden
    // back layers and offscreen geometry, especially after a rigid edit.
    const refineGlass=this.weave && stableGlass && !!this.windowPipeline && div>1 && useSplitLighting;
    let opticalMode=0;
    let finiteVisibility=false;
    if(this.finiteGuide && this.finiteReceiver && this.weave && this.hasTransmissive &&
        useSplitLighting && numLights>=2 && (numLights<=3 || separate) && !particlesActive){
      for(let i=0;i<numLights;i++){
        const b=i*8;
        if(lightData[b+3]===0 && lightData[b+7]>0 &&
            (lightData[b+4]>0 || lightData[b+5]>0 || lightData[b+6]>0)){finiteVisibility=true;break;}
      }
    }
    // Bits 16–20 of lightMotion.x select soft visibility in slots 3–7.
    // In glass scenes the finite disk pass already reconstructs point lights.
    let additionalMask=0;
    if(separate){
      for(let i=3;i<numLights;i++){
        const b=i*8, type=lightData[b+3];
        if(type===0 && finiteVisibility)continue;
        if(type!==-1 && lightData[b+7]<=0)continue;
        if(lightData[b+4]>0 || lightData[b+5]>0 || lightData[b+6]>0)additionalMask|=1<<(i-3);
      }
    }
    const useReflectionLinks=this.world.active && this.world.directional && !!this.reflectionLinks &&
      this.linkCount>0 && this.linkCount<=this.device.limits.maxComputeWorkgroupsPerDimension &&
      (broadSky || pathGuide) && !skyGuide && !particlesActive && multiBounce>.001;
    const traceFlags = glassSample |
      (this.nativeSun && useSplitLighting && div>1 ? 0x800000 : 0) |
      ((broadSky||(pathGuide && !particlesActive)) ? 0x2000 : 0) |
      (this.mobileCount ? 0x4000 : 0) |
      (Math.round(pressure * 7) << 28) |
      (propOnly ? 0x80000000 : 0) |
      (hasAreaLight ? 0x8000 : 0) | // Use integrated emitter radiance for secondary hits.
      (refreshRate << 16) | (this.settledFrames >= 20 ? 0x40000 : 0) | (this.refreshStride << 19) |
      (this.hasTransmissive ? 1 : 0) |
      ((settings.hdriCandMode & 3) << 1) |
      (settings.allowSecondMetalBounce ? 8 : 0) |
      (settings.enableGlassDoubling ? 16 : 0) |
      (filterEnv ? 64 : 0) | // Guide glossy reflections toward the HDR environment.
      (filterEnv && this.hdriGpu.peakToMean < 4 ? 128 : 0) |
      (lightChanged !== 0 || this.frameIndex < 4 ? 32 : 0) |
      (Math.round(Math.min(21, Math.max(4, settings.maxPathBounces ?? (settings.enableGlassDoubling && this.hasRefractor ? 13 : 6)))) << 8);

    {
      const ab = this.scratchTraceAb;
  new Float32Array(ab,4288+VISIT_BYTES,4).set([
    this.transCenter.x,this.transCenter.y,this.transCenter.z,this.transRadius]);
      new Uint32Array(ab, 0, 12).set([
        this.traceW, this.traceH, this.fullW, this.fullH,
        numLights, tableMask, this.frameIndex, this.scaleDiv,
        this.emissiveCount, this.atlasTexCount, traceFlags, this.instanceCount,
      ]);
      new Float32Array(ab, 48, 16).set([
        camPos.x, camPos.y, camPos.z, cellSize,
        giGain, settings.specGain, skyIntensity, hdriFlag,
        skyColor.r, skyColor.g, skyColor.b, hdriExp,
        this.transCenter.x, this.transCenter.y, this.transCenter.z, this.transRadius,
      ]);
      new Float32Array(ab, 112, 64).set(lightData);
      // Trace shaders have their own buffer. Keep caustic bounds in the
      // dedicated caustics pass and use this slot for opaque world lighting.
      if(this.reflectedField || this.localMotion){
        const live=this.world.active && !this.interiorAperture && !this.hasTransmissive && !hasAreaLight &&
          !particlesActive && !this.emissiveCount && multiBounce>0.001;
        // A zero sky fraction is only meaningful after a world solve.
        const hasSkyGuide=this.world.active && !this.interiorAperture && this.hasHdriEnv &&
          giGain>.01 && multiBounce>.001 && !particlesActive && !this.emissiveCount;
        new Float32Array(ab,96,4).set([live?1/multiBounce:0,hasSkyGuide?(this.weave && broadSky && this.hasTransmissive && Math.abs(multiBounce-1)<.001?2:1):0,skyGuide?1:nativeMetal?-1:0,pathGuide && !particlesActive?1:0]);
      }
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
      // Only centered native samples have deterministic primary glass paths.
      // Test exact transforms, including edits below the motion thresholds.
      const capture=refineGlass && this.nativeFootprints &&
        !particlesActive && !hardReset && (this.nativeVisibilityBuffer?.size ?? 0)>32 &&
        maxMatDiff===0 && this.prevCamPos.equals(camPos) && this.hasPrevViewProj &&
        this.bvhData?.dynamicInstances.every(obj=>!obj.root.visible || obj.curModelMatrix.equals(obj.root.matrixWorld));
      // glassBudget uses bits 8..12 and bit 4. An aperture also changes
      // which visibility estimator is appropriate at the exit surface.
      const depthKey=(traceFlags&0x1f10)|(this.interiorAperture?1:0);
      // During opaque motion keep the original paths, validating individual
      // segments on the GPU. Refresh the whole pool when motion stops, so
      // newly uncovered pixels and sun receivers get a complete history.
      const replay=this.opticalValid && depthKey===this.opticalDepthKey && this.opticalProjection.equals(jitteredProj) &&
        (geometryMoved ? this.opticalEdits!==0 : this.opticalEdits===0);
      const movingGlass=geometryMoved && this.bvhData?.dynamicInstances.some(obj=>obj.hasTransmissive && obj.movedThisFrame);
      opticalMode=capture && !movingGlass ? (replay?2:1) : 0;
      if(opticalMode!==2)this.opticalEdits=0;
      if(opticalMode===1)this.opticalProjection.copy(jitteredProj);
      this.opticalDepthKey=depthKey;
      this.opticalValid=opticalMode!==0;
      new Uint32Array(ab, 4272, 4).set([
        (this.diskFilter && (!geometryMoved || mixedEdit) && !particlesActive ? unchangedShadows : 0) | (separate?256:0) | (groupLobes?1024:0) | (useReflectionLinks?0x80000000:0) | (finiteVisibility?2048:0) |
          (additionalMask<<16) | (opticalMode<<12) | (opticalMode===2 && !this.opticalEdits && fixedSun?16384:0),
        lightChanged !== 0 && !propOnly && sourceMotion ? 1 : 0,
        this.diskFilter && lightChanged === 2 && !propOnly ? 1 : 0,
        this.recoveringDisks | (causticsActive?256:0) | (stableGlass?512:0) | (causticMask===0?1024:0) | (refineGlass?2048:0) | (this.opticalEdits<<16),
      ]);
      if(this.solar){
        // visit.hi.w is reserved for the per-frame native contact phase.
        const eligible=!!this.contactPipeline && div>1 && useSplitLighting &&
          !hardReset && !geometryMoved && !particlesActive && !this.hasTransmissive &&
          !this.hasSssMaterials && !(settings.lensRadius && settings.lensRadius>0);
        new Float32Array(ab,4288+28,1)[0]=this.solar.query(ab,this.scratchReconstructAb,curM,eligible);
      }
      if(this.hull?.prepare(ab,!!this.contactPipeline && div>1 && useSplitLighting &&
          !this.hasTransmissive && !this.hasSssMaterials)){
        new Uint32Array(ab,4272,1)[0]|=512;
      }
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
      f[1] = giGain;
      f[2] = this.scaleDiv === 1 ? 8.5 : 6.0;
      f[3] = 24.0;
      for (let k = 0; k < 16; k++) f[4 + k] = curM[k];
      for (let k = 0; k < 16; k++) f[20 + k] = prevM[k];
      new Uint32Array(ab, 176, 4).set([this.instanceCount, settings.restirSpatialMode & 1, this.interiorAperture ? 1 : 0,
        ((broadSky||(pathGuide && !particlesActive))?1:0)|(propOnly?2:0)]);
      new Float32Array(ab, 192, MAX_TLAS_INSTANCES * TLAS_INSTANCE_FLOATS).set(this.instanceUniformData);
      this.device.queue.writeBuffer(this.restirUniformBuf, 0, ab);
    }

    {
      const ab = this.scratchTemporalAb;
      // A lighting cut always invalidates irradiance. A lamp switch does
      // not change the shadow of the sun or an independent fill light.
      const carryMask = (lightingCut || (this.diskFilter && lightChanged===2)) &&
        !hardReset && (!geometryMoved || mixedEdit) && !particlesActive ? unchangedShadows : 0;
      // Rectangles estimate uncertainty independently of the remaining lights.
      const areaMask=this.areaSources
        ? packAreaSources(this.areaSources,lightData,axes,numLights,separate) : 0;
      const rigidGrid = this.world.active && this.world.directional && this.mobileCount > 0;
      // Bits 20..23 are the count of translating objects in the shared
      // uniform tail. Discrete light cuts use the same bytes for bounds.
      const contactCount = this.weave && geometryMoved && this.bvhData && this.world.active &&
        !traceHistoryReset && !particlesActive && this.hasPrevViewProj
        ? packContactMotion(this.bvhData.dynamicInstances,this.temporalBoxes) : 0;
      // Bits 20–23 hold the contact count. Separate concentrated environments
      // from broad sky so that missing a bright HDR direction isn't treated
      // as evidence against the area-light estimate.
      const areaHistory = hasAreaLight ? (broadEnvironment ? 1 << 17 : 1 << 24) : 0;
      const historyFlags = (contactCount<<20) | (rigidGrid?524288:0) | (forecast?262144:0) | traceHistoryReset | (carryMask << 1) | (this.world.active ? 16 : 0) |
        (canCorrect?32:0) | (propOnly?64:0) | (lightingCut && sourceMotion?128:0) |
        (this.recoveringDisks << 8) | (skyGuide ? 2048 : 0) | (areaMask << 12) | areaHistory |
         (panelSweep && lightChanged===2 && sameEnvironment &&
           !guideChanged && !geometryMoved && !hardReset && !particlesActive ? 32768 : 0) |
         (relaySweep && lightChanged===2 && sameEnvironment &&
           !guideChanged && !hardReset && !particlesActive ? 65536 : 0);
      // History length per pixel drives disocclusion recovery, even when
      // the adaptive scheduler is off. Always rotate its sampling pattern.
      new Uint32Array(ab, 0, 8).set([
        this.traceW, this.traceH, this.fullW, this.fullH,
        this.scaleDiv, historyFlags, lightChanged, this.frameIndex,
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
      new Float32Array(ab,208,4).set([
        this.world.active && !this.interiorAperture && !this.emissiveCount ? cellSize : 0,
        giGain, multiBounce, tableMask,
      ]);
      if(canCorrect){
        const boxes=this.temporalBoxes;
        boxes[0]=this.instanceCount;
        for(let slot=1;slot<this.instanceCount;slot++){
          const off=slot*TLAS_INSTANCE_FLOATS+32;
          for(let j=0;j<8;j++)boxes[slot*8+j]=this.instanceUniformData[off+j];
        }
      }
      const uploadBytes=canCorrect?ab.byteLength:contactCount?288+(contactCount+1)*32:224;
      this.device.queue.writeBuffer(this.temporalUniformBuf,0,ab,0,uploadBytes);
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
    const smoothChannels=(propOnly && this.localCaster || (propOnly||mixedEdit) && this.packedCaster)
      ?changedDisks(lightData,numLights,0):this.recoveringDisks;
    for (let p = 0; p < atrousCount; p++) {
      const ab = this.scratchAtrousAb;
      new Uint32Array(ab, 0, 8).set([
        this.traceW, this.traceH, this.fullW, this.fullH,
        stepSizes[p], this.scaleDiv, p, numLights===1 && smoothChannels ? 7 : smoothChannels,
      ]);
      new Float32Array(ab, 32, 4).set([phiIndirect, planeSigma, pathGuide && !particlesActive ? 2 : filterEnv ? 1 : 0, phiDirect]);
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
    // Supply the visibility guide only on the opaque temporal path that
    // will consume it. A lens, glass, particles and missing coverage keep
    // the original alpha contract. Render size can differ from display.
    const guidedCoverage=this.weave && useTemporalSr && !lensBeforeSr && (!this.hasTransmissive || this.layerCoverage) &&
      !this.hasSssMaterials && !particlesActive && !!this.coverage?.hasDepthLayers;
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
        this.scaleDiv, this.forceResetHistory || lensChanged || lightingCut ? 1 : 0,
        lensBeforeSr ? 2 : reqUpscaleMode === 'off' ? 0 : 1, this.frameIndex,
        numLights, tableMask, causticsActive ? 1 : 0, settings.enableMicroShadows ? 1 : 0,
      ]);
      new Float32Array(ab,40,1)[0]=photonPitch;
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
        lightChanged === 1 ? (rapidSweep ? .62 : .72) : (lightChanged === 2 ? (this.quickResolve && !propOnly ? 0.62 : 0.12) : 0.0),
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
        // Split shaders only need the specular scratch for subsurface blur.
        writeRawGi ? 1.0 : this.resolveEconomy && useSplitLighting &&
          (!this.hasSssMaterials || settings.enableSss===false) ? -1.0 : 0.0,
        numParticleLights,
      ]);
      new Float32Array(ab, 576, 64).set(axes);
      new Float32Array(ab, 832, 4).set([viewMotion, this.reflectionMotion, filterEnv ? 1 : 0,
        unchangedShadows | (guidedCoverage?512:0) | (separate?128:0) | (cameraMoved?8:0) | (this.inspection?.directOnly?16:0) |
        (nativeMetal?2048:0) | (localPolish?1024:0) | (fineGloss?256:0) | (refineMirrors?32:0) | (this.mirrorPipeline && geometryMoved?64:0)]);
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
    const surfelDue = guideChanged || this.frameIndex < 24 || lightChanged !== 0 ||
      (filterEnv && geometryMoved) || (this.frameIndex % surfelStride) === 0;
    const stableLimit = this.world.active && !hasAreaLight ? 4 : 64;
    const runSurfelPass = surfelDue && this.stableSurfelPasses < stableLimit;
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
    // Preserve the complete old solve before the new four gathers overwrite
    // both ping-pong buffers. Camera frames never copy or update this snapshot.
    if((canCorrect || detectChange || forecast) && this.previousField)enc.copyBufferToBuffer(gIn,0,this.previousField,0,gIn.size);
    this.profiler.beginFrame();

    // Pass 0 (V20): Shared-Memory 10x10 Tile -> FP32 WorldPos + Precomputed GeomNorm + Per-Object Rigid Motion Predictor!
    const reconstruct=()=>{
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
            ...(this.changeTable?[{binding:9,resource:{buffer:this.changeTable}}]:[]),
            ...(this.packedCaster?[{binding:30,resource:{buffer:this.surfelUniformBuf}}]:[]),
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

    if(!detectChange)reconstruct();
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
      const sources = (ping: number) => this.getBg(`p1_${ping}`, () =>
        this.device.createBindGroup({
          layout: this.surfelPipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.surfelUniformBuf } },
            { binding: 1, resource: { buffer: this.bvhNodesBuf! } },
            { binding: 2, resource: { buffer: this.triGeomBuf! } },
            { binding: 3, resource: { buffer: this.triShadeBuf! } },
            { binding: 4, resource: { buffer: this.gaussianBufPair![ping] } },
            { binding: 5, resource: { buffer: this.gaussianBufPair![1 - ping] } },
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
      const groups = Math.ceil(this.l0Count * this.sourceLanes / 64);
      const forward = sources(this.surfelPing);
      // A fresh cache has no incident radiance at secondary hits. Propagate
      // two bounces before the first visible solve, returning to the same
      // input buffer. A history reset or light edit never repeats this work.
      if (opticalCache && this.frameIndex === 0) {
        pass.setBindGroup(0, forward);
        pass.dispatchWorkgroups(groups);
        pass.setBindGroup(0, sources(gActiveIdx));
        pass.dispatchWorkgroups(groups);
      }
      pass.setBindGroup(0, forward);
      pass.dispatchWorkgroups(groups);
      pass.end();
      this.directField?.commit(this.scratchSurfelAb);
    } else {
      this.profiler.recordSkippedPass('1. Surfel Cache (8-ray + NEE)');
    }

    // All gathers complete before screen-space queries. The final write
    // lands in gOut so no pass observes an intermediate lighting revision.
    if (this.world.active) {
      const reuseBoundary = stableWorld && this.stableSurfelPasses > 1 && this.frameIndex > 1;
      this.world.record(enc, this.profiler, gActiveIdx, this.instanceCount, reuseBoundary, runSurfelPass ? {
        uniform: this.surfelUniformBuf, nodes: this.bvhNodesBuf, geom: this.triGeomBuf,
        shade: this.triShadeBuf, samples: this.gaussianBufPair, meta: this.hashMetaBuf,
        indices: this.hashIndicesBuf, environment: this.getView(this.hdriGpu.texture),
        sampler: this.hdriGpu.sampler,
      } : null, skyGuide && !guideChanged);
    }

    if(useReflectionLinks){
      const pipe=this.reflectionLinks!;
      const bg=this.getBg('reflectLinks_'+gActiveIdx,()=>this.device.createBindGroup({
        layout:pipe.getBindGroupLayout(0),entries:[
          {binding:4,resource:{buffer:gOut}},
          {binding:14,resource:{buffer:this.hashMetaBuf!}},
          {binding:15,resource:{buffer:this.traceUniformBuf}}
        ]
      }))
      const pass=enc.beginComputePass({label:'Reflection links',timestampWrites:this.profiler.timestampWritesFor('1r. Directional reflections')})
      pass.setPipeline(pipe);pass.setBindGroup(0,bg);pass.dispatchWorkgroups(this.linkCount);pass.end()
    }
    if(detectChange){
      // No particle dependency here. Finish both world solves first so
      // visibility and diffuse changes reach all screen passes together.
      const pipe=this.changePipeline!;
      const bg=this.getBg('worldChange_'+gActiveIdx,()=>this.device.createBindGroup({
        layout:pipe.getBindGroupLayout(0),entries:[
          gOut,this.previousField!,this.hashMetaBuf!,this.hashIndicesBuf!,this.changeTable!
        ].map((buffer,binding)=>({binding,resource:{buffer}}))
      }));
      const pass=enc.beginComputePass({label:'Irradiance changes',
        timestampWrites:this.profiler.timestampWritesFor('1w. Irradiance changes')});
      pass.setPipeline(pipe);
      pass.setBindGroup(0,bg);
      pass.dispatchWorkgroups(Math.ceil(HASH_TABLE_SIZE/128));
      pass.end();
      reconstruct();
    }
    // Pass 1b (V15): Spectral Caustic Photon Splatting into O(1) Gaussian Surfel Cache (half-rate once converged!)
    if (runCausticPass) {
      const photonTrace = this.causticTracePipeline.get();
      const photonResolve = this.causticResolvePipeline.get();
      const traceBg = this.getBg(`p1bt_${gActiveIdx}`, () =>
        this.device.createBindGroup({
          layout: photonTrace.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.causticUniformBuf } },
            { binding: 1, resource: { buffer: this.bvhNodesBuf! } },
            { binding: 2, resource: { buffer: this.triGeomBuf! } },
            { binding: 3, resource: { buffer: this.triShadeBuf! } },
            { binding: 6, resource: { buffer: this.causticAccumBuf! } },
          ],
        })
      );
      const resolveBg = this.getBg('p1br', () =>
        this.device.createBindGroup({
          layout: photonResolve.getBindGroupLayout(0),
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
      pass.setPipeline(photonTrace);
      pass.setBindGroup(0, traceBg);
      pass.dispatchWorkgroups(Math.ceil((sphereMask && effectiveCausticPhotons >= 16384 ? effectiveCausticPhotons * 2.5 : effectiveCausticPhotons) / 64),causticMask?numLights:1);
      pass.setPipeline(photonResolve);
      pass.setBindGroup(0, resolveBg);
      pass.dispatchWorkgroups(262144/64);
      pass.end();
    } else if (causticsActive) {
      this.profiler.recordSkippedPass('1b. Caustic Photons -> Surfels');
    }

    if (useRayQueue) {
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
            { binding: 13, resource: { buffer: this.surfelUniformBuf } },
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

    // Both trace stages use the same padded queue and checkerboard mapping.
    {
      const halfW = Math.ceil(this.traceW / 2);
      const wgX = useRayQueue ? Math.ceil(halfW / 16) * 2 : Math.ceil(halfW / 8);
      const wgY = Math.ceil(this.traceH / 8);
      // The glass stage only needs its output target AFTER opaque tracing.
      // Reuse it for primary visibility. Both queue parities carry the same
      // history checks and RNG indices as the inlined trace path.
      const visibility=this.visibilityPipeline;
      const visibilityInput=visibility?this.rawDirectGlassTex!:this.tempDirPair![tRead];
      if(visibility){
        const group=this.getBg('visibility_'+gCur+'_'+tRead,()=>this.device.createBindGroup({
          layout:visibility.getBindGroupLayout(0),
          entries:[
            {binding:0,resource:{buffer:this.traceUniformBuf}},
            {binding:1,resource:this.getView(curWorldPosTex)},
            {binding:2,resource:this.getView(worldNormGPU)},
            {binding:4,resource:this.getView(matExtraGPU)},
            {binding:7,resource:{buffer:this.bvhNodesBuf!}},
            {binding:8,resource:{buffer:this.triGeomBuf!}},
            {binding:15,resource:this.getView(this.rawDirectGlassTex!)},
            {binding:21,resource:this.getView(curGeomNormTex)},
            {binding:25,resource:this.getView(this.traceJobs!)},
            {binding:27,resource:this.getView(this.tempDirPair![tRead])}
          ]
        }));
        const pass=enc.beginComputePass({label:'Primary visibility',
          timestampWrites:this.profiler.timestampWritesFor('1d. Primary visibility')});
        pass.setPipeline(visibility);
        pass.setBindGroup(0,group);
        pass.dispatchWorkgroups(wgX,wgY,2);
        pass.end();
      }
      const [reflection, lighting] = this.tracePair();
      const bindTrace = (pipeline: GPUComputePipeline, stage: string, specOutput = this.rawSpecTex!) =>
        this.getBg(`p2_${stage}_${this.hasTransmissive}_${gActiveIdx}_${gCur}_${tRead}`, () => this.device.createBindGroup({
          layout: pipeline.getBindGroupLayout(0),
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
            { binding: 16, resource: this.getView(specOutput) },
            { binding: 17, resource: this.getView(this.rawEmiNeeTex!) },
            { binding: 18, resource: this.getView(this.hdriGpu.texture) },
            { binding: 19, resource: this.hdriGpu.sampler },
            { binding: 20, resource: this.getView(this.hdriGpu.cdfTex) },
            { binding: 21, resource: this.getView(curGeomNormTex) },
            { binding: 25, resource: this.getView(this.traceJobs!) },
            { binding: 26, resource: this.getView(this.tempIndPair![tRead]) },
            { binding: 27, resource: this.getView(visibilityInput) },
            { binding: 28, resource: this.getView(this.tempSpecPair![tRead]) },
            ...(this.localCaster?[{binding:30,resource:{buffer:this.surfelUniformBuf}}]:[]),
          ],
        }));
      const reflections = reflection.get(), lights = lighting.get();
      const reflectionGroup = bindTrace(reflections, 'reflection');
      const lightingGroup = bindTrace(lights, 'lighting');
      const pass = enc.beginComputePass({
        label: 'Hybrid reflection and lighting',
        timestampWrites: this.profiler.timestampWritesFor('2. Opaque/SSS Trace + RIS + TLAS'),
      });
      // The first dispatch writes the reflected radiance into the first
      // vec4 of each candidate. The second reads it before filling that
      // reservoir. Separate dispatches order the storage accesses on GPU.
      pass.setPipeline(reflections);
      pass.setBindGroup(0, reflectionGroup);
      pass.dispatchWorkgroups(wgX, wgY, 2);
      pass.setPipeline(lights);
      pass.setBindGroup(0, lightingGroup);
      pass.dispatchWorkgroups(wgX, wgY, 2);
      pass.end();
      if(nativeMetal){
        // Reuse the compiled reflection traversal. One Z group addresses
        // the native grid directly, two groups run the scheduled jobs above.
        // The uncommitted history slot is free until lighting resolve reads it.
        const detail=bindTrace(reflections, 'metal_'+taaWrite, this.taaHistPair![taaWrite]);
        const polish=enc.beginComputePass({label:'Native polished metal',
          timestampWrites:this.profiler.timestampWritesFor('2a. Native polished metal')});
        polish.setPipeline(reflections);
        polish.setBindGroup(0,detail);
        polish.dispatchWorkgroups(Math.ceil(this.fullW/8),Math.ceil(this.fullH/8));
        polish.end();
      }
    }

    // Pass 2b. Trace only glass and tagged light paths.
    let effectiveRawDirect = this.rawDirectTex;
    let effectiveRawSpec = this.rawSpecTex;
    if (this.hasTransmissive !== 0) {
      // The first word counts allocated tiles. The second counts visible
      // glass, including paths that reuse history. Keep cached tiles intact.
      if(refineGlass){
        if(opticalMode===1)enc.clearBuffer(this.nativeVisibilityBuffer!,0,8);
        else enc.clearBuffer(this.nativeVisibilityBuffer!,4,4);
      }
      const glassPipeline = this.glass.get();
      const bg = this.getBg(`p2b_${gActiveIdx}_${gCur}`, () =>
        this.device.createBindGroup({
          layout: glassPipeline.getBindGroupLayout(0),
          entries: [
            ...(this.windowPipeline?[{binding:25,resource:{buffer:this.nativeVisibilityBuffer!}}]:[]),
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
            { binding: 21, resource: this.getView(curGeomNormTex) },
          ],
        })
      );
      const pass = enc.beginComputePass({
        label: 'GlassTraceV15',
        timestampWrites: this.profiler.timestampWritesFor('2b. Glass Refraction + Shadows'),
      });
      // Dispatch boundaries make the coverage count and the aligned raw
      // specular writes visible before the coarse glass pass reads them.
      if(refineGlass){
        const count=this.countGlass!.get();
        const inputs=this.getBg('optical_area_'+gCur,()=>this.device.createBindGroup({
          layout:count.getBindGroupLayout(0),
          entries:[
            {binding:0,resource:{buffer:this.traceUniformBuf}},
            {binding:1,resource:this.getView(curWorldPosTex)},
            {binding:2,resource:this.getView(worldNormGPU)},
            {binding:3,resource:this.getView(albedoMetGPU)},
            {binding:4,resource:this.getView(matExtraGPU)},
            {binding:25,resource:{buffer:this.nativeVisibilityBuffer!}},
          ],
        }));
        pass.setPipeline(count);
        pass.setBindGroup(0,inputs);
        pass.dispatchWorkgroups(Math.ceil(this.traceW/8),Math.ceil(this.traceH/8));

        const optics=this.traceWindows!.get();
        const group=this.getBg('optics_'+gCur+'_'+gActiveIdx,()=>this.device.createBindGroup({
          layout:optics.getBindGroupLayout(0),
          entries:[
            {binding:0,resource:{buffer:this.traceUniformBuf}},
            {binding:1,resource:this.getView(curWorldPosTex)},
            {binding:2,resource:this.getView(worldNormGPU)},
            {binding:3,resource:this.getView(albedoMetGPU)},
            {binding:4,resource:this.getView(matExtraGPU)},
            {binding:5,resource:this.getView(this.albedoAtlasTex!)},
            {binding:6,resource:this.atlasSampler},
            {binding:9,resource:{buffer:this.bvhNodesBuf!}},
            {binding:10,resource:{buffer:this.triGeomBuf!}},
            {binding:11,resource:{buffer:this.triShadeBuf!}},
            {binding:12,resource:{buffer:gOut}},
            {binding:13,resource:{buffer:this.hashMetaBuf!}},
            {binding:14,resource:{buffer:this.hashIndicesBuf!}},
            {binding:15,resource:this.getView(this.renderSssOutTex!)},
            {binding:16,resource:this.getView(this.rawSpecTex!)},
            {binding:17,resource:this.getView(this.hdriGpu.texture)},
            {binding:18,resource:this.hdriGpu.sampler},
            {binding:22,resource:this.getView(this.surfaceAtlasTex!)},
            {binding:23,resource:{buffer:this.surfaceMaterialsBuf!}},
            {binding:25,resource:{buffer:this.nativeVisibilityBuffer!}},
          ]
        }));
        pass.setPipeline(optics);
        pass.setBindGroup(0,group);
        pass.dispatchWorkgroups(Math.ceil(this.fullW/8),Math.ceil(this.fullH/8));
      }
      pass.setPipeline(glassPipeline);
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

    if (this.tilePipeline && this.diffuseTiles) {
      const bg = this.getBg(`diffuseTiles_${gCur}`,()=>this.device.createBindGroup({
        layout:this.tilePipeline!.getBindGroupLayout(0),
        entries:[
          {binding:0,resource:{buffer:this.temporalUniformBuf}},
          {binding:1,resource:this.getView(curWorldPosTex)},
          {binding:2,resource:this.getView(curGeomNormTex)},
          {binding:3,resource:this.getView(this.rawIndirectTex!)},
          {binding:4,resource:{buffer:this.diffuseTiles!}},
        ]
      }));
      const pass=enc.beginComputePass({label:'Diffuse footprints',timestampWrites:this.profiler.timestampWritesFor('3b. Diffuse footprints')});
      pass.setPipeline(this.tilePipeline);
      pass.setBindGroup(0,bg);
      pass.dispatchWorkgroups(Math.ceil(this.traceW/8),Math.ceil(this.traceH/8));
      pass.end();
    }

    // Pass 4: Zero-Wobble Split SVGF Temporal
    {
      // Reapplying the spatial wavelet to its own output causes slow
      // contrast and energy loss, even with the camera locked. Linked
      // diffuse has a spatial prior already. Filter it for display only.
      const feedbackIndex = this.world.active ? -1 : (atrousCount - 2) & 1;
      const indirectHistory = feedbackIndex < 0 ? this.tempIndPair![tRead] : this.atrousIndPair[feedbackIndex];
      const bg = this.getBg(`p4_${tRead}_${this.hasTransmissive}_${gCur}_${feedbackIndex}_${gActiveIdx}`, () =>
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
            { binding: 18, resource: { buffer: gOut } },
            { binding: 19, resource: { buffer: this.hashMetaBuf! } },
            { binding: 20, resource: { buffer: this.hashIndicesBuf! } },
            { binding: 21, resource: { buffer: this.diffuseTiles ?? gOut } },
            { binding: 22, resource: { buffer: this.previousField ?? gOut } },
            { binding: 24, resource: { buffer: this.surfelUniformBuf } },
            {binding:31, resource:{buffer:this.candResBuf!}},
            ...(this.opticalPass?[{binding:23,resource:this.getView(albedoMetGPU)}]:[]),
            ...(this.localCaster?[{binding:30,resource:{buffer:this.surfelUniformBuf}}]:[]),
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

    // Pass 5: Split edge-aware wavelet. The penultimate diffuse output survives until next frame.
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
              { binding: 10, resource: this.getView(albedoMetGPU) },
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
      if(separate && this.additionalPipeline){
        const pipeline=this.additionalPipeline;
        // Glass and temporal filtering have consumed opaque visibility.
        // Reconstruct before the finite disk guide borrows it again.
        const reconstruct=additionalMask!==0;
        const bg=this.getBg('additional_'+gCur+'_'+Number(reconstruct),()=>this.device.createBindGroup({
          layout:pipeline.getBindGroupLayout(0),entries:[
            {binding:0,resource:{buffer:this.traceUniformBuf}},
            {binding:1,resource:this.getView(curWorldPosTex)},
            {binding:2,resource:this.getView(worldNormGPU)},
            {binding:5,resource:this.getView(this.albedoAtlasTex!)},
            {binding:6,resource:this.atlasSampler},
            {binding:9,resource:{buffer:this.bvhNodesBuf!}},
            {binding:10,resource:{buffer:this.triGeomBuf!}},
            {binding:11,resource:{buffer:this.triShadeBuf!}},
            {binding:15,resource:this.getView(reconstruct?this.rawDirectTex!:this.rawEmiNeeTex!)},
            {binding:21,resource:this.getView(curGeomNormTex)},
            {binding:23,resource:{buffer:this.surfaceMaterialsBuf!}}
          ]}));
        const pass=enc.beginComputePass({label:'Additional emitters',
          timestampWrites:this.profiler.timestampWritesFor('5b. Additional visibility')});
        pass.setPipeline(pipeline);
        pass.setBindGroup(0,bg);
        const block=this.quadLights?4:8;
        pass.dispatchWorkgroups(Math.ceil(this.traceW/block),Math.ceil(this.traceH/block));
        pass.end();
        if(reconstruct){
          const receiver=this.additionalFilter!;
          const inputs=this.getBg('additionalReceiver_'+gCur,()=>this.device.createBindGroup({
            layout:receiver.getBindGroupLayout(0),entries:[
              {binding:0,resource:{buffer:this.traceUniformBuf}},
              {binding:1,resource:this.getView(curWorldPosTex)},
              {binding:7,resource:this.getView(this.rawDirectTex!)},
              {binding:15,resource:this.getView(this.rawEmiNeeTex!)},
              {binding:21,resource:this.getView(curGeomNormTex)}
            ]}));
          const resolve=enc.beginComputePass({label:'Additional receiver',
            timestampWrites:this.profiler.timestampWritesFor('5b. Additional receiver')});
          resolve.setPipeline(receiver);
          resolve.setBindGroup(0,inputs);
          resolve.dispatchWorkgroups(Math.ceil(this.traceW/8),Math.ceil(this.traceH/8));
          resolve.end();
        }
      }
      // Borrow the full-size scattering target before it is used. The small
      // set of native shadow corrections stays out of the temporal history.
      if(finiteVisibility){
        // ReSTIR consumed rRead in pass 3 and wrote next frame's history
        // into rWrite. Reuse the old 48 bytes per cell for both queues.
        // Only the counters need clearing. Every active cell replaces its mask.
        enc.clearBuffer(rRead,0,8);
        const pass=enc.beginComputePass({label:'Finite source visibility',timestampWrites:this.profiler.timestampWritesFor('5d. Disk visibility')});
        const workers=Math.min(2048,Math.ceil(this.traceW*this.traceH/128));
        const run=(stage:'guide'|'project'|'sample'|'gather'|'receiver',step:ScenePipeline)=>{
          const pipeline=step.get();
          const trace=stage==='project' || stage==='sample';
          const group=this.getBg('finite_'+stage+'_'+this.resPing+'_'+gCur+'_'+lastAtrousIdx,()=>{
            const receiver=stage==='receiver';
            const entries:GPUBindGroupEntry[]=[{binding:0,resource:{buffer:this.traceUniformBuf}}];
            if(stage!=='gather')entries.push(
              {binding:1,resource:this.getView(curWorldPosTex)},
              {binding:21,resource:this.getView(curGeomNormTex)});
            if(stage!=='project')entries.push(
              {binding:7,resource:this.getView(receiver?this.rawDirectTex!:lastDirDst)},
              {binding:8,resource:this.getView(receiver?this.rawSpecTex!:this.rawEmiNeeTex!)});
            if(receiver || stage==='gather')entries.push(
              {binding:15,resource:this.getView(receiver?lastDirDst:this.rawDirectTex!)},
              {binding:16,resource:this.getView(receiver?this.rawEmiNeeTex!:this.rawSpecTex!)});
            if(trace || stage==='guide')entries.push({binding:2,resource:this.getView(worldNormGPU)});
            if(stage==='guide')entries.push({binding:4,resource:this.getView(matExtraGPU)});
            // A projected disk and its fallback rays only read geometry.
            if(trace)entries.push(
              {binding:9,resource:{buffer:this.bvhNodesBuf!}},
              {binding:10,resource:{buffer:this.triGeomBuf!}});
            if(stage==='sample')entries.push(
              {binding:5,resource:this.getView(this.albedoAtlasTex!)},
              {binding:6,resource:this.atlasSampler},
              {binding:11,resource:{buffer:this.triShadeBuf!}},
              {binding:23,resource:{buffer:this.surfaceMaterialsBuf!}});
            if(!receiver)entries.push({binding:26,resource:{buffer:rRead}});
            return this.device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries});
          });
          pass.setPipeline(pipeline);
          pass.setBindGroup(0,group);
          // Workers stride through the actual job count on GPU. No readback.
          if(trace)pass.dispatchWorkgroups(workers);
          else pass.dispatchWorkgroups(Math.ceil(this.traceW/8),Math.ceil(this.traceH/8));
        };
        run('guide',this.finiteGuide!);
        run('project',this.finiteProject!);
        run('sample',this.finiteSample!);
        run('gather',this.finiteGather!);
        run('receiver',this.finiteReceiver!);
        pass.end();
      }
      if(this.windowPipeline && this.hasTransmissive && div>1){
        const pipeline=this.windowPipeline.get();
        const group=this.getBg('window_'+gCur+'_'+lastAtrousIdx+'_'+gActiveIdx,()=>this.device.createBindGroup({
          layout:pipeline.getBindGroupLayout(0),
          entries:[
            {binding:0,resource:{buffer:this.traceUniformBuf}},
            {binding:1,resource:this.getView(curWorldPosTex)},
            {binding:2,resource:this.getView(worldNormGPU)},
            {binding:4,resource:this.getView(matExtraGPU)},
            {binding:5,resource:this.getView(this.albedoAtlasTex!)},
            {binding:6,resource:this.atlasSampler},
            {binding:7,resource:this.getView(lastDirDst)},
            {binding:25,resource:{buffer:this.nativeVisibilityBuffer!}},
            {binding:9,resource:{buffer:this.bvhNodesBuf!}},
            {binding:10,resource:{buffer:this.triGeomBuf!}},
            {binding:11,resource:{buffer:this.triShadeBuf!}},
            {binding:15,resource:this.getView(this.renderSssOutTex!)},
            {binding:21,resource:this.getView(curGeomNormTex)},
            {binding:23,resource:{buffer:this.surfaceMaterialsBuf!}}
          ]
        }));
        const pass=enc.beginComputePass({label:'Sun transmittance',
          timestampWrites:this.profiler.timestampWritesFor('5c. Sun transmittance')});
        pass.setPipeline(pipeline);
        pass.setBindGroup(0,group);
        pass.dispatchWorkgroups(Math.ceil(this.fullW/8),Math.ceil(this.fullH/8));
        pass.end();
      }else if(this.contactPipeline && div>1){
        const contact=this.contactPipeline.get();
        if(this.hull?.fit){
          const fit=enc.beginComputePass({label:'Sun hull fit',
            timestampWrites:this.profiler.timestampWritesFor('5h. Sun hull fit')});
          this.hull.record(this.device,fit,this.fitPipeline!.get(),this.traceUniformBuf,this.bvhNodesBuf!,this.triGeomBuf!);
          fit.end();
        }
        if(this.solar?.clear)enc.clearBuffer(this.nativeVisibilityBuffer!);
        const group=this.getBg('contact_'+gCur+'_'+lastAtrousIdx,()=>this.device.createBindGroup({
          layout:contact.getBindGroupLayout(0),
          entries:[
            ...(this.larchGuide?[{binding:34,resource:{buffer:this.larchTable!}}]:[]),
            ...(this.hull?[{binding:32,resource:{buffer:this.hull.buffer}}]:[]),
            ...(this.solar?[{binding:31,resource:{buffer:this.nativeVisibilityBuffer!}}]:[]),
            {binding:0,resource:{buffer:this.traceUniformBuf}},
            {binding:1,resource:this.getView(curWorldPosTex)},
            {binding:2,resource:this.getView(worldNormGPU)},
            {binding:4,resource:this.getView(matExtraGPU)},
            {binding:7,resource:{buffer:this.bvhNodesBuf!}},
            {binding:8,resource:{buffer:this.triGeomBuf!}},
            {binding:15,resource:this.getView(this.renderSssOutTex!)},
            {binding:21,resource:this.getView(curGeomNormTex)},
            ...(this.nativeSun?[
              {binding:27,resource:this.getView(lastDirDst)},
              ...(this.localCaster?[{binding:30,resource:{buffer:this.surfelUniformBuf}}]:[]),
            ]:[]),
          ]
        }));
        const pass=enc.beginComputePass({label:'Native contact visibility',
          timestampWrites:this.profiler.timestampWritesFor('5c. Native contact visibility')});
        const guide=this.larchGuide?.get();
        if(guide){
          const bin=this.getBg('larch_'+gCur+'_'+lastAtrousIdx,()=>this.device.createBindGroup({
            layout:guide.getBindGroupLayout(0),
            entries:[{binding:0,resource:{buffer:this.traceUniformBuf}},
              {binding:1,resource:this.getView(curWorldPosTex)},
              {binding:21,resource:this.getView(curGeomNormTex)},
              {binding:27,resource:this.getView(lastDirDst)},
              {binding:34,resource:{buffer:this.larchTable!}}]
          }));
          pass.setPipeline(guide);
          pass.setBindGroup(0,bin);
          pass.dispatchWorkgroups(Math.ceil(this.fullW/64),Math.ceil(this.fullH/64));
        }
        pass.setPipeline(contact);
        pass.setBindGroup(0,group);
        pass.dispatchWorkgroups(Math.ceil(this.fullW/8),Math.ceil(this.fullH/8));
        pass.end();
      }
      // During split resolve this frame's history output is still free.
      // Reuse it until TSR writes it. No persistent mirror buffers.
      if(this.mirrorPipeline && refineMirrors){
        const p=this.mirrorPipeline.get();
        const bg=this.getBg(`mirror_${taaWrite}_${gCur}_${gActiveIdx}_${lastAtrousIdx}`,()=>this.device.createBindGroup({
          layout:p.getBindGroupLayout(0),
          entries:[
            {binding:0,resource:{buffer:this.traceUniformBuf}},
            {binding:1,resource:this.getView(curWorldPosTex)},
            {binding:2,resource:this.getView(worldNormGPU)},
            {binding:3,resource:this.getView(albedoMetGPU)},
            {binding:4,resource:this.getView(matExtraGPU)},
            {binding:5,resource:this.getView(this.albedoAtlasTex!)},
            {binding:6,resource:this.atlasSampler},
            {binding:7,resource:{buffer:this.bvhNodesBuf!}},
            {binding:8,resource:{buffer:this.triGeomBuf!}},
            {binding:9,resource:{buffer:this.triShadeBuf!}},
            {binding:10,resource:{buffer:gOut}},
            {binding:11,resource:{buffer:this.hashMetaBuf!}},
            {binding:12,resource:{buffer:this.hashIndicesBuf!}},
            {binding:16,resource:this.getView(this.taaHistPair![taaWrite])},
            {binding:18,resource:this.getView(this.hdriGpu.texture)},
            {binding:19,resource:this.hdriGpu.sampler},
            {binding:21,resource:this.getView(curGeomNormTex)},
            {binding:22,resource:this.getView(this.surfaceAtlasTex!)},
            {binding:23,resource:{buffer:this.surfaceMaterialsBuf!}},
            {binding:24,resource:this.getView(emissiveGPU)},
            {binding:28,resource:this.getView(lastSpecDst)},
          ],
        }));
        const pass=enc.beginComputePass({label:'Reflected edges',
          timestampWrites:this.profiler.timestampWritesFor('5d. Reflected edges')});
        pass.setPipeline(p);
        pass.setBindGroup(0,bg);
        pass.dispatchWorkgroups(Math.ceil(this.fullW/8),Math.ceil(this.fullH/8));
        pass.end();
      }
      // Use the first SSS scratch slot for the unfiltered lighting. Finish
      // it in renderHdrTex before depth of field, upscaling or edge resolve.
      // The contact-visibility texture must survive for diagnostic readback.
      const metalFilter=this.metalPipeline && !localPolish && fineGloss && div>1 && !sssActive;
      // Pass 6 (V52 Zero-Halo 1-Eval-Per-Pixel Lighting Resolve at Render Resolution R -> -26.56% lighting work!)
      {
        const bg = this.getBg(`p6lite_${metalFilter?1:0}_${this.mirrorPipeline?taaWrite:0}_${tWrite}_${gActiveIdx}_${volForTaa}_${lastAtrousIdx}_${atrousCount}_${gCur}`, () =>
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
              ...(this.additionalPipeline?[{binding:13,resource:this.getView(this.rawEmiNeeTex!)}]:[]),
              ...(this.mirrorPipeline?[{binding:12,resource:this.getView(this.taaHistPair![taaWrite])}]:[]),
              // WGSL declares the refined glass input even with that branch disabled.
              { binding: 11, resource: this.getView(this.renderSssOutTex!) },
              ...(this.localCaster?[{binding:30,resource:{buffer:this.surfelUniformBuf}}]:[]),
              { binding: 15, resource: this.getView(metalFilter?this.sssTempTex!:this.renderHdrTex!) },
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
              { binding: 26, resource: this.getView(this.reactiveTex!) }, {binding:28,resource:{buffer:this.haloBits!}},{binding:29,resource:{buffer:this.candResBuf!}},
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
      if(this.overlayColor)this.blendForwardAlpha(enc,this.renderHdrTex!);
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
      }else if(metalFilter){
        const p=this.metalPipeline!.get();
        const bg=this.getBg('metalFilter_'+gCur,()=>this.device.createBindGroup({
          layout:p.getBindGroupLayout(0),entries:[
            {binding:0,resource:{buffer:this.traceUniformBuf}},
            {binding:1,resource:this.getView(this.sssTempTex!)},
            {binding:2,resource:this.getView(worldNormGPU)},
            {binding:3,resource:this.getView(albedoMetGPU)},
            {binding:4,resource:this.getView(curWorldPosTex)},
            {binding:5,resource:this.getView(this.renderHdrTex!)},
            {binding:6,resource:this.getView(curGeomNormTex)},
            {binding:7,resource:this.getView(matExtraGPU)},
          ]
        }));
        const pass=enc.beginComputePass({label:'Metal footprint',timestampWrites:this.profiler.timestampWritesFor('6m. Metal footprint')});
        pass.setPipeline(p);
        pass.setBindGroup(0,bg);
        pass.dispatchWorkgroups(Math.ceil(this.fullW/8),Math.ceil(this.fullH/8));
        pass.end();
      }

      if (lensBeforeSr) {
        // Both SSS passes have finished. Reuse the render-size intermediate.
        encodeDof(srInputTex, this.sssTempTex!);
        srInputTex = this.sssTempTex!;
      }

      // Pass 6c (V52): Pure-WGSL FSR2/DLAA/TSR Temporal Super-Resolution (R -> D) via @pmndrs/upscaler/core!
      if(this.onLightFrame && sourceMotion && this.edgeHistory){
        this.onLightFrame(`point motion ${pointTravel}, fast ${+fastTranslation}, retain ${+rapidSweep}, emission ${this.emissiveCount}, geometry ${+geometryMoved}, eye ${maxMatDiff}, reset ${+hardReset}, frame ${this.frameIndex}`);
      }
      let upscaledTex: GPUTexture;
      if(this.gameResolveActive){
        const pipe=this.gameResolvePipeline!;
        const [jx,jy]=displayJitter[this.gameFrames%displayJitter.length];
        const flags=resolveFlags(this.forceResetHistory || lensChanged || this.gameFrames===0,
          maxMatDiff>1e-7,geometryMoved,lightChanged);
        const ab=this.gameResolveData;
        new Uint32Array(ab,0,4).set([this.fullW,this.fullH,flags,this.gameFrames]);
        new Float32Array(ab,16,8).set([jx,jy,settings.upscaleSharpness??0.42,0,camPos.x,camPos.y,camPos.z,0]);
        this.device.queue.writeBuffer(this.gameResolveUniform!,0,ab);
        const target=dofActive!==post8Active ? this.dofSrcTex! : this.finalLinearTex!;
        const bg=this.getBg(`native_${gCur}_${taaRead}_${+sssActive}_${postTag(target)}`,()=>{
          const inputs=[srInputTex,this.taaHistPair![taaRead],this.velocityTex!,this.reactiveTex!,
            curWorldPosTex,prevWorldPosTex,curGeomNormTex,prevGeomNormTex,this.prevPosPredTex!];
          return this.device.createBindGroup({layout:pipe.getBindGroupLayout(0),entries:[
            {binding:0,resource:{buffer:this.gameResolveUniform!}},
            ...inputs.map((tex,i)=>({binding:i+1,resource:this.getView(tex)})),
            {binding:10,resource:this.atlasSampler},
            {binding:11,resource:this.getView(this.taaHistPair![taaWrite])},
            {binding:12,resource:this.getView(target)},
          ]});
        });
        const pass=enc.beginComputePass({label:'Native history',timestampWrites:this.profiler.timestampWritesFor('6c. Native history')});
        pass.setPipeline(pipe);
        pass.setBindGroup(0,bg);
        pass.dispatchWorkgroups(Math.ceil(this.fullW/8),Math.ceil(this.fullH/8));
        pass.end();
        upscaledTex=target;
        this.gameFrames++;
      } else if (useTemporalSr && this.temporalUpscaler) {
        if(this.nativeFootprints && guidedCoverage && !sssActive && !particlesActive){
          upscaledTex=srInputTex;
        }else{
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
            reset: this.forceResetHistory || lensChanged || (lightingCut && !rapidSweep),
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
        }
        const spheresOnly = this.hasSssMaterials && this.weave && this.reconstructLayers &&
            sphereMask!==0 && lensSamples===0 && !writeRawGi;
        if(this.coverage && !lensBeforeSr && (!this.hasTransmissive || this.layerCoverage) &&
           ((!this.hasSssMaterials && !sssActive) || spheresOnly)){
          const coverage=geometryMoved && this.movingCoverage ? this.movingCoverage : this.coverage;
          const resolved=this.reconstructLayers && lensSamples===0
            ? (dofActive!==post8Active ? this.dofSrcTex! : this.finalLinearTex!)
            : this.resolveEconomy && lensSamples===0 && !dofActive && !post8Active
            ? this.finalLinearTex! : this.sssTempTex!;
          upscaledTex=coverage.encode(enc,this.triGeomBuf!,this.bvhData!,curViewProj,srInputTex,
            upscaledTex,curWorldPosTex,this.layerCoverage?matExtraGPU:curGeomNormTex,resolved,name=>this.profiler.timestampWritesFor(name),
            this.reconstructLayers?{centered:this.nativeFootprints && guidedCoverage && !sssActive && !particlesActive,guided:guidedCoverage,display:unjitteredProj,raw:jitteredProj,velocity:this.velocityTex!,normals:curGeomNormTex,
              highlight:this.weave?{bits:this.haloBits!,eye:[camPos.x,camPos.y,camPos.z],lights:lightData,sphereMask,spheresOnly,paint:albedoMetGPU,lobes:this.finalRawGiTex!,normals:worldNormGPU,
              valid:guidedCoverage && !writeRawGi && this.resolveEconomy && this.fullW===this.displayW && this.fullH===this.displayH}:undefined,
              edges:this.edgeHistory?{
                // Reuse the native visibility target only on the matching opaque path.
                sun:this.weave?this.renderSssOutTex!:undefined,
                useSun:guidedCoverage && !!this.contactPipeline && div>1 && lightData[3]===1 && lightData[7]>0
                  ? (sunMoved?2:geometryMoved?1:0) : 0,
                old:this.taaHistPair![taaRead],next:this.taaHistPair![taaWrite],
                frame:this.frameIndex,reuse:guidedCoverage && !particlesActive && !hardReset && lightChanged===0 && this.lightingAge>0 && !geometryMoved &&
                  !sourceMotion && sameEnvironment && !lensChanged && !lensBeforeSr
                  ? (maxMatDiff<1e-7?'fixed':'motion') : undefined,
                classify:guidedCoverage || (this.refineMetal && skyGuide),
                valid:maxMatDiff<1e-7 && !geometryMoved && !particlesActive &&
                  !hardReset && !lensChanged && !lensBeforeSr && (lightChanged===2 || rapidSweep) && sourceMotion}:undefined,
              movingLamp:sourceMotion && (lightChanged===2 || rapidSweep) && !geometryMoved && !particlesActive}:undefined,this.triShadeBuf!);
        }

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
      const taaPipeline = this.legacyTaa.get();
      const totalPostFlips = (sssActive ? 1 : 0) + (dofActive ? 1 : 0) + (post8Active ? 1 : 0);
      const pass6ToDofSrc = (totalPostFlips & 1) === 1;
      curPostTex = pass6ToDofSrc ? this.dofSrcTex! : this.finalLinearTex!;
      {
        const pass6FinalOut = curPostTex;
        const bg = this.getBg(`p6_${tWrite}_${taaRead}_${gActiveIdx}_${volForTaa}_${lastAtrousIdx}_${atrousCount}_${pass6ToDofSrc ? 1 : 0}_${gCur}`, () =>
          this.device.createBindGroup({
            layout: taaPipeline.getBindGroupLayout(0),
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
              { binding: 29, resource: { buffer: this.candResBuf! } },
            ],
          })
        );
        const pass = enc.beginComputePass({
          label: 'UpsampleTaaRcasV10',
          timestampWrites: this.profiler.timestampWritesFor('6. Full-Res Principled + TAA'),
        });
        pass.setPipeline(taaPipeline);
        pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(this.fullW / 16), Math.ceil(this.fullH / 16));
        pass.end();
      }

      if(this.overlayColor)this.blendForwardAlpha(enc,curPostTex);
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
    if (runCausticPass) this.submittedCaustics.set(this.causticWords);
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
      this.usingSkyMoment = skyGuide;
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
    this.previousField?.destroy();
    this.changeTable?.destroy();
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
    this.world.dispose();
    this.coverage?.dispose();
    this.movingCoverage?.dispose();
    this.surfelUniformBuf.destroy();
    this.causticUniformBuf.destroy();
    this.hull?.dispose();
    this.nativeVisibilityBuffer?.destroy();
    this.traceUniformBuf.destroy();
    this.restirUniformBuf.destroy();
    this.temporalUniformBuf.destroy();
    this.atrousUniformBufs.forEach((b) => b.destroy());
    this.volumetricUniformBuf.destroy();
    this.taaUniformBuf.destroy();
    this.gameResolveUniform?.destroy();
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
    this.larchTable?.destroy();this.larchTable=undefined; this.traceJobs?.destroy();
    this.rawDirectTex?.destroy(); this.rawDirectGlassTex?.destroy();
    this.rawEmiNeeTex?.destroy(); this.rawIndirectTex?.destroy();
    this.diffuseTiles?.destroy();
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
    this.haloBits?.destroy();this.haloBits=null; this.reactiveTex?.destroy();
    this.sssTempTex?.destroy();
    this.dofSrcTex?.destroy();
    this.bloomTightTex?.destroy();
    this.bloomTempTex?.destroy();
    this.bloomWideTex?.destroy();
    this.finalLinearTex?.destroy(); this.finalRawGiTex?.destroy();
  }
}

function steadyAreaRig(lights:Float32Array,previous:Float32Array,count:number){
  let panel=false,turned=false
  for(let j=0;j<count*8;j+=8){
    const type=lights[j+3]
    if(type===-1)panel=true
    for(let k=0;k<8;k++){
      if(previous[j+k]===lights[j+k])continue
      if(type!==1||k>=3)return false
      turned=true
    }
  }
  return turned&&panel
}

function slowSunTurn(lights:Float32Array,previous:Float32Array,count:number){
  let turned=false
  for(let j=0;j<count*8;j+=8){
    let delta2=0
    for(let k=0;k<8;k++){
      if(previous[j+k]===lights[j+k])continue
      if(k>=3 || lights[j+3]!==1)return false
      const d=lights[j+k]-previous[j+k]
      delta2+=d*d
    }
    if(!(delta2<=.04*.04))return false
    if(delta2>0)turned=true
  }
  return turned
}

function launchEllipse(bvh:GpuSceneBvhData|null,instances:Float32Array,radius:number) {
  if(!bvh || bvh.staticTransRadius>0)return null
  let active=null
  for(const entry of bvh.dynamicInstances){
    if(!entry.hasTransmissive || !(instances[40*entry.slot+39]>.5))continue
    if(active)return null
    active=entry
  }
  if(!active?.photonAxes)return null
  const [a,b,c]=active.photonAxes,m=active.curModelMatrix.elements
  const x=a*Math.hypot(m[0],m[1],m[2])
  const y=b*Math.hypot(m[4],m[5],m[6])
  const z=c*Math.hypot(m[8],m[9],m[10])
  // A shape-only decision is stable as the light moves and the object
  // rotates. For a rotated scaled ellipsoid xy, yz and zx bound every
  // projection. Use the original disk for near-ties and tiny axes.
  const area=Math.max(x*y,y*z,z*x)
  if(!(Math.min(x,y,z)>1e-5 && area<.98*radius*radius))return null
  return {slot:active.slot,photonAxes:active.photonAxes,radius:Math.sqrt(area)}
}

function forwardAlpha(m:any){
  return !!(m && m.transparent && !m.depthWrite && m.blending===THREE.NormalBlending &&
    !m.alphaHash && !(m.alphaTest>0) && !(m.transmission>0) && !m.transmissionNode &&
    (m.isMeshStandardMaterial || m.isMeshBasicMaterial));
}
