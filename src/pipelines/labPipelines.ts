import * as THREE from 'three/webgpu';
import {
  Fn,
  abs,
  ambientOcclusion,
  cameraPosition,
  cameraFar,
  clamp,
  context,
  cross,
  dFdx,
  dFdy,
  diffuseColor,
  dot,
  emissive,
  exp,
  float,
  fract,
  length,
  log2,
  materialRoughness,
  materialAnisotropy,
  materialClearcoatRoughness,
  cameraWorldMatrix,
  clearcoatNormalView,
  transformDirection,
  atan,
  floor,
  materialAttenuationDistance,
  materialClearcoat,
  materialIOR,
  materialTransmission,
  max,
  metalness,
  min,
  mix,
  mrt,
  normalView,
  normalWorld,
  normalWorldGeometry,
  normalize,
  output,
  outputStruct,
  pass,
  positionView,
  positionWorld,
  pow,
  property,
  renderGroup,
  renderOutput,
  screenCoordinate,
  select,
  smoothstep,
  sqrt,
  texture,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import { GaussianGiEngine, GaussianGiSettings } from '../experiments/gaussianGiEngine';
import { HybridGaussianPtEngine, HybridPtSettings } from '../experiments/hybridGaussianPtEngine';
import { NVT_SLOTS, NeuralVirtualTextureManager } from '../experiments/neuralVirtualTexture';
import { LabSceneHandle } from '../scenes/sceneTypes';

// The SDK only needs the renderable parts of a scene, without lab controls or metrics.
type HybridScene = Pick<LabSceneHandle, 'scene' | 'lights' | 'trackEnvironmentReflections' | 'previewExposureEV'>;

export type RenderMode =
  | 'hybrid-gaussian-pt'
  | 'gaussian-probe'
  | 'gaussian-analytic'
  | 'raster'
  | 'ssgi'
  | 'vxgi'
  | 'pathtracer';

export type ViewMode = 'live' | 'split' | 'flip' | 'raw-gi' | 'ao' | 'ref';
export type ToneMapperMode = 'agx' | 'agx-neutral' | 'aces' | 'preview';
const TONE_MODES: Record<ToneMapperMode, number> = { agx: 0, 'agx-neutral': 1, aces: 2, preview: 3 };

/**
 * Unified Filmic View Transform + exact IEC 61966-2-1 sRGB OETF (0.00 ms extra cost!):
 *   - mode < 0.5: AgX Cinema (Blender 4.x AgX Punchy + selective photographic vibrance & rich shadow contrast)
 *   - mode < 1.5: AgX Neutral (pure Blender 4.x AgX Punchy)
 *   - mode >= 1.5: Narkowicz ACES Filmic (classic high-contrast filmic look)
 * Applied identically to BOTH Live Gaussian GI and Path-Traced Reference for exact FLIP parity.
 */
const tonemapAndSrgb = Fn(([linearIn, toneMode]: [any, any]) => {
  const xPos = max(linearIn, vec3(0.0));

  // --- Branch A: Blender 4.x AgX Punchy (Neutral & Cinema) ---
  const xAgx = xPos.mul(1.10);
  const insetR = xAgx.x.mul(0.842479062253094).add(xAgx.y.mul(0.0784335999999992)).add(xAgx.z.mul(0.0792237451477643));
  const insetG = xAgx.x.mul(0.0423282422610123).add(xAgx.y.mul(0.878468636469772)).add(xAgx.z.mul(0.0791661274605434));
  const insetB = xAgx.x.mul(0.0423756549057051).add(xAgx.y.mul(0.0784336)).add(xAgx.z.mul(0.879142973793104));
  const insetCol = max(vec3(insetR, insetG, insetB), vec3(1e-10));
  const lv = clamp(log2(insetCol).add(12.47393).div(16.5), vec3(0.0), vec3(1.0));
  const x2 = lv.mul(lv);
  const x4 = x2.mul(x2);
  const sig = x4.mul(x2).mul(15.5)
    .sub(x4.mul(lv).mul(40.14))
    .add(x4.mul(31.96))
    .sub(x2.mul(lv).mul(6.868))
    .add(x2.mul(0.4298))
    .add(lv.mul(0.1191))
    .sub(0.00232);
  const outR = sig.x.mul(1.19687900512017).sub(sig.y.mul(0.0980208811401368)).sub(sig.z.mul(0.0990297440797205));
  const outG = sig.x.mul(-0.0528968517574562).add(sig.y.mul(1.15190312990417)).sub(sig.z.mul(0.0989611768448433));
  const outB = sig.x.mul(-0.0529716355144438).sub(sig.y.mul(0.0980434501171241)).add(sig.z.mul(1.15107367264116));
  const agxDisp = clamp(vec3(outR, outG, outB), vec3(0.0), vec3(1.0));
  const linOut = pow(agxDisp, vec3(2.332));
  const lum = dot(linOut, vec3(0.2126, 0.7152, 0.0722));
  const agxNeutral = clamp(mix(vec3(lum), linOut, float(1.07)), vec3(0.0), vec3(1.0));

  // AgX Cinema Print-Film Harmony: protects rich dark shadow depth + gentle selective vibrance on muted stone/wood/skin
  const maxC = max(agxNeutral.x, max(agxNeutral.y, agxNeutral.z));
  const minC = min(agxNeutral.x, min(agxNeutral.y, agxNeutral.z));
  const curSat = maxC.sub(minC).div(max(maxC, float(0.05)));
  // Selective vibrance lifts subtle natural hues without ever over-driving saturated reds/oranges
  const vibBoost = float(1.0).add(float(0.11).mul(float(1.0).sub(curSat)));
  const cinemaSat = clamp(mix(vec3(lum), agxNeutral, vibBoost), vec3(0.0), vec3(1.0));
  // Subtle filmic shadow richness with protected near-black low-light toe + creamy highlight shoulder balance
  const shadowRich = pow(cinemaSat, vec3(1.028));
  const midShadowMask = smoothstep(float(0.015), float(0.06), lum).mul(float(1.0).sub(clamp(lum.mul(2.4), float(0.0), float(1.0))));
  const agxCinema = clamp(mix(cinemaSat, shadowRich, midShadowMask), vec3(0.0), vec3(1.0));

  // --- Branch B: Narkowicz ACES Filmic ---
  const acesMapped = clamp(
    xPos.mul(xPos.mul(2.51).add(0.03)).div(xPos.mul(xPos.mul(2.43).add(0.59)).add(0.14)),
    vec3(0.0),
    vec3(1.0)
  );

  const mapped = select(toneMode.lessThan(0.5), agxCinema, select(toneMode.lessThan(1.5), agxNeutral, acesMapped));

  // Exact IEC 61966-2-1 sRGB OETF
  const lo = mapped.mul(12.92);
  const hi = pow(mapped, vec3(1.0 / 2.4)).mul(1.055).sub(0.055);
  return vec3(
    select(mapped.x.lessThanEqual(0.0031308), lo.x, hi.x),
    select(mapped.y.lessThanEqual(0.0031308), lo.y, hi.y),
    select(mapped.z.lessThanEqual(0.0031308), lo.z, hi.z)
  );
});

/** Magma perceptual color map for GPU FLIP error visualization */
const magmaColor = Fn(([tIn]: [any]) => {
  const t = clamp(tIn, 0.0, 1.0);
  const c0 = vec3(0.001, 0.000, 0.014);
  const c1 = vec3(0.281, 0.060, 0.459);
  const c2 = vec3(0.716, 0.215, 0.475);
  const c3 = vec3(0.987, 0.535, 0.382);
  const c4 = vec3(0.987, 0.991, 0.749);
  const s = t.mul(4.0);
  const seg0 = mix(c0, c1, clamp(s, 0.0, 1.0));
  const seg1 = mix(c1, c2, clamp(s.sub(1.0), 0.0, 1.0));
  const seg2 = mix(c2, c3, clamp(s.sub(2.0), 0.0, 1.0));
  const seg3 = mix(c3, c4, clamp(s.sub(3.0), 0.0, 1.0));
  return select(
    s.lessThan(1.0),
    seg0,
    select(s.lessThan(2.0), seg1, select(s.lessThan(3.0), seg2, seg3))
  );
});

/** Approximate perceptual FLIP difference between two tone-mapped sRGB colors on GPU */
const approxFlipError = Fn(([liveSrgb, refSrgb]: [any, any]) => {
  const l = pow(clamp(liveSrgb, vec3(0.0), vec3(1.0)), vec3(2.2));
  const r = pow(clamp(refSrgb, vec3(0.0), vec3(1.0)), vec3(2.2));
  const lY = dot(l, vec3(0.2126, 0.7152, 0.0722));
  const rY = dot(r, vec3(0.2126, 0.7152, 0.0722));
  const dL = abs(pow(lY.add(1e-4), float(0.3333)).sub(pow(rY.add(1e-4), float(0.3333)))).mul(2.4);
  const lChroma = vec2(l.r.sub(l.g), l.b.sub(lY));
  const rChroma = vec2(r.r.sub(r.g), r.b.sub(rY));
  const dC = length(lChroma.sub(rChroma)).mul(1.8);
  const dE = length(vec2(dL, dC));
  return float(1.0).sub(exp(pow(dE.mul(1.4), float(1.25)).negate()));
});

export class LabPipelines {
  private renderer: THREE.WebGPURenderer;

  // G-Buffer MRT for Gaussian Proxy & Standard Raster pipelines (4 x rgba16float = 32 bytes/sample)
  private gbufferRT: THREE.RenderTarget;
  // V52 Decoupled Render-Res (R) Hybrid MRT for DLAA / TSR Quality / Balanced / Perf
  private blendTarget?: THREE.RenderTarget;
  private hybridGbufferRT: THREE.RenderTarget;
  private hybridRenderW = 2;
  private hybridRenderH = 2;
  private gbufferMRT: any;
  private hybridGbufferMRT: any;
  private linearGbufferMRT: any;
  private hybridContextNode: any = null;
  private readonly geometryLights:THREE.Object3D[]=[];
  private readonly geometryMasks:number[]=[];
  private uTexGradScale = uniform(1.0).setGroup(renderGroup);
  private uCutoutGradScale = uniform(1.0).setGroup(renderGroup);

  // Saved unjittered & jittered projection matrix scratch for Halton TAA / TSR + FP32 depth reconstruction
  private savedProjMatrix = new THREE.Matrix4();
  private savedProjInvMatrix = new THREE.Matrix4();
  private jitteredProjMatrix = new THREE.Matrix4();

  // Persistent Linear HDR RenderTarget storing the active mode's Live output (for exact GPU metric readback!)
  private liveLinearRT: THREE.RenderTarget;
  private liveRawGiRT: THREE.RenderTarget;
  private activeLiveGPUTexture: GPUTexture | null = null;

  // Step A: Combine G-Buffer + Gaussian GI into liveLinearRT ([0]=liveLinearHDR, [1]=rawGiAo)
  private gaussianResolveQuad: THREE.QuadMesh;
  private gaussianResolveMat: THREE.NodeMaterial;

  // Step B: Unified Display Quad (Live / Split Wipe / FLIP Heatmap / Raw GI / AO / Ref)
  private displayQuad: THREE.QuadMesh;
  private displayMat: THREE.NodeMaterial;

  // Uniforms
  private uViewMode = uniform(0);
  private uRenderMode = uniform(0); // 0=gaussian, 1=raster
  private uSplitPos = uniform(0.5);
  private uGiGain = uniform(1.15);
  private uSpecGain = uniform(0.85);
  private uHasRef = uniform(0);
  private uMicroDetailGain = uniform(1.0);
  private uToneMapper = uniform(TONE_MODES.preview);
  private uPreviewLift = uniform(0.0);
  private uLensVignette = uniform(0.0); // Natural cos^4 optical lens falloff (0 = pinhole/pure FLIP)
  private uLensCA = uniform(0.0); // Corner-only radial lateral chromatic aberration (0 at center!)
  private uNvtDebug = uniform(0.0).setGroup(renderGroup); // ?nvtdebug=1 tints active 16K NVT patch green/magenta; =2 shows raw NVT texture!
  // V44 4-Page Resident 2x2 Mipmapped Anisotropic NVT Uniforms (all in renderGroup -> uploaded every frame!)
  private uNvActiveMatIds = Array.from({ length: NVT_SLOTS }, () => uniform(-1).setGroup(renderGroup));
  private uNvRects = Array.from({ length: NVT_SLOTS }, () => uniform(new THREE.Vector4(0, 0, 0, 0)).setGroup(renderGroup));
  private uNvUvXforms = Array.from({ length: NVT_SLOTS }, () => uniform(new THREE.Vector4(1, 1, 0, 0)).setGroup(renderGroup));
  private uNvFlagsArr = Array.from({ length: NVT_SLOTS }, () => uniform(new THREE.Vector4(0, 1, 1, 0.20)).setGroup(renderGroup));
  private uNvTints = Array.from({ length: NVT_SLOTS }, () => uniform(new THREE.Vector4(1, 1, 1, 1)).setGroup(renderGroup));

  // Dynamic texture nodes
  private beautyTexNode: any;
  private worldPosTexNode: any;
  private albedoMetTexNode: any;
  private giTexNode: any;
  private specTexNode: any;
  private liveLinearTexNode: any;
  private liveRawGiTexNode: any;
  private refTexNode: any;
  private microDetailTexNode: any;
  private nvAlbTexNode: any;
  private nvDetTexNode: any;
  private neuralVt: NeuralVirtualTextureManager | null = null;
  private fallbackBlackTex: THREE.DataTexture;
  private neutralDetailTex: THREE.DataTexture;

  // Three.js Rival Baseline Pipelines (SSGI & VXGI) -> also write linear HDR into liveLinearRT!
  private ssgiScenePass: any = null;
  private ssgiNode: any = null;
  private ssgiResolveQuad: THREE.QuadMesh | null = null;
  private ssgiResolveMat: THREE.NodeMaterial | null = null;

  private vxgiScenePass: any = null;
  private vxgiNode: any = null;
  private vxgiResolveQuad: THREE.QuadMesh | null = null;
  private vxgiResolveMat: THREE.NodeMaterial | null = null;

  private ssgiFactory: ((...args: any[]) => any) | null = null;
  private vxgiFactory: ((...args: any[]) => any) | null = null;
  private loadingRivalMode = false;

  private baselineSceneId: string | null = null;
  private baselineCamera: THREE.PerspectiveCamera | null = null;

  private width = 2;
  private height = 2;

  constructor(renderer: THREE.WebGPURenderer, { enableNeuralTextures = false, rasterSlot, liveOnly = false }:
    {enableNeuralTextures?:boolean, rasterSlot?:(obj:THREE.Object3D)=>number, liveOnly?:boolean} = {}) {
    this.renderer = renderer;

    this.fallbackBlackTex = new THREE.DataTexture(new Uint8Array([0, 0, 0, 255]), 1, 1, THREE.RGBAFormat);
    this.fallbackBlackTex.needsUpdate = true;

    this.neutralDetailTex = new THREE.DataTexture(new Uint8Array([128, 128, 128, 128]), 1, 1, THREE.RGBAFormat);
    this.neutralDetailTex.colorSpace = THREE.NoColorSpace;
    this.neutralDetailTex.wrapS = THREE.RepeatWrapping;
    this.neutralDetailTex.wrapT = THREE.RepeatWrapping;
    this.neutralDetailTex.minFilter = THREE.LinearFilter;
    this.neutralDetailTex.magFilter = THREE.LinearFilter;
    this.neutralDetailTex.needsUpdate = true;
    this.microDetailTexNode = texture(this.neutralDetailTex);

    // V39 Camera-Adaptive 4x Neural Virtual Texturing (4xNomosWebPhoto_RealPLKSR -> effective 16K detail on zoom!)
    const gpuDevice: GPUDevice | undefined = (renderer.backend as any)?.device;
    if (typeof window !== 'undefined') {
      const dbg = new URLSearchParams(window.location.search).get('nvtdebug');
      this.uNvtDebug.value = dbg === '2' ? 2.0 : dbg === '1' ? 1.0 : 0.0;
    }
    if (gpuDevice && enableNeuralTextures) {
      this.neuralVt = new NeuralVirtualTextureManager(gpuDevice);
      this.nvAlbTexNode = texture(this.neuralVt.albThreeTex);
      this.nvDetTexNode = texture(this.neuralVt.detailThreeTex);
      // Silently pre-fetch & compile the 14 MB FP16 RealPLKSR model after initial frame renders
      setTimeout(() => this.neuralVt?.warmUp(), 1200);
    } else {
      this.nvAlbTexNode = texture(this.neutralDetailTex);
      this.nvDetTexNode = texture(this.neutralDetailTex);
    }

    const gbufferDepth = new THREE.DepthTexture(2, 2, THREE.FloatType);
    gbufferDepth.format = THREE.DepthFormat;

    this.gbufferRT = new THREE.RenderTarget(2, 2, {
      count: 4,
      type: THREE.HalfFloatType,
      format: THREE.RGBAFormat,
      minFilter: THREE.NearestFilter,
      magFilter: THREE.NearestFilter,
      depthBuffer: true,
      depthTexture: gbufferDepth,
    });
    (gbufferDepth as any).renderTarget = this.gbufferRT;
    this.gbufferRT.textures[0].name = 'output';
    this.gbufferRT.textures[1].name = 'worldPos';
    this.gbufferRT.textures[2].name = 'worldNorm';
    this.gbufferRT.textures[3].name = 'albedoMet';

    // V52 Decoupled Render-Res Hybrid G-Buffer MRT (R <= D for TSR Quality 0.75x / Balanced 0.67x / DLAA 1.0x)
    const hybridDepth = new THREE.DepthTexture(2, 2, THREE.FloatType);
    hybridDepth.format = THREE.DepthFormat;
    this.hybridGbufferRT = new THREE.RenderTarget(2, 2, {
      count: 4,
      type: THREE.HalfFloatType,
      format: THREE.RGBAFormat,
      minFilter: THREE.NearestFilter,
      magFilter: THREE.NearestFilter,
      depthBuffer: true,
      depthTexture: hybridDepth,
    });
    (hybridDepth as any).renderTarget = this.hybridGbufferRT;
    this.hybridGbufferRT.textures[0].name = 'output';
    this.hybridGbufferRT.textures[1].name = 'worldPos';
    this.hybridGbufferRT.textures[2].name = 'worldNorm';
    this.hybridGbufferRT.textures[3].name = 'albedoMet';

    // V52 Cached Hybrid-Only Negative Mip-LOD Bias Context (Astra §3.5: scales base-color texture gradients by R/D!)
    const baseCtxNode: any = (renderer as any).contextNode;
    const baseFlowData =
      baseCtxNode && typeof baseCtxNode.getFlowContextData === 'function'
        ? baseCtxNode.getFlowContextData()
        : {};
    this.hybridContextNode = context({
      ...baseFlowData,
      getTextureGradient: (tex: any, builder: any) => {
        if (builder?.shaderStage !== 'fragment') return null;
        const mat = builder?.material;
        if (!mat || !mat.map || tex?.value !== mat.map) {
          return null;
        }
        const coord = tex.getDefaultUV();
        const scale = mat.alphaTest > 0 ? this.uCutoutGradScale : this.uTexGradScale;
        return [dFdx(coord).mul(scale), dFdy(coord).mul(scale)];
      },
    });

    // V51 Safe PBR Roughness & Metalness TSL helpers:
    // Three.js WebGPU evaluates bare `roughness` as 0.0 (wet mirror gloss!) on MeshBasicMaterial (glTF KHR_materials_unlit),
    // MeshLambertMaterial, and MeshPhongMaterial. Defaulting non-PBR materials to matte 0.88 prevents ANY unlit scan
    // or non-PBR mesh from ever turning into shiny lacquer in the G-buffer!
    const safeRoughness = Fn((builder: any) => {
      const mat = builder?.material ?? builder?.context?.material;
      if (mat?.isMeshStandardMaterial || mat?.isMeshPhysicalMaterial) {
        // Use the unfiltered material/map value. The hybrid G-buffer already
        // integrates the final mapped normal's variance once below.
        return mat.roughnessNode ? float(mat.roughnessNode) : materialRoughness;
      }
      return float(0.88);
    }, 'float')();

    const safeMetalness = Fn((builder: any) => {
      const mat = builder?.material ?? builder?.context?.material;
      if (mat?.isMeshStandardMaterial || mat?.isMeshPhysicalMaterial) {
        return metalness;
      }
      return float(0.0);
    }, 'float')();

    this.gbufferMRT = mrt({
      output: output,
      worldPos: vec4(positionWorld, float(1.0)),
      worldNorm: vec4(normalWorld, safeRoughness),
      albedoMet: vec4(diffuseColor.rgb, safeMetalness),
    });

    // V9 Per-object dynamic uniforms for material.userData SSS & anisotropy metadata.
    // Using onReference + onObjectUpdate (same pattern as Three.js materialRefractionRatio) ensures
    // each RenderObject writes its own objectGroup uniform buffer with ZERO shader cache-key collisions
    // even when two materials share identical Three.js properties and differ only in userData/anisotropy.
    const matSssNegWeight = uniform(0)
      .onReference((frame: any) => frame?.material ?? null)
      .onObjectUpdate(({ material }: any) => {
        const w = material?.userData?.sss?.weight;
        return typeof w === 'number' && Number.isFinite(w) && w > 0
          ? -Math.min(1.0, Math.max(0.0, w))
          : 0.0;
      });

    const matOpaqueAniso = uniform(0)
      .onReference((frame: any) => frame?.material ?? null)
      .onObjectUpdate(({ material }: any) => {
        const ua = material?.userData?.anisotropy;
        if (typeof ua === 'number' && Number.isFinite(ua) && ua > 0) {
          return Math.min(1.0, Math.max(0.0, ua));
        }
        if (
          material?.isMeshPhysicalMaterial &&
          typeof material.anisotropy === 'number' &&
          Number.isFinite(material.anisotropy) &&
          material.anisotropy > 0
        ) {
          return Math.min(1.0, Math.max(0.0, material.anisotropy));
        }
        return 0.0;
      });

    const matSssOrSheenOrIrid = uniform(0)
      .onReference((frame: any) => frame?.material ?? null)
      .onObjectUpdate(({ material }: any) => {
        const sss = material?.userData?.sss;
        if (typeof sss?.weight === 'number' && Number.isFinite(sss.weight) && sss.weight > 0) {
          const t = typeof sss.thickness === 'number' && Number.isFinite(sss.thickness) ? sss.thickness : 0.28;
          // Two units per profile leave room for thickness in [0.02, 1].
          // IDs match scattering.wgsl and stay exactly representable in fp16.
          const id = ({ skin: 1, fruit: 2, foliage: 3, marble: 4, fabric: 5, bread: 6, wax: 7 } as Record<string, number>)[sss.profile] ?? 0;
          return id * 2 + Math.min(1, Math.max(0.02, t));
        }
        // v1.0 Free matExtra.a lane on opaque non-SSS/non-glass materials:
        //   > 0.02 -> KHR_materials_sheen (velvet/fabric)
        //   < -0.02 -> KHR_materials_iridescence (thin-film soap/titanium/car paint)
        if (material?.isMeshPhysicalMaterial) {
          const sh = material.sheen;
          if (typeof sh === 'number' && Number.isFinite(sh) && sh > 0.02) {
            return Math.min(1.0, sh);
          }
          const ir = material.iridescence;
          if (typeof ir === 'number' && Number.isFinite(ir) && ir > 0.02) {
            return -Math.min(1.0, ir);
          }
        }
        return 0.0;
      });

    // V10 Per-object Tri-Planar Generative Micro-Detail Synthesis uniforms (ZERO UV seams, infinite zoom crispness!)
    // Matched scans already contain their surface relief. Keep synthesized
    // pores and the final screen-space sharpening off those materials.
    const preserveScan = uniform(0)
      .onReference((frame: any) => frame?.material ?? null)
      .onObjectUpdate(({ material }: any) => material?.userData?.skipSuperRes ? 1 : 0)
      .greaterThan(0.5);
    const matMicroStr = uniform(0)
      .onReference((frame: any) => frame?.material ?? null)
      .onObjectUpdate(({ material }: any) => {
        const s = material?.userData?.microDetail?.strength;
        return typeof s === 'number' && Number.isFinite(s) && s > 0 ? Math.min(2.0, s) : 0.0;
      });

    const matMicroScale = uniform(7.0)
      .onReference((frame: any) => frame?.material ?? null)
      .onObjectUpdate(({ material }: any) => {
        const sc = material?.userData?.microDetail?.scale;
        return typeof sc === 'number' && Number.isFinite(sc) && sc > 0.1 ? sc : 7.0;
      });

    // V9 Safe per-material TSL helpers (no layout object -> per-material compilation with zero NaN/Inf/cache-key bugs
    // on mixed MeshStandardMaterial + MeshPhysicalMaterial scenes; Principled BSDF parity for Clearcoat, SSS & Anisotropy)
    const safeClearcoat = Fn((builder: any) => {
      const mat = builder?.material ?? builder?.context?.material;
      if (mat?.isMeshPhysicalMaterial && (mat.clearcoat > 0 || mat.clearcoatNode)) {
        return mat.clearcoatNode ? float(mat.clearcoatNode) : materialClearcoat;
      }
      return float(0.0);
    }, 'float')();

    const safeTransOrSss = Fn((builder: any) => {
      const mat = builder?.material ?? builder?.context?.material;
      if (mat?.isMeshPhysicalMaterial && (mat.transmission > 0 || mat.transmissionNode)) {
        return mat.transmissionNode ? float(mat.transmissionNode) : materialTransmission;
      }
      return matSssNegWeight;
    }, 'float')();

    const matDielectricF0 = uniform(-0.041)
      .onReference((frame: any) => frame?.material ?? null)
      .onObjectUpdate(({ material }: any) => {
        // Encodes exact physical dielectric F0 = ((ior - 1)/(ior + 1))^2 * specularIntensity as -(f0 + 0.001)
        // in free matExtra.g on opaque non-metals -> honors KHR_materials_ior & KHR_materials_specular with 0 extra bytes!
        const iorVal =
          material?.isMeshPhysicalMaterial && typeof material.ior === 'number' && Number.isFinite(material.ior)
            ? Math.max(1.0, Math.min(3.0, material.ior))
            : 1.5;
        const specInt =
          material?.isMeshPhysicalMaterial &&
          typeof material.specularIntensity === 'number' &&
          Number.isFinite(material.specularIntensity)
            ? Math.max(0.0, Math.min(1.0, material.specularIntensity))
            : material?.isMeshStandardMaterial || material?.isMeshPhysicalMaterial
              ? 1.0
              : 0.35;
        const r0 = (iorVal - 1.0) / (iorVal + 1.0);
        const f0 = Math.max(0.0, Math.min(0.16, r0 * r0 * specInt));
        return -(f0 + 0.001);
      });

    const anisoVector = Fn((builder: any) => {
      const mat = builder?.material ?? builder?.context?.material;
      if (mat?.isMeshPhysicalMaterial && (mat.anisotropy > 0 || mat.anisotropyNode)) {
        return mat.anisotropyNode ? vec2(mat.anisotropyNode) : materialAnisotropy;
      }
      return vec2(matOpaqueAniso, 0);
    }, 'vec2')();
    const safeIorOrAniso = Fn((builder: any) => {
      const mat = builder?.material ?? builder?.context?.material;
      if (mat?.isMeshPhysicalMaterial && (mat.transmission > 0 || mat.transmissionNode)) {
        return mat.iorNode ? float(mat.iorNode) : materialIOR;
      }
      // Metals (metalness > 0.25) carry anisotropy [0..1]; opaque dielectrics carry exact negative dielectric F0!
      return select(safeMetalness.greaterThan(float(0.25)), length(anisoVector), matDielectricF0);
    }, 'float')();

    // Keep surface tint separate from glass volume absorption. Signed material
    // IDs select the trace atlas, with negative values reserved for thin panes.
    const glassMaterial = uniform(0).onReference((f: any) => f?.material ?? null)
      .onObjectUpdate(({ material }: any) => {
        const id = material?.userData?.__bvhMaterialId ?? 0;
        return material?.thickness === 0 && !Number.isFinite(material?.attenuationDistance) ? -1 - id : id;
      });
    const scatterObject = uniform(0).onReference((f: any) => f?.object ?? null)
      .onObjectUpdate(({ object }: any) => object?.userData?.__bvhObjectId ?? 0);
    const glassPixel = safeTransOrSss.greaterThan(0.05);
    const scatterPixel = safeTransOrSss.lessThan(-0.05);
    // Preserve round(tag * 1024) for all motion consumers. A moving slot
    // has 64 exact fp16 substeps below its centre. In slot zero, two
    // negative fp16 exponent ranges hold all 2048 static receiver IDs.
    // The photon pass uses the same code in units of 1 / 2^23.
    const materialTag = rasterSlot ? select(glassPixel.or(scatterPixel), safeTransOrSss,
      uniform(0).onReference((f:any)=>f?.object ?? null)
        .onObjectUpdate(({object}:any)=>{
          const slot = rasterSlot(object);
          const id = object.userData?.__bvhObjectId ?? 0;
          if (slot) return (slot * 128 - (id & 63)) / 131072;
          if (!id) return 0;
          return -(id <= 1024 ? 1023 + id : 2 * (id - 1)) / 8388608;
        })) : safeTransOrSss;

    const safeInvAttenOrThick = Fn((builder: any) => {
      const mat = builder?.material ?? builder?.context?.material;
      if (mat?.isMeshPhysicalMaterial && (mat.transmission > 0 || mat.transmissionNode)) {
        if (
          !mat.attenuationDistanceNode &&
          (!Number.isFinite(mat.attenuationDistance) || mat.attenuationDistance <= 0)
        ) {
          return float(0.0);
        }
        const dist = mat.attenuationDistanceNode
          ? float(mat.attenuationDistanceNode)
          : materialAttenuationDistance;
        return float(1.0).div(max(dist, float(0.002)));
      }
      return matSssOrSheenOrIrid;
    }, 'float')();

    // V10.1 Texture-Adherent Sub-Millimeter Tri-Planar Micro-Detail Synthesis:
    //   - Roughness Adherence: smoothstep(0.22, 0.56, roughness) keeps mirror-glazed porcelain & polished metal
    //     100% glass-smooth with ZERO bumpy stone overlay, while matte/honed stone & rough crevices get fine micro-grain!
    //   - Cavity/Veining Adherence: locks micro-grain depth into darker veins, chips & weathered streaks of the real 4K scan!
    //   - Matte-Only Pore Roughening: NEVER polishes matte stone downward into wet clearcoat!
    const roughAdhere = smoothstep(float(0.22), float(0.56), safeRoughness);
    const baseLuma = dot(diffuseColor.rgb, vec3(0.2126, 0.7152, 0.0722));
    const veinAdhere = mix(float(1.35), float(0.75), clamp(baseLuma, float(0.0), float(1.0)));
    const effMicro = select(preserveScan, float(0), matMicroStr.mul(this.uMicroDetailGain).mul(roughAdhere).mul(veinAdhere));
    const absNW = abs(normalWorld);
    const wTriRaw = pow(absNW, vec3(4.0));
    const wTri = wTriRaw.div(max(wTriRaw.x.add(wTriRaw.y).add(wTriRaw.z), float(1e-4)));
    const sX = this.microDetailTexNode.sample(positionWorld.yz.mul(matMicroScale));
    const sY = this.microDetailTexNode.sample(positionWorld.xz.mul(matMicroScale));
    const sZ = this.microDetailTexNode.sample(positionWorld.xy.mul(matMicroScale));
    const detailSample = sX.mul(wTri.x).add(sY.mul(wTri.y)).add(sZ.mul(wTri.z));
    const grainDelta = detailSample.r.mul(2.0).sub(1.0);
    // Only roughen inside microscopic pores (never polish downward into glossy spots!)
    const poreRoughen = max(detailSample.a.mul(2.0).sub(1.0), float(0.0));
    const dUX = sX.g.mul(2.0).sub(1.0);
    const dVX = sX.b.mul(2.0).sub(1.0);
    const dUY = sY.g.mul(2.0).sub(1.0);
    const dVY = sY.b.mul(2.0).sub(1.0);
    const dUZ = sZ.g.mul(2.0).sub(1.0);
    const dVZ = sZ.b.mul(2.0).sub(1.0);
    const triPerturb = vec3(float(0.0), dUX, dVX).mul(wTri.x)
      .add(vec3(dUY, float(0.0), dVY).mul(wTri.y))
      .add(vec3(dUZ, dVZ, float(0.0)).mul(wTri.z));
    // Whisper-fine sub-mm normal relief & ultra-clean calcite micro-grain (never muddies luminous honed Carrara marble!)
    const baseTriNormal = normalize(normalWorld.add(triPerturb.mul(effMicro.mul(0.048))));

    // V40b/V44 Three.js 0.187 Shared RenderGroup 4-Page Resident 2x2 Atlas Lookup:
    //   Static Frame-1 `matStaticId` matches up to 4 simultaneously resident 16K/32K surfaces
    //   (e.g. wooden table + apple + lime + ceramic pot) using ONLY 2 texture bindings & 1 sample/px!
    const matStaticId = uniform(-2)
      .onReference((frame: any) => frame?.material ?? null)
      .onObjectUpdate(({ material }: any) => (material && typeof material.id === 'number' ? material.id : -2));

    // V42 UV-Jacobian Anisotropic Singular Values + Global Scale Deficit:
    //   Static Frame-1 `matTexDims` (actual width, height) + `matUvRepeat` let every pixel compute
    //   the exact minor & major singular values of the transformed UV Jacobian, catching BOTH giant
    //   low-TPM tables AND anisotropically grazing/stretched curved rims!
    const matTexDims = uniform(new THREE.Vector2(0, 0))
      .onReference((frame: any) => frame?.material ?? null)
      .onObjectUpdate(({ material }: any, self: any) => {
        const m = material as any;
        const img = m?.map?.image;
        if (!img) return self.value.set(0, 0);
        const w = img.naturalWidth || img.width || 0;
        const h = img.naturalHeight || img.height || 0;
        const rx = m.map?.repeat?.x ?? 1;
        const ry = m.map?.repeat?.y ?? 1;
        return self.value.set(w * Math.abs(rx), h * Math.abs(ry));
      });

    const matScaleDeficit = uniform(0)
      .onReference((frame: any) => frame?.material ?? null)
      .onObjectUpdate(({ material }: any) => {
        const m = material as any;
        if (!m || !m.map) return 0.0;
        const tpm = typeof m.userData?.v25TexelsPerMeter === 'number' ? m.userData.v25TexelsPerMeter : 7500;
        return Math.max(0.0, Math.min(1.0, (7000 - tpm) / 5000));
      });

    // V44 4-Page Resident 2x2 Atlas UV Projection + Winning Slot Selection (pure ALU -> 1 single mipmapped aniso fetch!)
    const nvMeshUv = uv();
    const evalNvSlot = (slotIdx: number) => {
      const uMatId = this.uNvActiveMatIds[slotIdx];
      const uRect = this.uNvRects[slotIdx];
      const uXform = this.uNvUvXforms[slotIdx];
      const uFlags = this.uNvFlagsArr[slotIdx];
      const uTint = this.uNvTints[slotIdx];
      const qx = float(slotIdx & 1);
      const qy = float((slotIdx >> 1) & 1);

      const isMat = select(abs(matStaticId.sub(uMatId)).lessThan(float(0.5)), float(1.0), float(0.0));
      const txUv = nvMeshUv.mul(uXform.xy).add(uXform.zw);
      const uW = select(uFlags.y.greaterThan(float(0.5)), fract(txUv.x), clamp(txUv.x, float(0.0), float(1.0)));
      const vW = select(uFlags.z.greaterThan(float(0.5)), fract(txUv.y), clamp(txUv.y, float(0.0), float(1.0)));
      const vImg = select(uFlags.x.greaterThan(float(0.5)), float(1.0).sub(vW), vW);
      const duRaw = select(uFlags.y.greaterThan(float(0.5)), fract(uW.sub(uRect.x)), uW.sub(uRect.x));
      const dvRaw = select(uFlags.z.greaterThan(float(0.5)), fract(vImg.sub(uRect.y)), vImg.sub(uRect.y));
      const localUvRaw = vec2(duRaw.mul(uRect.z), dvRaw.mul(uRect.w));
      const bDist = min(min(localUvRaw.x, float(1.0).sub(localUvRaw.x)), min(localUvRaw.y, float(1.0).sub(localUvRaw.y)));
      const activeMask = isMat.mul(select(uRect.z.greaterThan(float(0.001)), float(1.0), float(0.0)));
      const weight = smoothstep(float(0.0), float(0.06), bDist).mul(activeMask);
      // Inset clamped UV slightly inside [0.015..0.985] so even mip 7 (8x8/quadrant) NEVER touches adjacent quadrant!
      const localUv = clamp(localUvRaw, vec2(0.015), vec2(0.985));
      const atlasUv = vec2(qx, qy).add(localUv).mul(float(0.5));
      return { activeMask, weight, atlasUv, uRect, uXform, uFlags, uTint };
    };

    const s0 = evalNvSlot(0);
    const s1 = evalNvSlot(1);
    const s2 = evalNvSlot(2);
    const s3 = evalNvSlot(3);
    const nvActiveMask = max(max(s0.activeMask, s1.activeMask), max(s2.activeMask, s3.activeMask));

    const pick01 = s1.weight.greaterThan(s0.weight);
    const w01 = select(pick01, s1.weight, s0.weight);
    const uv01 = select(pick01, s1.atlasUv, s0.atlasUv);
    const rc01 = select(pick01, s1.uRect, s0.uRect);
    const xf01 = select(pick01, s1.uXform, s0.uXform);
    const fl01 = select(pick01, s1.uFlags, s0.uFlags);
    const tn01 = select(pick01, s1.uTint, s0.uTint);

    const pick23 = s3.weight.greaterThan(s2.weight);
    const w23 = select(pick23, s3.weight, s2.weight);
    const uv23 = select(pick23, s3.atlasUv, s2.atlasUv);
    const rc23 = select(pick23, s3.uRect, s2.uRect);
    const xf23 = select(pick23, s3.uXform, s2.uXform);
    const fl23 = select(pick23, s3.uFlags, s2.uFlags);
    const tn23 = select(pick23, s3.uTint, s2.uTint);

    const pickHi = w23.greaterThan(w01);
    const nvWeight = select(pickHi, w23, w01);
    const nvAtlasUv = select(pickHi, uv23, uv01);
    const winRect = select(pickHi, rc23, rc01);
    const winUvXform = select(pickHi, xf23, xf01);
    const winFlags = select(pickHi, fl23, fl01);
    const winTint = select(pickHi, tn23, tn01);

    // V52 Explicit Continuous-UV Gradients for 2x2 NVT Atlas + Negative Mip-LOD Bias (R/D):
    // Eliminates wrap/quadrant derivative spikes AND preserves crisp 16K NVT texels under 0.75x/0.67x TSR!
    const contUv = nvMeshUv.mul(winUvXform.xy);
    const imgContUv = vec2(contUv.x, select(winFlags.x.greaterThan(float(0.5)), contUv.y.negate(), contUv.y));
    const duv1 = dFdx(imgContUv);
    const duv2 = dFdy(imgContUv);
    const nvAtlasGradScale = winRect.zw.mul(float(0.5)).mul(this.uTexGradScale);
    const nvGradX = duv1.mul(nvAtlasGradScale);
    const nvGradY = duv2.mul(nvAtlasGradScale);

    const nvSrgb = this.nvAlbTexNode.sample(nvAtlasUv).grad(nvGradX, nvGradY).rgb;
    const nvLo = nvSrgb.div(float(12.92));
    const nvHi = pow(max(nvSrgb.add(float(0.055)).div(float(1.055)), vec3(0.0)), vec3(2.4));
    const nvSampleAlbLin = vec3(
      select(nvSrgb.x.lessThanEqual(float(0.04045)), nvLo.x, nvHi.x),
      select(nvSrgb.y.lessThanEqual(float(0.04045)), nvLo.y, nvHi.y),
      select(nvSrgb.z.lessThanEqual(float(0.04045)), nvLo.z, nvHi.z)
    ).mul(winTint.rgb);
    const nvSampleDet4 = this.nvDetTexNode.sample(nvAtlasUv).grad(nvGradX, nvGradY);
    const nvSampleDetail = nvSampleDet4.rgb.mul(2.0).sub(1.0);
    // V44 Mip-propagated Toksvig/LEAN slope variance sigma_s^2 -> converts distant sub-texel pores into smooth roughness!
    const nvSlopeVar = nvSampleDet4.a.mul(float(0.5));

    // V42 True Triangle Face Normal `Ng = cross(dPdx, dPdy)` (face-forward, with safe fallback on 1px slivers)
    const camDeltaG = cameraPosition.sub(positionWorld);
    const camDistG = length(camDeltaG);
    const viewDirG = normalize(camDeltaG);
    const dp1 = dFdx(positionWorld);
    const dp2 = dFdy(positionWorld);
    const faceCross = cross(dp1, dp2);
    const faceLen2 = dot(faceCross, faceCross);
    const ngRaw = select(
      faceLen2.greaterThan(float(1e-18)),
      faceCross.div(sqrt(max(faceLen2, float(1e-18)))),
      normalize(normalWorldGeometry)
    );
    const geomN = select(dot(ngRaw, viewDirG).lessThan(float(0.0)), ngRaw.negate(), ngRaw);

    // V42 Exact Anisotropic UV-Jacobian Singular Values (`minor` = directional starvation, `major` = minification):
    //   Catches grazing tabletops & stretched curved rims that are minified along one axis and starved along the other!
    const jX = dFdx(nvMeshUv).mul(matTexDims);
    const jY = dFdy(nvMeshUv).mul(matTexDims);
    const jA = dot(jX, jX);
    const jB = dot(jX, jY);
    const jC = dot(jY, jY);
    const jDisc = sqrt(max(jA.sub(jC).mul(jA.sub(jC)).add(jB.mul(jB).mul(4.0)), float(0.0)));
    const jMajor = sqrt(max(jA.add(jC).add(jDisc).mul(0.5), float(1e-12)));
    const jDet = abs(jX.x.mul(jY.y).sub(jX.y.mul(jY.x)));
    const jMinor = select(jMajor.greaterThan(float(1e-6)), jDet.div(jMajor), float(0.0));
    const localPxPerTexel = select(
      matTexDims.x.greaterThan(float(32.0)),
      float(1.0).div(max(jMinor, float(0.05))),
      float(0.0)
    );
    const localStretchDeficit = smoothstep(float(1.35), float(3.4), localPxPerTexel);
    const scaleNearFade = smoothstep(float(1.55), float(0.28), camDistG);
    const scaleRoughGate = smoothstep(float(0.16), float(0.40), safeRoughness);
    const combinedDeficit = max(matScaleDeficit.mul(scaleNearFade), localStretchDeficit);
    const scaleDefW = select(preserveScan, float(0), combinedDeficit.mul(scaleRoughGate));
    const wsScale = float(58.0);
    const wsX = this.microDetailTexNode.sample(positionWorld.yz.mul(wsScale));
    const wsY = this.microDetailTexNode.sample(positionWorld.xz.mul(wsScale));
    const wsZ = this.microDetailTexNode.sample(positionWorld.xy.mul(wsScale));
    const wsSample = wsX.mul(wTri.x).add(wsY.mul(wTri.y)).add(wsZ.mul(wTri.z));
    const wsPoreRgh = max(wsSample.a.mul(2.0).sub(1.0), float(0.0));
    const wsPerturb = vec3(float(0.0), wsX.g.mul(2.0).sub(1.0), wsX.b.mul(2.0).sub(1.0)).mul(wTri.x)
      .add(vec3(wsY.g.mul(2.0).sub(1.0), float(0.0), wsY.b.mul(2.0).sub(1.0)).mul(wTri.y))
      .add(vec3(wsZ.g.mul(2.0).sub(1.0), wsZ.b.mul(2.0).sub(1.0), float(0.0)).mul(wTri.z));

    // V42 Pre-Normalized Cotangent Frame + 100% Preserved Authored Normal Map!
    //   Fixes the 5,000x macro attenuation bug where |dP| * |dUV| fell far below the 1e-8 floor on close-ups,
    //   AND stops flattening 72% of the authored normal map when neural detail activates!
    const pScale = max(max(length(dp1), length(dp2)), float(1e-12));
    const dp1N = dp1.div(pScale);
    const dp2N = dp2.div(pScale);
    const uvScale = max(max(length(duv1), length(duv2)), float(1e-12));
    const duv1N = duv1.div(uvScale);
    const duv2N = duv2.div(uvScale);
    const uvValidChart = select(uvScale.greaterThan(float(1e-10)), float(1.0), float(0.0));
    const dp2perp = cross(dp2N, baseTriNormal);
    const dp1perp = cross(baseTriNormal, dp1N);
    const tVec = dp2perp.mul(duv1N.x).add(dp1perp.mul(duv2N.x));
    const bVec = dp2perp.mul(duv1N.y).add(dp1perp.mul(duv2N.y));
    const invMax = float(1.0).div(sqrt(max(max(dot(tVec, tVec), dot(bVec, bVec)), float(1e-12))));
    // V48 Grazing-Angle & Smooth-Cuticle NVT Normal Gate:
    //   - Smoothly fades NVT Scharr pigment-derived micro-bump toward grazing silhouettes (eliminates frosty sandy breakup on curved apple/lime rims!)
    //   - Scales gently on smooth waxy/lacquered dielectrics (r < 0.38) while keeping full crisp relief on tactile wood, stone & plaster!
    const grazNormFade = smoothstep(float(0.10), float(0.42), max(dot(geomN, viewDirG), float(0.0)));
    const smoothSpecGate = mix(float(0.28), float(1.0), smoothstep(float(0.22), float(0.58), safeRoughness));
    const nvNormGate = grazNormFade.mul(smoothSpecGate);
    const nvPerturb = tVec
      .mul(nvSampleDetail.x)
      .add(bVec.mul(nvSampleDetail.y))
      .mul(invMax.mul(winFlags.w).mul(nvWeight).mul(uvValidChart).mul(nvNormGate));
    const rawSynthNormal = normalize(baseTriNormal.add(nvPerturb).add(wsPerturb.mul(scaleDefW.mul(0.065).mul(grazNormFade))));

    // Reflection-normal correction adapted from three-gpu-pathtracer (MIT, see third-party/).
    // Prevents steep 4K pebble/bump normal maps from bending reflections below the geometric surface or collapsing
    // dot(N, V) -> 0 (which otherwise causes wet glossy tar/plastic mirror crescents on dry matte rubber & stone!).
    // Step 1: Ensure view vector is safely above shading normal hemisphere
    const ndvInit = dot(rawSynthNormal, viewDirG);
    const viewSafeN = normalize(mix(rawSynthNormal, geomN, smoothstep(float(0.08), float(-0.04), ndvInit)));
    // Step 2: Bend reflection normal back toward geomN ONLY if perfect mirror ray R dips below geometric surface!
    const reflR = viewSafeN.mul(dot(viewSafeN, viewDirG).mul(2.0)).sub(viewDirG);
    const iz = max(dot(viewDirG, geomN), float(0.001));
    const rThresh = min(iz.mul(0.9), float(0.01));
    const orthoN = viewSafeN.sub(geomN.mul(dot(viewSafeN, geomN)));
    const orthoLen = length(orthoN);
    const xAxis = select(orthoLen.greaterThan(float(1e-5)), orthoN.div(max(orthoLen, float(1e-5))), viewSafeN);
    const ix = dot(viewDirG, xAxis);
    const qA = max(ix.mul(ix).add(iz.mul(iz)), float(1e-6));
    const qB = qA.add(iz.mul(rThresh)).mul(2.0);
    const tPlusIz = rThresh.add(iz);
    const qC = tPlusIz.mul(tPlusIz);
    const disc = sqrt(max(qB.mul(qB).sub(qA.mul(qC).mul(4.0)), float(0.0)));
    const nz2 = clamp(
      select(ix.lessThan(float(0.0)), qB.add(disc), qB.sub(disc)).mul(0.25).div(qA),
      float(0.0),
      float(1.0)
    );
    const nxComp = sqrt(max(float(1.0).sub(nz2), float(0.0)));
    const nzComp = sqrt(nz2);
    const bentN = normalize(xAxis.mul(nxComp).add(geomN.mul(nzComp)));
    const synthNormal = select(dot(geomN, reflR).greaterThanEqual(rThresh), viewSafeN, bentN);

    // V48 Zero-Matte-Inflation Roughness Fidelity: preserves authored waxy sheen on fruit, wood & skin
    // while keeping crisp zero-mean micro-roughness breakup and gentle specular anti-aliasing!
    const baseRough = clamp(
      safeRoughness
        .add(poreRoughen.mul(effMicro.mul(0.016)))
        .add(wsPoreRgh.mul(scaleDefW.mul(0.022)))
        .add(nvSampleDetail.z.mul(nvWeight.mul(0.055))),
      float(0.04),
      float(1.0)
    );
    // Surgical Kaplanyan-Toksvig Specular AA: kills 1px sparkle without inflating satin fruit/wood into matte clay!
    const dNdx = dFdx(synthNormal);
    const dNdy = dFdy(synthNormal);
    const normVar = dot(dNdx, dNdx).add(dot(dNdy, dNdy));
    const aaRoughSq = clamp(
      baseRough.mul(baseRough)
        .add(min(normVar.mul(0.10), float(0.045)))
        .add(nvSlopeVar.mul(nvWeight.mul(0.08))),
      float(0.0016),
      float(1.0)
    );
    const synthRoughness = sqrt(aaRoughSq);
    const baseSynthAlb = diffuseColor.rgb.mul(clamp(float(1.0).add(grainDelta.mul(effMicro.mul(0.032))), float(0.94), float(1.06)));
    const blendedAlb = mix(baseSynthAlb, nvSampleAlbLin, nvWeight);
    const debugTintAlb = select(
      this.uNvtDebug.greaterThan(float(1.5)),
      nvSampleAlbLin,
      select(
        this.uNvtDebug.greaterThan(float(0.5)),
        mix(mix(blendedAlb, vec3(0.0, 1.0, 0.2), nvActiveMask.mul(0.55)), vec3(1.0, 0.0, 1.0), nvWeight.mul(0.75)),
        blendedAlb
      )
    );
    const synthAlbedo = debugTintAlb;

    // Keep the four existing MRTs. Non-emitting coated/brushed pixels reuse
    // emission RGB for an octahedral coat normal and independent roughness.
    const coatVector = Fn((builder: any) => {
      const mat = builder?.material ?? builder?.context?.material;
      if (mat?.isMeshPhysicalMaterial && (mat.clearcoat > 0 || mat.clearcoatNode)) {
        const n = transformDirection(clearcoatNormalView, cameraWorldMatrix);
        const r = mat.clearcoatRoughnessNode ? float(mat.clearcoatRoughnessNode) : materialClearcoatRoughness;
        return vec4(n, r);
      }
      return vec4(0, 0, 1, 0);
    }, 'vec4')();
    const coatN = coatVector.xyz.div(max(dot(abs(coatVector.xyz), vec3(1)), 1e-6));
    const octSign = vec2(select(coatN.x.lessThan(0), -1, 1), select(coatN.y.lessThan(0), -1, 1));
    const coatOct = select(coatN.z.lessThan(0), vec2(1).sub(abs(coatN.yx)).mul(octSign), coatN.xy);
    // Direction is periodic over pi. On brushed surfaces store 64 directions
    // and 31 coat levels as an exact half-float integer. Unbrushed surfaces
    // retain full half precision. Use the same basis as WGSL buildTBN.
    const brush = tVec.mul(anisoVector.x).add(bVec.mul(anisoVector.y));
    const up = select(abs(synthNormal.y).lessThan(0.9), vec3(0, 1, 0), vec3(1, 0, 0));
    const tx = cross(up, synthNormal);
    const ty = cross(synthNormal, tx);
    const turn = atan(dot(brush, ty), dot(brush, tx).add(1e-12)).div(Math.PI);
    const directionBin = floor(fract(turn.add(0.5 / 64)).mul(64));
    const brushed = safeIorOrAniso.greaterThan(0.001).and(glassPixel.not()).and(scatterPixel.not());
    const packed = select(brushed,
      directionBin.mul(31).add(floor(safeClearcoat.mul(30).add(0.5))).add(4).negate(),
      safeClearcoat.add(1).negate());
    const useMetadata = safeClearcoat.greaterThan(0).or(brushed).and(dot(emissive, emissive).lessThan(1e-12));
    const emissionOrFinish = select(useMetadata, vec4(coatOct, coatVector.w, packed), vec4(emissive, safeClearcoat));

    // A negative value encodes -1 - AO, including when AO is zero.
    const packedAO = select(preserveScan, float(-1).sub(ambientOcclusion), ambientOcclusion);
    this.hybridGbufferMRT = mrt({
      output: emissionOrFinish,
      worldPos: vec4(materialTag, safeIorOrAniso, select(scatterPixel, scatterObject, packedAO), safeInvAttenOrThick),
      worldNorm: vec4(synthNormal, select(
        glassPixel.and(glassMaterial.greaterThanEqual(0)).and(baseRough.lessThanEqual(.045)),
        baseRough,synthRoughness)),
      albedoMet: select(glassPixel, vec4(diffuseColor.rgb, glassMaterial), vec4(synthAlbedo, safeMetalness)),
    });

    // Conventional perspective depth rounds nearby surface layers to the
    // same float far from the eye. Encode view distance in the existing
    // float depth attachment. Clipping and material positions are unchanged.
    this.linearGbufferMRT=this.hybridGbufferMRT.merge(mrt({depth:positionView.z.negate().div(cameraFar)}));

    // Two-attachment live linear output RT: [0] = liveLinearHDR, [1] = vec4(rawIndirectHDR, ao)
    this.liveLinearRT = new THREE.RenderTarget(2, 2, {
      count: 2,
      type: THREE.HalfFloatType,
      format: THREE.RGBAFormat,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      depthBuffer: false,
    });
    this.liveLinearRT.textures[0].name = 'liveLinear';
    this.liveLinearRT.textures[1].name = 'rawGiAo';
    this.liveRawGiRT = this.liveLinearRT;

    this.beautyTexNode = texture(this.gbufferRT.textures[0]);
    this.worldPosTexNode = texture(this.gbufferRT.textures[1]);
    this.albedoMetTexNode = texture(this.gbufferRT.textures[3]);
    this.giTexNode = texture(this.fallbackBlackTex);
    this.specTexNode = texture(this.fallbackBlackTex);
    this.liveLinearTexNode = texture(this.liveLinearRT.textures[0]);
    this.liveRawGiTexNode = texture(this.liveLinearRT.textures[1]);
    this.refTexNode = texture(this.fallbackBlackTex);

    // --- Gaussian / Raster Linear Resolve Pass (writes [0]=liveLinearHDR, [1]=rawGi/AO via outputStruct) ---
    const gLitField = property('vec4');
    const gRawField = property('vec4');
    const gOutStruct = outputStruct(gLitField, gRawField);

    const resolveGaussianFn = Fn(() => {
      const uvCoord = uv();
      const beauty = this.beautyTexNode.sample(uvCoord).rgb;
      const wpMask = this.worldPosTexNode.sample(uvCoord).w;
      const am = this.albedoMetTexNode.sample(uvCoord);
      const giAO = this.giTexNode.sample(uvCoord);
      const spec = this.specTexNode.sample(uvCoord).rgb;

      const isSurface = wpMask.greaterThan(0.5);
      const albedo = am.rgb;
      const met = clamp(am.w, 0.0, 1.0);
      const diffGI = giAO.rgb.mul(albedo).mul(float(1.0).sub(met)).mul(this.uGiGain);
      const specGI = spec.mul(this.uSpecGain);
      const ao = clamp(giAO.w, 0.15, 1.0);

      const indirectTotal = select(isSurface, diffGI.add(specGI), vec3(0.0));
      const directAO = select(isSurface, beauty.mul(mix(float(1.0), ao, float(0.25))), beauty);
      const litLinear = select(
        this.uRenderMode.lessThan(float(0.5)),
        directAO.add(indirectTotal),
        beauty
      );

      gLitField.assign(vec4(litLinear, 1.0));
      gRawField.assign(vec4(indirectTotal, select(isSurface, ao, float(1.0))));
      return vec4(0.0);
    });

    this.gaussianResolveMat = new THREE.NodeMaterial();
    this.gaussianResolveMat.colorNode = resolveGaussianFn();
    this.gaussianResolveMat.outputNode = gOutStruct;
    this.gaussianResolveMat.depthTest = false;
    this.gaussianResolveMat.depthWrite = false;
    this.gaussianResolveMat.toneMapped = false;
    this.gaussianResolveQuad = new THREE.QuadMesh(this.gaussianResolveMat);

    // --- Unified Screen Display Pass (Live / Split / FLIP / Raw GI / AO / Ref) ---
    const displayFn = Fn(() => {
      const uvCoord = uv();
      const dCent = uvCoord.sub(vec2(0.5, 0.5));
      const r2 = dot(dCent, dCent);
      // Cubic corner-only lateral chromatic aberration (exact 0.00 px dead-center -> crisp hero focus!)
      const caOff = dCent.mul(r2).mul(this.uLensCA);
      const uvR = clamp(uvCoord.add(caOff), vec2(0.0, 0.0), vec2(1.0, 1.0));
      const uvB = clamp(uvCoord.sub(caOff), vec2(0.0, 0.0), vec2(1.0, 1.0));
      const liveR = this.liveLinearTexNode.sample(uvR).r;
      const liveCenter = this.liveLinearTexNode.sample(uvCoord).rgb;
      const liveG = liveCenter.g;
      const liveB = this.liveLinearTexNode.sample(uvB).b;
      // Natural optical cos^4 lens vignette in Linear HDR before AgX/ACES tonemapping
      const vigDenom = float(1.0).add(r2.mul(this.uLensVignette));
      const lensVig = float(1.0).div(vigDenom.mul(vigDenom));
      const liveLinear = vec3(liveR, liveG, liveB).mul(lensVig);

      // Match the progressive canvas. The display quad already bypasses renderer conversion.
      // Keep both inputs in linear HDR until this step and apply a single output transform.
      const preview = this.uToneMapper.equal(TONE_MODES.preview);
      const previewOutput = (rgb: any) =>
        renderOutput(vec4(max(rgb, vec3(0.0)), 1.0), THREE.ACESFilmicToneMapping, THREE.SRGBColorSpace).rgb;
      // Fade exposure compensation into the ACES shoulder. A common gain
      // preserves hue in near-white windows and saturated skin highlights.
      const lum = max(dot(liveLinear, vec3(0.2126, 0.7152, 0.0722)), 0.0);
      const gain = float(1).add(this.uPreviewLift.div(float(1).add(lum.mul(2))));
      const liveSrgb = select(
        preview,
        previewOutput(select(this.uViewMode.equal(0), liveLinear.mul(gain), liveCenter)),
        tonemapAndSrgb(liveLinear, this.uToneMapper)
      );

      // Break up coherent quantization contours on 8-bit displays. Stable
      // interleaved gradient noise, shared by all channels, half a code either
      // side of zero. Never send this signal back to the radiance history.
      const ij = floor(screenCoordinate.xy);
      const cell = fract(dot(ij,vec2(.06711056,.00583715)));
      const offset = fract(cell.mul(52.9829189)).sub(.5).mul(1 / 255);
      // The SDK presents only the live view. Stop building its shader here,
      // before the second and third tone maps and the comparison metrics.
      if (liveOnly) return vec4(liveSrgb.add(offset), 1.0);

      const rawGiAo = this.liveRawGiTexNode.sample(uvCoord);
      const refLinear = this.refTexNode.sample(uvCoord).rgb;
      const refSrgb = select(
        preview,
        previewOutput(refLinear),
        tonemapAndSrgb(refLinear.mul(lensVig), this.uToneMapper)
      );
      const rawGiSrgb = tonemapAndSrgb(rawGiAo.rgb.mul(1.8), this.uToneMapper);
      const aoSrgb = vec3(clamp(rawGiAo.w, 0.0, 1.0));

      const flipVal = select(
        this.uHasRef.greaterThan(0.5),
        approxFlipError(liveSrgb, refSrgb),
        float(0.0)
      );
      const flipSrgb = magmaColor(flipVal);

      const splitCol = select(
        this.uHasRef.greaterThan(0.5),
        select(uvCoord.x.lessThan(this.uSplitPos), liveSrgb, refSrgb),
        liveSrgb
      );

      const refOnlyCol = select(this.uHasRef.greaterThan(0.5), refSrgb, liveSrgb);

      const outCol = select(
        this.uViewMode.lessThan(float(0.5)),
        liveSrgb,
        select(
          this.uViewMode.lessThan(float(1.5)),
          splitCol,
          select(
            this.uViewMode.lessThan(float(2.5)),
            flipSrgb,
            select(
              this.uViewMode.lessThan(float(3.5)),
              rawGiSrgb,
              select(this.uViewMode.lessThan(float(4.5)), aoSrgb, refOnlyCol)
            )
          )
        )
      );
      return vec4(select(this.uViewMode.equal(0), outCol.add(offset), outCol), 1.0);
    });

    this.displayMat = new THREE.NodeMaterial();
    this.displayMat.fragmentNode = displayFn();
    this.displayMat.depthTest = false;
    this.displayMat.depthWrite = false;
    this.displayMat.toneMapped = false;
    this.displayQuad = new THREE.QuadMesh(this.displayMat);
  }

  /** Topology edits can reassign object, material and motion IDs without
   * changing a mesh's transform. Three caches object uniforms on static
   * draws, so invalidate the hybrid bindings when those IDs are rebuilt. */
  public invalidateSceneBindings(): void {
    this.hybridContextNode.needsUpdate = true;
  }

  private ensureHybridGbufferSize(w: number, h: number): void {
    const rw = Math.max(2, Math.floor(w));
    const rh = Math.max(2, Math.floor(h));
    if (rw === this.hybridRenderW && rh === this.hybridRenderH) return;
    this.hybridRenderW = rw;
    this.hybridRenderH = rh;
    this.hybridGbufferRT.setSize(rw, rh);
    if (this.hybridGbufferRT.depthTexture) {
      this.hybridGbufferRT.depthTexture.image.width = rw;
      this.hybridGbufferRT.depthTexture.image.height = rh;
      this.hybridGbufferRT.depthTexture.dispose();
      this.hybridGbufferRT.depthTexture.needsUpdate = true;
    }
  }

  // A light changes Three's material program even with shadow maps off.
  // Compile and draw with exactly the same light-free G-buffer layout.
  private renderGeometry(scene: THREE.Scene, camera: THREE.PerspectiveCamera): void {
    const lights=this.geometryLights,masks=this.geometryMasks;
    let count=0;
    try{
      scene.traverseVisible(obj=>{
        if(!(obj as THREE.Light).isLight)return;
        lights[count]=obj;
        masks[count++]=obj.layers.mask;
        obj.layers.mask=0;
      });
      this.renderer.render(scene,camera);
    }finally{
      for(let i=0;i<count;i++)lights[i].layers.mask=masks[i];
      lights.length=0;
    }
  }

  /** Warm Three's material variants on the real MRT without advancing lighting,
   * jitter, or reconstruction history. Skip scenes with render side effects. */
  public primeMaterials(scene: THREE.Scene, camera: THREE.PerspectiveCamera, linearDepth=false): void {
    let hooks = false;
    scene.traverseVisible(obj => {
      if (obj.onBeforeRender !== THREE.Object3D.prototype.onBeforeRender ||
          obj.onAfterRender !== THREE.Object3D.prototype.onAfterRender) hooks = true;
      const material = (obj as THREE.Mesh).material;
      if (material && (Array.isArray(material) ? material : [material]).some(m =>
        m && m.onBeforeRender !== THREE.Material.prototype.onBeforeRender)) hooks = true;
    });
    if (hooks) return;
    const renderer = this.renderer;
    const tone = renderer.toneMapping, cs = renderer.outputColorSpace;
    const shadows = renderer.shadowMap.enabled, background = scene.background;
    const mrt = renderer.getMRT(), target = renderer.getRenderTarget();
    const face = renderer.getActiveCubeFace(), level = renderer.getActiveMipmapLevel();
    const context = (renderer as any).contextNode;
    try {
      renderer.toneMapping = THREE.NoToneMapping;
      renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
      renderer.shadowMap.enabled = false;
      scene.background = new THREE.Color(0);
      this.ensureHybridGbufferSize(this.width, this.height);
      if (this.hybridContextNode) (renderer as any).contextNode = this.hybridContextNode;
      renderer.setMRT(linearDepth ? this.linearGbufferMRT : this.hybridGbufferMRT);
      renderer.setRenderTarget(this.hybridGbufferRT);
      this.renderGeometry(scene, new THREE.PerspectiveCamera().copy(camera, false));
    } finally {
      (renderer as any).contextNode = context;
      renderer.setMRT(mrt);
      renderer.setRenderTarget(target, face, level);
      scene.background = background;
      renderer.shadowMap.enabled = shadows;
      renderer.toneMapping = tone;
      renderer.outputColorSpace = cs;
    }
  }

  public setSize(width: number, height: number): void {
    const w = Math.max(2, Math.floor(width));
    const h = Math.max(2, Math.floor(height));
    if (w === this.width && h === this.height) return;
    this.width = w;
    this.height = h;
    this.gbufferRT.setSize(w, h);
    if (this.gbufferRT.depthTexture) {
      this.gbufferRT.depthTexture.image.width = w;
      this.gbufferRT.depthTexture.image.height = h;
      this.gbufferRT.depthTexture.dispose();
      this.gbufferRT.depthTexture.needsUpdate = true;
    }
    this.liveLinearRT.setSize(w, h);
  }

  public setReference(snapshot: { threeTexture: THREE.Texture } | null): void {
    if (snapshot) {
      this.refTexNode.value = snapshot.threeTexture;
      this.uHasRef.value = 1;
    } else {
      this.refTexNode.value = this.fallbackBlackTex;
      this.uHasRef.value = 0;
    }
  }

  public setViewParams(viewMode: ViewMode, splitPos: number, giGain: number, specGain: number): void {
    const viewMap: Record<ViewMode, number> = {
      live: 0,
      split: 1,
      flip: 2,
      'raw-gi': 3,
      ao: 4,
      ref: 5,
    };
    this.uViewMode.value = viewMap[viewMode];
    this.uSplitPos.value = splitPos;
    this.uGiGain.value = giGain;
    this.uSpecGain.value = specGain;
  }

  public setMicroDetailTexture(tex: THREE.Texture): void {
    this.microDetailTexNode.value = tex;
  }

  public setMicroDetailStrength(strength: number): void {
    this.uMicroDetailGain.value = strength;
  }

  public setToneMapper(mode: ToneMapperMode): void {
    this.uToneMapper.value = TONE_MODES[mode];
  }

  public setLensOptics(vignette: number, chromaticAberration: number): void {
    this.uLensVignette.value = Math.max(0.0, Math.min(1.2, vignette));
    this.uLensCA.value = Math.max(0.0, Math.min(0.015, chromaticAberration));
  }

  /** Returns the underlying GPUTexture of the current live linear HDR frame for exact GPU metric readback! */
  public getLiveLinearGPUTexture(): GPUTexture | null {
    if (this.activeLiveGPUTexture) return this.activeLiveGPUTexture;
    const backend: any = this.renderer.backend;
    return backend.get(this.liveLinearRT.textures[0])?.texture ?? null;
  }

  public getNeuralVirtualState() {
    return this.neuralVt?.state ?? null;
  }

  public resetNeuralVirtualTextures(root: THREE.Object3D | null = null): void {
    this.neuralVt?.resetForScene(root);
  }

  public invalidateBaselines(): void {
    this.ssgiNode?.dispose?.();
    this.vxgiNode?.dispose?.();
    this.ssgiResolveMat?.dispose();
    this.vxgiResolveMat?.dispose();
    this.ssgiScenePass = null;
    this.ssgiNode = null;
    this.ssgiResolveQuad = null;
    this.ssgiResolveMat = null;
    this.vxgiScenePass = null;
    this.vxgiNode = null;
    this.vxgiResolveQuad = null;
    this.vxgiResolveMat = null;
    this.baselineSceneId = null;
  }

  public markVxgiLightingDirty(): void {
    if (this.vxgiNode) this.vxgiNode.lightingNeedsUpdate = true;
  }

  public markVxgiGeometryDirty(): void {
    if (this.vxgiNode) this.vxgiNode.needsUpdate = true;
  }

  public renderReferenceOnly(sceneHandle: LabSceneHandle, camera: THREE.PerspectiveCamera): void {
    this.setViewParams('ref', 0.5, 1, 1);
    this.renderDisplayToScreen(sceneHandle, camera, null, false);
  }

  private renderDisplayToScreen(
    sceneHandle: HybridScene,
    camera: THREE.PerspectiveCamera,
    proxyOverlay: THREE.Object3D | null,
    showOverlay: boolean
  ): void {
    const prevTone = this.renderer.toneMapping;
    const prevCS = this.renderer.outputColorSpace;

    if (showOverlay && proxyOverlay) {
      // When inspecting the 3D Gaussian Proxy, render the scene WITH proxyOverlay enabled so depth occlusion works cleanly!
      proxyOverlay.visible = true;
      this.renderer.setRenderTarget(null);
      this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
      this.renderer.outputColorSpace = THREE.SRGBColorSpace;
      this.renderer.render(sceneHandle.scene, camera);
      this.renderer.outputColorSpace = prevCS;
      this.renderer.toneMapping = prevTone;
      return;
    }

    this.renderer.setRenderTarget(null);
    this.renderer.toneMapping = THREE.NoToneMapping;
    this.renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
    this.uPreviewLift.value = 2 ** (sceneHandle.previewExposureEV ?? 0) - 1;
    this.displayQuad.render(this.renderer);
    this.renderer.outputColorSpace = prevCS;
    this.renderer.toneMapping = prevTone;
  }

  /**
   * Renders our Gaussian Light Proxy pipeline (or Standard Raster baseline) -> liveLinearRT -> Display!
   */
  public renderGaussianOrRaster(
    sceneHandle: LabSceneHandle,
    camera: THREE.PerspectiveCamera,
    mode: 'gaussian-probe' | 'gaussian-analytic' | 'raster',
    gaussianEngine: GaussianGiEngine,
    settings: GaussianGiSettings,
    skyColor: THREE.Color,
    skyIntensity: number,
    proxyOverlay: THREE.Object3D | null
  ): void {
    const showOverlay = proxyOverlay ? proxyOverlay.visible : false;
    if (proxyOverlay) proxyOverlay.visible = false;

    const prevTone = this.renderer.toneMapping;
    const prevCS = this.renderer.outputColorSpace;
    this.renderer.toneMapping = THREE.NoToneMapping;
    this.renderer.outputColorSpace = THREE.LinearSRGBColorSpace;

    // 1. G-Buffer MRT pass
    this.renderer.setMRT(this.gbufferMRT);
    this.renderer.setRenderTarget(this.gbufferRT);
    this.renderer.clear();
    this.renderer.render(sceneHandle.scene, camera);
    this.renderer.setMRT(null);
    this.renderer.setRenderTarget(null);

    // 2. 4-pass pure WGSL Gaussian Light Proxy Compute Engine
    if (mode === 'gaussian-probe' || mode === 'gaussian-analytic') {
      const backend: any = this.renderer.backend;
      const wpGPU: GPUTexture | undefined = backend.get(this.gbufferRT.textures[1])?.texture;
      const wnGPU: GPUTexture | undefined = backend.get(this.gbufferRT.textures[2])?.texture;
      const amGPU: GPUTexture | undefined = backend.get(this.gbufferRT.textures[3])?.texture;

      if (wpGPU && wnGPU && amGPU) {
        gaussianEngine.ensureTargets(wpGPU.width, wpGPU.height, settings.probeStride);
        gaussianEngine.executeFrame(
          wpGPU,
          wnGPU,
          amGPU,
          camera,
          sceneHandle.lights,
          skyColor,
          skyIntensity,
          { ...settings, mode }
        );
        if (gaussianEngine.giThreeTex) this.giTexNode.value = gaussianEngine.giThreeTex;
        if (gaussianEngine.specThreeTex) this.specTexNode.value = gaussianEngine.specThreeTex;
      }
      this.uRenderMode.value = 0;
    } else {
      this.uRenderMode.value = 1;
    }

    // 3. Resolve linear HDR beauty + indirect GI into liveLinearRT
    this.renderer.setRenderTarget(this.liveLinearRT);
    this.gaussianResolveQuad.render(this.renderer);
    this.renderer.setRenderTarget(null);

    this.liveLinearTexNode.value = this.liveLinearRT.textures[0];
    this.liveRawGiTexNode.value = this.liveLinearRT.textures[1];
    this.activeLiveGPUTexture = null;

    this.renderer.outputColorSpace = prevCS;
    this.renderer.toneMapping = prevTone;

    // 4. Present unified display pass (Live / Split Wipe / FLIP Heatmap / Raw GI / AO / Ref)
    this.renderDisplayToScreen(sceneHandle, camera, proxyOverlay, showOverlay);
    if (proxyOverlay) proxyOverlay.visible = showOverlay;
  }

  /**
   * Renders our V3 BREAKTHROUGH pipeline:
   * Halton-Jittered G-Buffer -> Surfel Cache (8-ray+NEE) -> Split Direct/Emissive/GI/Mirrors
   * -> ReSTIR GI Spatiotemporal -> Split SVGF -> Joint Bilateral Upsample + Halton TAA + RCAS!
   */
  public renderHybridGaussianPt(
    sceneHandle: HybridScene,
    camera: THREE.PerspectiveCamera,
    hybridEngine: HybridGaussianPtEngine,
    settings: HybridPtSettings,
    skyColor: THREE.Color,
    skyIntensity: number,
    proxyOverlay: THREE.Object3D | null,
    present = true
  ): void {
    // V39/V42 Camera-Adaptive 4x/8x Neural Virtual Texturing + Reactive TAA Pulse on Page Publish!
    if (this.neuralVt && !this.neuralVt.onPatchUpdated) {
      this.neuralVt.onPatchUpdated = () => {
        hybridEngine.pulseNvtReactive();
      };
    }
    this.neuralVt?.tick(sceneHandle.scene, camera, this.width, this.height);
    const nvSlots = this.neuralVt?.slots;
    for (let s = 0; s < NVT_SLOTS; s++) {
      const sl = nvSlots?.[s];
      if (sl && sl.active && sl.material) {
        this.uNvActiveMatIds[s].value = (sl.material as any).id;
        this.uNvRects[s].value.copy(sl.rect);
        this.uNvUvXforms[s].value.copy(sl.uvXform);
        this.uNvFlagsArr[s].value.copy(sl.flags);
        this.uNvTints[s].value.copy(sl.tint);
      } else {
        this.uNvActiveMatIds[s].value = -1;
        this.uNvRects[s].value.set(0, 0, 0, 0);
      }
    }

    const showOverlay = proxyOverlay ? proxyOverlay.visible : false;
    if (proxyOverlay) proxyOverlay.visible = false;

    const prevTone = this.renderer.toneMapping;
    const prevCS = this.renderer.outputColorSpace;
    const prevShadows = this.renderer.shadowMap.enabled;
    const prevBg = sceneHandle.scene.background;

    this.renderer.toneMapping = THREE.NoToneMapping;
    this.renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
    this.renderer.shadowMap.enabled = false; // Zero shadow-map overhead!

    const bgColor = prevBg instanceof THREE.Color ? prevBg.clone() : new THREE.Color(0x06070a);
    sceneHandle.scene.background = new THREE.Color(0x000000);

    // Guarantee camera uses WebGPU [0..1] NDC Z projection BEFORE saving unjittered & adding jitter!
    if (camera.coordinateSystem !== THREE.WebGPUCoordinateSystem) {
      camera.coordinateSystem = THREE.WebGPUCoordinateSystem;
      camera.updateProjectionMatrix();
    }

    // V52 Decoupled Display (D) / Render (R) / Trace (T) Frame Plan + Exact Sub-Pixel Jitter:
    const upscaleMode = settings.upscaleMode ?? 'legacy-taa';
    const framePlan = hybridEngine.beginHybridFrame(this.width, this.height, upscaleMode,settings.lensRadius??0);
    this.ensureHybridGbufferSize(framePlan.renderW, framePlan.renderH);
    this.uTexGradScale.value = framePlan.renderW / Math.max(2, this.width) *
      hybridEngine.textureFootprint(framePlan.useViewOffset,settings.lensRadius??0);
    // A jittered lens samples the print several times per display pixel.
    // Recover almost one mip of cutout detail. Limit the bias in motion
    // when fewer subpixel samples contribute to the reconstructed color.
    this.uCutoutGradScale.value = (settings.lensRadius ?? 0) > 0 && framePlan.useViewOffset
      ? Math.max(0.4, this.uTexGradScale.value * (hybridEngine.isCameraMoving() ? 0.62 : 0.52))
      : 1.0;

    this.savedProjMatrix.copy(camera.projectionMatrix);
    this.savedProjInvMatrix.copy(camera.projectionMatrixInverse);
    const savedView = camera.view ? { ...camera.view } : null;
    const savedAspect = camera.aspect;

    if (framePlan.useViewOffset) {
      // Bit-exact @pmndrs/upscaler Three.js jitter convention (x right, y down in render pixels)
      // Jitter in render pixels inside the caller's existing sub-view.
      // Replacing its projection would send the raster and ray paths
      // through different parts of the scene on tiled or subpixel views.
      const view = savedView?.enabled ? savedView : null;
      const width = view?.width ?? framePlan.renderW;
      const height = view?.height ?? framePlan.renderH;
      camera.setViewOffset(
        view?.fullWidth ?? width,
        view?.fullHeight ?? height,
        (view?.offsetX ?? 0) + framePlan.jx * (width / framePlan.renderW),
        (view?.offsetY ?? 0) + framePlan.jy * (height / framePlan.renderH),
        width,
        height
      );
    } else if (framePlan.jx !== 0 || framePlan.jy !== 0) {
      camera.projectionMatrix.elements[8] += (framePlan.jx * 2.0) / Math.max(2, framePlan.renderW);
      camera.projectionMatrix.elements[9] += (framePlan.jy * 2.0) / Math.max(2, framePlan.renderH);
      camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
    }
    this.jitteredProjMatrix.copy(camera.projectionMatrix);
    const linearDepth=hybridEngine.useLinearDepth(camera,settings);

    // 1. Lightweight Jittered Geometry + Emissive + Depth32Float G-Buffer MRT pass at Render Res R
    const prevCtxNode = (this.renderer as any).contextNode;
    try {
      if (this.hybridContextNode) {
        (this.renderer as any).contextNode = this.hybridContextNode;
      }
      this.renderer.setMRT(linearDepth ? this.linearGbufferMRT : this.hybridGbufferMRT);
      this.renderer.setRenderTarget(this.hybridGbufferRT);
      this.renderer.clear();
    hybridEngine.overlayColor=undefined;
    if(!hybridEngine.hasForwardAlpha){
      this.renderGeometry(sceneHandle.scene,camera);
    }else{
      const scene=sceneHandle.scene,r=this.renderer,base=this.hybridGbufferRT;
      const transparent=new Set<THREE.Material>(),opaque=new Set<THREE.Material>();
      scene.traverseVisible(o=>{
        const list=(o as THREE.Mesh).material;
        if(!list)return;
        const visit=(m:THREE.Material)=>{if(m?.visible)(forwardAlpha(m)?transparent:opaque).add(m);};
        if(Array.isArray(list))list.forEach(visit);else visit(list);
      });
      const saved=r.getClearColor(new THREE.Color()),opacity=r.getClearAlpha();
      const auto=r.autoClear,background=scene.background;
      try{
        for(const m of transparent)m.visible=false;
        this.renderGeometry(scene,camera);
        if(transparent.size){
          for(const m of transparent)m.visible=true;
          for(const m of opaque)m.visible=false;
          if(!this.blendTarget){
            this.blendTarget=new THREE.RenderTarget(base.width,base.height,{
              type:THREE.HalfFloatType,format:THREE.RGBAFormat,depthBuffer:true,
              depthTexture:base.depthTexture,minFilter:THREE.NearestFilter,magFilter:THREE.NearestFilter
            });
          }
          const layer=this.blendTarget;
          layer.setSize(base.width,base.height);
          r.setMRT(null);
          r.setRenderTarget(layer);
          scene.background=null;
          r.autoClear=false;
          r.setClearColor(0,0);
          r.clear(true,false,false);
          r.render(scene,camera);
          hybridEngine.overlayColor=(r as any).backend.get(layer.texture)?.texture;
          if(!hybridEngine.overlayColor)throw Error('Missing forward color');
        }
      }finally{
        for(const m of transparent)m.visible=true;
        for(const m of opaque)m.visible=true;
        scene.background=background;
        r.autoClear=auto;
        r.setClearColor(saved,opacity);
      }
    }
    } finally {
      (this.renderer as any).contextNode = prevCtxNode;
      this.renderer.setMRT(null);
      this.renderer.setRenderTarget(null);
      // Immediately restore unjittered camera projection & view so controls/pathTracer/overlays stay exact!
      camera.view = savedView;
      camera.aspect = savedAspect;
      camera.projectionMatrix.copy(this.savedProjMatrix);
      camera.projectionMatrixInverse.copy(this.savedProjInvMatrix);
      sceneHandle.scene.background = prevBg;
      this.renderer.shadowMap.enabled = prevShadows;
    }

    // 2. Run Pure WGSL V52 Engine (R -> T -> R -> D via DLAA/TSR or Legacy TAA)
    const backend: any = this.renderer.backend;
    const emiGPU: GPUTexture | undefined = backend.get(this.hybridGbufferRT.textures[0])?.texture;
    const matExtraGPU: GPUTexture | undefined = backend.get(this.hybridGbufferRT.textures[1])?.texture;
    const depthGPU: GPUTexture | undefined = this.hybridGbufferRT.depthTexture
      ? backend.get(this.hybridGbufferRT.depthTexture)?.texture
      : undefined;
    const wnGPU: GPUTexture | undefined = backend.get(this.hybridGbufferRT.textures[2])?.texture;
    const amGPU: GPUTexture | undefined = backend.get(this.hybridGbufferRT.textures[3])?.texture;

    if (emiGPU && depthGPU && wnGPU && amGPU && matExtraGPU) {
      const needRawGiDebug = this.uViewMode.value === 3 || this.uViewMode.value === 4;
      hybridEngine.executeFrame(
        emiGPU,
        depthGPU,
        wnGPU,
        amGPU,
        matExtraGPU,
        camera,
        this.savedProjMatrix,
        this.jitteredProjMatrix,
        sceneHandle.lights,
        skyColor,
        skyIntensity,
        bgColor,
        settings,
        needRawGiDebug,
        this.width,
        this.height,
        sceneHandle.trackEnvironmentReflections,
        linearDepth
      );
      if (hybridEngine.finalLinearThreeTex && hybridEngine.finalRawGiThreeTex) {
        this.liveLinearTexNode.value = hybridEngine.finalLinearThreeTex;
        this.liveRawGiTexNode.value = hybridEngine.finalRawGiThreeTex;
        this.activeLiveGPUTexture = hybridEngine.finalLinearTex;
      }
    }

    this.renderer.outputColorSpace = prevCS;
    this.renderer.toneMapping = prevTone;

    // During initial indoor accumulation only the presentation pass is skipped.
    if (present) this.renderDisplayToScreen(sceneHandle, camera, proxyOverlay, showOverlay);
    if (proxyOverlay) proxyOverlay.visible = showOverlay;
  }

  /** Dynamically code-splits Three.js rival nodes (SSGINode / VXGINode) so Showcase bundles stay tiny! */
  public async ensureRivalLoaded(mode: 'ssgi' | 'vxgi'): Promise<void> {
    if (mode === 'ssgi' && !this.ssgiFactory) {
      this.loadingRivalMode = true;
      try {
        const mod = await import('three/addons/tsl/display/SSGINode.js');
        this.ssgiFactory = mod.ssgi;
      } finally {
        this.loadingRivalMode = false;
      }
    } else if (mode === 'vxgi' && !this.vxgiFactory) {
      this.loadingRivalMode = true;
      try {
        const mod = await import('three/addons/lighting/vxgi/VXGINode.js');
        this.vxgiFactory = mod.vxgi;
      } finally {
        this.loadingRivalMode = false;
      }
    }
  }

  /**
   * Renders Three.js built-in SSGINode or VXGINode into liveLinearRT, then presents the
   * exact same unified Split Wipe / FLIP Heatmap / Raw GI / AO display & GPU metrics!
   */
  public renderThreeJsBaseline(
    sceneHandle: LabSceneHandle,
    camera: THREE.PerspectiveCamera,
    mode: 'ssgi' | 'vxgi',
    proxyOverlay: THREE.Object3D | null
  ): void {
    if (this.loadingRivalMode) return;
    if (mode === 'ssgi' && !this.ssgiFactory) {
      void this.ensureRivalLoaded('ssgi');
      return;
    }
    if (mode === 'vxgi' && !this.vxgiFactory) {
      void this.ensureRivalLoaded('vxgi');
      return;
    }
    if (this.baselineSceneId !== sceneHandle.id || this.baselineCamera !== camera) {
      this.invalidateBaselines();
      this.baselineSceneId = sceneHandle.id;
      this.baselineCamera = camera;
    }

    const showOverlay = proxyOverlay ? proxyOverlay.visible : false;
    if (proxyOverlay) proxyOverlay.visible = false;

    const prevTone = this.renderer.toneMapping;
    const prevCS = this.renderer.outputColorSpace;
    this.renderer.toneMapping = THREE.NoToneMapping;
    this.renderer.outputColorSpace = THREE.LinearSRGBColorSpace;

    const makeBaselineQuads = (
      beautyTex: any,
      diffTex: any,
      giTex: any,
      aoTex: any,
      isIrradiance: boolean
    ) => {
      const litField = property('vec4');
      const rawField = property('vec4');
      const outStruct = outputStruct(litField, rawField);

      const resolveFn = Fn(() => {
        const uvCoord = uv();
        const beauty = beautyTex.sample(uvCoord).rgb;
        const diff = diffTex.sample(uvCoord).rgb;
        const giRaw = giTex.sample(uvCoord).rgb;
        const ao = clamp(aoTex.sample(uvCoord).r, 0.15, 1.0);
        const giScaled = isIrradiance ? giRaw.div(float(3.14159265)) : giRaw;
        const indirect = giScaled.mul(diff).mul(this.uGiGain);
        litField.assign(vec4(beauty.mul(mix(float(1.0), ao, float(0.25))).add(indirect), 1.0));
        rawField.assign(vec4(indirect, ao));
        return vec4(0.0);
      });

      const mat = new THREE.NodeMaterial();
      mat.colorNode = resolveFn();
      mat.outputNode = outStruct;
      mat.depthTest = false;
      mat.depthWrite = false;
      mat.toneMapped = false;
      const quad = new THREE.QuadMesh(mat);
      return { mat, quad };
    };

    if (mode === 'ssgi') {
      if (!this.ssgiResolveQuad) {
        const sp = pass(sceneHandle.scene, camera);
        sp.setMRT(mrt({ output: output, diffuseColor: diffuseColor, normal: normalView }));
        const beautyTex = sp.getTextureNode('output');
        const diffTex = sp.getTextureNode('diffuseColor');
        const normTex = sp.getTextureNode('normal');
        const depthTex = sp.getTextureNode('depth');

        const giPass = this.ssgiFactory!(beautyTex, depthTex, normTex, camera);
        giPass.sliceCount.value = 2;
        giPass.stepCount.value = 12;
        giPass.giIntensity.value = 8.0;
        giPass.aoIntensity.value = 1.4;

        this.ssgiScenePass = sp;
        this.ssgiNode = giPass;
        const built = makeBaselineQuads(beautyTex, diffTex, giPass.getGINode(), giPass.getAONode(), false);
        this.ssgiResolveMat = built.mat;
        this.ssgiResolveQuad = built.quad;
      }

      this.renderer.setRenderTarget(this.liveLinearRT);
      this.ssgiResolveQuad.render(this.renderer);
      this.renderer.setRenderTarget(null);
    } else {
      if (!this.vxgiResolveQuad) {
        const sp = pass(sceneHandle.scene, camera);
        sp.setMRT(mrt({ output: output, diffuseColor: diffuseColor, normal: normalView }));
        const beautyTex = sp.getTextureNode('output');
        const diffTex = sp.getTextureNode('diffuseColor');
        const normTex = sp.getTextureNode('normal');
        const depthTex = sp.getTextureNode('depth');

        const vPass = this.vxgiFactory!(depthTex, normTex, sceneHandle.scene, camera, 128);
        vPass.coneCount.value = 4;
        vPass.coneAngle.value = 45;
        vPass.giIntensity.value = 1.15;
        vPass.bounces = 1;
        vPass.directionalRadiance = true;

        this.vxgiScenePass = sp;
        this.vxgiNode = vPass;
        const built = makeBaselineQuads(beautyTex, diffTex, vPass.getGINode(), vPass.getAONode(), true);
        this.vxgiResolveMat = built.mat;
        this.vxgiResolveQuad = built.quad;
      }

      this.renderer.setRenderTarget(this.liveLinearRT);
      this.vxgiResolveQuad.render(this.renderer);
      this.renderer.setRenderTarget(null);
    }

    this.liveLinearTexNode.value = this.liveLinearRT.textures[0];
    this.liveRawGiTexNode.value = this.liveLinearRT.textures[1];
    this.activeLiveGPUTexture = null;

    this.renderer.outputColorSpace = prevCS;
    this.renderer.toneMapping = prevTone;

    this.renderDisplayToScreen(sceneHandle, camera, proxyOverlay, showOverlay);
    if (proxyOverlay) proxyOverlay.visible = showOverlay;
  }

  public dispose(): void {
    this.invalidateBaselines();
    this.gbufferRT.dispose();
    this.blendTarget?.dispose();
    this.hybridGbufferRT.dispose();
    this.liveLinearRT.dispose();
    this.gaussianResolveMat.dispose();
    this.displayMat.dispose();
    this.fallbackBlackTex.dispose();
  }
}

function forwardAlpha(m:any){
  return !!(m && m.transparent && !m.depthWrite && m.blending===THREE.NormalBlending &&
    !m.alphaHash && !(m.alphaTest>0) && !(m.transmission>0) && !m.transmissionNode &&
    (m.isMeshStandardMaterial || m.isMeshBasicMaterial));
}
