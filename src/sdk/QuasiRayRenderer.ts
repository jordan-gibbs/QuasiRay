import * as THREE from 'three/webgpu';
import { version } from '../../package.json';
import { movingRoots, TLAS_INSTANCE_FLOATS } from '../experiments/gpuSceneBvh';
import { buildGaussianProxyFromScene } from '../proxy/meshToGaussianProxy';
import { HybridGaussianPtEngine, type HybridPtSettings, type UpscaleMode } from '../experiments/hybridGaussianPtEngine';
import {
  classifyGpuAdapter, HardwareGovernor, QUALITY_TIERS,
  type AdapterClassification, type QualityMode, type QualityTier, type TierConfig,
} from '../experiments/hardwareGovernor';
import {
  buildProceduralHdri, createThreeEnvTextureFromHdri, parseRadianceHDR, type HdriEnvData,
} from '../experiments/hdriEnvMap';
import { LabPipelines, type ToneMapperMode } from '../pipelines/labPipelines';
import { hybridDefaults, tierSettings } from '../pipelines/hybridSettings';
import type { InteriorApertureDescriptor, SceneLightDescriptor } from '../scenes/sceneTypes';

type Environment = string | ArrayBuffer | HdriEnvData | null;

export interface QuasiRayOptions {
  /** Select before initialization. Dynamic enables persistent scene lighting and moving light spheres. */
  lighting?: 'standard' | 'dynamic';
  quality?: QualityMode;
  /** Radiance .hdr URL or bytes, parsed data, 'studio', 'conservatory', 'sunset', or null. */
  hdri?: Environment;
  hdriExposure?: number;
  /** Up to 15 moving rigid roots. userData.dynamicGI on a root also works. */
  dynamicObjects?: THREE.Object3D[];
  /** Number of surface samples to request when building the lighting cache. */
  proxyBudget?: number;
  sampling?: HybridPtSettings['sampling'];
  upscaleMode?: UpscaleMode;
  upscaleSharpness?: number;
  autoExposure?: boolean;
  toneMapping?: ToneMapperMode;
  previewExposureEV?: number;
  trackEnvironmentReflections?: boolean;
  interiorAperture?: InteriorApertureDescriptor;
  dof?: { aperture?: number; focusDistance?: number; lensRadius?: number; autofocus?: boolean };
  bloom?: { strength?: number; threshold?: number };
  particles?: {
    mode?: HybridPtSettings['particleMode'];
    count?: number;
    intensity?: number;
    size?: number;
    boundsMin?: [number, number, number];
    boundsMax?: [number, number, number];
  };
  lensOptics?: { vignette?: number; chromaticAberration?: number };
  skyColor?: THREE.ColorRepresentation;
  skyIntensity?: number;
  onTierChange?: (tier: QualityTier, config: TierConfig, reason: string | null) => void;
}

export interface QuasiRayStats {
  version: string;
  adapter: string;
  hardwareClass: AdapterClassification['hardwareClass'];
  qualityMode: QualityMode;
  activeTier: QualityTier;
  gpuGiMs: number;
  /** Shows the link count for persistent transport or 'live rays' for the fallback. */
  worldLighting: string;
  lighting: 'standard' | 'dynamic';
  est3060Ms: number;
  triangles: number;
  gaussiansL0: number;
  instanceCount: number;
  atlasSize: [number, number];
  hdriName: string;
  dofAperture: number;
  dofFocusDist: number;
  bloomStrength: number;
  toneMapping: ToneMapperMode;
  resolution: ReturnType<HybridGaussianPtEngine['getResolutionInfo']> | null;
}

/** A Three.js adapter for the same hybrid render path used by the lab and kitchen. */
export class QuasiRayRenderer {
  private readonly dynamicLighting: boolean;
  private engine: HybridGaussianPtEngine | null = null;
  private pipelines: LabPipelines | null = null;
  private governor: HardwareGovernor | null = null;
  private hwClass: AdapterClassification | null = null;
  private dynamicObjects: THREE.Object3D[];
  private dynamicMatrixSnapshots: Float32Array[] = [];
  private lightDescriptors: SceneLightDescriptor[] = [];
  private activeThreeEnvTex: THREE.DataTexture | null = null;
  private previousEnvironment: THREE.Scene['environment'];
  private previousBackground: THREE.Scene['background'];
  private environmentRequest = 0;
  private skyColor: THREE.Color;
  private toneMappingMode: ToneMapperMode;
  private raycaster = new THREE.Raycaster();
  private ndcVec = new THREE.Vector2();
  private drawSize = new THREE.Vector2();
  private lastTickMs = 0;
  private initialized = false;
  private disposed = false;
  private pendingInit?: Promise<void>;
  private width = 0;
  private height = 0;
  public readonly settings: HybridPtSettings;

  constructor(
    private readonly renderer: THREE.WebGPURenderer,
    private scene: THREE.Scene,
    private readonly camera: THREE.PerspectiveCamera,
    private readonly options: QuasiRayOptions = {},
  ) {
    this.options = { ...options };
    this.dynamicLighting = options.lighting === 'dynamic';
    this.dynamicObjects = [...(options.dynamicObjects ?? [])];
    this.previousEnvironment = scene.environment;
    this.previousBackground = scene.background;
    this.skyColor = new THREE.Color(options.skyColor ?? 0x040508);
    this.toneMappingMode = options.toneMapping ?? 'preview';
    this.settings = {
      ...hybridDefaults(QUALITY_TIERS.high),
      hdriExposure: options.hdriExposure ?? 1,
      dofAperture: options.dof?.aperture ?? 0,
      dofFocusDist: options.dof?.focusDistance ?? 1,
      lensRadius: options.dof?.lensRadius ?? 0,
      afLensScale: options.dof?.autofocus ? 1 : 0,
      afSnapImmediate: true,
      enableAutoExposure: options.autoExposure ?? true,
      sampling: options.sampling ?? (this.dynamicLighting ? 'adaptive' : 'auto'),
      traceStride: this.dynamicLighting ? 3 : undefined,
      upscaleMode: options.upscaleMode ?? (this.dynamicLighting ? 'dlaa' : 'tsr-quality'),
      upscaleSharpness: options.upscaleSharpness ?? (this.dynamicLighting ? 0.42 : 0.12),
    };
    this.setParticles(options.particles ?? {});
    this.setBloom(options.bloom?.strength ?? 0, options.bloom?.threshold);
  }

  /** Optionally populate the scene while common pipelines compile. The first
   * call owns loading. All concurrent callers wait for the same upload. */
  public async init({ loadScene }: { loadScene?: (scene: THREE.Scene) => Promise<void> } = {}): Promise<void> {
    if (this.disposed) throw new Error('QuasiRayRenderer has been disposed.');
    return this.pendingInit ??= this.initialize(loadScene).catch(error => {
      this.dispose();
      throw error;
    });
  }

  private async initialize(loadScene?: (scene: THREE.Scene) => Promise<void>): Promise<void> {
    if (!this.renderer.hasInitialized()) await this.renderer.init();
    if (this.disposed) throw new Error('Renderer disposed during initialization.');
    const device = (this.renderer.backend as { device?: GPUDevice }).device;
    if (!device) throw new Error('QuasiRay requires a Three.js WebGPU backend.');
    const info = device.adapterInfo;
    const name = info?.description || info?.device || info?.architecture || info?.vendor || 'WebGPU';
    this.hwClass = classifyGpuAdapter(name, device.limits, info?.isFallbackAdapter);
    this.governor = new HardwareGovernor(this.hwClass.initialTier);
    this.governor.setMode(this.options.quality ?? 'auto');
    this.engine = new HybridGaussianPtEngine(device, this.dynamicLighting,
      this.dynamicLighting ? { variant: 'prismWeave' } : undefined, loadScene ? undefined : this.scene);
    this.engine.profiler.calibrateForAdapter(name);
    this.pipelines = new LabPipelines(this.renderer, { liveOnly: true, rasterSlot: this.engine.rasterSlot });
    this.pipelines.setToneMapper(this.toneMappingMode);
    this.pipelines.setMicroDetailStrength(0);
    this.setLensOptics(this.options.lensOptics?.vignette ?? 0, this.options.lensOptics?.chromaticAberration ?? 0);
    this.applyTier(this.governor.getConfig());
    const size = this.renderer.getDrawingBufferSize(this.drawSize);
    this.setSize(size.width, size.height);
    const environment = this.options.hdri ? this.setHdri(this.options.hdri) : Promise.resolve();
    // Keep decoding and network I/O off the shader critical path. Do not
    // traverse partial geometry for either BVH upload or material warmup.
    const assets = loadScene ? Promise.resolve().then(() => {
      if (!this.disposed) return loadScene(this.scene);
    }) : Promise.resolve();
    if (this.dynamicLighting) {
      // Queue common shaders first. The CPU can now upload the scene while
      // those compile. Its real triangle counts select the trace pair.
      const engine = this.engine, pipelines = this.pipelines;
      const geometry = assets.then(() => {
        if (this.disposed) return;
        this.rebuildScene();
        return engine.prepareScenePipelines(this.settings.upscaleMode ?? 'tsr-quality');
      });
      const materials = Promise.all([environment, assets]).then(() => {
        if (!this.disposed) pipelines.primeMaterials(this.scene, this.camera, engine.useLinearDepth(this.camera,this.settings));
      });
      // If shared work finishes first, overlap the default opaque pair
      // with the rest of the download. Never inspect the partial scene.
      const shared = engine.ready.then(() => {
        if (loadScene && !this.disposed && !engine.bvhData) return engine.prepareOpaqueTraces();
      });
      await Promise.all([shared, geometry, materials]);
    } else {
      const reconstruction = this.engine.prepareScenePipelines(this.settings.upscaleMode ?? 'tsr-quality');
      await Promise.all([this.engine.ready, environment, assets, reconstruction]);
      if (!this.disposed) this.rebuildScene();
    }
    if (this.disposed) throw new Error('Renderer disposed during initialization.');
    this.initialized = true;
    this.lastTickMs = performance.now();
  }

  private applyTier(base: TierConfig): TierConfig {
    // Keep the kitchen, lab and standard SDK tier costs unchanged. Dynamic
    // reconstruction needs two diffuse feedback passes plus a final pass.
    const config: TierConfig = this.dynamicLighting ? {
      ...base,
      shortDesc: 'Dynamic lighting · 3× trace stride · 3× A-Trous',
      halfResTrace: true,
      atrousPasses: 3,
      causticPhotons: base.tier === 'ultra' ? 16384 : base.causticPhotons,
    } : base;
    Object.assign(this.settings, tierSettings(config));
    this.engine?.resetHistory();
    return config;
  }

  /** Tracks the host renderer's physical drawing buffer. render() also checks it automatically. */
  public setSize(width: number, height: number): void {
    const w = Math.max(2, Math.floor(width));
    const h = Math.max(2, Math.floor(height));
    if (!this.pipelines || (w === this.width && h === this.height)) return;
    this.width = w;
    this.height = h;
    this.pipelines.setSize(w, h);
    this.engine?.prepareUpscaler(w, h, this.settings.upscaleMode ?? 'tsr-quality', this.settings.lensRadius ?? 0);
    this.engine?.resetHistory();
  }

  public setQuality(mode: QualityMode): void {
    this.options.quality = mode;
    if (!this.governor) return;
    const result = this.governor.setMode(mode);
    const config = this.applyTier(result.config);
    if (result.tierChanged) this.options.onTierChange?.(result.activeTier, config, result.reason);
  }

  public setDof(aperturePx: number, focusDistance?: number): void {
    this.settings.lensRadius = 0;
    this.settings.afLensScale = 0;
    this.settings.dofAperture = Math.max(0, aperturePx);
    if (focusDistance !== undefined) this.settings.dofFocusDist = Math.max(0.08, focusDistance);
  }

  public setBloom(strength: number, threshold?: number): void {
    this.settings.bloomStrength = Math.max(0, Math.min(0.35, strength));
    if (threshold !== undefined) this.settings.bloomThreshold = Math.max(0.4, threshold);
  }

  public setToneMapping(mode: ToneMapperMode): void {
    this.toneMappingMode = mode;
    this.pipelines?.setToneMapper(mode);
  }

  public setLensOptics(vignette: number, chromaticAberration: number): void {
    this.options.lensOptics = { vignette, chromaticAberration };
    this.pipelines?.setLensOptics(vignette, chromaticAberration);
  }

  public setParticles(cfg: NonNullable<QuasiRayOptions['particles']>): void {
    if (cfg.mode !== undefined) this.settings.particleMode = cfg.mode;
    if (cfg.count !== undefined) this.settings.particleCount = Math.max(0, Math.min(8192, Math.round(cfg.count)));
    if (cfg.intensity !== undefined) this.settings.particleIntensity = Math.max(0, cfg.intensity);
    if (cfg.size !== undefined) this.settings.particleSize = Math.max(0.25, cfg.size);
    if (cfg.boundsMin !== undefined) this.settings.particleBoundsMin = cfg.boundsMin;
    if (cfg.boundsMax !== undefined) this.settings.particleBoundsMax = cfg.boundsMax;
  }

  /** Lock the lens to the first mesh hit at normalized device coordinates in [-1, 1]. */
  public focusAtNdc(ndcX: number, ndcY: number): number | null {
    this.camera.updateMatrixWorld();
    this.scene.updateMatrixWorld(true);
    this.raycaster.setFromCamera(this.ndcVec.set(ndcX, ndcY), this.camera);
    const hit = this.raycaster.intersectObjects(this.scene.children, true).find(h =>
      (h.object as THREE.Mesh).isMesh && !h.object.userData.isProxyOverlay && h.object.visible);
    if (!hit) return null;
    const depth = Math.max(0.08, -this.camera.worldToLocal(hit.point.clone()).z);
    this.settings.dofFocusDist = depth;
    this.settings.afManualLockZ = depth;
    this.settings.afSnapImmediate = true;
    return depth;
  }

  private restoreEnvironment(): void {
    if (!this.activeThreeEnvTex) return;
    if (this.scene.environment === this.activeThreeEnvTex) this.scene.environment = this.previousEnvironment;
    if (this.scene.background === this.activeThreeEnvTex) this.scene.background = this.previousBackground;
  }

  public async setHdri(source: Environment): Promise<void> {
    if (!this.engine || this.disposed) throw new Error('Initialize QuasiRay before calling setHdri().');
    const request = ++this.environmentRequest;
    let data: HdriEnvData | null = null;
    if (typeof source === 'string' && source !== 'none') {
      if (source === 'conservatory' || source === 'studio' || source === 'sunset') {
        data = buildProceduralHdri(source);
      } else {
        const res = await fetch(source);
        if (!res.ok) throw new Error('Failed to load HDRI (' + res.status + '): ' + source);
        data = parseRadianceHDR(await res.arrayBuffer(), source);
      }
    } else if (source instanceof ArrayBuffer) {
      data = parseRadianceHDR(source, 'Custom HDRI');
    } else if (typeof source !== 'string') {
      data = source;
    }

    if (this.disposed || request !== this.environmentRequest) return;
    this.engine.setHdriEnv(data);
    this.restoreEnvironment();
    this.activeThreeEnvTex?.dispose();
    this.activeThreeEnvTex = data && data.totalLuminance > 1e-6 ? createThreeEnvTextureFromHdri(data) : null;
    if (this.activeThreeEnvTex) this.scene.background = this.scene.environment = this.activeThreeEnvTex;
  }

  public setScene(scene: THREE.Scene, dynamicObjects: THREE.Object3D[] = []): void {
    this.restoreEnvironment();
    this.scene = scene;
    this.previousEnvironment = scene.environment;
    this.previousBackground = scene.background;
    if (this.activeThreeEnvTex) scene.background = scene.environment = this.activeThreeEnvTex;
    this.dynamicObjects = [...dynamicObjects];
    this.rebuildScene();
  }

  public rebuildScene(): void {
    if (!this.engine || this.disposed) return;
    this.scene.updateMatrixWorld(true);
    const baseBudget = this.governor?.getConfig().recommendedProxyBudget ?? 4096;
    const budget = this.options.proxyBudget ?? (this.dynamicLighting ? 3 * baseBudget : baseBudget);
    const world = this.engine.worldSupported;
    const excluded = world ? new Set(movingRoots(this.scene, this.dynamicObjects)) : undefined;
    let hierarchy = buildGaussianProxyFromScene(this.scene, budget, true, world, excluded);
    if (world && hierarchy.l0Count && !this.engine.fitsWorld(hierarchy.l0Count)) {
      hierarchy = buildGaussianProxyFromScene(this.scene, budget, true);
    }
    // Defer sampling the full scene when every mesh belongs to a rigid root.
    this.engine.uploadSceneAndProxy(this.scene, hierarchy, this.dynamicObjects,
      this.hwClass?.maxSafeTriangles, world && !hierarchy.l0Count ? budget : undefined);
    if (this.initialized) this.pipelines?.invalidateSceneBindings();
    this.engine.setInteriorAperture(this.options.interiorAperture ?? null);
    this.dynamicMatrixSnapshots = (this.engine.bvhData?.dynamicInstances ?? [])
      .map(d => new Float32Array(d.root.matrixWorld.elements));
    this.governor?.notifySceneLoaded();
  }

  /** Prime material, visibility and reconstruction passes after changing the scene. */
  public async prepareScene({ allMaterials = false }: { allMaterials?: boolean } = {}): Promise<void> {
    await this.engine?.prepareScenePipelines(this.settings.upscaleMode ?? 'tsr-quality', allMaterials);
  }

  public isUpscalerReady(): boolean { return this.engine?.isTemporalUpscalerReady() ?? false; }
  public notifyLightChanged(): void { this.engine?.notifyLightChanged(); }
  public notifyLightGliding(): void { this.engine?.notifyLightGliding(); }
  public resetHistory(): void { this.engine?.resetHistory(); }

  private discoverSceneLights(): void {
    this.lightDescriptors.length = 0;
    this.scene.traverseVisible(obj => {
      if (this.lightDescriptors.length >= 8 || !(obj instanceof THREE.Light) || obj.intensity <= 0) return;
      const kind = obj instanceof THREE.DirectionalLight ? 'directional'
        : obj instanceof THREE.RectAreaLight ? 'rect'
        : obj instanceof THREE.PointLight ? 'point'
        : obj instanceof THREE.SpotLight ? 'spot' : null;
      if (!kind) return;
      const radius = obj instanceof THREE.RectAreaLight ? Math.sqrt(obj.width * obj.height / Math.PI) : 0.35;
      this.lightDescriptors.push({
        kind, light: obj, basePosition: obj.position.clone(), baseIntensity: obj.intensity,
        baseColor: obj.color.clone(), radius: obj.userData.radius ?? radius,
        shadowRadius: obj.userData.shadowRadius,
      });
    });
  }

  private detectDynamicMovement(): boolean {
    const data = this.engine?.bvhData;
    if (!data) return false;
    let moved = false;
    for (let i = 0; i < data.dynamicInstances.length; i++) {
      const { root, slot } = data.dynamicInstances[i];
      const active = data.instanceUniformData[(slot + 1) * TLAS_INSTANCE_FLOATS - 1] > 0.5;
      if (active !== root.visible) moved = true;
      if (!root.visible) continue;
      const el = root.matrixWorld.elements;
      const prev = this.dynamicMatrixSnapshots[i];
      if (!prev) continue;
      for (let k = 0; k < 16; k++) {
        if (Math.abs(el[k] - prev[k]) > 1e-5) {
          moved = true;
          prev.set(el);
          break;
        }
      }
    }
    return moved;
  }

  public render(): void {
    if (!this.initialized || !this.engine || !this.governor || !this.pipelines || this.disposed) return;
    const now = performance.now();
    const dtMs = Math.min(50, Math.max(0.5, now - this.lastTickMs));
    this.lastTickMs = now;
    this.scene.updateMatrixWorld(true);
    this.camera.updateMatrixWorld();
    const size = this.renderer.getDrawingBufferSize(this.drawSize);
    this.setSize(size.width, size.height);
    if (this.detectDynamicMovement()) this.engine.refitDynamicScene();
    this.discoverSceneLights();

    this.pipelines.setViewParams('live', 0.5, this.settings.giGain, this.settings.specGain);
    this.pipelines.renderHybridGaussianPt({
      scene: this.scene, lights: this.lightDescriptors,
      previewExposureEV: this.options.previewExposureEV,
      trackEnvironmentReflections: this.options.trackEnvironmentReflections ?? true,
    }, this.camera, this.engine, this.settings, this.skyColor, this.options.skyIntensity ?? 0, null);
    this.settings.afSnapImmediate = false;
    const result = this.governor.tick(dtMs, this.engine.profiler.getTotalMs(),
      this.engine.profiler.supported, this.engine.isCameraMoving(), true);
    if (result.tierChanged) {
      const config = this.applyTier(result.config);
      this.options.onTierChange?.(result.activeTier, config, result.reason);
    }
  }

  public getStats(): QuasiRayStats {
    const prof = this.engine?.profiler;
    const totalMs = prof ? prof.getTotalMs() : 0;
    const bvh = this.engine?.bvhData;
    return {
      version,
      adapter: this.hwClass?.adapterLabel ?? 'WebGPU',
      hardwareClass: this.hwClass?.hardwareClass ?? 'unknown',
      qualityMode: this.governor?.getMode() ?? 'auto',
      activeTier: this.governor?.getActiveTier() ?? 'ultra',
      gpuGiMs: Number(totalMs.toFixed(2)),
      worldLighting: this.engine?.worldStatus ?? 'initializing',
      lighting: this.dynamicLighting ? 'dynamic' : 'standard',
      est3060Ms: Number((totalMs * (prof?.scaleTo3060 ?? 1)).toFixed(2)),
      triangles: bvh?.triCount ?? 0,
      gaussiansL0: this.engine?.receiverCount ?? 0,
      instanceCount: bvh?.instanceCount ?? 1,
      atlasSize: [bvh?.atlasWidth ?? 1, bvh?.atlasHeight ?? 1],
      hdriName: this.engine?.getHdriName() ?? 'Scene Default',
      dofAperture: this.settings.dofAperture ?? 0,
      dofFocusDist: this.settings.dofFocusDist ?? 1.5,
      bloomStrength: this.settings.bloomStrength ?? 0,
      toneMapping: this.toneMappingMode,
      resolution: this.engine?.getResolutionInfo() ?? null,
    };
  }

  public capturePngDataUrl(): string {
    return this.renderer.domElement.toDataURL('image/png');
  }

  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.restoreEnvironment();
    this.activeThreeEnvTex?.dispose();
    this.pipelines?.dispose();
    this.engine?.dispose();
    this.engine = null;
    this.pipelines = null;
  }
}
