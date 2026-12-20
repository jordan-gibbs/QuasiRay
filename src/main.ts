import './style.css';
import * as THREE from 'three/webgpu';
import { hybridDefaults, tierSettings } from './pipelines/hybridSettings';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

import { CameraPreset, LabSceneHandle } from './scenes/sceneTypes';
import { createCornellClassicScene, createCornellTortureScene } from './scenes/cornellTortureScene';
import { createSunlitPlantScene } from './scenes/sunlitPlantScene';
import { loadPhotoscannedStudioScene } from './scenes/photoscannedStudioScene';
import { loadLeicaHeroScene } from './scenes/leicaHeroScene';
import { loadSunlitLoftScene } from './scenes/sunlitLoftScene';
import { loadLionStudioScene } from './scenes/lionStudioScene';
import { loadStillLifeStudioScene } from './scenes/stillLifeStudioScene';
import { loadMarbleMicroDetailTexture } from './scenes/microDetailSynth';
import { loadHeroGltfScene } from './scenes/gltfSceneLoader';
import { buildGaussianProxyFromScene, GaussianProxyHierarchy } from './proxy/meshToGaussianProxy';
import { GaussianProxyVisualizer, ProxyVizMode } from './proxy/gaussianProxyVisualizer';
import { GaussianGiEngine, GaussianGiSettings } from './experiments/gaussianGiEngine';
import { HybridGaussianPtEngine, HybridPtSettings, UpscaleMode } from './experiments/hybridGaussianPtEngine';
import { enhanceSceneAutoSuperResFast, registerGpuUpscalerDevice } from './experiments/gpuTextureUpscaler';
import {
  classifyGpuAdapter,
  HardwareGovernor,
  QualityMode,
  TierConfig,
} from './experiments/hardwareGovernor';
import {
  buildProceduralHdri,
  createThreeEnvTextureFromHdri,
  HdriEnvData,
  HdriPreset,
  parseRadianceHDR,
} from './experiments/hdriEnvMap';
import { LabPipelines, RenderMode, ToneMapperMode, ViewMode } from './pipelines/labPipelines';
import type { PathTraceHarness, ReferenceSnapshot } from './reference/pathTraceHarness';
import {
  computeImageMetrics,
  LightStepLagTracker,
  measureThinWallLeak,
} from './metrics/imageMetrics';
import { GpuMetricReadback } from './metrics/gpuMetricReadback';

const appEl = document.getElementById('app')!;
const canvas = document.getElementById('viewport') as HTMLCanvasElement;
const viewportWrap = document.getElementById('viewport-wrap') as HTMLDivElement;

// UI DOM refs
const gpuAdapterLabel = document.getElementById('gpu-adapter-label')!;
const pillTier = document.getElementById('pill-tier')!;
const statTier = document.getElementById('stat-tier')!;
const btnModeToggle = document.getElementById('btn-mode-toggle')!;
const btnShowcaseCompare = document.getElementById('btn-showcase-compare')!;
const showcaseUpscaleSelect = document.getElementById('showcase-upscale') as HTMLSelectElement | null;
const upscaleSelect = document.getElementById('upscale-select') as HTMLSelectElement | null;
const sliderRcasSharp = document.getElementById('slider-rcas-sharp') as HTMLInputElement | null;
const valRcasSharp = document.getElementById('val-rcas-sharp') as HTMLSpanElement | null;
const upscaleResDesc = document.getElementById('upscale-res-desc') as HTMLDivElement | null;
const showcaseRefSppSelect = document.getElementById('showcase-ref-spp') as HTMLSelectElement | null;
const btnShowcasePng = document.getElementById('btn-showcase-png')!;
const btnShowcaseGlb = document.getElementById('btn-showcase-glb')!;
const samplingSelect = document.getElementById('sampling-select') as HTMLSelectElement;
const qualitySelect = document.getElementById('quality-select') as HTMLSelectElement;
const tierDescEl = document.getElementById('tier-desc')!;
const statFps = document.getElementById('stat-fps')!;
const statGiMs = document.getElementById('stat-gi-ms')!;
const stat3060Ms = document.getElementById('stat-3060-ms')!;
const statGaussians = document.getElementById('stat-gaussians')!;
const statFlip = document.getElementById('stat-flip')!;
const statRelMse = document.getElementById('stat-relmse')!;
const statLeak = document.getElementById('stat-leak')!;
const passTimingsEl = document.getElementById('pass-timings')!;
const benchmarkNotesEl = document.getElementById('benchmark-notes')!;
const statusToast = document.getElementById('status-toast')!;
const fatalOverlay = document.getElementById('fatal-overlay')!;
const fatalTitle = document.getElementById('fatal-title')!;
const fatalMsg = document.getElementById('fatal-msg')!;
const btnFatalReload = document.getElementById('btn-fatal-reload')!;
const btnCopyBench = document.getElementById('btn-copy-bench')!;
const btnSavePng = document.getElementById('btn-save-png')!;
const sceneSelect = document.getElementById('scene-select') as HTMLSelectElement;
const hdriSelect = document.getElementById('hdri-select') as HTMLSelectElement;
const cameraPresetsEl = document.getElementById('camera-presets')!;
const chkAnimateLight = document.getElementById('chk-animate-light') as HTMLInputElement;
const chkAnimateBlocker = document.getElementById('chk-animate-blocker') as HTMLInputElement;
const chkHalfRes = document.getElementById('chk-half-res') as HTMLInputElement;
const chkDynamicOrbit = document.getElementById('chk-dynamic-orbit') as HTMLInputElement;
const chkCaustics = document.getElementById('chk-caustics') as HTMLInputElement;
const chkGodRays = document.getElementById('chk-god-rays') as HTMLInputElement;
const chkMicroShadows = document.getElementById('chk-micro-shadows') as HTMLInputElement;
const chkNormalPartition = document.getElementById('chk-normal-partition') as HTMLInputElement;
const chkShowSplats = document.getElementById('chk-show-splats') as HTMLInputElement;
const proxyVizSelect = document.getElementById('proxy-viz-select') as HTMLSelectElement;
const splitDivider = document.getElementById('split-divider')!;
const splitLabelLeft = document.getElementById('split-label-left')!;
const splitLabelRight = document.getElementById('split-label-right')!;
const refProgressBar = document.getElementById('ref-progress-bar')!;
const refProgressFill = document.getElementById('ref-progress-fill')!;
const refProgressText = document.getElementById('ref-progress-text')!;
const dropOverlay = document.getElementById('drop-overlay')!;

let toastTimer: number | null = null;
function showToast(msg: string, ms = 2600): void {
  statusToast.textContent = msg;
  statusToast.classList.remove('hidden');
  if (toastTimer !== null) window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => statusToast.classList.add('hidden'), ms);
}

function showFatalError(title: string, msg: string): void {
  fatalTitle.textContent = title;
  fatalMsg.textContent = msg;
  fatalOverlay.classList.remove('hidden');
}

btnFatalReload.addEventListener('click', () => window.location.reload());

async function boot(): Promise<void> {
  if (!navigator.gpu) {
    showFatalError(
      'WebGPU Not Supported',
      'This lab requires a browser with WebGPU enabled.'
    );
    throw new Error('navigator.gpu missing');
  }

  let adapterLabel = 'WebGPU';
  let adapterLimits: GPUSupportedLimits | null = null;
  let isFallbackAdapter = false;
  try {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      showFatalError(
        'No WebGPU Adapter Found',
        'Your GPU driver or browser sandbox blocked WebGPU adapter creation. Enable hardware acceleration and reload.'
      );
      throw new Error('WebGPU adapter null');
    }
    adapterLimits = adapter.limits;
    isFallbackAdapter = Boolean((adapter as any).isFallbackAdapter);
    const info: any = (adapter as any)?.info ?? (await (adapter as any)?.requestAdapterInfo?.());
    const name = info?.description || info?.device || info?.architecture || info?.vendor;
    if (name) adapterLabel = String(name);
  } catch (err) {
    if (!fatalOverlay.classList.contains('hidden')) throw err;
  }
  gpuAdapterLabel.textContent = adapterLabel;

  const hwClass = classifyGpuAdapter(adapterLabel, adapterLimits, isFallbackAdapter);
  const governor = new HardwareGovernor(hwClass.initialTier);

  // Measure the browser's presentation cadence during loading, before a
  // heavy first frame can make a high-refresh screen look like 60 Hz.
  const intervals: number[] = [];
  let lastRaf = 0;
  let samplesLeft = 40;
  function sampleRefresh(now: number) {
    const ms = now - lastRaf;
    if (lastRaf && ms >= 3 && ms <= 40) intervals.push(ms);
    lastRaf = now;
    if (--samplesLeft > 0 && intervals.length < 20) {
      requestAnimationFrame(sampleRefresh);
    } else if (intervals.length >= 6) {
      // A low quartile rejects both missed vsyncs and isolated short frames.
      intervals.sort((a, b) => a - b);
      governor.setDisplayFrameTime(intervals[Math.floor(intervals.length / 4)]);
    }
  }
  requestAnimationFrame(sampleRefresh);

  const renderer = new THREE.WebGPURenderer({
    canvas,
    antialias: true,
    trackTimestamp: true,
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, governor.getConfig().dprCap));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.0;
  renderer.shadowMap.enabled = true;
  await renderer.init();

  const device: GPUDevice = (renderer.backend as any).device;
  if (!device) {
    showFatalError(
      'WebGPU Backend Unavailable',
      'Three.js fell back from WebGPU to WebGL. Verify WebGPU is enabled in browser flags and your GPU drivers are up to date.'
    );
    throw new Error('WebGPU device unavailable');
  }

  // Bulletproof GPU error & device-loss safeguards (never fail silently to a black screen!)
  device.lost.then((info) => {
    console.error('[QuasiRay] WebGPU device lost:', info);
    showFatalError(
      'WebGPU Device Lost',
      `The GPU context was interrupted (${info?.reason || 'unknown'}: ${info?.message || 'driver reset'}). Click Reload to recover cleanly.`
    );
  });
  let lastGpuErrToast = -1e9;
  device.addEventListener('uncapturederror', (ev: Event) => {
    const gpuErr = (ev as any).error;
    console.error('[QuasiRay] Uncaptured WebGPU error:', gpuErr?.message ?? gpuErr);
    const now = performance.now();
    if (now - lastGpuErrToast > 4000) {
      lastGpuErrToast = now;
      showToast(`WebGPU warning: ${gpuErr?.message ?? 'device error'}`, 6000);
    }
  });

  const camera = new THREE.PerspectiveCamera(46, 1, 0.08, 120);
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.14;

  // Core lab subsystems
  const gaussianEngine = new GaussianGiEngine(device);
  gaussianEngine.profiler.calibrateForAdapter(adapterLabel);

  const hybridEngine = new HybridGaussianPtEngine(device);
  hybridEngine.profiler.calibrateForAdapter(adapterLabel);
  registerGpuUpscalerDevice(device);

  const pipelines = new LabPipelines(renderer, { enableNeuralTextures: false });
  loadMarbleMicroDetailTexture()
    .then((tex) => pipelines.setMicroDetailTexture(tex))
    .catch((err) => console.warn('Micro-detail texture load warning:', err));

  // Lazy-loaded WebGPU Path Tracer (keeps initial Showcase bundle lean until user clicks Compare or Mode 7!)
  const pathDepth = document.getElementById('slider-path-depth') as HTMLInputElement;
  let pathTraceHarness: PathTraceHarness | null = null;
  let pathTraceLoading: Promise<PathTraceHarness> | null = null;
  async function ensurePathTracer(): Promise<PathTraceHarness> {
    if (pathTraceHarness) return pathTraceHarness;
    if (!pathTraceLoading) {
      pathTraceLoading = import('./reference/pathTraceHarness').then((mod) => {
        pathTraceHarness = new mod.PathTraceHarness(renderer);
        pathTraceHarness.setMaxBounces(pathDepth.valueAsNumber);
        return pathTraceHarness;
      }).catch((error) => {
        pathTraceLoading = null;
        throw error;
      });
    }
    return pathTraceLoading;
  }

  const proxyVisualizer = new GaussianProxyVisualizer();
  const metricReadback = new GpuMetricReadback(device, 256, 144);
  const lagTracker = new LightStepLagTracker();

  let currentScene: LabSceneHandle | null = null;
  let sceneLightingReady = false;
  let warmupFrames = 0;
  let warmupDeadline = 0;
  controls.addEventListener('start', () => { warmupFrames = 0; });
  let currentHierarchy: GaussianProxyHierarchy | null = null;
  let currentRef: ReferenceSnapshot | null = null;
  let activePresetIdx = 0;
  let lastMeanLum = 0.1;

  let renderMode: RenderMode = 'hybrid-gaussian-pt';
  let viewMode: ViewMode = 'live';
  let splitPos = 0.5;
  let targetRefSpp = 128;
  let proxyBudget = 4096;

  let isCapturingRef = false;
  let finishingRefCapture = false;
  let referenceEpoch = 0;
  let captureReady = false;
  let prevModeBeforeCapture: RenderMode = 'hybrid-gaussian-pt';

  const giSettings: GaussianGiSettings = {
    mode: 'gaussian-probe',
    giGain: 1.15,
    multiBounce: 0.55,
    specGain: 0.85,
    probeStride: 12,
    temporalAlpha: 0.2,
    aoRadius: 1.25,
    diskExpand: 2.35,
  };

  const initTierCfg = governor.getConfig();
  const urlParams = new URLSearchParams(window.location.search);
  let aeUserEnabled = urlParams.get('ae') !== 'off';
  const hybridSettings: HybridPtSettings = {
    ...hybridDefaults(initTierCfg),
    postMicroDetail: 1,
    maxPathBounces: pathDepth.valueAsNumber,
    dofFocusDist: 0.85,
    enableSss: urlParams.get('sss') !== 'off',
    enableAutoExposure: aeUserEnabled,
    particleCount: 2048,
    particleIntensity: 1,
    particleSize: 1,
  };

  function applyTierConfig(cfg: TierConfig, doResize = false): void {
    Object.assign(hybridSettings, tierSettings(cfg));

    chkHalfRes.checked = cfg.halfResTrace;
    chkCaustics.checked = cfg.causticPhotons > 0;
    chkMicroShadows.checked = cfg.enableMicroShadows;

    const mode = governor.getMode();
    statTier.textContent = mode === 'auto' ? `AUTO · ${cfg.label}` : cfg.label;
    statTier.className =
      'v ' + (cfg.tier === 'ultra' || cfg.tier === 'high' ? 'good' : cfg.tier === 'balanced' ? 'warn' : '');
    tierDescEl.textContent = cfg.shortDesc;
    qualitySelect.value = mode;

    if (doResize) {
      resize(true);
    } else {
      hybridEngine.resetHistory();
    }
  }

  let cachedStudio08Hdri: HdriEnvData | null = null;
  let cachedKloofendalHdri: HdriEnvData | null = null;
  let activeThreeEnvTex: THREE.DataTexture | null = null;
  let sceneDefaultBg: THREE.Color | THREE.Texture | null = null;

  function syncSceneThreeEnvironment(data: HdriEnvData | null): void {
    if (activeThreeEnvTex) {
      activeThreeEnvTex.dispose();
      activeThreeEnvTex = null;
    }
    if (currentScene) {
      if (data && data.totalLuminance > 1e-6) {
        activeThreeEnvTex = createThreeEnvTextureFromHdri(data);
        currentScene.scene.environment = activeThreeEnvTex;
        currentScene.scene.background = activeThreeEnvTex;
        // V29 Calibrated Path Tracer Reference Parity: sync environment & background intensity with hybridSettings.hdriExposure!
        currentScene.scene.environmentIntensity = hybridSettings.hdriExposure;
        currentScene.scene.backgroundIntensity = hybridSettings.hdriExposure;
      } else {
        currentScene.scene.environment = null;
        currentScene.scene.background = sceneDefaultBg;
        currentScene.scene.environmentIntensity = 1.0;
        currentScene.scene.backgroundIntensity = 1.0;
      }
      pathTraceHarness?.invalidateScene();
    }
  }

  let studio08Prefetch: Promise<HdriEnvData> | null = null;
  let kloofendalPrefetch: Promise<HdriEnvData> | null = null;
  let kitchenPrefetch: { yaw: number; data: Promise<HdriEnvData> } | null = null;

  function prefetchHdri(preset: HdriPreset, sceneId = currentScene?.id): Promise<HdriEnvData | null> {
    if (preset === 'studio-08-hdr') {
      if (cachedStudio08Hdri) return Promise.resolve(cachedStudio08Hdri);
      if (!studio08Prefetch) {
        studio08Prefetch = fetch('/assets/studio_small_08_2k.hdr').then(async (res) => {
          if (!res.ok) throw new Error(`Failed to fetch studio_small_08_2k.hdr (${res.status})`);
          cachedStudio08Hdri = parseRadianceHDR(await res.arrayBuffer(), 'Studio Small 08 (2K .HDR)');
          return cachedStudio08Hdri;
        });
      }
      return studio08Prefetch;
    }
    if (preset === 'kloofendal-sky-hdr') {
      if (cachedKloofendalHdri) return Promise.resolve(cachedKloofendalHdri);
      if (!kloofendalPrefetch) {
        kloofendalPrefetch = fetch('/assets/kloofendal_48d_partly_cloudy_puresky_4k.hdr').then(async (res) => {
          if (!res.ok) throw new Error(`Failed to fetch kloofendal_48d_partly_cloudy_puresky_4k.hdr (${res.status})`);
          cachedKloofendalHdri = parseRadianceHDR(await res.arrayBuffer(), 'Kloofendal Daylight Sky (4K .HDR)');
          return cachedKloofendalHdri;
        });
      }
      return kloofendalPrefetch;
    }
    if (preset === 'kitchen-country-hdr') {
      // Y is vertical here. Turn the kitchen toward the two pendants only
      // in Still Life, including the early prefetch before the scene swap.
      const yaw = sceneId === 'still-life-studio' ? Math.PI / 2 : 0;
      if (kitchenPrefetch?.yaw !== yaw) {
        const data = fetch('/assets/studio_country_hall_4k.hdr').then(async (res) => {
          if (!res.ok) throw new Error(`Failed to fetch studio_country_hall_4k.hdr (${res.status})`);
          return parseRadianceHDR(await res.arrayBuffer(), 'Sunlit Country Kitchen (4K .HDR)', yaw);
        });
        kitchenPrefetch = { yaw, data };
      }
      return kitchenPrefetch.data;
    }
    return Promise.resolve(null);
  }

  async function applyHdriPreset(preset: HdriPreset): Promise<void> {
    if (preset === 'none') {
      hybridEngine.setHdriEnv(null);
      syncSceneThreeEnvironment(null);
      hdriSelect.value = 'none';
    } else if (preset === 'studio-08-hdr') {
      const data = await prefetchHdri('studio-08-hdr');
      hybridEngine.setHdriEnv(data);
      syncSceneThreeEnvironment(data);
      hdriSelect.value = 'studio-08-hdr';
    } else if (preset === 'kloofendal-sky-hdr') {
      const data = await prefetchHdri('kloofendal-sky-hdr');
      hybridEngine.setHdriEnv(data);
      syncSceneThreeEnvironment(data);
      hdriSelect.value = 'kloofendal-sky-hdr';
    } else if (preset === 'kitchen-country-hdr') {
      const data = await prefetchHdri('kitchen-country-hdr');
      hybridEngine.setHdriEnv(data);
      syncSceneThreeEnvironment(data);
      hdriSelect.value = 'kitchen-country-hdr';
    } else if (preset !== 'custom') {
      const env = buildProceduralHdri(preset);
      hybridEngine.setHdriEnv(env);
      syncSceneThreeEnvironment(env);
      hdriSelect.value = preset;
    }
  }

  async function loadHdriFile(file: File): Promise<void> {
    try {
      const buf = await file.arrayBuffer();
      const env = parseRadianceHDR(buf, file.name);
      hybridEngine.setHdriEnv(env);
      syncSceneThreeEnvironment(env);
      let customOpt = hdriSelect.querySelector('option[value="custom"]') as HTMLOptionElement | null;
      if (!customOpt) {
        customOpt = document.createElement('option');
        customOpt.value = 'custom';
        hdriSelect.appendChild(customOpt);
      }
      customOpt.textContent = `Custom: ${file.name}`;
      hdriSelect.value = 'custom';
      showToast(`Loaded HDRI "${file.name}" (${env.width}×${env.height}, 2D CDF built)`, 3200);
    } catch (err: any) {
      console.error(err);
      showToast(`HDRI load failed: ${err?.message ?? err}`, 5000);
    }
  }

  let lastCssW = 0;
  let lastCssH = 0;
  let lastAppliedDpr = 0;

  function resize(force = false): void {
    const rect = viewportWrap.getBoundingClientRect();
    const w = Math.max(2, Math.floor(rect.width));
    const h = Math.max(2, Math.floor(rect.height));
    const tierCfg = governor.getConfig();
    const rawDpr = Math.min(window.devicePixelRatio || 1, tierCfg.dprCap);
    const maxSafePixels = tierCfg.maxPixels;
    const cappedDpr = w * h * rawDpr * rawDpr > maxSafePixels
      ? Math.max(1.0, Math.sqrt(maxSafePixels / Math.max(1, w * h)))
      : rawDpr;

    if (!force && w === lastCssW && h === lastCssH && Math.abs(cappedDpr - lastAppliedDpr) < 0.01) return;
    const aspectChanged =
      lastCssW > 0 && lastCssH > 0 && Math.abs(w / h - lastCssW / lastCssH) > 0.01;
    lastCssW = w;
    lastCssH = h;
    lastAppliedDpr = cappedDpr;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setPixelRatio(cappedDpr);
    renderer.setSize(w, h, false);
    const drawSize = renderer.getDrawingBufferSize(new THREE.Vector2());
    pipelines.setSize(drawSize.width, drawSize.height);
    gaussianEngine.resetHistory();
    hybridEngine.resetHistory();
    pathTraceHarness?.updateCamera();
    if (aspectChanged && currentRef) {
      clearReference();
    }
  }

  window.addEventListener('resize', () => resize());
  new ResizeObserver(() => resize()).observe(viewportWrap);
  applyTierConfig(governor.getConfig(), true);

  function clearReference(): void {
    if (currentRef) {
      currentRef.renderTarget.dispose();
      currentRef = null;
    }
    pipelines.setReference(null);
    statFlip.textContent = '--';
    statFlip.className = 'v';
    statRelMse.textContent = '--';
    if (viewMode === 'split' || viewMode === 'flip' || viewMode === 'ref') {
      setViewMode('live');
    } else {
      btnShowcaseCompare.textContent = 'Capture Path Trace';
    }
  }

  function rebuildGaussianProxy(): void {
    if (!currentScene) return;
    proxyVisualizer.setVisible(false);
    const h = buildGaussianProxyFromScene(
      currentScene.scene,
      proxyBudget,
      chkNormalPartition.checked
    );
    currentHierarchy = h;
    gaussianEngine.uploadHierarchy(h);
    const { bvhMs, hashMs } = hybridEngine.uploadSceneAndProxy(
      currentScene.scene,
      h,
      currentScene.dynamicBlockers ?? currentScene.dynamicBlocker,
      hwClass.maxSafeTriangles
    );
    hybridEngine.setInteriorAperture(currentScene.interiorAperture ?? null);
    proxyVisualizer.setHierarchy(h, proxyVizSelect.value as ProxyVizMode);
    proxyVisualizer.setVisible(chkShowSplats.checked);

    statGaussians.textContent = `${h.l0Count}/${h.l1Count}`;
    const instCount = hybridEngine.bvhData?.instanceCount ?? 1;
    showToast(
      `Built Proxy (${h.buildMs.toFixed(0)}ms) + 2-Lvl TLAS (${bvhMs.toFixed(0)}ms, ${instCount} inst) + Hash (${hashMs.toFixed(0)}ms): ${h.sourceTriangles.toLocaleString()} tris`
    );
  }

  // V45 Continuous Center Auto-Focus (AF-C) + Adaptive Optical Bokeh Motor!
  type AfMode = 'af-f2' | 'af-f4' | 'off';
  const AF_CYCLE: AfMode[] = ['af-f2', 'af-f4', 'off'];
  // Default to the nearest central subject. An authored lens supplies the
  // pupil radius, with its old fixed focus available via ?bokeh=preset.
  let afMode: AfMode = urlParams.get('bokeh') === 'off' ? 'off' : 'af-f2';
  let fixedFocus = urlParams.get('bokeh') === 'preset';
  let afManualLockDist: number | null = null;
  let presetLens: CameraPreset['lens'];
  let afCurrentDist = 1.0;
  let afPendingSnap = false;
  let afFrameCounter = 0;
  let afMeshes: THREE.Mesh[] = [];
  const afRaycaster = new THREE.Raycaster();
  const afNdc = new THREE.Vector2();
  const pillAf = document.getElementById('pill-af');
  const statAf = document.getElementById('stat-af');
  const btnShowcaseAf = document.getElementById('btn-showcase-af');
  const btnShowcaseAe = document.getElementById('btn-showcase-ae');

  function refreshAeHud(): void {
    if (btnShowcaseAe) {
      btnShowcaseAe.textContent = aeUserEnabled ? 'AE On' : 'AE Off';
      btnShowcaseAe.classList.toggle('active', aeUserEnabled);
    }
  }

  function syncAutoExposureState(): void {
    const isBench = currentScene?.id === 'cornell-torture' || currentScene?.id === 'cornell-classic';
    const isRefCompare = viewMode === 'split' || viewMode === 'flip' || viewMode === 'ref';
    hybridSettings.enableAutoExposure = aeUserEnabled && !isBench && !isRefCompare;
  }

  function toggleAutoExposure(): void {
    aeUserEnabled = !aeUserEnabled;
    syncAutoExposureState();
    refreshAeHud();
    showToast(
      aeUserEnabled
        ? 'Auto-Exposure: ON (Center-Weighted GPU Sensor EV Metering)'
        : 'Auto-Exposure: OFF (Fixed 1.0x Linear Exposure)',
      2200
    );
  }
  refreshAeHud();

  function rebuildAfMeshList(): void {
    afMeshes = [];
    if (!currentScene) return;
    currentScene.scene.traverseVisible((obj) => {
      if (obj.userData?.isProxyOverlay) return;
      if ((obj as THREE.Mesh).isMesh) {
        afMeshes.push(obj as THREE.Mesh);
      }
    });
  }

  function refreshAfHud(): void {
    if (fixedFocus && presetLens) {
      if (btnShowcaseAf) {
        btnShowcaseAf.textContent = 'Preset lens';
        btnShowcaseAf.classList.add('active');
      }
      if (statAf) {
        statAf.textContent = `Preset · ${afCurrentDist.toFixed(2)}m`;
        statAf.className = 'v good';
      }
      return;
    }
    const modeLabel = afMode === 'af-f2' ? 'f/2.0' : afMode === 'af-f4' ? 'f/4.0' : 'OFF';
    const prefix = afManualLockDist !== null && afMode !== 'off' ? 'MF' : 'AF';
    if (btnShowcaseAf) {
      btnShowcaseAf.textContent = afMode === 'off' ? 'AF Off' : `${prefix} ${modeLabel}`;
      btnShowcaseAf.classList.toggle('active', afMode !== 'off');
    }
    if (statAf) {
      statAf.textContent = afMode === 'off' ? 'OFF' : `${modeLabel} · ${afCurrentDist.toFixed(2)}m`;
      statAf.className = 'v ' + (afMode !== 'off' ? 'good' : '');
    }
  }

  function updateAutoFocus(_dtSec: number, snapImmediate = false): void {
    if (!currentScene) return;

    hybridSettings.lensRadius = 0;
    if (fixedFocus && presetLens && viewMode !== 'flip') {
      const distance = camera.position.distanceTo(controls.target);
      // Keep the focus plane in front of the subject when dollying in close.
      const offset = Math.min(presetLens.focusOffset, 0.25 * distance);
      afCurrentDist = Math.max(0.05, distance - offset);
      hybridSettings.lensRadius = presetLens.radius;
      hybridSettings.dofFocusDist = afCurrentDist;
      hybridSettings.dofAperture = 0;
      hybridSettings.afLensScale = 0;
      hybridSettings.afManualLockZ = 0;
      hybridSettings.afSnapImmediate = false;
      syncAutoExposureState();
      if (snapImmediate || ++afFrameCounter % 6 === 0) refreshAfHud();
      return;
    }
    const isBenchmarkBox = currentScene.id === 'cornell-torture' || currentScene.id === 'cornell-classic';
    // Pure FLIP-like comparison mode & Cornell benchmark boxes bypass DoF cleanly to keep the inputs aligned
    if (afMode === 'off' || viewMode === 'flip' || isBenchmarkBox) {
      hybridSettings.afLensScale = 0.0;
      hybridSettings.afManualLockZ = 0.0;
      hybridSettings.afSnapImmediate = false;
      hybridSettings.dofAperture = 0.0;
      syncAutoExposureState();
      if (snapImmediate) refreshAfHud();
      return;
    }

    afFrameCounter++;
    const lensScale = afMode === 'af-f2' ? 1.0 : 0.48;
    hybridSettings.afLensScale = lensScale;
    hybridSettings.lensRadius = (presetLens?.radius ?? 0) * lensScale;
    hybridSettings.afManualLockZ = afManualLockDist !== null ? afManualLockDist : 0.0;
    // A button event also runs this function before the next render tick.
    hybridSettings.afSnapImmediate = snapImmediate || afPendingSnap;
    afPendingSnap = snapImmediate;
    // Reference distance used to project the preset radius in sensor pixels.
    hybridSettings.dofFocusDist = Math.max(0.2, camera.position.distanceTo(controls.target));
    hybridSettings.dofAperture = 0.0;

    // Sync HUD readout directly from the live GPU Dual-Pixel Front-Edge Auto-Focus buffer!
    const liveAf = hybridEngine.getLiveAfMetrics();
    if (afManualLockDist !== null) {
      afCurrentDist = afManualLockDist;
    } else if (Number.isFinite(liveAf.focusZ) && liveAf.focusZ > 0.02) {
      afCurrentDist = liveAf.focusZ;
    }

    syncAutoExposureState();
    if (snapImmediate || (afFrameCounter % 6) === 0) {
      refreshAfHud();
    }
  }

  function cycleAfMode(): void {
    // Resume a manual or fixed shot at its current aperture.
    if (afManualLockDist === null && !(fixedFocus && presetLens)) {
      afMode = AF_CYCLE[(AF_CYCLE.indexOf(afMode) + 1) % AF_CYCLE.length];
    }
    afManualLockDist = null;
    fixedFocus = false;
    updateAutoFocus(0.016, true);
    refreshAfHud();
    const msg =
      afMode === 'af-f2'
        ? 'Auto-Focus Bokeh: AF f/2.0 (Closest Center Subject · Cinema Shallow DoF)'
        : afMode === 'af-f4'
          ? 'Auto-Focus Bokeh: AF f/4.0 (Subtle Optical Depth)'
          : 'Auto-Focus Bokeh: OFF (Pinhole Sharp)';
    showToast(msg, 2400);
  }

  function applyCameraPreset(idx: number): void {
    if (!currentScene) return;
    const preset = currentScene.cameraPresets[idx] ?? currentScene.cameraPresets[0];
    if (!preset) return;
    activePresetIdx = idx;
    if (presetLens) hybridSettings.dofFocusDist = 0.85;
    presetLens = preset.lens;
    afManualLockDist = null;
    camera.fov = preset.fov ?? 46;
    camera.position.set(...preset.position);
    controls.target.set(...preset.target);
    if (currentScene.id === 'still-life-studio') {
      // Fallback when the lens is disabled or comparison mode is active.
      hybridSettings.dofFocusDist = camera.position.distanceTo(controls.target);
    }
    camera.updateProjectionMatrix();
    controls.update();
    camera.updateMatrixWorld();
    updateAutoFocus(0.016, true);
    gaussianEngine.resetHistory();
    hybridEngine.resetHistory();
    pathTraceHarness?.updateCamera();
    clearReference();
    document.querySelectorAll('#camera-presets button').forEach((btn, i) => {
      btn.classList.toggle('active', i === idx);
    });
  }

  let activeCustomBlobUrl: string | null = null;

  async function loadScene(sceneId: string, customGlbUrl?: string, customName?: string): Promise<void> {
    endReferenceCapture();
    clearReference();
    pipelines.invalidateBaselines();
    pipelines.resetNeuralVirtualTextures(null);
    pathTraceHarness?.invalidateScene();

    if (activeCustomBlobUrl && activeCustomBlobUrl !== customGlbUrl) {
      URL.revokeObjectURL(activeCustomBlobUrl);
      activeCustomBlobUrl = null;
    }
    if (customGlbUrl && customGlbUrl.startsWith('blob:')) {
      activeCustomBlobUrl = customGlbUrl;
    }

    showToast(`Loading scene: ${customName ?? sceneId}…`, 4000);
    // V29 Overlap HDRI fetch + parse concurrently with GLTF scene loading!
    if (!customGlbUrl) {
      if (sceneId === 'sunlit-loft') void prefetchHdri('kloofendal-sky-hdr');
      else if (sceneId === 'still-life-studio') void prefetchHdri('kitchen-country-hdr', sceneId);
      else if (sceneId === 'photoscanned-studio' || sceneId === 'leica-hero' || sceneId === 'lion-studio') {
        void prefetchHdri('studio-08-hdr');
      }
    } else {
      void prefetchHdri('studio-08-hdr');
    }
    let handle: LabSceneHandle;
    try {
      if (customGlbUrl) {
        handle = await loadHeroGltfScene('custom-glb', customName ?? 'Custom GLB', customGlbUrl);
      } else if (sceneId === 'cornell-torture') {
        handle = createCornellTortureScene();
      } else if (sceneId === 'cornell-classic') {
        handle = createCornellClassicScene();
      } else if (sceneId === 'sunlit-plant') {
        handle = createSunlitPlantScene();
      } else if (sceneId === 'photoscanned-studio') {
        handle = await loadPhotoscannedStudioScene();
      } else if (sceneId === 'leica-hero') {
        handle = await loadLeicaHeroScene();
      } else if (sceneId === 'sunlit-loft') {
        handle = await loadSunlitLoftScene();
      } else if (sceneId === 'lion-studio') {
        handle = await loadLionStudioScene();
      } else if (sceneId === 'still-life-studio') {
        handle = await loadStillLifeStudioScene();
      } else {
        handle = createCornellClassicScene();
      }
    } catch (err: any) {
      console.error('[QuasiRay] Scene load failed:', err);
      showToast(`Failed to load "${customName ?? sceneId}": ${err?.message ?? err}`, 6000);
      return;
    }

    if (currentScene) {
      if (currentScene.id === 'still-life-studio') hybridSettings.dofFocusDist = 0.85;
      currentScene.scene.remove(proxyVisualizer.group);
      currentScene.dispose();
      currentScene = null;
    }

    // V34 Universal Always-On Native Super-Res + Bump + Roughness + Curved Silhouette Refinement on EVERY scene & dropped .GLB!
    const srUrlQ = new URLSearchParams(window.location.search);
    if (srUrlQ.get('sr') !== 'off' && srUrlQ.get('stress') !== 'lowpoly_off') {
      await enhanceSceneAutoSuperResFast(handle.scene, {
        strength: 1.0,
        maxTotalMegapixels: 256.0,
        maxSize: 4096,
      });
    }

    // The HDRI may still be loading. Never trace the new scene with the old BVH.
    sceneLightingReady = false;
    currentScene = handle;
    // A long inertial tail keeps moving the reflected window after release.
    controls.dampingFactor = handle.id === 'still-life-studio' ? 0.30 : 0.14;
    sceneDefaultBg = handle.scene.background;
    handle.scene.add(proxyVisualizer.group);
    if (!customGlbUrl && sceneSelect.querySelector(`option[value="${handle.id}"]`)) {
      sceneSelect.value = handle.id;
    }
    document.querySelectorAll('#showcase-dock .dock-btn[data-showcase-scene]').forEach((btn) => {
      btn.classList.toggle('active', (btn as HTMLElement).dataset.showcaseScene === handle.id);
    });

    // Apply scene-tailored Volumetric God Rays & HDRI defaults (custom dropped .GLB gets Studio Small 08 .HDR automatically!)
    const autoGodRays =
      handle.id === 'sunlit-plant' || handle.id === 'sunlit-loft';
    chkGodRays.checked = autoGodRays;
    hybridSettings.enableGodRays = autoGodRays;
    if (handle.id === 'sunlit-plant') {
      hybridSettings.hdriExposure = 1.0;
      await applyHdriPreset('conservatory');
    } else if (handle.id === 'sunlit-loft') {
      // Luminous cool-white daylight sky streaming through the tall atelier window -> true cool-sky vs warm-sun GI!
      hybridSettings.hdriExposure = 2.35;
      await applyHdriPreset('kloofendal-sky-hdr');
    } else if (handle.id === 'still-life-studio') {
      hybridSettings.hdriExposure = 1.0;
      await applyHdriPreset('kitchen-country-hdr');
    } else if (
      handle.id === 'photoscanned-studio' ||
      handle.id === 'leica-hero' ||
      handle.id === 'lion-studio' ||
      handle.id === 'custom-glb'
    ) {
      hybridSettings.hdriExposure = 1.0;
      await applyHdriPreset('studio-08-hdr');
    } else {
      hybridSettings.hdriExposure = 1.0;
      await applyHdriPreset('none');
    }

    // Reset manual post effects. Camera presets control the optical aperture.
    const isArchvizLoft = handle.id === 'sunlit-loft';
    const targetBloom = 0;
    hybridSettings.bloomStrength = targetBloom;
    hybridSettings.bloomThreshold = isArchvizLoft ? 1.20 : 1.40;
    const bloomSliderEl = document.getElementById('slider-bloom') as HTMLInputElement | null;
    const bloomValEl = document.getElementById('val-bloom');
    if (bloomSliderEl) bloomSliderEl.value = String(targetBloom);
    if (bloomValEl) bloomValEl.textContent = targetBloom <= 0.001 ? 'OFF' : targetBloom.toFixed(3);
    pipelines.setLensOptics(0, 0);
    const lensSliderEl = document.getElementById('slider-lens-optics') as HTMLInputElement | null;
    const lensValEl = document.getElementById('val-lens-optics');
    const lensPct = 0;
    if (lensSliderEl) lensSliderEl.value = String(lensPct);
    if (lensValEl) lensValEl.textContent = lensPct <= 0.01 ? 'OFF' : `${Math.round(lensPct * 100)}%`;

    rebuildAfMeshList();
    cameraPresetsEl.innerHTML = '';
    handle.cameraPresets.forEach((p, idx) => {
      const btn = document.createElement('button');
      btn.className = 'view-btn' + (idx === 0 ? ' active' : '');
      btn.textContent = p.name;
      btn.addEventListener('click', () => applyCameraPreset(idx));
      cameraPresetsEl.appendChild(btn);
    });

    applyCameraPreset(0);
    rebuildGaussianProxy();
    sceneLightingReady = true;
    // Only the initial indoor load needs a short offscreen accumulation.
    // Normal camera motion, preset changes and reference captures stay immediate.
    warmupFrames = handle.interiorAperture && renderMode === 'hybrid-gaussian-pt' ? 30 : 0;
    warmupDeadline = 0;
    governor.notifySceneLoaded();

    if (renderMode === 'pathtracer') {
      const pt = await ensurePathTracer();
      await pt.ensureScene(handle.scene, camera, handle.id);
    }
  }

  function setRenderMode(mode: RenderMode): void {
    if (isCapturingRef) endReferenceCapture();
    if (viewMode === 'ref') setViewMode('live');
    renderMode = mode;
    // The probe baselines and hybrid transport start with different gains.
    const gains = mode === 'gaussian-probe' || mode === 'gaussian-analytic' ? giSettings : hybridSettings;
    for (const [key, value] of Object.entries({
      'gi-gain': gains.giGain, 'multi-bounce': gains.multiBounce, 'spec-gi': gains.specGain,
    })) {
      (document.getElementById('slider-' + key) as HTMLInputElement).valueAsNumber = value;
      document.getElementById('val-' + key)!.textContent = value.toFixed(2);
    }
    if (mode === 'gaussian-probe' || mode === 'gaussian-analytic') {
      giSettings.mode = mode;
      gaussianEngine.resetHistory();
    } else if (mode === 'hybrid-gaussian-pt') {
      hybridEngine.resetHistory();
    } else if (mode === 'ssgi' || mode === 'vxgi') {
      void pipelines.ensureRivalLoaded(mode);
    }
    document.querySelectorAll('#mode-list .mode-btn').forEach((btn) => {
      btn.classList.toggle('active', (btn as HTMLElement).dataset.mode === mode);
    });
    splitLabelLeft.textContent = mode === 'hybrid-gaussian-pt' ? 'HYBRID G-PT + SVGF' : mode.toUpperCase();
    if (mode === 'pathtracer' && currentScene) {
      proxyVisualizer.setVisible(false);
      showToast('Loading & building BVH for WebGPU Path Tracer…', 3000);
      ensurePathTracer().then((pt) => {
        if (!currentScene) return;
        pt.setMaxSamples(0);
        return pt.ensureScene(currentScene.scene, camera, currentScene.id).then(() => {
          showToast('WebGPU Path Tracer active (progressive ground truth)');
        });
      });
    } else {
      proxyVisualizer.setVisible(chkShowSplats.checked);
    }
  }

  function setViewMode(mode: ViewMode): void {
    if ((mode === 'split' || mode === 'flip' || mode === 'ref') && !currentRef) {
      showToast('Capture a Path-Traced Reference first to compare!');
      return;
    }
    viewMode = mode;
    document.querySelectorAll('.view-btn[data-view]').forEach((btn) => {
      btn.classList.toggle('active', (btn as HTMLElement).dataset.view === mode);
    });
    splitDivider.classList.toggle('hidden', mode !== 'split');
    btnShowcaseCompare.classList.toggle('active', mode === 'split');
    if (mode === 'split') {
      btnShowcaseCompare.textContent = 'Exit Split Wipe';
    } else if (currentRef) {
      btnShowcaseCompare.textContent = 'Show Split Wipe';
    } else {
      btnShowcaseCompare.textContent = 'Capture Path Trace';
    }
  }

  function setShowcaseMode(isShowcase: boolean): void {
    appEl.classList.toggle('showcase-mode', isShowcase);
    if (!isShowcase) {
      panel.classList.remove('collapsed');
      btnOpenPanel.classList.add('hidden');
    }
    btnModeToggle.textContent = isShowcase ? '⚙ Lab' : '✦ Showcase';
    resize(true);
  }

  let activeCaptureSpp = targetRefSpp;

  function endReferenceCapture(): void {
    referenceEpoch++;
    isCapturingRef = false;
    captureReady = false;
    finishingRefCapture = false;
    pathDepth.disabled = false;
    refProgressBar.classList.add('hidden');
    btnShowcaseCompare.textContent = currentRef ? 'Show Split Wipe' : 'Capture Path Trace';
  }

  function referenceFailed(epoch: number, error: unknown): void {
    if (epoch !== referenceEpoch || !isCapturingRef) return;
    endReferenceCapture();
    setRenderMode(prevModeBeforeCapture);
    console.error('Reference capture failed', error);
    showToast('Reference capture failed. Returned to live view.');
  }

  async function startReferenceCapture(overrideSpp?: number): Promise<void> {
    if (!currentScene) return;
    if (isCapturingRef) {
      endReferenceCapture();
      setRenderMode(prevModeBeforeCapture);
      showToast('Reference capture cancelled');
      return;
    }
    // Settle the last orbit delta before the tracer caches the camera.
    const damping = controls.enableDamping;
    controls.enableDamping = false;
    controls.update();
    controls.enableDamping = damping;
    camera.updateMatrixWorld();
    const epoch = ++referenceEpoch;
    const captureSpp = overrideSpp ?? targetRefSpp;
    resize();
    prevModeBeforeCapture = renderMode === 'pathtracer' ? 'hybrid-gaussian-pt' : renderMode;
    isCapturingRef = true;
    pathDepth.disabled = true;
    finishingRefCapture = false;
    proxyVisualizer.setVisible(false);
    refProgressBar.classList.remove('hidden');
    refProgressFill.style.width = '0%';
    refProgressText.textContent = `Loading Path Tracer…`;
    btnShowcaseCompare.textContent = 'Tracing Ref…';
    try {
      const pt = await ensurePathTracer();
      if (epoch !== referenceEpoch || !isCapturingRef || !currentScene) return;
      refProgressText.textContent = 'Building BVH…';
      await pt.ensureScene(currentScene.scene, camera, currentScene.id);
      if (epoch !== referenceEpoch || !isCapturingRef) return;
      pt.setMaxSamples(captureSpp);
      pt.reset();
      activeCaptureSpp = captureSpp;
      captureReady = true;
      showToast(`Tracing converged reference (${captureSpp} spp)…`);
    } catch (error) {
      referenceFailed(epoch, error);
    }
  }

  function downloadSnapshotPng(): void {
    try {
      const a = document.createElement('a');
      a.download = `quasiray-${currentScene?.id ?? 'render'}.png`;
      a.href = canvas.toDataURL('image/png');
      a.click();
      showToast('Saved high-res PNG snapshot!', 2200);
    } catch (err) {
      console.error(err);
      showToast('Snapshot failed — see console', 3000);
    }
  }

  // --- Wire UI events ---
  const TIER_CYCLE: QualityMode[] = ['auto', 'ultra', 'high', 'balanced', 'eco'];
  function setQualityMode(mode: QualityMode): void {
    const res = governor.setMode(mode);
    applyTierConfig(res.config, res.dprChanged);
    showToast(
      mode === 'auto'
        ? `Quality Tier: AUTO (${res.config.label} · adaptive quality)`
        : `Quality Tier: ${res.config.label} (${res.config.shortDesc})`,
      2600
    );
  }
  qualitySelect.addEventListener('change', () => {
    setQualityMode(qualitySelect.value as QualityMode);
  });

  function setRaySampling(value: string | null): void {
    const mode = value === 'full' || value === 'adaptive' ? value : 'auto';
    samplingSelect.value = mode;
    if (hybridSettings.sampling === mode) return;
    hybridSettings.sampling = mode;
    hybridEngine.resetHistory();
  }
  samplingSelect.addEventListener('change', () => setRaySampling(samplingSelect.value));

  function parseUpscaleParam(raw: string | null): UpscaleMode | null {
    if (!raw) return null;
    const v = raw.toLowerCase();
    if (v === 'dlaa' || v === 'native' || v === 'native-aa') return 'dlaa';
    if (v === 'tsr-quality' || v === 'tsr-q' || v === 'quality') return 'tsr-quality';
    if (v === 'tsr-balanced' || v === 'tsr-b' || v === 'balanced') return 'tsr-balanced';
    if (v === 'tsr-perf' || v === 'tsr-p' || v === 'perf' || v === 'performance') return 'tsr-perf';
    if (v === 'legacy-taa' || v === 'legacy' || v === 'taa') return 'legacy-taa';
    if (v === 'off' || v === 'none') return 'off';
    return null;
  }

  function setUpscaleMode(mode: UpscaleMode, showMsg = true): void {
    hybridSettings.upscaleMode = mode;
    if (showcaseUpscaleSelect) showcaseUpscaleSelect.value = mode;
    if (upscaleSelect) upscaleSelect.value = mode;
    hybridEngine.resetHistory();
    if (showMsg) {
      const labels: Record<UpscaleMode, string> = {
        dlaa: 'DLAA 1.0× (Native Temporal SR)',
        'tsr-fine': 'TSR Fine 0.875×',
        'tsr-quality': 'TSR Quality 0.75× (56% Raster · Negative LOD Bias)',
        'tsr-balanced': 'TSR Balanced 0.67× (44% Raster · Negative LOD Bias)',
        'tsr-perf': 'TSR Perf 0.58× (34% Raster · Negative LOD Bias)',
        'legacy-taa': 'Legacy TAA 1.0×',
        off: 'AA Off (Raw 1.0×)',
      };
      showToast(`Upscaler: ${labels[mode]}`, 2400);
    }
  }
  showcaseUpscaleSelect?.addEventListener('change', () => {
    setUpscaleMode(showcaseUpscaleSelect.value as UpscaleMode, true);
  });
  upscaleSelect?.addEventListener('change', () => {
    setUpscaleMode(upscaleSelect.value as UpscaleMode, true);
  });
  sliderRcasSharp?.addEventListener('input', () => {
    const v = parseFloat(sliderRcasSharp.value);
    hybridSettings.upscaleSharpness = Number.isFinite(v) ? v : 0.18;
    if (valRcasSharp) valRcasSharp.textContent = hybridSettings.upscaleSharpness.toFixed(2);
  });
  pillTier.addEventListener('click', () => {
    const curIdx = TIER_CYCLE.indexOf(governor.getMode());
    setQualityMode(TIER_CYCLE[(curIdx + 1) % TIER_CYCLE.length]);
  });
  pillAf?.addEventListener('click', cycleAfMode);
  btnShowcaseAf?.addEventListener('click', cycleAfMode);
  btnShowcaseAe?.addEventListener('click', toggleAutoExposure);

  // Shift+Click anywhere on the viewport to lock manual focus onto that exact 3D planar Z-depth!
  const afClickFwd = new THREE.Vector3();
  const afClickDelta = new THREE.Vector3();
  canvas.addEventListener('pointerdown', (e) => {
    if (!e.shiftKey || !currentScene || afMeshes.length === 0) return;
    currentScene.scene.updateMatrixWorld(true);
    const rect = canvas.getBoundingClientRect();
    const nx = ((e.clientX - rect.left) / Math.max(rect.width, 1)) * 2 - 1;
    const ny = -(((e.clientY - rect.top) / Math.max(rect.height, 1)) * 2 - 1);
    afNdc.set(nx, ny);
    afRaycaster.setFromCamera(afNdc, camera);
    const hits = afRaycaster.intersectObjects(afMeshes, false);
    if (hits.length > 0 && hits[0].distance > 0.02) {
      fixedFocus = false;
      if (afMode === 'off') afMode = 'af-f2';
      camera.getWorldDirection(afClickFwd).normalize();
      afClickDelta.subVectors(hits[0].point, camera.position);
      afManualLockDist = Math.max(0.03, afClickDelta.dot(afClickFwd));
      updateAutoFocus(0.016, true);
      refreshAfHud();
      showToast(`Manual Focus locked at ${afManualLockDist.toFixed(2)}m · press [B] to resume Auto-Focus`, 2600);
    }
  });

  btnCopyBench.addEventListener('click', async () => {
    const prof = renderMode === 'hybrid-gaussian-pt' ? hybridEngine.profiler : gaussianEngine.profiler;
    const drawSize = renderer.getDrawingBufferSize(new THREE.Vector2());
    const payload = {
      version: '1.0-rc',
      adapter: adapterLabel,
      hardwareClass: hwClass.hardwareClass,
      qualityMode: governor.getMode(),
      activeTier: governor.getActiveTier(),
      scene: currentScene?.id ?? 'none',
      resolution: [drawSize.width, drawSize.height],
      gpuTimersSupported: prof.supported,
      gpuGiMs: Number(prof.getTotalMs().toFixed(2)),
      est3060Ms: Number((prof.getTotalMs() * prof.scaleTo3060).toFixed(2)),
      passes: prof.getTimings().map((t) => ({ name: t.name, ms: Number(t.ms.toFixed(2)) })),
      triangles: currentHierarchy?.sourceTriangles ?? 0,
      gaussiansL0: currentHierarchy?.l0Count ?? 0,
      tlasInstances: hybridEngine.bvhData?.instanceCount ?? 1,
      atlasSize: [hybridEngine.bvhData?.atlasWidth ?? 1, hybridEngine.bvhData?.atlasHeight ?? 1],
      dofAperture: hybridSettings.dofAperture ?? 0,
      flip: statFlip.textContent,
      relMSE: statRelMse.textContent,
      leak: statLeak.textContent,
    };
    const json = JSON.stringify(payload, null, 2);
    try {
      await navigator.clipboard.writeText(json);
      showToast('Copied telemetry JSON to clipboard!', 2400);
    } catch {
      console.info('[QuasiRay Telemetry]\n' + json);
      showToast('Logged telemetry JSON to console', 2400);
    }
  });

  btnSavePng.addEventListener('click', downloadSnapshotPng);
  btnShowcasePng.addEventListener('click', downloadSnapshotPng);
  btnModeToggle.addEventListener('click', () => {
    setShowcaseMode(!appEl.classList.contains('showcase-mode'));
  });
  document.querySelectorAll('#showcase-dock .dock-btn[data-showcase-scene]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const sid = (btn as HTMLElement).dataset.showcaseScene;
      if (sid) loadScene(sid);
    });
  });
  btnShowcaseGlb.addEventListener('click', () => glbInput.click());
  btnShowcaseCompare.addEventListener('click', () => {
    if (isCapturingRef) {
      void startReferenceCapture();
      return;
    }
    if (currentRef && currentRef.samples === targetRefSpp) {
      setViewMode(viewMode === 'split' ? 'live' : 'split');
    } else {
      void startReferenceCapture(targetRefSpp);
    }
  });

  if (showcaseRefSppSelect) {
    showcaseRefSppSelect.addEventListener('change', () => {
      const spp = Math.max(16, Math.min(2048, parseInt(showcaseRefSppSelect.value, 10) || 128));
      targetRefSpp = spp;
      const sliderEl = document.getElementById('slider-ref-spp') as HTMLInputElement | null;
      const valEl = document.getElementById('val-ref-spp');
      if (sliderEl) sliderEl.value = String(spp);
      if (valEl) valEl.textContent = String(spp);
      if (currentRef && currentRef.samples !== spp && !isCapturingRef) {
        btnShowcaseCompare.textContent = `Trace ${spp} spp Ref`;
      }
      showToast(`Path Tracer capture set to ${spp} spp`, 1800);
    });
  }

  sceneSelect.addEventListener('change', () => loadScene(sceneSelect.value));
  hdriSelect.addEventListener('change', async () => {
    const val = hdriSelect.value as HdriPreset;
    if (val !== 'custom') {
      try {
        await applyHdriPreset(val);
        showToast(`HDRI Environment: ${hybridEngine.getHdriName()}`);
      } catch (err: any) {
        console.error(err);
        showToast(`HDRI load failed: ${err?.message ?? err}`, 5000);
      }
    }
  });

  document.querySelectorAll('#mode-list .mode-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const m = (btn as HTMLElement).dataset.mode as RenderMode;
      setRenderMode(m);
    });
  });

  document.querySelectorAll('.view-btn[data-view]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const v = (btn as HTMLElement).dataset.view as ViewMode;
      setViewMode(v);
    });
  });

  document.getElementById('btn-capture-ref')!.addEventListener('click', () => {
    void startReferenceCapture();
  });

  document.getElementById('btn-clear-ref')!.addEventListener('click', () => {
    if (isCapturingRef) setRenderMode(prevModeBeforeCapture);
    clearReference();
    showToast('Reference cleared');
  });

  document.getElementById('btn-step-light')!.addEventListener('click', () => {
    if (!currentScene) return;
    currentScene.triggerLightStep();
    pipelines.markVxgiLightingDirty();
    hybridEngine.notifyLightChanged();
    pathTraceHarness?.updateLights();
    lagTracker.start(frameCount, performance.now(), lastMeanLum);
    showToast('Light step triggered — measuring GI response latency…');
  });

  const glbInput = document.getElementById('glb-file-input') as HTMLInputElement;
  document.getElementById('btn-load-glb')!.addEventListener('click', () => glbInput.click());
  glbInput.addEventListener('change', () => {
    const file = glbInput.files?.[0];
    if (!file) return;
    const url = URL.createObjectURL(file);
    loadScene('custom-glb', url, file.name);
  });

  const hdrInput = document.getElementById('hdr-file-input') as HTMLInputElement;
  document.getElementById('btn-load-hdr')!.addEventListener('click', () => hdrInput.click());
  hdrInput.addEventListener('change', () => {
    const file = hdrInput.files?.[0];
    if (!file) return;
    loadHdriFile(file);
  });

  viewportWrap.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropOverlay.classList.remove('hidden');
  });
  viewportWrap.addEventListener('dragleave', () => dropOverlay.classList.add('hidden'));
  viewportWrap.addEventListener('drop', (e) => {
    e.preventDefault();
    dropOverlay.classList.add('hidden');
    const file = e.dataTransfer?.files?.[0];
    if (!file) return;
    const lower = file.name.toLowerCase();
    if (lower.endsWith('.hdr')) {
      loadHdriFile(file);
    } else if (lower.endsWith('.glb') || lower.endsWith('.gltf')) {
      const url = URL.createObjectURL(file);
      loadScene('custom-glb', url, file.name);
    }
  });

  const bindSlider = (id: string, valId: string, onChange: (v: number) => void, digits = 2) => {
    const el = document.getElementById(id) as HTMLInputElement;
    const valEl = document.getElementById(valId)!;
    el.addEventListener('input', () => {
      const v = parseFloat(el.value);
      valEl.textContent = digits === 0 ? String(Math.round(v)) : v.toFixed(digits);
      onChange(v);
    });
  };

  bindSlider('slider-path-depth', 'val-path-depth', (v) => {
    hybridSettings.maxPathBounces = v;
    pathTraceHarness?.setMaxBounces(v);
    hybridEngine.resetHistory();
    clearReference();
  }, 0);

  bindSlider('slider-ref-spp', 'val-ref-spp', (v) => {
    targetRefSpp = Math.round(v);
    if (showcaseRefSppSelect) {
      const match = Array.from(showcaseRefSppSelect.options).find((o) => Number(o.value) === targetRefSpp);
      if (match) showcaseRefSppSelect.value = match.value;
    }
    if (currentRef && currentRef.samples !== targetRefSpp && !isCapturingRef) {
      btnShowcaseCompare.textContent = `Trace ${targetRefSpp} spp Ref`;
    }
  }, 0);
  bindSlider(
    'slider-proxy-budget',
    'val-proxy-budget',
    (v) => {
      proxyBudget = Math.round(v);
      rebuildGaussianProxy();
    },
    0
  );
  bindSlider('slider-gi-gain', 'val-gi-gain', (v) => {
    giSettings.giGain = v;
    hybridSettings.giGain = v;
  });
  bindSlider('slider-multi-bounce', 'val-multi-bounce', (v) => {
    giSettings.multiBounce = v;
    hybridSettings.multiBounce = v;
  });
  bindSlider('slider-spec-gi', 'val-spec-gi', (v) => {
    giSettings.specGain = v;
    hybridSettings.specGain = v;
  });
  bindSlider(
    'slider-probe-stride',
    'val-probe-stride',
    (v) => {
      giSettings.probeStride = Math.round(v);
      gaussianEngine.resetHistory();
    },
    0
  );
  bindSlider('slider-temporal', 'val-temporal', (v) => {
    giSettings.temporalAlpha = v;
    hybridSettings.temporalAlpha = v;
  });
  bindSlider('slider-svgf', 'val-svgf', (v) => {
    hybridSettings.denoiseStrength = v;
  }, 1);
  bindSlider('slider-micro-detail', 'val-micro-detail', (v) => {
    pipelines.setMicroDetailStrength(v);
    hybridSettings.postMicroDetail = v;
    hybridEngine.resetHistory();
  });
  bindSlider('slider-film-grain', 'val-film-grain', (v) => {
    hybridSettings.postFilmGrain = v;
  });
  const sliderBloom = document.getElementById('slider-bloom') as HTMLInputElement | null;
  const valBloom = document.getElementById('val-bloom');
  sliderBloom?.addEventListener('input', () => {
    const v = parseFloat(sliderBloom.value);
    hybridSettings.bloomStrength = v;
    if (valBloom) valBloom.textContent = v <= 0.001 ? 'OFF' : v.toFixed(3);
  });
  const sliderLensOptics = document.getElementById('slider-lens-optics') as HTMLInputElement | null;
  const valLensOptics = document.getElementById('val-lens-optics');
  sliderLensOptics?.addEventListener('input', () => {
    const v = parseFloat(sliderLensOptics.value);
    pipelines.setLensOptics(v * 0.42, v * 0.003);
    if (valLensOptics) valLensOptics.textContent = v <= 0.01 ? 'OFF' : `${Math.round(v * 100)}%`;
  });
  const selectTonemapper = document.getElementById('select-tonemapper') as HTMLSelectElement;
  let toneMode = selectTonemapper.value as ToneMapperMode;
  pipelines.setToneMapper(toneMode);
  selectTonemapper.addEventListener('change', () => {
    toneMode = selectTonemapper.value as ToneMapperMode;
    pipelines.setToneMapper(toneMode);
    showToast(`View transform · ${selectTonemapper.selectedOptions[0].text}`);
  });
  const selectParticles = document.getElementById('select-particles') as HTMLSelectElement | null;
  selectParticles?.addEventListener('change', () => {
    const mode = selectParticles.value as 'off' | 'sunbeam-dust' | 'embers' | 'mist';
    hybridSettings.particleMode = mode;
    if (mode === 'embers' && (hybridSettings.bloomStrength ?? 0) < 0.04) {
      hybridSettings.bloomStrength = 0.06;
      if (sliderBloom) sliderBloom.value = '0.06';
      if (valBloom) valBloom.textContent = '0.060';
    }
    const labels: Record<string, string> = {
      off: 'GPU Particles: OFF (0.00ms)',
      'sunbeam-dust': 'Sunbeam Dust (BVH4 Ray-Shadowed + Mie + Surfel GI)',
      embers: 'GI Embers (Real-Time World-Illuminating Sparks + Optical Bloom!)',
      mist: 'Volumetric Mist (BVH4 Shadowed + Surfel GI)',
    };
    showToast(labels[mode] ?? mode, 3000);
  });
  bindSlider('slider-particle-count', 'val-particle-count', (v) => {
    hybridSettings.particleCount = Math.round(v);
  }, 0);
  bindSlider('slider-particle-intensity', 'val-particle-intensity', (v) => {
    hybridSettings.particleIntensity = v;
  });

  chkHalfRes.addEventListener('change', () => {
    hybridSettings.halfResTrace = chkHalfRes.checked;
    hybridEngine.resetHistory();
  });

  chkDynamicOrbit.addEventListener('change', () => {
    hybridSettings.dynamicMotionScale = chkDynamicOrbit.checked;
  });

  chkCaustics.addEventListener('change', () => {
    hybridSettings.enableCaustics = chkCaustics.checked;
    if (chkCaustics.checked && hybridSettings.causticPhotons === 0) {
      hybridSettings.causticPhotons = 4096;
    }
    hybridEngine.resetHistory();
  });

  chkGodRays.addEventListener('change', () => {
    hybridSettings.enableGodRays = chkGodRays.checked;
    hybridEngine.resetHistory();
  });

  chkMicroShadows.addEventListener('change', () => {
    hybridSettings.enableMicroShadows = chkMicroShadows.checked;
    hybridEngine.resetHistory();
  });

  chkNormalPartition.addEventListener('change', () => rebuildGaussianProxy());
  chkShowSplats.addEventListener('change', () => {
    proxyVisualizer.setVisible(chkShowSplats.checked && renderMode !== 'pathtracer');
  });
  proxyVizSelect.addEventListener('change', () => {
    proxyVisualizer.setMode(proxyVizSelect.value as ProxyVizMode);
  });

  const panel = document.getElementById('panel')!;
  const btnOpenPanel = document.getElementById('btn-open-panel')!;
  document.getElementById('btn-toggle-panel')!.addEventListener('click', () => {
    setShowcaseMode(true);
  });
  btnOpenPanel.addEventListener('click', () => {
    setShowcaseMode(false);
  });

  let draggingSplit = false;
  splitDivider.addEventListener('pointerdown', (e) => {
    draggingSplit = true;
    (e.target as HTMLElement).setPointerCapture(e.pointerId);
  });
  window.addEventListener('pointermove', (e) => {
    if (!draggingSplit) return;
    const rect = viewportWrap.getBoundingClientRect();
    splitPos = Math.max(0.03, Math.min(0.97, (e.clientX - rect.left) / rect.width));
    splitDivider.style.left = `${splitPos * 100}%`;
  });
  window.addEventListener('pointerup', () => (draggingSplit = false));

  controls.addEventListener('change', () => {
    // A captured image is only valid at its original camera pose.
    if (isCapturingRef) {
      endReferenceCapture();
      setRenderMode(prevModeBeforeCapture);
      showToast('Camera moved. Reference capture cancelled.');
    }
    if (currentRef) clearReference();
    if (renderMode === 'pathtracer' && !isCapturingRef) {
      pathTraceHarness?.updateCamera();
    }
  });

  window.addEventListener('keydown', (e) => {
    if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
    if (e.key === '1') {
      setRenderMode('hybrid-gaussian-pt');
      setViewMode('live');
    } else if (e.key === '2') setRenderMode('gaussian-probe');
    else if (e.key === '3') setRenderMode('gaussian-analytic');
    else if (e.key === '4') setRenderMode('raster');
    else if (e.key === '5') setRenderMode('ssgi');
    else if (e.key === '6') setRenderMode('vxgi');
    else if (e.key === '7') setRenderMode('pathtracer');
    else if (e.key.toLowerCase() === 'g') {
      chkShowSplats.checked = !chkShowSplats.checked;
      proxyVisualizer.setVisible(chkShowSplats.checked && renderMode !== 'pathtracer');
    } else if (e.key.toLowerCase() === 's') {
      setViewMode(viewMode === 'split' ? 'live' : 'split');
    } else if (e.key.toLowerCase() === 'f') {
      setViewMode(viewMode === 'flip' ? 'live' : 'flip');
    } else if (e.key.toLowerCase() === 'q') {
      const curIdx = TIER_CYCLE.indexOf(governor.getMode());
      setQualityMode(TIER_CYCLE[(curIdx + 1) % TIER_CYCLE.length]);
    } else if (e.key.toLowerCase() === 'b') {
      cycleAfMode();
    } else if (e.key.toLowerCase() === 'e') {
      toggleAutoExposure();
    }
  });

  // Support deep-link URL params (?mode=lab&scene=leica-hero&tier=balanced) and open Showcase on Leica Hero by default!
  const startLabMode = urlParams.get('mode') === 'lab';
  setShowcaseMode(!startLabMode);
  setRaySampling(urlParams.get('sampling'));
  const reqTier = urlParams.get('tier') as QualityMode | null;
  if (reqTier && TIER_CYCLE.includes(reqTier)) {
    const res = governor.setMode(reqTier);
    applyTierConfig(res.config, true);
  }
  const initialScene = urlParams.get('scene') || 'leica-hero';
  const reqPreset = parseInt(urlParams.get('preset') || '', 10);
  const stressParam = urlParams.get('stress') || '';
  const lightingParam = urlParams.get('lighting') || '';
  const profParam = urlParams.get('prof') === '1';
  const orbitParam = urlParams.get('orbit') === '1';
  const srOffParam = urlParams.get('sr') === 'off';
  const reqUpscale = parseUpscaleParam(urlParams.get('upscale'));
  if (reqUpscale) {
    setUpscaleMode(reqUpscale, false);
  } else {
    setUpscaleMode('tsr-quality', false);
  }
  const reqSharp = parseFloat(urlParams.get('sharp') || '');
  if (Number.isFinite(reqSharp) && reqSharp >= 0 && reqSharp <= 1) {
    hybridSettings.upscaleSharpness = reqSharp;
    if (sliderRcasSharp) sliderRcasSharp.value = String(reqSharp);
    if (valRcasSharp) valRcasSharp.textContent = reqSharp.toFixed(2);
  }
  if (stressParam === 'lowpoly_off' || srOffParam) {
    hybridSettings.postMicroDetail = 0.0;
    pipelines.setMicroDetailStrength(0.0);
  }
  const bootSize = renderer.getDrawingBufferSize(new THREE.Vector2());
  hybridEngine.prepareUpscaler(bootSize.x, bootSize.y, hybridSettings.upscaleMode ?? 'legacy-taa');
  const tBootLoad0 = performance.now();
  await loadScene(initialScene);
  await hybridEngine.ready;
  if (Number.isFinite(reqPreset) && reqPreset >= 0) {
    applyCameraPreset(reqPreset);
  }
  // V27 Extreme Low-Light (twilight/dim lamp) & High-Light (blazing noon sun) stress-test lighting modes
  const loadedScene = currentScene as { scene: THREE.Scene; lights: Array<{ kind: string; light: THREE.Light; baseIntensity: number }> } | null;
  if (loadedScene && (lightingParam === 'low' || lightingParam === 'high')) {
    const isLow = lightingParam === 'low';
    for (const ld of loadedScene.lights) {
      if (ld.kind === 'point') {
        ld.light.intensity = ld.baseIntensity * (isLow ? 1.85 : 1.0);
      } else {
        ld.light.intensity = ld.baseIntensity * (isLow ? 0.10 : 2.65);
      }
    }
    const baseExp = Math.max(0.05, hybridSettings.hdriExposure);
    hybridSettings.hdriExposure = isLow ? baseExp * 0.14 : baseExp * 1.70;
    loadedScene.scene.environmentIntensity = hybridSettings.hdriExposure;
    loadedScene.scene.backgroundIntensity = hybridSettings.hdriExposure;
    (pathTraceHarness as { invalidateScene?: () => void } | null)?.invalidateScene?.();
    hybridEngine.notifyLightChanged();
    hybridEngine.resetHistory();
  }
  const totalBootMs = performance.now() - tBootLoad0;
  const loadedHier = currentHierarchy as { buildMs: number; sourceTriangles: number } | null;
  const loadTiming = {
    scene: initialScene,
    stress: stressParam || 'normal',
    totalBootMs: Math.round(totalBootMs),
    pipelineCompileMs: Math.round(hybridEngine.pipelineCompileMs),
    bvhBuildMs: Math.round(hybridEngine.bvhData?.buildMs ?? 0),
    proxyBuildMs: Math.round(loadedHier?.buildMs ?? 0),
    sourceTriangles: loadedHier?.sourceTriangles ?? 0,
  };
  (window as any).__loadTiming = loadTiming;
  console.info('[QuasiRay Startup]', loadTiming);
  let telEl = document.getElementById('v25-telemetry');
  if (!telEl) {
    telEl = document.createElement('div');
    telEl.id = 'v25-telemetry';
    telEl.style.cssText = 'position:fixed;left:0;top:0;width:1px;height:1px;overflow:hidden;opacity:0.001;pointer-events:none;white-space:pre;';
    document.body.appendChild(telEl);
  }
  const telPayload = {
    loadTiming,
    stressStats: (window as any).__stressStats ?? null,
    superResStats: (window as any).__superResStats ?? null,
  };
  const telStr = JSON.stringify(telPayload);
  telEl.textContent = telStr;
  telEl.setAttribute('data-json', telStr);
  document.title = 'QuasiRay Lab · ' + loadTiming.scene;

  // --- Main Render & Pure WebGPU Telemetry Loop ---
  let frameCount = 0;
  let fpsAccum = 0;
  let fpsFrames = 0;
  let lastNow = performance.now();
  let lastMetricTime = 0;
  let lastVizSyncTime = 0;
  let lastRefPollTime = 0;
  let lastLagReport = '';
  let animClock = 0;

  function tick(now: number): void {
    requestAnimationFrame(tick);

    const dtMs = Math.min(100, now - lastNow);
    lastNow = now;
    if (!currentScene || !sceneLightingReady) return;
    if (warmupFrames > 0) {
      if (!warmupDeadline) warmupDeadline = now + 450;
      if (now >= warmupDeadline || isCapturingRef || viewMode !== 'live' ||
          renderMode !== 'hybrid-gaussian-pt' || orbitParam) {
        warmupFrames = 0;
      }
    }
    // Skip offscreen updates in the displayed frame rate.
    if (warmupFrames === 0) {
      fpsAccum += dtMs;
      fpsFrames++;
    }
    if (fpsAccum >= 400) {
      const fps = (fpsFrames * 1000) / fpsAccum;
      statFps.textContent = fps.toFixed(0);
      statFps.className = 'v ' + (fps >= 55 ? 'good' : fps >= 30 ? 'warn' : 'bad');
      fpsAccum = 0;
      fpsFrames = 0;
    }

    if (orbitParam && !isCapturingRef && viewMode !== 'ref') {
      const off = camera.position.clone().sub(controls.target);
      off.applyAxisAngle(new THREE.Vector3(0, 1, 0), dtMs * 0.00055);
      camera.position.copy(controls.target).add(off);
    }
    controls.update();
    camera.updateMatrixWorld();
    if (!isCapturingRef && currentRef && viewMode === 'ref' && renderMode !== 'pathtracer') {
      // Hold the saved HDR frame without restarting live lighting or advancing animation.
      pipelines.renderReferenceOnly(currentScene, camera);
      return;
    }
    updateAutoFocus(dtMs * 0.001, false);

    if (!isCapturingRef) {
      animClock += dtMs * 0.001;
      const { lightMoved, geometryMoved } = currentScene.update(
        animClock,
        chkAnimateLight.checked,
        chkAnimateBlocker.checked
      );
      if (lightMoved) {
        pipelines.markVxgiLightingDirty();
        // V29 Smooth light animation uses notifyLightGliding() -> preserves ReSTIR temporal reuse without boiling!
        hybridEngine.notifyLightGliding();
        if (renderMode === 'pathtracer') pathTraceHarness?.updateLights();
      }
      if (geometryMoved) {
        pipelines.markVxgiGeometryDirty();
        // v1.0 Zero-Rebuild (<0.15 ms) 16-Instance Multi-Object Dynamic BLAS/TLAS Refit!
        hybridEngine.refitDynamicScene();
        if (
          (renderMode === 'gaussian-probe' || renderMode === 'gaussian-analytic') &&
          currentHierarchy &&
          currentHierarchy.sourceTriangles < 16000 &&
          frameCount % 3 === 0
        ) {
          const h = buildGaussianProxyFromScene(
            currentScene.scene,
            proxyBudget,
            chkNormalPartition.checked
          );
          currentHierarchy = h;
          gaussianEngine.uploadHierarchy(h);
        }
        if (renderMode === 'pathtracer') pathTraceHarness?.updateTransforms();
      }
    }

    if (isCapturingRef && (!captureReady || finishingRefCapture)) return;
    if (isCapturingRef && pathTraceHarness) {
      const epoch = referenceEpoch;
      const pt = pathTraceHarness;
      const step = pt.renderOneStep();
      if (!finishingRefCapture && (now - lastRefPollTime > 120 || step.complete)) {
        lastRefPollTime = now;
        pt.pollSampleCounts().then(async (c) => {
          if (epoch !== referenceEpoch || !isCapturingRef || finishingRefCapture) return;
          const pct = Math.min(100, (c.avg / activeCaptureSpp) * 100);
          refProgressFill.style.width = `${pct.toFixed(1)}%`;
          refProgressText.textContent = `${Math.round(c.avg)} / ${activeCaptureSpp} spp (${c.sps.toFixed(0)} spp/s)`;
          btnShowcaseCompare.textContent = `Tracing ${Math.round(pct)}%…`;
          if (c.finished >= 0.99 || c.avg >= activeCaptureSpp) {
            finishingRefCapture = true;
            const snap = await pt.captureReferenceSnapshot(
              Math.round(c.avg),
              currentScene!.id,
              metricReadback
            );
            if (epoch !== referenceEpoch || !isCapturingRef) {
              snap?.renderTarget.dispose();
              return;
            }
            if (!snap) throw new Error('Path tracer unavailable during capture');
            endReferenceCapture();
            if (currentRef) currentRef.renderTarget.dispose();
            currentRef = snap;
            pipelines.setReference(snap);
            splitLabelRight.textContent = `REF ${snap.samples} SPP`;
            setRenderMode(prevModeBeforeCapture);
            setViewMode('ref');
            showToast(`Reference held · ${snap.samples} spp · S to compare · 1 for live`);
          }
        }).catch((error) => referenceFailed(epoch, error));
      }
    } else if (renderMode === 'pathtracer' && pathTraceHarness) {
      pathTraceHarness.renderOneStep();
      if (now - lastRefPollTime > 250) {
        lastRefPollTime = now;
        pathTraceHarness.pollSampleCounts();
      }
    } else {
      pipelines.setViewParams(viewMode, splitPos, giSettings.giGain, giSettings.specGain);
      const isOutdoor = currentScene.id === 'sunlit-plant';
      const skyColor =
        currentScene.id === 'sunlit-plant'
          ? new THREE.Color(0xc2dcf5)
          : isOutdoor
            ? new THREE.Color(0x9dc2e8)
            : new THREE.Color(0x040508);
      const skyIntensity = currentScene.id === 'sunlit-plant' ? 1.6 : isOutdoor ? 1.75 : 0.0;

      if (renderMode === 'hybrid-gaussian-pt') {
        // Match the pinhole reference during comparison without changing the live controls.
        const matchPreview = toneMode === 'preview' && (viewMode === 'split' || viewMode === 'flip');
        pipelines.renderHybridGaussianPt(
          currentScene,
          camera,
          hybridEngine,
          matchPreview
            ? { ...hybridSettings, afLensScale: 0, lensRadius: 0, dofAperture: 0, bloomStrength: 0, postFilmGrain: 0, enableAutoExposure: false }
            : hybridSettings,
          skyColor,
          skyIntensity,
          proxyVisualizer.group,
          warmupFrames === 0
        );
        if (warmupFrames > 0) {
          warmupFrames--;
          return;
        }
        // v0.1 Closed-loop Zero-Pulse Adaptive Hardware Governor (adapts on the fly without pulsing!)
        const govRes = governor.tick(
          dtMs,
          hybridEngine.profiler.getTotalMs(),
          hybridEngine.profiler.supported,
          hybridEngine.isCameraMoving(),
          true
        );
        if (govRes.tierChanged) {
          applyTierConfig(govRes.config, govRes.dprChanged);
          if (govRes.reason) showToast(govRes.reason, 2600);
        }
      } else if (renderMode === 'ssgi' || renderMode === 'vxgi') {
        pipelines.renderThreeJsBaseline(currentScene, camera, renderMode, proxyVisualizer.group);
      } else if (renderMode !== 'pathtracer') {
        pipelines.renderGaussianOrRaster(
          currentScene,
          camera,
          renderMode,
          gaussianEngine,
          giSettings,
          skyColor,
          skyIntensity,
          proxyVisualizer.group
        );
      }
    }

    if (
      chkShowSplats.checked &&
      (renderMode === 'gaussian-probe' || renderMode === 'gaussian-analytic') &&
      now - lastVizSyncTime > 200
    ) {
      lastVizSyncTime = now;
      gaussianEngine.requestL0RadianceReadback((rgb) => {
        proxyVisualizer.updateRadianceColors(rgb, null);
      });
    }

    // Pure WebGPU GPU-to-CPU metric readback (works cleanly on ALL modes, regardless of viewMode!)
    if (!isCapturingRef && now - lastMetricTime > 260) {
      lastMetricTime = now;

      if (renderMode === 'hybrid-gaussian-pt' || renderMode === 'gaussian-probe' || renderMode === 'gaussian-analytic') {
        const prof = renderMode === 'hybrid-gaussian-pt' ? hybridEngine.profiler : gaussianEngine.profiler;
        const timings = prof.getTimings();
        const totalMs = prof.getTotalMs();
        if (renderMode === 'hybrid-gaussian-pt') {
          const ri = hybridEngine.getResolutionInfo();
          if (upscaleResDesc) {
            const rate = ri.refreshStride === 1 ? 'Full rate' : `Adaptive · 1/${ri.refreshStride} base rate`;
            const srTag = hybridEngine.isTemporalUpscalerReady() ? 'SR:ON' : 'SR:INIT';
            upscaleResDesc.textContent = `Out ${ri.displayW}×${ri.displayH} · Render ${ri.renderW}×${ri.renderH} · Trace ${ri.traceW}×${ri.traceH} · ${srTag} · ${rate}`;
          }
          (window as any).__upscaleInfo = {
            ...ri,
            gpuMs: Number(totalMs.toFixed(2)),
            tsrReady: hybridEngine.isTemporalUpscalerReady(),
            passes: timings.map((t) => ({ name: t.name, ms: Number(t.ms.toFixed(2)) })),
          };
        }
        if (prof.supported && totalMs > 0.001) {
          const proj3060 = totalMs * prof.scaleTo3060;
          statGiMs.textContent = `${totalMs.toFixed(2)} ms`;
          statGiMs.className = 'v ' + (totalMs <= 5.0 ? 'good' : totalMs <= 12.0 ? 'warn' : 'bad');
          stat3060Ms.textContent = `${proj3060.toFixed(1)} ms`;
          stat3060Ms.className = 'v ' + (proj3060 <= 10.0 ? 'good' : proj3060 <= 16.7 ? 'warn' : 'bad');
          passTimingsEl.innerHTML = timings
            .map(
              (t) =>
                `<div class="metric-row"><span class="mk">${t.name}</span><span class="mv">${t.ms.toFixed(2)} ms</span></div>`
            )
            .join('');
          if (profParam && frameCount >= 40) {
            const compactPasses = timings
              .map((t) => `${t.name.split('.')[0].trim()}=${t.ms.toFixed(2)}`)
              .join('|');
            const nvSt = pipelines.getNeuralVirtualState();
            const nvName = (nvSt?.material as any)?.name || 'mat';
            const nvTag = nvSt?.active ? `|nvt=${nvName}:${nvSt.virtualRes}px(${Math.round(nvSt.lastMs)}ms)` : '';
            document.title = `PROF|${initialScene}|${lightingParam || 'std'}|tot=${totalMs.toFixed(2)}ms|${compactPasses}${nvTag}`;
          }
        } else {
          const gm = governor.getMetrics();
          statGiMs.textContent = `${gm.emaCpuMs.toFixed(1)} ms*`;
          statGiMs.className = 'v ' + (gm.emaCpuMs <= 17.5 ? 'good' : gm.emaCpuMs <= 25.0 ? 'warn' : 'bad');
          stat3060Ms.textContent = governor.getConfig().label;
          stat3060Ms.className = 'v good';
          passTimingsEl.innerHTML = `<div class="metric-row"><span class="mk">Frame Time (CPU fallback)</span><span class="mv">${gm.emaCpuMs.toFixed(1)} ms</span></div>`;
        }
      } else if (renderMode === 'pathtracer' && pathTraceHarness) {
        statGiMs.textContent = `${pathTraceHarness.lastFrameMs.toFixed(1)} ms`;
        stat3060Ms.textContent = `${Math.round(pathTraceHarness.currentSamples)} spp`;
        passTimingsEl.innerHTML = `<div class="metric-row"><span class="mk">Path Tracer Speed</span><span class="mv">${pathTraceHarness.samplesPerSecond.toFixed(1)} spp/s</span></div>`;
      } else {
        statGiMs.textContent = renderMode.toUpperCase();
        stat3060Ms.textContent = '--';
        passTimingsEl.innerHTML = `<div class="metric-row"><span class="mk">Active Baseline</span><span class="mv">${renderMode.toUpperCase()}</span></div>`;
      }

      if (renderMode !== 'pathtracer') {
        const liveGpuTex = pipelines.getLiveLinearGPUTexture();
        if (liveGpuTex) {
          const capturedScene = currentScene;
          const capturedRef = currentRef;
          const capturedPreset = activePresetIdx;
          const capturedFrame = frameCount;
          metricReadback.readRGB(liveGpuTex, true, false).then((liveRGB) => {
            if (!liveRGB || !capturedScene) return;

            let meanLum = 0;
            for (let i = 0; i < liveRGB.length; i += 3) {
              meanLum += 0.2126 * liveRGB[i] + 0.7152 * liveRGB[i + 1] + 0.0722 * liveRGB[i + 2];
            }
            meanLum /= liveRGB.length / 3;
            lastMeanLum = meanLum;

            const lag = lagTracker.tick(capturedFrame, performance.now(), meanLum);
            if (lag.firstResponseFrames !== null || lag.settledMs !== null) {
              const rStr = lag.firstResponseFrames !== null ? `${lag.firstResponseFrames}f` : '…';
              const sStr = lag.settledMs !== null ? `${lag.settledMs.toFixed(0)}ms` : 'settling…';
              lastLagReport = `Step-Lag: first=${rStr}, settled=${sStr} (target ≤500ms)`;
            }

            if (capturedScene.leakProbe && capturedPreset === capturedScene.leakProbe.presetIndex) {
              const leak = measureThinWallLeak(
                liveRGB,
                metricReadback.width,
                metricReadback.height,
                capturedScene.leakProbe
              );
              statLeak.textContent = `${leak.leakPercent.toFixed(2)}%`;
              statLeak.className = 'v ' + (leak.leakPercent <= 1.0 ? 'good' : leak.leakPercent <= 4.0 ? 'warn' : 'bad');
            } else {
              statLeak.textContent = 'n/a';
              statLeak.className = 'v';
            }

            if (capturedRef && capturedRef.sceneId === capturedScene.id) {
              const m = computeImageMetrics(
                liveRGB,
                capturedRef.metricRGB,
                metricReadback.width,
                metricReadback.height
              );
              statFlip.textContent = m.meanFlip.toFixed(3);
              statFlip.className = 'v ' + (m.meanFlip <= 0.14 ? 'good' : m.meanFlip <= 0.26 ? 'warn' : 'bad');
              statRelMse.textContent = m.relMSE.toFixed(3);
              benchmarkNotesEl.textContent =
                `vs ${capturedRef.samples}spp Path-Traced Ref:\n` +
                `  FLIP-like: ${m.meanFlip.toFixed(4)}  |  SSIM: ${m.ssim.toFixed(4)}\n` +
                `  relMSE: ${m.relMSE.toFixed(4)} |  PSNR: ${m.psnr.toFixed(1)} dB\n` +
                `Proxy: L0=${currentHierarchy?.l0Count ?? 0}, L1=${currentHierarchy?.l1Count ?? 0}, L2=${currentHierarchy?.l2Count ?? 0} (${currentHierarchy?.buildMs.toFixed(1) ?? 0} ms)` +
                (lastLagReport ? `\n${lastLagReport}` : '');
            } else {
              const bvh = hybridEngine.bvhData;
              const bvhLine = bvh
                ? `TLAS: ${bvh.instanceCount} inst | Atlas: ${bvh.atlasTexCount} tex | Glass: ${bvh.transmissiveTriCount.toLocaleString()} tris | HDRI: ${hybridEngine.getHdriName()}\n`
                : '';
              benchmarkNotesEl.textContent =
                `Proxy: ${currentHierarchy?.sourceTriangles.toLocaleString() ?? 0} tris -> ` +
                `L0:${currentHierarchy?.l0Count ?? 0} / L1:${currentHierarchy?.l1Count ?? 0} / L2:${currentHierarchy?.l2Count ?? 0}\n` +
                `Build time: ${currentHierarchy?.buildMs.toFixed(1) ?? 0} ms | Normal-Part: ${chkNormalPartition.checked ? 'ON' : 'OFF'}\n` +
                bvhLine +
                `Keys: [1-7] Modes · [Q] Tier · [G] Splats · [S] Split · [F] FLIP-like\n` +
                `Click "Capture Reference" to unlock live FLIP-like/relMSE.` +
                (lastLagReport ? `\n${lastLagReport}` : '');
            }
          });
        }
      }
    }

    frameCount++;
  }

  requestAnimationFrame(tick);
}

boot().catch((err) => {
  console.error(err);
  if (fatalOverlay.classList.contains('hidden')) {
    showFatalError('Renderer Initialization Error', String(err?.message ?? err));
  }
});
