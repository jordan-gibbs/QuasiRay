import { ShowcaseLoad } from './showcaseLoad';
import * as THREE from 'three/webgpu';
import { hybridDefaults, tierSettings } from './pipelines/hybridSettings';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

import { buildGaussianProxyFromScene } from './proxy/meshToGaussianProxy';
import { HybridGaussianPtEngine, HybridPtSettings, UpscaleMode } from './experiments/hybridGaussianPtEngine';
import { registerGpuUpscalerDevice } from './experiments/gpuTextureUpscaler';
import { classifyGpuAdapter, HardwareGovernor, TierConfig } from './experiments/hardwareGovernor';
import { createThreeEnvTextureFromHdri, parseRadianceHDR } from './experiments/hdriEnvMap';
import { LabPipelines } from './pipelines/labPipelines';

const canvas = document.getElementById('showcase-canvas') as HTMLCanvasElement;
const intro = document.getElementById('intro')!;
const loadingVeil = document.getElementById('loading-veil')!;
const qualityNote = document.getElementById('quality-note')!;
const assetRoot = import.meta.env.BASE_URL.replace(/\/$/, '');
const loading = new ShowcaseLoad();

async function showPreview(message: string) {
  loading.stop();
  qualityNote.hidden = true;
  const note = document.getElementById('preview-note')!;
  const image = new Image();
  image.id = 'still-preview';
  image.alt = canvas.getAttribute('aria-label') || '';
  const ratio = window.innerWidth / window.innerHeight;
  image.src = assetRoot + (ratio <= 0.75 ? '/assets/orbit-tall.webp' :
    ratio <= 1.2 ? '/assets/orbit-square.webp' : '/assets/orbit-full.webp');
  try {
    await image.decode();
    canvas.replaceWith(image);
    document.querySelector<HTMLElement>('.orbit-action')!.hidden = true;
    note.textContent = message;
    note.hidden = false;
    intro.hidden = false;
    loadingVeil.hidden = true;
  } catch {
    document.getElementById('loading-label')!.textContent = 'Could not load the scene';
    document.getElementById('load-progress')!.hidden = true;
    document.getElementById('load-percent')!.hidden = true;
    document.getElementById('load-time')!.textContent = '';
    const retry = document.getElementById('load-retry')!;
    retry.hidden = false;
    retry.onclick = () => window.location.reload();
  }
}

async function bootShowcase(): Promise<void> {
  if (!navigator.gpu) {
    return showPreview('Still preview. Enable WebGPU to orbit.');
  }

  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) {
    return showPreview('Still preview. WebGPU is unavailable on this device.');
  }

  const adapterInfo: any = (adapter as any)?.info ?? (await (adapter as any)?.requestAdapterInfo?.());
  const adapterLabel = String(
    adapterInfo?.description || adapterInfo?.device || adapterInfo?.architecture || adapterInfo?.vendor || 'WebGPU GPU'
  );
  const hwClass = classifyGpuAdapter(adapterLabel, adapter.limits, Boolean((adapter as any).isFallbackAdapter));
  const governor = new HardwareGovernor(hwClass.initialTier);

  const renderer = new THREE.WebGPURenderer({
    canvas,
    antialias: true,
    trackTimestamp: true,
    powerPreference: 'high-performance',
  });
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.0;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.shadowMap.enabled = true;
  // Decoding and shader compilation can run during the same transfer.
  const kitchen = loading.kitchen(assetRoot);
  // Observe early network errors while the renderer initializes.
  void kitchen.catch(() => {});
  await renderer.init();

  const device: GPUDevice = (renderer.backend as any).device;
  device.addEventListener('uncapturederror', (ev: Event) => {
    const gpuErr = (ev as any).error;
    console.error('[Showcase WebGPU Error]', gpuErr?.message ?? gpuErr);
  });
  const camera = new THREE.PerspectiveCamera(34, window.innerWidth / Math.max(1, window.innerHeight), 0.05, 60);

  const hybridEngine = new HybridGaussianPtEngine(device);
  registerGpuUpscalerDevice(device);
  hybridEngine.profiler.calibrateForAdapter(adapterLabel);
  // Keep the original scan textures throughout the orbit, including on pause.
  const pipelines = new LabPipelines(renderer, { enableNeuralTextures: false });

  const urlQ = new URLSearchParams(window.location.search);
  const rawUp = (urlQ.get('upscale') || 'tsr-quality').toLowerCase();
  const showcaseUpscaleMode: UpscaleMode =
    rawUp === 'dlaa' || rawUp === 'native' ? 'dlaa' :
    rawUp === 'tsr-b' || rawUp === 'tsr-balanced' ? 'tsr-balanced' :
    rawUp === 'tsr-p' || rawUp === 'tsr-perf' ? 'tsr-perf' :
    rawUp === 'legacy' || rawUp === 'legacy-taa' ? 'legacy-taa' :
    rawUp === 'off' ? 'off' : 'tsr-quality';

  const hybridSettings: HybridPtSettings = {
    ...hybridDefaults(governor.getConfig(), true),
    lensRadius: 0,
    afLensScale: 1,
    afSnapImmediate: true,
    upscaleMode: showcaseUpscaleMode,
  };
  pipelines.setToneMapper('preview');
  pipelines.setMicroDetailStrength(0);

  function showQualityNote({ tier }: TierConfig): void {
    qualityNote.hidden = tier !== 'balanced' && tier !== 'eco';
  }

  function applyTier(cfg: TierConfig, doResize = false): void {
    showQualityNote(cfg);
    Object.assign(hybridSettings, tierSettings(cfg, true));
    if (doResize) resize(true);
    else hybridEngine.resetHistory();
  }

  let lastW = 0;
  let lastH = 0;
  let lastDpr = 0;
  function resize(force = false): void {
    const w = Math.max(2, Math.floor(window.innerWidth));
    const h = Math.max(2, Math.floor(window.innerHeight));
    const tierCfg = governor.getConfig();
    const rawDpr = Math.min(window.devicePixelRatio || 1, tierCfg.dprCap);
    const dpr =
      w * h * rawDpr * rawDpr > tierCfg.maxPixels
        ? Math.max(1.0, Math.sqrt(tierCfg.maxPixels / Math.max(1, w * h)))
        : rawDpr;
    if (!force && w === lastW && h === lastH && Math.abs(dpr - lastDpr) < 0.01) return;
    lastW = w;
    lastH = h;
    lastDpr = dpr;
    renderer.setPixelRatio(dpr);
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    const drawSize = renderer.getDrawingBufferSize(new THREE.Vector2());
    pipelines.setSize(drawSize.width, drawSize.height);
    hybridEngine.prepareUpscaler(drawSize.width, drawSize.height, showcaseUpscaleMode);
    hybridEngine.resetHistory();
  }
  resize(true);

  const [{ scene: sceneHandle, lighting: hdriBuf }] = await Promise.all([
    kitchen,
    hybridEngine.ready.then(() => loading.gpuReady()),
  ]);
  loading.preparingFrame();
  const hdri = parseRadianceHDR(hdriBuf, 'Studio Country Hall', Math.PI / 2);
  hybridEngine.setHdriEnv(hdri);
  sceneHandle.scene.environment = createThreeEnvTextureFromHdri(hdri);
  sceneHandle.scene.background = sceneHandle.scene.environment;

  // Orbit moves only the camera. Keep the scene and lighting resident.
  const hierarchy = buildGaussianProxyFromScene(sceneHandle.scene, 4096, true);
  hybridEngine.uploadSceneAndProxy(sceneHandle.scene, hierarchy, undefined, hwClass.maxSafeTriangles);
  governor.notifySceneLoaded();

  const skyColor = new THREE.Color(0x040508);
  const preset = sceneHandle.cameraPresets[0];
  camera.fov = preset.fov ?? 34;
  camera.updateProjectionMatrix();
  hybridSettings.lensRadius = preset.lens?.radius ?? 0;

  const controls = new OrbitControls(camera, canvas);
  // OrbitControls maps Shift + primary drag to a screen-space pan.
  controls.enablePan = true;
  controls.screenSpacePanning = true;
  controls.enableDamping = true;
  controls.dampingFactor = 0.30;
  controls.rotateSpeed = 0.72;
  controls.zoomSpeed = 0.85;
  controls.minDistance = 0.43;
  controls.minPolarAngle = 0.02;
  controls.maxPolarAngle = Math.PI * 0.48;
  controls.target.set(...preset.target);

  // The opening composition is also the orbit composition. Only a change
  // in aspect ratio may move the framing, never a change to the title.
  // The hybrid pipeline uses view offsets itself for subpixel sampling.
  const openingOffset = new THREE.Vector3(...preset.position).sub(controls.target);
  const initialPosition = new THREE.Vector3();
  const planeHeight = 2 * Math.tan(THREE.MathUtils.degToRad(camera.fov * 0.5));
  let aspect = 0;
  let fit = 1;
  let framingLift = 0;
  let introVisible = true;

  function composeView() {
    const previousFit = fit;
    aspect = lastW / lastH;
    const stacked = aspect <= 6 / 5;
    fit = stacked ? Math.max(1.24, 1.04 / aspect) : Math.max(0.94, 1.6 / aspect);
    if (fit !== previousFit) {
      // Preserve any rotation and relative zoom across viewport changes.
      camera.position.sub(controls.target).multiplyScalar(fit / previousFit).add(controls.target);
    }
    controls.maxDistance = 2 * Math.sqrt(fit);
    // Adjust only the responsive framing, preserving any vertical pan.
    const nextLift = stacked ? 0.115 * planeHeight * openingOffset.length() * fit : 0;
    camera.position.y += nextLift - framingLift;
    controls.target.y += nextLift - framingLift;
    framingLift = nextLift;
    camera.aspect = aspect;
    camera.filmOffset = stacked ? 0 : -0.178 * planeHeight * aspect * camera.getFilmWidth();
    camera.updateProjectionMatrix();
    if (introVisible) initialPosition.copy(camera.position);
  }

  function resetView() {
    // Flush residual drag momentum before restoring the initial pose.
    controls.enableDamping = false;
    controls.update();
    controls.enableDamping = true;
    controls.target.set(...preset.target);
    framingLift = 0;
    camera.position.copy(controls.target).addScaledVector(openingOffset, fit);
    introVisible = true;
    intro.hidden = false;
    composeView();
    controls.update();
    hybridSettings.afSnapImmediate = true;
  }
  resetView();

  canvas.addEventListener('dblclick', resetView);
  canvas.addEventListener('keydown', e => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    switch (e.key) {
      case 'Home': resetView(); break;
      case 'ArrowLeft': controls.rotateLeft(0.12); break;
      case 'ArrowRight': controls.rotateLeft(-0.12); break;
      case 'ArrowUp': controls.rotateUp(0.09); break;
      case 'ArrowDown': controls.rotateUp(-0.09); break;
      case '+': case '=': controls.dollyIn(0.9); break;
      case '-': controls.dollyOut(0.9); break;
      default: return;
    }
    e.preventDefault();
  });

  let lastTime = performance.now();
  // Warm up exposure and the temporal buffers behind the opaque white veil.
  // The fence is one-shot and never blocks an interactive frame.
  let warmupFrames = 5;
  function reveal() {
    showQualityNote(governor.getConfig());
    loading.complete();
    canvas.inert = false;
    loadingVeil.hidden = true;
    lastTime = performance.now();
  }
  function animate(now: number) {
    const dtMs = Math.min(50, Math.max(0.5, now - lastTime));
    lastTime = now;
    resize();
    if (aspect !== lastW / lastH) composeView();
    controls.update();
    // A click alone leaves the title in place. Drag, zoom and keyboard
    // movement all take effect immediately, including over the text.
    if (introVisible && camera.position.distanceToSquared(initialPosition) > 1e-10) {
      introVisible = false;
      intro.hidden = true;
    }
    hybridSettings.dofFocusDist = controls.getDistance();
    pipelines.setViewParams('live', 0.5, 1.0, 1.0);
    pipelines.renderHybridGaussianPt(sceneHandle, camera, hybridEngine, hybridSettings, skyColor, 0, null);
    hybridSettings.afSnapImmediate = false;
    const govRes = governor.tick(
      dtMs, hybridEngine.profiler.getTotalMs(), hybridEngine.profiler.supported,
      hybridEngine.isCameraMoving(), true
    );
    if (govRes.tierChanged) applyTier(govRes.config, govRes.dprChanged);
    if (warmupFrames > 0 && --warmupFrames === 0) {
      void device.queue.onSubmittedWorkDone().then(reveal, () => showPreview('Still preview. Reload to retry.'));
    }
    requestAnimationFrame(animate);
  }
  requestAnimationFrame(animate);
}

bootShowcase().catch(err => {
  console.error('[QuasiRay]', err);
  void showPreview('Still preview. Reload to try the interactive scene again.');
});
