import './showcase.css';
import * as THREE from 'three/webgpu';
import { hybridDefaults, tierSettings } from './pipelines/hybridSettings';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

import { loadKitchenOrbitScene } from './scenes/kitchenOrbitScene';
import { buildGaussianProxyFromScene } from './proxy/meshToGaussianProxy';
import { HybridGaussianPtEngine, HybridPtSettings, UpscaleMode } from './experiments/hybridGaussianPtEngine';
import { registerGpuUpscalerDevice } from './experiments/gpuTextureUpscaler';
import { classifyGpuAdapter, HardwareGovernor, TierConfig } from './experiments/hardwareGovernor';
import { createThreeEnvTextureFromHdri, parseRadianceHDR } from './experiments/hdriEnvMap';
import { LabPipelines } from './pipelines/labPipelines';

const canvas = document.getElementById('showcase-canvas') as HTMLCanvasElement;
const intro = document.getElementById('intro')!;
const loadingVeil = document.getElementById('loading-veil') as HTMLPictureElement;
const loadingLabel = document.getElementById('loading-label') as HTMLSpanElement;

async function bootShowcase(): Promise<void> {
  if (!navigator.gpu) {
    loadingLabel.textContent = 'Still preview. Enable WebGPU to orbit.';
    return;
  }

  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) {
    loadingLabel.textContent = "Still preview. WebGPU is unavailable on this device.";
    return;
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

  function applyTier(cfg: TierConfig, doResize = false): void {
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

  const assetRoot = import.meta.env.BASE_URL.replace(/\/$/, '');
  const [sceneHandle, hdriBuf] = await Promise.all([
    loadKitchenOrbitScene(assetRoot),
    fetch(assetRoot + '/assets/studio_country_hall_4k.hdr').then(r => {
      if (!r.ok) throw new Error(`Kitchen HDRI failed to load (${r.status})`);
      return r.arrayBuffer();
    }),
    hybridEngine.ready,
  ]);
  loadingLabel.textContent = 'Lighting the kitchen…';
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
  controls.enablePan = false;
  controls.enableDamping = true;
  controls.dampingFactor = 0.30;
  controls.rotateSpeed = 0.72;
  controls.zoomSpeed = 0.85;
  controls.minDistance = 0.43;
  controls.minPolarAngle = 0.02;
  controls.maxPolarAngle = Math.PI * 0.48;
  controls.target.set(...preset.target);

  // Shift the lens for the title, keeping the orbit pivot on the fruit.
  // The hybrid pipeline uses view offsets itself for subpixel sampling.
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  const openingOffset = new THREE.Vector3(...preset.position).sub(controls.target);
  const initialPosition = new THREE.Vector3();
  const planeHeight = 2 * Math.tan(THREE.MathUtils.degToRad(camera.fov * 0.5));
  let aspect = 0;
  let fit = 1;
  let introVisible = true;
  let introMix = 1;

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
    const shift = THREE.MathUtils.smoothstep(introMix, 0, 1) * planeHeight;
    const height = preset.target[1] + (stacked ? 0.115 * shift * openingOffset.length() * fit : 0);
    camera.position.y += height - controls.target.y;
    controls.target.y = height;
    camera.aspect = aspect;
    camera.filmOffset = stacked ? 0 : -0.178 * shift * aspect * camera.getFilmWidth();
    camera.updateProjectionMatrix();
    if (introVisible) initialPosition.copy(camera.position);
  }

  function resetView() {
    // Flush residual drag momentum before restoring the initial pose.
    controls.enableDamping = false;
    controls.update();
    controls.enableDamping = true;
    controls.target.set(...preset.target);
    camera.position.copy(controls.target).addScaledVector(openingOffset, fit);
    introVisible = true;
    introMix = 1;
    intro.classList.remove('hidden');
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
  let firstFrameDone = false;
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
      intro.classList.add('hidden');
    }
    if (!introVisible && introMix > 0) {
      introMix = reducedMotion.matches ? 0 : Math.max(0, introMix - dtMs / 380);
      composeView();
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
    if (!firstFrameDone) {
      firstFrameDone = true;
      loadingVeil.classList.add('done');
    }
    requestAnimationFrame(animate);
  }
  requestAnimationFrame(animate);
}

bootShowcase().catch(err => {
  console.error('[QuasiRay]', err);
  loadingLabel.textContent = 'Still preview. Reload to try the interactive scene again.';
});
