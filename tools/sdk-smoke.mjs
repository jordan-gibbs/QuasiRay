// Optional integration check with native WebGPU. No browser, network assets or DOM driver.
import assert from 'node:assert/strict';
import { create, globals } from 'webgpu';
import { createCanvas, ImageData } from '@napi-rs/canvas';
import * as THREE from 'three/webgpu';
import { QuasiRayRenderer } from '../dist-sdk/index.js';

async function run() {
  Object.assign(globalThis, globals, { ImageData });
  const gpu = create([]);
  Object.defineProperty(navigator, 'gpu', { value: gpu });
  const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
  assert(adapter, 'A native WebGPU adapter is required');
  const device = await adapter.requestDevice();
  const errors = [];
  device.addEventListener('uncapturederror', event => {
    errors.push(event.error.message);
    if (errors.length <= 2) console.error(event.error.message);
  });
  const width = 320, height = 192;
  globalThis.self = { requestAnimationFrame: () => 0, cancelAnimationFrame() {} };
  globalThis.window = { location: { search: '' } };
  globalThis.document = { createElement: () => createCanvas(2, 2) };
  const canvas = { width, height, style: {}, addEventListener() {}, removeEventListener() {}, setAttribute() {} };
  const target = device.createTexture({
    size: [width, height],
    format: gpu.getPreferredCanvasFormat(),
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC | GPUTextureUsage.TEXTURE_BINDING,
  });
  const context = { canvas, configure() {}, unconfigure() {}, getCurrentTexture: () => target };
  const renderer = new THREE.WebGPURenderer({ device, canvas, context, antialias: true });
  renderer.setSize(width, height, false);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(38, width / height, 0.05, 30);
  camera.position.set(0, 1.1, 4);
  camera.lookAt(0, 0, 0);
  const ball = new THREE.Mesh(new THREE.SphereGeometry(0.74, 32, 24),
    new THREE.MeshStandardMaterial({ color: 0xc43c1b, roughness: 0.32 }));
  ball.userData.dynamicGI = true;
  const ground = new THREE.Mesh(new THREE.BoxGeometry(6, 0.1, 6),
    new THREE.MeshStandardMaterial({ color: 0xada694 }));
  ground.position.y = -0.79;
  const key = new THREE.RectAreaLight(0xfff4e0, 10, 2, 2);
  key.position.set(-1.7, 2.4, 1.5);
  key.lookAt(0, 0, 0);
  scene.add(ball, ground, key);
  const background = new THREE.Color(0x252525);
  scene.background = background;
  const gi = new QuasiRayRenderer(renderer, scene, camera, { hdri: 'studio', quality: 'balanced' });
  try {
    await gi.init();
    assert(gi.focusAtNdc(0, 0) > 0);
    const aspect = camera.aspect;
    for (let i = 0; i < 16; i++) {
      if (i === 6) {
        ball.position.x += 0.35;
        camera.position.x += 0.18;
        camera.lookAt(0, 0, 0);
        gi.setQuality('high');
      }
      gi.render();
      await device.queue.onSubmittedWorkDone();
      await new Promise(resolve => setImmediate(resolve));
    }
    // Shader preparation is asynchronous. Wait until the temporal path actually
    // takes over from the full-resolution fallback before checking the image.
    const deadline = performance.now() + 15_000;
    while (gi.getStats().resolution.renderW === width && performance.now() < deadline) {
      await new Promise(resolve => setTimeout(resolve, 40));
      gi.render();
      await device.queue.onSubmittedWorkDone();
    }
    assert.equal(camera.aspect, aspect);
    const stats = gi.getStats();
    assert(stats.triangles > 0 && stats.gaussiansL0 > 0);
    assert(stats.instanceCount > 1);
    assert.equal(stats.activeTier, 'high');
    assert.equal(stats.resolution.mode, 'tsr-quality');
    assert.equal(stats.resolution.displayW, width);
    assert.equal(stats.resolution.renderW, 240);
    assert.equal(stats.resolution.renderH, 144);
    // Copy the actual canvas output. A successful shader compile alone can still yield a black frame.
    const bytesPerRow = width * 4;
    const readback = device.createBuffer({
      size: bytesPerRow * height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture: target }, { buffer: readback, bytesPerRow }, [width, height]);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const pixels = new Uint8Array(readback.getMappedRange());
    const colors = new Set();
    for (let i = 0; i < pixels.length; i += 4) colors.add((pixels[i] << 16) | (pixels[i+1] << 8) | pixels[i+2]);
    readback.unmap();
    readback.destroy();
    assert(colors.size > 64, 'Expected a shaded image, got ' + colors.size + ' colors');
    assert.deepEqual(errors, []);
    console.log('WebGPU passed on', adapter.info.architecture, stats.resolution, colors.size, 'unique RGB colors');
  } finally {
    gi.dispose();
    renderer.dispose();
    target.destroy();
    device.destroy();
  }
  assert.equal(scene.environment, null);
  assert.equal(scene.background, background);
}

run().then(() => process.exit(0), error => {
  console.error(error);
  process.exit(1);
});
