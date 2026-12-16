import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { QuasiRayRenderer } from '../../src/sdk/index';

const status = document.querySelector('p')!;

async function start() {
  if (!navigator.gpu) throw new Error('Open this example over HTTPS or localhost in a WebGPU browser.');
  const canvas = document.querySelector('canvas')!;
  const renderer = new THREE.WebGPURenderer({ canvas, antialias: true, trackTimestamp: true });
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(35, 1, 0.05, 60);
  camera.position.set(1.8, 1.9, 5.4);
  const controls = new OrbitControls(camera, canvas);
  controls.target.set(0, 0.56, 0);
  controls.minDistance = 2.5;
  controls.maxDistance = 9;
  controls.maxPolarAngle = Math.PI * 0.49;
  controls.enablePan = false;
  controls.enableDamping = true;
  controls.update();

  // A common light and shape make the roughness and metalness easy to compare.
  const sphere = new THREE.SphereGeometry(0.56, 64, 40);
  for (const [i, finish] of [
    { color: 0x9d3e21, roughness: 0.72 },
    { color: 0xc09865, roughness: 0.2, metalness: 1 },
    { color: 0x315852, roughness: 0.31, clearcoat: 0.8 },
  ].entries()) {
    const ball = new THREE.Mesh(sphere, new THREE.MeshPhysicalMaterial(finish));
    ball.position.set((i - 1) * 1.19, 0.56, i === 1 ? 0.45 : 0);
    scene.add(ball);
  }
  const base = new THREE.Mesh(new THREE.BoxGeometry(12, 0.2, 12),
    new THREE.MeshStandardMaterial({ color: 0xbdb6a5, roughness: 0.73 }));
  base.position.y = -0.1;
  const light = new THREE.RectAreaLight(0xffeed6, 5, 2.4, 1.6);
  light.position.set(-2.4, 3.8, 1);
  light.lookAt(0, 0, 0);
  scene.add(base, light);

  function resize() {
    const w = Math.max(1, canvas.clientWidth), h = Math.max(1, canvas.clientHeight);
    renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5, Math.sqrt(2_000_000 / (w * h))));
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  resize();
  const gi = new QuasiRayRenderer(renderer, scene, camera, { hdri: 'studio' });
  await gi.init();
  status.textContent = 'Drag to orbit · Scroll or pinch to zoom';
  window.addEventListener('resize', resize);
  renderer.setAnimationLoop(() => {
    controls.update();
    gi.render();
  });
  window.addEventListener('pagehide', event => {
    if (event.persisted) return;
    renderer.setAnimationLoop(null);
    controls.dispose();
    gi.dispose();
    scene.traverse(obj => {
      if (obj instanceof THREE.Mesh) {
        obj.geometry.dispose();
        obj.material.dispose();
      }
    });
    renderer.dispose();
  });
}

start().catch(error => {
  status.textContent = error.message;
  console.error(error);
});
