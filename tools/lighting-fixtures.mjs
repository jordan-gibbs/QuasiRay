// No network or asset dependencies. Every fixture uses standard Three.js
// geometry, lights and materials, and the same SDK as a downstream app.
import * as T from 'three/webgpu';

export const cases = [
  'plaster', 'rough-metal', 'polished', 'clear-glass', 'amber-glass', 'two-lenses',
  'paint', 'ceramic', 'texture', 'alpha-cutout', 'transparent-sheet', 'skin',
  'sun', 'panel', 'one-emitter', 'three-emitters', 'eight-lights', 'dark',
  'tiny', 'large', 'instanced', 'dynamic-only', 'split-level', 'moving-glass', 'frosted-glass',
];

// Use identical dielectric inputs in the browser and Cycles comparisons.
export function applyGlassRoughness(scene, value) {
  if (value == null) return;
  const roughness = Number(value);
  if (!String(value).trim() || !(roughness >= 0 && roughness <= 1)) {
    throw new Error('Choose glass roughness from 0 to 1');
  }
  let changed = false;
  scene.traverseVisible(o => {
    if (o.isMesh && o.material.transmission > .05) {
      o.material.roughness = roughness;
      changed = true;
    }
  });
  if (!changed) throw new Error('Scene has no transmissive surfaces');
  return roughness;
}

function surface(options) {
  return new T.MeshPhysicalMaterial({ color: 0xbc3b21, roughness: .45, ...options });
}

function checker(alpha) {
  const data = new Uint8Array(16 * 16 * 4);
  for (let y = 0; y < 16; y++) for (let x = 0; x < 16; x++) {
    const odd = ((x >> 2) ^ (y >> 2)) & 1;
    data.set(odd ? [16, 71, 125, 255] : [225, 198, 105, alpha ? 0 : 255], 4 * (y * 16 + x));
  }
  const map = new T.DataTexture(data, 16, 16);
  map.colorSpace = T.SRGBColorSpace;
  map.needsUpdate = true;
  return map;
}

export function fixture(kind) {
  if (!cases.includes(kind)) throw new Error('Unknown fixture ' + kind);
  const scene = new T.Scene();
  const camera = new T.PerspectiveCamera(39, 1.5, .02, 100);
  camera.position.set(1.48, 1.9, 4.15);
  camera.lookAt(0, .65, 0);
  const model = new T.Group();
  model.userData.dynamicGI = true;
  scene.add(model);
  const solid = (geometry, material, x, y, z, parent = scene) => {
    const mesh = new T.Mesh(geometry, material);
    mesh.position.set(x, y, z);
    parent.add(mesh);
    return mesh;
  };
  const stone = surface({ color: 0xb7b4ab, roughness: .73 });
  const floor = solid(new T.BoxGeometry(12, .1, 9), stone, 0, -.05, 0);
  const wall = solid(new T.BoxGeometry(10, 5, .1), stone, 0, 2.5, -2.2);
  if (kind === 'dynamic-only') {
    floor.userData.dynamicGI = true;
    wall.userData.dynamicGI = true;
  }
  if (kind === 'split-level') {
    for (let i = 0; i < 7; i++) solid(new T.BoxGeometry(.72, .19, 2), stone, -1.48, .1 + i * .19, .1 - i * .31);
  }
  const glass = kind.includes('glass') || kind === 'two-lenses';
  const material = surface( glass ? {
    color: 0xffffff, transmission: 1, thickness: 1, roughness: kind === 'frosted-glass' ? .32 : .015, ior: 1.5,
    attenuationColor: kind === 'amber-glass' ? 0xff962a : 0xeaffff, attenuationDistance: 1.5,
  } : {
    'rough-metal': { metalness: .97, roughness: .52, color: 0xd8a96b },
    polished: { metalness: 1, roughness: .025, color: 0xc4c7cf },
    paint: { clearcoat: 1, clearcoatRoughness: .09 },
    ceramic: { roughness: .18, color: 0xf7efe4 },
    texture: { color: 0xffffff, map: checker(false) },
    plaster: { color: 0xfefcf6, roughness: .9 },
  }[kind]);
  if (kind === 'skin') material.userData.sss = { profile: 'fruit', weight: .32, thickness: .12 };
  const shape = new T.SphereGeometry(.68, 48, 32);
  const ball = solid(shape, material, 0, .68, 0, model);
  if (kind === 'two-lenses') solid(shape, material, -1.17, .36, -.35).scale.setScalar(.53);
  if (kind === 'tiny' || kind === 'large') {
    const scale = kind === 'tiny' ? .17 : 1.62;
    ball.scale.setScalar(scale);
    ball.position.y *= scale;
  }
  if (kind === 'alpha-cutout' || kind === 'transparent-sheet') {
    const card = surface(kind === 'alpha-cutout' ? { map: checker(true), alphaTest: .5, side: T.DoubleSide }
      : { color: 0x38aacc, transparent: true, depthWrite: false, opacity: .38, side: T.DoubleSide });
    solid(new T.PlaneGeometry(1.15, 1.52), card, -.48, .84, .8);
  }
  if (kind === 'instanced') {
    const pillars = new T.InstancedMesh(new T.BoxGeometry(.24, 1.4, .33), stone, 6);
    for (let i = 0; i < 6; i++) pillars.setMatrixAt(i, new T.Matrix4().makeTranslation(.66 * i - 1.65, .7, -.92));
    scene.add(pillars);
  }
  const source = kind === 'panel' ? new T.RectAreaLight(0xfff7df, 9, 2, 1.6) : new T.DirectionalLight(0xfff8e5, 2.3);
  source.position.set(-2.1, 3, .6);
  source.lookAt(0, 0, 0);
  if (kind !== 'panel') source.userData.shadowRadius = .045;
  const lights = kind === 'eight-lights' ? 7 :
    ['three-emitters', 'two-lenses', 'skin', 'dark', 'moving-glass'].includes(kind) ? 3 :
    glass || kind === 'one-emitter' ? 1 : 0;
  if (lights) source.intensity *= .19;
  scene.add(source);
  const emitters = [];
  for (let j = 0; j < lights; j++) {
    const point = new T.PointLight([0x44ccff, 0xff348c, 0xf59a45][j % 3], kind === 'dark' ? .19 : 2.8 / Math.sqrt(lights));
    Object.assign(point.userData, { visibleSphere: true, radius: .118, shadowRadius: .118 });
    emitters.push(point);
    scene.add(point);
  }
  function pose(t) {
    model.position.x = t * .74;
    model.rotation.y = -t * .42;
    source.position.x = -2.1 + t * 4;
    source.lookAt(0, 0, 0);
    emitters.forEach((light, i) => {
      const a = i * 2.4 + t * 1.84;
      light.position.set(1.22 * Math.cos(a), .72 + .62 * Math.abs(Math.sin(a + t * 2)), 1.28 * Math.sin(a));
    });
    camera.position.x = 1.48 - t * .26;
    camera.lookAt(0, .65, 0);
    camera.updateMatrixWorld();
    scene.updateMatrixWorld(true);
  }
  pose(0);
  return { scene, camera, model, source, emitters, pose, dispose() {
    const resources = new Set();
    scene.traverse(object => {
      if (!object.isMesh) return;
      resources.add(object.geometry);
      resources.add(object.material);
      if (object.material.map) resources.add(object.material.map);
      if (object.isInstancedMesh) resources.add(object);
    });
    for (const item of resources) item.dispose();
    scene.clear();
  }};
}
