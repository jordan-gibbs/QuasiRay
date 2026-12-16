import * as THREE from 'three/webgpu';
import { MeshBVH } from 'three-mesh-bvh';
import { loadKitchenWoodenTable, loadStillLifeProp, type KitchenLoader } from './kitchenProps';
import type { LabSceneHandle } from './sceneTypes';

// Raycast the lower vertices against the curved board, before positioning the
// group. Build this temporary tree once for the three fruits.
function seatOnBoard(board: THREE.Group, food: THREE.Group[]) {
  const mesh = board.getObjectByProperty('isMesh', true) as THREE.Mesh;
  const surface = mesh.geometry.clone().applyMatrix4(mesh.matrixWorld);
  const tree = new MeshBVH(surface);
  const top = tree.getBoundingBox(new THREE.Box3()).max.y;
  const ray = new THREE.Ray(new THREE.Vector3(), new THREE.Vector3(0, -1, 0));
  const point = new THREE.Vector3();
  for (const item of food) {
    let height = -Infinity;
    item.traverse(obj => {
      if (!(obj instanceof THREE.Mesh)) return;
      const positions = obj.geometry.getAttribute('position');
      for (let i = 0; i < positions.count; ++i) {
        point.fromBufferAttribute(positions, i).applyMatrix4(obj.matrixWorld);
        if (top - point.y <= height) continue;
        ray.origin.set(point.x, top + 0.01, point.z);
        const hit = tree.raycastFirst(ray, THREE.DoubleSide);
        if (hit) height = Math.max(height, hit.point.y - point.y);
      }
    });
    if (!Number.isFinite(height)) throw new Error(`Missing support for ${item.name}`);
    item.position.y += height;
  }
  surface.dispose();
}

export async function loadKitchenOrbitScene(assetRoot = '', loader?: KitchenLoader): Promise<LabSceneHandle> {
  const scene = new THREE.Scene();
  scene.backgroundBlurriness = 0.022;
  // Board-local positions account for the 0.25 rad turn relative to the opening view.
  const [table, board, apple, lime, pomegranate] = await Promise.all([
    loadKitchenWoodenTable(2.26, assetRoot, loader),
    loadStillLifeProp({
      url: assetRoot + '/assets/still_life/wooden_cutting_board/wooden_cutting_board_4k.gltf',
      name: 'cutting-board', scale: 1.325, x: 0, yBase: 0, z: 0.016,
      ior: 1.45, specularIntensity: 0.69,
    }, loader),
    loadStillLifeProp({
      url: assetRoot + '/assets/still_life/food_apple_01/food_apple_01_4k.gltf',
      name: 'apple', scale: 1.75, x: 0.1043, yBase: 0, z: 0.1071,
      rotX: -0.00997, rotY: 0.59 + Math.PI / 2, rotZ: 0.00356, waxVariation: 0.98,
      ior: 1.45, specularIntensity: 0.90, clearcoat: 0.03, clearcoatRoughness: 0.29,
      sss: { profile: 'fruit', weight: 0.38, thickness: 0.14 },
    }, loader),
    loadStillLifeProp({
      url: assetRoot + '/assets/still_life/food_lime_01/food_lime_01_4k.gltf',
      name: 'lime', scale: 1.75, x: -0.027, yBase: 0, z: 0.022,
      rotX: -0.15, rotY: -0.63, rotZ: 1.58, waxVariation: 0.20,
      ior: 1.44, specularIntensity: 0.9,
      sss: { profile: 'fruit', weight: 0.34, thickness: 0.16 },
    }, loader),
    loadStillLifeProp({
      url: assetRoot + '/assets/still_life/food_pomegranate_01/food_pomegranate_01_4k.gltf',
      name: 'pomegranate', scale: 1.61, x: 0.092, yBase: 0, z: -0.084,
      rotX: 0.12, rotY: -0.485, rotZ: -0.16, waxVariation: 0.72,
      ior: 1.44, specularIntensity: 0.77,
      sss: { profile: 'fruit', weight: 0.28, thickness: 0.18 },
    }, loader),
  ]);
  const food = [apple, lime, pomegranate];
  seatOnBoard(board, food);
  const breakfast = new THREE.Group();
  breakfast.name = 'breakfast';
  breakfast.add(board, ...food);
  breakfast.rotation.y = -0.25;
  scene.add(table, breakfast);

  const key = new THREE.RectAreaLight(0xfff8f0, 8.5, 0.73, 1.56);
  key.name = 'kitchen-window';
  key.position.set(0.9506, 0.28629, -0.12).normalize().multiplyScalar(2.8);
  key.lookAt(0, 0, 0);
  scene.add(key);
  scene.updateMatrixWorld(true);

  return {
    id: 'kitchen-orbit',
    name: 'Kitchen still life',
    scene,
    cameraPresets: [{
      name: 'On the board', position: [-0.429, 0.352, 0.504], target: [0.043, 0.146, 0.045],
      fov: 31.6, lens: { radius: 0.0023, focusOffset: 0 },
    }],
    previewExposureEV: 0.34,
    trackEnvironmentReflections: true,
    lights: [{
      kind: 'rect', light: key, basePosition: key.position.clone(), baseColor: key.color.clone(),
      baseIntensity: key.intensity, radius: Math.sqrt(key.width * key.height / Math.PI),
    }],
    bounds: new THREE.Box3().setFromObject(scene),
    stepLightBoosted: false,
    update: () => ({ lightMoved: false, geometryMoved: false }),
    triggerLightStep() {},
    dispose() {
      scene.traverse(obj => {
        if (!(obj instanceof THREE.Mesh)) return;
        obj.geometry.dispose();
        for (const mat of Array.isArray(obj.material) ? obj.material : [obj.material]) {
          for (const tex of Object.values(mat)) if (tex instanceof THREE.Texture) tex.dispose();
          mat.dispose();
        }
      });
      scene.environment?.dispose();
    },
  };
}
