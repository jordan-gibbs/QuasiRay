import * as THREE from 'three/webgpu';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { TextureEnhancePreset } from '../experiments/textureEnhancer';
import { applyFruitFinish } from './fruitFinish';
import { applyCarvedWoodFinish } from './bowlFinish';

const gltfLoader = new GLTFLoader();
export type KitchenLoader = Pick<GLTFLoader, 'loadAsync'>;

interface ScanFinish {
  waxVariation?: number;
  carvedWood?: boolean;
  roughness?: number;
  ior?: number;
  specularIntensity?: number;
  clearcoat?: number;
  clearcoatRoughness?: number;
  sss?: { profile: 'fruit' | 'bread' | 'marble'; weight: number; thickness: number };
  photometricEnhance?: { preset: TextureEnhancePreset; strength?: number };
}

interface StillLifePropOpts extends ScanFinish {
  url: string;
  name: string;
  scale: number;
  x: number;
  yBase: number;
  z: number;
  rotX?: number;
  rotY?: number;
  rotZ?: number;
}

/**
 * Configures a loaded glTF mesh for exact WebGPU + Path Tracer parity:
 * computes MikkTSpace tangents, enables 16x anisotropic linear-mipmap filtering,
 * and optionally upgrades MeshStandardMaterial -> MeshPhysicalMaterial cleanly.
 */
export function preparePhotoscanModel(
  model: THREE.Object3D,
  opts: ScanFinish
): void {
  const needsPhysical =
    opts.roughness !== undefined ||
    opts.ior !== undefined ||
    opts.specularIntensity !== undefined ||
    (opts.clearcoat !== undefined && opts.clearcoat > 0);
  const upgradedMap = new Map<THREE.Material, THREE.Material>();

  model.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    if (!mesh.isMesh) return;

    const geo = mesh.geometry;
    if (!geo.attributes.normal) geo.computeVertexNormals();
    if (geo.index && geo.attributes.position && geo.attributes.normal && geo.attributes.uv && !geo.attributes.tangent) {
      geo.computeTangents();
    }

    mesh.castShadow = true;
    mesh.receiveShadow = true;

    const processMat = (mat: THREE.Material): THREE.Material => {
      if (!mat) return mat;
      const cached = upgradedMap.get(mat);
      if (cached) return cached;

      let out: THREE.Material = mat;
      // Some photographic GLBs ship with KHR_materials_unlit. Retain the
      // captured colour but let the same kitchen lights shade those scans.
      if (needsPhysical && (mat instanceof THREE.MeshBasicMaterial || mat instanceof THREE.MeshStandardMaterial)
          && !(mat instanceof THREE.MeshPhysicalMaterial)) {
        const src = mat;
        const pbr = src instanceof THREE.MeshStandardMaterial ? src : null;
        const phys = new THREE.MeshPhysicalMaterial({
          name: src.name,
          color: src.color.clone(),
          map: src.map,
          normalMap: pbr?.normalMap ?? null,
          normalScale: pbr?.normalScale.clone() ?? new THREE.Vector2(1, 1),
          roughnessMap: pbr?.roughnessMap ?? null,
          metalnessMap: pbr?.metalnessMap ?? null,
          aoMap: src.aoMap,
          aoMapIntensity: src.aoMapIntensity,
          roughness: opts.roughness ?? pbr?.roughness ?? 1,
          metalness: pbr?.metalness ?? 0,
          side: src.side,
          ior: opts.ior ?? 1.5,
          specularIntensity: opts.specularIntensity ?? 1.0,
          clearcoat: opts.clearcoat ?? 0.0,
          clearcoatRoughness: opts.clearcoatRoughness ?? 0.16,
        });
        src.dispose();
        out = phys;
      }

      const m = out as any;
      if (opts.waxVariation && m.isMeshStandardMaterial) applyFruitFinish(m, opts.waxVariation);
      if (opts.carvedWood && m.isMeshStandardMaterial) applyCarvedWoodFinish(m);
      if (opts.sss) {
        m.userData = { ...(m.userData ?? {}), sss: opts.sss };
      }
      for (const key of ['map', 'normalMap', 'roughnessMap', 'metalnessMap', 'aoMap']) {
        const tex: THREE.Texture | null | undefined = m[key];
        if (tex && tex.isTexture) {
          tex.anisotropy = 16;
          tex.minFilter = THREE.LinearMipmapLinearFilter;
          tex.magFilter = THREE.LinearFilter;
          tex.needsUpdate = true;
        }
      }
      if (opts.photometricEnhance) {
        m.userData = { ...(m.userData ?? {}), v25PreferredPreset: opts.photometricEnhance.preset };
      }
      m.needsUpdate = true;
      upgradedMap.set(mat, out);
      return out;
    };

    if (Array.isArray(mesh.material)) {
      mesh.material = mesh.material.map(processMat);
    } else if (mesh.material) {
      mesh.material = processMat(mesh.material);
    }
  });
}

/**
 * Measure the transformed vertices after tilting the scan. A transformed
 * box corner can be several millimeters below the lowest point of a fruit.
 */
export async function loadStillLifeProp(opts: StillLifePropOpts, loader: KitchenLoader = gltfLoader): Promise<THREE.Group> {
  const gltf = await loader.loadAsync(opts.url);
  const model = gltf.scene;
  model.name = `${opts.name}-mesh`;
  preparePhotoscanModel(model, opts);

  const tiltWrap = new THREE.Group();
  tiltWrap.name = `${opts.name}-tilt`;
  model.scale.setScalar(opts.scale);
  model.rotation.set(opts.rotX ?? 0, 0, opts.rotZ ?? 0);
  tiltWrap.add(model);
  tiltWrap.updateMatrixWorld(true);

  const box = new THREE.Box3().setFromObject(tiltWrap, true);
  const center = box.getCenter(new THREE.Vector3());
  // Only yaw is applied outside this group, so animation keeps the same contact height.
  tiltWrap.position.set(-center.x, -box.min.y, -center.z);

  const holder = new THREE.Group();
  holder.name = opts.name;
  holder.position.set(opts.x, opts.yBase, opts.z);
  holder.rotation.y = opts.rotY ?? 0;
  holder.add(tiltWrap);
  holder.updateMatrixWorld(true);
  return holder;
}

/**
 * Loads the 4K planked farmhouse wooden table (`wooden_table_02`) and aligns its flat tabletop
 * surface to exact Y = 0.0000 so every still-life prop rests directly on the wood planks.
 */
export async function loadKitchenWoodenTable(scale: number, assetRoot = '', loader: KitchenLoader = gltfLoader): Promise<THREE.Group> {
  const gltf = await loader.loadAsync(assetRoot + '/assets/still_life/wooden_table_02/wooden_table_02_4k.gltf');
  const model = gltf.scene;
  model.name = 'wooden-table-mesh';
  preparePhotoscanModel(model, {
    ior: 1.46,
    specularIntensity: 0.78, // Natural hand-rubbed satin oiled farmhouse walnut planks
  });

  model.scale.setScalar(scale);
  model.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(model);
  const center = box.getCenter(new THREE.Vector3());
  // Align flat planked tabletop top plane (box.max.y) to exact Y = 0.0000!
  model.position.set(-center.x, -box.max.y, -center.z);

  const holder = new THREE.Group();
  holder.name = 'still-life-wooden-table';
  holder.add(model);
  holder.updateMatrixWorld(true);
  return holder;
}
