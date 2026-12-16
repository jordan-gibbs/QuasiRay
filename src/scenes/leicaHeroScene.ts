import * as THREE from 'three/webgpu';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { LabSceneHandle, SceneLightDescriptor } from './sceneTypes';

const gltfLoader = new GLTFLoader();

/**
 * Seamless curved photography studio cyclorama sweep tailored for tight hero product macros:
 * flat studio table floor curving gently into a seamless vertical neutral-white paper backdrop.
 */
function createHeroCycloramaGeometry(): THREE.BufferGeometry {
  const width = 14.0;
  const halfW = width * 0.5;
  const zFront = 3.8;
  const zCoveStart = -0.95;
  const radius = 1.85;
  const yTop = 4.6;
  const coveSegs = 28;
  const segX = 12;

  const profile: [number, number][] = [];
  const floorSegs = 8;
  for (let i = 0; i < floorSegs; i++) {
    const t = i / floorSegs;
    profile.push([0.0, zFront + (zCoveStart - zFront) * t]);
  }
  const cy = radius;
  const cz = zCoveStart;
  for (let i = 0; i <= coveSegs; i++) {
    const a = (i / coveSegs) * (Math.PI * 0.5);
    const y = cy - Math.cos(a) * radius;
    const z = cz - Math.sin(a) * radius;
    profile.push([y, z]);
  }
  const wallSegs = 6;
  const zBack = zCoveStart - radius;
  for (let i = 1; i <= wallSegs; i++) {
    const t = i / wallSegs;
    profile.push([radius + (yTop - radius) * t, zBack]);
  }

  const rows = profile.length;
  const cols = segX + 1;
  const positions = new Float32Array(rows * cols * 3);
  const uvs = new Float32Array(rows * cols * 2);
  const indices: number[] = [];

  for (let r = 0; r < rows; r++) {
    const [y, z] = profile[r];
    const v = r / (rows - 1);
    for (let c = 0; c < cols; c++) {
      const u = c / segX;
      const x = -halfW + u * width;
      const vi = r * cols + c;
      positions[vi * 3 + 0] = x;
      positions[vi * 3 + 1] = y;
      positions[vi * 3 + 2] = z;
      uvs[vi * 2 + 0] = u;
      uvs[vi * 2 + 1] = v;
    }
  }

  for (let r = 0; r < rows - 1; r++) {
    for (let c = 0; c < cols - 1; c++) {
      const a = r * cols + c;
      const b = (r + 1) * cols + c;
      const d = r * cols + (c + 1);
      const e = (r + 1) * cols + (c + 1);
      indices.push(a, d, b);
      indices.push(d, e, b);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

// The scan packs the closed optical elements and open viewfinder windows
// into one primitive. Weld only for topology analysis so seams keep their UVs.
function splitLensWindows(mesh: THREE.Mesh, glass: THREE.MeshPhysicalMaterial): void {
  const geometry = mesh.geometry;
  const index = geometry.index;
  const position = geometry.getAttribute('position');
  if (!index || !position) return;
  const welded = new Map<string, number>();
  const ids = new Uint32Array(position.count);
  const parent = new Uint32Array(position.count);
  for (let i = 0; i < position.count; i++) {
    const key = [position.getX(i), position.getY(i), position.getZ(i)].map(v => Math.round(v * 1e7)).join(',');
    const id = welded.get(key) ?? i;
    welded.set(key, id);
    ids[i] = id;
    parent[i] = i;
  }
  function root(i: number): number {
    while (parent[i] !== i) {
      parent[i] = parent[parent[i]];
      i = parent[i];
    }
    return i;
  }

  const edges = new Map<number, number>();
  for (let i = 0; i < index.count; i += 3) {
    for (let j = 0; j < 3; j++) {
      const a = ids[index.getX(i + j)];
      const b = ids[index.getX(i + (j + 1) % 3)];
      parent[root(a)] = root(b);
      const edge = Math.min(a, b) * position.count + Math.max(a, b);
      edges.set(edge, (edges.get(edge) ?? 0) + 1);
    }
  }
  const open = new Set<number>();
  for (const [edge, count] of edges) {
    if (count === 1) open.add(root(edge % position.count));
  }
  const solids: number[] = [];
  const sheets: number[] = [];
  for (let i = 0; i < index.count; i += 3) {
    const group = open.has(root(ids[index.getX(i)])) ? sheets : solids;
    group.push(index.getX(i), index.getX(i + 1), index.getX(i + 2));
  }
  if (sheets.length === 0 || solids.length === 0) return;

  const windowGlass = glass.clone();
  windowGlass.name = glass.name + '_windows';
  windowGlass.thickness = 0;
  windowGlass.attenuationDistance = Infinity;
  geometry.setIndex(solids.concat(sheets));
  geometry.clearGroups();
  geometry.addGroup(0, solids.length, 0);
  geometry.addGroup(solids.length, sheets.length, 1);
  mesh.material = [glass, windowGlass];
}

function enhanceCameraMaterial(mat: THREE.Material): THREE.Material {
  const m = mat as any;
  const matName = String(m.name || '').toLowerCase();

  for (const key of ['map', 'normalMap', 'roughnessMap', 'metalnessMap', 'aoMap', 'emissiveMap']) {
    const tex: THREE.Texture | null | undefined = m[key];
    if (tex && tex.isTexture) {
      tex.anisotropy = 16;
      tex.minFilter = THREE.LinearMipmapLinearFilter;
      tex.magFilter = THREE.LinearFilter;
      tex.needsUpdate = true;
    }
  }

  // Optical glass lens & viewfinder prism elements (KHR_materials_transmission -> MeshPhysicalMaterial)
  if (matName.includes('lens') && !matName.includes('body') && (m.transmission > 0.1 || m.isMeshPhysicalMaterial)) {
    m.transmission = 1.0;
    m.ior = 1.52;
    m.roughness = 0.02;
    m.metalness = 0.0;
    m.thickness = 0.04;
    // Only the solid objective uses the polished lens path. The separate
    // thin viewfinder panes keep the regular window material.
    m.userData.opticalGlass = true;
    if (m.color) m.color.setRGB(0.92, 0.95, 0.98);
    m.needsUpdate = true;
    return mat;
  }

  // Pure glTF 2.0 compliance: do NOT guess aoMap from metallicRoughness textures (Camera_01_body_arm R channel is
  // a metalness mask = 0.006 on leatherette, NOT ambient occlusion!). Three.js GLTFLoader wires true occlusionTextures automatically.
  if (matName.includes('strap')) {
    m.userData.microDetail = { strength: 0.45, scale: 26.0 };
  } else if (matName.includes('lens_body')) {
    m.userData.microDetail = { strength: 0.35, scale: 32.0 };
    m.userData.anisotropy = 0.30;
  } else {
    // Main camera body: crisp 4K pebbled vulcanite rubberization + worn brassing enamel top plate (isotropic like Cycles!)
    m.userData.microDetail = { strength: 0.25, scale: 28.0 };
  }

  m.needsUpdate = true;
  return mat;
}

/**
 * Scene 8: Single Ultra-High-Resolution Complex Hero Object — Vintage Brassing Leica M2 Rangefinder
 * (`Camera_01`: 3 separate 4K PBR texture sets = 12K effective texel density, ~54k triangles,
 * pebbled leatherette, chipped brassing enamel, engraved dials, hand-stitched leather strap & optical glass lens!).
 */
export async function loadLeicaHeroScene(): Promise<LabSceneHandle> {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xeaecef);

  // 1. Clean warm-neutral seamless photographer's cyclorama paper
  const sweepMat = new THREE.MeshStandardMaterial({
    color: 0xededeb,
    roughness: 0.92,
    metalness: 0.0,
    side: THREE.DoubleSide,
  });
  const sweepMesh = new THREE.Mesh(createHeroCycloramaGeometry(), sweepMat);
  sweepMesh.name = 'leica-studio-cyclorama';
  sweepMesh.receiveShadow = true;
  sweepMesh.castShadow = false;
  scene.add(sweepMesh);

  // 2. Load 3x4K Leica M2 Rangefinder (`Camera_01_4k.gltf`)
  const gltf = await gltfLoader.loadAsync('/assets/photoscans/Camera_01/Camera_01_4k.gltf');
  const model = gltf.scene;
  model.name = 'leica-m2-mesh';

  const enhancedMap = new Map<THREE.Material, THREE.Material>();
  model.traverse((obj) => {
    if ((obj as THREE.Mesh).isMesh) {
      const mesh = obj as THREE.Mesh;
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      const g = mesh.geometry;
      if (g && g.index && g.attributes.position && g.attributes.normal && g.attributes.uv && !g.attributes.tangent) {
        g.computeTangents();
      }
      if (Array.isArray(mesh.material)) {
        mesh.material = mesh.material.map((mt) => {
          if (!mt) return mt;
          let up = enhancedMap.get(mt);
          if (!up) {
            up = enhanceCameraMaterial(mt);
            enhancedMap.set(mt, up);
          }
          return up;
        });
      } else if (mesh.material) {
        let up = enhancedMap.get(mesh.material);
        if (!up) {
          up = enhanceCameraMaterial(mesh.material);
          enhancedMap.set(mesh.material, up);
        }
        mesh.material = up;
        if (up instanceof THREE.MeshPhysicalMaterial && up.transmission > 0.05) {
          splitLensWindows(mesh, up);
        }
      }
    }
  });

  // Scale 5.2x into studio-meter space (~1.11m x 0.39m x 1.37m) so BVH bias, surfels & micro-detail work at peak precision!
  model.scale.setScalar(5.2);
  model.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(model);
  const center = box.getCenter(new THREE.Vector3());
  model.position.set(-center.x, -box.min.y + 0.0005, -center.z);

  const heroGroup = new THREE.Group();
  heroGroup.name = 'leica-m2-hero';
  heroGroup.position.set(0.0, 0.0, 0.06);
  heroGroup.rotation.y = -0.34;
  heroGroup.add(model);
  heroGroup.updateMatrixWorld(true);
  scene.add(heroGroup);

  // 3. Soft Overhead-Front-Left Commercial Key Softbox (aligned with studio_small_08_1k.hdr)
  const keyLight = new THREE.DirectionalLight(0xfffaf2, 1.25);
  keyLight.name = 'leica-key-softbox';
  keyLight.position.set(-4.2, 6.8, 5.4);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(2048, 2048);
  keyLight.shadow.camera.left = -2.2;
  keyLight.shadow.camera.right = 2.2;
  keyLight.shadow.camera.top = 2.2;
  keyLight.shadow.camera.bottom = -1.6;
  keyLight.shadow.camera.near = 2.0;
  keyLight.shadow.camera.far = 20.0;
  keyLight.shadow.bias = -0.0004;
  keyLight.shadow.normalBias = 0.01;
  scene.add(keyLight);

  const lights: SceneLightDescriptor[] = [
    {
      kind: 'directional',
      light: keyLight,
      basePosition: keyLight.position.clone(),
      baseIntensity: keyLight.intensity,
      baseColor: keyLight.color.clone(),
      radius: 1.15,
    },
  ];

  scene.updateMatrixWorld(true);
  const bounds = new THREE.Box3(
    new THREE.Vector3(-4.5, -0.2, -3.0),
    new THREE.Vector3(4.5, 4.6, 3.8)
  );

  const handle: LabSceneHandle = {
    id: 'leica-hero',
    name: 'Leica M2 Rangefinder Hero',
    scene,
    cameraPresets: [
      {
        name: 'Leica Hero',
        position: [0.58, 0.56, 1.62],
        target: [-0.04, 0.16, 0.06],
        fov: 38,
      },
      {
        name: 'Lens & Brassing',
        position: [0.34, 0.31, 0.68],
        target: [0.06, 0.21, -0.14],
        fov: 34,
      },
      {
        name: 'Top Dials & Strap',
        position: [-0.52, 0.72, 1.02],
        target: [-0.02, 0.16, 0.02],
        fov: 36,
      },
    ],
    lights,
    dynamicBlocker: heroGroup,
    stepLightBoosted: false,
    bounds,
    update(timeSec, animateLight, animateBlocker) {
      let lightMoved = false;
      let geometryMoved = false;

      if (animateLight) {
        const a = timeSec * 0.65;
        keyLight.position.set(Math.cos(a) * 5.8, 6.2 + Math.sin(a * 0.7) * 1.2, Math.sin(a) * 5.8);
        keyLight.updateMatrixWorld(true);
        lightMoved = true;
      }

      if (animateBlocker) {
        heroGroup.rotation.y = -0.34 + timeSec * 0.5;
        heroGroup.updateMatrixWorld(true);
        geometryMoved = true;
      }

      return { lightMoved, geometryMoved };
    },
    triggerLightStep() {
      handle.stepLightBoosted = !handle.stepLightBoosted;
      if (handle.stepLightBoosted) {
        keyLight.position.set(5.6, 3.8, 3.8);
        keyLight.color.setHex(0xffbe7a);
        keyLight.intensity = 4.2;
      } else {
        keyLight.position.copy(lights[0].basePosition);
        keyLight.color.copy(lights[0].baseColor);
        keyLight.intensity = lights[0].baseIntensity;
      }
      keyLight.updateMatrixWorld(true);
    },
    dispose() {
      const disposedGeos = new Set<THREE.BufferGeometry>();
      const disposedMats = new Set<THREE.Material>();
      const disposedTex = new Set<THREE.Texture>();

      scene.traverse((obj) => {
        if ((obj as THREE.Mesh).isMesh) {
          const m = obj as THREE.Mesh;
          if (m.geometry && !disposedGeos.has(m.geometry)) {
            disposedGeos.add(m.geometry);
            m.geometry.dispose();
          }
          const mats = Array.isArray(m.material) ? m.material : [m.material];
          for (const mt of mats) {
            if (mt && !disposedMats.has(mt)) {
              disposedMats.add(mt);
              const anyM = mt as any;
              for (const k of ['map', 'normalMap', 'roughnessMap', 'metalnessMap', 'aoMap', 'emissiveMap']) {
                const t = anyM[k];
                if (t && t.isTexture && !disposedTex.has(t)) {
                  disposedTex.add(t);
                  t.dispose();
                }
              }
              mt.dispose();
            }
          }
        }
      });
    },
  };

  return handle;
}
