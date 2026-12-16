import * as THREE from 'three/webgpu';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { LabSceneHandle, SceneLightDescriptor } from './sceneTypes';
import { TextureEnhancePreset } from '../experiments/textureEnhancer';
import { degradeSceneForLowPolyStressTest, enhanceSceneAutoSuperResFast } from '../experiments/gpuTextureUpscaler';

const gltfLoader = new GLTFLoader();

interface PhotoscanProfile {
  microDetail?: { strength: number; scale: number };
  sss?: { profile: 'fruit' | 'bread' | 'marble'; weight: number; thickness: number };
  anisotropy?: number;
  clearcoat?: number;
  clearcoatRoughness?: number;
  /** Optional linear roughness remap [minR, maxR] on roughnessMap.g (shared identically by Live & Path Tracer!) */
  roughnessRemap?: [number, number];
  /** Set true when the asset's roughness texture is grayscale roughness rather than a packed R=AO ARM map */
  disableArmAo?: boolean;
  /** V23 On-load UV-space Photometric Texture Super-Resolution & Normal-From-Albedo Fusion */
  photometricEnhance?: { preset: TextureEnhancePreset; strength?: number };
}

/**
 * Remaps the G (roughness) channel of a loaded glTF roughnessMap onto [minR, maxR] while preserving
 * all relative micro-variation & R/B channels (AO / metalness). Works identically in Live V10 and Path Tracer!
 */
function remapRoughnessMap(srcTex: THREE.Texture, minR: number, maxR: number): THREE.CanvasTexture | null {
  const img: any = srcTex.image;
  if (!img) return null;
  const w = Math.min(img.naturalWidth || img.width || 0, 2048);
  const h = Math.min(img.naturalHeight || img.height || 0, 2048);
  if (w <= 0 || h <= 0) return null;

  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;
  ctx.drawImage(img, 0, 0, w, h);
  const id = ctx.getImageData(0, 0, w, h);
  const d = id.data;
  const span = maxR - minR;
  for (let i = 0; i < d.length; i += 4) {
    const g = d[i + 1] / 255.0;
    const remapped = Math.max(0, Math.min(255, Math.round((minR + g * span) * 255.0)));
    d[i + 1] = remapped;
  }
  ctx.putImageData(id, 0, 0);
  const out = new THREE.CanvasTexture(canvas);
  out.name = srcTex.name;
  out.colorSpace = THREE.NoColorSpace;
  out.flipY = srcTex.flipY;
  out.wrapS = srcTex.wrapS;
  out.wrapT = srcTex.wrapT;
  out.anisotropy = 16;
  out.minFilter = THREE.LinearMipmapLinearFilter;
  out.magFilter = THREE.LinearFilter;
  out.needsUpdate = true;
  return out;
}

/**
 * Enhances real 4K Poly Haven photogrammetry textures:
 *  - Forces crisp 16x anisotropic linear mipmap filtering
 *  - Auto-wires Poly Haven packed ARM maps (*_arm_4k.jpg) into mat.aoMap so R-channel baked micro-crevice AO
 *    feeds our G-Buffer automatically!
 *  - Upgrades glazed ceramics cleanly to MeshPhysicalMaterial when clearcoat is specified
 */
function enhancePhotoscanMaterial(mat: THREE.Material, profile: PhotoscanProfile): THREE.Material {
  let outMat: THREE.Material = mat;
  if (
    profile.clearcoat &&
    profile.clearcoat > 0 &&
    (mat as any).isMeshStandardMaterial &&
    !(mat as any).isMeshPhysicalMaterial
  ) {
    const src = mat as THREE.MeshStandardMaterial;
    const phys = new THREE.MeshPhysicalMaterial({
      name: src.name,
      color: src.color.clone(),
      map: src.map,
      normalMap: src.normalMap,
      normalScale: src.normalScale.clone(),
      roughnessMap: src.roughnessMap,
      metalnessMap: src.metalnessMap,
      aoMap: src.aoMap,
      aoMapIntensity: src.aoMapIntensity,
      roughness: src.roughness,
      metalness: src.metalness,
      side: src.side,
      clearcoat: profile.clearcoat,
      clearcoatRoughness: profile.clearcoatRoughness ?? 0.12,
    });
    src.dispose();
    outMat = phys;
  }

  const m = outMat as any;
  const srcTexRef = m.roughnessMap;
  const texKeys = [
    'map',
    'normalMap',
    'roughnessMap',
    'metalnessMap',
    'aoMap',
    'emissiveMap',
  ];
  for (const key of texKeys) {
    const tex: THREE.Texture | null | undefined = m[key];
    if (tex && tex.isTexture) {
      tex.anisotropy = 16;
      tex.minFilter = THREE.LinearMipmapLinearFilter;
      tex.magFilter = THREE.LinearFilter;
      tex.needsUpdate = true;
    }
  }
  if (m.normalMap && m.normalScale) {
    m.normalScale.set(1.0, 1.0);
  }
  // Poly Haven glTF exports pack Ambient Occlusion into the R channel of true *_arm_* textures.
  // Guard strictly against grayscale *_rough_* maps whose glTF name happens to contain "arm" (like marble_bust_01_4k.gltf!),
  // which would otherwise multiply indirect/HDRI lighting by dark blotchy roughness values!
  if (!profile.disableArmAo && !m.aoMap && m.roughnessMap) {
    const rSrc = String(m.roughnessMap.source?.data?.currentSrc || m.roughnessMap.source?.data?.src || '').toLowerCase();
    const rName = String(m.roughnessMap.name || '').toLowerCase();
    const looksLikeTrueArm =
      rSrc.includes('_arm') ||
      rSrc.includes('arm_') ||
      (!rSrc.includes('rough') && !rName.includes('rough') && (rName.includes('arm') || rName.includes('metal')));
    if (looksLikeTrueArm && !rSrc.includes('rough')) {
      m.aoMap = m.roughnessMap;
      m.aoMapIntensity = 0.85;
    }
  }

  if (profile.roughnessRemap && m.roughnessMap) {
    const remapped = remapRoughnessMap(m.roughnessMap, profile.roughnessRemap[0], profile.roughnessRemap[1]);
    if (remapped) {
      m.roughnessMap = remapped;
      if (m.metalnessMap === srcTexRef) {
        m.metalnessMap = remapped;
      }
      m.roughness = 1.0;
      m.needsUpdate = true;
    }
  }
  if (profile.microDetail) m.userData.microDetail = profile.microDetail;
  if (profile.sss) m.userData.sss = profile.sss;
  if (profile.anisotropy) m.userData.anisotropy = profile.anisotropy;
  if (profile.photometricEnhance) {
    m.userData.v25PreferredPreset = profile.photometricEnhance.preset;
  }
  return outMat;
}

/**
 * Builds a seamless curved white photography infinity cyclorama sweep:
 *  - Flat studio floor from z = +4.2 to z = -1.1 (y = 0)
 *  - Smooth 28-segment quarter-circle cove (radius = 2.3m) curving cleanly up to z = -3.4, y = 2.3
 *  - Vertical white paper wall rising up to y = 5.6
 *  - Open top, sides, and front so 360° of the real studio HDRI bathes & reflects across the sculptures!
 */
function createWhiteInfinitySweepGeometry(): THREE.BufferGeometry {
  const width = 18.0;
  const halfW = width * 0.5;
  const zFront = 4.2;
  const zCoveStart = -1.1;
  const radius = 2.3;
  const yTop = 5.6;
  const coveSegs = 28;
  const segX = 12;

  const profile: [number, number][] = [];
  // Floor segments (subdivided gently so vertex/surfel distribution is super clean)
  const floorSegs = 8;
  for (let i = 0; i < floorSegs; i++) {
    const t = i / floorSegs;
    profile.push([0.0, zFront + (zCoveStart - zFront) * t]);
  }
  // Smooth quarter-circle cove from angle -PI/2 (bottom, z=zCoveStart, y=0) to 0 (back wall, z=zCoveStart-radius, y=radius)
  const cy = radius;
  const cz = zCoveStart;
  for (let i = 0; i <= coveSegs; i++) {
    const a = (i / coveSegs) * (Math.PI * 0.5);
    const y = cy - Math.cos(a) * radius;
    const z = cz - Math.sin(a) * radius;
    profile.push([y, z]);
  }
  // Vertical white backdrop wall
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

  // Winding order produces inward normals: +Y on floor, +Z on vertical wall!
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

/**
 * Loads a real Poly Haven CC0 2K photogrammetry glTF asset, normalizes it cleanly onto y = 0,
 * and enables crisp anisotropic textures + ARM micro-crevice AO.
 */
async function loadPhotoscanAsset(
  url: string,
  scale: number,
  x: number,
  z: number,
  rotY: number,
  name: string,
  profile: PhotoscanProfile
): Promise<THREE.Group> {
  const gltf = await gltfLoader.loadAsync(url);
  const model = gltf.scene;
  model.name = `${name}-mesh`;

  const enhancedMap = new Map<THREE.Material, THREE.Material>();
  model.traverse((obj) => {
    if ((obj as THREE.Mesh).isMesh) {
      const m = obj as THREE.Mesh;
      m.castShadow = true;
      m.receiveShadow = true;
      // Compute smooth per-vertex tangents so normal maps NEVER crack across UV chart seam edges!
      const g = m.geometry;
      if (g && g.index && g.attributes.position && g.attributes.normal && g.attributes.uv && !g.attributes.tangent) {
        g.computeTangents();
      }
      if (Array.isArray(m.material)) {
        m.material = m.material.map((mt) => {
          if (!mt) return mt;
          let upgraded = enhancedMap.get(mt);
          if (!upgraded) {
            upgraded = enhancePhotoscanMaterial(mt, profile);
            enhancedMap.set(mt, upgraded);
          }
          return upgraded;
        });
      } else if (m.material) {
        let upgraded = enhancedMap.get(m.material);
        if (!upgraded) {
          upgraded = enhancePhotoscanMaterial(m.material, profile);
          enhancedMap.set(m.material, upgraded);
        }
        m.material = upgraded;
      }
    }
  });

  model.scale.setScalar(scale);
  model.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(model);
  const center = box.getCenter(new THREE.Vector3());
  // Center XZ cleanly around local origin so turntable rotation spins around exact sculpture axis
  model.position.set(-center.x, -box.min.y + 0.0005, -center.z);

  const holder = new THREE.Group();
  holder.name = name;
  holder.position.set(x, 0, z);
  holder.rotation.y = rotY;
  holder.add(model);
  holder.updateMatrixWorld(true);
  return holder;
}

/**
 * Scene 7: Clean White Infinity Photo-Studio with 3 Real Poly Haven CC0 2K Photoscanned Sculptures
 * (Marble Bust + Antique Glazed Ceramic Vase + Hammered Brass Vase) lit by a real photographic Studio HDRI.
 */
export async function loadPhotoscannedStudioScene(): Promise<LabSceneHandle> {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xf0f1f3);

  // 1. Seamless Matte-White Photography Cyclorama Sweep
  const sweepMat = new THREE.MeshStandardMaterial({
    color: 0xf4f4f2,
    roughness: 0.92,
    metalness: 0.0,
    side: THREE.DoubleSide,
  });
  const sweepMesh = new THREE.Mesh(createWhiteInfinitySweepGeometry(), sweepMat);
  sweepMesh.name = 'white-infinity-sweep';
  sweepMesh.receiveShadow = true;
  sweepMesh.castShadow = false;
  scene.add(sweepMesh);

  // 2. Load 3 real CC0 Poly Haven 4K photogrammetry sculptures in parallel:
  //    - Center: True dry honed matte Carrara marble (remapped [0.50..0.88] + 0.08mm texture-adherent calcite pores!)
  //    - Left:   Authentic mirror-glazed Delft porcelain (real 0.03..0.14 glaze untouched; grain adheres ONLY to unglazed foot!)
  //    - Right:  Patinated hammered spun brass (real metal sheen + micro-grain adhering ONLY to rough oxidized spots!)
  const [marbleBust, ceramicVase, brassVase] = await Promise.all([
    loadPhotoscanAsset(
      '/assets/photoscans/marble_bust_01/marble_bust_01_4k.gltf',
      2.65,
      0.0,
      0.14,
      0.22,
      'photoscan-marble-bust',
      {
        disableArmAo: true,
        roughnessRemap: [0.42, 0.82],
        microDetail: { strength: 0.55, scale: 26.0 },
        sss: { profile: 'marble', weight: 0.16, thickness: 0.70 },
        photometricEnhance: { preset: 'marble', strength: 1.15 },
      }
    ),
    loadPhotoscanAsset(
      '/assets/photoscans/antique_ceramic_vase_01/antique_ceramic_vase_01_4k.gltf',
      2.05,
      -0.86,
      -0.16,
      -0.55,
      'photoscan-ceramic-vase',
      {
        microDetail: { strength: 0.45, scale: 28.0 },
        photometricEnhance: { preset: 'ceramic', strength: 0.72 },
      }
    ),
    loadPhotoscanAsset(
      '/assets/photoscans/brass_vase_01/brass_vase_01_4k.gltf',
      1.60,
      0.82,
      -0.18,
      0.38,
      'photoscan-brass-vase',
      {
        microDetail: { strength: 0.50, scale: 26.0 },
        anisotropy: 0.35,
        photometricEnhance: { preset: 'metal', strength: 0.75 },
      }
    ),
  ]);

  scene.add(marbleBust);
  scene.add(ceramicVase);
  scene.add(brassVase);
  scene.updateMatrixWorld(true);

  const urlQ = typeof window !== 'undefined' ? new URLSearchParams(window.location.search) : null;
  const stressMode = urlQ?.get('stress') ?? null;
  const srOff = urlQ?.get('sr') === 'off';
  if (stressMode === 'lowpoly_off' || stressMode === 'lowpoly_on') {
    const deg = await degradeSceneForLowPolyStressTest(scene, {
      targetTexSize: 256,
      keepRatio: 0.11,
      skipNames: ['cyclorama', 'sweep'],
    });
    console.info('[PhotoscannedStudio Stress-Test Degraded]', deg);
    (window as any).__stressStats = deg;
  }
  if (stressMode !== 'lowpoly_off' && !srOff) {
    const sr = await enhanceSceneAutoSuperResFast(scene, {
      strength: stressMode === 'lowpoly_on' ? 1.15 : 1.02,
      maxTotalMegapixels: 80.0,
      maxSize: 4096,
    });
    console.info('[PhotoscannedStudio V26 Native-4K GPU Super-Res]', sr);
    (window as any).__superResStats = sr;
  }

  // 3. Subtle Overhead-Front-Left Studio Key Softbox aligned with studio_small_08_1k.hdr's main octabox
  //    (Our V10 2D-CDF HDRI MIS captures 100% of studio_small_08's true brightness; this gentle key adds crisp 4K chisel modeling!)
  const keyLight = new THREE.DirectionalLight(0xfffbf4, 1.15);
  keyLight.name = 'studio-key-octabox';
  keyLight.position.set(-4.8, 7.6, 5.8);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(2048, 2048);
  keyLight.shadow.camera.left = -3.0;
  keyLight.shadow.camera.right = 3.0;
  keyLight.shadow.camera.top = 3.0;
  keyLight.shadow.camera.bottom = -2.0;
  keyLight.shadow.camera.near = 2.0;
  keyLight.shadow.camera.far = 22.0;
  keyLight.shadow.bias = -0.0004;
  keyLight.shadow.normalBias = 0.012;
  scene.add(keyLight);

  const lights: SceneLightDescriptor[] = [
    {
      kind: 'directional',
      light: keyLight,
      basePosition: keyLight.position.clone(),
      baseIntensity: keyLight.intensity,
      baseColor: keyLight.color.clone(),
      radius: 1.25,
    },
  ];

  scene.updateMatrixWorld(true);
  const bounds = new THREE.Box3(
    new THREE.Vector3(-5.8, -0.2, -3.6),
    new THREE.Vector3(5.8, 5.8, 4.4)
  );

  const handle: LabSceneHandle = {
    id: 'photoscanned-studio',
    name: 'Photoscanned White Studio',
    scene,
    cameraPresets: [
      {
        name: 'Studio Trio',
        position: [0.08, 1.02, 2.95],
        target: [0.0, 0.60, -0.04],
        fov: 40,
      },
      {
        name: 'Marble Macro',
        position: [0.34, 1.00, 1.44],
        target: [-0.02, 0.82, 0.14],
        fov: 38,
      },
      {
        name: 'Brass & Glaze',
        position: [1.46, 0.86, 1.72],
        target: [0.16, 0.52, -0.08],
        fov: 40,
      },
    ],
    lights,
    dynamicBlocker: marbleBust,
    stepLightBoosted: false,
    bounds,
    update(timeSec, animateLight, animateBlocker) {
      let lightMoved = false;
      let geometryMoved = false;

      if (animateLight) {
        const a = timeSec * 0.65;
        keyLight.position.set(Math.cos(a) * 6.5, 6.8 + Math.sin(a * 0.7) * 1.4, Math.sin(a) * 6.5);
        keyLight.updateMatrixWorld(true);
        lightMoved = true;
      }

      if (animateBlocker) {
        marbleBust.rotation.y = 0.22 + timeSec * 0.55;
        marbleBust.updateMatrixWorld(true);
        geometryMoved = true;
      }

      return { lightMoved, geometryMoved };
    },
    triggerLightStep() {
      handle.stepLightBoosted = !handle.stepLightBoosted;
      if (handle.stepLightBoosted) {
        // Dramatic warm low-angle tungsten studio key shift
        keyLight.position.set(6.5, 4.2, 4.0);
        keyLight.color.setHex(0xffb570);
        keyLight.intensity = 4.6;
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
