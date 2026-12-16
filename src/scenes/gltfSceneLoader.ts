import * as THREE from 'three/webgpu';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { CameraPreset, LabSceneHandle, SceneLightDescriptor } from './sceneTypes';
import { enhanceSceneAutoSuperResFast } from '../experiments/gpuTextureUpscaler';

const gltfLoader = new GLTFLoader();

const MATERIAL_TEXTURE_SLOTS = [
  'map',
  'normalMap',
  'roughnessMap',
  'metalnessMap',
  'emissiveMap',
  'aoMap',
  'thicknessMap',
  'transmissionMap',
] as const;

/**
 * Upgrades texture anisotropy to 16x (preserving crisp detail under Halton TAA) and scales
 * KHR_materials_volume attenuationDistance by worldScale so both our V5 engine and
 * three-gpu-pathtracer render identical Beer-Lambert absorption density after hero normalization.
 */
function enhanceMaterialTextures(mat: any, worldScale = 1.0): void {
  if (!mat) return;
  for (const slot of MATERIAL_TEXTURE_SLOTS) {
    const tex = mat[slot];
    if (tex && tex.isTexture) {
      tex.anisotropy = 16;
      tex.minFilter = THREE.LinearMipmapLinearFilter;
      tex.magFilter = THREE.LinearFilter;
      tex.needsUpdate = true;
    }
  }
  // Pure glTF 2.0 compliance: never guess aoMap from metallicRoughness R channel (often a mask/roughness channel, not AO!)
  if (
    mat.isMeshPhysicalMaterial &&
    mat.transmission > 0.05 &&
    Number.isFinite(mat.attenuationDistance) &&
    mat.attenuationDistance > 0
  ) {
    mat.attenuationDistance *= worldScale;
  }
}

function buildStudioCyclorama(scene: THREE.Scene): void {
  const floorMat = new THREE.MeshStandardMaterial({ color: 0xd4cfc7, roughness: 0.72, metalness: 0.0 });
  const backMat = new THREE.MeshStandardMaterial({ color: 0xded9d0, roughness: 0.9, metalness: 0.0 });
  const warmMat = new THREE.MeshStandardMaterial({ color: 0xe64a2e, roughness: 0.85, metalness: 0.0 });
  const coolMat = new THREE.MeshStandardMaterial({ color: 0x2088e0, roughness: 0.85, metalness: 0.0 });

  const floor = new THREE.Mesh(new THREE.BoxGeometry(7.2, 0.14, 7.2), floorMat);
  floor.name = 'studio-floor';
  floor.position.set(0, -0.07, 0);
  floor.receiveShadow = true;
  scene.add(floor);

  const back = new THREE.Mesh(new THREE.BoxGeometry(7.2, 4.4, 0.14), backMat);
  back.name = 'studio-back';
  back.position.set(0, 2.2, -2.8);
  back.receiveShadow = true;
  back.castShadow = true;
  scene.add(back);

  const leftPanel = new THREE.Mesh(new THREE.BoxGeometry(0.14, 4.2, 5.8), warmMat);
  leftPanel.name = 'studio-warm-bounce';
  leftPanel.position.set(-3.1, 2.1, -0.1);
  leftPanel.receiveShadow = true;
  leftPanel.castShadow = true;
  scene.add(leftPanel);

  const rightPanel = new THREE.Mesh(new THREE.BoxGeometry(0.14, 4.2, 5.8), coolMat);
  rightPanel.name = 'studio-cool-bounce';
  rightPanel.position.set(3.1, 2.1, -0.1);
  rightPanel.receiveShadow = true;
  rightPanel.castShadow = true;
  scene.add(rightPanel);
}

function buildWhiteInfinityStudio(scene: THREE.Scene): void {
  const width = 14.0;
  const halfW = width * 0.5;
  const zFront = 4.2;
  const zCoveStart = -1.35;
  const radius = 2.0;
  const yTop = 5.0;
  const coveSegs = 28;
  const segX = 12;

  const profile: [number, number][] = [];
  const floorSegs = 8;
  for (let i = 0; i < floorSegs; i++) {
    const t = i / floorSegs;
    profile.push([0.0, zFront + (zCoveStart - zFront) * t]);
  }
  for (let i = 0; i <= coveSegs; i++) {
    const a = (i / coveSegs) * (Math.PI * 0.5);
    profile.push([radius - Math.cos(a) * radius, zCoveStart - Math.sin(a) * radius]);
  }
  const zBack = zCoveStart - radius;
  for (let i = 1; i <= 6; i++) {
    profile.push([radius + (yTop - radius) * (i / 6), zBack]);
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
      const vi = r * cols + c;
      positions[vi * 3 + 0] = -halfW + u * width;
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
      indices.push(a, d, b, d, e, b);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();

  const cycMat = new THREE.MeshStandardMaterial({
    color: 0xeae8e3,
    roughness: 0.94,
    metalness: 0.0,
    side: THREE.DoubleSide,
  });
  const cyc = new THREE.Mesh(geo, cycMat);
  cyc.name = 'custom-white-cyclorama';
  cyc.receiveShadow = true;
  scene.add(cyc);
}

/**
 * Loads a hero PBR glTF (.glb/.gltf) model.
 * - Custom drag-and-dropped user models ('custom-glb') get a clean commercial white infinity cyclorama +
 *   Studio Small 08 (.HDR) lighting + automatic bounding-sphere framing so ANY glTF looks Cycles-ready out of the box!
 * - Built-in benchmark scenes ('helmet', 'dragon') keep their signature color-bounce studio setups.
 */
export async function loadHeroGltfScene(
  id: string,
  name: string,
  url: string
): Promise<LabSceneHandle> {
  const isCustomGlb = id === 'custom-glb';
  const isDragon = id === 'dragon';
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(isCustomGlb ? 0xeae8e3 : 0x080a0f);

  if (isCustomGlb) {
    buildWhiteInfinityStudio(scene);
  } else {
    buildStudioCyclorama(scene);
  }

  const gltf = await gltfLoader.loadAsync(url);
  const root = gltf.scene;

  // Normalize hero asset; DragonAttenuation.glb includes a large Cloth Backdrop so frame around the Dragon mesh!
  root.updateMatrixWorld(true);
  const rawBox = new THREE.Box3().setFromObject(root);
  const size = rawBox.getSize(new THREE.Vector3());
  const maxDim = Math.max(size.x, size.y, size.z, 0.001);

  let dragonMesh: THREE.Mesh | null = null;
  if (isDragon) {
    root.traverse((obj) => {
      if ((obj as THREE.Mesh).isMesh && obj.name.toLowerCase().includes('dragon')) {
        dragonMesh = obj as THREE.Mesh;
      }
    });
  }

  let scale: number;
  if (isDragon) {
    if (dragonMesh) {
      const dragonRawBox = new THREE.Box3().setFromObject(dragonMesh);
      const dragonRawSize = dragonRawBox.getSize(new THREE.Vector3());
      const dragonMaxDim = Math.max(dragonRawSize.x, dragonRawSize.y, dragonRawSize.z, 0.001);
      scale = 1.65 / dragonMaxDim;
    } else {
      scale = 3.6 / maxDim;
    }
  } else if (isCustomGlb) {
    scale = 1.85 / maxDim;
  } else {
    scale = 2.05 / maxDim;
  }

  root.scale.setScalar(scale);
  root.updateMatrixWorld(true);

  const scaledBox = new THREE.Box3().setFromObject(root);
  if (isDragon && dragonMesh) {
    const scaledDragonBox = new THREE.Box3().setFromObject(dragonMesh);
    const dCenter = scaledDragonBox.getCenter(new THREE.Vector3());
    root.position.set(-dCenter.x, -scaledBox.min.y + 0.01, -dCenter.z);
  } else if (isCustomGlb) {
    const center = scaledBox.getCenter(new THREE.Vector3());
    // V42: Seat custom .GLB dead flush at y = 0 (no 2 mm hover gap) and record physical meters/world-unit scale
    root.position.set(-center.x, -scaledBox.min.y, -center.z);
    root.userData.metersPerWorldUnit = 1.0 / Math.max(scale, 1e-4);
  } else {
    const center = scaledBox.getCenter(new THREE.Vector3());
    root.position.set(-center.x, -scaledBox.min.y + 0.08, -center.z);
  }
  root.updateMatrixWorld(true);

  const heroWorldBox =
    isDragon && dragonMesh
      ? new THREE.Box3().setFromObject(dragonMesh)
      : new THREE.Box3().setFromObject(root);
  const dc = heroWorldBox.getCenter(new THREE.Vector3());
  const heroSphere = heroWorldBox.getBoundingSphere(new THREE.Sphere());
  const heroR = Math.max(0.35, heroSphere.radius);

  const enhancedMats = new Set<THREE.Material>();
  const upgradedUnlitMats = new Map<THREE.Material, THREE.Material>();
  root.traverse((obj) => {
    if ((obj as THREE.Mesh).isMesh) {
      const m = obj as THREE.Mesh;
      m.castShadow = true;
      m.receiveShadow = true;
      const g = m.geometry;
      if (g && g.attributes.position && !g.attributes.normal) {
        g.computeVertexNormals();
      }
      if (g && g.index && g.attributes.position && g.attributes.normal && g.attributes.uv && !g.attributes.tangent) {
        g.computeTangents();
      }
      if (g && g.attributes.tangent) {
        const arr = g.attributes.tangent.array as Float32Array;
        for (let i = 0; i < arr.length; i += 4) {
          const l2 = arr[i] * arr[i] + arr[i + 1] * arr[i + 1] + arr[i + 2] * arr[i + 2];
          if (!Number.isFinite(l2) || l2 < 1e-6 || !Number.isFinite(arr[i + 3])) {
            arr[i] = 1; arr[i + 1] = 0; arr[i + 2] = 0; arr[i + 3] = 1;
          }
        }
        g.attributes.tangent.needsUpdate = true;
      }
      const upgradeUnlitScanMat = (mt: THREE.Material): THREE.Material => {
        const cached = upgradedUnlitMats.get(mt);
        if (cached) return cached;
        const src = mt as any;
        // V51 Universal KHR_materials_unlit Photogrammetry Upgrade:
        // Many Sketchfab/Polycam/RealityCapture/Luma .GLB scans export with KHR_materials_unlit (MeshBasicMaterial),
        // which lacks PBR roughness/normal channels. Upgrade textured unlit/legacy materials to matte MeshPhysicalMaterial!
        if (
          src &&
          ((src.isMeshBasicMaterial && src.map) || src.isMeshLambertMaterial || src.isMeshPhongMaterial)
        ) {
          const phys = new THREE.MeshPhysicalMaterial({
            name: src.name,
            color: src.color ? src.color.clone() : new THREE.Color(0xffffff),
            map: src.map ?? null,
            aoMap: src.aoMap ?? null,
            alphaMap: src.alphaMap ?? null,
            transparent: Boolean(src.transparent),
            opacity: typeof src.opacity === 'number' ? src.opacity : 1.0,
            alphaTest: typeof src.alphaTest === 'number' ? src.alphaTest : 0.0,
            side: src.side ?? THREE.FrontSide,
            roughness: 0.86,
            metalness: 0.0,
            ior: 1.45,
            specularIntensity: 0.40,
          });
          upgradedUnlitMats.set(mt, phys);
          src.dispose();
          return phys;
        }
        return mt;
      };
      if (Array.isArray(m.material)) {
        m.material = m.material.map((mt) => {
          const out = upgradeUnlitScanMat(mt);
          if (out && !enhancedMats.has(out)) {
            enhancedMats.add(out);
            enhanceMaterialTextures(out, scale);
          }
          return out;
        });
      } else if (m.material) {
        const out = upgradeUnlitScanMat(m.material);
        m.material = out;
        if (out && !enhancedMats.has(out)) {
          enhancedMats.add(out);
          enhanceMaterialTextures(out, scale);
        }
      }
    }
  });
  scene.add(root);
  if (isCustomGlb) {
    // V26 Native-4K WebGPU Compute optical super-resolution & PBR micro-detail synthesis!
    await enhanceSceneAutoSuperResFast(root, { strength: 0.94, maxTotalMegapixels: 64.0, maxSize: 4096 });
  }

  let softbox: THREE.Mesh | undefined;
  let softboxMat: THREE.MeshStandardMaterial | undefined;
  const lights: SceneLightDescriptor[] = [];

  if (isCustomGlb) {
    // Commercial product-photography directional studio softbox key (complements Studio Small 08 .HDR!)
    const keyDir = new THREE.DirectionalLight(0xfffaf2, 2.2);
    keyDir.name = 'custom-studio-key';
    keyDir.position.set(2.4, 3.8, 2.6);
    keyDir.castShadow = true;
    keyDir.shadow.mapSize.set(1024, 1024);
    keyDir.shadow.bias = -0.0005;
    keyDir.shadow.normalBias = 0.015;
    scene.add(keyDir);
    lights.push({
      kind: 'directional',
      light: keyDir,
      basePosition: keyDir.position.clone(),
      baseIntensity: keyDir.intensity,
      baseColor: keyDir.color.clone(),
      radius: 0.55,
    });
  } else {
    // Overhead studio softbox emitter + point key light (brighter & centered over Dragon so amber glass glows onto cloth)
    softboxMat = new THREE.MeshStandardMaterial({
      color: 0xfff7ec,
      emissive: new THREE.Color(0xfff2dc),
      emissiveIntensity: isDragon ? 10.0 : 8.0,
      roughness: 0.2,
    });
    softbox = new THREE.Mesh(new THREE.BoxGeometry(1.5, 0.06, 1.5), softboxMat);
    softbox.name = 'studio-softbox';
    softbox.position.set(isDragon ? 0.2 : 0.3, 3.85, isDragon ? 0.35 : 0.7);
    scene.add(softbox);

    const keyLight = new THREE.PointLight(0xfff2dc, isDragon ? 34 : 26, 20, 2.0);
    keyLight.name = 'studio-key';
    keyLight.position.set(isDragon ? 0.2 : 0.3, 3.55, isDragon ? 0.35 : 0.7);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.set(1024, 1024);
    keyLight.shadow.bias = -0.0012;
    keyLight.shadow.normalBias = 0.02;
    scene.add(keyLight);

    lights.push({
      kind: 'point',
      light: keyLight,
      basePosition: keyLight.position.clone(),
      baseIntensity: keyLight.intensity,
      baseColor: keyLight.color.clone(),
      radius: 0.75,
    });

    // Subtle warm rim/fill light above the backdrop cove so light pours through the golden glass Dragon onto the cloth
    if (isDragon) {
      const rimLight = new THREE.PointLight(0xffd6a0, 12, 18, 2.0);
      rimLight.name = 'studio-dragon-rim';
      rimLight.position.set(-1.75, 2.25, -0.45);
      scene.add(rimLight);
      lights.push({
        kind: 'point',
        light: rimLight,
        basePosition: rimLight.position.clone(),
        baseIntensity: rimLight.intensity,
        baseColor: rimLight.color.clone(),
        radius: 0.45,
      });
    }
  }

  const bounds = isCustomGlb
    ? new THREE.Box3(new THREE.Vector3(-4.5, -0.1, -3.6), new THREE.Vector3(4.5, 4.8, 4.2))
    : new THREE.Box3(new THREE.Vector3(-3.3, -0.2, -3.1), new THREE.Vector3(3.3, 4.3, 3.3));

  const cameraPresets: CameraPreset[] = isDragon
    ? [
        { name: 'Hero Dragon', position: [dc.x + 0.48, dc.y + 0.5, dc.z + 2.42], target: [dc.x, dc.y, dc.z], fov: 42 },
        { name: 'Amber Profile', position: [dc.x - 1.72, dc.y + 0.34, dc.z + 1.62], target: [dc.x - 0.05, dc.y, dc.z], fov: 42 },
        { name: 'Close Scales', position: [dc.x - 0.32, dc.y + 0.28, dc.z + 1.38], target: [dc.x - 0.25, dc.y + 0.08, dc.z], fov: 40 },
      ]
    : isCustomGlb
      ? [
          { name: 'Hero 3/4', position: [dc.x + heroR * 1.35, dc.y + heroR * 0.58, dc.z + heroR * 2.15], target: [dc.x, dc.y, dc.z], fov: 40 },
          { name: 'Side Profile', position: [dc.x - heroR * 2.1, dc.y + heroR * 0.45, dc.z + heroR * 1.35], target: [dc.x, dc.y, dc.z], fov: 40 },
          { name: 'Macro Detail', position: [dc.x + heroR * 0.65, dc.y + heroR * 0.25, dc.z + heroR * 1.28], target: [dc.x, dc.y + heroR * 0.06, dc.z], fov: 36 },
        ]
      : [
          { name: 'Hero 3/4', position: [0.35, 1.55, 4.15], target: [0, 1.05, 0], fov: 44 },
          { name: 'Warm Side', position: [-2.1, 1.35, 2.4], target: [0.2, 1.0, -0.2], fov: 45 },
          { name: 'Close Detail', position: [1.3, 1.25, 2.1], target: [0, 1.05, 0], fov: 42 },
        ];

  const primaryLight = lights[0].light;
  const handle: LabSceneHandle = {
    id,
    name,
    scene,
    cameraPresets,
    lights,
    dynamicBlocker: root,
    movingLightMesh: softbox,
    stepLightBoosted: false,
    bounds,
    update(timeSec, animateLight, animateBlocker) {
      let lightMoved = false;
      let geometryMoved = false;
      if (animateLight) {
        const lx = Math.sin(timeSec * 1.1) * 2.0;
        const lz = 0.4 + Math.cos(timeSec * 0.85) * 1.4;
        primaryLight.position.set(lx, 3.45, lz);
        if (softbox) softbox.position.set(lx, 3.85, lz);
        lightMoved = true;
      }
      if (animateBlocker) {
        root.rotation.y = timeSec * 0.55;
        root.updateMatrixWorld(true);
        geometryMoved = true;
      }
      return { lightMoved, geometryMoved };
    },
    triggerLightStep() {
      handle.stepLightBoosted = !handle.stepLightBoosted;
      if (handle.stepLightBoosted) {
        primaryLight.color.setHex(0x8cd2ff);
        primaryLight.intensity = isCustomGlb ? 3.4 : isDragon ? 52 : 40;
        if (softboxMat) softboxMat.emissive.setHex(0x8cd2ff);
      } else {
        primaryLight.color.copy(lights[0].baseColor);
        primaryLight.intensity = lights[0].baseIntensity;
        if (softboxMat) softboxMat.emissive.setHex(0xfff2dc);
      }
    },
    dispose() {
      scene.traverse((obj) => {
        if ((obj as THREE.Mesh).isMesh) {
          const m = obj as THREE.Mesh;
          m.geometry.dispose();
          const mats = Array.isArray(m.material) ? m.material : [m.material];
          mats.forEach((mt) => mt.dispose());
        }
      });
    },
  };

  return handle;
}
