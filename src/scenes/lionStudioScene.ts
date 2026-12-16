import * as THREE from 'three/webgpu';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { LabSceneHandle, SceneLightDescriptor } from './sceneTypes';

const gltfLoader = new GLTFLoader();

/**
 * Seamless pure-white gallery photography cyclorama sweep:
 * flat matte studio paper floor curving smoothly into an infinity vertical backdrop.
 */
function createWhiteStudioCycloramaGeometry(): THREE.BufferGeometry {
  const width = 14.0;
  const halfW = width * 0.5;
  const zFront = 4.2;
  const zCoveStart = -1.25;
  const radius = 2.05;
  const yTop = 5.4;
  const coveSegs = 32;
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

/**
 * Scene 11: Museum-Grade 4K Bronze Lion Sculpture in a Pure White Gallery Cyclorama Studio
 * - Poly Haven CC0 `lion_head` (47,214 triangles concentrated on one single sculpted bust + plinth)
 * - True 4K (4096×4096) full PBR albedo, OpenGL tangent normal & ARM (AO / Roughness / Metalness) maps
 * - Dry matte photography paper infinity sweep (specularIntensity = 0.25 -> zero fake studio floor gloss!)
 * - Soft portrait key octabox + cool gallery rim kicker + Studio Small 08 HDRI
 */
export async function loadLionStudioScene(): Promise<LabSceneHandle> {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xeae9e6);

  // 1. Seamless matte white photography paper cyclorama (honors V18 physical dielectric F0 -> dry seamless paper!)
  const sweepMat = new THREE.MeshPhysicalMaterial({
    name: 'white-studio-paper-sweep',
    color: 0xf0efec,
    roughness: 0.94,
    metalness: 0.0,
    ior: 1.35,
    specularIntensity: 0.25,
    side: THREE.DoubleSide,
  });
  const sweepMesh = new THREE.Mesh(createWhiteStudioCycloramaGeometry(), sweepMat);
  sweepMesh.name = 'white-studio-cyclorama';
  sweepMesh.receiveShadow = true;
  sweepMesh.castShadow = false;
  scene.add(sweepMesh);

  // 2. Load 4K Bronze Lion Sculpture glTF
  const gltf = await gltfLoader.loadAsync('/assets/lion_head/lion_head_4k.gltf');
  const lionGroup = new THREE.Group();
  lionGroup.name = 'lion-head-hero-sculpture';

  const modelRoot = gltf.scene;
  modelRoot.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    if (!mesh.isMesh) return;

    const geo = mesh.geometry;
    if (!geo.attributes.normal) geo.computeVertexNormals();
    // Compute MikkTSpace tangents so BOTH WebGPURenderer and three-gpu-pathtracer evaluate the 4K normal map identically!
    if (geo.index && geo.attributes.position && geo.attributes.normal && geo.attributes.uv && !geo.attributes.tangent) {
      geo.computeTangents();
    }

    mesh.castShadow = true;
    mesh.receiveShadow = true;

    const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
    for (const mat of mats) {
      const m = mat as any;
      for (const key of ['map', 'normalMap', 'roughnessMap', 'metalnessMap', 'aoMap']) {
        const tex: THREE.Texture | null | undefined = m[key];
        if (tex && tex.isTexture) {
          tex.anisotropy = 16;
          tex.minFilter = THREE.LinearMipmapLinearFilter;
          tex.magFilter = THREE.LinearFilter;
          tex.needsUpdate = true;
        }
      }
      m.needsUpdate = true;
    }
  });

  // Scale to 0.90m gallery museum bust height & seat plinth flush on Y = 0
  modelRoot.scale.setScalar(2.05);
  modelRoot.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(modelRoot);
  const center = box.getCenter(new THREE.Vector3());
  modelRoot.position.set(-center.x, -box.min.y + 0.0005, -center.z);

  lionGroup.position.set(0.0, 0.0, 0.04);
  lionGroup.rotation.y = -0.18;
  lionGroup.add(modelRoot);
  lionGroup.updateMatrixWorld(true);
  scene.add(lionGroup);

  // 3. Soft High-Left Gallery Key Octabox (carves deep flowing bronze mane curls & casts silky floor shadow)
  const keyLight = new THREE.DirectionalLight(0xfff9f2, 1.3);
  keyLight.name = 'gallery-key-octabox';
  keyLight.position.set(-3.6, 5.2, 4.4);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(2048, 2048);
  keyLight.shadow.camera.left = -1.8;
  keyLight.shadow.camera.right = 1.8;
  keyLight.shadow.camera.top = 2.0;
  keyLight.shadow.camera.bottom = -0.8;
  keyLight.shadow.camera.near = 1.5;
  keyLight.shadow.camera.far = 16.0;
  keyLight.shadow.bias = -0.0004;
  keyLight.shadow.normalBias = 0.01;
  scene.add(keyLight);

  // 4. Cool Gallery Edge Rim Kicker (separates sculpted bronze mane silhouette cleanly from white studio sweep)
  const rimLight = new THREE.PointLight(0xdcebff, 2.6, 10.0, 2.0);
  rimLight.name = 'gallery-edge-rim';
  rimLight.position.set(1.05, 0.95, -0.88);
  scene.add(rimLight);

  const lights: SceneLightDescriptor[] = [
    {
      kind: 'directional',
      light: keyLight,
      basePosition: keyLight.position.clone(),
      baseIntensity: keyLight.intensity,
      baseColor: keyLight.color.clone(),
      radius: 0.9,
    },
    {
      kind: 'point',
      light: rimLight,
      basePosition: rimLight.position.clone(),
      baseIntensity: rimLight.intensity,
      baseColor: rimLight.color.clone(),
      radius: 0.32,
    },
  ];

  scene.updateMatrixWorld(true);
  const bounds = new THREE.Box3(
    new THREE.Vector3(-4.5, -0.2, -3.6),
    new THREE.Vector3(4.5, 5.4, 4.2)
  );

  const handle: LabSceneHandle = {
    id: 'lion-studio',
    name: '4K Bronze Lion Scan (White Studio)',
    scene,
    cameraPresets: [
      {
        name: 'Gallery 3/4',
        position: [0.56, 0.56, 1.32],
        target: [0.0, 0.45, 0.02],
        fov: 35,
      },
      {
        name: '4K Mane Macro',
        position: [0.22, 0.54, 0.66],
        target: [-0.01, 0.50, 0.14],
        fov: 32,
      },
      {
        name: 'Hero Front',
        position: [0.02, 0.49, 1.38],
        target: [0.0, 0.45, 0.02],
        fov: 34,
      },
    ],
    lights,
    dynamicBlocker: lionGroup,
    stepLightBoosted: false,
    bounds,
    update(timeSec: number, animateLight: boolean, animateBlocker: boolean) {
      let lightMoved = false;
      let geometryMoved = false;

      if (animateLight) {
        const angle = Math.sin(timeSec * 0.65) * 0.72;
        keyLight.position.set(
          Math.sin(angle - 0.58) * 5.8,
          5.0 + Math.cos(timeSec * 0.42) * 0.55,
          Math.cos(angle - 0.58) * 5.8
        );
        keyLight.updateMatrixWorld(true);
        rimLight.position.set(
          1.05 + Math.sin(timeSec * 0.85) * 0.35,
          0.95 + Math.cos(timeSec * 0.65) * 0.15,
          -0.88 + Math.cos(timeSec * 0.85) * 0.25
        );
        rimLight.updateMatrixWorld(true);
        lightMoved = true;
      }

      if (animateBlocker) {
        lionGroup.rotation.y = -0.18 + timeSec * 0.42;
        lionGroup.updateMatrixWorld(true);
        geometryMoved = true;
      }

      return { lightMoved, geometryMoved };
    },
    triggerLightStep() {
      handle.stepLightBoosted = !handle.stepLightBoosted;
      if (handle.stepLightBoosted) {
        keyLight.color.setHex(0xffdfa8);
        keyLight.intensity = 1.85;
        keyLight.position.set(4.0, 4.6, 3.8);
        rimLight.color.setHex(0xa8d4ff);
        rimLight.intensity = 3.8;
      } else {
        keyLight.color.copy(lights[0].baseColor);
        keyLight.intensity = lights[0].baseIntensity;
        keyLight.position.copy(lights[0].basePosition);
        rimLight.color.copy(lights[1].baseColor);
        rimLight.intensity = lights[1].baseIntensity;
        rimLight.position.copy(lights[1].basePosition);
      }
      keyLight.updateMatrixWorld(true);
      rimLight.updateMatrixWorld(true);
    },
    dispose() {
      scene.traverse((obj) => {
        const mesh = obj as THREE.Mesh;
        if (mesh.isMesh) {
          mesh.geometry.dispose();
          const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
          for (const m of mats) {
            const anyM = m as any;
            for (const key of ['map', 'normalMap', 'roughnessMap', 'metalnessMap', 'aoMap']) {
              anyM[key]?.dispose?.();
            }
            m.dispose();
          }
        }
      });
    },
  };

  return handle;
}
