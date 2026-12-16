import * as THREE from 'three/webgpu';
import { LabSceneHandle, SceneLightDescriptor } from './sceneTypes';

function makeStdMat(params: THREE.MeshStandardMaterialParameters): THREE.MeshStandardMaterial {
  return new THREE.MeshStandardMaterial(params);
}

function makePhysMat(params: THREE.MeshPhysicalMaterialParameters): THREE.MeshPhysicalMaterial {
  return new THREE.MeshPhysicalMaterial(params);
}

function addBox(
  parent: THREE.Object3D,
  w: number,
  h: number,
  d: number,
  x: number,
  y: number,
  z: number,
  mat: THREE.Material,
  name: string,
  castShadow = true,
  receiveShadow = true
): THREE.Mesh {
  const geo = new THREE.BoxGeometry(w, h, d);
  const mesh = new THREE.Mesh(geo, mat);
  mesh.name = name;
  mesh.position.set(x, y, z);
  mesh.castShadow = castShadow;
  mesh.receiveShadow = receiveShadow;
  parent.add(mesh);
  return mesh;
}

/**
 * Scene 1: Cornell Box + Thin-Wall Dark Chamber Torture Test.
 *
 * Layout:
 *  - Lit Cornell chamber: x in [-2.6, 1.4], y in [0, 4.0], z in [-2.4, 2.4]
 *  - Thin divider wall:   x in [1.40, 1.48] (8 cm thick!) — separates lit & dark rooms
 *  - Sealed dark chamber: x in [1.48, 3.6], y in [0, 4.0], z in [-2.4, 2.4]
 *    No lights inside the dark chamber! Any glow here is thin-wall light leaking.
 */
export function createCornellTortureScene(): LabSceneHandle {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x06070a);

  const whiteMat = makeStdMat({ color: 0xe2ddd5, roughness: 0.92, metalness: 0.0 });
  const floorMat = makeStdMat({ color: 0xd8d3ca, roughness: 0.85, metalness: 0.0 });
  const redMat = makeStdMat({ color: 0xd92b24, roughness: 0.9, metalness: 0.0 });
  const greenMat = makeStdMat({ color: 0x1ea84c, roughness: 0.9, metalness: 0.0 });
  const thinWallDarkSideMat = makeStdMat({ color: 0xd8dce4, roughness: 0.92, metalness: 0.0 });
  const blueAccentMat = makeStdMat({ color: 0x2665d6, roughness: 0.85, metalness: 0.0 });
  const darkChamberMat = makeStdMat({ color: 0xcbd2dc, roughness: 0.92, metalness: 0.0 });

  const roughSphereMat = makeStdMat({ color: 0xf0ece6, roughness: 0.92, metalness: 0.0 });
  const satinSphereMat = makeStdMat({ color: 0xf4f0ea, roughness: 0.32, metalness: 0.05 });
  const goldSphereMat = makeStdMat({ color: 0xf2c15a, roughness: 0.22, metalness: 0.95 });
  const chromeSphereMat = makePhysMat({
    color: 0xffffff,
    roughness: 0.06,
    metalness: 1.0,
    clearcoat: 0.5,
  });
  const blockerMat = makeStdMat({ color: 0xe8a025, roughness: 0.55, metalness: 0.1 });

  // Emissive fixture on ceiling (matched to the PointLight below it)
  const emissiveMat = makeStdMat({
    color: 0xfff5e6,
    emissive: new THREE.Color(0xffe9c8),
    emissiveIntensity: 8.5,
    roughness: 0.2,
  });

  // --- Shared Floor, Ceiling, Back Wall spanning BOTH chambers (x: -2.6 to 3.6) ---
  const totalW = 6.2;
  const centerX = 0.5;
  const depth = 4.8;
  const height = 4.0;
  const wallT = 0.16;

  // Floor
  addBox(scene, totalW, wallT, depth, centerX, -wallT * 0.5, 0, floorMat, 'floor', false, true);
  // Ceiling
  addBox(scene, totalW, wallT, depth, centerX, height + wallT * 0.5, 0, whiteMat, 'ceiling', true, true);
  // Back wall (z = -2.4)
  addBox(scene, totalW, height, wallT, centerX, height * 0.5, -depth * 0.5 - wallT * 0.5, whiteMat, 'back-wall');
  // Left wall (Red, x = -2.6)
  addBox(scene, wallT, height, depth, -2.6 - wallT * 0.5, height * 0.5, 0, redMat, 'left-red-wall');
  // Right outer wall of Dark Chamber (x = 3.6)
  addBox(scene, wallT, height, depth, 3.6 + wallT * 0.5, height * 0.5, 0, darkChamberMat, 'right-dark-outer-wall');

  // --- THE 8 CM THIN DIVIDER WALL (x = 1.40 .. 1.48) ---
  // Left face faces the lit chamber (vibrant green); right face faces the dark chamber (neutral light grey)
  // Using two thin 4cm slabs back-to-back so both faces have clean distinct materials + normals!
  addBox(scene, 0.04, height, depth, 1.42, height * 0.5, 0, greenMat, 'thin-wall-lit-green');
  addBox(scene, 0.04, height, depth, 1.46, height * 0.5, 0, thinWallDarkSideMat, 'thin-wall-dark-side');

  // --- Lit Chamber Objects ---
  // Classic rotated tall box
  const tallBox = addBox(scene, 1.15, 2.2, 1.15, -1.25, 1.1, -0.75, whiteMat, 'tall-box');
  tallBox.rotation.y = 0.34;

  // Classic rotated short box
  const shortBox = addBox(scene, 1.1, 1.05, 1.1, 0.15, 0.525, 0.35, whiteMat, 'short-box');
  shortBox.rotation.y = -0.32;

  // Blue accent pillar near front-left to add rich chromatic bounce
  addBox(scene, 0.42, 1.4, 0.42, -2.05, 0.7, 1.15, blueAccentMat, 'blue-pillar');

  // Material calibration spheres
  const sphereGeo = new THREE.SphereGeometry(0.36, 40, 28);
  const s1 = new THREE.Mesh(sphereGeo, roughSphereMat);
  s1.name = 'sphere-diffuse';
  s1.position.set(-1.25, 2.2 + 0.36, -0.75);
  s1.castShadow = true;
  s1.receiveShadow = true;
  scene.add(s1);

  const s2 = new THREE.Mesh(sphereGeo, goldSphereMat);
  s2.name = 'sphere-gold';
  s2.position.set(0.15, 1.05 + 0.36, 0.35);
  s2.castShadow = true;
  s2.receiveShadow = true;
  scene.add(s2);

  const s3 = new THREE.Mesh(sphereGeo, chromeSphereMat);
  s3.name = 'sphere-chrome';
  s3.position.set(-0.25, 0.36, -1.25);
  s3.castShadow = true;
  s3.receiveShadow = true;
  scene.add(s3);

  const s4 = new THREE.Mesh(sphereGeo, satinSphereMat);
  s4.name = 'sphere-satin';
  s4.position.set(-1.35, 0.36, 1.05);
  s4.castShadow = true;
  s4.receiveShadow = true;
  scene.add(s4);

  // --- Dark Chamber Reference Objects (should stay near-black!) ---
  const darkBox = addBox(scene, 0.9, 1.3, 0.9, 2.55, 0.65, -0.35, darkChamberMat, 'dark-chamber-box');
  darkBox.rotation.y = 0.4;
  const darkSphere = new THREE.Mesh(sphereGeo, darkChamberMat);
  darkSphere.name = 'dark-chamber-sphere';
  darkSphere.position.set(2.55, 1.3 + 0.36, -0.35);
  darkSphere.castShadow = true;
  darkSphere.receiveShadow = true;
  scene.add(darkSphere);

  // --- Dynamic Moving Blocker Cube (initially parked neatly, orbits when toggled) ---
  const blocker = addBox(scene, 0.55, 0.55, 0.55, -0.6, 2.45, 0.65, blockerMat, 'dynamic-blocker');
  blocker.rotation.set(0.25, 0.4, 0.1);

  // --- Ceiling Area Light Visual + Analytical Point Light ---
  const lightPanel = addBox(scene, 1.2, 0.05, 1.2, -0.6, 3.96, -0.1, emissiveMat, 'ceiling-emissive', false, false);

  const keyLight = new THREE.PointLight(0xffe9c8, 22, 18, 2.0);
  keyLight.name = 'key-light';
  keyLight.position.set(-0.6, 3.68, -0.1);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(1024, 1024);
  keyLight.shadow.bias = -0.0015;
  keyLight.shadow.normalBias = 0.025;
  keyLight.shadow.camera.near = 0.15;
  keyLight.shadow.camera.far = 14;
  scene.add(keyLight);

  const lights: SceneLightDescriptor[] = [
    {
      kind: 'point',
      light: keyLight,
      basePosition: keyLight.position.clone(),
      baseIntensity: keyLight.intensity,
      baseColor: keyLight.color.clone(),
      radius: 0.6,
    },
  ];

  const bounds = new THREE.Box3(new THREE.Vector3(-2.8, -0.2, -2.6), new THREE.Vector3(3.8, 4.2, 2.6));

  const handle: LabSceneHandle = {
    id: 'cornell-torture',
    name: 'Cornell + Thin-Wall Torture Box',
    scene,
    cameraPresets: [
      { name: 'Split Leak View', position: [0.55, 2.05, 6.75], target: [0.55, 1.9, -0.3], fov: 46 },
      { name: 'Lit Room', position: [-0.6, 1.95, 5.1], target: [-0.6, 1.7, -0.4], fov: 45 },
      { name: 'Off-Screen Red', position: [-1.8, 1.7, 2.15], target: [1.35, 1.55, -0.7], fov: 50 },
    ],
    lights,
    leakProbe: {
      litRect: [0.22, 0.35, 0.48, 0.72],
      darkRect: [0.73, 0.35, 0.90, 0.72],
      presetIndex: 0,
    },
    dynamicBlocker: blocker,
    movingLightMesh: lightPanel,
    stepLightBoosted: false,
    bounds,
    update(timeSec, animateLight, animateBlocker) {
      let lightMoved = false;
      let geometryMoved = false;

      if (animateLight) {
        const lx = -0.6 + Math.sin(timeSec * 1.15) * 1.35;
        const lz = -0.1 + Math.cos(timeSec * 0.85) * 1.15;
        const ly = 3.25 + Math.sin(timeSec * 1.7) * 0.45;
        keyLight.position.set(lx, ly, lz);
        lightPanel.position.set(lx, Math.min(3.96, ly + 0.24), lz);
        lightMoved = true;
      }

      if (animateBlocker) {
        blocker.position.set(
          -0.6 + Math.cos(timeSec * 1.4) * 1.15,
          2.25 + Math.sin(timeSec * 2.1) * 0.45,
          0.15 + Math.sin(timeSec * 1.4) * 1.05
        );
        blocker.rotation.y = timeSec * 1.2;
        blocker.rotation.x = timeSec * 0.7;
        blocker.updateMatrixWorld(true);
        geometryMoved = true;
      }

      return { lightMoved, geometryMoved };
    },
    triggerLightStep() {
      handle.stepLightBoosted = !handle.stepLightBoosted;
      if (handle.stepLightBoosted) {
        keyLight.color.setHex(0x88ccff);
        keyLight.intensity = 34;
        emissiveMat.emissive.setHex(0x88ccff);
        emissiveMat.emissiveIntensity = 13.0;
      } else {
        keyLight.color.copy(lights[0].baseColor);
        keyLight.intensity = lights[0].baseIntensity;
        emissiveMat.emissive.setHex(0xffe9c8);
        emissiveMat.emissiveIntensity = 8.5;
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

/**
 * Scene 2: Classic Cornell + Roughness Ramp + Vivid Emissive Orb.
 * Stress-tests multi-bounce color bleed, emissive-only mesh lighting, and glossy reflections.
 */
export function createCornellClassicScene(): LabSceneHandle {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x050609);

  const whiteMat = makeStdMat({ color: 0xe6e2da, roughness: 0.9, metalness: 0.0 });
  const redMat = makeStdMat({ color: 0xe02820, roughness: 0.88, metalness: 0.0 });
  const cyanMat = makeStdMat({ color: 0x1892d6, roughness: 0.88, metalness: 0.0 });
  const floorMat = makeStdMat({ color: 0xd9d4cb, roughness: 0.35, metalness: 0.05 });

  const W = 4.8;
  const H = 4.2;
  const D = 4.8;
  const T = 0.16;

  addBox(scene, W, T, D, 0, -T * 0.5, 0, floorMat, 'floor', false, true);
  addBox(scene, W, T, D, 0, H + T * 0.5, 0, whiteMat, 'ceiling');
  addBox(scene, W, H, T, 0, H * 0.5, -D * 0.5 - T * 0.5, whiteMat, 'back-wall');
  addBox(scene, T, H, D, -W * 0.5 - T * 0.5, H * 0.5, 0, redMat, 'left-red');
  addBox(scene, T, H, D, W * 0.5 + T * 0.5, H * 0.5, 0, cyanMat, 'right-cyan');

  // Pedestal bench for roughness ramp
  addBox(scene, 3.6, 0.5, 0.9, 0, 0.25, -0.9, whiteMat, 'ramp-pedestal');

  // 5 Spheres spanning roughness 0.05 -> 0.95
  const sphereGeo = new THREE.SphereGeometry(0.32, 40, 28);
  const roughnesses = [0.05, 0.22, 0.45, 0.72, 0.95];
  roughnesses.forEach((r, idx) => {
    const x = -1.4 + idx * 0.7;
    const mat = makeStdMat({
      color: idx < 2 ? 0xf5f0e8 : 0xeae5dd,
      roughness: r,
      metalness: idx === 0 ? 1.0 : idx === 1 ? 0.85 : 0.05,
    });
    const sp = new THREE.Mesh(sphereGeo, mat);
    sp.name = `ramp-sphere-${idx}`;
    sp.position.set(x, 0.5 + 0.32, -0.9);
    sp.castShadow = true;
    sp.receiveShadow = true;
    scene.add(sp);
  });

  // Angled matte bounce panel + glossy slab in foreground
  const b1 = addBox(scene, 1.0, 1.6, 0.9, -1.1, 0.8, 0.75, whiteMat, 'left-block');
  b1.rotation.y = 0.45;
  const glossyBoxMat = makeStdMat({ color: 0xf4e4c8, roughness: 0.16, metalness: 0.85 });
  glossyBoxMat.userData.anisotropy = 0.72;
  glossyBoxMat.customProgramCacheKey = () => 'aniso-brass';
  const b2 = addBox(scene, 0.95, 0.95, 0.95, 1.05, 0.475, 0.8, glossyBoxMat, 'right-glossy-block');
  b2.rotation.y = -0.35;

  // Floating glowing emissive magenta/amber orb (pure mesh emissive bounce!)
  const orbMat = makeStdMat({
    color: 0xffd2a0,
    emissive: new THREE.Color(0xff7b29),
    emissiveIntensity: 9.0,
    roughness: 0.2,
  });
  const orb = new THREE.Mesh(new THREE.SphereGeometry(0.28, 32, 24), orbMat);
  orb.name = 'emissive-orb';
  orb.position.set(0.0, 2.15, 0.45);
  scene.add(orb);

  // Ceiling light
  const ceilMat = makeStdMat({
    color: 0xffffff,
    emissive: new THREE.Color(0xfff1dc),
    emissiveIntensity: 7.5,
    roughness: 0.2,
  });
  const lightPanel = addBox(scene, 1.3, 0.05, 1.3, 0, H - 0.04, 0, ceilMat, 'ceiling-light', false, false);

  const keyLight = new THREE.PointLight(0xfff1dc, 24, 20, 2.0);
  keyLight.name = 'key-light';
  keyLight.position.set(0, H - 0.32, 0);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(1024, 1024);
  keyLight.shadow.bias = -0.0015;
  keyLight.shadow.normalBias = 0.025;
  scene.add(keyLight);

  const lights: SceneLightDescriptor[] = [
    {
      kind: 'point',
      light: keyLight,
      basePosition: keyLight.position.clone(),
      baseIntensity: keyLight.intensity,
      baseColor: keyLight.color.clone(),
      radius: 0.65,
    },
  ];

  const handle: LabSceneHandle = {
    id: 'cornell-classic',
    name: 'Cornell Classic + Roughness Ramp',
    scene,
    cameraPresets: [
      { name: 'Front Classic', position: [0, 2.05, 6.2], target: [0, 1.85, -0.2], fov: 45 },
      { name: 'Glossy Ramp', position: [0.3, 1.55, 2.5], target: [0, 0.9, -0.9], fov: 46 },
      { name: 'Off-Screen Walls', position: [-1.4, 1.8, 1.9], target: [1.5, 1.5, -1.0], fov: 50 },
    ],
    lights,
    dynamicBlocker: orb,
    movingLightMesh: lightPanel,
    stepLightBoosted: false,
    bounds: new THREE.Box3(new THREE.Vector3(-2.6, -0.2, -2.6), new THREE.Vector3(2.6, 4.4, 2.6)),
    update(timeSec, animateLight, animateBlocker) {
      let lightMoved = false;
      let geometryMoved = false;
      if (animateLight) {
        const lx = Math.sin(timeSec * 1.1) * 1.4;
        const lz = Math.cos(timeSec * 0.9) * 1.2;
        keyLight.position.set(lx, H - 0.35, lz);
        lightPanel.position.set(lx, H - 0.04, lz);
        lightMoved = true;
      }
      if (animateBlocker) {
        orb.position.set(Math.sin(timeSec * 1.3) * 1.3, 2.15 + Math.cos(timeSec * 2.0) * 0.5, 0.45);
        orb.updateMatrixWorld(true);
        geometryMoved = true;
      }
      return { lightMoved, geometryMoved };
    },
    triggerLightStep() {
      handle.stepLightBoosted = !handle.stepLightBoosted;
      if (handle.stepLightBoosted) {
        keyLight.color.setHex(0xff9966);
        keyLight.intensity = 38;
        ceilMat.emissive.setHex(0xff9966);
      } else {
        keyLight.color.copy(lights[0].baseColor);
        keyLight.intensity = lights[0].baseIntensity;
        ceilMat.emissive.setHex(0xfff1dc);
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
