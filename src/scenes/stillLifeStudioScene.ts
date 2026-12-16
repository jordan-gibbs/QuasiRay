import * as THREE from 'three/webgpu';
import { LabSceneHandle, SceneLightDescriptor } from './sceneTypes';
import { degradeSceneForLowPolyStressTest, enhanceSceneAutoSuperResFast } from '../experiments/gpuTextureUpscaler';
import { loadKitchenWoodenTable, loadStillLifeProp } from './kitchenProps';

/**
 * Scene 12: 4K Organic Still Life on a Rustic Wooden Table in a Sunlit Country Kitchen
 *   - 6 Real Poly Haven CC0 4K Photogrammetry Scans (48,700 Tris total):
 *       * `wooden_table_02`     (4K planked satin walnut farmhouse table, tabletop aligned at exact Y = 0)
 *       * `food_apple_01`       (4K hero waxed crimson apple firmly grounded on the wood planks)
 *       * `food_pomegranate_01` (4K ruby-ochre pomegranate nestled deep inside the carved walnut bowl)
 *       * `food_lime_01`        (4K micro-dimpled green lime resting firmly on its side on the planks)
 *       * `wooden_bowl_01`      (4K hand-carved live-edge dry walnut bowl seated flush past its curved keel)
 *       * `ceramic_vase_02`     (4K hand-thrown matte stoneware clay vase anchoring rear-left)
 *   - The 4K country kitchen HDR panorama faces the pendant lamps.
 */
export async function loadStillLifeStudioScene(): Promise<LabSceneHandle> {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xc8bfb2);
  // The reference tracer uses half this value as its angular disk radius.
  // Match the opening lens's ~0.011 radian blur on the kitchen panorama.
  scene.backgroundBlurriness = 0.022;

  // Uniform real-world tabletop proportions (table 1.65x = 1.87m x 1.16m; fruits/vessels 1.75x)
  const TABLE_SCALE = 1.65;
  const PROP_SCALE = 1.75;
  const APPLE_YAW = 0.59;

  const [woodenTableGroup, appleGroup, pomegranateGroup, limeGroup, woodenBowlGroup, ceramicVaseGroup] =
    await Promise.all([
      loadKitchenWoodenTable(TABLE_SCALE),
      loadStillLifeProp({
        url: '/assets/still_life/food_apple_01/food_apple_01_4k.gltf',
        name: 'still-life-apple',
        scale: PROP_SCALE,
        x: -0.12,
        yBase: 0.0,
        z: 0.18,
        // Rest on the separated lobes of the scanned base.
        rotY: APPLE_YAW,
        rotX: -0.00997,
        rotZ: 0.00356,
        ior: 1.45,
        specularIntensity: 0.90,
        waxVariation: 0.98,
        clearcoat: 0.03,
        clearcoatRoughness: 0.29,
        sss: { profile: 'fruit', weight: 0.38, thickness: 0.14 },
        photometricEnhance: { preset: 'botanical', strength: 0.95 },
      }),
      loadStillLifeProp({
        url: '/assets/still_life/food_pomegranate_01/food_pomegranate_01_4k.gltf',
        name: 'still-life-pomegranate',
        scale: 1.56,
        x: 0.22,
        yBase: 0.021573, // Measured contact with the inner bowl at this scale and tilt.
        z: -0.10,
        rotX: 0.12,
        rotY: -0.485,
        rotZ: -0.16,
        ior: 1.44,
        waxVariation: 0.72,
        specularIntensity: 0.77,
        sss: { profile: 'fruit', weight: 0.28, thickness: 0.18 },
        photometricEnhance: { preset: 'botanical', strength: 0.88 },
      }),
      loadStillLifeProp({
        url: '/assets/still_life/food_lime_01/food_lime_01_4k.gltf',
        name: 'still-life-lime',
        scale: PROP_SCALE,
        x: 0.09,
        yBase: 0.0,
        z: 0.23,
        rotY: -0.45,
        // The rind supports the fruit on its side, clear of the plank.
        rotX: -0.267,
        rotZ: 1.756,
        ior: 1.44,
        waxVariation: 0.20,
        specularIntensity: 0.9,
        sss: { profile: 'fruit', weight: 0.34, thickness: 0.16 },
      }),
      loadStillLifeProp({
        url: '/assets/still_life/wooden_bowl_01/wooden_bowl_01_4k.gltf',
        name: 'still-life-wooden-bowl',
        scale: PROP_SCALE,
        x: 0.22,
        yBase: -0.010,
        z: -0.10,
        rotY: -0.55,
        ior: 1.42,
        specularIntensity: 0.53,
        carvedWood: true,
        photometricEnhance: { preset: 'wood', strength: 0.82 },
      }),
      loadStillLifeProp({
        url: '/assets/still_life/ceramic_vase_02/ceramic_vase_02_4k.gltf',
        name: 'still-life-ceramic-vase',
        scale: PROP_SCALE,
        x: -0.34,
        yBase: -0.005,
        z: -0.22,
        rotY: 0.35,
        ior: 1.42,
        specularIntensity: 0.28, // Authentic raw unglazed matte stoneware clay reflectance (zero plastic rim sheen!)
        photometricEnhance: { preset: 'stone', strength: 0.96 },
      }),
    ]);

  scene.add(woodenTableGroup);
  scene.add(ceramicVaseGroup);
  scene.add(woodenBowlGroup);
  scene.add(pomegranateGroup);
  scene.add(limeGroup);
  scene.add(appleGroup);
  scene.updateMatrixWorld(true);

  const urlQ = typeof window !== 'undefined' ? new URLSearchParams(window.location.search) : null;
  const stressMode = urlQ?.get('stress') ?? null;
  const srOff = urlQ?.get('sr') === 'off';
  if (stressMode === 'lowpoly_off' || stressMode === 'lowpoly_on') {
    const deg = await degradeSceneForLowPolyStressTest(scene, { targetTexSize: 256, keepRatio: 0.10 });
    console.info('[StillLife Stress-Test Degraded]', deg);
    (window as any).__stressStats = deg;
  }
  if (stressMode !== 'lowpoly_off' && !srOff) {
    const sr = await enhanceSceneAutoSuperResFast(scene, {
      strength: stressMode === 'lowpoly_on' ? 1.15 : 1.0,
      maxTotalMegapixels: 112.0,
      maxSize: 4096,
    });
    console.info('[StillLife V26 Native-4K GPU Super-Res]', sr);
    (window as any).__superResStats = sr;
  }

  // Brightest right-hand window of the country kitchen after its quarter turn.
  // The panorama supplies the other windows and skylight. This one panel
  // replaces the old sun so the glint and penumbra share a source.
  const keyLight = new THREE.RectAreaLight(0xfff8f0, 8.5, 0.73, 1.56);
  keyLight.name = 'kitchen-window';
  keyLight.position.set(0.95060, 0.28629, -0.12000).normalize().multiplyScalar(2.8);
  const aimWindow = () => {
    keyLight.lookAt(0, 0, 0);
    keyLight.updateMatrixWorld(true);
  };
  aimWindow();
  scene.add(keyLight);
  const lights: SceneLightDescriptor[] = [{
    kind: 'rect',
    light: keyLight,
    basePosition: keyLight.position.clone(),
    baseIntensity: keyLight.intensity,
    baseColor: keyLight.color.clone(),
    radius: Math.sqrt(keyLight.width * keyLight.height / Math.PI),
  }];

  scene.updateMatrixWorld(true);
  const bounds = new THREE.Box3(
    new THREE.Vector3(-1.35, -1.4, -1.0),
    new THREE.Vector3(1.35, 0.95, 1.0)
  );

  const handle: LabSceneHandle = {
    id: 'still-life-studio',
    name: '4K Apple & Kitchen Table Still Life',
    trackEnvironmentReflections: true,
    previewExposureEV: 0.34,
    scene,
    cameraPresets: [
      {
        name: 'Kitchen Table',
        position: [0.19, 0.36, 1.29],
        target: [-0.03, 0.205, -0.01],
        fov: 34.5,
        lens: { radius: 0.0038, focusOffset: 0.213 },
      },
      {
        name: '4K Apple Macro',
        position: [-0.04, 0.17, 0.68],
        target: [-0.10, 0.075, 0.18],
        fov: 32,
        lens: { radius: 0.00165, focusOffset: 0.055 },
      },
      {
        name: 'Bowl & Pomegranate',
        position: [0.38, 0.34, 0.62],
        target: [0.16, 0.10, -0.10],
        fov: 34,
        lens: { radius: 0.0025, focusOffset: 0.069 },
      },
      {
        name: 'Tabletop High',
        position: [-0.46, 0.66, 1.16],
        target: [-0.02, 0.12, 0.0],
        fov: 36,
        lens: { radius: 0.0032, focusOffset: 0.104 },
      },
    ],
    lights,
    dynamicBlocker: appleGroup,
    stepLightBoosted: false,
    bounds,
    update(timeSec: number, animateLight: boolean, animateBlocker: boolean) {
      let lightMoved = false;
      let geometryMoved = false;

      if (animateLight) {
        const swing = Math.sin(timeSec * 0.62) * 0.78;
        keyLight.position.copy(lights[0].basePosition).applyAxisAngle(scene.up, swing);
        aimWindow();
        lightMoved = true;
      }

      if (animateBlocker) {
        appleGroup.rotation.y = APPLE_YAW + timeSec * 0.55;
        appleGroup.updateMatrixWorld(true);
        geometryMoved = true;
      }

      return { lightMoved, geometryMoved };
    },
    triggerLightStep() {
      handle.stepLightBoosted = !handle.stepLightBoosted;
      if (handle.stepLightBoosted) {
        keyLight.color.setHex(0xffd292);
        keyLight.intensity = lights[0].baseIntensity * 1.45;
        keyLight.position.set(-2.2, 1.3, 1.2);
      } else {
        keyLight.color.copy(lights[0].baseColor);
        keyLight.intensity = lights[0].baseIntensity;
        keyLight.position.copy(lights[0].basePosition);
      }
      aimWindow();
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
