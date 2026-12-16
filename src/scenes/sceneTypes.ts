import * as THREE from 'three/webgpu';

export interface CameraPreset {
  name: string;
  position: [number, number, number];
  target: [number, number, number];
  fov?: number;
  /** Optional lens in scene units. Positive offset focuses in front of the orbit target. */
  lens?: { radius: number; focusOffset: number };
}

export interface LeakProbeConfig {
  /** Normalized screen-space rectangle [x0, y0, x1, y1] in [0,1] for the dark chamber */
  darkRect: [number, number, number, number];
  /** Normalized screen-space rectangle [x0, y0, x1, y1] in [0,1] for the lit chamber */
  litRect: [number, number, number, number];
  /** Only measure when using camera preset index 0 (split overview) */
  presetIndex: number;
}

export interface SceneLightDescriptor {
  kind: 'point' | 'directional' | 'spot' | 'rect';
  light: THREE.Light;
  basePosition: THREE.Vector3;
  baseIntensity: number;
  baseColor: THREE.Color;
  radius: number;
  /** Optional shadow emitter radius in radians for a distant source or scene units for a point. */
  shadowRadius?: number;
}

export interface InteriorApertureDescriptor {
  /** Conservative interior room AABB min [x, y, z] — only rays originating strictly inside [roomMin, roomMax] are tested */
  roomMin: [number, number, number];
  /** Conservative interior room AABB max [x, y, z] */
  roomMax: [number, number, number];
  /** Window opening plane coordinate on the negative-X wall (x = planeX) */
  planeX: number;
  /** Opening bounds in Y and Z: [minY, maxY, minZ, maxZ] with conservative safety margin */
  boundsYZ: [number, number, number, number];
}

export interface LabSceneHandle {
  id: string;
  name: string;
  scene: THREE.Scene;
  cameraPresets: CameraPreset[];
  lights: SceneLightDescriptor[];
  leakProbe?: LeakProbeConfig;
  /** Track moving HDR environment reflections on rough glossy surfaces. */
  trackEnvironmentReflections?: boolean;
  /** Optional exposure compensation in stops for the live ACES preview. */
  previewExposureEV?: number;
  /** Optional single-window enclosed-room aperture for conservative exterior shadow/HDRI ray early rejection */
  interiorAperture?: InteriorApertureDescriptor;
  /** Optional dynamic blocker mesh (or array of up to 15 moving rigid roots) for live zero-rebuild TLAS refit */
  dynamicBlocker?: THREE.Object3D;
  dynamicBlockers?: THREE.Object3D[];
  /** Emissive mesh representing primary area light, synced with animated light */
  movingLightMesh?: THREE.Mesh;
  /** Step-light toggle state for measuring temporal response lag */
  stepLightBoosted: boolean;
  /** World bounding box of renderable geometry */
  bounds: THREE.Box3;
  /** Update animated elements per frame. Returns true if lights or dynamic meshes moved. */
  update: (timeSec: number, animateLight: boolean, animateBlocker: boolean) => {
    lightMoved: boolean;
    geometryMoved: boolean;
  };
  /** Instantly toggle a dramatic step change in light intensity/color for lag benchmarking */
  triggerLightStep: () => void;
  /** Clean up GPU geometry/material/textures */
  dispose: () => void;
}
