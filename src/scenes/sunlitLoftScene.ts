import * as THREE from 'three/webgpu';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { LabSceneHandle, SceneLightDescriptor } from './sceneTypes';
import { TextureEnhancePreset } from '../experiments/textureEnhancer';
import { enhanceSceneAutoSuperResFast } from '../experiments/gpuTextureUpscaler';

const gltfLoader = new GLTFLoader();
const texLoader = new THREE.TextureLoader();

function setupTilingTexture(
  tex: THREE.Texture,
  repeatX: number,
  repeatY: number,
  isSrgb: boolean
): THREE.Texture {
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(repeatX, repeatY);
  tex.colorSpace = isSrgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  tex.anisotropy = 16;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Transforms fabric_pattern_07 into an organic hand-loomed Belgian bouclé / oatmeal wool rug:
 * removes the repetitive tartan/plaid grid bands while preserving crisp woven yarn micro-grain!
 */
function makeOatmealWoolTexture(srcTex: THREE.Texture): THREE.CanvasTexture | null {
  const img: any = srcTex.image;
  if (!img) return null;
  const w = Math.min(img.naturalWidth || img.width || 0, 1024);
  const h = Math.min(img.naturalHeight || img.height || 0, 1024);
  if (w <= 4 || h <= 4) return null;

  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;
  ctx.drawImage(img, 0, 0, w, h);
  const id = ctx.getImageData(0, 0, w, h);
  const d = id.data;

  // Subtract row/column plaid stripes so only organic woven yarn fiber detail remains!
  const rowMean = new Float32Array(h);
  const colMean = new Float32Array(w);
  let globalMean = 0;
  for (let y = 0; y < h; y++) {
    let rs = 0;
    for (let x = 0; x < w; x++) {
      const idx = (y * w + x) * 4;
      const lum = (0.2126 * d[idx] + 0.7152 * d[idx + 1] + 0.0722 * d[idx + 2]) / 255.0;
      rs += lum;
      colMean[x] += lum;
    }
    rowMean[y] = rs / w;
    globalMean += rowMean[y];
  }
  globalMean /= h;
  for (let x = 0; x < w; x++) colMean[x] /= h;

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = (y * w + x) * 4;
      const lum = (0.2126 * d[idx] + 0.7152 * d[idx + 1] + 0.0722 * d[idx + 2]) / 255.0;
      const highFreq = lum - rowMean[y] - colMean[x] + globalMean;
      // Subtle organic wool tuft clouding (zero plaid grid!)
      const tuft = Math.sin(x * 0.055 + y * 0.03) * 0.012 + Math.cos(y * 0.048 - x * 0.025) * 0.010;
      const v = Math.max(0.66, Math.min(0.90, 0.79 + highFreq * 0.55 + tuft));
      d[idx] = Math.max(0, Math.min(255, Math.round(v * 1.018 * 255)));
      d[idx + 1] = Math.max(0, Math.min(255, Math.round(v * 0.992 * 255)));
      d[idx + 2] = Math.max(0, Math.min(255, Math.round(v * 0.942 * 255)));
    }
  }
  ctx.putImageData(id, 0, 0);
  const out = new THREE.CanvasTexture(canvas);
  out.colorSpace = THREE.SRGBColorSpace;
  out.wrapS = THREE.RepeatWrapping;
  out.wrapT = THREE.RepeatWrapping;
  out.repeat.set(3.8, 2.8);
  out.anisotropy = 16;
  out.minFilter = THREE.LinearMipmapLinearFilter;
  out.magFilter = THREE.LinearFilter;
  out.needsUpdate = true;
  return out;
}

/** Keep the 2K trowel marks and pores registered to the measured normal and roughness maps. */
function makeSunlitPlasterTexture(srcTex: THREE.Texture): THREE.CanvasTexture | null {
  const img = srcTex.image as HTMLImageElement | HTMLCanvasElement | ImageBitmap;
  if (!img) return null;
  const width = 'naturalWidth' in img ? img.naturalWidth : img.width;
  const height = 'naturalHeight' in img ? img.naturalHeight : img.height;
  if (!width || !height) return null;

  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;
  ctx.drawImage(img, 0, 0);
  const id = ctx.getImageData(0, 0, canvas.width, canvas.height);
  const d = id.data;
  for (let i = 0; i < d.length; i += 4) {
    // Recenter this scan (mean sRGB 171/163/160) around warm limewash. Compress
    // its few very dark stains so they don't read as repeating black specks.
    const luma = 0.2126 * d[i] + 0.7152 * d[i + 1] + 0.0722 * d[i + 2];
    const tone = 232 + 0.68 * Math.max(-28, luma - 164);
    d[i] = tone + 2 + 0.28 * (d[i] - luma - 7);
    d[i + 1] = tone + 0.28 * (d[i + 1] - luma + 1);
    d[i + 2] = tone - 5 + 0.28 * (d[i + 2] - luma + 4);
  }
  ctx.putImageData(id, 0, 0);
  return new THREE.CanvasTexture(canvas);
}

/** The window piers, apron and header share one wall-space UV grid. Keep the
 * BoxGeometry face orientation so tangent-space normals also work on reveals. */
function projectPlasterUVs(geo: THREE.BoxGeometry, x: number, y: number, z: number): void {
  const tileMeters = 3.45;
  const { position, normal, uv } = geo.attributes;
  for (let i = 0; i < position.count; i++) {
    const nx = normal.getX(i), ny = normal.getY(i), nz = normal.getZ(i);
    const wx = position.getX(i) + x;
    const wy = position.getY(i) + y;
    const wz = position.getZ(i) + z;
    const u = nx ? -nx * wz : nz ? nz * wx : wx;
    const v = ny ? -ny * wz : wy;
    uv.setXY(i, 1 + u / tileMeters, 0.2 + v / tileMeters);
  }
}

/**
 * Remaps the vintage sofa's fabric upholstery into luminous Belgian warm-cream linen
 * while keeping its carved espresso-walnut wooden frame rich and dark (breaks brown-on-brown monotony!).
 */
/**
 * Softens loud red/yellow chevron throw pillow fabric into serene Milanese muted terracotta,
 * warm taupe, and oatmeal jacquard while keeping 100% of its woven textile texture intact!
 */
function softenPillowPalette(root: THREE.Object3D, tracked: THREE.Texture[]): void {
  root.traverse((obj) => {
    if (!(obj as THREE.Mesh).isMesh) return;
    const mesh = obj as THREE.Mesh;
    const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
    for (const rawMat of mats) {
      const m = rawMat as any;
      if (!m || !m.map || !m.map.image) continue;
      const img = m.map.image;
      const w = Math.min(img.naturalWidth || img.width || 0, 1024);
      const h = Math.min(img.naturalHeight || img.height || 0, 1024);
      if (w <= 4 || h <= 4) continue;
      const canvas = document.createElement('canvas');
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext('2d');
      if (!ctx) continue;
      ctx.drawImage(img, 0, 0, w, h);
      const id = ctx.getImageData(0, 0, w, h);
      const d = id.data;
      for (let i = 0; i < d.length; i += 4) {
        const r = d[i] / 255, g = d[i + 1] / 255, b = d[i + 2] / 255;
        const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        // Blend 68% toward warm linen-taupe luminance + gentle terracotta-ochre weave accent
        const mr = lum * 0.96 + 0.04;
        const mg = lum * 0.91 + 0.03;
        const mb = lum * 0.83 + 0.02;
        const nr = Math.min(1, r * 0.30 + mr * 0.70 + 0.08);
        const ng = Math.min(1, g * 0.26 + mg * 0.74 + 0.07);
        const nb = Math.min(1, b * 0.22 + mb * 0.78 + 0.06);
        d[i] = Math.round(nr * 255);
        d[i + 1] = Math.round(ng * 255);
        d[i + 2] = Math.round(nb * 255);
      }
      ctx.putImageData(id, 0, 0);
      const out = new THREE.CanvasTexture(canvas);
      out.colorSpace = THREE.SRGBColorSpace;
      out.flipY = m.map.flipY;
      out.wrapS = m.map.wrapS;
      out.wrapT = m.map.wrapT;
      out.anisotropy = 16;
      out.minFilter = THREE.LinearMipmapLinearFilter;
      out.magFilter = THREE.LinearFilter;
      out.needsUpdate = true;
      tracked.push(out);
      m.map = out;
      m.needsUpdate = true;
    }
  });
}

function lightenSofaFabricKeepWood(root: THREE.Object3D, tracked: THREE.Texture[]): void {
  root.traverse((obj) => {
    if (!(obj as THREE.Mesh).isMesh) return;
    const mesh = obj as THREE.Mesh;
    const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
    for (const rawMat of mats) {
      const m = rawMat as any;
      if (!m || !m.map || !m.map.image) continue;
      const img = m.map.image;
      const w = Math.min(img.naturalWidth || img.width || 0, 1024);
      const h = Math.min(img.naturalHeight || img.height || 0, 1024);
      if (w <= 4 || h <= 4) continue;
      const canvas = document.createElement('canvas');
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext('2d');
      if (!ctx) continue;
      ctx.drawImage(img, 0, 0, w, h);
      const id = ctx.getImageData(0, 0, w, h);
      const d = id.data;
      for (let i = 0; i < d.length; i += 4) {
        const r = d[i] / 255, g = d[i + 1] / 255, b = d[i + 2] / 255;
        const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        // Dark carved wood trim stays rich dark walnut; fabric cushions lift smoothly into warm ivory-linen!
        const fabricMask = Math.max(0, Math.min(1, (lum - 0.16) / 0.14));
        if (fabricMask > 0.01) {
          const v = 0.74 + (lum - 0.36) * 0.38;
          const tr = Math.max(0, Math.min(1, v * 1.015));
          const tg = Math.max(0, Math.min(1, v * 0.992));
          const tb = Math.max(0, Math.min(1, v * 0.945));
          d[i] = Math.round((r * (1 - fabricMask) + tr * fabricMask) * 255);
          d[i + 1] = Math.round((g * (1 - fabricMask) + tg * fabricMask) * 255);
          d[i + 2] = Math.round((b * (1 - fabricMask) + tb * fabricMask) * 255);
        }
      }
      ctx.putImageData(id, 0, 0);
      const out = new THREE.CanvasTexture(canvas);
      out.colorSpace = THREE.SRGBColorSpace;
      out.flipY = m.map.flipY;
      out.wrapS = m.map.wrapS;
      out.wrapT = m.map.wrapT;
      out.anisotropy = 16;
      out.minFilter = THREE.LinearMipmapLinearFilter;
      out.magFilter = THREE.LinearFilter;
      out.needsUpdate = true;
      tracked.push(out);
      m.map = out;
      m.needsUpdate = true;
    }
  });
}

/**
 * Generates a realistic floor-to-ceiling pleated sheer linen curtain panel (organic vertical drapery folds)
 */
function createPleatedCurtainGeometry(width: number, height: number, depthAmp: number): THREE.BufferGeometry {
  const segX = 28;
  const segY = 12;
  const geo = new THREE.PlaneGeometry(width, height, segX, segY);
  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const u = (x / width) + 0.5; // 0..1
    const v = (y / height) + 0.5; // 0 (bottom) .. 1 (top)
    // Deep organic curtain pleats that flare softly toward the floor
    const flare = 1.0 + (1.0 - v) * 0.28;
    const pleat =
      Math.sin(u * Math.PI * 7.0) * depthAmp * flare +
      Math.sin(u * Math.PI * 14.0 + 0.9) * (depthAmp * 0.24);
    const sway = Math.sin(v * Math.PI) * 0.015;
    pos.setZ(i, pleat + sway);
  }
  geo.computeVertexNormals();
  geo.computeTangents();
  return geo;
}

function tuneLoadedModelMaterials(
  root: THREE.Object3D,
  opts: {
    sssLeaves?: boolean;
    sss?: { profile: 'fruit' | 'marble'; weight: number; thickness: number };
    lampEmissive?: boolean;
    leicaGlass?: boolean;
    fabricSheen?: number;
    photometricEnhance?: { preset: TextureEnhancePreset; strength?: number };
    microDetail?: { strength: number; scale: number };
  } = {}
): void {
  const visited = new Set<THREE.Material>();
  root.traverse((obj) => {
    if (!(obj as THREE.Mesh).isMesh) return;
    const mesh = obj as THREE.Mesh;
    mesh.castShadow = true;
    mesh.receiveShadow = true;

    const g = mesh.geometry;
    if (g && !g.attributes.normal) g.computeVertexNormals();
    if (g && g.index && g.attributes.position && g.attributes.normal && g.attributes.uv && !g.attributes.tangent) {
      g.computeTangents();
    }
    if (g && g.attributes.tangent) {
      const tan = g.attributes.tangent;
      const arr = tan.array as Float32Array;
      for (let i = 0; i < arr.length; i += 4) {
        const tx = arr[i], ty = arr[i + 1], tz = arr[i + 2], tw = arr[i + 3];
        const l2 = tx * tx + ty * ty + tz * tz;
        if (!Number.isFinite(l2) || l2 < 1e-6 || !Number.isFinite(tw)) {
          arr[i] = 1; arr[i + 1] = 0; arr[i + 2] = 0; arr[i + 3] = 1;
        }
      }
      tan.needsUpdate = true;
    }

    const processMat = (rawMat: THREE.Material): THREE.Material => {
      if (!rawMat || visited.has(rawMat)) return rawMat;
      let outMat: THREE.Material = rawMat;
      const matName = String((rawMat as any).name || '').toLowerCase();

      if (
        opts.fabricSheen &&
        opts.fabricSheen > 0 &&
        (rawMat as any).isMeshStandardMaterial &&
        !(rawMat as any).isMeshPhysicalMaterial &&
        !matName.includes('wood') &&
        !matName.includes('leg') &&
        !matName.includes('metal')
      ) {
        const src = rawMat as THREE.MeshStandardMaterial;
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
          roughness: Math.max(0.75, src.roughness),
          metalness: src.metalness,
          side: src.side,
          sheen: opts.fabricSheen,
          sheenRoughness: 0.72,
          sheenColor: new THREE.Color(0xf4efe8),
        });
        src.dispose();
        outMat = phys;
      }

      visited.add(outMat);
      const m = outMat as any;

      for (const k of ['map', 'normalMap', 'roughnessMap', 'metalnessMap', 'aoMap', 'emissiveMap']) {
        const t: THREE.Texture | null | undefined = m[k];
        if (t && t.isTexture) {
          t.anisotropy = 16;
          t.minFilter = THREE.LinearMipmapLinearFilter;
          t.magFilter = THREE.LinearFilter;
          t.needsUpdate = true;
        }
      }

      if (opts.sssLeaves && (matName.includes('leaf') || matName.includes('leaves') || matName.includes('foliage'))) {
        m.side = THREE.DoubleSide;
        m.roughness = Math.max(0.32, Math.min(0.62, m.roughness ?? 0.44));
        m.userData.sss = { profile: 'foliage', weight: 0.82, thickness: 0.24 };
      }

      if (opts.sss) {
        m.userData.sss = opts.sss;
      }

      if (opts.lampEmissive && (matName.includes('light') || matName.includes('bulb'))) {
        m.color = new THREE.Color(0xfff4df);
        m.emissive = new THREE.Color(0xffbe6b);
        m.emissiveIntensity = 24.0;
        m.roughness = 0.12;
        m.metalness = 0.0;
        // Analytical PointLight already illuminates the room smoothly -> skip redundant hidden-bulb Emissive RIS!
        m.userData.skipEmissiveNEE = true;
      }

      if (opts.leicaGlass && matName.includes('lens') && !matName.includes('body')) {
        m.transmission = 1.0;
        m.ior = 1.52;
        m.roughness = 0.02;
        m.metalness = 0.0;
        m.thickness = 0.03;
        if (m.color) m.color.setRGB(0.92, 0.95, 0.98);
      }

      if (opts.microDetail && !matName.includes('glass') && !matName.includes('lens') && !matName.includes('light')) {
        m.userData.microDetail = opts.microDetail;
      }

      if (opts.photometricEnhance && !matName.includes('glass') && !matName.includes('lens') && !matName.includes('light')) {
        m.userData.v25PreferredPreset = opts.photometricEnhance.preset;
      }

      m.needsUpdate = true;
      return outMat;
    };

    if (Array.isArray(mesh.material)) {
      mesh.material = mesh.material.map(processMat);
    } else if (mesh.material) {
      mesh.material = processMat(mesh.material);
    }
  });
}

function seatObjectOnY(obj: THREE.Object3D, targetY: number, targetX: number, targetZ: number, sink = 0.0): THREE.Box3 {
  obj.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(obj);
  const center = box.getCenter(new THREE.Vector3());
  obj.position.set(
    obj.position.x + (targetX - center.x),
    obj.position.y + (targetY - box.min.y - sink),
    obj.position.z + (targetZ - center.z)
  );
  obj.updateMatrixWorld(true);
  return new THREE.Box3().setFromObject(obj);
}

/**
 * Scene 10: Milanese Sunlit Architectural Loft — Architectural Digest Real-World Interior Showcase
 *   - Airy Venetian warm-ivory limewash plaster walls with Haussmann recessed boiserie moldings,
 *     chair-rail ledge, tall sculpted baseboards, stepped ceiling cornice, and warm oak ceiling beams
 *   - Floor-to-ceiling bronze-steel atelier windows (3.5m × 2.58m) with deep 32cm beveled reveal,
 *     honed Carrara marble windowsill, and pleated sheer linen drapes framing golden afternoon sunbeams
 *   - Real CC0 Poly Haven 2K/4K furniture & gallery props:
 *       * Modern Linen Sofa (`Sofa_01`), Mid-Century Walnut & Cognac Leather Lounge Chair,
 *         Mid-Century Oak Credenza Sideboard (`modern_wooden_cabinet`), Modern Coffee Table (`modern_coffee_table_01`)
 *       * AI-enhanced 4K Carrara Marble Bust, 4K Leica M2 Rangefinder, 4K White Stoneware & Hammered Brass Vessels,
 *         4K Carved Walnut Bowl with SSS Red Apple & Pomegranate, Transmissive Glass Wine Bottles,
 *         Backlit Potted Botanical Plant (leaf SSS), Glowing 2600K Architect Desk Lamp, & Gilded Oil Painting!
 */
export async function loadSunlitLoftScene(): Promise<LabSceneHandle> {
  const loftUrlQ = typeof window !== 'undefined' ? new URLSearchParams(window.location.search) : null;
  const wineStudy = loftUrlQ?.get('study') === 'wine';
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xd2e3f4);

  const loadedTextures: THREE.Texture[] = [];
  const trackTex = (t: THREE.Texture, rx: number, ry: number, srgb: boolean): THREE.Texture => {
    setupTilingTexture(t, rx, ry, srgb);
    loadedTextures.push(t);
    return t;
  };

  // 1. Stream all 2K/4K architectural textures & real Poly Haven photogrammetry models in parallel
  const [
    woodDiff, woodNor, woodRough,
    plasterDiff, plasterNor, plasterRough,
    rugDiff, rugNor, rugRough,
    marbleDiff, marbleNor, marbleRough,
    sofaGltf,
    cabinetGltf,
    coffeeTableGltf,
    chairGltf,
    plantGltf,
    booksGltf,
    appleGltf,
    pomegranateGltf,
    bowlGltf,
    frameGltf,
    lampGltf,
    wineGltf,
    marbleBustGltf,
    stonewareVaseGltf,
    brassVaseGltf,
    leicaGltf,
    mirrorGltf,
    ceilingLampGltf,
    pillowsGltf,
    teaSetGltf,
  ] = await Promise.all([
    texLoader.loadAsync('/assets/sunlit_loft/textures/wood_floor/Diffuse.jpg'),
    texLoader.loadAsync('/assets/sunlit_loft/textures/wood_floor/nor_gl.jpg'),
    texLoader.loadAsync('/assets/sunlit_loft/textures/wood_floor/Rough.jpg'),
    texLoader.loadAsync('/assets/sunlit_loft/textures/painted_plaster_wall/Diffuse.jpg'),
    texLoader.loadAsync('/assets/sunlit_loft/textures/painted_plaster_wall/nor_gl.jpg'),
    texLoader.loadAsync('/assets/sunlit_loft/textures/painted_plaster_wall/Rough.jpg'),
    texLoader.loadAsync('/assets/sunlit_loft/textures/fabric_pattern_07/Diffuse.jpg'),
    texLoader.loadAsync('/assets/sunlit_loft/textures/fabric_pattern_07/nor_gl.jpg'),
    texLoader.loadAsync('/assets/sunlit_loft/textures/fabric_pattern_07/Rough.jpg'),
    texLoader.loadAsync('/assets/marble/Marble012_2K-JPG_Color.jpg'),
    texLoader.loadAsync('/assets/marble/Marble012_2K-JPG_NormalGL.jpg'),
    texLoader.loadAsync('/assets/marble/Marble012_2K-JPG_Roughness.jpg'),
    gltfLoader.loadAsync('/assets/sunlit_loft/Sofa_01/Sofa_01_2k.gltf'),
    gltfLoader.loadAsync('/assets/sunlit_loft/modern_wooden_cabinet/modern_wooden_cabinet_2k.gltf'),
    gltfLoader.loadAsync('/assets/sunlit_loft/modern_coffee_table_01/modern_coffee_table_01_2k.gltf'),
    gltfLoader.loadAsync('/assets/sunlit_loft/mid_century_lounge_chair/mid_century_lounge_chair_2k.gltf'),
    gltfLoader.loadAsync('/assets/sunlit_loft/potted_plant_02/potted_plant_02_2k.gltf'),
    gltfLoader.loadAsync('/assets/sunlit_loft/book_encyclopedia_set_01/book_encyclopedia_set_01_2k.gltf'),
    gltfLoader.loadAsync('/assets/still_life/food_apple_01/food_apple_01_4k.gltf'),
    gltfLoader.loadAsync('/assets/still_life/food_pomegranate_01/food_pomegranate_01_4k.gltf'),
    gltfLoader.loadAsync('/assets/still_life/wooden_bowl_01/wooden_bowl_01_4k.gltf'),
    gltfLoader.loadAsync('/assets/sunlit_loft/fancy_picture_frame_01/fancy_picture_frame_01_2k.gltf'),
    gltfLoader.loadAsync('/assets/sunlit_loft/desk_lamp_arm_01/desk_lamp_arm_01_2k.gltf'),
    gltfLoader.loadAsync('/assets/sunlit_loft/wine_bottles_01/wine_bottles_01_1k.gltf'),
    gltfLoader.loadAsync('/assets/photoscans/marble_bust_01/marble_bust_01_4k.gltf'),
    gltfLoader.loadAsync('/assets/still_life/ceramic_vase_02/ceramic_vase_02_4k.gltf'),
    gltfLoader.loadAsync('/assets/photoscans/brass_vase_01/brass_vase_01_4k.gltf'),
    gltfLoader.loadAsync('/assets/photoscans/Camera_01/Camera_01_4k.gltf'),
    gltfLoader.loadAsync('/assets/sunlit_loft/ornate_mirror_01/ornate_mirror_01_2k.gltf'),
    gltfLoader.loadAsync('/assets/sunlit_loft/modern_ceiling_lamp_01/modern_ceiling_lamp_01_2k.gltf'),
    gltfLoader.loadAsync('/assets/sunlit_loft/throw_pillows_01/throw_pillows_01_2k.gltf'),
    gltfLoader.loadAsync('/assets/sunlit_loft/tea_set_01/tea_set_01_1k.gltf'),
  ]);

  // 2. Milanese / Parisian Architectural Shell (X in [-2.75, +2.95], Y in [0, 3.25], Z in [-2.55, +2.85])
  const xMin = -2.75;
  const xMax = 2.95;
  const zMin = -2.55;
  const zMax = 2.85;
  const roomH = 3.25;
  const roomW = xMax - xMin; // 5.70 m
  const roomD = zMax - zMin; // 5.40 m
  const cx = (xMin + xMax) * 0.5; // +0.10
  const cz = (zMin + zMax) * 0.5; // +0.15

  const floorMat = new THREE.MeshPhysicalMaterial({
    name: 'loft-honey-oak-floor',
    color: new THREE.Color(0xffffff),
    map: trackTex(woodDiff, 3.1, 3.0, true),
    normalMap: trackTex(woodNor, 3.1, 3.0, false),
    normalScale: new THREE.Vector2(0.75, 0.75),
    roughnessMap: trackTex(woodRough, 3.1, 3.0, false),
    roughness: 0.60, // Satin hand-oiled European oak catches soft glowing reflections of the atelier window!
    metalness: 0.0,
    ior: 1.48,
    specularIntensity: 0.82,
    clearcoat: 0.14,
    clearcoatRoughness: 0.26,
  });

  const plasterMat = new THREE.MeshStandardMaterial({
    name: 'loft-venetian-limewash',
    color: new THREE.Color(0xfdfbf7),
    map: trackTex(makeSunlitPlasterTexture(plasterDiff) ?? plasterDiff, 1, 1, true),
    normalMap: trackTex(plasterNor, 1, 1, false),
    normalScale: new THREE.Vector2(0.32, 0.32),
    roughnessMap: trackTex(plasterRough, 1, 1, false),
    roughness: 0.93,
    metalness: 0.0,
  });
  // Preserve this matched scan instead of synthesizing additional grain or relief.
  plasterMat.userData.skipSuperRes = true;

  // Architectural chalk-matte painted boiserie trim & baseboard material (ultra-matte eggshell kills sparkling edge dashes!)
  const boiserieMat = new THREE.MeshPhysicalMaterial({
    name: 'loft-boiserie-matte-alabaster',
    color: new THREE.Color(0xf6f3ee),
    roughness: 0.94,
    metalness: 0.0,
    specularIntensity: 0.06,
  });

  const ceilingMat = new THREE.MeshStandardMaterial({
    name: 'loft-gallery-ceiling',
    color: new THREE.Color(0xf9f7f2),
    roughness: 0.95,
    metalness: 0.0,
  });

  const beamOakMat = new THREE.MeshStandardMaterial({
    name: 'loft-architectural-oak-beam',
    color: new THREE.Color(0x9a7a5c),
    map: trackTex(woodDiff.clone(), 1.8, 0.4, true),
    normalMap: trackTex(woodNor.clone(), 1.8, 0.4, false),
    normalScale: new THREE.Vector2(0.6, 0.6),
    roughness: 0.68,
    metalness: 0.0,
  });

  const marbleSillMat = new THREE.MeshPhysicalMaterial({
    name: 'loft-carrara-windowsill',
    color: new THREE.Color(0xf5f3ef),
    map: trackTex(marbleDiff, 2.4, 0.5, true),
    normalMap: trackTex(marbleNor, 2.4, 0.5, false),
    normalScale: new THREE.Vector2(0.35, 0.35),
    roughnessMap: trackTex(marbleRough, 2.4, 0.5, false),
    roughness: 0.34,
    metalness: 0.0,
    ior: 1.49,
    clearcoat: 0.14,
    clearcoatRoughness: 0.18,
  });

  const steelMullionMat = new THREE.MeshStandardMaterial({
    name: 'loft-atelier-bronze-steel',
    color: new THREE.Color(0x1f2022),
    roughness: 0.32,
    metalness: 0.82,
  });

  const oatmealRugTex = makeOatmealWoolTexture(rugDiff);
  if (oatmealRugTex) loadedTextures.push(oatmealRugTex);
  const rugMat = new THREE.MeshPhysicalMaterial({
    name: 'loft-oatmeal-wool-rug',
    color: new THREE.Color(0xf2ece2),
    map: oatmealRugTex ?? trackTex(rugDiff, 4.2, 3.2, true),
    normalMap: trackTex(rugNor, 4.5, 3.4, false),
    normalScale: new THREE.Vector2(0.55, 0.55),
    roughnessMap: trackTex(rugRough, 4.5, 3.4, false),
    roughness: 0.96,
    metalness: 0.0,
    sheen: 0.44,
    sheenRoughness: 0.76,
    sheenColor: new THREE.Color(0xfaf5ec),
  });

  const linenDrapeMat = new THREE.MeshPhysicalMaterial({
    name: 'loft-sheer-linen-drape',
    color: new THREE.Color(0xf4efe6),
    roughness: 0.90,
    metalness: 0.0,
    sheen: 0.52,
    sheenRoughness: 0.72,
    sheenColor: new THREE.Color(0xfffaf0),
    side: THREE.DoubleSide,
  });
  linenDrapeMat.userData.sss = { profile: 'fabric', weight: 0.45, thickness: 0.18 };

  const addBox = (
    name: string,
    w: number,
    h: number,
    d: number,
    x: number,
    y: number,
    z: number,
    mat: THREE.Material,
    cast = true
  ): THREE.Mesh => {
    const geo = new THREE.BoxGeometry(w, h, d);
    if (mat === plasterMat) projectPlasterUVs(geo, x, y, z);
    geo.computeTangents();
    const mesh = new THREE.Mesh(geo, mat);
    mesh.name = name;
    mesh.position.set(x, y, z);
    mesh.castShadow = cast;
    mesh.receiveShadow = true;
    scene.add(mesh);
    return mesh;
  };

  // Floor & Ceiling thick slabs (zero light leaks!)
  addBox('loft-floor', roomW + 0.5, 0.18, roomD + 0.5, cx, -0.09, cz, floorMat, false);
  addBox('loft-ceiling', roomW + 0.5, 0.20, roomD + 0.5, cx, roomH + 0.10, cz, ceilingMat, true);

  // Back wall (-Z), Right wall (+X), Front return wall (+Z behind camera for true enclosed GI!)
  addBox('loft-back-wall', roomW + 0.5, roomH + 0.2, 0.24, cx, roomH * 0.5, zMin - 0.12, plasterMat);
  addBox('loft-right-wall', 0.24, roomH + 0.2, roomD + 0.5, xMax + 0.12, roomH * 0.5, cz, plasterMat);
  addBox('loft-front-wall', roomW + 0.5, roomH + 0.2, 0.24, cx, roomH * 0.5, zMax + 0.12, plasterMat);

  // Architectural Oak Ceiling Beams (3 beams running along X -> rich ceiling GI rhythm)
  for (let i = 0; i < 3; i++) {
    const bz = -1.65 + i * 1.65;
    addBox(`loft-ceiling-beam-${i}`, roomW, 0.14, 0.14, cx, roomH - 0.07, bz, beamOakMat, true);
  }

  // Tall 15cm Sculpted Baseboards + Chair Rail + Stepped Crown Cornice Molding
  // V52.1 Embed back face 6mm INTO wall (zero coplanar Z-fighting!) and terminate right-wall trim cleanly against back-wall trim!
  const addTrimStripZ = (name: string, x0: number, x1: number, y: number, h: number, d: number) => {
    const dExt = d + 0.006;
    addBox(name, x1 - x0, h, dExt, (x0 + x1) * 0.5, y, zMin + d * 0.5 - 0.003, boiserieMat, false);
  };
  const addTrimStripX = (name: string, z0: number, z1: number, y: number, h: number, w: number, atXMax: boolean) => {
    const wExt = w + 0.006;
    const px = atXMax ? xMax - w * 0.5 + 0.003 : xMin + w * 0.5 - 0.003;
    addBox(name, wExt, h, z1 - z0, px, y, (z0 + z1) * 0.5, boiserieMat, false);
  };

  // Perimeter baseboards (15cm tall + 2cm top bevel cap; clean mitered stop at back-right corner -> zero Z-fighting!)
  addTrimStripZ('baseboard-back', xMin, xMax, 0.075, 0.15, 0.020);
  addTrimStripZ('baseboard-back-cap', xMin, xMax, 0.154, 0.014, 0.024);
  addTrimStripX('baseboard-right', zMin + 0.020, zMax, 0.075, 0.15, 0.020, true);
  addTrimStripX('baseboard-right-cap', zMin + 0.024, zMax, 0.154, 0.014, 0.024, true);
  addTrimStripX('baseboard-left', zMin + 0.020, zMax, 0.075, 0.15, 0.008, false);

  // Horizontal chair rail along back & right walls at y = 0.88m
  addTrimStripZ('chairrail-back', xMin, xMax, 0.88, 0.036, 0.028);
  addTrimStripX('chairrail-right', zMin + 0.028, zMax, 0.88, 0.036, 0.028, true);

  // 2-tier stepped ceiling crown cornice along back, right, and left walls (clean corner stop -> zero Z-fighting!)
  addTrimStripZ('cornice-back-a', xMin, xMax, roomH - 0.04, 0.08, 0.065);
  addTrimStripZ('cornice-back-b', xMin, xMax, roomH - 0.10, 0.045, 0.035);
  addTrimStripX('cornice-right-a', zMin + 0.065, zMax, roomH - 0.04, 0.08, 0.065, true);
  addTrimStripX('cornice-right-b', zMin + 0.035, zMax, roomH - 0.10, 0.045, 0.035, true);
  addTrimStripX('cornice-left-a', zMin + 0.065, zMax, roomH - 0.04, 0.08, 0.065, false);

  // A continuous mitered frame catches the light on the bevel. With square
  // strips the visible return is often narrower than a single GI sample.
  const addBoiseriePanel = (
    tag: string, u0: number, u1: number, y0: number, y1: number, rightWall = false
  ) => {
    const width = 0.036, bevel = 0.006;
    const rect = (inset: number) => {
      const x = (u1 - u0) * 0.5 - inset;
      const y = (y1 - y0) * 0.5 - inset;
      return [
        new THREE.Vector2(-x, -y), new THREE.Vector2(-x, y),
        new THREE.Vector2(x, y), new THREE.Vector2(x, -y),
      ];
    };
    const shape = new THREE.Shape(rect(bevel));
    shape.holes.push(new THREE.Path(rect(width - bevel).reverse()));
    const geometry = new THREE.ExtrudeGeometry(shape, {
      depth: 0.002, bevelEnabled: true, bevelThickness: 0.019, bevelSize: bevel, bevelSegments: 1,
    });
    const mesh = new THREE.Mesh(geometry, boiserieMat);
    mesh.name = tag;
    mesh.receiveShadow = true;
    const u = (u0 + u1) * 0.5, y = (y0 + y1) * 0.5;
    // Start the slope 1 mm inside the plaster to avoid coincident faces.
    if (rightWall) {
      mesh.rotation.y = -Math.PI / 2;
      mesh.position.set(xMax + 0.003, y, u);
    } else {
      mesh.position.set(u, y, zMin - 0.003);
    }
    scene.add(mesh);
  };
  const backBays: [number, number][] = [
    [-2.42, -1.04], // Left gallery bay
    [-0.86, 1.06],  // Center focal bay (frames gilded painting + credenza + marble bust!)
    [1.24, 2.66],   // Right bay
  ];
  backBays.forEach(([bx0, bx1], idx) => {
    addBoiseriePanel(`boiserie-back-up-${idx}`, bx0, bx1, 1.04, 2.94);
    addBoiseriePanel(`boiserie-back-lo-${idx}`, bx0, bx1, 0.26, 0.76);
  });

  const rightBays: [number, number][] = [
    [-2.20, -1.15],
    [-0.95, 0.45],
    [0.65, 1.95],
  ];
  rightBays.forEach(([rz0, rz1], idx) => {
    addBoiseriePanel(`boiserie-right-up-${idx}`, rz0, rz1, 1.04, 2.94, true);
    addBoiseriePanel(`boiserie-right-lo-${idx}`, rz0, rz1, 0.26, 0.76, true);
  });

  // Left Floor-to-Ceiling Atelier Window Wall (x = xMin = -2.75) with deep 32cm architectural reveal!
  // Generous 3.50m × 2.58m opening floods the entire room with luminous Kloofendal sky + golden afternoon sun!
  const winZ0 = -1.95;
  const winZ1 = 1.55;
  const winY0 = 0.38;
  const winY1 = 2.96;
  const wallT = 0.32;
  const wallX = xMin - wallT * 0.5;

  addBox('loft-win-apron', wallT, winY0 + 0.06, roomD + 0.5, wallX, (winY0 - 0.06) * 0.5, cz, plasterMat);
  addBox('loft-win-header', wallT, roomH - winY1 + 0.14, roomD + 0.5, wallX, (winY1 + roomH + 0.14) * 0.5, cz, plasterMat);
  const backPierD = winZ0 - (zMin - 0.25);
  addBox('loft-win-pier-back', wallT, winY1 - winY0, backPierD, wallX, (winY0 + winY1) * 0.5, zMin - 0.25 + backPierD * 0.5, plasterMat);
  const frontPierD = (zMax + 0.25) - winZ1;
  addBox('loft-win-pier-front', wallT, winY1 - winY0, frontPierD, wallX, (winY0 + winY1) * 0.5, winZ1 + frontPierD * 0.5, plasterMat);

  // Honed Carrara Marble Windowsill + Slender Bronze-Steel Parisian Atelier Mullion Grid (4 cols × 3 rows)
  const winW = winZ1 - winZ0;
  const winH = winY1 - winY0;
  const winCz = (winZ0 + winZ1) * 0.5;
  const winCy = (winY0 + winY1) * 0.5;
  addBox('loft-carrara-windowsill', 0.38, 0.044, winW + 0.14, xMin - 0.13, winY0 - 0.012, winCz, marbleSillMat);

  const mullX = xMin - 0.14;
  addBox('loft-win-frame-top', 0.075, 0.052, winW, mullX, winY1 - 0.026, winCz, steelMullionMat);
  addBox('loft-win-frame-bot', 0.075, 0.046, winW, mullX, winY0 + 0.023, winCz, steelMullionMat);
  addBox('loft-win-frame-l', 0.075, winH, 0.052, mullX, winCy, winZ0 + 0.026, steelMullionMat);
  addBox('loft-win-frame-r', 0.075, winH, 0.052, mullX, winCy, winZ1 - 0.026, steelMullionMat);
  // 3 slender vertical mullions + 2 horizontal transoms -> crisp architectural window-grid sunbeams!
  for (let i = 1; i <= 3; i++) {
    addBox(`loft-mullion-v${i}`, 0.055, winH, 0.036, mullX, winCy, winZ0 + (winW * i) / 4, steelMullionMat);
  }
  addBox('loft-mullion-h1', 0.055, 0.036, winW, mullX, winY0 + winH * 0.35, winCz, steelMullionMat);
  addBox('loft-mullion-h2', 0.055, 0.036, winW, mullX, winY0 + winH * 0.72, winCz, steelMullionMat);

  // Subtle bronze curtain rod + floor-to-ceiling sheer pleated linen side drapes framing the window
  addBox('loft-curtain-rod', 0.022, 0.022, winW + 0.72, xMin + 0.08, winY1 + 0.09, winCz, steelMullionMat, false);
  const drapeGeo = createPleatedCurtainGeometry(0.56, winY1 + 0.07, 0.042);
  const drapeBack = new THREE.Mesh(drapeGeo, linenDrapeMat);
  drapeBack.name = 'loft-linen-drape-back';
  drapeBack.rotation.y = Math.PI * 0.5;
  drapeBack.position.set(xMin + 0.085, (winY1 + 0.07) * 0.5 + 0.01, winZ0 - 0.14);
  drapeBack.castShadow = true;
  drapeBack.receiveShadow = true;
  scene.add(drapeBack);

  const drapeFront = new THREE.Mesh(drapeGeo, linenDrapeMat);
  drapeFront.name = 'loft-linen-drape-front';
  drapeFront.rotation.y = Math.PI * 0.5;
  drapeFront.position.set(xMin + 0.085, (winY1 + 0.07) * 0.5 + 0.01, winZ1 + 0.02);
  drapeFront.castShadow = true;
  drapeFront.receiveShadow = true;
  scene.add(drapeFront);

  // 2b. Parisian / Milanese Exterior Stone Balcony, Wrought-Iron Balustrade & Textured Sunlit Courtyard Facade!
  const balconyStoneMat = new THREE.MeshStandardMaterial({
    name: 'ext-limestone-balcony',
    color: new THREE.Color(0xdfd6c7),
    map: trackTex(plasterDiff.clone(), 3.0, 1.0, true),
    normalMap: trackTex(plasterNor.clone(), 3.0, 1.0, false),
    normalScale: new THREE.Vector2(0.45, 0.45),
    roughness: 0.88,
    metalness: 0.0,
  });
  const ironBalustradeMat = new THREE.MeshStandardMaterial({
    name: 'ext-parisian-wrought-iron',
    color: new THREE.Color(0x1b1c1e),
    roughness: 0.38,
    metalness: 0.78,
  });
  const terracottaMat = new THREE.MeshStandardMaterial({
    name: 'ext-terracotta-planter',
    color: new THREE.Color(0xa66b52),
    map: trackTex(plasterDiff.clone(), 2.0, 1.0, true),
    normalMap: trackTex(plasterNor.clone(), 2.0, 1.0, false),
    normalScale: new THREE.Vector2(0.55, 0.55),
    roughness: 0.86,
    metalness: 0.0,
  });
  const milanFacadeMat = new THREE.MeshStandardMaterial({
    name: 'ext-milanese-stucco-facade',
    color: new THREE.Color(0xebdcc3), // Sunlit Brera Milan Venetian stucco facade with real plaster relief!
    map: trackTex(plasterDiff.clone(), 6.0, 2.5, true),
    normalMap: trackTex(plasterNor.clone(), 6.0, 2.5, false),
    normalScale: new THREE.Vector2(0.55, 0.55),
    roughness: 0.90,
    metalness: 0.0,
  });
  const milanShutterMat = new THREE.MeshStandardMaterial({
    name: 'ext-milanese-shutter-green',
    color: new THREE.Color(0x4a584b), // Muted weathered sage-olive Italian wooden shutters
    normalMap: trackTex(woodNor.clone(), 0.8, 2.0, false),
    normalScale: new THREE.Vector2(0.45, 0.45),
    roughness: 0.82,
    metalness: 0.0,
  });
  const milanWindowGlassMat = new THREE.MeshStandardMaterial({
    name: 'ext-milanese-window-recess',
    color: new THREE.Color(0x0d131a),
    roughness: 0.08,
    metalness: 0.35,
  });

  // Limestone balcony deck + coping plinths outside the atelier window (x = -2.92 .. -4.08)
  const balcSpan = winW + 0.85;
  addBox('ext-balcony-slab', 1.18, 0.24, balcSpan, xMin - 0.88, 0.24, winCz, balconyStoneMat, false);
  const railX = xMin - 1.24;
  const railZ0 = winZ0 - 0.30;
  const railZ1 = winZ1 + 0.30;
  const railSpan = railZ1 - railZ0;
  // Parisian wrought-iron balustrade (handrail + lower rail + decorative top frieze + 19 vertical pickets)
  addBox('ext-rail-top', 0.044, 0.032, railSpan, railX, 1.26, winCz, ironBalustradeMat, false);
  addBox('ext-rail-frieze', 0.026, 0.020, railSpan, railX, 1.12, winCz, ironBalustradeMat, false);
  addBox('ext-rail-bot', 0.030, 0.024, railSpan, railX, 0.42, winCz, ironBalustradeMat, false);
  const numPickets = 19;
  for (let i = 0; i <= numPickets; i++) {
    const pz = railZ0 + (railSpan * i) / numPickets;
    const isPost = i === 0 || i === numPickets || i === 6 || i === 13;
    const thick = isPost ? 0.034 : 0.017;
    addBox(`ext-picket-${i}`, thick, 0.88, thick, railX, 0.82, pz, ironBalustradeMat, false);
  }
  // Sculpted limestone end-piers anchoring the wrought-iron railing
  addBox('ext-balc-pier-back', 0.22, 0.96, 0.22, railX, 0.82, railZ0 - 0.08, balconyStoneMat, false);
  addBox('ext-balc-pier-front', 0.22, 0.96, 0.22, railX, 0.82, railZ1 + 0.08, balconyStoneMat, false);
  // Two sunlit weathered-terracotta balcony planters with sculpted architectural top rim collars!
  addBox('ext-planter-trough-a', 0.34, 0.34, 0.80, xMin - 0.86, 0.53, 0.72, terracottaMat, false);
  addBox('ext-planter-rim-a', 0.39, 0.045, 0.85, xMin - 0.86, 0.70, 0.72, terracottaMat, false);
  addBox('ext-planter-trough-b', 0.34, 0.34, 0.80, xMin - 0.86, 0.53, -1.18, terracottaMat, false);
  addBox('ext-planter-rim-b', 0.39, 0.045, 0.85, xMin - 0.86, 0.70, -1.18, terracottaMat, false);

  // Opposite Milanese Neoclassical Courtyard Building (x = -12.8m, top y = 4.05m -> clears sunbeam by >0.8m!)
  const oppX = -12.8;
  addBox('ext-milan-facade', 0.50, 5.2, 16.0, oppX, 1.45, 0.0, milanFacadeMat, false);
  addBox('ext-milan-cornice-top', 0.78, 0.24, 16.2, oppX + 0.14, 4.02, 0.0, balconyStoneMat, false);
  addBox('ext-milan-stringcourse', 0.62, 0.14, 16.2, oppX + 0.08, 1.38, 0.0, balconyStoneMat, false);
  // 4 neoclassical Milanese courtyard windows with stone surrounds, dark glossy glass, crisp mullions & Italian shutters
  for (let i = 0; i < 4; i++) {
    const wz = -4.2 + i * 2.85;
    addBox(`ext-milan-win-glass-${i}`, 0.12, 1.68, 1.05, oppX + 0.24, 2.55, wz, milanWindowGlassMat, false);
    addBox(`ext-milan-win-mull-v-${i}`, 0.15, 1.68, 0.045, oppX + 0.27, 2.55, wz, balconyStoneMat, false);
    addBox(`ext-milan-win-mull-h-${i}`, 0.15, 0.045, 1.05, oppX + 0.27, 2.72, wz, balconyStoneMat, false);
    addBox(`ext-milan-win-lintel-${i}`, 0.26, 0.14, 1.34, oppX + 0.31, 3.45, wz, balconyStoneMat, false);
    addBox(`ext-milan-win-sill-${i}`, 0.26, 0.10, 1.26, oppX + 0.31, 1.66, wz, balconyStoneMat, false);
    addBox(`ext-milan-shutter-l-${i}`, 0.08, 1.66, 0.44, oppX + 0.29, 2.55, wz - 0.77, milanShutterMat, false);
    addBox(`ext-milan-shutter-r-${i}`, 0.08, 1.66, 0.44, oppX + 0.29, 2.55, wz + 0.77, milanShutterMat, false);
  }

  // Plush Creamy-Oatmeal Woven Wool Area Rug anchoring the living room seating zone
  addBox('loft-oatmeal-area-rug', 3.45, 0.014, 2.55, 0.42, 0.007, -0.35, rugMat, false);
  const rugTopY = 0.014;

  // 3. Curated Real-World Poly Haven 2K/4K Furniture & Editorial Gallery Staging

  // 3a. Mid-Century Oak Credenza Sideboard (`modern_wooden_cabinet`) flush along the back boiserie wall
  const cabinetModel = cabinetGltf.scene;
  cabinetModel.name = 'loft-oak-credenza';
  tuneLoadedModelMaterials(cabinetModel, {
    photometricEnhance: { preset: 'wood', strength: 0.70 },
    microDetail: { strength: 0.22, scale: 18.0 },
  });
  cabinetModel.scale.setScalar(0.95);
  scene.add(cabinetModel);
  const cabBox = seatObjectOnY(cabinetModel, 0.0005, 0.10, zMin + 0.40);
  const cabTopY = cabBox.max.y;

  // 3b. Designer Living Room Sofa (`Sofa_01`) + Real Sculpted Throw Pillows (`throw_pillows_01`)!
  const sofaGroup = new THREE.Group();
  sofaGroup.name = 'loft-designer-sofa-group';
  const sofaModel = sofaGltf.scene;
  sofaModel.name = 'loft-designer-sofa';
  lightenSofaFabricKeepWood(sofaModel, loadedTextures);
  tuneLoadedModelMaterials(sofaModel, { fabricSheen: 0.50, microDetail: { strength: 0.24, scale: 22.0 } });
  sofaModel.scale.setScalar(1.16);
  sofaGroup.add(sofaModel);
  sofaGroup.rotation.y = -Math.PI * 0.50; // Faces -X toward sunlit atelier window & coffee table
  scene.add(sofaGroup);
  const sofaBox = seatObjectOnY(sofaGroup, rugTopY, 2.02, -0.52);

  // Real Poly Haven sculpted throw pillows softened into serene Milanese oatmeal-terracotta jacquard!
  const pillowsRoot = pillowsGltf.scene;
  pillowsRoot.name = 'loft-sofa-throw-pillows';
  softenPillowPalette(pillowsRoot, loadedTextures);
  tuneLoadedModelMaterials(pillowsRoot, { fabricSheen: 0.52, microDetail: { strength: 0.28, scale: 24.0 } });
  pillowsRoot.scale.setScalar(0.95);
  pillowsRoot.rotation.set(0.08, -Math.PI * 0.50, 0.0);
  scene.add(pillowsRoot);
  seatObjectOnY(pillowsRoot, sofaBox.min.y + 0.44, 2.04, -0.54, 0.02);

  // 3c. Mid-Century Walnut & Cognac Leather Lounge Chair angled cleanly in the afternoon window shaft (never blocks bust!)
  const chairGroup = new THREE.Group();
  chairGroup.name = 'loft-lounge-chair-group';
  const chairModel = chairGltf.scene;
  chairModel.name = 'loft-lounge-chair';
  tuneLoadedModelMaterials(chairModel, { microDetail: { strength: 0.25, scale: 20.0 } });
  chairGroup.add(chairModel);
  chairGroup.rotation.y = 1.05; // Faces +X toward coffee table & sofa, clear of credenza sightlines!
  scene.add(chairGroup);
  seatObjectOnY(chairGroup, rugTopY, -1.12, -0.22);

  // 3d. Modern Architectural Coffee Table (`modern_coffee_table_01`) centered on the oatmeal rug
  const coffeeTableModel = coffeeTableGltf.scene;
  coffeeTableModel.name = 'loft-modern-coffee-table';
  tuneLoadedModelMaterials(coffeeTableModel, {
    photometricEnhance: { preset: 'wood', strength: 0.72 },
    microDetail: { strength: 0.22, scale: 20.0 },
  });
  coffeeTableModel.scale.setScalar(1.08);
  coffeeTableModel.rotation.y = 0.04;
  scene.add(coffeeTableModel);
  const coffeeBox = seatObjectOnY(coffeeTableModel, rugTopY, 0.56, -0.28);
  const coffeeTopY = coffeeBox.max.y;

  // 3e. Backlit Potted Botanical Plant (`potted_plant_02`) in the golden window corner + sunlit balcony greenery!
  const plantModel = plantGltf.scene;
  plantModel.name = 'loft-potted-plant';
  tuneLoadedModelMaterials(plantModel, { sssLeaves: true });
  plantModel.scale.setScalar(1.38);
  plantModel.rotation.y = 0.62;
  scene.add(plantModel);
  seatObjectOnY(plantModel, 0.0005, -2.02, -1.78);

  // Clone ONLY the 10.6K-tri leafy crowns onto the sunlit Parisian exterior balcony planters (saves 108K pot tris!)
  const makeBalconyLeaves = (name: string, scale: number, rotY: number, zPos: number): THREE.Object3D => {
    const clone = plantModel.clone(true);
    clone.name = name;
    const toRemove: THREE.Object3D[] = [];
    clone.traverse((child) => {
      if ((child as THREE.Mesh).isMesh) {
        const mat: any = (child as THREE.Mesh).material;
        const mn = String(mat?.name || '').toLowerCase();
        if (!mn.includes('leaf') && !mn.includes('leaves')) {
          toRemove.push(child);
        }
      }
    });
    for (const r of toRemove) r.parent?.remove(r);
    clone.scale.setScalar(scale);
    clone.rotation.y = rotY;
    scene.add(clone);
    seatObjectOnY(clone, 0.64, xMin - 0.86, zPos, 0.04);
    return clone;
  };
  const balconyFoliageA = makeBalconyLeaves('ext-balcony-plant-a', 1.78, 2.1, 0.72);
  const balconyFoliageB = makeBalconyLeaves('ext-balcony-plant-b', 1.64, -0.8, -1.18);

  // 3f. Gilded Landscape Oil Painting (`fancy_picture_frame_01`) commanding the central boiserie bay!
  const frameModel = frameGltf.scene;
  frameModel.name = 'loft-wall-picture-frame';
  tuneLoadedModelMaterials(frameModel);
  frameModel.scale.setScalar(1.68);
  scene.add(frameModel);
  frameModel.updateMatrixWorld(true);
  const frameBox = new THREE.Box3().setFromObject(frameModel);
  const frameCenter = frameBox.getCenter(new THREE.Vector3());
  frameModel.position.set(
    0.10 - frameCenter.x,
    1.94 - frameCenter.y,
    (zMin + 0.012) - frameBox.min.z
  );
  frameModel.updateMatrixWorld(true);

  // 3f-2. Antique Gilded Wall Mirror (`ornate_mirror_01`) + Mathematically Flat Optical Crystal Mirror Glass
  //       Replaces wavy antique bump glass with a distortion-free arched optical mirror pane (1-ray exact reflection!)
  const mirrorModel = mirrorGltf.scene;
  mirrorModel.name = 'loft-ornate-gilded-mirror';
  tuneLoadedModelMaterials(mirrorModel);
  mirrorModel.scale.setScalar(1.52);
  scene.add(mirrorModel);
  mirrorModel.updateMatrixWorld(true);
  const mirBox = new THREE.Box3().setFromObject(mirrorModel);
  const mirCenter = mirBox.getCenter(new THREE.Vector3());
  mirrorModel.position.set(
    -1.73 - mirCenter.x,
    1.94 - mirCenter.y,
    (zMin + 0.012) - mirBox.min.z
  );
  mirrorModel.updateMatrixWorld(true);

  const mirHalfW = 0.285;
  const mirBotY = -0.495;
  const mirSpringY = 0.130;
  const archShape = new THREE.Shape();
  archShape.moveTo(-mirHalfW, mirBotY);
  archShape.lineTo(mirHalfW, mirBotY);
  archShape.lineTo(mirHalfW, mirSpringY);
  archShape.absarc(0, mirSpringY, mirHalfW, 0, Math.PI, false);
  archShape.lineTo(-mirHalfW, mirBotY);
  const mirrorGlassGeo = new THREE.ShapeGeometry(archShape, 32);
  const mirrorGlassMat = new THREE.MeshPhysicalMaterial({
    name: 'loft-optical-crystal-mirror',
    color: new THREE.Color(0xe6e4de),
    roughness: 0.04,
    metalness: 1.0,
  });
  const mirrorGlassPane = new THREE.Mesh(mirrorGlassGeo, mirrorGlassMat);
  mirrorGlassPane.name = 'loft-optical-mirror-pane';
  mirrorGlassPane.position.set(-1.73, 1.94, zMin + 0.035);
  mirrorGlassPane.castShadow = false;
  mirrorGlassPane.receiveShadow = false;
  scene.add(mirrorGlassPane);

  // 3f-3. Architectural Pendant Ceiling Lamp (`modern_ceiling_lamp_01`) suspended cleanly from the central oak beam
  const ceilingLamp = ceilingLampGltf.scene;
  ceilingLamp.name = 'loft-pendant-ceiling-lamp';
  ceilingLamp.traverse((obj) => {
    if (!(obj as THREE.Mesh).isMesh) return;
    const mesh = obj as THREE.Mesh;
    const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
    for (const rawMat of mats) {
      const m = rawMat as any;
      if (!m) continue;
      const mn = String(m.name || '').toLowerCase();
      if (mn.includes('glass') || mn.includes('globe')) {
        // Warm frosted opal-glass architectural pendant diffuser (zero coplanar glass ray cost & zero redundant RIS!)
        m.transmission = 0.0;
        m.color = new THREE.Color(0xfff6e8);
        m.emissive = new THREE.Color(0xffdba8);
        m.emissiveIntensity = 1.1;
        m.roughness = 0.24;
        m.metalness = 0.0;
        m.userData.skipEmissiveNEE = true;
        m.needsUpdate = true;
      }
    }
  });
  tuneLoadedModelMaterials(ceilingLamp);
  ceilingLamp.scale.setScalar(1.18);
  scene.add(ceilingLamp);
  seatObjectOnY(ceilingLamp, 2.62, 0.10, -0.55);
  addBox('loft-pendant-stem', 0.015, 0.42, 0.015, 0.10, 3.04, -0.55, steelMullionMat, false);

  // 3g. Credenza Hero — AI-Enhanced 4K Carrara Marble Bust (`marble_bust_01_4k`) catching grazing window sunlight!
  const marbleBust = marbleBustGltf.scene;
  marbleBust.name = 'loft-carrara-marble-bust';
  tuneLoadedModelMaterials(marbleBust, {
    photometricEnhance: { preset: 'marble', strength: 1.15 },
    sss: { profile: 'marble', weight: 0.16, thickness: 0.68 },
    microDetail: { strength: 0.50, scale: 26.0 },
  });
  marbleBust.scale.setScalar(1.22);
  marbleBust.rotation.y = 0.34;
  scene.add(marbleBust);
  seatObjectOnY(marbleBust, cabTopY, -0.58, zMin + 0.42, 0.001);

  // 3h. Credenza — 4K Hand-Thrown Stoneware Ceramic Vase + 4K Hammered Brass Vessel
  const stonewareVase = stonewareVaseGltf.scene;
  stonewareVase.name = 'loft-stoneware-vase';
  tuneLoadedModelMaterials(stonewareVase, {
    photometricEnhance: { preset: 'stone', strength: 0.90 },
    microDetail: { strength: 0.35, scale: 26.0 },
  });
  stonewareVase.scale.setScalar(1.12);
  stonewareVase.rotation.y = 0.45;
  scene.add(stonewareVase);
  seatObjectOnY(stonewareVase, cabTopY, 0.56, zMin + 0.34, 0.001);

  const brassVase = brassVaseGltf.scene;
  brassVase.name = 'loft-brass-vase';
  tuneLoadedModelMaterials(brassVase, {
    photometricEnhance: { preset: 'metal', strength: 0.72 },
    microDetail: { strength: 0.22, scale: 30.0 },
  });
  brassVase.scale.setScalar(0.56);
  brassVase.rotation.y = -0.35;
  scene.add(brassVase);
  seatObjectOnY(brassVase, cabTopY, 0.80, zMin + 0.47, 0.001);

  // 3i. Credenza — Articulated Architect Desk Lamp (`desk_lamp_arm_01`) casting warm 2600K tungsten glow!
  const lampModel = lampGltf.scene;
  lampModel.name = 'loft-architect-lamp';
  tuneLoadedModelMaterials(lampModel, { lampEmissive: true });
  lampModel.scale.setScalar(0.92);
  lampModel.rotation.y = 2.25; // Aims warm brass shade forward-left over credenza & vases (blocks sideways back-wall glare!)
  scene.add(lampModel);
  lampModel.updateMatrixWorld(true);
  // Positioned on the right credenza so the brass shade glows down onto the vases & oak top (zero sideways wall streaks!)
  lampModel.position.set(1.06, cabTopY + 0.004, cabBox.min.z + 0.24);
  lampModel.updateMatrixWorld(true);

  // V52.5 Exact raycast-verified inside-shade bulb position from desk_lamp_arm_01_2k.gltf:
  // Blocks 100% of sideways/upward back-wall & boiserie rays with the real 3D BVH4 brass shade, open downward onto credenza!
  const localLightTip = new THREE.Vector3(-0.010, 0.642, -0.180);
  const worldLampLightPos = localLightTip.clone().applyMatrix4(lampModel.matrixWorld);

  // 3j. Credenza — Curated Stack of 6 Vintage Encyclopedia Books (`book_encyclopedia_set_01`)
  const booksRoot = booksGltf.scene;
  booksRoot.name = 'loft-vintage-books';
  const toRemoveBooks: THREE.Object3D[] = [];
  booksRoot.traverse((child) => {
    if (child !== booksRoot && child.name && /book\d+/i.test(child.name)) {
      const m = child.name.match(/book(\d+)/i);
      const idx = m ? parseInt(m[1], 10) : 99;
      if (idx > 6) toRemoveBooks.push(child);
    }
  });
  for (const r of toRemoveBooks) r.parent?.remove(r);
  tuneLoadedModelMaterials(booksRoot, { microDetail: { strength: 0.28, scale: 28.0 } });
  booksRoot.rotation.y = 0.14;
  scene.add(booksRoot);
  seatObjectOnY(booksRoot, cabTopY, 0.02, zMin + 0.41, 0.0005);

  // 3k. Coffee Table Vignette — 4K Leica M2 Rangefinder (`Camera_01_4k`)
  const leicaGroup = new THREE.Group();
  leicaGroup.name = 'loft-leica-m2';
  const leicaModel = leicaGltf.scene;
  tuneLoadedModelMaterials(leicaModel, { leicaGlass: true, microDetail: { strength: 0.24, scale: 28.0 } });
  leicaModel.scale.setScalar(1.02);
  leicaGroup.add(leicaModel);
  leicaGroup.rotation.y = -0.78;
  scene.add(leicaGroup);
  seatObjectOnY(leicaGroup, coffeeTopY, 0.58, 0.06, 0.0005);

  // 3l. Coffee Table Vignette — 4K Carved Walnut Bowl + 4K Red Apple & Pomegranate (Waxy Fruit SSS!)
  const bowlModel = bowlGltf.scene;
  bowlModel.name = 'loft-walnut-bowl';
  tuneLoadedModelMaterials(bowlModel, { photometricEnhance: { preset: 'wood', strength: 0.85 } });
  bowlModel.scale.setScalar(1.18);
  bowlModel.rotation.y = -0.45;
  scene.add(bowlModel);
  seatObjectOnY(bowlModel, coffeeTopY, 0.48, -0.40, 0.004);

  const appleModel = appleGltf.scene;
  appleModel.name = 'loft-red-apple';
  tuneLoadedModelMaterials(appleModel, { sss: { profile: 'fruit', weight: 0.38, thickness: 0.14 } });
  appleModel.scale.setScalar(1.15);
  appleModel.rotation.set(0.05, 0.85, -0.06);
  scene.add(appleModel);
  seatObjectOnY(appleModel, coffeeTopY + 0.009, 0.44, -0.37, 0.003);

  const pomModel = pomegranateGltf.scene;
  pomModel.name = 'loft-pomegranate';
  tuneLoadedModelMaterials(pomModel, { sss: { profile: 'fruit', weight: 0.28, thickness: 0.18 } });
  pomModel.scale.setScalar(1.04);
  pomModel.rotation.set(0.12, -0.4, -0.14);
  scene.add(pomModel);
  seatObjectOnY(pomModel, coffeeTopY + 0.011, 0.54, -0.45, 0.003);

  // Preserve the asset's separate glass, liquid, label and cork meshes.
  const wineRoot = wineGltf.scene;
  wineRoot.name = 'loft-wine-bottles';
  const removeWine: THREE.Object3D[] = [];
  wineRoot.traverse((child) => {
    if (child.name === 'wine_bottles_01_burgundy' || child.name === 'wine_bottles_01_champagne') {
      removeWine.push(child);
    } else if (child.name === 'wine_bottles_01_bordeaux') {
      child.position.set(0.095, 0.0, -0.05);
      child.rotation.y = 0.45;
    } else if (child.name === 'wine_bottles_01_alsace') {
      child.position.set(0.0, 0.0, 0.0);
      child.rotation.y = -0.25;
    }
  });
  for (const r of removeWine) r.parent?.remove(r);
  const glassMaterials = new Set<THREE.MeshPhysicalMaterial>();
  wineRoot.traverse((obj) => {
    if (!(obj as THREE.Mesh).isMesh) return;
    const mesh = obj as THREE.Mesh;
    const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
    for (const m of mats) {
      if (!(m instanceof THREE.MeshPhysicalMaterial) || m.transmission <= 0 || glassMaterials.has(m)) continue;
      glassMaterials.add(m);
      const liquid = m.name.includes('_wine_');
      m.ior = liquid ? 1.34 : 1.52;
      m.metalness = 0;
      m.roughness = liquid ? 0.025 : 0.075;
      m.thickness = liquid ? 0.065 : 0.0025;
      if (liquid) {
        // Apply the source wine color over distance, not once per interface.
        m.attenuationColor.copy(m.color);
        m.attenuationDistance = m.name.endsWith('_red') ? 0.012 : 0.018;
        m.color.set(0xffffff);
      }
    }
  });
  tuneLoadedModelMaterials(wineRoot);
  wineRoot.rotation.y = 0.22;
  scene.add(wineRoot);
  seatObjectOnY(wineRoot, coffeeTopY, 0.64, -0.74, 0.0005);

  // 3n. Coffee Table Vignette — Porcelain Espresso Cup & Saucer (`tea_set_01`, pruned cleanly to 2 pieces!)
  const teaRoot = teaSetGltf.scene;
  teaRoot.name = 'loft-espresso-cup-set';
  const keepTea = new Set(['tea_set_01_cup_small_01', 'tea_set_01_saucer_circular_03']);
  const removeTea: THREE.Object3D[] = [];
  teaRoot.traverse((child) => {
    if (child !== teaRoot && child.name && !keepTea.has(child.name)) {
      removeTea.push(child);
    }
  });
  for (const r of removeTea) r.parent?.remove(r);
  teaRoot.traverse((child) => {
    if (child.name === 'tea_set_01_saucer_circular_03') {
      child.position.set(0, 0, 0);
    } else if (child.name === 'tea_set_01_cup_small_01') {
      child.position.set(0, 0.012, 0);
      child.rotation.y = 0.85;
    }
  });
  tuneLoadedModelMaterials(teaRoot);
  teaRoot.scale.setScalar(1.06);
  scene.add(teaRoot);
  seatObjectOnY(teaRoot, coffeeTopY, 0.72, -0.22, 0.0005);

  // 4. Dual-Temperature Architectural Digest Lighting:
  //    Light 0: Crisp 5000K Golden-Afternoon Sun pouring low & diagonally through the tall 4x3 bronze atelier window
  //             (clears opposite Milanese courtyard facade cleanly & slashes rich window-grid beams across the room!)
  const sunLight = new THREE.DirectionalLight(0xfff0d8, 8.2);
  sunLight.name = 'loft-afternoon-sun';
  sunLight.position.set(-8.5, 3.85, 2.85);
  sunLight.castShadow = true;
  sunLight.shadow.mapSize.set(2048, 2048);
  sunLight.shadow.camera.left = -4.5;
  sunLight.shadow.camera.right = 4.5;
  sunLight.shadow.camera.top = 3.8;
  sunLight.shadow.camera.bottom = -2.0;
  sunLight.shadow.camera.near = 2.0;
  sunLight.shadow.camera.far = 24.0;
  sunLight.shadow.bias = -0.0004;
  sunLight.shadow.normalBias = 0.015;
  scene.add(sunLight);

  //    Light 1: Cozy 2600K Warm Tungsten Architect Lamp illuminating the right credenza & vases from inside its brass shade!
  const lampPoint = new THREE.PointLight(0xffb464, 2.35, 10.0, 2.0);
  lampPoint.name = 'loft-desk-lamp-light';
  lampPoint.position.copy(worldLampLightPos);
  scene.add(lampPoint);

  const lights: SceneLightDescriptor[] = [
    {
      kind: 'directional',
      light: sunLight,
      basePosition: sunLight.position.clone(),
      baseIntensity: sunLight.intensity,
      baseColor: sunLight.color.clone(),
      radius: 0.22,
      shadowRadius: 0.00465, // Solar half-angle in radians.
    },
    {
      kind: 'point',
      light: lampPoint,
      basePosition: lampPoint.position.clone(),
      baseIntensity: lampPoint.intensity,
      baseColor: lampPoint.color.clone(),
      radius: 0.022,
      shadowRadius: 0.009, // Luminous part of the bulb inside the shade.
    },
  ];

  scene.updateMatrixWorld(true);
  if (loftUrlQ?.get('sr') !== 'off') {
    // V26 Native-4K Hero + 2K Background WebGPU Compute Super-Resolution (priority-sorted hero budget!):
    const srReport = await enhanceSceneAutoSuperResFast(scene, { strength: 0.92, maxTotalMegapixels: 60.0, maxSize: 4096 });
    (window as any).__superResStats = srReport;
    console.info('[SunlitLoft V25 GPU Super-Res]', srReport);
  }

  const bounds = new THREE.Box3(
    new THREE.Vector3(xMin - 0.35, -0.2, zMin - 0.35),
    new THREE.Vector3(xMax + 0.35, roomH + 0.25, zMax + 0.35)
  );

  const chairBaseRotY = chairGroup.rotation.y;
  const leicaBaseRotY = leicaGroup.rotation.y;

  const handle: LabSceneHandle = {
    id: 'sunlit-loft',
    name: 'Milanese Sunlit Loft (Architectural Digest Room)',
    scene,
    cameraPresets: [
      {
        name: 'Atelier Wide',
        position: [2.18, 1.44, 2.15],
        target: [-0.82, 1.12, -0.82],
        fov: 48,
      },
      {
        name: 'Lounge & Leica',
        position: [-0.42, 1.06, 0.98],
        target: [0.68, 0.56, -0.34],
        fov: 38,
      },
      {
        name: 'Credenza & Bust',
        position: [-0.88, 1.32, -0.32],
        target: [0.12, 1.04, -2.14],
        fov: 38,
      },
      {
        name: 'Sunlit Wall',
        position: [-1.27, 1.26, 2.1],
        target: [0.82, 0.83, -1.1],
        fov: 48,
      },
      {
        name: 'Wine Bottles',
        position: [0.80, 0.69, 0.04],
        target: [0.64, 0.60, -0.74],
        fov: 33,
      },
    ],
    lights,
    interiorAperture: {
      // V52.1 Expand solid-wall faces outward by +8cm so EVERY wall, corner, ceiling, floor & boiserie pixel
      // stays strictly inside the room -> unified Window Portal NEE + zero exterior sun/sky corner leaks!
      // Keep window wall (xMin) cleanly at xMin + 0.01 so exterior balcony/courtyard (x < xMin) stays outside!
      roomMin: [xMin + 0.01, -0.08, zMin - 0.08],
      roomMax: [xMax + 0.08, roomH + 0.08, zMax + 0.08],
      planeX: xMin,
      boundsYZ: [winY0 - 0.02, winY1 + 0.02, winZ0 - 0.02, winZ1 + 0.02],
    },
    // Isolate dense photogrammetry clusters into dedicated BLASes so Static BLAS 0 stays sparse & 2.5x faster!
    dynamicBlockers: [
      sofaGroup,
      chairGroup,
      leicaGroup,
      plantModel,
      marbleBust,
      lampModel,
      wineRoot,
      mirrorModel,
      cabinetModel,
      balconyFoliageA,
      balconyFoliageB,
    ],
    stepLightBoosted: false,
    bounds,
    update(timeSec: number, animateLight: boolean, animateBlocker: boolean) {
      let lightMoved = false;
      let geometryMoved = false;

      if (animateLight) {
        const sweep = Math.sin(timeSec * 0.40);
        sunLight.position.set(
          -8.2,
          4.3 + Math.cos(timeSec * 0.33) * 1.2,
          2.5 + sweep * 3.4
        );
        sunLight.updateMatrixWorld(true);
        lightMoved = true;
      }

      if (animateBlocker) {
        chairGroup.rotation.y = chairBaseRotY + Math.sin(timeSec * 0.65) * 0.36;
        chairGroup.updateMatrixWorld(true);
        leicaGroup.rotation.y = leicaBaseRotY + timeSec * 0.45;
        leicaGroup.updateMatrixWorld(true);
        geometryMoved = true;
      }

      return { lightMoved, geometryMoved };
    },
    triggerLightStep() {
      handle.stepLightBoosted = !handle.stepLightBoosted;
      if (handle.stepLightBoosted) {
        // Deep golden hour sunset slashing low across the gallery room + bright warm lamp
        sunLight.position.set(-9.0, 2.4, 3.8);
        sunLight.color.setHex(0xffab5e);
        sunLight.intensity = 7.4;
        lampPoint.intensity = 5.0;
      } else {
        sunLight.position.copy(lights[0].basePosition);
        sunLight.color.copy(lights[0].baseColor);
        sunLight.intensity = lights[0].baseIntensity;
        lampPoint.intensity = lights[1].baseIntensity;
      }
      sunLight.updateMatrixWorld(true);
      lampPoint.updateMatrixWorld(true);
    },
    dispose() {
      const disposedGeos = new Set<THREE.BufferGeometry>();
      const disposedMats = new Set<THREE.Material>();
      const disposedTex = new Set<THREE.Texture>();

      for (const t of loadedTextures) {
        disposedTex.add(t);
        t.dispose();
      }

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

  if (wineStudy) {
    handle.cameraPresets.push({
      name: 'Wine by the Window',
      position: [1.45, 0.63, -0.54],
      target: [0.625, 0.602, -0.703],
      fov: 29.1,
      lens: { radius: 0.0072, focusOffset: 0.0424 },
    });
  }
  return handle;
}
