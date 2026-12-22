import * as THREE from 'three/webgpu';
import { GAUSSIAN_FLOATS, GaussianProxyHierarchy } from '../proxy/meshToGaussianProxy';
import { fitShadowBound, MAX_BOUND_FACES } from './shadowBounds';

/**
 * V16 112-byte 4-Wide SoA Leaf-Free SAH BVH4 Node (7 x vec4 = 28 floats/u32s, 16-byte aligned):
 *   Evaluates all 4 child AABBs simultaneously in 6 FMA ops, halving tree depth & traversal stack traffic!
 *   Leaf nodes disappear completely from bvhNodes (packed directly into parent meta!).
 *   Layout (28 floats/u32s = 112 bytes = 7 x vec4):
 *     [0..3]   minX: vec4<f32> (4 child AABB min.x)
 *     [4..7]   minY: vec4<f32> (4 child AABB min.y)
 *     [8..11]  minZ: vec4<f32> (4 child AABB min.z)
 *     [12..15] maxX: vec4<f32> (4 child AABB max.x)
 *     [16..19] maxY: vec4<f32> (4 child AABB max.y)
 *     [20..23] maxZ: vec4<f32> (4 child AABB max.z)
 *     [24..27] meta: vec4<u32> (4 child metas)
 *   Meta u32 encoding:
 *     - (meta >>> 24) > 0: LEAF     -> triCount = meta >>> 24 (1..8), firstTri = meta & 0x00ffffff (up to 16.7M tris!)
 *     - meta > 0:          INTERNAL -> child BvhNode index in bvhNodes (1..16.7M internal nodes)
 *     - meta == 0:         UNUSED   -> minX=minY=minZ=1e30, maxX=maxY=maxZ=-1e30, guaranteed miss
 */
export const BVH_NODE_FLOATS = 28;
export const BVH_NODE_BYTES = 112;

/**
 * Split Geometry / Shading Triangle Layout (V5/V6/V9 — ZERO extra traversal bandwidth!):
 *
 *   TriGeom  (48 bytes = 12 floats = 3 x vec4<f32>):
 *     [0..3]  v0: [v0.x, v0.y, v0.z, ior]                  (default ior = 1.5)
 *     [4..7]  e1: [e1.x, e1.y, e1.z, attenDistOrSssThick]  (glass: attenuationDistance in world meters [0.002..1000];
 *                                                           SSS foliage (e2.w < 0): thickness [0.01..10.0]; opaque: 1000.0)
 *     [8..11] e2: [e2.x, e2.y, e2.z, transOrNegSss]        (> 0.05: transmissive glass; < 0.0: -sss.weight backlit foliage;
 *                                                           0.0: opaque -> shadow traversal distinguishes glass/SSS/opaque without touching TriShade!)
 *
 *   TriShade (96 bytes = 24 floats = 6 x vec4<f32>):
 *     [0..3]   normalRgh:     [n.x, n.y, n.z, roughness]
 *     [4..7]   albedoMet:     [albedo.r, albedo.g, albedo.b, metalness]
 *                             - Opaque + atlasIdx >= 0: un-textured linear base color factor (multiply by atlas sample in shader!)
 *                             - Opaque + atlasIdx <  0: solid linear material color (or centroid-sampled fallback if >64 textures)
 *                             - Transmissive (transmission > 0.05): linear attenuationColor if non-white, else linear baseColor
 *     [8..11]  emissiveTrans: [emissive.r, emissive.g, emissive.b, transOrNegSss] (> 0.05 glass, < 0.0 -sss.weight, 0.0 opaque)
 *     [12..15] uv01:          [u0, v0, u1, v1]             (exact vertex UVs for triangle vertices A & B)
 *     [16..19] uv2Meta:       [u2, v2, atlasIdx, flipYFlag]
 *                             - atlasIdx: -1.0 if no baseColor texture in atlas, else 0.0..63.0
 *                             - flipYFlag: sign gives orientation (+ if flipY), magnitude encodes tangent
 *     [20..23] vNormPack:     [n0, n1, n2, signed(objectId * 256 + materialId)]
 *
 *   Atlas Convention (rgba8unorm-srgb):
 *     - Atlas pixels are drawn un-flipped (row 0 = image top, matching WebGPU writeTexture top-left origin).
 *     - Each tile is surrounded by a 2-pixel clamped-edge gutter; atlasRects[slot] = [uMin, vMin, uSize, vSize]
 *       covers strictly the inner non-gutter area.
 *     - WGSL lookup:
 *         let u = fract(uv.x);
 *         let vRaw = fract(uv.y);
 *         let v = select(vRaw, 1.0 - vRaw, flipYFlag > 0.5);
 *         let atlasUV = rect.xy + vec2<f32>(u, v) * rect.zw;
 */
export const TRI_GEOM_FLOATS = 12;
export const TRI_GEOM_BYTES = TRI_GEOM_FLOATS * 4;
export const TRI_SHADE_FLOATS = 24;
export const TRI_SHADE_BYTES = TRI_SHADE_FLOATS * 4;
/** Emissive triangle entry for explicit area-light NEE (5 x vec4 = 20 floats = 80 bytes):
 *  [v0.xyz, area], [e1.xyz, cdf], [e2.xyz, pdf], [normal.xyz, 0], [emissive.xyz, power]
 */
export const EMISSIVE_TRI_FLOATS = 20;

/**
 * v1.0 Multi-Object 2-Level Dynamic BLAS/TLAS Instance Descriptor (160 bytes = 40 floats per instance):
 *   Up to 16 TLAS instances (Instance 0 = static world, Instances 1..15 = independent moving/rotating objects!).
 *   [0..15]  invMatrix     (mat4x4<f32>, column-major: world -> BLAS local space)
 *   [16..31] worldMatrix   (mat4x4<f32>, column-major: BLAS local -> world space)
 *   [32..35] aabbMinRoot   (vec4<f32>: worldAabbMin.xyz, bitcast<f32>(blasRoot: u32))
 *   [36..39] aabbMaxActive (vec4<f32>: worldAabbMax.xyz, activeFlag: 1.0 or 0.0)
 */
export const MAX_TLAS_INSTANCES = 16;
export const TLAS_INSTANCE_FLOATS = 40;
export const TLAS_INSTANCE_BYTES = TLAS_INSTANCE_FLOATS * 4;

export const MAX_ATLAS_TEXTURES = 64;
export const ATLAS_GUTTER_PX = 2;
export const ATLAS_MAX_SIZE = 2048;

export const HASH_TABLE_SIZE = 65536; // power-of-2 bucket count for O(1) Gaussian Radiance Cache lookup

// Zero-allocation scratch objects for bitcasting u32 -> f32 and <0.05ms dynamic TLAS refitting
const _bitcastBuf = new ArrayBuffer(4);
const _bitcastU32 = new Uint32Array(_bitcastBuf);
const _bitcastF32 = new Float32Array(_bitcastBuf);
const _refitInvMat = new THREE.Matrix4();
const _refitDynTransCenter = new THREE.Vector3();

function uintBitsToFloat(u: number): number {
  _bitcastU32[0] = u >>> 0;
  return _bitcastF32[0];
}

/** Octahedral-encodes a unit normal into 2x16-bit unsigned values (<0.003 deg error) bitcast as f32. */
function encodeOctNormalToF32(nx: number, ny: number, nz: number): number {
  const l1 = Math.abs(nx) + Math.abs(ny) + Math.abs(nz);
  let ox = 0.0;
  let oy = 0.0;
  if (l1 > 1e-8) {
    ox = nx / l1;
    oy = ny / l1;
    if (nz < 0.0) {
      const tx = (1.0 - Math.abs(oy)) * (ox >= 0.0 ? 1.0 : -1.0);
      const ty = (1.0 - Math.abs(ox)) * (oy >= 0.0 ? 1.0 : -1.0);
      ox = tx;
      oy = ty;
    }
  }
  const ix = Math.max(0, Math.min(65535, Math.round((ox * 0.5 + 0.5) * 65535.0)));
  const iy = Math.max(0, Math.min(65535, Math.round((oy * 0.5 + 0.5) * 65535.0)));
  return uintBitsToFloat(((ix & 0xffff) | ((iy & 0xffff) << 16)) >>> 0);
}

function isDescendantOrSelf(obj: THREE.Object3D, root: THREE.Object3D | null | undefined): boolean {
  if (!root) return false;
  let cur: THREE.Object3D | null = obj;
  while (cur) {
    if (cur === root) return true;
    cur = cur.parent;
  }
  return false;
}

export interface DynamicInstanceEntry {
  slot: number; // TLAS slot index (1..MAX_TLAS_INSTANCES-1)
  root: THREE.Object3D;
  blasRoot: number;
  localBoundsMin: THREE.Vector3;
  localBoundsMax: THREE.Vector3;
  hasTransmissive: boolean;
  transLocalCenter: THREE.Vector3;
  transLocalRadius: number;
  photonAxes: number[] | null;
  shadowBound: Float32Array | null;
  /** Triples [emissiveSlot, triIdx, slot] stored per dynamic emissive triangle */
  emissiveCount: number;
  emissiveMap: Uint32Array; // pairs [emissiveSlot, triIdx]
  /** V20 Per-Object Rigid-Body Motion Vectors: exact frame-to-frame world transforms (0 extra G-buffer targets!) */
  curModelMatrix: THREE.Matrix4;
  invCurModelMatrix: THREE.Matrix4;
  prevModelMatrix: THREE.Matrix4;
  movedThisFrame: boolean;
}

type FullMask={g:Float32Array,s:Float32Array,slot:number,count:number};
export interface GpuSceneBvhData {
  coverageMasks?:FullMask[];
  nodeCount: number;
  triCount: number;
  emissiveCount: number;
  emissiveTotalPower: number;
  nodesBuf: ArrayBuffer;        // 112-byte 4-Wide SoA BVH4 nodes (BLAS 0 static @ 0, BLAS 1..N dynamic)
  triGeomData: Float32Array;    // 12 floats/tri (48 bytes = 3 x vec4)
  triShadeData: Float32Array;   // 24 floats/tri (96 bytes = 6 x vec4)
  emissiveTriData: Float32Array;// 20 floats/emissive tri (CDF-sorted for O(log M) sampling!)
  boundsMin: THREE.Vector3;
  boundsMax: THREE.Vector3;
  buildMs: number;
  // GPU Albedo Texture Atlas (raw sRGB RGBA8 bytes -> upload with format 'rgba8unorm-srgb')
  atlasData: Uint8Array;
  atlasWidth: number;
  atlasHeight: number;
  atlasRects: Float32Array;
  atlasTexCount: number;
  surfaceAtlas: SurfaceAtlas;
  // Transmissive Mesh Bounding Sphere & Metadata (for caustic photon splatting)
  transmissiveTriCount: number;
  hasRefractor: boolean;
  transmissiveBoundsCenter: THREE.Vector3;
  transmissiveBoundsRadius: number;
  /** World-space glass bounds for the static shell and each active rigid root. */
  transmissionSpheres: Float32Array;
  // v1.0 Multi-Object 2-Level Dynamic BLAS/TLAS metadata (up to 16 instances!)
  instanceCount: number;        // 1 if static-only, up to 16 with dynamic instances
  instanceUniformData: Float32Array; // MAX_TLAS_INSTANCES * TLAS_INSTANCE_FLOATS
  dynamicInstances: DynamicInstanceEntry[];
  dynamicRoot: THREE.Object3D | null; // convenience ref to first dynamic root
  dynamicBlasRoot: number;
  dynamicLocalBoundsMin: THREE.Vector3;
  dynamicLocalBoundsMax: THREE.Vector3;
  dynamicTransLocalCenter: THREE.Vector3;
  dynamicTransLocalRadius: number;
  dynamicHasTransmissive: boolean;
  staticHasTransmissive: boolean;
  staticTransCenter: THREE.Vector3;
  staticTransRadius: number;
  dynamicEmissiveCount: number;
  dynamicEmissiveMap: Uint32Array;
}

export interface GaussianHashGridData {
  tableSize: number;
  cellSize: number;
  /** [offset, count] per bucket -> Uint32Array(tableSize * 2) */
  bucketMeta: Uint32Array;
  /** Flat array of L0 Gaussian indices sorted by hash bucket */
  indices: Uint32Array;
  buildMs: number;
}

/** Texture sampler cache for per-triangle emissiveMap baking & >64-texture overflow fallback */
class TriTexCache {
  private map = new Map<string, { w: number; h: number; data: Uint8ClampedArray } | null>();

  sampleLinear(tex: THREE.Texture | null | undefined, u: number, v: number, isSRGB: boolean): [number, number, number] {
    if (!tex || !tex.image) return [1, 1, 1];
    let e = this.map.get(tex.uuid);
    if (e === undefined) {
      e = this.bake(tex);
      this.map.set(tex.uuid, e);
    }
    if (!e) return [1, 1, 1];
    const uu = ((u % 1) + 1) % 1;
    const vv = tex.flipY ? 1.0 - (((v % 1) + 1) % 1) : ((v % 1) + 1) % 1;
    const x = Math.min(e.w - 1, Math.floor(uu * e.w));
    const y = Math.min(e.h - 1, Math.floor(vv * e.h));
    const i = (y * e.w + x) * 4;
    let r = e.data[i] / 255;
    let g = e.data[i + 1] / 255;
    let b = e.data[i + 2] / 255;
    if (isSRGB) {
      r = r <= 0.04045 ? r / 12.92 : Math.pow((r + 0.055) / 1.055, 2.4);
      g = g <= 0.04045 ? g / 12.92 : Math.pow((g + 0.055) / 1.055, 2.4);
      b = b <= 0.04045 ? b / 12.92 : Math.pow((b + 0.055) / 1.055, 2.4);
    }
    return [r, g, b];
  }

  sampleAlpha(tex: THREE.Texture | null | undefined, u: number, v: number): number {
    if (!tex || !tex.image) return 1.0;
    let e = this.map.get(tex.uuid);
    if (e === undefined) {
      e = this.bake(tex);
      this.map.set(tex.uuid, e);
    }
    if (!e) return 1.0;
    const uu = ((u % 1) + 1) % 1;
    const vv = tex.flipY ? 1.0 - (((v % 1) + 1) % 1) : ((v % 1) + 1) % 1;
    const x = Math.min(e.w - 1, Math.floor(uu * e.w));
    const y = Math.min(e.h - 1, Math.floor(vv * e.h));
    return e.data[(y * e.w + x) * 4 + 3] / 255;
  }

  private bake(tex: THREE.Texture): { w: number; h: number; data: Uint8ClampedArray } | null {
    const dims = getTextureSourceDims(tex);
    if (!dims) return null;
    const w = Math.min(256, dims.w);
    const h = Math.min(256, dims.h);
    const raw=straightSource(tex);
    if(raw){
      const data=new Uint8ClampedArray(4*w*h);
      writeChannels(raw,dims.w,dims.h,data,w,0,0,w,h);
      return {w,h,data};
    }
    const c = create2DCanvas(w, h);
    if (!c) return null;
    const ctx = c.getContext('2d', { willReadFrequently: true }) as
      | CanvasRenderingContext2D
      | OffscreenCanvasRenderingContext2D
      | null;
    if (!ctx) return null;
    if (!drawSourceToAtlas(ctx, tex.image, dims.w, dims.h, 0, 0, w, h)) return null;
    try {
      return { w, h, data: ctx.getImageData(0, 0, w, h).data };
    } catch {
      return null;
    }
  }
}

interface AtlasCandidate {
  tex: THREE.Texture;
  sw: number;
  sh: number;
  triWeight: number;
}

interface ShelfPlacement {
  item: AtlasCandidate;
  px: number;
  py: number;
  tw: number;
  th: number;
}

interface BuiltAlbedoAtlas {
  atlasData: Uint8Array;
  atlasWidth: number;
  atlasHeight: number;
  atlasRects: Float32Array;
  atlasTexCount: number;
  texUuidToSlot: Map<string, number>;
}

function nextPow2(n: number): number {
  let p = 1;
  while (p < n) p <<= 1;
  return p;
}

function create2DCanvas(w: number, h: number): HTMLCanvasElement | OffscreenCanvas | null {
  if (typeof document !== 'undefined') {
    const c = document.createElement('canvas');
    c.width = w;
    c.height = h;
    return c;
  }
  if (typeof OffscreenCanvas !== 'undefined') {
    return new OffscreenCanvas(w, h);
  }
  return null;
}

function getTextureSourceDims(tex: THREE.Texture | null | undefined): { w: number; h: number } | null {
  if (!tex) return null;
  const img = tex.image as any;
  if (!img) return null;
  if (typeof HTMLImageElement !== 'undefined' && img instanceof HTMLImageElement) {
    if (!img.complete || img.naturalWidth === 0) return null;
  }
  const w = img.naturalWidth || img.videoWidth || img.width || 0;
  const h = img.naturalHeight || img.videoHeight || img.height || 0;
  if (w <= 0 || h <= 0) return null;
  // For DataTexture-style { data, width, height }, only RGBA8 Uint8/Uint8ClampedArray can be blitted to Canvas2D
  if ('data' in img && img.data) {
    if (!(img.data instanceof Uint8Array || img.data instanceof Uint8ClampedArray)) return null;
    if (img.data.length < w * h * 4) return null;
  }
  return { w, h };
}

function drawSourceToAtlas(
  ctx: CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D,
  img: any,
  sw: number,
  sh: number,
  ix: number,
  iy: number,
  tw: number,
  th: number
): boolean {
  try {
    if (img && 'data' in img && img.data) {
      const tmp = create2DCanvas(sw, sh);
      if (!tmp) return false;
      const tctx = tmp.getContext('2d') as
        | CanvasRenderingContext2D
        | OffscreenCanvasRenderingContext2D
        | null;
      if (!tctx) return false;
      const bytes = new Uint8ClampedArray(img.data.buffer, img.data.byteOffset, sw * sh * 4);
      tctx.putImageData(new ImageData(bytes, sw, sh), 0, 0);
      ctx.drawImage(tmp as CanvasImageSource, 0, 0, sw, sh, ix, iy, tw, th);
      return true;
    }
    ctx.drawImage(img as CanvasImageSource, 0, 0, sw, sh, ix, iy, tw, th);
    return true;
  } catch {
    return false;
  }
}

// One linear (non-sRGB) atlas for secondary hits. The table layout matches
// SurfaceMaterial in surfaceHit.wgsl. Slot zero means no material override.
const SURFACE_MATERIALS = 256;
const SURFACE_FLOATS = 52;
type SurfaceCandidate = { mat: THREE.MeshPhysicalMaterial; triWeight: number; hasUv: boolean };
interface SurfaceAtlas {
  width: number;
  height: number;
  pixels: Uint8Array;
  materials: Float32Array;
}

function uvRows(tex: THREE.Texture, invAlbedo: THREE.Matrix3): number[] {
  if (tex.matrixAutoUpdate) tex.updateMatrix();
  // BVH UVs already include the base-color transform. Map that coordinate
  // back to the original UV, then through this channel's texture transform.
  const e = new THREE.Matrix3().multiplyMatrices(tex.matrix, invAlbedo).elements;
  const wrap = (v: THREE.Wrapping) => v === THREE.ClampToEdgeWrapping ? 2 : v === THREE.MirroredRepeatWrapping ? 3 : 1;
  return [e[0], e[3], e[6], wrap(tex.wrapS), e[1], e[4], e[7], (tex.flipY ? -1 : 1) * wrap(tex.wrapT)];
}

function buildSurfaceAtlas(catalog: Map<THREE.Material, SurfaceCandidate>, albedo: BuiltAlbedoAtlas, maxDim: number): SurfaceAtlas {
  const materials = new Float32Array(SURFACE_MATERIALS * SURFACE_FLOATS);
  materials.set([1, 1, 1, 0, 1, 1, 1, 0]);
  const empty = { width: 1, height: 1, pixels: new Uint8Array([128,128,255,255]), materials };
  const tiles = new Map<AtlasCandidate, THREE.MeshPhysicalMaterial[]>();
  const sharedTiles = new Map<string, AtlasCandidate>();
  // Keep optical data even for a scene that exceeds the detailed tile budget.
  const list = [...catalog.values()].sort((a,b) =>
    Number(b.mat.transmission > 0.05) - Number(a.mat.transmission > 0.05) || b.triWeight - a.triWeight);
  for (let k = 0; k < list.length; k++) {
    const { mat, triWeight, hasUv } = list[k];
    const id = k + 1 < SURFACE_MATERIALS ? k + 1 : 0;
    mat.userData.__bvhMaterialId = id;
    if (!id) continue;
    const offset = id * SURFACE_FLOATS;
    const a = mat.attenuationColor;
    const thin = mat.thickness === 0 && !Number.isFinite(mat.attenuationDistance);
    // Only glass requires a separate surface tint (triShade stores its
    // extinction color for caustics). Keep dielectric reflectance here otherwise.
    const ior = THREE.MathUtils.clamp(mat.ior ?? 1.5, 1, 3);
    const f0 = ((ior - 1) / (ior + 1)) ** 2 * THREE.MathUtils.clamp(mat.specularIntensity ?? 1, 0, 1);
    const glass = mat.transmission > 0.05;
    const tint = glass ? mat.color : mat.specularColor;
    const scale = glass ? 1 : Math.min(0.16, f0);
    materials.set([a?.r ?? 1, a?.g ?? 1, a?.b ?? 1, thin ? 1 : 0,
      (tint?.r ?? 1) * scale, (tint?.g ?? 1) * scale, (tint?.b ?? 1) * scale,
      glass && !thin && mat.userData.opticalGlass === true ? 8 : 0], offset);
    if(sheetOpacity(mat)){
      materials.set([1,1,1,1,1,1,1,0],offset);
      if(mat.map){
        const wrap=(mode:number)=>mode===THREE.ClampToEdgeWrapping?2:mode===THREE.MirroredRepeatWrapping?3:1;
        materials[offset+7]=16;
        materials.set([wrap(mat.map.wrapS),wrap(mat.map.wrapT),mat.opacity,0],offset+12);
      }
      continue;
    }
    if (!hasUv) continue;
    const source=mat.emissiveMap;
    const layer=source?albedo.texUuidToSlot.get(source.uuid):undefined;
    if(source && layer!==undefined && source.channel===0 && mat.emissive){
      const basis=new THREE.Matrix3();
      if(mat.map&&albedo.texUuidToSlot.has(mat.map.uuid)){
        if(mat.map.matrixAutoUpdate)mat.map.updateMatrix();
        basis.copy(mat.map.matrix);
      }
      if(Math.abs(basis.determinant())>1e-10){
        const light=mat.emissive;
        const intensity=mat.userData?.skipEmissiveNEE?Math.min(mat.emissiveIntensity,1.35):mat.emissiveIntensity;
        materials.set([light.r*intensity,light.g*intensity,light.b*intensity,layer+1,...uvRows(source,basis.invert())],offset+40);
      }
    }
    const normal = mat.normalMapType === THREE.ObjectSpaceNormalMap ? null : mat.normalMap;
    const maps = [normal, mat.roughnessMap, mat.metalnessMap];
    const src = maps.find(tex => tex && getTextureSourceDims(tex));
    if (!src || maps.some(tex => tex && tex.channel !== 0)) continue;
    const key = maps.map(tex => tex?.source.uuid ?? '-').join('/');
    let tile = sharedTiles.get(key);
    if (!tile) {
      const dims = maps.map(getTextureSourceDims);
      tile = { tex: src, sw: Math.max(...dims.map(d => d?.w ?? 0)), sh: Math.max(...dims.map(d => d?.h ?? 0)), triWeight: 0 };
      tiles.set(tile, []);
      sharedTiles.set(key, tile);
    }
    tiles.get(tile)!.push(mat);
    tile.triWeight += triWeight;
  }

  // Cap the extra resident atlas at 16 MiB, including scenes with 4K originals.
  const pack = planAtlas([...tiles.keys()], Math.min(2048, maxDim));
  if (!pack) return empty;
  const { atlasWidth: width, atlasHeight: height, placements } = pack;
  const pixels = new Uint8Array(width * height * 4);
  const canvas = create2DCanvas(1, 1);
  const ctx = canvas?.getContext('2d', { willReadFrequently: true }) as
    CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D | null;
  for (const { item, px, py, tw, th } of placements) {
    const users = tiles.get(item)!;
    const m = users[0];
    const ix = px + ATLAS_GUTTER_PX;
    const iy = py + ATLAS_GUTTER_PX;
    if (canvas && ctx) {
      canvas.width = tw;
      canvas.height = th;
      ctx.imageSmoothingQuality = 'medium';
    }
    // Decode each source once per tile. The raw data channels are never
    // passed through an sRGB texture and no atlas alpha is premultiplied.
    const read = (tex: THREE.Texture | null) => {
      const dims = getTextureSourceDims(tex);
      if (!tex || !dims) return null;
      // Avoid allocating a 4K source canvas per GPU-enhanced DataTexture.
      // Read RGB directly so an unrelated zero alpha cannot erase data.
      const bytes = (tex.image as { data?: Uint8Array | Uint8ClampedArray }).data;
      if (bytes) {
        if (dims.w === tw && dims.h === th) return bytes;
        const dst = new Uint8Array(tw * th * 4);
        const dx = dims.w / tw, dy = dims.h / th;
        for (let y = 0, i = 0; y < th; y++) {
          const y0 = Math.floor((y + 0.25) * dy) * dims.w;
          const y1 = Math.floor((y + 0.75) * dy) * dims.w;
          for (let x = 0; x < tw; x++, i += 4) {
            const x0 = Math.floor((x + 0.25) * dx);
            const x1 = Math.floor((x + 0.75) * dx);
            for (let c = 0; c < 3; c++) {
              dst[i+c] = (bytes[(y0+x0)*4+c] + bytes[(y0+x1)*4+c] +
                bytes[(y1+x0)*4+c] + bytes[(y1+x1)*4+c] + 2) >> 2;
            }
          }
        }
        return dst;
      }
      if (!ctx) return null;
      ctx.clearRect(0, 0, tw, th);
      if (!drawSourceToAtlas(ctx, tex.image, dims.w, dims.h, 0, 0, tw, th)) return null;
      try { return ctx.getImageData(0, 0, tw, th).data; } catch { return null; }
    };
    const n = m.normalMapType === THREE.ObjectSpaceNormalMap ? null : read(m.normalMap);
    const r = read(m.roughnessMap);
    const b = m.roughnessMap?.source === m.metalnessMap?.source ? r : read(m.metalnessMap);
    if (!n && !r && !b) continue;
    for (let y = 0, s = 0; y < th; y++) {
      let d = ((iy + y) * width + ix) * 4;
      for (let x = 0; x < tw; x++, s += 4, d += 4) {
        pixels[d]     = n ? n[s] : 128;
        pixels[d + 1] = n ? n[s+1] : 128;
        pixels[d + 2] = r ? r[s+1] : 255;
        pixels[d + 3] = b ? b[s+2] : 255;
      }
    }
    for (const mat of users) {
      const offset = mat.userData.__bvhMaterialId * SURFACE_FLOATS;
      const invBase = new THREE.Matrix3();
      if (mat.map && albedo.texUuidToSlot.has(mat.map.uuid)) {
        if (mat.map.matrixAutoUpdate) mat.map.updateMatrix();
        if (Math.abs(mat.map.matrix.determinant()) < 1e-10) continue;
        invBase.copy(mat.map.matrix).invert();
      }
      const first = n ? mat.normalMap! : r ? mat.roughnessMap! : mat.metalnessMap!;
      const uv = uvRows(first, invBase);
      const ru = r ? uvRows(mat.roughnessMap!, invBase) : uv;
      const mu = b ? uvRows(mat.metalnessMap!, invBase) : uv;
      const hasR = ru.some((v,i) => v !== uv[i]);
      const hasM = mu.some((v,i) => v !== uv[i]);
      const sameRM = hasM && ru.every((v,i) => v === mu[i]);
      materials[offset + 7] |= (hasR ? 1 : 0) | (sameRM ? 4 : hasM ? 2 : 0);
      materials.set([ix/width, iy/height, tw/width, th/height,
        n ? mat.normalScale.x : 0, n ? mat.normalScale.y : 0, mat.roughness ?? 0.85, mat.metalness ?? 0,
        ...uv, ...ru, ...mu], offset + 8);
    }
  }
  return { width, height, pixels, materials };
}

// Pack tangent orientation and handedness into the magnitude of the old
// flipY lane. All codes are exact integers in f32. No extra triangle bytes.
function packTangent(t: THREE.Vector3, handedness: number): number {
  const d = Math.abs(t.x) + Math.abs(t.y) + Math.abs(t.z);
  if (!(d > 1e-16)) return 1;
  let x = t.x / d, y = t.y / d;
  if (t.z < 0) {
    const prev = x;
    x = (1 - Math.abs(y)) * (x < 0 ? -1 : 1);
    y = (1 - Math.abs(prev)) * (y < 0 ? -1 : 1);
  }
  return 2 + Math.round((x + 1) * 1023.5) + 2048 * Math.round((y + 1) * 1023.5) +
    (handedness < 0 ? 4194304 : 0);
}

function makeEmptyAtlas(): BuiltAlbedoAtlas {
  return {
    atlasData: new Uint8Array([255, 255, 255, 255]),
    atlasWidth: 1,
    atlasHeight: 1,
    atlasRects: new Float32Array(MAX_ATLAS_TEXTURES * 4),
    atlasTexCount: 0,
    texUuidToSlot: new Map<string, number>(),
  };
}

/** First-Fit Decreasing Height (FFDH) 2D shelf packer with uniform scale and 2px gutter per side. */
function tryPackShelves(
  sorted: AtlasCandidate[],
  atlasW: number,
  atlasH: number,
  scale: number
): { placements: ShelfPlacement[]; usedHeight: number } | null {
  const pad = ATLAS_GUTTER_PX * 2;
  const maxInnerW = atlasW - pad;
  const maxInnerH = atlasH - pad;
  const shelves: { y: number; height: number; curX: number }[] = [];
  const placements: ShelfPlacement[] = new Array(sorted.length);
  let usedHeight = 0;

  for (let i = 0; i < sorted.length; i++) {
    const item = sorted[i];
    const rawW = Math.floor(item.sw * scale);
    const rawH = Math.floor(item.sh * scale);
    if (rawW > maxInnerW || rawH > maxInnerH) return null;
    const tw = Math.max(Math.min(item.sw, 4), rawW);
    const th = Math.max(Math.min(item.sh, 4), rawH);
    const pw = tw + pad;
    const ph = th + pad;
    if (pw > atlasW || ph > atlasH) return null;

    let placed = false;
    for (let s = 0; s < shelves.length; s++) {
      const shelf = shelves[s];
      if (shelf.height >= ph && shelf.curX + pw <= atlasW) {
        placements[i] = { item, px: shelf.curX, py: shelf.y, tw, th };
        shelf.curX += pw;
        placed = true;
        break;
      }
    }
    if (!placed) {
      if (usedHeight + ph > atlasH) return null;
      placements[i] = { item, px: 0, py: usedHeight, tw, th };
      shelves.push({ y: usedHeight, height: ph, curX: pw });
      usedHeight += ph;
    }
  }
  return { placements, usedHeight };
}

/**
 * Shelf-packs up to 64 unique scene baseColor textures into a power-of-2 sRGB RGBA8 atlas
 * (auto-sized down to 512 or 1024 when few textures fit near native resolution, up to 2048x2048,
 * or 1x1 white pixel when the scene has no albedo textures).
 *
 * Orientation contract:
 *  - Source images are drawn un-flipped (canvas row 0 = image top = WebGPU v=0).
 *  - A 2-pixel clamped-edge gutter is copied around every inner tile (edges + corners) via Uint32Array
 *    so linear filtering never bleeds across tiles.
 *  - Each slot's rect [uMin, vMin, uSize, vSize] covers strictly the inner non-gutter pixels.
 */
function planAtlas(candidates: AtlasCandidate[], maxAtlasDim: number) {
  if (candidates.length === 0) return null;
  const maxDimAllowed = Math.max(512, Math.min(4096, maxAtlasDim | 0));

  // If more than 64 unique albedo textures exist, prioritize those covering the most triangles
  const selected =
    candidates.length > MAX_ATLAS_TEXTURES
      ? [...candidates].sort((a, b) => b.triWeight - a.triWeight).slice(0, MAX_ATLAS_TEXTURES)
      : [...candidates];

  // Sort by descending height (tie-break width) for tight FFDH shelf packing
  selected.sort((a, b) => b.sh - a.sh || b.sw - a.sw);

  let chosenW = maxDimAllowed;
  let bestPack: { placements: ShelfPlacement[]; usedHeight: number } | null = null;

  // Auto-size down to 512, 1024, or 2048 if all textures fit at >= 98% native resolution
  const candSizes = maxDimAllowed >= 4096 ? [512, 1024, 2048] : [512, 1024];
  for (const candSize of candSizes) {
    const exact = tryPackShelves(selected, candSize, candSize, 1.0);
    if (exact) {
      chosenW = candSize;
      bestPack = exact;
      break;
    }
    const nearNative = tryPackShelves(selected, candSize, candSize, 0.98);
    if (nearNative) {
      let lo = 0.98;
      let hi = 1.0;
      let best = nearNative;
      for (let it = 0; it < 6; it++) {
        const mid = (lo + hi) * 0.5;
        const attempt = tryPackShelves(selected, candSize, candSize, mid);
        if (attempt) {
          best = attempt;
          lo = mid;
        } else {
          hi = mid;
        }
      }
      chosenW = candSize;
      bestPack = best;
      break;
    }
  }

  // Otherwise pack into maxDimAllowed x maxDimAllowed (up to 4096x4096 on desktop GPUs!) at highest uniform scale
  if (!bestPack) {
    chosenW = maxDimAllowed;
    const exact = tryPackShelves(selected, maxDimAllowed, maxDimAllowed, 1.0);
    if (exact) {
      bestPack = exact;
    } else {
      let maxDim = 1;
      for (let i = 0; i < selected.length; i++) {
        if (selected[i].sw > maxDim) maxDim = selected[i].sw;
        if (selected[i].sh > maxDim) maxDim = selected[i].sh;
      }
      let lo = Math.min(0.001, (maxDimAllowed - ATLAS_GUTTER_PX * 2) / maxDim);
      let hi = 1.0;
      let best = tryPackShelves(selected, maxDimAllowed, maxDimAllowed, lo);
      if (!best) return null;
      for (let it = 0; it < 14; it++) {
        const mid = (lo + hi) * 0.5;
        const attempt = tryPackShelves(selected, maxDimAllowed, maxDimAllowed, mid);
        if (attempt) {
          best = attempt;
          lo = mid;
        } else {
          hi = mid;
        }
      }
      bestPack = best;
    }
  }

  const atlasWidth = chosenW;
  const atlasHeight = Math.min(chosenW, Math.max(64, nextPow2(Math.max(1, bestPack.usedHeight))));

  return { atlasWidth, atlasHeight, placements: bestPack.placements };
}

function buildAlbedoAtlas(candidates: AtlasCandidate[], maxAtlasDim = ATLAS_MAX_SIZE): BuiltAlbedoAtlas {
  const bestPack = planAtlas(candidates, maxAtlasDim);
  if (!bestPack) return makeEmptyAtlas();
  const { atlasWidth, atlasHeight } = bestPack;
  const canvas = create2DCanvas(atlasWidth, atlasHeight);
  if (!canvas) return makeEmptyAtlas();
  const ctx = canvas.getContext('2d', { willReadFrequently: true }) as
    | CanvasRenderingContext2D
    | OffscreenCanvasRenderingContext2D
    | null;
  if (!ctx) return makeEmptyAtlas();

  ctx.imageSmoothingEnabled = true;
  if ('imageSmoothingQuality' in ctx) {
    (ctx as CanvasRenderingContext2D).imageSmoothingQuality = 'low';
  }

  const direct=new Map<ShelfPlacement,Uint8Array|Uint8ClampedArray>();
  const drawnTiles: ShelfPlacement[] = [];
  for (let i = 0; i < bestPack.placements.length; i++) {
    const p = bestPack.placements[i];
    const ix = p.px + ATLAS_GUTTER_PX;
    const iy = p.py + ATLAS_GUTTER_PX;
    const raw=straightSource(p.item.tex);
    if(raw)direct.set(p,raw);
    if (raw || drawSourceToAtlas(ctx, p.item.tex.image, p.item.sw, p.item.sh, ix, iy, p.tw, p.th)) {
      drawnTiles.push(p);
    }
  }
  if (drawnTiles.length === 0) return makeEmptyAtlas();

  let imgData: ImageData;
  try {
    imgData = ctx.getImageData(0, 0, atlasWidth, atlasHeight);
  } catch {
    // Graceful fallback if canvas is tainted (e.g. CORS image)
    return makeEmptyAtlas();
  }

  // Clamp-copy 2-pixel gutters (all 4 edges + all 4 corners) directly on Uint32 RGBA pixels
  for(const [p,raw] of direct){
    writeChannels(raw,p.item.sw,p.item.sh,imgData.data,atlasWidth,p.px+ATLAS_GUTTER_PX,p.py+ATLAS_GUTTER_PX,p.tw,p.th);
  }
  const pixels32 = new Uint32Array(imgData.data.buffer, imgData.data.byteOffset, atlasWidth * atlasHeight);
  const G = ATLAS_GUTTER_PX;
  const atlasRects = new Float32Array(MAX_ATLAS_TEXTURES * 4);
  const texUuidToSlot = new Map<string, number>();
  const invW = 1.0 / atlasWidth;
  const invH = 1.0 / atlasHeight;

  for (let slotIdx = 0; slotIdx < drawnTiles.length; slotIdx++) {
    const p = drawnTiles[slotIdx];
    const ix = p.px + G;
    const iy = p.py + G;
    const tw = p.tw;
    const th = p.th;

    // 1. Left & right vertical gutters for every inner scanline
    const rightCol = ix + tw - 1;
    for (let y = iy; y < iy + th; y++) {
      const rowOff = y * atlasWidth;
      const leftPix = pixels32[rowOff + ix];
      const rightPix = pixels32[rowOff + rightCol];
      for (let g = 1; g <= G; g++) {
        pixels32[rowOff + ix - g] = leftPix;
        pixels32[rowOff + rightCol + g] = rightPix;
      }
    }

    // 2. Top & bottom horizontal gutters (including all 4 corners, since left/right gutters are filled!)
    const padXStart = ix - G;
    const padXEnd = ix + tw + G;
    const topSrcStart = iy * atlasWidth + padXStart;
    const topSrcEnd = iy * atlasWidth + padXEnd;
    const botRow = iy + th - 1;
    const botSrcStart = botRow * atlasWidth + padXStart;
    const botSrcEnd = botRow * atlasWidth + padXEnd;
    for (let g = 1; g <= G; g++) {
      pixels32.copyWithin((iy - g) * atlasWidth + padXStart, topSrcStart, topSrcEnd);
      pixels32.copyWithin((botRow + g) * atlasWidth + padXStart, botSrcStart, botSrcEnd);
    }

    const ro = slotIdx * 4;
    atlasRects[ro + 0] = ix * invW;
    atlasRects[ro + 1] = iy * invH;
    atlasRects[ro + 2] = tw * invW;
    atlasRects[ro + 3] = th * invH;
    texUuidToSlot.set(p.item.tex.uuid, slotIdx);
  }

  const atlasData = new Uint8Array(imgData.data.buffer, imgData.data.byteOffset, imgData.data.byteLength);
  return {
    atlasData,
    atlasWidth,
    atlasHeight,
    atlasRects,
    atlasTexCount: drawnTiles.length,
    texUuidToSlot,
  };
}

/**
 * Updates ALL dynamic TLAS instance descriptors (up to 15 moving/rotating objects simultaneously!)
 * in < 0.15 ms on CPU with ZERO BVH rebuild and ZERO heap allocations!
 * Also keeps merged transmissive bounding sphere and dynamic emissive NEE tables locked onto moving objects.
 */
export function refitDynamicInstances(bvh: GpuSceneBvhData): void {
  const dynList = bvh.dynamicInstances;
  if (!dynList || dynList.length === 0 || bvh.instanceCount < 2) return;

  const inst = bvh.instanceUniformData;
  let hasMergedTrans = bvh.staticHasTransmissive;
  let mergedTx = bvh.staticTransCenter.x;
  let mergedTy = bvh.staticTransCenter.y;
  let mergedTz = bvh.staticTransCenter.z;
  let mergedTr = bvh.staticTransRadius;
  const spheres = bvh.transmissionSpheres;
  let nextSphere = hasMergedTrans ? 4 : 0;
  // The static sphere stays in slot zero. Clear inactive or hidden roots
  // when the compact list shrinks, including a singular transform.
  spheres.fill(0, nextSphere);
  let anyDynEmissive = false;

  for (let di = 0; di < dynList.length; di++) {
    const entry = dynList[di];

    const off = entry.slot * TLAS_INSTANCE_FLOATS;
    if(!entry.root.visible){
      entry.movedThisFrame=inst[off+39]>.5;
      inst[off+39]=0;
      continue;
    }
    const woke=inst[off+39]<.5;
    entry.root.updateWorldMatrix(true, false);
    const worldMat = entry.root.matrixWorld;
    const we = worldMat.elements;

    const det = worldMat.determinant();
    if (!Number.isFinite(det) || Math.abs(det) < 1e-12) {
      inst[off + 39] = 0.0;
      continue;
    }

    _refitInvMat.copy(worldMat).invert();
    const ie = _refitInvMat.elements;

    entry.curModelMatrix.copy(worldMat);
    entry.invCurModelMatrix.copy(_refitInvMat);
    const pe = entry.prevModelMatrix.elements;
    let maxDiff = 0;
    for (let i = 0; i < 16; i++) {
      const d = Math.abs(we[i] - pe[i]);
      if (d > maxDiff) maxDiff = d;
    }
    entry.movedThisFrame = woke || maxDiff > 1e-6;

    for (let i = 0; i < 16; i++) inst[off + i] = ie[i];
    for (let i = 0; i < 16; i++) inst[off + 16 + i] = we[i];

    const minX = entry.localBoundsMin.x;
    const minY = entry.localBoundsMin.y;
    const minZ = entry.localBoundsMin.z;
    const maxX = entry.localBoundsMax.x;
    const maxY = entry.localBoundsMax.y;
    const maxZ = entry.localBoundsMax.z;

    const m0 = we[0], m1 = we[1], m2 = we[2];
    const m4 = we[4], m5 = we[5], m6 = we[6];
    const m8 = we[8], m9 = we[9], m10 = we[10];
    const m12 = we[12], m13 = we[13], m14 = we[14];

    let wMinX = Infinity, wMinY = Infinity, wMinZ = Infinity;
    let wMaxX = -Infinity, wMaxY = -Infinity, wMaxZ = -Infinity;

    for (let c = 0; c < 8; c++) {
      const cx = (c & 1) ? maxX : minX;
      const cy = (c & 2) ? maxY : minY;
      const cz = (c & 4) ? maxZ : minZ;
      const wx = m0 * cx + m4 * cy + m8 * cz + m12;
      const wy = m1 * cx + m5 * cy + m9 * cz + m13;
      const wz = m2 * cx + m6 * cy + m10 * cz + m14;
      if (wx < wMinX) wMinX = wx;
      if (wy < wMinY) wMinY = wy;
      if (wz < wMinZ) wMinZ = wz;
      if (wx > wMaxX) wMaxX = wx;
      if (wy > wMaxY) wMaxY = wy;
      if (wz > wMaxZ) wMaxZ = wz;
    }

    inst[off + 32] = wMinX - 1e-4;
    inst[off + 33] = wMinY - 1e-4;
    inst[off + 34] = wMinZ - 1e-4;
    inst[off + 35] = uintBitsToFloat(entry.blasRoot);

    inst[off + 36] = wMaxX + 1e-4;
    inst[off + 37] = wMaxY + 1e-4;
    inst[off + 38] = wMaxZ + 1e-4;
    inst[off + 39] = 1.0;

    if (entry.hasTransmissive) {
      _refitDynTransCenter.copy(entry.transLocalCenter).applyMatrix4(worldMat);
      const sx = Math.hypot(m0, m1, m2);
      const sy = Math.hypot(m4, m5, m6);
      const sz = Math.hypot(m8, m9, m10);
      const xy = Math.abs(m0*m4+m1*m5+m2*m6);
      const xz = Math.abs(m0*m8+m1*m9+m2*m10);
      const yz = Math.abs(m4*m8+m5*m9+m6*m10);
      const maxScale = Math.sqrt(Math.max(sx*sx+xy+xz, sy*sy+xy+yz, sz*sz+xz+yz));
      const dynWRadius = Math.max(1e-4, entry.transLocalRadius * maxScale);
      _refitDynTransCenter.toArray(spheres, nextSphere);
      spheres[nextSphere + 3] = dynWRadius;
      nextSphere += 4;

      if (!hasMergedTrans) {
        mergedTx = _refitDynTransCenter.x;
        mergedTy = _refitDynTransCenter.y;
        mergedTz = _refitDynTransCenter.z;
        mergedTr = dynWRadius;
        hasMergedTrans = true;
      } else {
        const dx = _refitDynTransCenter.x - mergedTx;
        const dy = _refitDynTransCenter.y - mergedTy;
        const dz = _refitDynTransCenter.z - mergedTz;
        const dist = Math.hypot(dx, dy, dz);
        if (dist + mergedTr <= dynWRadius) {
          mergedTx = _refitDynTransCenter.x;
          mergedTy = _refitDynTransCenter.y;
          mergedTz = _refitDynTransCenter.z;
          mergedTr = dynWRadius;
        } else if (dist + dynWRadius > mergedTr) {
          const newR = (dist + mergedTr + dynWRadius) * 0.5;
          const t = dist > 1e-8 ? (newR - mergedTr) / dist : 0.0;
          mergedTx += dx * t;
          mergedTy += dy * t;
          mergedTz += dz * t;
          mergedTr = newR;
        }
      }
    }

    if (entry.emissiveCount > 0) {
      anyDynEmissive = true;
      const geom = bvh.triGeomData;
      const emiData = bvh.emissiveTriData;
      const dynMap = entry.emissiveMap;
      const dynEmiCount = entry.emissiveCount;

      for (let k = 0; k < dynEmiCount; k++) {
        const eSlot = dynMap[k * 2];
        const ti = dynMap[k * 2 + 1];
        const gOff = ti * TRI_GEOM_FLOATS;
        const eo = eSlot * EMISSIVE_TRI_FLOATS;

        const v0x = geom[gOff + 0], v0y = geom[gOff + 1], v0z = geom[gOff + 2];
        const e1x = geom[gOff + 4], e1y = geom[gOff + 5], e1z = geom[gOff + 6];
        const e2x = geom[gOff + 8], e2y = geom[gOff + 9], e2z = geom[gOff + 10];

        const wv0x = m0 * v0x + m4 * v0y + m8 * v0z + m12;
        const wv0y = m1 * v0x + m5 * v0y + m9 * v0z + m13;
        const wv0z = m2 * v0x + m6 * v0y + m10 * v0z + m14;

        const we1x = m0 * e1x + m4 * e1y + m8 * e1z;
        const we1y = m1 * e1x + m5 * e1y + m9 * e1z;
        const we1z = m2 * e1x + m6 * e1y + m10 * e1z;

        const we2x = m0 * e2x + m4 * e2y + m8 * e2z;
        const we2y = m1 * e2x + m5 * e2y + m9 * e2z;
        const we2z = m2 * e2x + m6 * e2y + m10 * e2z;

        const cx = we1y * we2z - we1z * we2y;
        const cy = we1z * we2x - we1x * we2z;
        const cz = we1x * we2y - we1y * we2x;
        const len = Math.hypot(cx, cy, cz);
        const area = 0.5 * len;
        const invLen = len > 1e-12 ? 1.0 / len : 0.0;

        const er = emiData[eo + 16];
        const eg = emiData[eo + 17];
        const eb = emiData[eo + 18];
        const power = (0.2126 * er + 0.7152 * eg + 0.0722 * eb) * area;

        emiData[eo + 0] = wv0x; emiData[eo + 1] = wv0y; emiData[eo + 2] = wv0z; emiData[eo + 3] = area;
        emiData[eo + 4] = we1x; emiData[eo + 5] = we1y; emiData[eo + 6] = we1z;
        emiData[eo + 8] = we2x; emiData[eo + 9] = we2y; emiData[eo + 10] = we2z;
        emiData[eo + 12] = cx * invLen; emiData[eo + 13] = cy * invLen; emiData[eo + 14] = cz * invLen;
        emiData[eo + 19] = power;
      }
    }
  }

  if (hasMergedTrans) {
    bvh.transmissiveBoundsCenter.set(mergedTx, mergedTy, mergedTz);
    bvh.transmissiveBoundsRadius = mergedTr;
  } else { bvh.transmissiveBoundsRadius=0; }

  if (anyDynEmissive && bvh.emissiveCount > 0) {
    const emiData = bvh.emissiveTriData;
    const totalCount = bvh.emissiveCount;
    let totalPower = 0;
    for (let e = 0; e < totalCount; e++) {
      totalPower += emiData[e * EMISSIVE_TRI_FLOATS + 19];
    }
    bvh.emissiveTotalPower = totalPower;
    const invTotal = 1.0 / Math.max(totalPower, 1e-6);
    let cdfAcc = 0;
    for (let e = 0; e < totalCount; e++) {
      const eo = e * EMISSIVE_TRI_FLOATS;
      const area = emiData[eo + 3];
      const prob = emiData[eo + 19] * invTotal;
      cdfAcc += prob;
      emiData[eo + 7] = e === totalCount - 1 ? 1.0 : cdfAcc;
      emiData[eo + 11] = prob / Math.max(area, 1e-6);
    }
  }
}

/**
 * Builds a fast 12-bin SAH 112B 4-Wide SoA Leaf-Free GPU Triangle BVH4 + 4K Albedo Atlas + Transmissive Metadata
 * + 16-Instance Multi-Object 2-Level Dynamic BLAS/TLAS & SkinnedMesh/InstancedMesh/vertexColors/alphaTest Support!
 */
/**
 * Packs active moving dynamic TLAS instances (up to 15) into a 40-float-per-instance uniform array
 * for Pass 0 (`reconstructPos32.wgsl`) exact per-object rigid-body motion vector generation.
 * Returns the count of actively moving instances (0 when static -> zero per-pixel OBB work!).
 */
export const DYN_MOTION_FLOATS = 40; // invCurModel(16) + prevModel(16) + localMinAct(4) + localMaxPad(4) = 160 bytes
export function packDynamicMotionUniforms(bvh: GpuSceneBvhData | null, out: Float32Array): number {
  if (!bvh || !bvh.dynamicInstances || bvh.dynamicInstances.length === 0) return 0;
  let count = 0;
  for (let i = 0; i < bvh.dynamicInstances.length && count < MAX_TLAS_INSTANCES - 1; i++) {
    const entry = bvh.dynamicInstances[i];
    if (!entry.movedThisFrame) continue;
    const o = count * DYN_MOTION_FLOATS;
    const ie = entry.invCurModelMatrix.elements;
    const pe = entry.prevModelMatrix.elements;
    for (let k = 0; k < 16; k++) out[o + k] = ie[k];
    for (let k = 0; k < 16; k++) out[o + 16 + k] = pe[k];
    out[o + 32] = entry.localBoundsMin.x;
    out[o + 33] = entry.localBoundsMin.y;
    out[o + 34] = entry.localBoundsMin.z;
    out[o + 35] = entry.slot; // positive instance ID (> 0.5)
    out[o + 36] = entry.localBoundsMax.x;
    out[o + 37] = entry.localBoundsMax.y;
    out[o + 38] = entry.localBoundsMax.z;
    out[o + 39] = 1.0;
    count++;
  }
  return count;
}

/** Commits current dynamic model matrices to prevModelMatrix at the end of each rendered frame. */
export function commitDynamicPrevMatrices(bvh: GpuSceneBvhData | null): void {
  if (!bvh || !bvh.dynamicInstances) return;
  for (let i = 0; i < bvh.dynamicInstances.length; i++) {
    const entry = bvh.dynamicInstances[i];
    entry.prevModelMatrix.copy(entry.curModelMatrix);
    entry.movedThisFrame = false;
  }
}

/** Keep the static receiver builder and the instance table in agreement. */
export function movingRoots(scene: THREE.Scene, roots?: THREE.Object3D | THREE.Object3D[] | null): THREE.Object3D[] {
  const candidates = Array.isArray(roots) ? [...roots] : roots ? [roots] : [];
  scene.traverseVisible(obj => {
    if (obj.userData?.dynamicGI === true && !candidates.includes(obj)) candidates.push(obj);
  });
  const selected: THREE.Object3D[] = [];
  for (const root of candidates) {
    if (selected.length === MAX_TLAS_INSTANCES - 1) break;
    if (!root || selected.some(parent => isDescendantOrSelf(root, parent))) continue;
    root.updateWorldMatrix(true, true);
    const determinant = root.matrixWorld.determinant();
    if (Number.isFinite(determinant) && Math.abs(determinant) >= 1e-12) selected.push(root);
  }
  return selected;
}

export function buildGpuSceneBvh(
  scene: THREE.Scene,
  dynamicRootsOrRoot?: THREE.Object3D | THREE.Object3D[] | null,
  maxTriangles = 1_200_000,
  maxAtlasSize = ATLAS_MAX_SIZE
): GpuSceneBvhData {
  const t0 = performance.now();
  scene.updateMatrixWorld(true);

  const candidateRoots = movingRoots(scene, dynamicRootsOrRoot);

  interface DynBucket {
    root: THREE.Object3D;
    worldMat: THREE.Matrix4;
    invRoot: THREE.Matrix4;
    scaleSq: number;
    rawTris: number;
    maxTris: number;
    triCount: number;
    rawGeom: Float32Array;
    shadowEnds?: Float32Array;
    rawShade: Float32Array;
    rawSkipNee: Uint8Array;
    centroids: Float32Array;
    triMin: Float32Array;
    triMax: Float32Array;
    localMin: THREE.Vector3;
    localMax: THREE.Vector3;
    transTriCount: number;
    tMinX: number; tMinY: number; tMinZ: number;
    tMaxX: number; tMaxY: number; tMaxZ: number;
    blasRoot: number;
    triOffset: number;
    emissiveSlots: number[];
    emissiveTris: number[];
  }

  const dynBuckets: DynBucket[] = [];
  for (const r of candidateRoots) {
    const wm = r.matrixWorld;
    const re = wm.elements;
    const avgScale = (Math.hypot(re[0], re[1], re[2]) + Math.hypot(re[4], re[5], re[6]) + Math.hypot(re[8], re[9], re[10])) / 3.0;
    const scaleSq = avgScale > 1e-6 && Number.isFinite(avgScale) ? avgScale * avgScale : 1.0;
    dynBuckets.push({
      root: r,
      worldMat: wm,
      invRoot: wm.clone().invert(),
      scaleSq,
      rawTris: 0,
      maxTris: 0,
      triCount: 0,
      rawGeom: new Float32Array(0),
      rawShade: new Float32Array(0),
      rawSkipNee: new Uint8Array(0),
      centroids: new Float32Array(0),
      triMin: new Float32Array(0),
      triMax: new Float32Array(0),
      localMin: new THREE.Vector3(Infinity, Infinity, Infinity),
      localMax: new THREE.Vector3(-Infinity, -Infinity, -Infinity),
      transTriCount: 0,
      tMinX: Infinity, tMinY: Infinity, tMinZ: Infinity,
      tMaxX: -Infinity, tMaxY: -Infinity, tMaxZ: -Infinity,
      blasRoot: 0,
      triOffset: 0,
      emissiveSlots: [],
      emissiveTris: [],
    });
  }

  const findDynBucket = (obj: THREE.Object3D): number => {
    for (let i = 0; i < dynBuckets.length; i++) {
      if (isDescendantOrSelf(obj, dynBuckets[i].root)) return i;
    }
    return -1;
  };

  const texCache = new TriTexCache();
  const opacityContours=contourSetup(scene,maxTriangles,true);

  // Pass 1: count static & per-bucket dynamic triangles (including InstancedMesh & SkinnedMesh!) AND collect unique albedo maps
  const surfaceCatalog = new Map<THREE.Material, SurfaceCandidate>();
  let nextObjectId = 1;
  let staticRawTris = 0;
  let totalDynRawTris = 0;
  const atlasCandidateMap = new Map<string, AtlasCandidate>();

  // V42 Topology-Safe Triangle Budget: NEVER drop triangles with Swiss-cheese triStride!
  // Architectural occluders & normal meshes (<= 24k tris) ALWAYS retain 100% of triangles.
  // Only ultra-dense multi-million-tri sculpts exceeding safeLimit use watertight spatial vertex-grid clustering!
  const DENSE_MESH_PROTECT_TRIS = 24_000;
  let protectedTris = 0;
  let denseReducibleTris = 0;
  const meshGroupTriCounts = new Map<string, number>();

  scene.traverseVisible((obj) => {
    if (obj.userData?.isProxyOverlay) return;
    const mesh = obj as THREE.Mesh;
    if (!mesh.isMesh || !mesh.geometry || mesh.userData?.skipBvh) return;
    const instMesh = (mesh as THREE.InstancedMesh).isInstancedMesh ? (mesh as THREE.InstancedMesh) : null;
    const instCount = instMesh ? Math.max(0, instMesh.count) : 1;
    if (instCount === 0) return;

    const contour=opacityContours.get(mesh); const geom = contour ?? mesh.geometry;
    const posAttr = geom.getAttribute('position');
    if (!posAttr) return;
    const uvAttr = geom.getAttribute('uv');
    const idxAttr = geom.getIndex();
    const totalCount = idxAttr ? idxAttr.count : posAttr.count;
    const matList = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
    const groups =
      geom.groups && geom.groups.length > 0
        ? geom.groups
        : [{ start: 0, count: totalCount, materialIndex: 0 }];
    const dynIdx = findDynBucket(mesh);

    // IDs 1..2048 are exactly representable in the half-float G-buffer.
    // Beyond this, use the unmatched sentinel instead of aliasing another solid.
    mesh.userData.__bvhObjectId = nextObjectId <= 2048 ? nextObjectId++ : 0;
    let meshTotalTris = 0;
    for (const grp of groups) {
      const rawMat = (Array.isArray(mesh.material) ? matList[grp.materialIndex ?? 0] : mesh.material) as any;
      if (!rawMat || rawMat.visible === false) continue;
      const trans = sheetOpacity(rawMat)?1-rawMat.opacity:typeof rawMat.transmission === 'number' && Number.isFinite(rawMat.transmission) ? rawMat.transmission : 0.0;
      if(forwardAlpha(rawMat)&&!sheetOpacity(rawMat))continue;
        if (rawMat.opacity !== undefined && rawMat.opacity < 0.25 && trans <= 0.05 && !sheetOpacity(rawMat)) continue;

      const end = Math.min(grp.start + grp.count, totalCount);
      const grpTris = Math.max(0, Math.floor((end - grp.start) / 3)) * instCount;
      if (grpTris === 0) continue;
      meshTotalTris += grpTris;
      const entry = surfaceCatalog.get(rawMat);
      if (entry) {
        entry.triWeight += grpTris;
        entry.hasUv ||= !!uvAttr;
      } else {
        surfaceCatalog.set(rawMat, { mat: rawMat, triWeight: grpTris, hasUv: !!uvAttr });
      }
      if (dynIdx >= 0) {
        dynBuckets[dynIdx].rawTris += grpTris;
        totalDynRawTris += grpTris;
      } else {
        staticRawTris += grpTris;
      }

      const map: THREE.Texture | null = rawMat.map ?? null;
      if (map && uvAttr) {
        const existing = atlasCandidateMap.get(map.uuid);
        if (existing) {
          existing.triWeight += grpTris;
        } else {
          const dims = getTextureSourceDims(map);
          if (dims) {
            atlasCandidateMap.set(map.uuid, { tex: map, sw: dims.w, sh: dims.h, triWeight: grpTris });
          }
        }
      }
    }
    if (meshTotalTris > 0) {
      meshGroupTriCounts.set(mesh.uuid, meshTotalTris);
      if (meshTotalTris > DENSE_MESH_PROTECT_TRIS) {
        denseReducibleTris += meshTotalTris;
      } else {
        protectedTris += meshTotalTris;
      }
    }
  });

  const totalRawTris = staticRawTris + totalDynRawTris;
  const safeLimit = Math.max(32_768, maxTriangles | 0);
  const needTopologyDecimation = totalRawTris > safeLimit && denseReducibleTris > 0;
  const denseKeepRatio = needTopologyDecimation
    ? Math.max(0.08, Math.min(1.0, (safeLimit - protectedTris) / Math.max(denseReducibleTris, 1)))
    : 1.0;
  // Allocate safe cap (never truncates protected meshes)
  const staticMaxTris = Math.min(staticRawTris + 16, safeLimit + 65_536);

  // Build GPU Albedo Texture Atlas (up to 4096x4096 on desktop GPUs for 4x sharper reflections!)
  // Prefer the original color textures in a full atlas.
  for (const {mat,hasUv} of surfaceCatalog.values()) {
    const tex=mat.emissiveMap;
    if(!tex || !hasUv || tex.channel!==0 || !mat.emissiveIntensity || !mat.emissive ||
       (mat.emissive.r+mat.emissive.g+mat.emissive.b)<=0 ||
       atlasCandidateMap.has(tex.uuid) || atlasCandidateMap.size>=64)continue;
    const dim=getTextureSourceDims(tex);
    if(dim)atlasCandidateMap.set(tex.uuid,{tex,sw:dim.w,sh:dim.h,triWeight:0});
  }
  const atlas = buildAlbedoAtlas(Array.from(atlasCandidateMap.values()), maxAtlasSize);
  const surfaceAtlas = buildSurfaceAtlas(surfaceCatalog, atlas, maxAtlasSize);

  // Static (BLAS 0, world space) raw extraction buffers
  const sRawGeom = new Float32Array(Math.max(1, staticMaxTris) * TRI_GEOM_FLOATS);
  const sRawShade = new Float32Array(Math.max(1, staticMaxTris) * TRI_SHADE_FLOATS);
  const sRawSkipNee = new Uint8Array(Math.max(1, staticMaxTris));
  const sCentroids = new Float32Array(Math.max(1, staticMaxTris) * 3);
  const sTriMin = new Float32Array(Math.max(1, staticMaxTris) * 3);
  const sTriMax = new Float32Array(Math.max(1, staticMaxTris) * 3);

  // Per-object dynamic BLAS raw extraction buffers
  for (const b of dynBuckets) {
    if (b.rawTris > 0) {
      b.maxTris = Math.min(b.rawTris + 16, safeLimit + 32_768);
      b.rawGeom = new Float32Array(b.maxTris * TRI_GEOM_FLOATS);
      if (b.rawTris <= MAX_BOUND_FACES) b.shadowEnds = new Float32Array(b.maxTris * 6);
      b.rawShade = new Float32Array(b.maxTris * TRI_SHADE_FLOATS);
      b.rawSkipNee = new Uint8Array(b.maxTris);
      b.centroids = new Float32Array(b.maxTris * 3);
      b.triMin = new Float32Array(b.maxTris * 3);
      b.triMax = new Float32Array(b.maxTris * 3);
    }
  }

  const vA = new THREE.Vector3();
  const vB = new THREE.Vector3();
  const vC = new THREE.Vector3();
  const vN0 = new THREE.Vector3();
  const vN1 = new THREE.Vector3();
  const vN2 = new THREE.Vector3();
  const triangleTangent = new THREE.Vector3();
  const e1 = new THREE.Vector3();
  const e2 = new THREE.Vector3();
  const nrm = new THREE.Vector3();
  const col = new THREE.Color();
  const emi = new THREE.Color();
  const instCol = new THREE.Color();
  const instMat = new THREE.Matrix4();
  const composedWorldMat = new THREE.Matrix4();
  const localMat = new THREE.Matrix4();
  const normMat3 = new THREE.Matrix3();

  const boundsMin = new THREE.Vector3(Infinity, Infinity, Infinity);
  const boundsMax = new THREE.Vector3(-Infinity, -Infinity, -Infinity);

  let staticTransTriCount = 0;
  let hasRefractor=false;
  let stMinX = Infinity, stMinY = Infinity, stMinZ = Infinity;
  let stMaxX = -Infinity, stMaxY = -Infinity, stMaxZ = -Infinity;

  let staticTriCount = 0;

  const originalMasks:(FullMask&{root?:THREE.Object3D})[]=[];
  let coverageBudget=32768;
  // Pass 2: extract static + multi-object dynamic geometry (InstancedMesh + SkinnedMesh + vertexColors + alphaTest!)
  scene.traverseVisible((obj) => {
    if (obj.userData?.isProxyOverlay) return;
    const mesh = obj as THREE.Mesh;
    if (!mesh.isMesh || !mesh.geometry || mesh.userData?.skipBvh) return;
    const instMesh = (mesh as THREE.InstancedMesh).isInstancedMesh ? (mesh as THREE.InstancedMesh) : null;
    const skinnedMesh = (mesh as THREE.SkinnedMesh).isSkinnedMesh && (mesh as THREE.SkinnedMesh).skeleton
      ? (mesh as THREE.SkinnedMesh)
      : null;
    const instCount = instMesh ? Math.max(0, instMesh.count) : 1;
    if (instCount === 0) return;

    const contour=opacityContours.get(mesh); const geom = contour ?? mesh.geometry;
    const posAttr = geom.getAttribute('position');
    if (!posAttr) return;
    const normAttr = geom.getAttribute('normal');
    const tangentAttr = geom.getAttribute('tangent');
    const uvAttr = geom.getAttribute('uv');
    const colorAttr = geom.getAttribute('color');
    const idxAttr = geom.getIndex();
    const totalCount = idxAttr ? idxAttr.count : posAttr.count;
    const matList = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
    const groups =
      geom.groups && geom.groups.length > 0
        ? geom.groups
        : [{ start: 0, count: totalCount, materialIndex: 0 }];

    const dynIdx = findDynBucket(mesh);
    const dynBucket = dynIdx >= 0 ? dynBuckets[dynIdx] : null;
    const isDynamic = dynBucket !== null;

    const targetGeom = isDynamic ? dynBucket!.rawGeom : sRawGeom;
    const targetShade = isDynamic ? dynBucket!.rawShade : sRawShade;
    const targetSkipNee = isDynamic ? dynBucket!.rawSkipNee : sRawSkipNee;
    const targetMin = isDynamic ? dynBucket!.triMin : sTriMin;
    const targetMax = isDynamic ? dynBucket!.triMax : sTriMax;
    const targetCent = isDynamic ? dynBucket!.centroids : sCentroids;
    const targetCap = isDynamic ? dynBucket!.maxTris : staticMaxTris;
    const dynScaleSq = isDynamic ? dynBucket!.scaleSq : 1.0;

    for (let instIdx = 0; instIdx < instCount; instIdx++) {
      let worldMatrixForInst: THREE.Matrix4;
      let hasInstColor = false;
      if (instMesh) {
        instMesh.getMatrixAt(instIdx, instMat);
        composedWorldMat.multiplyMatrices(mesh.matrixWorld, instMat);
        worldMatrixForInst = composedWorldMat;
        if (instMesh.instanceColor) {
          instMesh.getColorAt(instIdx, instCol);
          hasInstColor = true;
        }
      } else {
        worldMatrixForInst = mesh.matrixWorld;
      }

      const triMat = isDynamic ? localMat.multiplyMatrices(dynBucket!.invRoot, worldMatrixForInst) : worldMatrixForInst;
      normMat3.getNormalMatrix(triMat);
      const mirrorSign = triMat.determinant() < 0 ? -1 : 1;

      for (const grp of groups) {
        const rawMat = (Array.isArray(mesh.material) ? matList[grp.materialIndex ?? 0] : mesh.material) as any;
        if (!rawMat || rawMat.visible === false) continue;

        const layer=sheetOpacity(rawMat);const rawTrans = layer?(rawMat.map?1:1-rawMat.opacity):rawMat.transmission;
        const transmission =
          typeof rawTrans === 'number' && Number.isFinite(rawTrans)
            ? Math.min(1.0, Math.max(0.0, rawTrans))
            : 0.0;
        if(forwardAlpha(rawMat)&&!sheetOpacity(rawMat))continue;
        if (rawMat.opacity !== undefined && rawMat.opacity < 0.25 && transmission <= 0.05) continue;

        if (rawMat.color) col.copy(rawMat.color);
        else col.setRGB(0.8, 0.8, 0.8);
        if (hasInstColor) col.multiply(instCol);

        // V29/V52.6 Separate visual emission from explicit NEE membership: keep soft lamp/pendant glow in triShadeData
        // for mirrors & glossy reflections, but cap skipEmissiveNEE surfaces (<= 1.35) so an analytical PointLight's
        // glowing bulb mesh NEVER double-lights diffuse GI or sprays 24x unimportance-sampled fireflies into ReSTIR!
        const emiInt = typeof rawMat.emissiveIntensity === 'number' && Number.isFinite(rawMat.emissiveIntensity) ? rawMat.emissiveIntensity : 1.0;
        const skipNeeFlag = rawMat.userData?.skipEmissiveNEE ? 1 : 0;
        const bvhEmiInt = skipNeeFlag ? Math.min(emiInt, 1.35) : emiInt;
        if (rawMat.emissive) emi.copy(rawMat.emissive).multiplyScalar(bvhEmiInt);
        else emi.setRGB(0, 0, 0);

        const rgh = typeof rawMat.roughness === 'number' && Number.isFinite(rawMat.roughness) ? Math.min(1.0, Math.max(0.0, rawMat.roughness)) : 0.85;
        const met = typeof rawMat.metalness === 'number' && Number.isFinite(rawMat.metalness) ? Math.min(1.0, Math.max(0.0, rawMat.metalness)) : 0.0;
        const map: THREE.Texture | null = rawMat.map ?? null;
        const emiMap: THREE.Texture | null = rawMat.emissiveMap ?? null;
        const rghMap: THREE.Texture | null = layer?null:(rawMat.roughnessMap ?? null);
        const metMap: THREE.Texture | null = rawMat.metalnessMap ?? null;
        const useVertexColors = Boolean(rawMat.vertexColors && colorAttr);
        const alphaCutoff =
          typeof rawMat.alphaTest === 'number' && rawMat.alphaTest > 0.05
            ? rawMat.alphaTest
            : rawMat.transparent && map && transmission <= 0.05
              ? 0.2
              : 0.0;
        const checkAlphaCutout = alphaCutoff > 0.0 && map !== null && uvAttr !== undefined;

        const isTransmissive = transmission > 0.05;
        const rawIor = layer?1:rawMat.ior;
        const ior =
          typeof rawIor === 'number' && Number.isFinite(rawIor) && rawIor > 0
            ? Math.min(4.0, Math.max(1.0, rawIor))
            : 1.5;

        let e1W = 1000.0;
        let packedTransOrSss = transmission;
        if (isTransmissive) {
          const rawAttenDist = rawMat.attenuationDistance;
          if (typeof rawAttenDist === 'number' && Number.isFinite(rawAttenDist) && rawAttenDist > 0) {
            e1W = Math.min(1000.0, Math.max(0.002, rawAttenDist));
          }
        } else {
          const rawSss = rawMat.userData?.sss;
          if (rawSss && typeof rawSss === 'object') {
            const rawWeight = rawSss.weight;
            const clampedWeight =
              typeof rawWeight === 'number' && Number.isFinite(rawWeight)
                ? Math.min(1.0, Math.max(0.0, rawWeight))
                : 0.0;
            if (clampedWeight > 0.0) {
              const rawThickness = rawSss.thickness;
              const clampedThickness =
                typeof rawThickness === 'number' && Number.isFinite(rawThickness)
                  ? Math.min(10.0, Math.max(0.01, rawThickness))
                  : 0.25;
              e1W = clampedThickness;
              packedTransOrSss = -clampedWeight;
            }
          }
        }

        let baseR = col.r, baseG = col.g, baseB = col.b;
        if (isTransmissive && rawMat.attenuationColor) {
          const ac = rawMat.attenuationColor as THREE.Color;
          if (Math.abs(ac.r - 1.0) > 1e-3 || Math.abs(ac.g - 1.0) > 1e-3 || Math.abs(ac.b - 1.0) > 1e-3) {
            baseR = ac.r;
            baseG = ac.g;
            baseB = ac.b;
          }
        }

        let atlasIdx = -1.0;
        let flipYFlag = 0.0;
        if (map && uvAttr) {
          const slot = atlas.texUuidToSlot.get(map.uuid);
          if (slot !== undefined) {
            atlasIdx = slot;
            flipYFlag = map.flipY ? 1.0 : 0.0;
          }
        }

        let hasUvXform = false;
        let um0 = 1, um1 = 0, um3 = 0, um4 = 1, um6 = 0, um7 = 0;
        if (atlasIdx >= 0 && map && uvAttr) {
          if (
            map.repeat.x !== 1 || map.repeat.y !== 1 ||
            map.offset.x !== 0 || map.offset.y !== 0 ||
            map.rotation !== 0 || !map.matrixAutoUpdate
          ) {
            if (map.matrixAutoUpdate) map.updateMatrix();
            const te = map.matrix.elements;
            um0 = te[0]; um1 = te[1];
            um3 = te[3]; um4 = te[4];
            um6 = te[6]; um7 = te[7];
            hasUvXform = true;
          }
        }

        const needFallbackMapSample = atlasIdx < 0 && map !== null && uvAttr !== undefined && !isTransmissive;
        const needEmiMapSample = emiMap !== null && uvAttr !== undefined;
        const hasSurfaceMaps = rawMat.normalMap || rghMap || metMap;
        const materialId = uvAttr || isTransmissive || !hasSurfaceMaps ? (rawMat.userData.__bvhMaterialId ?? 0) : 0;
        const surfaceId = mesh.userData.__bvhObjectId * 256 + materialId;
        if(contour && checkAlphaCutout && materialId && atlasIdx>=0){
          const geo=mesh.geometry, idx=geo.index, p=geo.attributes.position, u=geo.attributes.uv, n=geo.attributes.normal;
          const count=(idx?.count??p.count)/3;
          if(u && count>0 && Number.isInteger(count) && count<=coverageBudget){
            const geom=new Float32Array(count*12), shade=new Float32Array(count*24);
            const coord=(k:number)=>idx?idx.getX(k):k;
            for(let j=0;j<count;j++){
              const ia=coord(j*3),ib=coord(j*3+1),ic=coord(j*3+2);
              vA.fromBufferAttribute(p,ia).applyMatrix4(triMat);
              vB.fromBufferAttribute(p,ib).applyMatrix4(triMat);
              vC.fromBufferAttribute(p,ic).applyMatrix4(triMat);
              e1.subVectors(vB,vA); e2.subVectors(vC,vA);
              nrm.crossVectors(e1,e2).normalize();
              const base=j*24;
              vA.toArray(geom,12*j); e1.toArray(geom,12*j+4);e2.toArray(geom,12*j+8);
              nrm.toArray(shade,base);
              shade[base+3]=rgh;
              for(let k=0;k<3;k++){
                const ix=coord(3*j+k),x=u.getX(ix),y=u.getY(ix);
                shade[base+12+2*k]=um0*x+um3*y+um6;
                shade[base+13+2*k]=um1*x+um4*y+um7;
                if(n){
                  vN0.fromBufferAttribute(n,ix).applyNormalMatrix(normMat3);
                  shade[base+20+k]=encodeOctNormalToF32(vN0.x,vN0.y,vN0.z);
                }
              }
              shade[base+18]=atlasIdx; shade[base+19]=flipYFlag?1:-1;
              shade[base+23]=n?surfaceId:-surfaceId;
            }
            originalMasks.push({g:geom,s:shade,root:dynBucket?.root,slot:0,count});
            coverageBudget-=count;
          }
        }
        const needTangent = !!(uvAttr && rawMat.normalMap && surfaceAtlas.materials[materialId * SURFACE_FLOATS + 10] > 0);
        const needRghSample = Boolean(uvAttr && rghMap);
        const needMetSample = Boolean(uvAttr && metMap);

        const end = Math.min(grp.start + grp.count, totalCount);
        const meshTris = meshGroupTriCounts.get(mesh.uuid) ?? 0;
        // V42 Topology-preserving spatial vertex-grid clustering ONLY on ultra-dense meshes (>24k tris) when scene > safeLimit
        let clusterCellId: Int32Array | null = null;
        let clusterPos: Float32Array | null = null;
        if (needTopologyDecimation && !skinnedMesh && meshTris > DENSE_MESH_PROTECT_TRIS && denseKeepRatio < 0.99) {
          if (!geom.boundingBox) geom.computeBoundingBox();
          const bb = geom.boundingBox;
          if (bb) {
            const bSizeX = Math.max(1e-5, bb.max.x - bb.min.x);
            const bSizeY = Math.max(1e-5, bb.max.y - bb.min.y);
            const bSizeZ = Math.max(1e-5, bb.max.z - bb.min.z);
            const diag = Math.hypot(bSizeX, bSizeY, bSizeZ);
            const targetMeshTris = Math.max(8_000, Math.floor((meshTris / instCount) * denseKeepRatio));
            const gridRes = Math.max(24, Math.min(256, Math.round(Math.sqrt(targetMeshTris * 0.55))));
            const invCell = gridRes / Math.max(diag, 1e-5);
            const vCnt = posAttr.count;
            clusterCellId = new Int32Array(vCnt);
            const cellMap = new Map<string, number>();
            const sumX: number[] = [];
            const sumY: number[] = [];
            const sumZ: number[] = [];
            const cnt: number[] = [];
            for (let v = 0; v < vCnt; v++) {
              const px = posAttr.getX(v), py = posAttr.getY(v), pz = posAttr.getZ(v);
              const gx = Math.floor((px - bb.min.x) * invCell);
              const gy = Math.floor((py - bb.min.y) * invCell);
              const gz = Math.floor((pz - bb.min.z) * invCell);
              const ck = `${gx},${gy},${gz}`;
              let cid = cellMap.get(ck);
              if (cid === undefined) {
                cid = sumX.length;
                cellMap.set(ck, cid);
                sumX.push(px); sumY.push(py); sumZ.push(pz); cnt.push(1);
              } else {
                sumX[cid] += px; sumY[cid] += py; sumZ[cid] += pz; cnt[cid] += 1;
              }
              clusterCellId[v] = cid;
            }
            clusterPos = new Float32Array(sumX.length * 3);
            for (let c = 0; c < sumX.length; c++) {
              const invC = 1.0 / cnt[c];
              clusterPos[c * 3 + 0] = sumX[c] * invC;
              clusterPos[c * 3 + 1] = sumY[c] * invC;
              clusterPos[c * 3 + 2] = sumZ[c] * invC;
            }
          }
        }

        for (let k = grp.start; k + 2 < end; k += 3) {
          const writeIdx = isDynamic ? dynBucket!.triCount : staticTriCount;
          if (writeIdx >= targetCap) break;

          const i0 = idxAttr ? idxAttr.getX(k) : k;
          const i1 = idxAttr ? idxAttr.getX(k + 1) : k + 1;
          const i2 = idxAttr ? idxAttr.getX(k + 2) : k + 2;

          if (clusterCellId && clusterPos) {
            const c0 = clusterCellId[i0];
            const c1 = clusterCellId[i1];
            const c2 = clusterCellId[i2];
            if (c0 === c1 || c1 === c2 || c2 === c0) continue; // Collapsed degenerate tri — 0 holes!
            vA.set(clusterPos[c0 * 3], clusterPos[c0 * 3 + 1], clusterPos[c0 * 3 + 2]);
            vB.set(clusterPos[c1 * 3], clusterPos[c1 * 3 + 1], clusterPos[c1 * 3 + 2]);
            vC.set(clusterPos[c2 * 3], clusterPos[c2 * 3 + 1], clusterPos[c2 * 3 + 2]);
          } else {
            vA.fromBufferAttribute(posAttr, i0);
            vB.fromBufferAttribute(posAttr, i1);
            vC.fromBufferAttribute(posAttr, i2);
          }
          if (skinnedMesh) {
            skinnedMesh.applyBoneTransform(i0, vA);
            skinnedMesh.applyBoneTransform(i1, vB);
            skinnedMesh.applyBoneTransform(i2, vC);
          }
          vA.applyMatrix4(triMat);
          vB.applyMatrix4(triMat);
          vC.applyMatrix4(triMat);

          if (
            !Number.isFinite(vA.x) || !Number.isFinite(vA.y) || !Number.isFinite(vA.z) ||
            !Number.isFinite(vB.x) || !Number.isFinite(vB.y) || !Number.isFinite(vB.z) ||
            !Number.isFinite(vC.x) || !Number.isFinite(vC.y) || !Number.isFinite(vC.z)
          ) {
            continue;
          }

          e1.subVectors(vB, vA);
          e2.subVectors(vC, vA);
          nrm.crossVectors(e1, e2);
          const len = nrm.length();
          if (!Number.isFinite(len) || len <= 1e-12 || (isDynamic ? len * dynScaleSq < 1e-7 : len < 1e-7)) continue;
          nrm.divideScalar(len);

          let tangentCode = 1;
          let u0 = 0, v0uv = 0, u1 = 0, v1uv = 0, u2 = 0, v2uv = 0;
          if (uvAttr) {
            u0 = uvAttr.getX(i0); v0uv = uvAttr.getY(i0);
            u1 = uvAttr.getX(i1); v1uv = uvAttr.getY(i1);
            u2 = uvAttr.getX(i2); v2uv = uvAttr.getY(i2);
            if (!Number.isFinite(u0) || !Number.isFinite(v0uv)) { u0 = 0; v0uv = 0; }
            if (!Number.isFinite(u1) || !Number.isFinite(v1uv)) { u1 = 0; v1uv = 0; }
            if (!Number.isFinite(u2) || !Number.isFinite(v2uv)) { u2 = 0; v2uv = 0; }
            if (needTangent) {
              // Prefer authored tangents. In their absence use the UV derivative
              // of the actual (possibly skinned) triangle, including mirrored UVs.
              if (tangentAttr && !skinnedMesh && tangentAttr.itemSize >= 4) {
                triangleTangent.set(
                  tangentAttr.getX(i0) + tangentAttr.getX(i1) + tangentAttr.getX(i2),
                  tangentAttr.getY(i0) + tangentAttr.getY(i1) + tangentAttr.getY(i2),
                  tangentAttr.getZ(i0) + tangentAttr.getZ(i1) + tangentAttr.getZ(i2)
                ).transformDirection(triMat);
                tangentCode = packTangent(triangleTangent, tangentAttr.getW(i0) * mirrorSign);
              }
              if (tangentCode === 1) {
                const dv1 = v1uv - v0uv, dv2 = v2uv - v0uv;
                const det = (u1 - u0) * dv2 - (u2 - u0) * dv1;
                if (Math.abs(det) > 1e-12) {
                  triangleTangent.copy(e1).multiplyScalar(dv2).addScaledVector(e2, -dv1).multiplyScalar(Math.sign(det));
                  tangentCode = packTangent(triangleTangent, det);
                }
              }
            }
            if (hasUvXform) {
              const tu0 = um0 * u0 + um3 * v0uv + um6;
              const tv0 = um1 * u0 + um4 * v0uv + um7;
              const tu1 = um0 * u1 + um3 * v1uv + um6;
              const tv1 = um1 * u1 + um4 * v1uv + um7;
              const tu2 = um0 * u2 + um3 * v2uv + um6;
              const tv2 = um1 * u2 + um4 * v2uv + um7;
              u0 = tu0; v0uv = tv0;
              u1 = tu1; v1uv = tv1;
              u2 = tu2; v2uv = tv2;
            }
          }

          if (checkAlphaCutout && !contour) {
            const cuA = (u0 + u1 + u2) * (1 / 3);
            const cvA = (v0uv + v1uv + v2uv) * (1 / 3);
            const maxAlpha = Math.max(
              texCache.sampleAlpha(map, cuA, cvA),
              texCache.sampleAlpha(map, u0, v0uv),
              texCache.sampleAlpha(map, u1, v1uv),
              texCache.sampleAlpha(map, u2, v2uv)
            );
            if (maxAlpha < alphaCutoff) continue;
          }

          let ar = baseR, ag = baseG, ab = baseB;
          if (useVertexColors && colorAttr) {
            const vr = (colorAttr.getX(i0) + colorAttr.getX(i1) + colorAttr.getX(i2)) * (1 / 3);
            const vg = (colorAttr.getY(i0) + colorAttr.getY(i1) + colorAttr.getY(i2)) * (1 / 3);
            const vb = (colorAttr.getZ(i0) + colorAttr.getZ(i1) + colorAttr.getZ(i2)) * (1 / 3);
            if (Number.isFinite(vr) && Number.isFinite(vg) && Number.isFinite(vb)) {
              ar *= Math.max(0, vr);
              ag *= Math.max(0, vg);
              ab *= Math.max(0, vb);
            }
          }

          let er = emi.r, eg = emi.g, eb = emi.b;
          let triRgh = layer?0:rgh;
          let triMet = met;
          if (needFallbackMapSample || needEmiMapSample || needRghSample || needMetSample) {
            const cu = (u0 + u1 + u2) * (1 / 3);
            const cv = (v0uv + v1uv + v2uv) * (1 / 3);
            if (needFallbackMapSample) {
              const [tr, tg, tb] = texCache.sampleLinear(map, cu, cv, true);
              ar *= tr; ag *= tg; ab *= tb;
            }
            if (needEmiMapSample) {
              const [tr, tg, tb] = texCache.sampleLinear(emiMap, cu, cv, true);
              er *= tr; eg *= tg; eb *= tb;
            }
            if (needRghSample && needMetSample && rghMap === metMap) {
              const [, tg, tb] = texCache.sampleLinear(rghMap, cu, cv, false);
              triRgh = Math.min(1.0, Math.max(0.0, rgh * tg));
              triMet = Math.min(1.0, Math.max(0.0, met * tb));
            } else {
              if (needRghSample) {
                const [, tg] = texCache.sampleLinear(rghMap, cu, cv, false);
                triRgh = Math.min(1.0, Math.max(0.0, rgh * tg));
              }
              if (needMetSample) {
                const [, , tb] = texCache.sampleLinear(metMap, cu, cv, false);
                triMet = Math.min(1.0, Math.max(0.0, met * tb));
              }
            }
          }

          const go = writeIdx * TRI_GEOM_FLOATS;
          targetGeom[go + 0] = vA.x; targetGeom[go + 1] = vA.y; targetGeom[go + 2] = vA.z; targetGeom[go + 3] = ior;
          targetGeom[go + 4] = e1.x; targetGeom[go + 5] = e1.y; targetGeom[go + 6] = e1.z; targetGeom[go + 7] = e1W;
          targetGeom[go + 8] = e2.x; targetGeom[go + 9] = e2.y; targetGeom[go + 10] = e2.z; targetGeom[go + 11] = packedTransOrSss;

          let packN0 = 0.0, packN1 = 0.0, packN2 = 0.0, hasSmoothN = 0.0;
          if (normAttr && !skinnedMesh) {
            vN0.fromBufferAttribute(normAttr, i0).applyMatrix3(normMat3);
            vN1.fromBufferAttribute(normAttr, i1).applyMatrix3(normMat3);
            vN2.fromBufferAttribute(normAttr, i2).applyMatrix3(normMat3);
            const l0 = vN0.lengthSq(), l1 = vN1.lengthSq(), l2 = vN2.lengthSq();
            if (Number.isFinite(l0) && Number.isFinite(l1) && Number.isFinite(l2) && l0 > 1e-8 && l1 > 1e-8 && l2 > 1e-8) {
              vN0.multiplyScalar(1.0 / Math.sqrt(l0));
              vN1.multiplyScalar(1.0 / Math.sqrt(l1));
              vN2.multiplyScalar(1.0 / Math.sqrt(l2));
              packN0 = encodeOctNormalToF32(vN0.x, vN0.y, vN0.z);
              packN1 = encodeOctNormalToF32(vN1.x, vN1.y, vN1.z);
              packN2 = encodeOctNormalToF32(vN2.x, vN2.y, vN2.z);
              hasSmoothN = 1.0;
            }
          }

          const so = writeIdx * TRI_SHADE_FLOATS;
          targetShade[so + 0] = nrm.x; targetShade[so + 1] = nrm.y; targetShade[so + 2] = nrm.z; targetShade[so + 3] = triRgh;
          targetShade[so + 4] = ar;    targetShade[so + 5] = ag;    targetShade[so + 6] = ab;    targetShade[so + 7] = triMet;
          targetShade[so + 8] = er;    targetShade[so + 9] = eg;    targetShade[so + 10] = eb;   targetShade[so + 11] = packedTransOrSss;
          targetShade[so + 12] = u0;   targetShade[so + 13] = v0uv; targetShade[so + 14] = u1;   targetShade[so + 15] = v1uv;
          targetShade[so + 16] = u2;   targetShade[so + 17] = v2uv; targetShade[so + 18] = atlasIdx; targetShade[so + 19] = flipYFlag ? tangentCode : -tangentCode;
          targetShade[so + 20] = packN0; targetShade[so + 21] = packN1; targetShade[so + 22] = packN2; targetShade[so + 23] = hasSmoothN ? surfaceId : -surfaceId;
          targetSkipNee[writeIdx] = skipNeeFlag;

          const mnX = Math.min(vA.x, vB.x, vC.x);
          const mnY = Math.min(vA.y, vB.y, vC.y);
          const mnZ = Math.min(vA.z, vB.z, vC.z);
          const mxX = Math.max(vA.x, vB.x, vC.x);
          const mxY = Math.max(vA.y, vB.y, vC.y);
          const mxZ = Math.max(vA.z, vB.z, vC.z);

          const c3 = writeIdx * 3;
          targetMin[c3 + 0] = mnX; targetMin[c3 + 1] = mnY; targetMin[c3 + 2] = mnZ;
          targetMax[c3 + 0] = mxX; targetMax[c3 + 1] = mxY; targetMax[c3 + 2] = mxZ;
          targetCent[c3 + 0] = (mnX + mxX) * 0.5;
          targetCent[c3 + 1] = (mnY + mxY) * 0.5;
          targetCent[c3 + 2] = (mnZ + mxZ) * 0.5;

          if (isDynamic) {
            const b = dynBucket!;
            if (b.shadowEnds) {
              vB.toArray(b.shadowEnds, writeIdx * 6);
              vC.toArray(b.shadowEnds, writeIdx * 6 + 3);
            }
            if (mnX < b.localMin.x) b.localMin.x = mnX;
            if (mnY < b.localMin.y) b.localMin.y = mnY;
            if (mnZ < b.localMin.z) b.localMin.z = mnZ;
            if (mxX > b.localMax.x) b.localMax.x = mxX;
            if (mxY > b.localMax.y) b.localMax.y = mxY;
            if (mxZ > b.localMax.z) b.localMax.z = mxZ;

            if (isTransmissive) {
              b.transTriCount++;
              if(!layer)hasRefractor=true;
              if (mnX < b.tMinX) b.tMinX = mnX;
              if (mnY < b.tMinY) b.tMinY = mnY;
              if (mnZ < b.tMinZ) b.tMinZ = mnZ;
              if (mxX > b.tMaxX) b.tMaxX = mxX;
              if (mxY > b.tMaxY) b.tMaxY = mxY;
              if (mxZ > b.tMaxZ) b.tMaxZ = mxZ;
            }
            b.triCount++;
          } else {
            if (mnX < boundsMin.x) boundsMin.x = mnX;
            if (mnY < boundsMin.y) boundsMin.y = mnY;
            if (mnZ < boundsMin.z) boundsMin.z = mnZ;
            if (mxX > boundsMax.x) boundsMax.x = mxX;
            if (mxY > boundsMax.y) boundsMax.y = mxY;
            if (mxZ > boundsMax.z) boundsMax.z = mxZ;

            if (isTransmissive) {
              staticTransTriCount++;
              if(!layer)hasRefractor=true;
              if (mnX < stMinX) stMinX = mnX;
              if (mnY < stMinY) stMinY = mnY;
              if (mnZ < stMinZ) stMinZ = mnZ;
              if (mxX > stMaxX) stMaxX = mxX;
              if (mxY > stMaxY) stMaxY = mxY;
              if (mxZ > stMaxZ) stMaxZ = mxZ;
            }
            staticTriCount++;
          }
        }
      }
    }
  });

  const activeDynBuckets = dynBuckets.filter((b) => b.triCount > 0);
  let totalDynTriCount = 0;
  let totalDynTransCount = 0;
  for (const b of activeDynBuckets) {
    totalDynTriCount += b.triCount;
    totalDynTransCount += b.transTriCount;
  }
  const triCount = staticTriCount + totalDynTriCount;

  if (triCount === 0) {
    const dummyGeom = new Float32Array(TRI_GEOM_FLOATS);
    dummyGeom[3] = 1.5;
    dummyGeom[7] = 1000.0;
    const dummyShade = new Float32Array(TRI_SHADE_FLOATS);
    dummyShade[18] = -1.0;

    const dummyNodesBuf = new ArrayBuffer(BVH_NODE_BYTES);
    const dummyNodesF32 = new Float32Array(dummyNodesBuf);
    const dummyNodesU32 = new Uint32Array(dummyNodesBuf);
    for (let s = 0; s < 4; s++) {
      dummyNodesF32[0  + s] = 1e30;
      dummyNodesF32[4  + s] = 1e30;
      dummyNodesF32[8  + s] = 1e30;
      dummyNodesF32[12 + s] = -1e30;
      dummyNodesF32[16 + s] = -1e30;
      dummyNodesF32[20 + s] = -1e30;
      dummyNodesU32[24 + s] = 0;
    }

    const emptyInst = new Float32Array(MAX_TLAS_INSTANCES * TLAS_INSTANCE_FLOATS);
    emptyInst[0] = 1; emptyInst[5] = 1; emptyInst[10] = 1; emptyInst[15] = 1;
    emptyInst[16] = 1; emptyInst[21] = 1; emptyInst[26] = 1; emptyInst[31] = 1;
    emptyInst[32] = 1e7; emptyInst[33] = 1e7; emptyInst[34] = 1e7; emptyInst[35] = uintBitsToFloat(0);
    emptyInst[36] = 1e7; emptyInst[37] = 1e7; emptyInst[38] = 1e7; emptyInst[39] = 0.0;

    return {
      nodeCount: 1,
      triCount: 0,
      emissiveCount: 0,
      emissiveTotalPower: 0,
      nodesBuf: dummyNodesBuf,
      triGeomData: dummyGeom,
      triShadeData: dummyShade,
      emissiveTriData: new Float32Array(EMISSIVE_TRI_FLOATS),
      boundsMin: new THREE.Vector3(-1, -1, -1),
      boundsMax: new THREE.Vector3(1, 1, 1),
      buildMs: performance.now() - t0,
      atlasData: atlas.atlasData,
      atlasWidth: atlas.atlasWidth,
      atlasHeight: atlas.atlasHeight,
      atlasRects: atlas.atlasRects,
      atlasTexCount: atlas.atlasTexCount,
      surfaceAtlas,
      transmissiveTriCount: 0, hasRefractor:false,
      transmissiveBoundsCenter: new THREE.Vector3(0, 0, 0),
      transmissiveBoundsRadius: 0,
      transmissionSpheres: new Float32Array(MAX_TLAS_INSTANCES * 4),
      instanceCount: 1,
      instanceUniformData: emptyInst,
      dynamicInstances: [],
      dynamicRoot: null,
      dynamicBlasRoot: 0,
      dynamicLocalBoundsMin: new THREE.Vector3(0, 0, 0),
      dynamicLocalBoundsMax: new THREE.Vector3(0, 0, 0),
      dynamicTransLocalCenter: new THREE.Vector3(0, 0, 0),
      dynamicTransLocalRadius: 0,
      dynamicHasTransmissive: false,
      staticHasTransmissive: false,
      staticTransCenter: new THREE.Vector3(0, 0, 0),
      staticTransRadius: 0,
      dynamicEmissiveCount: 0,
      dynamicEmissiveMap: new Uint32Array(0),
    };
  }

  // V16 4-Wide SoA Leaf-Free SAH BVH4: worst-case internal nodes <= triCount + 1 (typically ~0.12-0.15 * N!)
  const maxStaticNodes = staticTriCount > 0 ? Math.max(4, staticTriCount + 4) : 1;
  const maxDynNodes = totalDynTriCount > 0 ? Math.max(4, totalDynTriCount + activeDynBuckets.length * 4) : 0;
  const maxNodes = Math.max(4, maxStaticNodes + maxDynNodes + 16);
  const nodesBuf = new ArrayBuffer(maxNodes * BVH_NODE_BYTES);
  const nodesF32 = new Float32Array(nodesBuf);
  const nodesU32 = new Uint32Array(nodesBuf);
  let nodeCount = 0;

  const writeEmptyBvh4Node = (nodeIdx: number): void => {
    const no = nodeIdx * BVH_NODE_FLOATS;
    for (let s = 0; s < 4; s++) {
      nodesF32[no + 0  + s] = 1e30;
      nodesF32[no + 4  + s] = 1e30;
      nodesF32[no + 8  + s] = 1e30;
      nodesF32[no + 12 + s] = -1e30;
      nodesF32[no + 16 + s] = -1e30;
      nodesF32[no + 20 + s] = -1e30;
      nodesU32[no + 24 + s] = 0;
    }
  };

  // Reusable 12-bin SAH scratch arrays
  const BINS = 12;
  const binCnt = new Int32Array(BINS);
  const binMinX = new Float32Array(BINS);
  const binMinY = new Float32Array(BINS);
  const binMinZ = new Float32Array(BINS);
  const binMaxX = new Float32Array(BINS);
  const binMaxY = new Float32Array(BINS);
  const binMaxZ = new Float32Array(BINS);
  const leftArea = new Float32Array(BINS - 1);
  const leftCnt = new Int32Array(BINS - 1);
  const cMinArr = new Float32Array(3);
  const cMaxArr = new Float32Array(3);

  const surfaceArea = (mnX: number, mnY: number, mnZ: number, mxX: number, mxY: number, mxZ: number) => {
    const dx = Math.max(0, mxX - mnX);
    const dy = Math.max(0, mxY - mnY);
    const dz = Math.max(0, mxZ - mnZ);
    return dx * dy + dy * dz + dz * dx;
  };

  interface BuildRes {
    meta: number;
    minX: number; minY: number; minZ: number;
    maxX: number; maxY: number; maxZ: number;
  }

  /**
   * Builds one 12-bin SAH binary tree in temporary flat typed arrays, then collapses it top-down
   * into DFS-preorder 4-Wide SoA Leaf-Free BVH4 nodes in `nodesBuf`.
   * Guarantees the root of the BLAS at `blasStartNode` is ALWAYS a 4-wide node (wrapping <=8-tri
   * single-leaf roots into slot 0 with slots 1..3 empty) so traversal starts uniformly at `blasRoot`.
   */
  function buildBlas(
    bTriMin: Float32Array,
    bTriMax: Float32Array,
    bCentroids: Float32Array,
    perm: Uint32Array,
    triBaseOffset: number
  ): BuildRes {
    // Stage 1: Build clean 12-bin SAH intermediate binary tree (worst case <= 2*N - 1 binary nodes)
    const maxBinNodes = Math.max(4, perm.length * 2 + 4);
    const btMinX = new Float32Array(maxBinNodes);
    const btMinY = new Float32Array(maxBinNodes);
    const btMinZ = new Float32Array(maxBinNodes);
    const btMaxX = new Float32Array(maxBinNodes);
    const btMaxY = new Float32Array(maxBinNodes);
    const btMaxZ = new Float32Array(maxBinNodes);
    const btLeft = new Int32Array(maxBinNodes);   // >= 0: left child index; -1: leaf
    const btRight = new Int32Array(maxBinNodes);  // >= 0: right child index; -1: leaf
    const btMeta = new Uint32Array(maxBinNodes);  // leaf meta when btLeft < 0, else 0
    const btCount = new Int32Array(maxBinNodes);  // subtree triangle count (tie-breaker for collapse)
    let btNodeCount = 0;

    function buildBinNode(start: number, count: number, preserve = false): number {
      const bIdx = btNodeCount++;

      // Compute node tight AABB and centroid AABB
      let bMinX = Infinity, bMinY = Infinity, bMinZ = Infinity;
      let bMaxX = -Infinity, bMaxY = -Infinity, bMaxZ = -Infinity;
      let cMinX = Infinity, cMinY = Infinity, cMinZ = Infinity;
      let cMaxX = -Infinity, cMaxY = -Infinity, cMaxZ = -Infinity;

      for (let i = start; i < start + count; i++) {
        const t3 = perm[i] * 3;
        const x0 = bTriMin[t3], y0 = bTriMin[t3 + 1], z0 = bTriMin[t3 + 2];
        const x1 = bTriMax[t3], y1 = bTriMax[t3 + 1], z1 = bTriMax[t3 + 2];
        if (x0 < bMinX) bMinX = x0; if (y0 < bMinY) bMinY = y0; if (z0 < bMinZ) bMinZ = z0;
        if (x1 > bMaxX) bMaxX = x1; if (y1 > bMaxY) bMaxY = y1; if (z1 > bMaxZ) bMaxZ = z1;

        const cx = bCentroids[t3], cy = bCentroids[t3 + 1], cz = bCentroids[t3 + 2];
        if (cx < cMinX) cMinX = cx; if (cy < cMinY) cMinY = cy; if (cz < cMinZ) cMinZ = cz;
        if (cx > cMaxX) cMaxX = cx; if (cy > cMaxY) cMaxY = cy; if (cz > cMaxZ) cMaxZ = cz;
      }

      // Pad slightly to avoid zero-thickness axis precision issues
      btMinX[bIdx] = bMinX - 1e-4;
      btMinY[bIdx] = bMinY - 1e-4;
      btMinZ[bIdx] = bMinZ - 1e-4;
      btMaxX[bIdx] = bMaxX + 1e-4;
      btMaxY[bIdx] = bMaxY + 1e-4;
      btMaxZ[bIdx] = bMaxZ + 1e-4;
      btCount[bIdx] = count;

      // L2-cache-optimal leaf size (<= 4 tris)
      if (count <= 2) {
        btLeft[bIdx] = -1;
        btRight[bIdx] = -1;
        btMeta[bIdx] = (((count & 0xff) << 24) | ((triBaseOffset + start) & 0x00ffffff)) >>> 0;
        return bIdx;
      }


      if(preserve || count<=4){
        const left = Math.floor(count/2);
        btLeft[bIdx] = buildBinNode(start,left,true);
        btRight[bIdx] = buildBinNode(start+left,count-left,true);
        btMeta[bIdx]=0;
        return bIdx;
      }
// Binned SAH across all 3 axes
      let bestAxis = -1;
      let bestSplitPos = 0;
      let bestCost = count * surfaceArea(bMinX, bMinY, bMinZ, bMaxX, bMaxY, bMaxZ);

      cMinArr[0] = cMinX; cMinArr[1] = cMinY; cMinArr[2] = cMinZ;
      cMaxArr[0] = cMaxX; cMaxArr[1] = cMaxY; cMaxArr[2] = cMaxZ;

      for (let axis = 0; axis < 3; axis++) {
        const span = cMaxArr[axis] - cMinArr[axis];
        if (span < 1e-5) continue;

        binCnt.fill(0);
        for (let b = 0; b < BINS; b++) {
          binMinX[b] = Infinity; binMinY[b] = Infinity; binMinZ[b] = Infinity;
          binMaxX[b] = -Infinity; binMaxY[b] = -Infinity; binMaxZ[b] = -Infinity;
        }

        const scale = BINS / span;
        const base = cMinArr[axis];
        for (let i = start; i < start + count; i++) {
          const t3 = perm[i] * 3;
          const b = Math.min(BINS - 1, Math.max(0, ((bCentroids[t3 + axis] - base) * scale) | 0));
          binCnt[b]++;
          if (bTriMin[t3] < binMinX[b]) binMinX[b] = bTriMin[t3];
          if (bTriMin[t3 + 1] < binMinY[b]) binMinY[b] = bTriMin[t3 + 1];
          if (bTriMin[t3 + 2] < binMinZ[b]) binMinZ[b] = bTriMin[t3 + 2];
          if (bTriMax[t3] > binMaxX[b]) binMaxX[b] = bTriMax[t3];
          if (bTriMax[t3 + 1] > binMaxY[b]) binMaxY[b] = bTriMax[t3 + 1];
          if (bTriMax[t3 + 2] > binMaxZ[b]) binMaxZ[b] = bTriMax[t3 + 2];
        }

        // Sweep left-to-right
        let lx0 = Infinity, ly0 = Infinity, lz0 = Infinity;
        let lx1 = -Infinity, ly1 = -Infinity, lz1 = -Infinity;
        let lc = 0;
        for (let b = 0; b < BINS - 1; b++) {
          lc += binCnt[b];
          if (binCnt[b] > 0) {
            if (binMinX[b] < lx0) lx0 = binMinX[b];
            if (binMinY[b] < ly0) ly0 = binMinY[b];
            if (binMinZ[b] < lz0) lz0 = binMinZ[b];
            if (binMaxX[b] > lx1) lx1 = binMaxX[b];
            if (binMaxY[b] > ly1) ly1 = binMaxY[b];
            if (binMaxZ[b] > lz1) lz1 = binMaxZ[b];
          }
          leftCnt[b] = lc;
          leftArea[b] = lc > 0 ? surfaceArea(lx0, ly0, lz0, lx1, ly1, lz1) : 0;
        }

        // Sweep right-to-left
        let rx0 = Infinity, ry0 = Infinity, rz0 = Infinity;
        let rx1 = -Infinity, ry1 = -Infinity, rz1 = -Infinity;
        let rc = 0;
        for (let b = BINS - 1; b >= 1; b--) {
          rc += binCnt[b];
          if (binCnt[b] > 0) {
            if (binMinX[b] < rx0) rx0 = binMinX[b];
            if (binMinY[b] < ry0) ry0 = binMinY[b];
            if (binMinZ[b] < rz0) rz0 = binMinZ[b];
            if (binMaxX[b] > rx1) rx1 = binMaxX[b];
            if (binMaxY[b] > ry1) ry1 = binMaxY[b];
            if (binMaxZ[b] > rz1) rz1 = binMaxZ[b];
          }
          const splitIdx = b - 1;
          if (leftCnt[splitIdx] > 0 && rc > 0) {
            const rArea = surfaceArea(rx0, ry0, rz0, rx1, ry1, rz1);
            const cost = leftCnt[splitIdx] * leftArea[splitIdx] + rc * rArea;
            if (cost < bestCost) {
              bestCost = cost;
              bestAxis = axis;
              bestSplitPos = base + (b * span) / BINS;
            }
          }
        }
      }

      // Partition triangles
      let mid = start;
      if (bestAxis >= 0) {
        let i = start;
        let j = start + count - 1;
        while (i <= j) {
          if (bCentroids[perm[i] * 3 + bestAxis] < bestSplitPos) {
            i++;
          } else {
            const tmp = perm[i];
            perm[i] = perm[j];
            perm[j] = tmp;
            j--;
          }
        }
        mid = i;
      }

      if (mid <= start || mid >= start + count) {

      if(count<=8){
        const left = Math.floor(count/2);
        btLeft[bIdx] = buildBinNode(start,left,true);
        btRight[bIdx] = buildBinNode(start+left,count-left,true);
        btMeta[bIdx]=0;
        return bIdx;
      }

        mid = start + (count >> 1);
      }

      btLeft[bIdx] = buildBinNode(start, mid - start);
      btRight[bIdx] = buildBinNode(mid, start + count - mid);
      btMeta[bIdx] = 0;
      return bIdx;
    }

    // Stage 2: Collapse binary SAH tree top-down into DFS-preorder 4-Wide SoA Bvh4Nodes
    function emitBvh4(btIdx: number): number {
      const children: number[] = [btLeft[btIdx], btRight[btIdx]];
      while (children.length < 4) {
        let bestSlot = -1;
        let bestArea = -1;
        let bestCount = -1;
        for (let i = 0; i < children.length; i++) {
          const ci = children[i];
          if (btLeft[ci] < 0) continue; // leaf cannot be expanded further
          const area = surfaceArea(
            btMinX[ci], btMinY[ci], btMinZ[ci],
            btMaxX[ci], btMaxY[ci], btMaxZ[ci]
          );
          const cnt = btCount[ci];
          if (area > bestArea || (area === bestArea && cnt > bestCount)) {
            bestArea = area;
            bestCount = cnt;
            bestSlot = i;
          }
        }
        if (bestSlot < 0) break;
        const expandIdx = children[bestSlot];
        children.splice(bestSlot, 1, btLeft[expandIdx], btRight[expandIdx]);
      }

      // Reserve Bvh4Node index first (DFS preorder for L2 cache locality!)
      const idx = nodeCount++;
      const no = idx * BVH_NODE_FLOATS;

      const nChildren = children.length;
      for (let s = 0; s < nChildren; s++) {
        const ci = children[s];
        const childMeta = btLeft[ci] < 0 ? btMeta[ci] : (emitBvh4(ci) >>> 0);
        nodesF32[no + 0  + s] = btMinX[ci];
        nodesF32[no + 4  + s] = btMinY[ci];
        nodesF32[no + 8  + s] = btMinZ[ci];
        nodesF32[no + 12 + s] = btMaxX[ci];
        nodesF32[no + 16 + s] = btMaxY[ci];
        nodesF32[no + 20 + s] = btMaxZ[ci];
        if ((childMeta >>> 24) > 2) throw new Error("Invalid paired BVH leaf");
        nodesU32[no + 24 + s] = childMeta;
      }
      for (let s = nChildren; s < 4; s++) {
        nodesF32[no + 0  + s] = 1e30;
        nodesF32[no + 4  + s] = 1e30;
        nodesF32[no + 8  + s] = 1e30;
        nodesF32[no + 12 + s] = -1e30;
        nodesF32[no + 16 + s] = -1e30;
        nodesF32[no + 20 + s] = -1e30;
        nodesU32[no + 24 + s] = 0;
      }

      return idx;
    }

    const btRoot = buildBinNode(0, perm.length);
    let rootNodeIdx: number;
    if (btLeft[btRoot] < 0) {
      // Tiny <=8-tri BLAS: wrap single leaf in slot 0 of a 4-wide root node, slots 1..3 empty
      rootNodeIdx = nodeCount++;
      const no = rootNodeIdx * BVH_NODE_FLOATS;
      nodesF32[no + 0]  = btMinX[btRoot];
      nodesF32[no + 4]  = btMinY[btRoot];
      nodesF32[no + 8]  = btMinZ[btRoot];
      nodesF32[no + 12] = btMaxX[btRoot];
      nodesF32[no + 16] = btMaxY[btRoot];
      nodesF32[no + 20] = btMaxZ[btRoot];
      nodesU32[no + 24] = btMeta[btRoot];
      for (let s = 1; s < 4; s++) {
        nodesF32[no + 0  + s] = 1e30;
        nodesF32[no + 4  + s] = 1e30;
        nodesF32[no + 8  + s] = 1e30;
        nodesF32[no + 12 + s] = -1e30;
        nodesF32[no + 16 + s] = -1e30;
        nodesF32[no + 20 + s] = -1e30;
        nodesU32[no + 24 + s] = 0;
      }
    } else {
      rootNodeIdx = emitBvh4(btRoot);
    }

    return {
      meta: rootNodeIdx >>> 0,
      minX: btMinX[btRoot],
      minY: btMinY[btRoot],
      minZ: btMinZ[btRoot],
      maxX: btMaxX[btRoot],
      maxY: btMaxY[btRoot],
      maxZ: btMaxZ[btRoot],
    };
  }

  // 1. Build BLAS 0 (Static World) at node index 0 (or 1 guaranteed-miss dummy 4-wide node if staticTriCount === 0)
  const staticPerm = new Uint32Array(staticTriCount);
  for (let i = 0; i < staticTriCount; i++) staticPerm[i] = i;

  let staticRootBounds: BuildRes;
  if (staticTriCount > 0) {
    staticRootBounds = buildBlas(sTriMin, sTriMax, sCentroids, staticPerm, 0);
  } else {
    writeEmptyBvh4Node(0);
    nodeCount = 1;
    staticRootBounds = { meta: 0, minX: 1e30, minY: 1e30, minZ: 1e30, maxX: -1e30, maxY: -1e30, maxZ: -1e30 };
  }
  const staticNodeCount = nodeCount;

  // 2. Build BLAS 1..N (Multi-Object Dynamic Rigid BLASes in local space) appended sequentially after BLAS 0
  let runningTriOffset = staticTriCount;
  const dynPerms: Uint32Array[] = [];
  for (let bi = 0; bi < activeDynBuckets.length; bi++) {
    const b = activeDynBuckets[bi];
    b.blasRoot = nodeCount;
    b.triOffset = runningTriOffset;
    const perm = new Uint32Array(b.triCount);
    for (let i = 0; i < b.triCount; i++) perm[i] = i;
    buildBlas(b.triMin, b.triMax, b.centroids, perm, runningTriOffset);
    dynPerms.push(perm);
    runningTriOffset += b.triCount;
  }

  // Reorder triGeom & triShade into exact leaf permutation order for coalesced GPU reads:
  //   [0 .. staticTriCount - 1]  -> BLAS 0 static triangles (world space)
  //   [b.triOffset .. +triCount] -> BLAS 1..N dynamic triangles (each in its own root local space)
  const triGeomData = new Float32Array(triCount * TRI_GEOM_FLOATS);
  const triShadeData = new Float32Array(triCount * TRI_SHADE_FLOATS);
  const emissiveTriIndices: number[] = [];
  const emissiveDynBucketIdx: number[] = []; // -1 = static, else index into activeDynBuckets
  let totalEmissivePower = 0;

  const staticHasTransmissive = staticTransTriCount > 0;
  const stcx = staticHasTransmissive ? (stMinX + stMaxX) * 0.5 : 0;
  const stcy = staticHasTransmissive ? (stMinY + stMaxY) * 0.5 : 0;
  const stcz = staticHasTransmissive ? (stMinZ + stMaxZ) * 0.5 : 0;
  let staticTransMaxDistSq = 0;

  for (let i = 0; i < staticTriCount; i++) {
    const src = staticPerm[i];
    const sg = src * TRI_GEOM_FLOATS;
    const dg = i * TRI_GEOM_FLOATS;
    const g0 = sRawGeom[sg + 0], g1 = sRawGeom[sg + 1], g2 = sRawGeom[sg + 2];
    const g4 = sRawGeom[sg + 4], g5 = sRawGeom[sg + 5], g6 = sRawGeom[sg + 6];
    const g8 = sRawGeom[sg + 8], g9 = sRawGeom[sg + 9], g10 = sRawGeom[sg + 10];
    const g11 = sRawGeom[sg + 11];
    triGeomData[dg + 0] = g0;  triGeomData[dg + 1] = g1;  triGeomData[dg + 2] = g2;  triGeomData[dg + 3] = sRawGeom[sg + 3];
    triGeomData[dg + 4] = g4;  triGeomData[dg + 5] = g5;  triGeomData[dg + 6] = g6;  triGeomData[dg + 7] = sRawGeom[sg + 7];
    triGeomData[dg + 8] = g8;  triGeomData[dg + 9] = g9;  triGeomData[dg + 10] = g10; triGeomData[dg + 11] = g11;

    const ss = src * TRI_SHADE_FLOATS;
    const ds = i * TRI_SHADE_FLOATS;
    for (let f = 0; f < TRI_SHADE_FLOATS; f++) triShadeData[ds + f] = sRawShade[ss + f];
    const er = sRawShade[ss + 8], eg = sRawShade[ss + 9], eb = sRawShade[ss + 10];

    if (staticHasTransmissive && g11 > 0.05) {
      const dx0 = g0 - stcx, dy0 = g1 - stcy, dz0 = g2 - stcz;
      const d0 = dx0 * dx0 + dy0 * dy0 + dz0 * dz0;
      if (d0 > staticTransMaxDistSq) staticTransMaxDistSq = d0;
      const dx1 = g0 + g4 - stcx, dy1 = g1 + g5 - stcy, dz1 = g2 + g6 - stcz;
      const d1 = dx1 * dx1 + dy1 * dy1 + dz1 * dz1;
      if (d1 > staticTransMaxDistSq) staticTransMaxDistSq = d1;
      const dx2 = g0 + g8 - stcx, dy2 = g1 + g9 - stcy, dz2 = g2 + g10 - stcz;
      const d2 = dx2 * dx2 + dy2 * dy2 + dz2 * dz2;
      if (d2 > staticTransMaxDistSq) staticTransMaxDistSq = d2;
    }

    const emiLum = 0.2126 * er + 0.7152 * eg + 0.0722 * eb;
    if (emiLum > 0.08 && sRawSkipNee[src] === 0) {
      const cx = g5 * g10 - g6 * g9;
      const cy = g6 * g8 - g4 * g10;
      const cz = g4 * g9 - g5 * g8;
      const area = 0.5 * Math.hypot(cx, cy, cz);
      if (area > 1e-6) {
        emissiveTriIndices.push(i);
        emissiveDynBucketIdx.push(-1);
        totalEmissivePower += emiLum * area;
      }
    }
  }

  const dynamicInstances: DynamicInstanceEntry[] = [];
  let totalDynEmissiveCount = 0;

  for (let bi = 0; bi < activeDynBuckets.length; bi++) {
    const b = activeDynBuckets[bi];
    const perm = dynPerms[bi];
    const we = b.worldMat.elements;
    const m0 = we[0], m1 = we[1], m2 = we[2];
    const m4 = we[4], m5 = we[5], m6 = we[6];
    const m8 = we[8], m9 = we[9], m10 = we[10];

    const hasTrans = b.transTriCount > 0;
    const tcx = hasTrans ? (b.tMinX + b.tMaxX) * 0.5 : 0;
    const tcy = hasTrans ? (b.tMinY + b.tMaxY) * 0.5 : 0;
    const tcz = hasTrans ? (b.tMinZ + b.tMaxZ) * 0.5 : 0;
    let transMaxDistSq = 0;
    const rx=Math.max(.00001,b.tMaxX-tcx);
    const ry=Math.max(.00001,b.tMaxY-tcy);
    const rz=Math.max(.00001,b.tMaxZ-tcz);
    let ellipsoidSq=0;

    for (let j = 0; j < b.triCount; j++) {
      const src = perm[j];
      const dstTri = b.triOffset + j;
      const sg = src * TRI_GEOM_FLOATS;
      const dg = dstTri * TRI_GEOM_FLOATS;
      const g0 = b.rawGeom[sg + 0], g1 = b.rawGeom[sg + 1], g2 = b.rawGeom[sg + 2];
      const g4 = b.rawGeom[sg + 4], g5 = b.rawGeom[sg + 5], g6 = b.rawGeom[sg + 6];
      const g8 = b.rawGeom[sg + 8], g9 = b.rawGeom[sg + 9], g10 = b.rawGeom[sg + 10];
      const g11 = b.rawGeom[sg + 11];
      triGeomData[dg + 0] = g0;  triGeomData[dg + 1] = g1;  triGeomData[dg + 2] = g2;  triGeomData[dg + 3] = b.rawGeom[sg + 3];
      triGeomData[dg + 4] = g4;  triGeomData[dg + 5] = g5;  triGeomData[dg + 6] = g6;  triGeomData[dg + 7] = b.rawGeom[sg + 7];
      triGeomData[dg + 8] = g8;  triGeomData[dg + 9] = g9;  triGeomData[dg + 10] = g10; triGeomData[dg + 11] = g11;

      const ss = src * TRI_SHADE_FLOATS;
      const ds = dstTri * TRI_SHADE_FLOATS;
      for (let f = 0; f < TRI_SHADE_FLOATS; f++) triShadeData[ds + f] = b.rawShade[ss + f];
      const er = b.rawShade[ss + 8], eg = b.rawShade[ss + 9], eb = b.rawShade[ss + 10];

      if (hasTrans && g11 > 0.05) {
        const dx0 = g0 - tcx, dy0 = g1 - tcy, dz0 = g2 - tcz;
        const d0 = dx0 * dx0 + dy0 * dy0 + dz0 * dz0;
        if (d0 > transMaxDistSq) transMaxDistSq = d0;
        ellipsoidSq=Math.max(ellipsoidSq,(dx0/rx)**2+(dy0/ry)**2+(dz0/rz)**2);
        const dx1 = g0 + g4 - tcx, dy1 = g1 + g5 - tcy, dz1 = g2 + g6 - tcz;
        const d1 = dx1 * dx1 + dy1 * dy1 + dz1 * dz1;
        if (d1 > transMaxDistSq) transMaxDistSq = d1;
        ellipsoidSq=Math.max(ellipsoidSq,(dx1/rx)**2+(dy1/ry)**2+(dz1/rz)**2);
        const dx2 = g0 + g8 - tcx, dy2 = g1 + g9 - tcy, dz2 = g2 + g10 - tcz;
        const d2 = dx2 * dx2 + dy2 * dy2 + dz2 * dz2;
        if (d2 > transMaxDistSq) transMaxDistSq = d2;
        ellipsoidSq=Math.max(ellipsoidSq,(dx2/rx)**2+(dy2/ry)**2+(dz2/rz)**2);
      }

      const emiLum = 0.2126 * er + 0.7152 * eg + 0.0722 * eb;
      if (emiLum > 0.08 && b.rawSkipNee[src] === 0) {
        const we1x = m0 * g4 + m4 * g5 + m8 * g6;
        const we1y = m1 * g4 + m5 * g5 + m9 * g6;
        const we1z = m2 * g4 + m6 * g5 + m10 * g6;
        const we2x = m0 * g8 + m4 * g9 + m8 * g10;
        const we2y = m1 * g8 + m5 * g9 + m9 * g10;
        const we2z = m2 * g8 + m6 * g9 + m10 * g10;
        const cx = we1y * we2z - we1z * we2y;
        const cy = we1z * we2x - we1x * we2z;
        const cz = we1x * we2y - we1y * we2x;
        const area = 0.5 * Math.hypot(cx, cy, cz);
        if (area > 1e-6) {
          emissiveTriIndices.push(dstTri);
          emissiveDynBucketIdx.push(bi);
          totalDynEmissiveCount++;
          totalEmissivePower += emiLum * area;
        }
      }
    }

    b.root.updateWorldMatrix(true, false);
    const initMat = b.root.matrixWorld.clone();
    const initInv = initMat.clone().invert();
    dynamicInstances.push({
      slot: bi + 1,
      root: b.root,
      blasRoot: b.blasRoot,
      localBoundsMin: b.localMin,
      localBoundsMax: b.localMax,
      hasTransmissive: hasTrans,
      transLocalCenter: new THREE.Vector3(tcx, tcy, tcz),
      shadowBound: b.shadowEnds ? fitShadowBound(b.rawGeom, b.shadowEnds, b.triCount, b.localMin, b.localMax) : null,
      photonAxes: hasTrans ? [rx,ry,rz].map(v=>v*Math.sqrt(ellipsoidSq)*1.00001) : null,
      transLocalRadius: hasTrans ? Math.max(1e-4, Math.sqrt(transMaxDistSq)) : 0,
      emissiveCount: 0,
      emissiveMap: new Uint32Array(0),
      curModelMatrix: initMat,
      invCurModelMatrix: initInv,
      prevModelMatrix: initMat.clone(),
      movedThisFrame: false,
    });
    b.shadowEnds = undefined;
  }

  const staticTransCenter = new THREE.Vector3(stcx, stcy, stcz);
  const staticTransRadius = staticHasTransmissive ? Math.max(1e-4, Math.sqrt(staticTransMaxDistSq)) : 0;

  const emissiveCount = emissiveTriIndices.length;
  const emissiveTriData = new Float32Array(Math.max(1, emissiveCount) * EMISSIVE_TRI_FLOATS);
  let cdfAcc = 0;

  for (let e = 0; e < emissiveCount; e++) {
    const ti = emissiveTriIndices[e];
    const bi = emissiveDynBucketIdx[e];
    const gOff = ti * TRI_GEOM_FLOATS;
    const sOff = ti * TRI_SHADE_FLOATS;
    const eo = e * EMISSIVE_TRI_FLOATS;
    const er = triShadeData[sOff + 8], eg = triShadeData[sOff + 9], eb = triShadeData[sOff + 10];

    if (bi >= 0) {
      activeDynBuckets[bi].emissiveSlots.push(e);
      activeDynBuckets[bi].emissiveTris.push(ti);
      emissiveTriData[eo + 15] = 0;
      emissiveTriData[eo + 16] = er;
      emissiveTriData[eo + 17] = eg;
      emissiveTriData[eo + 18] = eb;
    } else {
      const e1x = triGeomData[gOff + 4], e1y = triGeomData[gOff + 5], e1z = triGeomData[gOff + 6];
      const e2x = triGeomData[gOff + 8], e2y = triGeomData[gOff + 9], e2z = triGeomData[gOff + 10];
      const cx = e1y * e2z - e1z * e2y;
      const cy = e1z * e2x - e1x * e2z;
      const cz = e1x * e2y - e1y * e2x;
      const area = 0.5 * Math.hypot(cx, cy, cz);
      const power = (0.2126 * er + 0.7152 * eg + 0.0722 * eb) * area;
      const prob = power / Math.max(totalEmissivePower, 1e-6);
      cdfAcc += prob;

      emissiveTriData[eo + 0] = triGeomData[gOff + 0];
      emissiveTriData[eo + 1] = triGeomData[gOff + 1];
      emissiveTriData[eo + 2] = triGeomData[gOff + 2];
      emissiveTriData[eo + 3] = area;
      emissiveTriData[eo + 4] = e1x;
      emissiveTriData[eo + 5] = e1y;
      emissiveTriData[eo + 6] = e1z;
      emissiveTriData[eo + 7] = e === emissiveCount - 1 ? 1.0 : cdfAcc;
      emissiveTriData[eo + 8] = e2x;
      emissiveTriData[eo + 9] = e2y;
      emissiveTriData[eo + 10] = e2z;
      emissiveTriData[eo + 11] = prob / Math.max(area, 1e-6);
      emissiveTriData[eo + 12] = triShadeData[sOff + 0];
      emissiveTriData[eo + 13] = triShadeData[sOff + 1];
      emissiveTriData[eo + 14] = triShadeData[sOff + 2];
      emissiveTriData[eo + 15] = 0;
      emissiveTriData[eo + 16] = er;
      emissiveTriData[eo + 17] = eg;
      emissiveTriData[eo + 18] = eb;
      emissiveTriData[eo + 19] = power;
    }
  }

  for (let bi = 0; bi < activeDynBuckets.length; bi++) {
    const b = activeDynBuckets[bi];
    const cnt = b.emissiveSlots.length;
    if (cnt > 0) {
      const m = new Uint32Array(cnt * 2);
      for (let k = 0; k < cnt; k++) {
        m[k * 2] = b.emissiveSlots[k];
        m[k * 2 + 1] = b.emissiveTris[k];
      }
      dynamicInstances[bi].emissiveCount = cnt;
      dynamicInstances[bi].emissiveMap = m;
    }
  }

  // Populate Instance 0 (Static World: identity matrices, blasRoot = 0, active = 1.0 if staticTriCount > 0 else 0.0)
  const instanceUniformData = new Float32Array(MAX_TLAS_INSTANCES * TLAS_INSTANCE_FLOATS);
  instanceUniformData[0] = 1; instanceUniformData[5] = 1; instanceUniformData[10] = 1; instanceUniformData[15] = 1;
  instanceUniformData[16] = 1; instanceUniformData[21] = 1; instanceUniformData[26] = 1; instanceUniformData[31] = 1;
  instanceUniformData[32] = staticTriCount > 0 ? staticRootBounds.minX : 1e7;
  instanceUniformData[33] = staticTriCount > 0 ? staticRootBounds.minY : 1e7;
  instanceUniformData[34] = staticTriCount > 0 ? staticRootBounds.minZ : 1e7;
  instanceUniformData[35] = uintBitsToFloat(0);
  instanceUniformData[36] = staticTriCount > 0 ? staticRootBounds.maxX : 1e7;
  instanceUniformData[37] = staticTriCount > 0 ? staticRootBounds.maxY : 1e7;
  instanceUniformData[38] = staticTriCount > 0 ? staticRootBounds.maxZ : 1e7;
  instanceUniformData[39] = staticTriCount > 0 ? 1.0 : 0.0;

  const coverageMasks=originalMasks.flatMap(({root,...m})=>{
    const slot=root?dynamicInstances.find(entry=>entry.root===root)?.slot:0;
    return slot===undefined?[]:[{...m,slot}];
  });
  const firstDyn = dynamicInstances[0] ?? null;
  const transmissionSpheres = new Float32Array(MAX_TLAS_INSTANCES * 4);
  if (staticHasTransmissive) {
    staticTransCenter.toArray(transmissionSpheres);
    transmissionSpheres[3] = staticTransRadius;
  }
  const bvhData: GpuSceneBvhData = {
    coverageMasks, nodeCount,
    triCount,
    emissiveCount,
    emissiveTotalPower: totalEmissivePower,
    nodesBuf: nodesBuf.slice(0, nodeCount * BVH_NODE_BYTES),
    triGeomData,
    triShadeData,
    emissiveTriData,
    boundsMin,
    boundsMax,
    buildMs: 0,
    atlasData: atlas.atlasData,
    atlasWidth: atlas.atlasWidth,
    atlasHeight: atlas.atlasHeight,
    atlasRects: atlas.atlasRects,
    atlasTexCount: atlas.atlasTexCount,
    surfaceAtlas,
    transmissiveTriCount: staticTransTriCount + totalDynTransCount, hasRefractor,
    transmissiveBoundsCenter: staticTransCenter.clone(),
    transmissiveBoundsRadius: staticTransRadius,
    transmissionSpheres,
    instanceCount: 1 + dynamicInstances.length,
    instanceUniformData,
    dynamicInstances,
    dynamicRoot: firstDyn ? firstDyn.root : null,
    dynamicBlasRoot: firstDyn ? firstDyn.blasRoot : 0,
    dynamicLocalBoundsMin: firstDyn ? firstDyn.localBoundsMin : new THREE.Vector3(0, 0, 0),
    dynamicLocalBoundsMax: firstDyn ? firstDyn.localBoundsMax : new THREE.Vector3(0, 0, 0),
    dynamicTransLocalCenter: firstDyn ? firstDyn.transLocalCenter : new THREE.Vector3(0, 0, 0),
    dynamicTransLocalRadius: firstDyn ? firstDyn.transLocalRadius : 0,
    dynamicHasTransmissive: dynamicInstances.some((d) => d.hasTransmissive),
    staticHasTransmissive,
    staticTransCenter,
    staticTransRadius,
    dynamicEmissiveCount: totalDynEmissiveCount,
    dynamicEmissiveMap: firstDyn ? firstDyn.emissiveMap : new Uint32Array(0),
  };

  if (dynamicInstances.length > 0) {
    refitDynamicInstances(bvhData);
    commitDynamicPrevMatrices(bvhData);
    for (const d of dynamicInstances) {
      const off = d.slot * TLAS_INSTANCE_FLOATS;
      if (instanceUniformData[off + 39] > 0.5) {
        if (instanceUniformData[off + 32] < bvhData.boundsMin.x) bvhData.boundsMin.x = instanceUniformData[off + 32];
        if (instanceUniformData[off + 33] < bvhData.boundsMin.y) bvhData.boundsMin.y = instanceUniformData[off + 33];
        if (instanceUniformData[off + 34] < bvhData.boundsMin.z) bvhData.boundsMin.z = instanceUniformData[off + 34];
        if (instanceUniformData[off + 36] > bvhData.boundsMax.x) bvhData.boundsMax.x = instanceUniformData[off + 36];
        if (instanceUniformData[off + 37] > bvhData.boundsMax.y) bvhData.boundsMax.y = instanceUniformData[off + 37];
        if (instanceUniformData[off + 38] > bvhData.boundsMax.z) bvhData.boundsMax.z = instanceUniformData[off + 38];
      }
    }
  }

  if (!Number.isFinite(bvhData.boundsMin.x) || !Number.isFinite(bvhData.boundsMax.x)) {
    bvhData.boundsMin.set(-1, -1, -1);
    bvhData.boundsMax.set(1, 1, 1);
  }

  bvhData.buildMs = performance.now() - t0;
  return bvhData;
}

/** Quantizes a normal into 6 canonical signed face buckets (+X,-X,+Y,-Y,+Z,-Z) matching WGSL */
function normalBucket6(nx: number, ny: number, nz: number): number {
  const ax = Math.abs(nx), ay = Math.abs(ny), az = Math.abs(nz);
  if (ax >= ay && ax >= az) return nx >= 0 ? 0 : 1;
  if (ay >= ax && ay >= az) return ny >= 0 ? 2 : 3;
  return nz >= 0 ? 4 : 5;
}

/** PCG-style 32-bit integer hash matching our WGSL cache lookup bit-for-bit! */
function hashCell4(ix: number, iy: number, iz: number, nb: number): number {
  let h = Math.imul(ix, 73856093) ^ Math.imul(iy, 19349663) ^ Math.imul(iz, 83492791) ^ Math.imul(nb, 2654435761);
  h ^= h >>> 16;
  h = Math.imul(h, 0x7feb352d);
  h ^= h >>> 15;
  return (h >>> 0) & (HASH_TABLE_SIZE - 1);
}

/**
 * Builds an O(1) Normal-Partitioned Spatial Hash Grid over L0 Surfel-Gaussians.
 * Inserting each surfel into its covered 3D cells (with normal bucket) lets ANY 1-bounce ray
 * terminate immediately into converged infinite-bounce radiance with ZERO thin-wall cross-talk!
 */
export function buildGaussianHashGrid(hierarchy: GaussianProxyHierarchy): GaussianHashGridData {
  const t0 = performance.now();
  const diag = Math.max(hierarchy.boundsMax.distanceTo(hierarchy.boundsMin), 1.0);
  // Adaptive cell size: ~22 cm for Cornell, ~65 cm for Sponza (balances coverage vs bucket density)
  const cellSize = Math.max(0.14, diag / 42.0);
  const invCell = 1.0 / cellSize;

  const counts = new Uint32Array(HASH_TABLE_SIZE);
  const l0Count = hierarchy.l0Count;
  const d = hierarchy.l0Data;

  // Store each surfel into its primary cell + immediate tangent neighbors (max 2x2x2 around footprint, clamped!)
  const surfelBuckets: number[][] = new Array(l0Count);
  let totalEntries = 0;

  for (let i = 0; i < l0Count; i++) {
    const o = i * GAUSSIAN_FLOATS;
    const px = d[o + 0], py = d[o + 1], pz = d[o + 2];
    const nx = d[o + 4], ny = d[o + 5], nz = d[o + 6];
    const r = Math.min(cellSize * 0.9, Math.max(d[o + 11], d[o + 15]) * 0.75);
    const nb = normalBucket6(nx, ny, nz);

    const x0 = Math.floor((px - r) * invCell);
    const x1 = Math.floor((px + r) * invCell);
    const y0 = Math.floor((py - r) * invCell);
    const y1 = Math.floor((py + r) * invCell);
    const z0 = Math.floor((pz - r) * invCell);
    const z1 = Math.floor((pz + r) * invCell);

    const list: number[] = [];
    for (let iz = z0; iz <= z1; iz++) {
      for (let iy = y0; iy <= y1; iy++) {
        for (let ix = x0; ix <= x1; ix++) {
          const b = hashCell4(ix, iy, iz, nb);
          if (list.indexOf(b) === -1) {
            list.push(b);
            counts[b]++;
            totalEntries++;
          }
        }
      }
    }
    surfelBuckets[i] = list;
  }

  // Prefix sum -> bucketMeta [offset, count]
  const bucketMeta = new Uint32Array(HASH_TABLE_SIZE * 2);
  const writePtr = new Uint32Array(HASH_TABLE_SIZE);
  let running = 0;
  for (let b = 0; b < HASH_TABLE_SIZE; b++) {
    bucketMeta[b * 2 + 0] = running;
    bucketMeta[b * 2 + 1] = counts[b];
    writePtr[b] = running;
    running += counts[b];
  }

  const indices = new Uint32Array(Math.max(1, totalEntries));
  for (let i = 0; i < l0Count; i++) {
    const list = surfelBuckets[i];
    for (let k = 0; k < list.length; k++) {
      const b = list[k];
      indices[writePtr[b]++] = i;
    }
  }

  return {
    tableSize: HASH_TABLE_SIZE,
    cellSize,
    bucketMeta,
    indices,
    buildMs: performance.now() - t0,
  };
}

interface ContourPoint { x:number; y:number; a:number; b:number }
function clipMask(geom:THREE.BufferGeometry,texture:THREE.Texture,cut:number,pixels:ImageData,limit:number){
 const {data,width:w,height:h}=pixels
 const uv=geom.attributes.uv
 const idx=geom.index
 const faces=(idx?.count??uv.count)/3
 if(!Number.isInteger(faces)||faces===0||faces>24000)return
 const stride=w+1
 const integral=new Uint32Array(stride*(h+1))
 for(let y=0;y<h;y++){
   let line=0
   for(let x=0;x<w;x++){
     line+=Number(data[(x+y*w)*4+3]>=255*cut)
     integral[(y+1)*stride+x+1]=integral[y*stride+x+1]+line
   }
 }
 const filled=integral[integral.length-1]
 if(filled===w*h)return
 const sample=(x:number,y:number)=>{
   const i=Math.max(0,Math.min(w-1,x)),j=Math.max(0,Math.min(h-1,y))
   return data[(i+j*w)*4+3]/255
 }
 const mix=(a:number,b:number,t:number)=>a+(b-a)*t
 const test=(point:ContourPoint)=>{
   const x=Math.floor(point.x),y=Math.floor(point.y)
   return mix(mix(sample(x,y),sample(x+1,y),point.x-x),
              mix(sample(x,y+1),sample(x+1,y+1),point.x-x),point.y-y)-cut
 }
 const attrs=Object.entries(geom.attributes)
 const matrix=texture.matrix.elements
 const point=(index:number,a:number,b:number)=>{
   const u=uv.getX(index),v=uv.getY(index)
   const x=matrix[0]*u+matrix[3]*v+matrix[6]
   const y=matrix[1]*u+matrix[4]*v+matrix[7]
   return {x:x*w-.5,y:(texture.flipY?1-y:y)*h-.5,a,b}
 }
 const between=(a:ContourPoint,b:ContourPoint,t:number)=>({x:mix(a.x,b.x,t),y:mix(a.y,b.y,t),a:mix(a.a,b.a,t),b:mix(a.b,b.b,t)})
 const sq=(a:ContourPoint,b:ContourPoint)=>(a.x-b.x)**2+(a.y-b.y)**2
 const source=(i:number)=>idx?idx.getX(i):i
 // Cap both work and output. A material that exceeds either budget keeps
 // the original BLAS. No mesh is emitted partially on overflow.
 const result=attrs.map(([,attr])=>new Float32Array(3*attr.itemSize*limit))
 let count=0,visits=0,face=0,overflow=false
 function emit(a:ContourPoint,b:ContourPoint,c:ContourPoint){
   const det=(b.a-a.a)*(c.b-a.b)-(c.a-a.a)*(b.b-a.b)
   if(Math.abs(det)<1.e-10)return
   if(count>=limit){overflow=true;return}
   const i=source(face),j=source(face+1),k=source(face+2)
   for(let z=0;z<attrs.length;z++){
     const attr=attrs[z][1],out=result[z],n=attr.itemSize
     const start=count*3*n
     for(let lane=0;lane<n;lane++){
       const x=attr.getComponent(i,lane),y=attr.getComponent(j,lane)-x,v=attr.getComponent(k,lane)-x
       out[start+lane]=x+y*a.a+v*a.b
       out[start+lane+n]=x+y*b.a+v*b.b
       out[start+lane+2*n]=x+y*c.a+v*c.b
     }
   }
   count++
 }
 function trace(a:ContourPoint,b:ContourPoint,c:ContourPoint,depth:number){
    if(overflow)return
    if(++visits>8*limit){overflow=true;return}
    const minX=Math.max(0,Math.floor(Math.min(a.x,b.x,c.x)))
    const maxX=Math.min(w,Math.ceil(Math.max(a.x,b.x,c.x))+1)
    const minY=Math.max(0,Math.floor(Math.min(a.y,b.y,c.y)))
    const maxY=Math.min(h,Math.ceil(Math.max(a.y,b.y,c.y))+1)
    const occupied=integral[maxY*stride+maxX]-integral[minY*stride+maxX]-integral[maxY*stride+minX]+integral[minY*stride+minX]
    if(occupied===0)return
    if(occupied===(maxX-minX)*(maxY-minY)){emit(a,b,c);return}
    const ab=sq(a,b),bc=sq(b,c),ca=sq(c,a)
    if(depth<22&&Math.max(ab,bc,ca)>2.01){
      let u=a,v=b,t=c
      if(bc>ab&&bc>=ca){u=b;v=c;t=a}
      else if(ca>ab&&ca>bc){u=c;v=a;t=b}
      const half=between(u,v,.5)
      trace(u,half,t,depth+1)
      trace(half,v,t,depth+1)
      return
    }
    // Linear alpha across the final subtriangle. Clip the edges in
    // barycentric coordinates to preserve winding, UVs and all normals.
    let prev=c,s=test(c)
    const poly=[]
    for(const p of [a,b,c]){
      const q=test(p)
      if((s>=0)!==(q>=0))poly.push(between(prev,p,s/(s-q)))
      if(q>=0)poly.push(p)
      prev=p;s=q
    }
    if(poly.length>=3)emit(poly[0],poly[1],poly[2])
    if(poly.length===4)emit(poly[0],poly[2],poly[3])
 }
 for(face=0;face<3*faces;face+=3){
   const a=point(source(face),0,0),b=point(source(face+1),1,0),c=point(source(face+2),0,1)
   for(const t of [a,b,c]){
     if(!(t.x>=-.501&&t.y>=-.501&&t.x<w-.499&&t.y<h-.499))return
   }
   trace(a,b,c,0)
   if(overflow)return
 }
 if(!count)return
 const out=new THREE.BufferGeometry()
 for(let z=0;z<attrs.length;z++){
   const [key,attr]=attrs[z]
   out.setAttribute(key,new THREE.BufferAttribute(result[z].slice(0,count*3*attr.itemSize),attr.itemSize))
 }
 return out
}
function contourSetup(scene:THREE.Object3D,maxTriangles:number,coarse=false){
 const read=create2DCanvas,size=getTextureSourceDims,draw=drawSourceToAtlas
 const selected=new WeakMap<THREE.Object3D,THREE.BufferGeometry>()
 const images=new WeakMap<THREE.Texture,ImageData|null>()
 type MaskedMesh=THREE.Mesh<THREE.BufferGeometry,THREE.MeshStandardMaterial & {map:THREE.Texture}>
 const candidates:MaskedMesh[]=[]
 let total=0
 scene.traverseVisible(obj=>{
    if(!(obj instanceof THREE.Mesh)||!obj.geometry||obj.userData?.skipBvh||obj.userData?.isProxyOverlay)return
    const g=obj.geometry,m=obj.material
    total+=Math.ceil((g.index?.count??g.attributes.position?.count??0)/3)*(obj instanceof THREE.InstancedMesh?obj.count:1)
    if(!m||Array.isArray(m)||!m.visible||!(m.alphaTest>0)||!m.map||m.alphaMap||!(m.opacity>0)||m.alphaHash||
       m.map.channel!==0||m.map.isVideoTexture||!g.attributes.uv||obj instanceof THREE.SkinnedMesh||
       obj instanceof THREE.InstancedMesh||obj.morphTargetInfluences?.length||g.groups?.length||
       g.drawRange.start!==0||Number.isFinite(g.drawRange.count)||m.vertexColors&&g.attributes.color?.itemSize===4)return
    if(Object.keys(g.attributes).some(k=>!['position','normal','tangent','uv','uv1','color'].includes(k)))return
    candidates.push(obj as MaskedMesh)
 })
 let budget=Math.min(32768,Math.max(0,Math.max(32768,maxTriangles|0)-total))
 let work=24
 for(const mesh of candidates){
    if(budget<32||--work<0)break
    const g=mesh.geometry,m=mesh.material,t=m.map
    const n=(g.index?.count??g.attributes.position.count)/3
    if(n>24000)continue
    if(t.matrixAutoUpdate)t.updateMatrix()
    if(coarse){
      if(m.transparent||('isDataTexture' in t&&(t.type!==THREE.UnsignedByteType||t.format!==THREE.RGBAFormat))||'isCompressedTexture' in t||!Number.isInteger(n)||!n)continue
      const d=size(t)
      if(!d)continue
      // Four existing alpha probes per triangle. Only build a proxy when
      // they undersample the filtered mask, in transformed texel space.
      const v=g.attributes.uv,mat=t.matrix.elements
      const scale=Math.abs(mat[0]*mat[4]-mat[1]*mat[3])*Math.min(128,d.w)*Math.min(128,d.h)
      const index=(i:number)=>g.index?g.index.getX(i):i
      let area=0
      for(let i=0;i<3*n;i+=3){
        const a=index(i),b=index(i+1),c=index(i+2)
        const u=v.getX(a),y=v.getY(a)
        area+=Math.abs((v.getX(b)-u)*(v.getY(c)-y)-(v.getY(b)-y)*(v.getX(c)-u))
      }
      if(!(area*.5*scale>4*n))continue
    }
    let pixels=images.get(t)
    if(pixels===undefined){
      pixels=null
      const dim=size(t)
      if(dim){
        const w=Math.min(dim.w,128),h=Math.min(dim.h,128)
        const ctx=read(w,h)?.getContext('2d',{willReadFrequently:true}) as CanvasRenderingContext2D|OffscreenCanvasRenderingContext2D|null
        if(ctx&&draw(ctx,t.image,dim.w,dim.h,0,0,w,h)){
          try{pixels=ctx.getImageData(0,0,w,h)}catch{}
        }
      }
      images.set(t,pixels)
    }
    if(!pixels)continue
    const output=clipMask(g,t,m.alphaTest/m.opacity,pixels,Math.min(n+budget,24000))
    if(!output)continue
    selected.set(mesh,output)
    budget-=Math.max(0,output.attributes.position.count/3-n)
 }
 return selected
}

function sheetOpacity(m:any){
   return forwardAlpha(m)&&(!m.map||m.map.channel===0)&&!m.alphaMap&&!m.vertexColors&&m.opacity>0&&(!!m.map||m.opacity<1);
 }
 function forwardAlpha(m:any){
  return !!(m && m.transparent && !m.depthWrite && m.blending===THREE.NormalBlending &&
    !m.alphaHash && !(m.alphaTest>0) && !(m.transmission>0) && !m.transmissionNode &&
    (m.isMeshStandardMaterial || m.isMeshBasicMaterial));
}

function straightSource(tex:THREE.Texture){
 const image=tex?.image as {width:number,height:number,data?:unknown}|undefined
 const d=image?.data
 if(!d||tex.premultiplyAlpha||!(d instanceof Uint8Array||d instanceof Uint8ClampedArray))return
 const {width:w,height:h}=image!
 if(!Number.isInteger(w)||!Number.isInteger(h)||w<1||h<1||d.length!==w*h*4)return
 for(let i=3;i<d.length;i+=4)if(d[i]!==255)return d
}
function writeChannels(raw:Uint8Array|Uint8ClampedArray,sw:number,sh:number,dst:Uint8ClampedArray,stride:number,x0:number,y0:number,w:number,h:number){
 if(sw===w&&sh===h){
   for(let y=0;y<h;y++)dst.set(raw.subarray(4*y*w,4*(y+1)*w),4*((y+y0)*stride+x0))
   return
 }
 // Integrate the exact rectangular source footprint directly into the
 // destination. Bounded by the source image, with no large intermediates.
 const sx=sw/w,sy=sh/h,norm=1/(sx*sy)
 for(let y=0;y<h;y++){
   const top=y*sy,bottom=Math.min(sh,(y+1)*sy)
   for(let x=0;x<w;x++){
     const left=x*sx,right=Math.min(sw,(x+1)*sx)
     let red=0,green=0,blue=0,alpha=0
     for(let j=Math.floor(top);j<bottom;j++){
       const wy=Math.min(bottom,j+1)-Math.max(top,j)
       for(let i=Math.floor(left);i<right;i++){
         const p=(j*sw+i)*4
         const weight=wy*(Math.min(right,i+1)-Math.max(left,i))
         red+=weight*raw[p]
         green+=weight*raw[p+1]
         blue+=weight*raw[p+2]
         alpha+=weight*raw[p+3]
       }
     }
     const k=4*((y+y0)*stride+x+x0)
     dst[k]=Math.round(red*norm);dst[k+1]=Math.round(green*norm)
     dst[k+2]=Math.round(blue*norm);dst[k+3]=Math.round(alpha*norm)
   }
 }
}
