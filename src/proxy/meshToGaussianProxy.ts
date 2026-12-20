import * as THREE from 'three/webgpu';
import { addSolid, planReceivers } from './receiverSampling';

/**
 * Stride of each Gaussian node in Float32 units:
 * 7 x vec4<f32> = 28 floats = 112 bytes (16-byte aligned for WGSL storage buffers).
 *
 * Layout:
 *  [0..3]   posArea    : xyz = world position,  w = effective area (m^2)
 *  [4..7]   normalRgh  : xyz = unit normal,     w = roughness [0..1]
 *  [8..11]  tangentSu  : xyz = unit tangent,    w = sigmaU (major semi-axis)
 *  [12..15] bitangSv   : xyz = unit bitangent,  w = sigmaV (minor semi-axis)
 *  [16..19] albedoMet  : xyz = linear albedo,   w = metalness [0..1]
 *  [20..23] emissiveId : xyz = linear emissive, w = childStart (for L1/L2) or dynamicMeshIdx+1 (for L0)
 *  [24..27] radCount   : xyz = outgoing rad,    w = childCount (for L1/L2) or 1.0 (for L0)
 */
export const GAUSSIAN_FLOATS = 28;
export const GAUSSIAN_BYTES = GAUSSIAN_FLOATS * 4;

export interface GaussianNodeCPU {
  px: number; py: number; pz: number; area: number;
  nx: number; ny: number; nz: number; roughness: number;
  tx: number; ty: number; tz: number; sigmaU: number;
  bx: number; by: number; bz: number; sigmaV: number;
  ar: number; ag: number; ab: number; metalness: number;
  er: number; eg: number; eb: number; childStart: number;
  rr: number; rg: number; rb: number; childCount: number;
  normalBucket: number;
  morton: number;
}

export interface GaussianProxyHierarchy {
  l0Count: number;
  l1Count: number;
  l2Count: number;
  l0Data: Float32Array;
  l1Data: Float32Array;
  l2Data: Float32Array;
  buildMs: number;
  sourceTriangles: number;
  totalSurfaceArea: number;
  boundsMin: THREE.Vector3;
  boundsMax: THREE.Vector3;
  normalPartitioned: boolean;
}

/** Tiny CPU texel cache for sampling glTF albedo/emissive maps during load-time proxy generation */
class TextureSamplerCache {
  private cache = new Map<string, { w: number; h: number; data: Uint8ClampedArray } | null>();

  public sampleLinear(
    tex: THREE.Texture | null | undefined,
    u: number,
    v: number,
    isSRGB: boolean
  ): [number, number, number] {
    if (!tex || !tex.image) return [1, 1, 1];
    let entry = this.cache.get(tex.uuid);
    if (entry === undefined) {
      entry = this.rasterizeTexture(tex);
      this.cache.set(tex.uuid, entry);
    }
    if (!entry) return [1, 1, 1];

    // Apply texture repeat/offset & wrap UVs cleanly (glTF uses RepeatWrapping by default)
    const uTrans = u * (tex.repeat?.x ?? 1) + (tex.offset?.x ?? 0);
    const vTrans = v * (tex.repeat?.y ?? 1) + (tex.offset?.y ?? 0);
    const uu = ((uTrans % 1) + 1) % 1;
    const vv = tex.flipY ? 1.0 - (((vTrans % 1) + 1) % 1) : ((vTrans % 1) + 1) % 1;
    const x = Math.min(entry.w - 1, Math.floor(uu * entry.w));
    const y = Math.min(entry.h - 1, Math.floor(vv * entry.h));
    const idx = (y * entry.w + x) * 4;
    let r = entry.data[idx] / 255;
    let g = entry.data[idx + 1] / 255;
    let b = entry.data[idx + 2] / 255;
    if (isSRGB) {
      // Exact IEC 61966-2-1 sRGB EOTF (exponent 2.4, matching hardware rgba8unorm-srgb!)
      r = r <= 0.04045 ? r / 12.92 : Math.pow((r + 0.055) / 1.055, 2.4);
      g = g <= 0.04045 ? g / 12.92 : Math.pow((g + 0.055) / 1.055, 2.4);
      b = b <= 0.04045 ? b / 12.92 : Math.pow((b + 0.055) / 1.055, 2.4);
    }
    return [r, g, b];
  }

  private rasterizeTexture(tex: THREE.Texture): { w: number; h: number; data: Uint8ClampedArray } | null {
    const img = tex.image as any;
    const srcW = img?.naturalWidth ?? img?.width ?? img?.videoWidth ?? 0;
    const srcH = img?.naturalHeight ?? img?.height ?? img?.videoHeight ?? 0;
    if (!srcW || !srcH) return null;

    // Downsample to at most 128x128 for fast load-time light proxy extraction
    const w = Math.min(128, srcW);
    const h = Math.min(128, srcH);

    // V28 Fix: Handle THREE.DataTexture ({ data: Uint8Array, width, height }) directly!
    // Previously ctx.drawImage(img) threw on DataTexture and silently returned [1,1,1] white in the surfel cache!
    if ('data' in img && img.data && (img.data instanceof Uint8Array || img.data instanceof Uint8ClampedArray)) {
      const raw = img.data as Uint8Array | Uint8ClampedArray;
      const out = new Uint8ClampedArray(w * h * 4);
      const scaleX = srcW / w;
      const scaleY = srcH / h;
      for (let y = 0; y < h; y++) {
        const sy = Math.min(srcH - 1, Math.floor((y + 0.5) * scaleY));
        for (let x = 0; x < w; x++) {
          const sx = Math.min(srcW - 1, Math.floor((x + 0.5) * scaleX));
          const si = (sy * srcW + sx) * 4;
          const di = (y * w + x) * 4;
          out[di] = raw[si];
          out[di + 1] = raw[si + 1];
          out[di + 2] = raw[si + 2];
          out[di + 3] = raw[si + 3];
        }
      }
      return { w, h, data: out };
    }

    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return null;
    try {
      ctx.drawImage(img, 0, 0, w, h);
      const data = ctx.getImageData(0, 0, w, h).data;
      return { w, h, data };
    } catch {
      return null;
    }
  }
}

function expandBits10(v: number): number {
  let x = Math.max(0, Math.min(1023, v | 0));
  x = (x | (x << 16)) & 0x030000ff;
  x = (x | (x << 8)) & 0x0300f00f;
  x = (x | (x << 4)) & 0x030c30c3;
  x = (x | (x << 2)) & 0x09249249;
  return x >>> 0;
}

function morton3D(nx: number, ny: number, nz: number): number {
  const x = Math.min(1023, Math.max(0, Math.floor(nx * 1023)));
  const y = Math.min(1023, Math.max(0, Math.floor(ny * 1023)));
  const z = Math.min(1023, Math.max(0, Math.floor(nz * 1023)));
  return (expandBits10(x) | (expandBits10(y) << 1) | (expandBits10(z) << 2)) >>> 0;
}

/**
 * Quantizes a unit normal into 6 canonical signed cube-face buckets (+X,-X,+Y,-Y,+Z,-Z).
 * Ensures front and back faces of thin walls NEVER merge into the same LOD Gaussian.
 */
function quantizeNormalBucket(nx: number, ny: number, nz: number): number {
  const ax = Math.abs(nx);
  const ay = Math.abs(ny);
  const az = Math.abs(nz);
  if (ax >= ay && ax >= az) return nx >= 0 ? 0 : 1;
  if (ay >= ax && ay >= az) return ny >= 0 ? 2 : 3;
  return nz >= 0 ? 4 : 5;
}

function buildOrthonormalBasis(nx: number, ny: number, nz: number): [number, number, number, number, number, number] {
  // Frisvad/Duff branchless-style orthonormal basis
  const ux = Math.abs(ny) < 0.9 ? 0 : 1;
  const uy = Math.abs(ny) < 0.9 ? 1 : 0;
  const uz = 0;
  let tx = uy * nz - uz * ny;
  let ty = uz * nx - ux * nz;
  let tz = ux * ny - uy * nx;
  const tLen = Math.hypot(tx, ty, tz) || 1;
  tx /= tLen; ty /= tLen; tz /= tLen;
  const bx = ny * tz - nz * ty;
  const by = nz * tx - nx * tz;
  const bz = nx * ty - ny * tx;
  return [tx, ty, tz, bx, by, bz];
}

function packNodes(nodes: GaussianNodeCPU[]): Float32Array {
  const arr = new Float32Array(nodes.length * GAUSSIAN_FLOATS);
  for (let i = 0; i < nodes.length; i++) {
    const g = nodes[i];
    const o = i * GAUSSIAN_FLOATS;
    arr[o + 0] = g.px; arr[o + 1] = g.py; arr[o + 2] = g.pz; arr[o + 3] = g.area;
    arr[o + 4] = g.nx; arr[o + 5] = g.ny; arr[o + 6] = g.nz; arr[o + 7] = g.roughness;
    arr[o + 8] = g.tx; arr[o + 9] = g.ty; arr[o + 10] = g.tz; arr[o + 11] = g.sigmaU;
    arr[o + 12] = g.bx; arr[o + 13] = g.by; arr[o + 14] = g.bz; arr[o + 15] = g.sigmaV;
    arr[o + 16] = g.ar; arr[o + 17] = g.ag; arr[o + 18] = g.ab; arr[o + 19] = g.metalness;
    arr[o + 20] = g.er; arr[o + 21] = g.eg; arr[o + 22] = g.eb; arr[o + 23] = g.childStart;
    arr[o + 24] = g.rr; arr[o + 25] = g.rg; arr[o + 26] = g.rb; arr[o + 27] = g.childCount;
  }
  return arr;
}

/**
 * Exact 2D Moment-Matched Merging of child Gaussians into a single parent anisotropic 2D Gaussian.
 * Conserves total surface area, normal orientation, albedo, emissive, and 2nd-moment tangent covariance.
 */
function mergeClusterMomentMatched(
  children: GaussianNodeCPU[],
  start: number,
  count: number,
  boundsMin: THREE.Vector3,
  boundsSpan: THREE.Vector3
): GaussianNodeCPU {
  let totalArea = 0;
  let px = 0, py = 0, pz = 0;
  let nx = 0, ny = 0, nz = 0;
  let ar = 0, ag = 0, ab = 0;
  let er = 0, eg = 0, eb = 0;
  let roughness = 0, metalness = 0;

  for (let i = 0; i < count; i++) {
    const c = children[start + i];
    const w = Math.max(c.area, 1e-6);
    totalArea += w;
    px += c.px * w; py += c.py * w; pz += c.pz * w;
    nx += c.nx * w; ny += c.ny * w; nz += c.nz * w;
    ar += c.ar * w; ag += c.ag * w; ab += c.ab * w;
    er += c.er * w; eg += c.eg * w; eb += c.eb * w;
    roughness += c.roughness * w;
    metalness += c.metalness * w;
  }

  const invA = 1 / Math.max(totalArea, 1e-6);
  px *= invA; py *= invA; pz *= invA;
  ar *= invA; ag *= invA; ab *= invA;
  er *= invA; eg *= invA; eb *= invA;
  roughness *= invA;
  metalness *= invA;

  const nLen = Math.hypot(nx, ny, nz);
  if (nLen > 1e-5) {
    nx /= nLen; ny /= nLen; nz /= nLen;
  } else {
    nx = children[start].nx; ny = children[start].ny; nz = children[start].nz;
  }

  // Initial tangent frame around area-weighted normal
  const [t0x, t0y, t0z, b0x, b0y, b0z] = buildOrthonormalBasis(nx, ny, nz);

  // Compute 2x2 projected tangent-plane covariance:
  // Cov_2D = (1/A) * sum_i A_i * (cov_i_proj + [du_i, dv_i]^T [du_i, dv_i])
  let cUU = 0, cVV = 0, cUV = 0;
  for (let i = 0; i < count; i++) {
    const c = children[start + i];
    const w = Math.max(c.area, 1e-6) * invA;
    const dx = c.px - px;
    const dy = c.py - py;
    const dz = c.pz - pz;
    const du = dx * t0x + dy * t0y + dz * t0z;
    const dv = dx * b0x + dy * b0y + dz * b0z;

    // Project child's anisotropic axes onto parent tangent frame
    const tu = c.tx * t0x + c.ty * t0y + c.tz * t0z;
    const tv = c.tx * b0x + c.ty * b0y + c.tz * b0z;
    const bu = c.bx * t0x + c.by * t0y + c.bz * t0z;
    const bv = c.bx * b0x + c.by * b0y + c.bz * b0z;
    const su2 = c.sigmaU * c.sigmaU;
    const sv2 = c.sigmaV * c.sigmaV;

    cUU += w * (du * du + su2 * tu * tu + sv2 * bu * bu);
    cVV += w * (dv * dv + su2 * tv * tv + sv2 * bv * bv);
    cUV += w * (du * dv + su2 * tu * tv + sv2 * bu * bv);
  }

  // Closed-form 2x2 symmetric eigendecomposition -> exact principal axes & radii!
  const trace = cUU + cVV;
  const diff = cUU - cVV;
  const disc = Math.sqrt(Math.max(0, diff * diff + 4 * cUV * cUV));
  const lam1 = Math.max(1e-5, 0.5 * (trace + disc));
  const lam2 = Math.max(1e-5, 0.5 * (trace - disc));

  // Rotate tangent frame by principal eigenvector angle
  let cosA = 1;
  let sinA = 0;
  if (Math.abs(cUV) > 1e-7) {
    const angle = 0.5 * Math.atan2(2 * cUV, diff);
    cosA = Math.cos(angle);
    sinA = Math.sin(angle);
  } else if (cVV > cUU) {
    cosA = 0;
    sinA = 1;
  }

  const tx = t0x * cosA + b0x * sinA;
  const ty = t0y * cosA + b0y * sinA;
  const tz = t0z * cosA + b0z * sinA;
  const bx = -t0x * sinA + b0x * cosA;
  const by = -t0y * sinA + b0y * cosA;
  const bz = -t0z * sinA + b0z * cosA;

  // Scale slightly so merged disk encloses child footprints cleanly without gaps
  let sigmaU = Math.sqrt(lam1) * 1.18;
  let sigmaV = Math.sqrt(lam2) * 1.18;

  // Area-equivalence floor so merged cluster never shrinks below its covered surface area
  const minR = Math.sqrt(totalArea / Math.PI) * 0.65;
  sigmaU = Math.max(sigmaU, minR);
  sigmaV = Math.max(sigmaV, minR * 0.55);

  const ux = (px - boundsMin.x) / Math.max(boundsSpan.x, 1e-4);
  const uy = (py - boundsMin.y) / Math.max(boundsSpan.y, 1e-4);
  const uz = (pz - boundsMin.z) / Math.max(boundsSpan.z, 1e-4);

  return {
    px, py, pz, area: totalArea,
    nx, ny, nz, roughness,
    tx, ty, tz, sigmaU,
    bx, by, bz, sigmaV,
    ar, ag, ab, metalness,
    er, eg, eb, childStart: start,
    rr: er, rg: eg, rb: eb, childCount: count,
    normalBucket: quantizeNormalBucket(nx, ny, nz),
    morton: morton3D(ux, uy, uz),
  };
}

function buildLodLevel(
  children: GaussianNodeCPU[],
  targetCount: number,
  normalPartitioned: boolean,
  boundsMin: THREE.Vector3,
  boundsSpan: THREE.Vector3,
  maxClusterSpan: number
): GaussianNodeCPU[] {
  if (children.length === 0) return [];
  const kTarget = Math.max(2, Math.ceil(children.length / Math.max(1, targetCount)));
  const parents: GaussianNodeCPU[] = [];

  let i = 0;
  while (i < children.length) {
    const start = i;
    const bucket = children[i].normalBucket;
    let minX = children[i].px, maxX = children[i].px;
    let minY = children[i].py, maxY = children[i].py;
    let minZ = children[i].pz, maxZ = children[i].pz;
    i++;

    while (i < children.length && i - start < kTarget) {
      const c = children[i];
      if (normalPartitioned && c.normalBucket !== bucket) break;

      const nMinX = Math.min(minX, c.px), nMaxX = Math.max(maxX, c.px);
      const nMinY = Math.min(minY, c.py), nMaxY = Math.max(maxY, c.py);
      const nMinZ = Math.min(minZ, c.pz), nMaxZ = Math.max(maxZ, c.pz);
      const span = Math.hypot(nMaxX - nMinX, nMaxY - nMinY, nMaxZ - nMinZ);
      if (span > maxClusterSpan) break;

      minX = nMinX; maxX = nMaxX;
      minY = nMinY; maxY = nMaxY;
      minZ = nMinZ; maxZ = nMaxZ;
      i++;
    }

    parents.push(mergeClusterMomentMatched(children, start, i - start, boundsMin, boundsSpan));
  }

  return parents;
}

interface CollectedTri {
  ax: number; ay: number; az: number;
  bx: number; by: number; bz: number;
  cx: number; cy: number; cz: number;
  nx: number; ny: number; nz: number;
  u0: number; v0: number;
  u1: number; v1: number;
  u2: number; v2: number;
  area: number;
  ar: number; ag: number; ab: number;
  er: number; eg: number; eb: number;
  roughness: number;
  metalness: number;
  map: THREE.Texture | null;
  emissiveMap: THREE.Texture | null;
  emissiveIntensity: number;
  twoSided: boolean;
}

/**
 * Converts ANY Three.js Scene (procedural or loaded glTF) directly into a 3-level
 * Normal-Partitioned, Moment-Matched Anisotropic 2D Surfel-Gaussian Light Proxy.
 */
export function buildGaussianProxyFromScene(
  scene: THREE.Object3D,
  targetL0Budget = 4096,
  normalPartitioned = true,
  worldLighting = false,
  excludedRoots?: ReadonlySet<THREE.Object3D>
): GaussianProxyHierarchy {
  const t0 = performance.now();
  scene.updateMatrixWorld(true);

  const texCache = new TextureSamplerCache();
  const tris: CollectedTri[] = [];
  const solids = { positions: [] as number[], bounds: [] as THREE.Box3[] };
  const boundsMin = new THREE.Vector3(Infinity, Infinity, Infinity);
  const boundsMax = new THREE.Vector3(-Infinity, -Infinity, -Infinity);

  const vA = new THREE.Vector3();
  const vB = new THREE.Vector3();
  const vC = new THREE.Vector3();
  const e1 = new THREE.Vector3();
  const e2 = new THREE.Vector3();
  const triN = new THREE.Vector3();
  const linCol = new THREE.Color();
  const linEmi = new THREE.Color();
  const instCol = new THREE.Color();
  const instMat = new THREE.Matrix4();
  const worldInstMat = new THREE.Matrix4();

  let totalArea = 0;

  scene.traverseVisible((obj) => {
    if (obj.userData?.isProxyOverlay || obj.userData?.excludeFromRadianceCache) return;
    const mesh = obj as THREE.Mesh;
    if (!mesh.isMesh || !mesh.geometry) return;
    if (excludedRoots?.size) {
      for (let ancestor: THREE.Object3D | null = mesh; ancestor; ancestor = ancestor.parent) {
        if (excludedRoots.has(ancestor)) return;
        if (ancestor === scene) break;
      }
    }

    const instMesh = (mesh as THREE.InstancedMesh).isInstancedMesh ? (mesh as THREE.InstancedMesh) : null;
    const skinnedMesh = (mesh as THREE.SkinnedMesh).isSkinnedMesh && (mesh as THREE.SkinnedMesh).skeleton
      ? (mesh as THREE.SkinnedMesh)
      : null;
    const instCount = instMesh ? Math.max(0, instMesh.count) : 1;
    if (instCount === 0) return;

    const geom = mesh.geometry;
    const posAttr = geom.getAttribute('position');
    if (!posAttr) return;
    const uvAttr = geom.getAttribute('uv');
    const colorAttr = geom.getAttribute('color');
    const idxAttr = geom.getIndex();
    const totalCount = idxAttr ? idxAttr.count : posAttr.count;
    const matList = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
    const groups = geom.groups && geom.groups.length > 0
      ? geom.groups
      : [{ start: 0, count: totalCount, materialIndex: 0 }];

    // Stride ultra-dense instanced meshes when sampling the L0 light proxy to keep load-time proxy builds <20ms
    const instStep = instCount > 256 ? Math.ceil(instCount / 256) : 1;

    for (let instIdx = 0; instIdx < instCount; instIdx += instStep) {
      let mw = mesh.matrixWorld;
      let hasInstColor = false;
      if (instMesh) {
        instMesh.getMatrixAt(instIdx, instMat);
        worldInstMat.multiplyMatrices(mesh.matrixWorld, instMat);
        mw = worldInstMat;
        if (instMesh.instanceColor) {
          instMesh.getColorAt(instIdx, instCol);
          hasInstColor = true;
        }
      }

      const instanceStart = tris.length;
      const mirrored = worldLighting && mw.determinant() < 0;
      let solid = worldLighting;
      for (const grp of groups) {
        const rawMat = (Array.isArray(mesh.material)
          ? matList[grp.materialIndex ?? 0]
          : mesh.material) as any;
        if (!rawMat || rawMat.visible === false) continue;
        if(forwardAlpha(rawMat))continue;
        if (rawMat.opacity !== undefined && rawMat.opacity < 0.25) continue;
        if (rawMat.side !== THREE.FrontSide || rawMat.transparent || rawMat.alphaTest > 0 || rawMat.alphaHash ||
            rawMat.clippingPlanes?.length ||
            rawMat.alphaMap || rawMat.transmission > 0 || rawMat.opacity < 1) solid = false;

        if (rawMat.color) linCol.copy(rawMat.color);
        else linCol.setRGB(0.8, 0.8, 0.8);
        if (hasInstColor) linCol.multiply(instCol);

        const emiInt = typeof rawMat.emissiveIntensity === 'number' && Number.isFinite(rawMat.emissiveIntensity) ? rawMat.emissiveIntensity : 1.0;
        if (rawMat.emissive) linEmi.copy(rawMat.emissive).multiplyScalar(emiInt);
        else linEmi.setRGB(0, 0, 0);

        const roughness = typeof rawMat.roughness === 'number' && Number.isFinite(rawMat.roughness) ? Math.min(1.0, Math.max(0.04, rawMat.roughness)) : 0.85;
        const metalness = typeof rawMat.metalness === 'number' && Number.isFinite(rawMat.metalness) ? Math.min(1.0, Math.max(0.0, rawMat.metalness)) : 0.0;
        const map: THREE.Texture | null = rawMat.map ?? null;
        const emissiveMap: THREE.Texture | null = rawMat.emissiveMap ?? null;
        const useVertexColors = Boolean(rawMat.vertexColors && colorAttr);

        const range = geom.drawRange;
        const begin = worldLighting ? Math.max(grp.start, range.start) : grp.start;
        const end = Math.min(grp.start + grp.count, totalCount, worldLighting ? range.start + range.count : Infinity);
        for (let k = begin; k + 2 < end; k += 3) {
          const i0 = idxAttr ? idxAttr.getX(k) : k;
          const i1 = idxAttr ? idxAttr.getX(k + 1) : k + 1;
          const i2 = idxAttr ? idxAttr.getX(k + 2) : k + 2;

          vA.fromBufferAttribute(posAttr, i0);
          vB.fromBufferAttribute(posAttr, i1);
          vC.fromBufferAttribute(posAttr, i2);
          if (skinnedMesh) {
            skinnedMesh.applyBoneTransform(i0, vA);
            skinnedMesh.applyBoneTransform(i1, vB);
            skinnedMesh.applyBoneTransform(i2, vC);
          }
          vA.applyMatrix4(mw);
          vB.applyMatrix4(mw);
          vC.applyMatrix4(mw);

          if (
            !Number.isFinite(vA.x) || !Number.isFinite(vA.y) || !Number.isFinite(vA.z) ||
            !Number.isFinite(vB.x) || !Number.isFinite(vB.y) || !Number.isFinite(vB.z) ||
            !Number.isFinite(vC.x) || !Number.isFinite(vC.y) || !Number.isFinite(vC.z)
          ) {
            continue;
          }

          e1.subVectors(vB, vA);
          e2.subVectors(vC, vA);
          triN.crossVectors(e1, e2);
          const dblArea = triN.length();
          if (!Number.isFinite(dblArea) || dblArea < 1e-7) continue;

          const area = 0.5 * dblArea * instStep;
          triN.divideScalar(dblArea);
          if (worldLighting && mirrored !== (rawMat.side === THREE.BackSide)) triN.negate();

          boundsMin.min(vA).min(vB).min(vC);
          boundsMax.max(vA).max(vB).max(vC);
          totalArea += area;

          const u0 = uvAttr ? uvAttr.getX(i0) : 0;
          const v0 = uvAttr ? uvAttr.getY(i0) : 0;
          const u1 = uvAttr ? uvAttr.getX(i1) : 0;
          const v1 = uvAttr ? uvAttr.getY(i1) : 0;
          const u2 = uvAttr ? uvAttr.getX(i2) : 0;
          const v2 = uvAttr ? uvAttr.getY(i2) : 0;

          let ar = linCol.r, ag = linCol.g, ab = linCol.b;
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

          tris.push({
            ax: vA.x, ay: vA.y, az: vA.z,
            bx: vB.x, by: vB.y, bz: vB.z,
            cx: vC.x, cy: vC.y, cz: vC.z,
            nx: triN.x, ny: triN.y, nz: triN.z,
            u0, v0, u1, v1, u2, v2,
            area,
            ar, ag, ab,
            er: linEmi.r, eg: linEmi.g, eb: linEmi.b,
            roughness,
            metalness,
            map,
            emissiveMap,
            emissiveIntensity: emiInt,
            twoSided: worldLighting && rawMat.side === THREE.DoubleSide,
          });
        }
      }
      if (solid) addSolid(solids, tris, instanceStart, mirrored);
    }
  });

  if (tris.length === 0 || totalArea <= 0) {
    boundsMin.set(-1, -1, -1);
    boundsMax.set(1, 1, 1);
    return {
      l0Count: 0, l1Count: 0, l2Count: 0,
      l0Data: new Float32Array(0),
      l1Data: new Float32Array(0),
      l2Data: new Float32Array(0),
      buildMs: performance.now() - t0,
      sourceTriangles: 0,
      totalSurfaceArea: 0,
      boundsMin, boundsMax, normalPartitioned,
    };
  }

  const boundsSpan = boundsMax.clone().sub(boundsMin);
  const sceneDiag = Math.max(boundsSpan.length(), 0.5);

  // Area-stratified deterministic sampling across all triangles:
  // Large walls automatically subdivide into clean regular sub-Gaussians;
  // Dense glTF meshes (Sponza / Helmet) sample uniformly by area so every m^2 gets balanced proxy density!
  const plan = worldLighting ? planReceivers(tris, solids, targetL0Budget) : null;
  if (plan?.groups.length) totalArea = plan.area;
  const targetAreaPerSplat = totalArea / Math.max(64, targetL0Budget);
  // Area-stratified emissive reservation (caps forced emissive surfels at <=12% of budget so dense emissiveMap
  // meshes like DamagedHelmet or Sunlit Loft never blow past targetL0Budget while small area lights stay represented!)
  let totalEmissiveArea = 0;
  for (let t = 0; t < tris.length; t++) {
    const tri = tris[t];
    if (tri.er + tri.eg + tri.eb > 0.05) {
      totalEmissiveArea += tri.area;
    }
  }
  const maxEmissiveExtras = Math.min(256, Math.max(32, Math.floor(targetL0Budget * 0.12)));
  const emissiveAreaPerSplat = totalEmissiveArea > 0 ? totalEmissiveArea / maxEmissiveExtras : 1e9;
  const l0Nodes: GaussianNodeCPU[] = [];

  // Deterministic R2 quasirandom sequence for sub-triangle stratified placement
  const phi2 = 1.324717957244746;
  const a1 = 1 / phi2;
  const a2 = 1 / (phi2 * phi2);
  let qIdx = 1;
  let areaCarry = targetAreaPerSplat * 0.5;
  let emiAreaCarry = emissiveAreaPerSplat * 0.5;

  const groups = plan?.groups.length ? plan.groups : null;
  for (let t = 0; t < (groups?.length ?? tris.length); t++) {
    const tri = groups?.[t].face ?? tris[t];
    const isEmissive = tri.er + tri.eg + tri.eb > 0.05;
    let count = 0;
    if (groups) {
      count = groups[t].points.length / 2;
    } else {
      areaCarry += tri.area;
      while (areaCarry >= targetAreaPerSplat) {
        areaCarry -= targetAreaPerSplat;
        count++;
      }
      if (isEmissive) {
        emiAreaCarry += tri.area;
        if (count === 0 && emiAreaCarry >= emissiveAreaPerSplat) {
          emiAreaCarry -= emissiveAreaPerSplat;
          count = 1;
        } else if (count > 0 && emiAreaCarry >= emissiveAreaPerSplat) {
          emiAreaCarry %= emissiveAreaPerSplat;
        }
      }
    }
    if (count === 0) continue;

    // Build Jacobian tangent frame aligned with triangle longest edge for crisp anisotropy
    let e1x = tri.bx - tri.ax, e1y = tri.by - tri.ay, e1z = tri.bz - tri.az;
    let e2x = tri.cx - tri.ax, e2y = tri.cy - tri.ay, e2z = tri.cz - tri.az;
    const len1 = Math.hypot(e1x, e1y, e1z);
    const len2 = Math.hypot(e2x, e2y, e2z);
    let tx: number, ty: number, tz: number;
    if (len1 >= len2 && len1 > 1e-6) {
      tx = e1x / len1; ty = e1y / len1; tz = e1z / len1;
    } else if (len2 > 1e-6) {
      tx = e2x / len2; ty = e2y / len2; tz = e2z / len2;
    } else {
      const basis = buildOrthonormalBasis(tri.nx, tri.ny, tri.nz);
      tx = basis[0]; ty = basis[1]; tz = basis[2];
    }
    // Orthonormal bitangent = cross(normal, tangent)
    let bx = tri.ny * tz - tri.nz * ty;
    let by = tri.nz * tx - tri.nx * tz;
    let bz = tri.nx * ty - tri.ny * tx;
    const bLen = Math.hypot(bx, by, bz) || 1;
    bx /= bLen; by /= bLen; bz /= bLen;

    // Measure triangle aspect ratio along (t, b) so long narrow beams produce elongated Gaussians!
    const p1u = e1x * tx + e1y * ty + e1z * tz;
    const p1v = e1x * bx + e1y * by + e1z * bz;
    const p2u = e2x * tx + e2y * ty + e2z * tz;
    const p2v = e2x * bx + e2y * by + e2z * bz;
    const spanU = Math.max(0, p1u, p2u) - Math.min(0, p1u, p2u);
    const spanV = Math.max(0, p1v, p2v) - Math.min(0, p1v, p2v);
    const aspect = count <= 2 ? Math.max(0.35, Math.min(3.2, Math.sqrt(Math.max(spanU, 1e-4) / Math.max(spanV, 1e-4)))) : 1.0;

    const splatArea = groups && plan ? plan.sampleArea / (isEmissive ? 1 + plan.boost : 1)
      : isEmissive && count === 1 && tri.area < targetAreaPerSplat
      ? tri.area
      : Math.max(tri.area / count, targetAreaPerSplat * 0.6);
    const baseRadius = Math.sqrt(splatArea / Math.PI) * 1.25;
    const sigmaU = baseRadius * aspect;
    const sigmaV = baseRadius / aspect;

    // R2 also covers the last strip of a large face when its allocation
    // is not a perfect square. An incomplete square grid leaves holes.

    for (let s = 0; s < count; s++) {
      let r1: number;
      let r2: number;
      if (groups) {
        r1 = groups[t].points[2 * s];
        r2 = groups[t].points[2 * s + 1];
      } else if (count === 1) {
        r1 = 0.3333;
        r2 = 0.3333;
      } else {
        r1 = (qIdx * a1) % 1;
        r2 = (qIdx * a2) % 1;
        qIdx++;
      }

      // Uniform area-preserving map from unit square [0,1]^2 -> triangle barycentrics
      const sqR1 = Math.sqrt(r1);
      const w0 = 1 - sqR1;
      const w1 = sqR1 * (1 - r2);
      const w2 = sqR1 * r2;

      const px = tri.ax * w0 + tri.bx * w1 + tri.cx * w2;
      const py = tri.ay * w0 + tri.by * w1 + tri.cy * w2;
      const pz = tri.az * w0 + tri.bz * w1 + tri.cz * w2;

      let ar = tri.ar, ag = tri.ag, ab = tri.ab;
      let er = tri.er, eg = tri.eg, eb = tri.eb;
      if (tri.map || tri.emissiveMap) {
        const u = tri.u0 * w0 + tri.u1 * w1 + tri.u2 * w2;
        const v = tri.v0 * w0 + tri.v1 * w1 + tri.v2 * w2;
        if (tri.map) {
          const [tr, tg, tb] = texCache.sampleLinear(tri.map, u, v, true);
          ar *= tr; ag *= tg; ab *= tb;
        }
        if (tri.emissiveMap) {
          const [tr, tg, tb] = texCache.sampleLinear(tri.emissiveMap, u, v, true);
          er *= tr; eg *= tg; eb *= tb;
        }
      }

      const ux = (px - boundsMin.x) / Math.max(boundsSpan.x, 1e-4);
      const uy = (py - boundsMin.y) / Math.max(boundsSpan.y, 1e-4);
      const uz = (pz - boundsMin.z) / Math.max(boundsSpan.z, 1e-4);

      l0Nodes.push({
        px, py, pz, area: splatArea,
        nx: tri.nx, ny: tri.ny, nz: tri.nz, roughness: tri.roughness,
        tx, ty, tz, sigmaU,
        bx, by, bz, sigmaV,
        ar, ag, ab, metalness: tri.metalness,
        er, eg, eb, childStart: 0,
        rr: er, rg: eg, rb: eb, childCount: 1,
        normalBucket: quantizeNormalBucket(tri.nx, tri.ny, tri.nz),
        morton: morton3D(ux, uy, uz),
      });
    }
  }

  // Sort L0 by (normalBucket, morton3D) if normalPartitioned else morton3D only!
  l0Nodes.sort((a, b) => {
    if (normalPartitioned && a.normalBucket !== b.normalBucket) {
      return a.normalBucket - b.normalBucket;
    }
    return a.morton - b.morton;
  });

  // Build L1 (~640-896 Gaussians: optimal size for lockstep shared-memory workgroup probe tracing)
  const targetL1 = Math.min(896, Math.max(256, Math.floor(l0Nodes.length / 5)));
  const l1Nodes = buildLodLevel(
    l0Nodes,
    targetL1,
    normalPartitioned,
    boundsMin,
    boundsSpan,
    sceneDiag * 0.14
  );

  // Build L2 (~140-200 coarse macro-emitters for fast GPU multi-bounce feedback)
  const targetL2 = Math.min(200, Math.max(48, Math.floor(l1Nodes.length / 4)));
  const l2Nodes = buildLodLevel(
    l1Nodes,
    targetL2,
    normalPartitioned,
    boundsMin,
    boundsSpan,
    sceneDiag * 0.34
  );

  return {
    l0Count: l0Nodes.length,
    l1Count: l1Nodes.length,
    l2Count: l2Nodes.length,
    l0Data: packNodes(l0Nodes),
    l1Data: packNodes(l1Nodes),
    l2Data: packNodes(l2Nodes),
    buildMs: performance.now() - t0,
    sourceTriangles: tris.length,
    totalSurfaceArea: totalArea,
    boundsMin,
    boundsMax,
    normalPartitioned,
  };
}

function forwardAlpha(m:any){
  return !!(m && m.transparent && !m.depthWrite && m.blending===THREE.NormalBlending &&
    !m.alphaHash && !(m.alphaTest>0) && !(m.transmission>0) && !m.transmissionNode &&
    (m.isMeshStandardMaterial || m.isMeshBasicMaterial));
}
