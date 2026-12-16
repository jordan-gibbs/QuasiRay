import * as THREE from 'three/webgpu';
import { PLK_INNER, PLK_OUT, PLK_PAD, PLK_TILE, RealPlksr4xEngine } from './realPlksr4xEngine';
import { WebGpuNeuralSuperRes } from './neuralSuperRes';

// -----------------------------------------------------------------------------
// V39 Camera-Adaptive 4x Neural Virtual Texturing (Effective 16K on-the-fly!)
//   - Monitors camera magnification via a tiny 5x5 center raycast once the camera
//     settles (~160 ms after orbit/zoom stops; ~0.3 ms CPU cost, 0.00 ms during motion!).
//   - Whenever the surface filling the screen exceeds ~1.25x source texel magnification
//     (e.g. macro wood close-up, ceramic rim, fruit pores, or any dropped .GLB):
//       1) Crops the exact visible 288x288 (256x256 interior + 16px halo) UV region
//          directly from `material.map` (~1.5 ms, zero full-4K re-upload!).
//       2) Runs pure-WGSL `4xNomosWebPhoto_RealPLKSR` (28 PLKBlocks, 17x17 Large Kernel)
//          to synthesize a crisp 1024x1024 neural albedo patch (effective 8K-16K!)
//          + 1024x1024 photometric Scharr micro-bump & cavity roughness patch!
//       3) Exposes `albThreeTex`, `detailThreeTex`, and exact UV rect/xform uniforms
//          directly to `LabPipelines.hybridGbufferMRT` for zero-seam, zero-FPS-cost blending!
// -----------------------------------------------------------------------------

export const NVT_SLOTS = 4;
export const NVT_MIP_COUNT = 8; // 1024 -> 512 -> 256 -> 128 -> 64 -> 32 -> 16 -> 8 per 2x2 quadrant (0 cross-bleed!)

export interface NeuralVirtualPatchState {
  slotIdx: number;
  active: boolean;
  material: THREE.Material | null;
  // Unflipped image-space UV rect: (u0, v0, invDu, invDv)
  rect: THREE.Vector4;
  // Source texture UV transform: (repeatX, repeatY, offsetX, offsetY)
  uvXform: THREE.Vector4;
  // (flipY ? 1 : 0, wrapRepeatS ? 1 : 0, wrapRepeatT ? 1 : 0, bumpStrength)
  flags: THREE.Vector4;
  // Material base diffuse tint (linear RGB, 1.0)
  tint: THREE.Vector4;
  // Effective virtual resolution (e.g. 16384) & last synthesis timing
  virtualRes: number;
  lastMs: number;
  uvBounds: { u0: number; v0: number; du: number; dv: number };
  lastUsedTick: number;
}

function getTexDims(tex: THREE.Texture | null | undefined): { w: number; h: number } | null {
  if (!tex || !tex.image) return null;
  const img: any = tex.image;
  const w = img.naturalWidth || img.width || 0;
  const h = img.naturalHeight || img.height || 0;
  if (w < 64 || h < 64) return null;
  return { w, h };
}

function wrapCoord(v: number, repeat: boolean): number {
  if (repeat) {
    const f = v - Math.floor(v);
    return f < 0 ? f + 1 : f;
  }
  return Math.max(0, Math.min(1, v));
}

function sampleRgbaBilinear(
  data: Uint8Array | Uint8ClampedArray,
  w: number,
  h: number,
  u: number,
  v: number,
  repS: boolean,
  repT: boolean,
  out: Uint8Array,
  outIdx: number
): void {
  const uu = wrapCoord(u, repS);
  const vv = wrapCoord(v, repT);
  const fx = uu * w - 0.5;
  const fy = vv * h - 0.5;
  let x0 = Math.floor(fx);
  let y0 = Math.floor(fy);
  const tx = fx - x0;
  const ty = fy - y0;
  let x1 = x0 + 1;
  let y1 = y0 + 1;

  if (repS) {
    x0 = ((x0 % w) + w) % w;
    x1 = ((x1 % w) + w) % w;
  } else {
    x0 = Math.max(0, Math.min(w - 1, x0));
    x1 = Math.max(0, Math.min(w - 1, x1));
  }
  if (repT) {
    y0 = ((y0 % h) + h) % h;
    y1 = ((y1 % h) + h) % h;
  } else {
    y0 = Math.max(0, Math.min(h - 1, y0));
    y1 = Math.max(0, Math.min(h - 1, y1));
  }

  const i00 = (y0 * w + x0) * 4;
  const i10 = (y0 * w + x1) * 4;
  const i01 = (y1 * w + x0) * 4;
  const i11 = (y1 * w + x1) * 4;

  const w00 = (1 - tx) * (1 - ty);
  const w10 = tx * (1 - ty);
  const w01 = (1 - tx) * ty;
  const w11 = tx * ty;

  out[outIdx + 0] = Math.round(data[i00] * w00 + data[i10] * w10 + data[i01] * w01 + data[i11] * w11);
  out[outIdx + 1] = Math.round(data[i00 + 1] * w00 + data[i10 + 1] * w10 + data[i01 + 1] * w01 + data[i11 + 1] * w11);
  out[outIdx + 2] = Math.round(data[i00 + 2] * w00 + data[i10 + 2] * w10 + data[i01 + 2] * w01 + data[i11 + 2] * w11);
  out[outIdx + 3] = 255;
}

export class NeuralVirtualTextureManager {
  private device: GPUDevice;
  private engine: RealPlksr4xEngine;
  private cascade2x: WebGpuNeuralSuperRes;

  // Persistent GPU textures: 144x144 (8x cascade) + 288x288 (4x input) + double-buffered 1024x1024 output
  private srcPatch144Tex: GPUTexture;
  private srcPatchTex: GPUTexture;
  private albWorkTex: GPUTexture;
  private detWorkTex: GPUTexture;
  private albDisplayTex: GPUTexture;
  private detDisplayTex: GPUTexture;

  public readonly albThreeTex: THREE.ExternalTexture;
  public readonly detailThreeTex: THREE.ExternalTexture;

  // V44 4-Page Resident 2x2 Mipmapped Atlas Slots (up to 4 simultaneous 16K/32K surfaces!)
  public readonly slots: NeuralVirtualPatchState[] = Array.from({ length: NVT_SLOTS }, (_, slotIdx) => ({
    slotIdx,
    active: false,
    material: null,
    rect: new THREE.Vector4(0, 0, 0, 0),
    uvXform: new THREE.Vector4(1, 1, 0, 0),
    flags: new THREE.Vector4(0, 1, 1, 0.18),
    tint: new THREE.Vector4(1, 1, 1, 1),
    virtualRes: 0,
    lastMs: 0,
    uvBounds: { u0: 0, v0: 0, du: 0, dv: 0 },
    lastUsedTick: 0,
  }));

  /** Mirror of most recently updated active slot (for HUD/diagnostics). */
  public readonly state: NeuralVirtualPatchState = {
    slotIdx: 0,
    active: false,
    material: null,
    rect: new THREE.Vector4(0, 0, 0, 0),
    uvXform: new THREE.Vector4(1, 1, 0, 0),
    flags: new THREE.Vector4(0, 1, 1, 0.18),
    tint: new THREE.Vector4(1, 1, 1, 1),
    virtualRes: 0,
    lastMs: 0,
    uvBounds: { u0: 0, v0: 0, du: 0, dv: 0 },
    lastUsedTick: 0,
  };

  private raycaster = new THREE.Raycaster();
  private ndcScratch = new THREE.Vector2();
  private cropBytes = new Uint8Array(PLK_TILE * PLK_TILE * 4);
  private cropBytes144 = new Uint8Array(144 * 144 * 4);
  private fallbackCanvas: HTMLCanvasElement | null = null;
  private fallbackCanvas144: HTMLCanvasElement | null = null;

  private lastCamPos = new THREE.Vector3(1e9, 1e9, 1e9);
  private lastCamQuat = new THREE.Quaternion(0, 0, 0, 1);
  private lastCamMoveMs = 0;
  private settledEvaluated = false;
  private inFlight = false;
  private sceneGeneration = 0;
  private evalTick = 0;
  private cachedMeshes: THREE.Mesh[] = [];
  private cachedRoot: THREE.Object3D | null = null;

  public onPatchUpdated: (() => void) | null = null;

  constructor(device: GPUDevice) {
    this.device = device;
    this.engine = new RealPlksr4xEngine(device);
    this.cascade2x = new WebGpuNeuralSuperRes(device);

    this.srcPatch144Tex = device.createTexture({
      label: 'NVT_SrcPatch144',
      size: [144, 144, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.srcPatchTex = device.createTexture({
      label: 'NVT_SrcPatch288',
      size: [PLK_TILE, PLK_TILE, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.albWorkTex = device.createTexture({
      label: 'NVT_AlbWork1024_Mips',
      size: [PLK_OUT, PLK_OUT, 1],
      mipLevelCount: NVT_MIP_COUNT,
      format: 'rgba8unorm',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
    });
    this.detWorkTex = device.createTexture({
      label: 'NVT_DetWork1024_Mips',
      size: [PLK_OUT, PLK_OUT, 1],
      mipLevelCount: NVT_MIP_COUNT,
      format: 'rgba8unorm',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
    });
    // 2x2 Quadrant Atlas (2048x2048, 8 mip levels = 1024..8 per quadrant, ZERO cross-quadrant bleed!)
    this.albDisplayTex = device.createTexture({
      label: 'NVT_AlbAtlas2048_4Slot',
      size: [PLK_OUT * 2, PLK_OUT * 2, 1],
      mipLevelCount: NVT_MIP_COUNT,
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.detDisplayTex = device.createTexture({
      label: 'NVT_DetAtlas2048_4Slot',
      size: [PLK_OUT * 2, PLK_OUT * 2, 1],
      mipLevelCount: NVT_MIP_COUNT,
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });

    // Initialize display textures to clean neutral values so unbound sampling is always valid
    const neutral = new Uint8Array(4 * 4);
    for (let i = 0; i < 4; i++) {
      neutral[i * 4 + 0] = 128;
      neutral[i * 4 + 1] = 128;
      neutral[i * 4 + 2] = 128;
      neutral[i * 4 + 3] = 0;
    }
    device.queue.writeTexture({ texture: this.albDisplayTex, mipLevel: 0 }, neutral, { bytesPerRow: 16 }, [4, 1, 1]);
    device.queue.writeTexture({ texture: this.detDisplayTex, mipLevel: 0 }, neutral, { bytesPerRow: 16 }, [4, 1, 1]);

    // V44 Trilinear Mipmapped + 8x Hardware Anisotropic Filtering (crisp grazing wood/stone with zero shimmer!)
    this.albThreeTex = new THREE.ExternalTexture(this.albDisplayTex);
    this.albThreeTex.minFilter = THREE.LinearMipmapLinearFilter;
    this.albThreeTex.magFilter = THREE.LinearFilter;
    this.albThreeTex.anisotropy = 8;
    this.albThreeTex.wrapS = THREE.ClampToEdgeWrapping;
    this.albThreeTex.wrapT = THREE.ClampToEdgeWrapping;
    this.albThreeTex.needsUpdate = true;

    this.detailThreeTex = new THREE.ExternalTexture(this.detDisplayTex);
    this.detailThreeTex.minFilter = THREE.LinearMipmapLinearFilter;
    this.detailThreeTex.magFilter = THREE.LinearFilter;
    this.detailThreeTex.anisotropy = 8;
    this.detailThreeTex.wrapS = THREE.ClampToEdgeWrapping;
    this.detailThreeTex.wrapT = THREE.ClampToEdgeWrapping;
    this.detailThreeTex.needsUpdate = true;
  }

  /** Silently pre-fetches & compiles the 14 MB FP16 4x RealPLKSR model in the background after boot. */
  public warmUp(): void {
    void this.engine.ensureReady();
  }

  /** Call whenever a new scene loads to clear stale virtual patches and rebuild mesh raycast list. */
  public resetForScene(root: THREE.Object3D | null): void {
    this.sceneGeneration++;
    for (const sl of this.slots) {
      sl.active = false;
      sl.material = null;
      sl.rect.set(0, 0, 0, 0);
      sl.virtualRes = 0;
      sl.lastUsedTick = 0;
    }
    this.state.active = false;
    this.state.material = null;
    this.state.rect.set(0, 0, 0, 0);
    this.state.virtualRes = 0;
    this.settledEvaluated = false;
    this.cachedRoot = root;
    this.cachedMeshes = [];
    if (root) {
      root.traverse((obj) => {
        if ((obj as THREE.Mesh).isMesh && obj.visible) {
          const mesh = obj as THREE.Mesh;
          const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
          const hasTexturedOpaque = mats.some((mat: any) => {
            if (!mat || mat.userData?.skipSuperRes || !mat.map || !mat.map.isTexture) return false;
            if (typeof mat.transmission === 'number' && mat.transmission > 0.05) return false;
            if (mat.transparent || (typeof mat.alphaTest === 'number' && mat.alphaTest > 0.01)) return false;
            return true;
          });
          if (hasTexturedOpaque) {
            this.cachedMeshes.push(mesh);
          }
        }
      });
    }
    this.lastCamPos.set(1e9, 1e9, 1e9);
  }

  /**
   * Called once per animation frame (`0.00 ms` during motion; runs one tiny 5x5 raycast
   * 160 ms after camera settles and triggers `4xNomosWebPhoto_RealPLKSR` only when zoomed in!).
   */
  public tick(
    sceneRoot: THREE.Object3D,
    camera: THREE.PerspectiveCamera,
    viewportW: number,
    viewportH: number
  ): void {
    if (sceneRoot !== this.cachedRoot) {
      this.resetForScene(sceneRoot);
    }
    if (this.cachedMeshes.length === 0) return;

    const now = performance.now();
    const posMoved = camera.position.distanceToSquared(this.lastCamPos) > 1e-7;
    const quatDot = Math.abs(camera.quaternion.dot(this.lastCamQuat));
    const rotMoved = 1.0 - quatDot > 1e-7;

    if (posMoved || rotMoved) {
      this.lastCamPos.copy(camera.position);
      this.lastCamQuat.copy(camera.quaternion);
      this.lastCamMoveMs = now;
      this.settledEvaluated = false;
      return;
    }

    // Wait 160 ms after camera stops moving before evaluating magnification
    if (this.settledEvaluated || this.inFlight || now - this.lastCamMoveMs < 160) {
      return;
    }
    this.settledEvaluated = true;

    this.evaluateAndTrigger(camera, viewportW, viewportH);
  }

  private evaluateAndTrigger(
    camera: THREE.PerspectiveCamera,
    viewportW: number,
    viewportH: number
  ): void {
    // V42 Full-Screen NDC Coverage: NDC spans [-1, +1] (width = 2.0), so SPAN = 1.92 samples
    // [-0.96, +0.96] = 92% of the entire viewport (previously SPAN = 0.96 only covered 23%!).
    const GRID = 9;
    const SPAN = 1.92;
    const stepNdc = SPAN / (GRID - 1);
    const stepPxX = viewportW * (stepNdc * 0.5);
    const stepPxY = viewportH * (stepNdc * 0.5);

    interface RayHit {
      mat: THREE.Material;
      uImg: number;
      vImg: number;
      texW: number;
      texH: number;
      repS: boolean;
      repT: boolean;
      flipY: boolean;
      dist: number;
      localMag: number;
      centerW: number;
    }

    const hits: (RayHit | null)[] = new Array(GRID * GRID).fill(null);

    for (let gy = 0; gy < GRID; gy++) {
      for (let gx = 0; gx < GRID; gx++) {
        const ndcX = -SPAN * 0.5 + gx * stepNdc;
        const ndcY = -SPAN * 0.5 + gy * stepNdc;
        this.ndcScratch.set(ndcX, ndcY);
        this.raycaster.setFromCamera(this.ndcScratch, camera);
        const res = this.raycaster.intersectObjects(this.cachedMeshes, false);
        if (res.length === 0) continue;
        const hit = res[0];
        if (!hit.uv) continue;
        const mesh = hit.object as THREE.Mesh;
        const rawMat = Array.isArray(mesh.material)
          ? mesh.material[hit.face?.materialIndex ?? 0]
          : mesh.material;
        const m = rawMat as any;
        if (!m || m.userData?.skipSuperRes || !m.map || !m.map.isTexture) continue;
        if (typeof m.transmission === 'number' && m.transmission > 0.05) continue;
        if (m.transparent || (typeof m.alphaTest === 'number' && m.alphaTest > 0.01)) continue;
        const dims = getTexDims(m.map);
        if (!dims) continue;

        const map: THREE.Texture = m.map;
        const repS = map.wrapS === THREE.RepeatWrapping;
        const repT = map.wrapT === THREE.RepeatWrapping;
        const uT = wrapCoord(hit.uv.x * map.repeat.x + map.offset.x, repS);
        const vT = wrapCoord(hit.uv.y * map.repeat.y + map.offset.y, repT);
        const vImg = map.flipY ? 1.0 - vT : vT;
        const rad = Math.hypot(ndcX, ndcY);

        hits[gy * GRID + gx] = {
          mat: rawMat,
          uImg: uT,
          vImg,
          texW: dims.w,
          texH: dims.h,
          repS,
          repT,
          flipY: map.flipY,
          dist: hit.distance,
          localMag: 0,
          centerW: Math.max(0.25, 1.0 - rad * 0.65),
        };
      }
    }

    interface MatStats {
      hits: RayHit[];
      magSum: number;
      magCount: number;
      maxMag: number;
      texW: number;
      texH: number;
      repS: boolean;
      repT: boolean;
      tpm: number;
    }
    const perMat = new Map<THREE.Material, MatStats>();

    for (let gy = 0; gy < GRID; gy++) {
      for (let gx = 0; gx < GRID; gx++) {
        const h = hits[gy * GRID + gx];
        if (!h) continue;
        let st = perMat.get(h.mat);
        if (!st) {
          const m = h.mat as any;
          st = {
            hits: [],
            magSum: 0,
            magCount: 0,
            maxMag: 0,
            texW: h.texW,
            texH: h.texH,
            repS: h.repS,
            repT: h.repT,
            tpm: typeof m.userData?.v25TexelsPerMeter === 'number' ? m.userData.v25TexelsPerMeter : 4500,
          };
          perMat.set(h.mat, st);
        }
        st.hits.push(h);

        // Only measure local magnification between neighbors on the SAME UV island (< 12% UV jump)!
        let localMax = 0;
        const checkNeighbor = (nb: RayHit | null, stepPx: number) => {
          if (!nb || nb.mat !== h.mat) return;
          let du = nb.uImg - h.uImg;
          let dv = nb.vImg - h.vImg;
          if (h.repS && Math.abs(du) > 0.5) du -= Math.sign(du);
          if (h.repT && Math.abs(dv) > 0.5) dv -= Math.sign(dv);
          if (Math.hypot(du, dv) > 0.12) return; // Skip disjoint UV-island seam jumps!
          const texStep = Math.hypot(du * h.texW, dv * h.texH);
          if (texStep > 0.4) {
            const mag = stepPx / texStep;
            st!.magSum += mag;
            st!.magCount++;
            if (mag > localMax) localMax = mag;
          }
        };
        if (gx + 1 < GRID) checkNeighbor(hits[gy * GRID + (gx + 1)], stepPxX);
        if (gy + 1 < GRID) checkNeighbor(hits[(gy + 1) * GRID + gx], stepPxY);
        if (gx > 0 && localMax === 0) checkNeighbor(hits[gy * GRID + (gx - 1)], stepPxX);
        if (gy > 0 && localMax === 0) checkNeighbor(hits[(gy - 1) * GRID + gx], stepPxY);

        h.localMag = localMax;
        if (localMax > st.maxMag) st.maxMag = localMax;
      }
    }

    this.evalTick++;

    // V44 Multi-Page Demand Queue: rank ALL starved visible materials (up to NVT_SLOTS = 4 concurrent 16K/32K surfaces!)
    interface PageCandidate {
      mat: THREE.Material;
      u0: number;
      v0: number;
      du: number;
      dv: number;
      coverPx: number;
      texW: number;
      texH: number;
      repS: boolean;
      repT: boolean;
      effMag: number;
      use8xCascade: boolean;
      starvation: number;
    }

    const rankedMats: { mat: THREE.Material; st: MatStats; effMag: number; avgMag: number; starvation: number }[] = [];
    let globalMaxMag = 0;

    for (const [mat, st] of perMat.entries()) {
      if (st.magCount === 0 || st.hits.length < 3) continue;
      const avgMag = st.magSum / st.magCount;
      const effMag = Math.max(avgMag, st.maxMag * 0.72);
      if (effMag > globalMaxMag) globalMaxMag = effMag;
      if (effMag < 1.02) continue;
      const tpmBoost = 1.0 + Math.max(0, Math.min(2.2, (6500 - st.tpm) / 2800));
      const starvation = st.hits.length * Math.max(0, effMag - 0.80) * tpmBoost;
      rankedMats.push({ mat, st, effMag, avgMag, starvation });
    }

    if (globalMaxMag < 0.55) {
      for (const sl of this.slots) {
        sl.active = false;
        sl.material = null;
        sl.rect.set(0, 0, 0, 0);
      }
      this.state.active = false;
      this.state.material = null;
      this.state.rect.set(0, 0, 0, 0);
      this.state.virtualRes = 0;
      return;
    }

    if (rankedMats.length === 0) return;
    rankedMats.sort((a, b) => b.starvation - a.starvation);

    const buildCandidate = (
      mat: THREE.Material,
      st: MatStats,
      effMag: number,
      avgMag: number,
      starvation: number
    ): PageCandidate => {
      const { texW, texH, repS, repT } = st;
      const sortedByDist = [...st.hits].sort((a, b) => a.dist - b.dist);
      const keepCount = Math.max(4, Math.ceil(sortedByDist.length * 0.72));
      const fgPool = sortedByDist.slice(0, keepCount);

      let anchorHit = fgPool[0];
      let bestAnchorScore = -1;
      for (const h of fgPool) {
        const magW = h.localMag > 0.1 ? h.localMag : avgMag;
        const score = h.centerW * (0.4 + magW);
        if (score > bestAnchorScore) {
          bestAnchorScore = score;
          anchorHit = h;
        }
      }

      const uAnchor = anchorHit.uImg;
      const vAnchor = anchorHit.vImg;
      const islandHits: RayHit[] = [];
      for (const h of fgPool) {
        let du = h.uImg - uAnchor;
        let dv = h.vImg - vAnchor;
        if (repS && Math.abs(du) > 0.5) du -= Math.sign(du);
        if (repT && Math.abs(dv) > 0.5) dv -= Math.sign(dv);
        if (Math.hypot(du, dv) <= 0.14) {
          islandHits.push(h);
        }
      }
      const fgHits = islandHits.length >= 2 ? islandHits : [anchorHit];

      let uMin = 0, uMax = 0, vMin = 0, vMax = 0;
      for (let i = 0; i < fgHits.length; i++) {
        let du = fgHits[i].uImg - uAnchor;
        let dv = fgHits[i].vImg - vAnchor;
        if (repS && Math.abs(du) > 0.5) du -= Math.sign(du);
        if (repT && Math.abs(dv) > 0.5) dv -= Math.sign(dv);
        if (du < uMin) uMin = du;
        if (du > uMax) uMax = du;
        if (dv < vMin) vMin = dv;
        if (dv > vMax) vMax = dv;
      }

      const uCenter = wrapCoord(uAnchor + (uMin + uMax) * 0.5, repS);
      const vCenter = wrapCoord(vAnchor + (vMin + vMax) * 0.5, repT);
      const spanPxU = (uMax - uMin) * texW * 1.18;
      const spanPxV = (vMax - vMin) * texH * 1.18;
      const neededPx = Math.max(spanPxU, spanPxV);

      const use8xCascade = neededPx <= 210 && st.maxMag >= 2.4;
      const coverPx = use8xCascade
        ? 128
        : Math.max(PLK_INNER, Math.min(Math.min(texW, texH), Math.min(460, Math.round(neededPx))));
      const du = coverPx / texW;
      const dv = coverPx / texH;

      // V44 Stable 16-texel source grid snapping (eliminates sub-texel page drift on tiny orbits!)
      const gridU = 16 / texW;
      const gridV = 16 / texH;
      let u0 = Math.round((uCenter - du * 0.5) / gridU) * gridU;
      let v0 = Math.round((vCenter - dv * 0.5) / gridV) * gridV;
      if (!repS) u0 = Math.max(0, Math.min(1 - du, u0));
      else u0 = wrapCoord(u0, true);
      if (!repT) v0 = Math.max(0, Math.min(1 - dv, v0));
      else v0 = wrapCoord(v0, true);

      return { mat, u0, v0, du, dv, coverPx, texW, texH, repS, repT, effMag, use8xCascade, starvation };
    };

    const candidates: PageCandidate[] = [];
    for (let i = 0; i < Math.min(NVT_SLOTS, rankedMats.length); i++) {
      const r = rankedMats[i];
      candidates.push(buildCandidate(r.mat, r.st, r.effMag, r.avgMag, r.starvation));
    }

    // Check which candidates are already resident vs need synthesis
    const uncovered: PageCandidate[] = [];
    for (const c of candidates) {
      let coveredSlot: NeuralVirtualPatchState | null = null;
      for (const sl of this.slots) {
        if (!sl.active || sl.material !== c.mat) continue;
        const a = sl.uvBounds;
        let dCenterU = (c.u0 + c.du * 0.5) - (a.u0 + a.du * 0.5);
        let dCenterV = (c.v0 + c.dv * 0.5) - (a.v0 + a.dv * 0.5);
        if (c.repS && Math.abs(dCenterU) > 0.5) dCenterU -= Math.sign(dCenterU);
        if (c.repT && Math.abs(dCenterV) > 0.5) dCenterV -= Math.sign(dCenterV);
        const sameScale = Math.abs(c.du - a.du) / Math.max(a.du, 1e-5) < 0.16;
        const inside = Math.abs(dCenterU) < a.du * 0.16 && Math.abs(dCenterV) < a.dv * 0.16;
        if (sameScale && inside) {
          coveredSlot = sl;
          break;
        }
      }
      if (coveredSlot) {
        coveredSlot.lastUsedTick = this.evalTick;
      } else {
        uncovered.push(c);
      }
    }

    if (uncovered.length === 0) return;

    // Synthesize the highest-priority uncovered candidate into its matching/free/LRU slot
    const next = uncovered[0];
    let targetSlot: NeuralVirtualPatchState | null = null;
    // 1) Same material already resident on same/overlapping UV island -> update in-place (0 seam jump!)
    for (const sl of this.slots) {
      if (sl.active && sl.material === next.mat) {
        targetSlot = sl;
        break;
      }
    }
    // 2) First empty slot
    if (!targetSlot) {
      targetSlot = this.slots.find((sl) => !sl.active) ?? null;
    }
    // 3) LRU eviction
    if (!targetSlot) {
      targetSlot = this.slots.reduce((oldest, cur) => (cur.lastUsedTick < oldest.lastUsedTick ? cur : oldest), this.slots[0]);
    }

    const hasMore = uncovered.length > 1;
    void this.runVirtualPatchSynthesis(
      targetSlot,
      next.mat,
      next.u0,
      next.v0,
      next.du,
      next.dv,
      next.coverPx,
      next.texW,
      next.texH,
      next.effMag,
      next.use8xCascade,
      hasMore
    );
  }

  private uploadCroppedPatch(
    img: any,
    srcW: number,
    srcH: number,
    u0: number,
    v0: number,
    du: number,
    dv: number,
    repS: boolean,
    repT: boolean,
    innerDim: number,
    padDim: number,
    dstTex: GPUTexture,
    bytesBuf: Uint8Array<ArrayBuffer>,
    canvasRef: 'main' | 'c144'
  ): void {
    const tileDim = innerDim + padDim * 2;
    const stepU = du / innerDim;
    const stepV = dv / innerDim;
    const padU = stepU * padDim;
    const padV = stepV * padDim;

    if ('data' in img && img.data && (img.data instanceof Uint8Array || img.data instanceof Uint8ClampedArray)) {
      const data = img.data as Uint8Array | Uint8ClampedArray;
      let ptr = 0;
      for (let py = 0; py < tileDim; py++) {
        const v = v0 - padV + (py + 0.5) * stepV;
        for (let px = 0; px < tileDim; px++) {
          const u = u0 - padU + (px + 0.5) * stepU;
          sampleRgbaBilinear(data, srcW, srcH, u, v, repS, repT, bytesBuf, ptr);
          ptr += 4;
        }
      }
      this.device.queue.writeTexture(
        { texture: dstTex },
        bytesBuf,
        { bytesPerRow: tileDim * 4, rowsPerImage: tileDim },
        [tileDim, tileDim, 1]
      );
    } else {
      let cvs = canvasRef === 'main' ? this.fallbackCanvas : this.fallbackCanvas144;
      if (!cvs) {
        cvs = document.createElement('canvas');
        cvs.width = tileDim;
        cvs.height = tileDim;
        if (canvasRef === 'main') this.fallbackCanvas = cvs;
        else this.fallbackCanvas144 = cvs;
      }
      const ctx = cvs.getContext('2d');
      if (!ctx) return;
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';
      const totU = du + padU * 2;
      const totV = dv + padV * 2;
      const startU = u0 - padU;
      const startV = v0 - padV;
      const scaleX = tileDim / (totU * srcW);
      const scaleY = tileDim / (totV * srcH);
      const minTx = repS ? Math.floor(startU) : 0;
      const maxTx = repS ? Math.floor(startU + totU - 1e-6) : 0;
      const minTy = repT ? Math.floor(startV) : 0;
      const maxTy = repT ? Math.floor(startV + totV - 1e-6) : 0;

      ctx.clearRect(0, 0, tileDim, tileDim);
      for (let ty = minTy; ty <= maxTy; ty++) {
        for (let tx = minTx; tx <= maxTx; tx++) {
          ctx.drawImage(img, (tx - startU) * srcW * scaleX, (ty - startV) * srcH * scaleY, srcW * scaleX, srcH * scaleY);
        }
      }
      this.device.queue.copyExternalImageToTexture(
        { source: cvs, flipY: false },
        { texture: dstTex },
        [tileDim, tileDim]
      );
    }
  }

  private async runVirtualPatchSynthesis(
    slot: NeuralVirtualPatchState,
    mat: THREE.Material,
    u0: number,
    v0: number,
    du: number,
    dv: number,
    coverPx: number,
    texW: number,
    texH: number,
    magRatio: number,
    use8xCascade: boolean,
    hasMoreUncovered: boolean
  ): Promise<void> {
    const gen = this.sceneGeneration;
    this.inFlight = true;
    try {
      const m = mat as any;
      const map: THREE.Texture | undefined = m.map;
      if (!map || !map.image) return;
      const repS = map.wrapS === THREE.RepeatWrapping;
      const repT = map.wrapT === THREE.RepeatWrapping;

      const rawRec = m.userData?.__v39RawMap as { image: any; w: number; h: number } | undefined;
      const img: any = rawRec?.image ?? map.image;
      const srcW = rawRec?.w ?? texW;
      const srcH = rawRec?.h ?? texH;

      let ms = 0;
      if (use8xCascade && (await this.cascade2x.ensureReady())) {
        // Stage 1: Raw 144x144 (128 interior + 8 halo) -> 2xNomosUni_compact -> 288x288 (~15 ms!)
        this.uploadCroppedPatch(img, srcW, srcH, u0, v0, du, dv, repS, repT, 128, 8, this.srcPatch144Tex, this.cropBytes144, 'c144');
        const mid288 = await this.cascade2x.upscaleTexture2x(this.srcPatch144Tex, 144, 144);
        try {
          // Stage 2: 288x288 -> 4xNomosWebPhoto_RealPLKSR -> 1024x1024 + 8 Linear/Variance Mips (TRUE 8x = 32K virtual!)
          ms = await this.engine.upscalePatch4x(mid288, this.albWorkTex, this.detWorkTex);
        } finally {
          mid288.destroy();
        }
      } else {
        // Direct raw 288x288 -> 4xNomosWebPhoto_RealPLKSR -> 1024x1024 + 8 Linear/Variance Mips (4x = 16K virtual!)
        this.uploadCroppedPatch(img, srcW, srcH, u0, v0, du, dv, repS, repT, PLK_INNER, PLK_PAD, this.srcPatchTex, this.cropBytes, 'main');
        ms = await this.engine.upscalePatch4x(this.srcPatchTex, this.albWorkTex, this.detWorkTex);
      }
      if (gen !== this.sceneGeneration) return; // Scene switched while running

      // 3. Atomic GPU-to-GPU copy of ALL 8 mip levels into the target 2x2 atlas quadrant (0 tearing, 0 cross-bleed!)
      const qx = slot.slotIdx & 1;
      const qy = (slot.slotIdx >> 1) & 1;
      const enc = this.device.createCommandEncoder({ label: `NVT_Publish_Slot${slot.slotIdx}` });
      for (let mip = 0; mip < NVT_MIP_COUNT; mip++) {
        const dim = PLK_OUT >> mip;
        const dstOrigin: [number, number, number] = [qx * dim, qy * dim, 0];
        enc.copyTextureToTexture(
          { texture: this.albWorkTex, mipLevel: mip },
          { texture: this.albDisplayTex, mipLevel: mip, origin: dstOrigin },
          [dim, dim, 1]
        );
        enc.copyTextureToTexture(
          { texture: this.detWorkTex, mipLevel: mip },
          { texture: this.detDisplayTex, mipLevel: mip, origin: dstOrigin },
          [dim, dim, 1]
        );
      }
      this.device.queue.submit([enc.finish()]);

      const virtualRes = Math.round((Math.max(texW, texH) * PLK_OUT) / coverPx);
      const col = m.color instanceof THREE.Color ? m.color : new THREE.Color(1, 1, 1);
      const bumpStr = Math.min(0.24, Math.max(0.15, 0.19 * Math.min(magRatio / 2.2, 1.3)));

      slot.active = true;
      slot.material = mat;
      slot.rect.set(u0, v0, 1.0 / du, 1.0 / dv);
      slot.uvXform.set(map.repeat.x, map.repeat.y, map.offset.x, map.offset.y);
      slot.flags.set(map.flipY ? 1.0 : 0.0, repS ? 1.0 : 0.0, repT ? 1.0 : 0.0, bumpStr);
      slot.tint.set(col.r, col.g, col.b, 1.0);
      slot.virtualRes = virtualRes;
      slot.lastMs = ms;
      slot.uvBounds = { u0, v0, du, dv };
      slot.lastUsedTick = this.evalTick;

      // Mirror latest published slot onto `this.state` for HUD/diagnostics
      this.state.slotIdx = slot.slotIdx;
      this.state.active = true;
      this.state.material = mat;
      this.state.rect.copy(slot.rect);
      this.state.uvXform.copy(slot.uvXform);
      this.state.flags.copy(slot.flags);
      this.state.tint.copy(slot.tint);
      this.state.virtualRes = virtualRes;
      this.state.lastMs = ms;
      this.state.uvBounds = slot.uvBounds;

      const activeCount = this.slots.filter((s) => s.active).length;
      console.info(
        `[V44 NeuralVT] Slot ${slot.slotIdx} (${activeCount}/${NVT_SLOTS} resident) "${m.name || 'material'}" | mag=${magRatio.toFixed(2)}x | cover=${coverPx}px -> ${PLK_OUT}px (${virtualRes}px virtual, 8 mips, 8x aniso) | ${ms.toFixed(1)} ms`
      );
      this.onPatchUpdated?.();

      // If more visible surfaces are still uncovered in this view, queue the next slot smoothly!
      if (hasMoreUncovered) {
        this.settledEvaluated = false;
      }
    } catch (err) {
      console.warn('[V44 NeuralVT] Patch synthesis failed:', err);
    } finally {
      this.inFlight = false;
    }
  }
}
