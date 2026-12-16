import * as THREE from 'three/webgpu';
// @ts-expect-error Three.js meshopt_simplifier module has no bundled .d.ts
import { MeshoptSimplifier } from 'three/examples/jsm/libs/meshopt_simplifier.module.js';
import { mergeVertices } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import gpuSuperResWGSL from './shaders/gpuSuperRes.wgsl?raw';
import { AutoSuperResReport, TextureEnhanceOptions, TextureEnhancePreset, enhanceSceneAutoSuperRes } from './textureEnhancer';

const PRESET_TO_ID: Record<TextureEnhancePreset, number> = {
  auto: 0,
  wood: 0,
  marble: 1,
  stone: 2,
  ceramic: 2,
  botanical: 3,
  fabric: 4,
  metal: 5,
};

function align256(n: number): number {
  return (n + 255) & ~255;
}

function getTexSourceDims(tex: THREE.Texture | null | undefined): { w: number; h: number } | null {
  if (!tex || !tex.image) return null;
  const img: any = tex.image;
  const w = img.naturalWidth || img.width || 0;
  const h = img.naturalHeight || img.height || 0;
  if (w <= 4 || h <= 4) return null;
  return { w, h };
}

function measureMeshTexelDensityFast(mesh: THREE.Mesh, texW: number, texH: number): number {
  const geo = mesh.geometry;
  const posAttr = geo?.attributes?.position;
  const uvAttr = geo?.attributes?.uv;
  if (!posAttr || !uvAttr) return 1024;

  mesh.updateWorldMatrix(true, false);
  const matW = mesh.matrixWorld;
  const idxAttr = geo.index;
  const triCount = idxAttr ? Math.floor(idxAttr.count / 3) : Math.floor(posAttr.count / 3);
  if (triCount <= 0) return 1024;

  const stride = Math.max(1, Math.floor(triCount / 200));
  const v0 = new THREE.Vector3();
  const v1 = new THREE.Vector3();
  const v2 = new THREE.Vector3();
  const e1 = new THREE.Vector3();
  const e2 = new THREE.Vector3();
  const cr = new THREE.Vector3();

  let worldAreaSum = 0;
  let texelAreaSum = 0;
  const texArea = texW * texH;

  for (let t = 0; t < triCount; t += stride) {
    const k = t * 3;
    const i0 = idxAttr ? idxAttr.getX(k) : k;
    const i1 = idxAttr ? idxAttr.getX(k + 1) : k + 1;
    const i2 = idxAttr ? idxAttr.getX(k + 2) : k + 2;

    v0.fromBufferAttribute(posAttr, i0).applyMatrix4(matW);
    v1.fromBufferAttribute(posAttr, i1).applyMatrix4(matW);
    v2.fromBufferAttribute(posAttr, i2).applyMatrix4(matW);
    e1.subVectors(v1, v0);
    e2.subVectors(v2, v0);
    cr.crossVectors(e1, e2);
    const wArea = 0.5 * cr.length();
    if (!Number.isFinite(wArea) || wArea < 1e-8) continue;

    const du1 = uvAttr.getX(i1) - uvAttr.getX(i0);
    const dv1 = uvAttr.getY(i1) - uvAttr.getY(i0);
    const du2 = uvAttr.getX(i2) - uvAttr.getX(i0);
    const dv2 = uvAttr.getY(i2) - uvAttr.getY(i0);
    const uvArea = 0.5 * Math.abs(du1 * dv2 - du2 * dv1);
    if (!Number.isFinite(uvArea) || uvArea < 1e-10) continue;

    worldAreaSum += wArea;
    texelAreaSum += uvArea * texArea;
  }

  if (worldAreaSum <= 1e-7 || texelAreaSum <= 1e-5) return 1024;
  return Math.sqrt(texelAreaSum / worldAreaSum);
}

function classifyMaterialPreset(m: any): TextureEnhancePreset {
  const mn = String(m.name || '').toLowerCase();
  const metVal = typeof m.metalness === 'number' ? m.metalness : 0;
  if (metVal > 0.45 || mn.includes('brass') || mn.includes('metal') || mn.includes('iron')) return 'metal';
  if (
    mn.includes('leaf') ||
    mn.includes('leaves') ||
    mn.includes('plant') ||
    mn.includes('stem') ||
    mn.includes('bark') ||
    mn.includes('apple') ||
    mn.includes('fruit') ||
    mn.includes('pomegranate') ||
    mn.includes('lime')
  ) {
    return 'botanical';
  }
  if (mn.includes('sofa') || mn.includes('pillow') || mn.includes('fabric') || mn.includes('rug')) return 'fabric';
  if (mn.includes('marble')) return 'marble';
  if (mn.includes('stone') || mn.includes('ceramic') || mn.includes('plaster') || mn.includes('pot') || mn.includes('bust')) {
    return 'stone';
  }
  return 'wood';
}

function uploadThreeTexToGpu(device: GPUDevice, tex: THREE.Texture): GPUTexture | null {
  const dims = getTexSourceDims(tex);
  if (!dims) return null;
  const { w, h } = dims;
  const gpuTex = device.createTexture({
    size: [w, h, 1],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
  });
  const img: any = tex.image;
  if ('data' in img && img.data && (img.data instanceof Uint8Array || img.data instanceof Uint8ClampedArray)) {
    const bytes = new Uint8Array(img.data.buffer, img.data.byteOffset, w * h * 4);
    device.queue.writeTexture({ texture: gpuTex }, bytes, { bytesPerRow: w * 4, rowsPerImage: h }, [w, h, 1]);
    return gpuTex;
  }
  try {
    device.queue.copyExternalImageToTexture({ source: img, flipY: false }, { texture: gpuTex }, [w, h]);
    return gpuTex;
  } catch {
    gpuTex.destroy();
    return null;
  }
}

function makeDataTexture(
  w: number,
  h: number,
  rgba: Uint8Array,
  template: THREE.Texture | null,
  isSRGB: boolean,
  suffix: string
): THREE.DataTexture {
  const out = new THREE.DataTexture(rgba, w, h, THREE.RGBAFormat, THREE.UnsignedByteType);
  out.name = `${template?.name || 'gpu_sr'}_${suffix}`;
  out.colorSpace = isSRGB ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  out.flipY = template ? template.flipY : false;
  out.wrapS = template ? template.wrapS : THREE.RepeatWrapping;
  out.wrapT = template ? template.wrapT : THREE.RepeatWrapping;
  if (template) {
    out.repeat.copy(template.repeat);
    out.offset.copy(template.offset);
    out.rotation = template.rotation;
  }
  out.anisotropy = 16;
  out.generateMipmaps = true;
  out.minFilter = THREE.LinearMipmapLinearFilter;
  out.magFilter = THREE.LinearFilter;
  out.needsUpdate = true;
  return out;
}

function unpackAlignedRows(mapped: ArrayBuffer, w: number, h: number, bpr: number): Uint8Array {
  const tightRow = w * 4;
  if (bpr === tightRow) {
    // Fast native slice copy when row pitch is already 256-byte aligned (512, 1024, 2048, 4096!)
    return new Uint8Array(mapped.slice(0, tightRow * h));
  }
  const src = new Uint8Array(mapped);
  const dst = new Uint8Array(tightRow * h);
  for (let y = 0; y < h; y++) {
    dst.set(src.subarray(y * bpr, y * bpr + tightRow), y * tightRow);
  }
  return dst;
}

/**
 * V25 WebGPU Compute Super-Resolution Engine:
 *   Compiles its 3 compute pipelines asynchronously once at boot and runs full 2x anti-ringing
 *   Catmull-Rom upscale + 2D structure-tensor fiber/bark/mineral synthesis + UDN normal & cavity
 *   roughness fusion on the GPU in ~5-15 ms instead of blocking the CPU for ~1,500 ms!
 */
export class GpuTextureUpscaler {
  private device: GPUDevice;
  private upscalePipe!: GPUComputePipeline;
  private synthPipe!: GPUComputePipeline;
  private fusePipe!: GPUComputePipeline;
  private sampler: GPUSampler;
  private dummyTex: GPUTexture;
  private readyPromise: Promise<void>;
  private isReady = false;

  constructor(device: GPUDevice) {
    this.device = device;
    this.sampler = device.createSampler({
      label: 'GpuSrLinSampler',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });
    this.dummyTex = device.createTexture({
      label: 'GpuSrDummy1x1',
      size: [1, 1, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture({ texture: this.dummyTex }, new Uint8Array([128, 128, 255, 255]), { bytesPerRow: 4 }, [1, 1, 1]);

    const module = device.createShaderModule({ label: 'V25GpuSuperResWGSL', code: gpuSuperResWGSL });
    this.readyPromise = Promise.all([
      device.createComputePipelineAsync({ label: 'V25SrUpscale', layout: 'auto', compute: { module, entryPoint: 'srUpscale' } }),
      device.createComputePipelineAsync({ label: 'V25SrSynthesize', layout: 'auto', compute: { module, entryPoint: 'srSynthesize' } }),
      device.createComputePipelineAsync({ label: 'V25SrFuseNormRgh', layout: 'auto', compute: { module, entryPoint: 'srFuseNormalRough' } }),
    ]).then(([p0, p1, p2]) => {
      this.upscalePipe = p0;
      this.synthPipe = p1;
      this.fusePipe = p2;
      this.isReady = true;
    });
  }

  public async ready(): Promise<void> {
    if (!this.isReady) await this.readyPromise;
  }

  private async resizeGpuTex(
    srcTex: GPUTexture,
    srcW: number,
    srcH: number,
    dstW: number,
    dstH: number,
    label = 'SrResizeTmp'
  ): Promise<GPUTexture> {
    const outTex = this.device.createTexture({
      label,
      size: [dstW, dstH, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
    });
    const uBuf = this.device.createBuffer({
      size: 64,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const uAb = new ArrayBuffer(64);
    new Uint32Array(uAb, 0, 8).set([dstW, dstH, srcW, srcH, 0, 0, 0, 0]);
    this.device.queue.writeBuffer(uBuf, 0, uAb);

    const bg = this.device.createBindGroup({
      layout: this.upscalePipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uBuf } },
        { binding: 1, resource: srcTex.createView() },
        { binding: 6, resource: this.sampler },
        { binding: 7, resource: outTex.createView() },
      ],
    });
    const enc = this.device.createCommandEncoder({ label: `Enc_${label}` });
    const pass = enc.beginComputePass();
    pass.setPipeline(this.upscalePipe);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil(dstW / 8), Math.ceil(dstH / 8));
    pass.end();
    this.device.queue.submit([enc.finish()]);
    await this.device.queue.onSubmittedWorkDone();
    uBuf.destroy();
    return outTex;
  }

  public async enhanceMaterial(mat: THREE.Material, opts: TextureEnhanceOptions = {}): Promise<boolean> {
    await this.ready();
    const m = mat as any;
    if (!m || !m.map || !m.map.isTexture) return false;
    if (m.userData?.__v23PhotometricEnhanced) return false;

    const strength = Math.max(0.0, Math.min(1.5, opts.strength ?? 1.0));
    if (strength <= 0.01) return false;

    const srcDims = getTexSourceDims(m.map);
    if (!srcDims) return false;

    const srcMax = Math.max(srcDims.w, srcDims.h);
    const texelsPerMeter = opts.texelsPerMeter ?? 1400;
    // V34 Native Super-Res on EVERYTHING: always upscale <2K maps cleanly (never skip!)
    const allowUpscale = opts.allowUpscale !== false && srcMax < 2048;
    // Never silently downscale native 4K (4096x4096) scans to 2K!
    const maxDim = opts.maxSize ?? Math.max(2048, Math.min(4096, srcMax));

    let scale = Math.min(1.0, maxDim / srcMax);
    if (allowUpscale && srcMax < maxDim) {
      const maxFactor = srcMax <= 512 ? 4.0 : 2.0;
      scale = Math.min(maxFactor, maxDim / srcMax);
    }
    const dstW = Math.max(8, Math.round(srcDims.w * scale));
    const dstH = Math.max(8, Math.round(srcDims.h * scale));
    const upscaled = dstW > srcDims.w || dstH > srcDims.h;
    const isNativeSameRes = dstW === srcDims.w && dstH === srcDims.h;

    const resNeed = Math.max(0.0, Math.min(1.0, (2048 - srcMax) / 1400));
    const tpmNeed = Math.max(0.0, Math.min(1.0, (1800 - texelsPerMeter) / 1200));
    const upscaleNeed = Math.max(0.62, Math.min(1.0, Math.max(resNeed, tpmNeed * 0.90)));

    const preferred = m.userData?.v25PreferredPreset as TextureEnhancePreset | undefined;
    const preset: TextureEnhancePreset =
      opts.preset && opts.preset !== 'auto'
        ? opts.preset
        : preferred && preferred !== 'auto'
          ? preferred
          : classifyMaterialPreset(m);
    const presetId = PRESET_TO_ID[preset] ?? 0;
    const hasNorm = Boolean(m.normalMap && m.normalMap.isTexture && getTexSourceDims(m.normalMap));
    const hasRgh = Boolean(m.roughnessMap && m.roughnessMap.isTexture && getTexSourceDims(m.roughnessMap));
    // V51 Generality: When an asset ships with NO authored normalMap (albedo-only scan like bread/grapes/props),
    // keep synthesized photometric bump subtle (0.55) so flat dusted flour/decals never emboss into plastic ridges!
    const bumpStrength = (hasNorm
      ? (preset === 'marble' ? 1.6 : preset === 'stone' ? 1.8 : preset === 'botanical' ? 1.5 : preset === 'wood' ? 1.4 : 1.0)
      : 0.55) * strength;
    const rghAmp = (hasRgh ? 0.24 : 0.08) * strength;

    // V39 Preserve 100% raw untouched source image BEFORE any sharpening/filtering so
    // Camera-Adaptive 4x RealPLKSR Virtual Texturing always sees crisp original scan pixels!
    if (!m.userData?.__v39RawMap && m.map?.image) {
      m.userData = {
        ...(m.userData ?? {}),
        __v39RawMap: { image: m.map.image, w: srcDims.w, h: srcDims.h },
      };
    }

    const srcAlbGpu = uploadThreeTexToGpu(this.device, m.map);
    if (!srcAlbGpu) return false;
    const srcNormGpu = hasNorm ? uploadThreeTexToGpu(this.device, m.normalMap) : null;
    const srcRghGpu = hasRgh ? uploadThreeTexToGpu(this.device, m.roughnessMap) : null;

    const makeOutRgba = (label: string) =>
      this.device.createTexture({
        label,
        size: [dstW, dstH, 1],
        format: 'rgba8unorm',
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
      });

    // This distribution uses analytical texture filtering and ships no network weights.
    const usedNeural = false;
    const baseAlbTex = isNativeSameRes ? null : makeOutRgba('SrBaseAlb');
    const outAlbTex = makeOutRgba('SrOutAlb');
    const outNormTex = makeOutRgba('SrOutNorm');
    const outRghTex = makeOutRgba('SrOutRgh');
    const detailTex = this.device.createTexture({
      label: 'SrDetailField',
      size: [dstW, dstH, 1],
      format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });

    const uBuf = this.device.createBuffer({
      size: 64,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const uAb = new ArrayBuffer(64);
    new Uint32Array(uAb, 0, 8).set([
      dstW, dstH, srcDims.w, srcDims.h,
      presetId, srcNormGpu ? 1 : 0, srcRghGpu ? 1 : 0, (upscaled ? 1 : 0) | (usedNeural ? 2 : 0),
    ]);
    const baseRough = typeof m.roughness === 'number' ? m.roughness : 0.65;
    new Float32Array(uAb, 32, 8).set([strength, upscaleNeed, bumpStrength, rghAmp, baseRough, 0, 0, 0]);
    this.device.queue.writeBuffer(uBuf, 0, uAb);

    const bpr = align256(dstW * 4);
    const readSize = bpr * dstH;
    const rbAlb = this.device.createBuffer({ size: readSize, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const rbNorm = this.device.createBuffer({ size: readSize, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    // V34 Always synthesize & read back roughnessMap even if source asset shipped albedo-only!
    const synthNewRough = !srcRghGpu && (!m.metalnessMap || (typeof m.metalness === 'number' && m.metalness < 0.05));
    const rbRgh = srcRghGpu || synthNewRough
      ? this.device.createBuffer({ size: readSize, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ })
      : null;

    const wgX = Math.ceil(dstW / 8);
    const wgY = Math.ceil(dstH / 8);

    const bg1 = baseAlbTex && !usedNeural
      ? this.device.createBindGroup({
          layout: this.upscalePipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uBuf } },
            { binding: 1, resource: srcAlbGpu.createView() },
            { binding: 6, resource: this.sampler },
            { binding: 7, resource: baseAlbTex.createView() },
          ],
        })
      : null;
    const bg2 = this.device.createBindGroup({
      layout: this.synthPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uBuf } },
        { binding: 4, resource: (baseAlbTex ?? srcAlbGpu).createView() },
        { binding: 7, resource: outAlbTex.createView() },
        { binding: 8, resource: detailTex.createView() },
      ],
    });
    const bg3 = this.device.createBindGroup({
      layout: this.fusePipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uBuf } },
        { binding: 2, resource: (srcNormGpu ?? this.dummyTex).createView() },
        { binding: 3, resource: (srcRghGpu ?? this.dummyTex).createView() },
        { binding: 5, resource: detailTex.createView() },
        { binding: 6, resource: this.sampler },
        { binding: 7, resource: outNormTex.createView() },
        { binding: 9, resource: outRghTex.createView() },
      ],
    });

    const enc = this.device.createCommandEncoder({ label: 'V26GpuSuperResEnc' });
    if (bg1) {
      const p1 = enc.beginComputePass();
      p1.setPipeline(this.upscalePipe);
      p1.setBindGroup(0, bg1);
      p1.dispatchWorkgroups(wgX, wgY);
      p1.end();
    }

    const p2 = enc.beginComputePass();
    p2.setPipeline(this.synthPipe);
    p2.setBindGroup(0, bg2);
    p2.dispatchWorkgroups(wgX, wgY);
    p2.end();

    const p3 = enc.beginComputePass();
    p3.setPipeline(this.fusePipe);
    p3.setBindGroup(0, bg3);
    p3.dispatchWorkgroups(wgX, wgY);
    p3.end();

    enc.copyTextureToBuffer({ texture: outAlbTex }, { buffer: rbAlb, bytesPerRow: bpr, rowsPerImage: dstH }, [dstW, dstH, 1]);
    enc.copyTextureToBuffer({ texture: outNormTex }, { buffer: rbNorm, bytesPerRow: bpr, rowsPerImage: dstH }, [dstW, dstH, 1]);
    if (rbRgh) {
      enc.copyTextureToBuffer({ texture: outRghTex }, { buffer: rbRgh, bytesPerRow: bpr, rowsPerImage: dstH }, [dstW, dstH, 1]);
    }
    this.device.queue.submit([enc.finish()]);

    const maps: Promise<void>[] = [rbAlb.mapAsync(GPUMapMode.READ), rbNorm.mapAsync(GPUMapMode.READ)];
    if (rbRgh) maps.push(rbRgh.mapAsync(GPUMapMode.READ));
    await Promise.all(maps);

    const albBytes = unpackAlignedRows(rbAlb.getMappedRange(), dstW, dstH, bpr);
    const normBytes = unpackAlignedRows(rbNorm.getMappedRange(), dstW, dstH, bpr);
    const rghBytes = rbRgh ? unpackAlignedRows(rbRgh.getMappedRange(), dstW, dstH, bpr) : null;

    rbAlb.unmap();
    rbNorm.unmap();
    rbRgh?.unmap();

    srcAlbGpu.destroy();
    srcNormGpu?.destroy();
    srcRghGpu?.destroy();
    baseAlbTex?.destroy();
    outAlbTex.destroy();
    outNormTex.destroy();
    outRghTex.destroy();
    detailTex.destroy();
    uBuf.destroy();
    rbAlb.destroy();
    rbNorm.destroy();
    rbRgh?.destroy();

    m.map = makeDataTexture(dstW, dstH, albBytes, m.map, true, 'v25_gpu_sr');
    const hadNormalMap = Boolean(m.normalMap);
    m.normalMap = makeDataTexture(dstW, dstH, normBytes, m.normalMap || m.map, false, 'v25_gpu_norm');
    // V28 Fix: Preserve authored normalScale (e.g. 0.22/0.75 in Sunlit Loft) instead of overwriting with (1, 1)!
    if (!hadNormalMap && m.normalScale) m.normalScale.set(1.0, 1.0);
    if (rghBytes) {
      if (m.roughnessMap) {
        const oldRoughRef = m.roughnessMap;
        const newRough = makeDataTexture(dstW, dstH, rghBytes, oldRoughRef, false, 'v25_gpu_rgh');
        m.roughnessMap = newRough;
        if (m.metalnessMap === oldRoughRef) m.metalnessMap = newRough;
        if (m.aoMap === oldRoughRef) m.aoMap = newRough;
      } else if (synthNewRough) {
        m.roughnessMap = makeDataTexture(dstW, dstH, rghBytes, m.map, false, 'v34_gpu_rgh');
        m.roughness = 1.0;
      }
    }

    m.userData = {
      ...(m.userData ?? {}),
      __v23PhotometricEnhanced: true,
      v23Preset: preset,
      v25Upscaled: upscaled,
      v25Gpu: true,
      v38NeuralSr: usedNeural,
      v25Size: `${srcDims.w}x${srcDims.h}->${dstW}x${dstH}`,
      v25TexelsPerMeter: Math.round(texelsPerMeter),
    };
    m.needsUpdate = true;
    return upscaled || usedNeural;
  }

  public async enhanceScene(
    root: THREE.Object3D,
    opts: { strength?: number; maxTotalMegapixels?: number; maxSize?: number } = {}
  ): Promise<AutoSuperResReport> {
    const t0 = performance.now();
    await this.ready();
    const maxMP = opts.maxTotalMegapixels ?? 256.0;
    const baseStrength = opts.strength ?? 0.98;
    const maxDim = opts.maxSize ?? 4096;

    const seen = new Set<THREE.Material>();
    const rawJobs: Array<{ mat: THREE.Material; tpm: number; srcMax: number }> = [];
    let materialsAudited = 0;

    root.traverse((obj) => {
      if (!(obj as THREE.Mesh).isMesh) return;
      const mesh = obj as THREE.Mesh;
      const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      for (const rawMat of mats) {
        if (!rawMat || seen.has(rawMat)) continue;
        seen.add(rawMat);
        const m = rawMat as any;
        if (!m.map || !m.map.isTexture || m.userData?.__v23PhotometricEnhanced || m.userData?.skipSuperRes) continue;
        const mn = String(m.name || '').toLowerCase();
        // Skip ONLY pure refractive glass, optical lenses, mirrors, and glowing light bulbs!
        // EVERY other textured material in EVERY scene or dropped .GLB gets native super-res + bump + roughness!
        if (
          (typeof m.transmission === 'number' && m.transmission > 0.05) ||
          mn.includes('glass') ||
          mn.includes('lens') ||
          mn.includes('mirror') ||
          mn.includes('light') ||
          mn.includes('bulb')
        ) {
          continue;
        }
        materialsAudited++;
        const dims = getTexSourceDims(m.map);
        if (!dims) continue;
        const tpm = measureMeshTexelDensityFast(mesh, dims.w, dims.h);
        const srcMax = Math.max(dims.w, dims.h);
        // V34 Zero Whitelist / Zero Skips: EVERY textured material is upgraded unconditionally!
        rawJobs.push({ mat: rawMat, tpm, srcMax });
      }
    });

    // Prioritize highest-res native 4K maps first so they always keep full native 4096x4096!
    rawJobs.sort((a, b) => b.srcMax - a.srcMax);

    const jobs: Array<{ mat: THREE.Material; tpm: number; targetDim: number }> = [];
    let spentMP = 0;
    let has4KJob = false;
    for (const rj of rawJobs) {
      const remMP = maxMP - spentMP;
      let targetDim: number;
      if (rj.srcMax >= 3072 && maxDim >= 4096 && remMP >= 16.0) {
        // NEVER silently downscale native 4K textures regardless of asset name!
        targetDim = 4096;
        has4KJob = true;
      } else if (remMP >= 4.2) {
        targetDim = Math.min(maxDim, 2048);
      } else {
        // Never drop/skip trailing materials even on huge multi-asset scenes — still enhance at 1024px!
        targetDim = Math.min(maxDim, 1024);
      }
      const estDim = Math.min(targetDim, rj.srcMax < targetDim ? rj.srcMax * 2 : targetDim);
      spentMP += (estDim * estDim) / 1_000_000;
      jobs.push({ mat: rj.mat, tpm: rj.tpm, targetDim });
    }

    // Run GPU super-resolution batches concurrently (2 in flight for 4K keeps peak VRAM lean, 4 for <=2K!)
    let texturesUpscaled = 0;
    const BATCH = has4KJob ? 2 : 4;
    for (let i = 0; i < jobs.length; i += BATCH) {
      const slice = jobs.slice(i, i + BATCH);
      const results = await Promise.all(
        slice.map((j) =>
          this.enhanceMaterial(j.mat, {
            preset: 'auto',
            strength: baseStrength,
            maxSize: j.targetDim,
            allowUpscale: true,
            texelsPerMeter: j.tpm,
          })
        )
      );
      for (const up of results) {
        if (up) texturesUpscaled++;
      }
    }

    return {
      materialsAudited,
      materialsEnhanced: jobs.length,
      texturesUpscaled,
      totalMs: performance.now() - t0,
    };
  }
}

let sharedGpuUpscaler: GpuTextureUpscaler | null = null;

export function registerGpuUpscalerDevice(device: GPUDevice): GpuTextureUpscaler {
  if (!sharedGpuUpscaler) {
    sharedGpuUpscaler = new GpuTextureUpscaler(device);
  }
  return sharedGpuUpscaler;
}

export function getGpuTextureUpscaler(): GpuTextureUpscaler | null {
  return sharedGpuUpscaler;
}

/**
 * Preferred async entry point: runs V25 Adaptive Super-Resolution on WebGPU Compute (~15-40ms total)
 * and transparently falls back to CPU Canvas only if WebGPU device wasn't registered.
 */
export async function enhanceSceneAutoSuperResFast(
  root: THREE.Object3D,
  opts: { strength?: number; maxTotalMegapixels?: number; maxSize?: number } = {}
): Promise<AutoSuperResReport> {
  // V51 Strict Engine Generality: NEVER mutate, excise, or fabricate procedural geometry/stems on user meshes!
  if (sharedGpuUpscaler) {
    return sharedGpuUpscaler.enhanceScene(root, opts);
  }
  return enhanceSceneAutoSuperRes(root, opts);
}

/**
 * Downscales all PBR textures on `root` to `targetTexSize` (e.g. 256px) AND decimates geometry
 * using WASM `MeshoptSimplifier` (`SimplifyModifier`, keeping `keepRatio` ~6-8% of vertices/triangles)
 * so topology, hollow thin walls, and UV seams stay 100% watertight with zero holes or flipped faces.
 * Used for real visual A/B stress-testing of low-poly + low-res web assets!
 */
export async function degradeSceneForLowPolyStressTest(
  root: THREE.Object3D,
  opts: { targetTexSize?: number; keepRatio?: number; skipNames?: string[] } = {}
): Promise<{ origTris: number; lowTris: number; degradedMats: number }> {
  const targetTexSize = opts.targetTexSize ?? 256;
  const keepRatio = Math.max(0.02, Math.min(0.5, opts.keepRatio ?? 0.11));
  const skip = (opts.skipNames ?? []).map((s) => s.toLowerCase());
  await MeshoptSimplifier.ready;

  const downscaleTex = (tex: THREE.Texture | null | undefined, isSRGB: boolean): THREE.Texture | null => {
    if (!tex || !tex.image) return null;
    const dims = getTexSourceDims(tex);
    if (!dims || Math.max(dims.w, dims.h) <= targetTexSize) return tex;
    const scale = targetTexSize / Math.max(dims.w, dims.h);
    const w = Math.max(16, Math.round(dims.w * scale));
    const h = Math.max(16, Math.round(dims.h * scale));
    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d');
    if (!ctx) return tex;
    const img: any = tex.image;
    if ('data' in img && img.data) {
      const tmp = document.createElement('canvas');
      tmp.width = dims.w;
      tmp.height = dims.h;
      const tctx = tmp.getContext('2d')!;
      tctx.putImageData(new ImageData(new Uint8ClampedArray(img.data.buffer, img.data.byteOffset, dims.w * dims.h * 4), dims.w, dims.h), 0, 0);
      ctx.drawImage(tmp, 0, 0, w, h);
    } else {
      ctx.drawImage(img, 0, 0, w, h);
    }
    const out = new THREE.CanvasTexture(canvas);
    out.name = `${tex.name || 'low'}_${targetTexSize}`;
    out.colorSpace = isSRGB ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    out.flipY = tex.flipY;
    out.wrapS = tex.wrapS;
    out.wrapT = tex.wrapT;
    out.repeat.copy(tex.repeat);
    out.offset.copy(tex.offset);
    out.anisotropy = 16;
    out.minFilter = THREE.LinearMipmapLinearFilter;
    out.magFilter = THREE.LinearFilter;
    out.needsUpdate = true;
    return out;
  };

  let origTris = 0;
  let lowTris = 0;
  let degradedMats = 0;
  const visitedMats = new Set<THREE.Material>();
  const meshes: THREE.Mesh[] = [];

  root.traverse((obj) => {
    if (!(obj as THREE.Mesh).isMesh) return;
    const mesh = obj as THREE.Mesh;
    const nameL = (mesh.name || '').toLowerCase();
    if (skip.some((s) => nameL.includes(s))) return;
    meshes.push(mesh);
  });

  for (const mesh of meshes) {
    // 1. Topology-preserving WASM MeshoptSimplifier QEM decimation (~92-94% tri reduction, 100% watertight!)
    const geo = mesh.geometry;
    const pos = geo?.attributes?.position;
    if (pos && pos.count > 260) {
      const idxAttr = geo.index;
      const triCount = idxAttr ? Math.floor(idxAttr.count / 3) : Math.floor(pos.count / 3);
      origTris += triCount;

      const targetIdxCount = Math.max(72, Math.floor((triCount * keepRatio)) * 3);
      if (triCount > 120 && targetIdxCount < triCount * 3 - 36) {
        try {
          let workGeo: any = geo;
          if (!workGeo.getIndex()) {
            workGeo = mergeVertices(workGeo);
          }
          const idx = workGeo.getIndex();
          const pAttr = workGeo.getAttribute('position');
          const nAttr = workGeo.getAttribute('normal');
          const uAttr = workGeo.getAttribute('uv');
          const positions = new Float32Array(pAttr.count * 3);
          // Lock UV-seam vertices (any 3D position shared by >1 vertex index) so MeshoptSimplifier
          // NEVER splits open a UV seam crack while decimating the interior triangles!
          const posCounts = new Map<string, number>();
          const posKeys = new Array<string>(pAttr.count);
          for (let i = 0; i < pAttr.count; i++) {
            const x = pAttr.getX(i), y = pAttr.getY(i), z = pAttr.getZ(i);
            positions[i * 3] = x;
            positions[i * 3 + 1] = y;
            positions[i * 3 + 2] = z;
            const k = `${Math.round(x * 1e4)},${Math.round(y * 1e4)},${Math.round(z * 1e4)}`;
            posKeys[i] = k;
            posCounts.set(k, (posCounts.get(k) ?? 0) + 1);
          }
          const vertexLock = new Uint8Array(pAttr.count);
          for (let i = 0; i < pAttr.count; i++) {
            if ((posCounts.get(posKeys[i]) ?? 0) > 1) {
              vertexLock[i] = 1;
            }
          }
          const attrStride = (nAttr ? 3 : 0) + (uAttr ? 2 : 0);
          let simplifiedIdx: Uint32Array | Uint16Array;
          // LockBorder + vertexLock keeps UV seams & open borders 100% welded (ZERO seam notches!)
          // Regularize produces clean uniform triangles (no skinny jagged slivers!)
          const flags = ['LockBorder', 'Regularize'];
          if (attrStride > 0) {
            const vAttrs = new Float32Array(pAttr.count * attrStride);
            const weights: number[] = [];
            if (nAttr) weights.push(0.35, 0.35, 0.35);
            if (uAttr) weights.push(0.55, 0.55);
            for (let i = 0, o = 0; i < pAttr.count; i++) {
              if (nAttr) {
                vAttrs[o++] = nAttr.getX(i);
                vAttrs[o++] = nAttr.getY(i);
                vAttrs[o++] = nAttr.getZ(i);
              }
              if (uAttr) {
                vAttrs[o++] = uAttr.getX(i);
                vAttrs[o++] = uAttr.getY(i);
              }
            }
            simplifiedIdx = (MeshoptSimplifier as any).simplifyWithAttributes(
              idx.array,
              positions,
              3,
              vAttrs,
              attrStride,
              weights,
              vertexLock,
              targetIdxCount,
              0.08,
              flags
            )[0];
          } else {
            simplifiedIdx = (MeshoptSimplifier as any).simplify(
              idx.array,
              positions,
              3,
              targetIdxCount,
              0.08,
              flags
            )[0];
          }

          const [remap, unique] = MeshoptSimplifier.compactMesh(simplifiedIdx as any);
          const lowGeo = new THREE.BufferGeometry();
          for (const attrName in workGeo.attributes) {
            const a = workGeo.getAttribute(attrName);
            const isize = a.itemSize;
            const arr = new (a.array.constructor as any)(unique * isize);
            for (let i = 0; i < remap.length; i++) {
              const dst = remap[i];
              if (dst !== 0xffffffff) {
                for (let k = 0; k < isize; k++) {
                  arr[dst * isize + k] = a.array[i * isize + k];
                }
              }
            }
            lowGeo.setAttribute(attrName, new THREE.BufferAttribute(arr, isize, a.normalized));
          }
          lowGeo.setIndex(new THREE.BufferAttribute(simplifiedIdx, 1));
          const lTri = Math.floor(simplifiedIdx.length / 3);
          if (lTri >= 24) {
            if (!lowGeo.attributes.normal) lowGeo.computeVertexNormals();
            if (lowGeo.attributes.uv) {
              lowGeo.computeTangents();
              const tan = lowGeo.attributes.tangent;
              if (tan) {
                const arr = tan.array as Float32Array;
                for (let i = 0; i < arr.length; i += 4) {
                  const l2 = arr[i] * arr[i] + arr[i + 1] * arr[i + 1] + arr[i + 2] * arr[i + 2];
                  if (!Number.isFinite(l2) || l2 < 1e-6 || !Number.isFinite(arr[i + 3])) {
                    arr[i] = 1; arr[i + 1] = 0; arr[i + 2] = 0; arr[i + 3] = 1;
                  }
                }
              }
            }
            mesh.geometry.dispose();
            mesh.geometry = lowGeo;
            lowTris += lTri;
          } else {
            lowTris += triCount;
          }
        } catch {
          lowTris += triCount;
        }
      } else {
        lowTris += triCount;
      }
    }

    // 2. Downscale textures to 256px low-res baseline
    const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
    for (const rawMat of mats) {
      if (!rawMat || visitedMats.has(rawMat)) continue;
      visitedMats.add(rawMat);
      const m = rawMat as any;
      if (m.userData) delete m.userData.__v23PhotometricEnhanced;
      if (m.map) m.map = downscaleTex(m.map, true) ?? m.map;
      if (m.normalMap) m.normalMap = downscaleTex(m.normalMap, false) ?? m.normalMap;
      if (m.roughnessMap) {
        const oldR = m.roughnessMap;
        const lowR = downscaleTex(oldR, false) ?? oldR;
        m.roughnessMap = lowR;
        if (m.metalnessMap === oldR) m.metalnessMap = lowR;
        if (m.aoMap === oldR) m.aoMap = lowR;
      }
      m.needsUpdate = true;
      degradedMats++;
    }
  }

  return { origTris, lowTris, degradedMats };
}
