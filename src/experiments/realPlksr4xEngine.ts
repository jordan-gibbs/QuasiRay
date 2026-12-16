import realPlksr4xWGSL from './shaders/realPlksr4x.wgsl?raw';

// -----------------------------------------------------------------------------
// V39 Pure Native WebGPU 4xNomosWebPhoto_RealPLKSR Inference Engine
//   - Loads pre-packed 14.12 MB FP16 weights (`/models/4xNomosWebPhoto_RealPLKSR.fp16.bin`)
//   - Zero WASM, zero onnxruntime-web, zero CPU transpose overhead!
//   - Runs exact 28-block RealPLKSR (17x17 Partial Large Kernel + DCCM Mish + EA + GroupNorm)
//     on a padded 288x288 (256x256 interior + 16px halo) camera-visible UV crop to synthesize
//     a crisp 1024x1024 neural albedo + 1024x1024 16K photometric Scharr bump & roughness patch!
// -----------------------------------------------------------------------------

export const PLK_INNER = 256;
export const PLK_PAD = 16;
export const PLK_TILE = PLK_INNER + PLK_PAD * 2; // 288x288
export const PLK_OUT = PLK_INNER * 4;            // 1024x1024 (effective 16K on a 4K texture!)

export class RealPlksr4xEngine {
  private device: GPUDevice;
  private initPromise: Promise<void> | null = null;
  private opChain: Promise<unknown> = Promise.resolve();
  public isReady = false;
  private failed = false;

  private bgl!: GPUBindGroupLayout;
  private stemPipe!: GPUComputePipeline;
  private dccm0Pipe!: GPUComputePipeline;
  private dccm2Pipe!: GPUComputePipeline;
  private lkPipe!: GPUComputePipeline;
  private eaPipe!: GPUComputePipeline;
  private refinePipe!: GPUComputePipeline;
  private gnPartialPipe!: GPUComputePipeline;
  private gnFinalPipe!: GPUComputePipeline;
  private gnResPipe!: GPUComputePipeline;
  private tailPipe!: GPUComputePipeline;
  private detailPipe!: GPUComputePipeline;
  private mipAlbPipe!: GPUComputePipeline;
  private mipDetPipe!: GPUComputePipeline;

  // Weight storage buffers (14.12 MB total)
  private stemW!: GPUBuffer;
  private stemB!: GPUBuffer;
  private dccm0W!: GPUBuffer;
  private dccm0B!: GPUBuffer;
  private dccm2W!: GPUBuffer;
  private dccm2B!: GPUBuffer;
  private lkW!: GPUBuffer;
  private lkB!: GPUBuffer;
  private eaW!: GPUBuffer;
  private eaB!: GPUBuffer;
  private refineW!: GPUBuffer;
  private refineB!: GPUBuffer;
  private normGB!: GPUBuffer;
  private tailW!: GPUBuffer;
  private tailB!: GPUBuffer;

  // Persistent scratch feature buffers (allocated once for PLK_TILE x PLK_TILE = ~45 MB total!)
  private featABuf!: GPUBuffer;   // 288*288*16*8 = 10.62 MB (residual stream)
  private feat128Buf!: GPUBuffer; // 288*288*32*8 = 21.23 MB (DCCM expanded 128ch)
  private featBBuf!: GPUBuffer;   // 288*288*16*8 = 10.62 MB (branch ping)
  private featCBuf!: GPUBuffer;   // 288*288*16*8 = 10.62 MB (branch pong)
  private featLK16Buf!: GPUBuffer;// 288*288*4*8  =  2.65 MB (17x17 PLK partial 16ch)
  private gnPartialsBuf!: GPUBuffer; // 4 * 16 * 2 * 8 = 1024 bytes (Chan-Welford partials)
  private gnStatsBuf!: GPUBuffer; // 4 * 8 bytes  = 32 bytes (mean, invStd per group)
  private uniformBuf!: GPUBuffer; // 38 slots * 256 bytes (0..27=blocks, 28=stem/tail, 29=detail, 30..37=mip levels 1..8)

  private dummySrcTex!: GPUTexture;
  private dummyDstTex!: GPUTexture;

  // Pre-built persistent bind groups for the 28-block body (zero per-inference bind group allocs!)
  private bgDccm0!: GPUBindGroup;
  private bgDccm2!: GPUBindGroup;
  private bgLk!: GPUBindGroup;
  private bgEa!: GPUBindGroup;
  private bgRefine!: GPUBindGroup;
  private bgGnPartial!: GPUBindGroup;
  private bgGnFinal!: GPUBindGroup;
  private bgGnRes!: GPUBindGroup;

  constructor(device: GPUDevice) {
    this.device = device;
  }

  public async ensureReady(modelUrl = '/models/4xNomosWebPhoto_RealPLKSR.fp16.bin'): Promise<boolean> {
    if (this.isReady) return true;
    if (this.failed) return false;
    if (!this.initPromise) {
      this.initPromise = this.initInternal(modelUrl).catch((err) => {
        console.warn('[V39 RealPLKSR-4x] Failed to initialize:', err);
        this.failed = true;
      });
    }
    await this.initPromise;
    return this.isReady;
  }

  private async initInternal(modelUrl: string): Promise<void> {
    const t0 = performance.now();
    const res = await fetch(modelUrl);
    if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${modelUrl}`);
    const ab = await res.arrayBuffer();
    const header = new Uint32Array(ab, 0, 64);
    if (header[0] !== 0x52504c4b) throw new Error('Invalid RealPLKSR FP16 binary magic');
    const chunkCount = header[3];
    if (chunkCount !== 15) throw new Error(`Unexpected chunk count: ${chunkCount}`);

    const uploadChunk = (idx: number, label: string): GPUBuffer => {
      const off = header[4 + idx * 2];
      const len = header[4 + idx * 2 + 1];
      const buf = this.device.createBuffer({
        label,
        size: Math.max(16, (len + 15) & ~15),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      this.device.queue.writeBuffer(buf, 0, ab, off, len);
      return buf;
    };

    this.stemW = uploadChunk(0, 'PLK_stemW');
    this.stemB = uploadChunk(1, 'PLK_stemB');
    this.dccm0W = uploadChunk(2, 'PLK_dccm0W');
    this.dccm0B = uploadChunk(3, 'PLK_dccm0B');
    this.dccm2W = uploadChunk(4, 'PLK_dccm2W');
    this.dccm2B = uploadChunk(5, 'PLK_dccm2B');
    this.lkW = uploadChunk(6, 'PLK_lkW');
    this.lkB = uploadChunk(7, 'PLK_lkB');
    this.eaW = uploadChunk(8, 'PLK_eaW');
    this.eaB = uploadChunk(9, 'PLK_eaB');
    this.refineW = uploadChunk(10, 'PLK_refineW');
    this.refineB = uploadChunk(11, 'PLK_refineB');
    this.normGB = uploadChunk(12, 'PLK_normGB');
    this.tailW = uploadChunk(13, 'PLK_tailW');
    this.tailB = uploadChunk(14, 'PLK_tailB');

    const pix = PLK_TILE * PLK_TILE;
    const mkFeat = (label: string, strideG: number) =>
      this.device.createBuffer({
        label,
        size: pix * strideG * 8,
        usage: GPUBufferUsage.STORAGE,
      });

    this.featABuf = mkFeat('PLK_featA', 16);
    this.feat128Buf = mkFeat('PLK_feat128', 32);
    this.featBBuf = mkFeat('PLK_featB', 16);
    this.featCBuf = mkFeat('PLK_featC', 16);
    this.featLK16Buf = mkFeat('PLK_featLK16', 4);
    this.gnPartialsBuf = this.device.createBuffer({
      label: 'PLK_gnPartials',
      size: 1024,
      usage: GPUBufferUsage.STORAGE,
    });
    this.gnStatsBuf = this.device.createBuffer({
      label: 'PLK_gnStats',
      size: 64,
      usage: GPUBufferUsage.STORAGE,
    });
    this.uniformBuf = this.device.createBuffer({
      label: 'PLK_Uniforms',
      size: 38 * 256,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // Populate static per-block uniform slots (0..27 = blk 0..27, 28 = stem/tail, 29 = detail, 30..37 = mip levels 1..8)
    const uInit = new Int32Array(38 * 64);
    for (let s = 0; s < 30; s++) {
      const b = s * 64;
      uInit[b + 0] = PLK_TILE;
      uInit[b + 1] = PLK_TILE;
      uInit[b + 2] = PLK_PAD;
      uInit[b + 3] = Math.min(27, s);
      uInit[b + 4] = PLK_INNER;
      uInit[b + 5] = PLK_INNER;
      uInit[b + 6] = 0;
      uInit[b + 7] = 0;
      uInit[b + 8] = PLK_OUT;
      uInit[b + 9] = PLK_OUT;
    }
    for (let m = 1; m <= 8; m++) {
      const b = (29 + m) * 64;
      const mipDim = Math.max(1, PLK_OUT >> m);
      uInit[b + 8] = mipDim;
      uInit[b + 9] = mipDim;
    }
    this.device.queue.writeBuffer(this.uniformBuf, 0, uInit);

    this.dummySrcTex = this.device.createTexture({
      label: 'PLK_DummySrc',
      size: [2, 2, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING,
    });
    this.dummyDstTex = this.device.createTexture({
      label: 'PLK_DummyDst',
      size: [2, 2, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.STORAGE_BINDING,
    });

    this.bgl = this.device.createBindGroupLayout({
      label: 'PLK_BGL',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 7, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba8unorm' } },
      ],
    });
    const layout = this.device.createPipelineLayout({ bindGroupLayouts: [this.bgl] });
    const mod = this.device.createShaderModule({ label: 'V39RealPlksr4xWGSL', code: realPlksr4xWGSL });

    const mkPipe = (entryPoint: string) =>
      this.device.createComputePipelineAsync({ label: `PLK_${entryPoint}`, layout, compute: { module: mod, entryPoint } });

    [
      this.stemPipe,
      this.dccm0Pipe,
      this.dccm2Pipe,
      this.lkPipe,
      this.eaPipe,
      this.refinePipe,
      this.gnPartialPipe,
      this.gnFinalPipe,
      this.gnResPipe,
      this.tailPipe,
      this.detailPipe,
      this.mipAlbPipe,
      this.mipDetPipe,
    ] = await Promise.all([
      mkPipe('plkStem'),
      mkPipe('plkDccm0'),
      mkPipe('plkDccm2'),
      mkPipe('plkLargeKernel'),
      mkPipe('plkEaAttn'),
      mkPipe('plkRefine'),
      mkPipe('plkGnPartial'),
      mkPipe('plkGnFinalize'),
      mkPipe('plkGroupNormResidual'),
      mkPipe('plkTailShuffle'),
      mkPipe('plkDetailMap'),
      mkPipe('plkGenMipAlb'),
      mkPipe('plkGenMipDetail'),
    ]);

    const dSrc = this.dummySrcTex.createView();
    const dDst = this.dummyDstTex.createView();
    const mkBG = (
      src: GPUTextureView,
      w: GPUBuffer,
      b: GPUBuffer,
      inA: GPUBuffer,
      inB: GPUBuffer,
      out: GPUBuffer,
      dst: GPUTextureView
    ) =>
      this.device.createBindGroup({
        layout: this.bgl,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuf, offset: 0, size: 48 } },
          { binding: 1, resource: src },
          { binding: 2, resource: { buffer: w } },
          { binding: 3, resource: { buffer: b } },
          { binding: 4, resource: { buffer: inA } },
          { binding: 5, resource: { buffer: inB } },
          { binding: 6, resource: { buffer: out } },
          { binding: 7, resource: dst },
        ],
      });

    this.bgDccm0 = mkBG(dSrc, this.dccm0W, this.dccm0B, this.featABuf, this.gnStatsBuf, this.feat128Buf, dDst);
    this.bgDccm2 = mkBG(dSrc, this.dccm2W, this.dccm2B, this.feat128Buf, this.gnStatsBuf, this.featBBuf, dDst);
    this.bgLk = mkBG(dSrc, this.lkW, this.lkB, this.featBBuf, this.gnStatsBuf, this.featLK16Buf, dDst);
    this.bgEa = mkBG(dSrc, this.eaW, this.eaB, this.featBBuf, this.featLK16Buf, this.featCBuf, dDst);
    this.bgRefine = mkBG(dSrc, this.refineW, this.refineB, this.featCBuf, this.gnStatsBuf, this.featBBuf, dDst);
    this.bgGnPartial = mkBG(dSrc, this.stemW, this.stemB, this.featBBuf, this.featCBuf, this.gnPartialsBuf, dDst);
    this.bgGnFinal = mkBG(dSrc, this.stemW, this.stemB, this.gnPartialsBuf, this.featCBuf, this.gnStatsBuf, dDst);
    this.bgGnRes = mkBG(dSrc, this.stemW, this.normGB, this.featBBuf, this.gnStatsBuf, this.featABuf, dDst);

    this.isReady = true;
    console.info(`[V39 RealPLKSR-4x] Ready on WebGPU in ${(performance.now() - t0).toFixed(1)} ms (14.12 MB FP16)`);
  }

  /**
   * Upscales a `288x288` padded input GPUTexture (`256x256` interior + `16px` halo) by **exact 4x**
   * directly into `dstAlbTex` (`1024x1024` sRGB) and synthesizes matching 16K Scharr micro-bump +
   * cavity roughness into `dstDetailTex` (`1024x1024`). Serialized safely via internal mutex!
   */
  public upscalePatch4x(
    srcPatch288: GPUTexture,
    dstAlb1024: GPUTexture,
    dstDetail1024: GPUTexture
  ): Promise<number> {
    const run = this.opChain.then(() => this.upscalePatch4xSerial(srcPatch288, dstAlb1024, dstDetail1024));
    this.opChain = run.catch(() => 0);
    return run;
  }

  private async upscalePatch4xSerial(
    srcPatch288: GPUTexture,
    dstAlb1024: GPUTexture,
    dstDetail1024: GPUTexture
  ): Promise<number> {
    const ok = await this.ensureReady();
    if (!ok) throw new Error('RealPLKSR-4x unavailable');
    const t0 = performance.now();

    const srcView = srcPatch288.createView();
    const dstAlbMip0 = dstAlb1024.createView({ baseMipLevel: 0, mipLevelCount: 1 });
    const dstDetMip0 = dstDetail1024.createView({ baseMipLevel: 0, mipLevelCount: 1 });
    const dDst = this.dummyDstTex.createView();

    const mkBG = (
      src: GPUTextureView,
      w: GPUBuffer,
      b: GPUBuffer,
      inA: GPUBuffer,
      inB: GPUBuffer,
      out: GPUBuffer,
      dst: GPUTextureView
    ) =>
      this.device.createBindGroup({
        layout: this.bgl,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuf, offset: 0, size: 48 } },
          { binding: 1, resource: src },
          { binding: 2, resource: { buffer: w } },
          { binding: 3, resource: { buffer: b } },
          { binding: 4, resource: { buffer: inA } },
          { binding: 5, resource: { buffer: inB } },
          { binding: 6, resource: { buffer: out } },
          { binding: 7, resource: dst },
        ],
      });

    const bgStem = mkBG(srcView, this.stemW, this.stemB, this.featBBuf, this.gnStatsBuf, this.featABuf, dDst);
    const bgTail = mkBG(srcView, this.tailW, this.tailB, this.featABuf, this.gnStatsBuf, this.featBBuf, dstAlbMip0);
    const bgDetail = mkBG(dstAlbMip0, this.stemW, this.stemB, this.featBBuf, this.gnStatsBuf, this.featCBuf, dstDetMip0);

    const wgTile = Math.ceil(PLK_TILE / 8);  // 36
    const wgInner = Math.ceil(PLK_INNER / 8); // 32
    const wgOut = Math.ceil(PLK_OUT / 8);     // 128

    // Submit in 4-block chunks (~10-15 ms each) so interactive WebGPU rendering NEVER hitches or triggers TDR!
    {
      const enc = this.device.createCommandEncoder({ label: 'PLK_Stem' });
      const p = enc.beginComputePass();
      p.setPipeline(this.stemPipe);
      p.setBindGroup(0, bgStem, [28 * 256]);
      p.dispatchWorkgroups(wgTile, wgTile, 1);
      p.end();
      this.device.queue.submit([enc.finish()]);
    }

    const CHUNK = 4;
    for (let b0 = 0; b0 < 28; b0 += CHUNK) {
      const enc = this.device.createCommandEncoder({ label: `PLK_Blks_${b0}` });
      for (let blk = b0; blk < Math.min(28, b0 + CHUNK); blk++) {
        const dyn = [blk * 256];

        const p0 = enc.beginComputePass();
        p0.setPipeline(this.dccm0Pipe);
        p0.setBindGroup(0, this.bgDccm0, dyn);
        p0.dispatchWorkgroups(wgTile, wgTile, 8);
        p0.end();

        const p1 = enc.beginComputePass();
        p1.setPipeline(this.dccm2Pipe);
        p1.setBindGroup(0, this.bgDccm2, dyn);
        p1.dispatchWorkgroups(wgTile, wgTile, 4);
        p1.end();

        const p2 = enc.beginComputePass();
        p2.setPipeline(this.lkPipe);
        p2.setBindGroup(0, this.bgLk, dyn);
        p2.dispatchWorkgroups(wgTile, wgTile, 1);
        p2.end();

        const p3 = enc.beginComputePass();
        p3.setPipeline(this.eaPipe);
        p3.setBindGroup(0, this.bgEa, dyn);
        p3.dispatchWorkgroups(wgTile, wgTile, 4);
        p3.end();

        const p4 = enc.beginComputePass();
        p4.setPipeline(this.refinePipe);
        p4.setBindGroup(0, this.bgRefine, dyn);
        p4.dispatchWorkgroups(wgTile, wgTile, 4);
        p4.end();

        const p5a = enc.beginComputePass();
        p5a.setPipeline(this.gnPartialPipe);
        p5a.setBindGroup(0, this.bgGnPartial, dyn);
        p5a.dispatchWorkgroups(16, 4, 1);
        p5a.end();

        const p5b = enc.beginComputePass();
        p5b.setPipeline(this.gnFinalPipe);
        p5b.setBindGroup(0, this.bgGnFinal, dyn);
        p5b.dispatchWorkgroups(4, 1, 1);
        p5b.end();

        const p6 = enc.beginComputePass();
        p6.setPipeline(this.gnResPipe);
        p6.setBindGroup(0, this.bgGnRes, dyn);
        p6.dispatchWorkgroups(wgTile, wgTile, 1);
        p6.end();
      }
      this.device.queue.submit([enc.finish()]);
      // Yield 1 microtask/GPU sync per 7 blocks? Only sync every 14 blocks so throughput stays near 100%!
      if (b0 === 12) {
        await this.device.queue.onSubmittedWorkDone();
      }
    }

    // Final 4x PixelShuffle + 16K Scharr Micro-Bump & Cavity Roughness!
    {
      const enc = this.device.createCommandEncoder({ label: 'PLK_TailDetail' });
      const pt = enc.beginComputePass();
      pt.setPipeline(this.tailPipe);
      pt.setBindGroup(0, bgTail, [28 * 256]);
      pt.dispatchWorkgroups(wgInner, wgInner, 1);
      pt.end();

      const pd = enc.beginComputePass();
      pd.setPipeline(this.detailPipe);
      pd.setBindGroup(0, bgDetail, [29 * 256]);
      pd.dispatchWorkgroups(wgOut, wgOut, 1);
      pd.end();

      // V44 Linear-Light Albedo Mip Chain + Toksvig/LEAN Variance-Preserving Detail Mip Chain!
      const mipCount = Math.min(dstAlb1024.mipLevelCount, dstDetail1024.mipLevelCount, 9);
      for (let m = 1; m < mipCount; m++) {
        const mipDim = Math.max(1, PLK_OUT >> m);
        const wgMip = Math.ceil(mipDim / 8);
        const dynMip = [(29 + m) * 256];

        const bgMipAlb = mkBG(
          dstAlb1024.createView({ baseMipLevel: m - 1, mipLevelCount: 1 }),
          this.stemW, this.stemB, this.featBBuf, this.gnStatsBuf, this.featCBuf,
          dstAlb1024.createView({ baseMipLevel: m, mipLevelCount: 1 })
        );
        const pmA = enc.beginComputePass();
        pmA.setPipeline(this.mipAlbPipe);
        pmA.setBindGroup(0, bgMipAlb, dynMip);
        pmA.dispatchWorkgroups(wgMip, wgMip, 1);
        pmA.end();

        const bgMipDet = mkBG(
          dstDetail1024.createView({ baseMipLevel: m - 1, mipLevelCount: 1 }),
          this.stemW, this.stemB, this.featBBuf, this.gnStatsBuf, this.featCBuf,
          dstDetail1024.createView({ baseMipLevel: m, mipLevelCount: 1 })
        );
        const pmD = enc.beginComputePass();
        pmD.setPipeline(this.mipDetPipe);
        pmD.setBindGroup(0, bgMipDet, dynMip);
        pmD.dispatchWorkgroups(wgMip, wgMip, 1);
        pmD.end();
      }

      this.device.queue.submit([enc.finish()]);
    }

    await this.device.queue.onSubmittedWorkDone();
    const ms = performance.now() - t0;
    console.info(`[V39 RealPLKSR-4x] Synthesized 1024x1024 (4x neural + 16K Scharr detail) in ${ms.toFixed(1)} ms`);
    return ms;
  }
}
