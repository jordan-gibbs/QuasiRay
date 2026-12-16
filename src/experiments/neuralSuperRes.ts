import neuralSrCompactWGSL from './shaders/neuralSrCompact.wgsl?raw';

// -----------------------------------------------------------------------------
// V38 Pure Native WebGPU SRVGGNetCompact Neural Super-Resolution Engine
//   Model: 2xNomosUni_compact_otf_medium.onnx (Philip Hofmann, 2.3 MB)
//   - Zero WASM, zero onnxruntime-web, zero extra GPUDevice!
//   - Parses ONNX TensorProto initializers directly in 40 lines of TypeScript.
//   - Runs 18-layer 3x3 Conv2D + PReLU + DepthToSpace(2x) + Residual Skip
//     entirely on the renderer's existing WebGPU device with 10x10 workgroup
//     shared-memory tiling & FP16-packed ping-pong feature buffers!
// -----------------------------------------------------------------------------

interface ParsedOnnxWeights {
  w0: Float32Array;
  bp0: Float32Array;
  wMid: Float32Array;
  bpMid: Float32Array;
  wOut: Float32Array;
  bpOut: Float32Array;
}

function readVarint(b: Uint8Array, pos: number): [number, number] {
  let val = 0;
  let shift = 1;
  while (pos < b.length) {
    const byte = b[pos++];
    val += (byte & 0x7f) * shift;
    if ((byte & 0x80) === 0) break;
    shift *= 128;
  }
  return [val, pos];
}

interface ProtoField {
  fnum: number;
  wtype: number;
  v?: number;
  start?: number;
  end?: number;
}

function parseProtoFields(b: Uint8Array, start: number, end: number): ProtoField[] {
  const fields: ProtoField[] = [];
  let pos = start;
  while (pos < end) {
    const [tag, p1] = readVarint(b, pos);
    pos = p1;
    const fnum = Math.floor(tag / 8);
    const wtype = tag & 7;
    if (wtype === 0) {
      const [v, p2] = readVarint(b, pos);
      fields.push({ fnum, wtype, v });
      pos = p2;
    } else if (wtype === 1) {
      fields.push({ fnum, wtype, start: pos, end: pos + 8 });
      pos += 8;
    } else if (wtype === 2) {
      const [len, p2] = readVarint(b, pos);
      fields.push({ fnum, wtype, start: p2, end: p2 + len });
      pos = p2 + len;
    } else if (wtype === 5) {
      fields.push({ fnum, wtype, start: pos, end: pos + 4 });
      pos += 4;
    } else {
      break;
    }
  }
  return fields;
}

function parseNomosOnnxWeights(bytes: Uint8Array): ParsedOnnxWeights {
  const dec = new TextDecoder('utf-8');
  const modelFields = parseProtoFields(bytes, 0, bytes.length);
  const graphField = modelFields.find((f) => f.fnum === 7);
  if (!graphField || graphField.start === undefined || graphField.end === undefined) {
    throw new Error('Invalid ONNX model: missing graph');
  }

  const graphFields = parseProtoFields(bytes, graphField.start, graphField.end);
  const tensors = new Map<string, Float32Array>();

  for (const init of graphFields) {
    if (init.fnum !== 5 || init.start === undefined || init.end === undefined) continue;
    const tf = parseProtoFields(bytes, init.start, init.end);
    const nameF = tf.find((f) => f.fnum === 8);
    const rawF = tf.find((f) => f.fnum === 9);
    if (!nameF || nameF.start === undefined || nameF.end === undefined) continue;
    if (!rawF || rawF.start === undefined || rawF.end === undefined) continue;
    const name = dec.decode(bytes.subarray(nameF.start, nameF.end));
    const byteLen = rawF.end - rawF.start;
    const copy = new Uint8Array(byteLen);
    copy.set(bytes.subarray(rawF.start, rawF.end));
    tensors.set(name, new Float32Array(copy.buffer));
  }

  const getT = (name: string): Float32Array => {
    const t = tensors.get(name);
    if (!t) throw new Error(`Missing ONNX tensor: ${name}`);
    return t;
  };

  // 1. Pack Layer 0: [64, 3, 3, 3] -> [outG:16][tap:9][c:3][outLane:4]
  const rawW0 = getT('model.body.0.weight');
  const w0 = new Float32Array(16 * 27 * 4);
  for (let outG = 0; outG < 16; outG++) {
    for (let tap = 0; tap < 9; tap++) {
      const ky = Math.floor(tap / 3);
      const kx = tap % 3;
      for (let c = 0; c < 3; c++) {
        const dstBase = (outG * 27 + tap * 3 + c) * 4;
        for (let ol = 0; ol < 4; ol++) {
          const oc = outG * 4 + ol;
          w0[dstBase + ol] = rawW0[((oc * 3 + c) * 3 + ky) * 3 + kx];
        }
      }
    }
  }
  const bp0 = new Float32Array(128);
  bp0.set(getT('model.body.0.bias'), 0);
  bp0.set(getT('onnx::PRelu_135'), 64);

  // 2. Pack 16 Middle Layers: each [64, 64, 3, 3] -> [layer:16][outG:16][inG:16][tap:9][inLane:4][outLane:4]
  const wMid = new Float32Array(16 * 9216 * 4);
  const bpMid = new Float32Array(16 * 128);
  for (let layer = 0; layer < 16; layer++) {
    const bodyIdx = 2 + layer * 2;
    const rawW = getT(`model.body.${bodyIdx}.weight`);
    const rawB = getT(`model.body.${bodyIdx}.bias`);
    const rawP = getT(`onnx::PRelu_${136 + layer}`);
    bpMid.set(rawB, layer * 128);
    bpMid.set(rawP, layer * 128 + 64);

    const layerBase = layer * 9216;
    for (let outG = 0; outG < 16; outG++) {
      const outBase = layerBase + outG * 576;
      for (let inG = 0; inG < 16; inG++) {
        const inBase = outBase + inG * 36;
        for (let tap = 0; tap < 9; tap++) {
          const ky = Math.floor(tap / 3);
          const kx = tap % 3;
          const tapBase = inBase + tap * 4;
          for (let il = 0; il < 4; il++) {
            const ic = inG * 4 + il;
            const dstBase = (tapBase + il) * 4;
            for (let ol = 0; ol < 4; ol++) {
              const oc = outG * 4 + ol;
              wMid[dstBase + ol] = rawW[((oc * 64 + ic) * 3 + ky) * 3 + kx];
            }
          }
        }
      }
    }
  }

  // 3. Pack Final Layer: [12, 64, 3, 3] -> [outC:3][inG:16][tap:9][inLane:4][outLane:4]
  const rawWOut = getT('model.body.34.weight');
  const wOut = new Float32Array(3 * 576 * 4);
  for (let outC = 0; outC < 3; outC++) {
    const outBase = outC * 576;
    for (let inG = 0; inG < 16; inG++) {
      const inBase = outBase + inG * 36;
      for (let tap = 0; tap < 9; tap++) {
        const ky = Math.floor(tap / 3);
        const kx = tap % 3;
        const tapBase = inBase + tap * 4;
        for (let il = 0; il < 4; il++) {
          const ic = inG * 4 + il;
          const dstBase = (tapBase + il) * 4;
          for (let ol = 0; ol < 4; ol++) {
            const oc = outC * 4 + ol;
            wOut[dstBase + ol] = rawWOut[((oc * 64 + ic) * 3 + ky) * 3 + kx];
          }
        }
      }
    }
  }
  const bpOut = new Float32Array(12);
  bpOut.set(getT('model.body.34.bias'), 0);

  return { w0, bp0, wMid, bpMid, wOut, bpOut };
}

const TILE_INNER = 256;
const TILE_PAD = 18; // >= 18 Conv3x3 layers -> 100% mathematically seamless tile boundaries!
const MAX_TILE_DIM = TILE_INNER + TILE_PAD * 2; // 292x292

export class WebGpuNeuralSuperRes {
  private device: GPUDevice;
  private initPromise: Promise<void> | null = null;
  private opChain: Promise<unknown> = Promise.resolve();
  private isReady = false;
  private failed = false;

  private firstPipe!: GPUComputePipeline;
  private midPipe!: GPUComputePipeline;
  private finalPipe!: GPUComputePipeline;
  private bgl!: GPUBindGroupLayout;

  private w0Buf!: GPUBuffer;
  private bp0Buf!: GPUBuffer;
  private wMidBuf!: GPUBuffer;
  private bpMidBuf!: GPUBuffer;
  private wOutBuf!: GPUBuffer;
  private bpOutBuf!: GPUBuffer;
  private featABuf!: GPUBuffer;
  private featBBuf!: GPUBuffer;
  private dummyDstTex!: GPUTexture;
  // 18 uniform slots (256-byte aligned) so a full tile's 18 layers encode into ONE command buffer!
  private uniformBuf!: GPUBuffer;

  constructor(device: GPUDevice) {
    this.device = device;
  }

  public async ensureReady(modelUrl = '/models/2xNomosUni_compact.onnx'): Promise<boolean> {
    if (this.isReady) return true;
    if (this.failed) return false;
    if (!this.initPromise) {
      this.initPromise = this.initInternal(modelUrl).catch((err) => {
        console.warn('[V38 NeuralSR] Failed to initialize 2xNomosUni_compact WebGPU engine:', err);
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
    const bytes = new Uint8Array(await res.arrayBuffer());
    const parsed = parseNomosOnnxWeights(bytes);

    const makeStorage = (label: string, data: Float32Array): GPUBuffer => {
      const buf = this.device.createBuffer({
        label,
        size: Math.max(16, data.byteLength),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      this.device.queue.writeBuffer(buf, 0, data.buffer, data.byteOffset, data.byteLength);
      return buf;
    };

    this.w0Buf = makeStorage('NSR_W0', parsed.w0);
    this.bp0Buf = makeStorage('NSR_BP0', parsed.bp0);
    this.wMidBuf = makeStorage('NSR_WMid', parsed.wMid);
    this.bpMidBuf = makeStorage('NSR_BPMid', parsed.bpMid);
    this.wOutBuf = makeStorage('NSR_WOut', parsed.wOut);
    this.bpOutBuf = makeStorage('NSR_BPOut', parsed.bpOut);

    // Ping-pong FP16-packed feature buffers: 288 * 288 * 16 vec4s * 2 u32s * 4 bytes = 10.62 MB each
    const featBytes = MAX_TILE_DIM * MAX_TILE_DIM * 16 * 2 * 4;
    this.featABuf = this.device.createBuffer({
      label: 'NSR_FeatA',
      size: featBytes,
      usage: GPUBufferUsage.STORAGE,
    });
    this.featBBuf = this.device.createBuffer({
      label: 'NSR_FeatB',
      size: featBytes,
      usage: GPUBufferUsage.STORAGE,
    });
    this.uniformBuf = this.device.createBuffer({
      label: 'NSR_Uniforms',
      size: 18 * 256,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.dummyDstTex = this.device.createTexture({
      label: 'NSR_DummyDst',
      size: [2, 2, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.STORAGE_BINDING,
    });

    this.bgl = this.device.createBindGroupLayout({
      label: 'NSR_BGL',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba8unorm' } },
      ],
    });
    const layout = this.device.createPipelineLayout({ bindGroupLayouts: [this.bgl] });
    const mod = this.device.createShaderModule({ label: 'V38NeuralSrCompactWGSL', code: neuralSrCompactWGSL });

    const [p0, p1, p2] = await Promise.all([
      this.device.createComputePipelineAsync({ label: 'NSR_First', layout, compute: { module: mod, entryPoint: 'srFirstConv' } }),
      this.device.createComputePipelineAsync({ label: 'NSR_Mid', layout, compute: { module: mod, entryPoint: 'srMidConv' } }),
      this.device.createComputePipelineAsync({ label: 'NSR_Final', layout, compute: { module: mod, entryPoint: 'srFinalShuffle' } }),
    ]);
    this.firstPipe = p0;
    this.midPipe = p1;
    this.finalPipe = p2;
    this.isReady = true;
    console.info(`[V38 NeuralSR] 2xNomosUni_compact ready on WebGPU in ${(performance.now() - t0).toFixed(1)} ms (2.3 MB)`);
  }

  /**
   * Runs exact 2x neural super-resolution (`srcW x srcH` -> `2*srcW x 2*srcH`) entirely on WebGPU,
   * returning a newly allocated `rgba8unorm` GPUTexture (`TEXTURE_BINDING | STORAGE_BINDING | COPY_SRC`).
   * Serialized internally so concurrent material jobs safely share ping-pong feature buffers!
   */
  public upscaleTexture2x(
    srcTex: GPUTexture,
    srcW: number,
    srcH: number
  ): Promise<GPUTexture> {
    const run = this.opChain.then(() => this.upscaleTexture2xSerial(srcTex, srcW, srcH));
    this.opChain = run.catch(() => {});
    return run;
  }

  private async upscaleTexture2xSerial(
    srcTex: GPUTexture,
    srcW: number,
    srcH: number
  ): Promise<GPUTexture> {
    const ok = await this.ensureReady();
    if (!ok) throw new Error('NeuralSR engine unavailable');
    const t0 = performance.now();

    const dstW = srcW * 2;
    const dstH = srcH * 2;
    const dstTex = this.device.createTexture({
      label: `NSR_Out_${dstW}x${dstH}`,
      size: [dstW, dstH, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
    });

    const srcView = srcTex.createView();
    const dstView = dstTex.createView();
    const dummyView = this.dummyDstTex.createView();

    const makeBG = (
      wBuf: GPUBuffer,
      bpBuf: GPUBuffer,
      inFeat: GPUBuffer,
      outFeat: GPUBuffer,
      outTexView: GPUTextureView
    ): GPUBindGroup =>
      this.device.createBindGroup({
        layout: this.bgl,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuf, offset: 0, size: 48 } },
          { binding: 1, resource: srcView },
          { binding: 2, resource: { buffer: wBuf } },
          { binding: 3, resource: { buffer: bpBuf } },
          { binding: 4, resource: { buffer: inFeat } },
          { binding: 5, resource: { buffer: outFeat } },
          { binding: 6, resource: outTexView },
        ],
      });

    // Layer 0 writes featA; Mid layer 0 reads featA -> writes featB; Mid layer 1 reads featB -> writes featA; ...
    // After 16 mid layers (0..15, even count!), final result lives in featA!
    const bgFirst = makeBG(this.w0Buf, this.bp0Buf, this.featBBuf, this.featABuf, dummyView);
    const bgMidAtoB = makeBG(this.wMidBuf, this.bpMidBuf, this.featABuf, this.featBBuf, dummyView);
    const bgMidBtoA = makeBG(this.wMidBuf, this.bpMidBuf, this.featBBuf, this.featABuf, dummyView);
    const bgFinal = makeBG(this.wOutBuf, this.bpOutBuf, this.featABuf, this.featBBuf, dstView);

    const uScratch = new Int32Array(18 * 64); // 18 slots * 256 bytes (64 i32s each)
    const tilesX = Math.ceil(srcW / TILE_INNER);
    const tilesY = Math.ceil(srcH / TILE_INNER);
    let tileCount = 0;

    for (let ty = 0; ty < tilesY; ty++) {
      for (let tx = 0; tx < tilesX; tx++) {
        const x0 = tx * TILE_INNER;
        const y0 = ty * TILE_INNER;
        const innerW = Math.min(TILE_INNER, srcW - x0);
        const innerH = Math.min(TILE_INNER, srcH - y0);
        const tileW = innerW + TILE_PAD * 2;
        const tileH = innerH + TILE_PAD * 2;
        const srcOffX = x0 - TILE_PAD;
        const srcOffY = y0 - TILE_PAD;

        for (let slot = 0; slot < 18; slot++) {
          const b = slot * 64;
          uScratch[b + 0] = tileW;
          uScratch[b + 1] = tileH;
          uScratch[b + 2] = srcOffX;
          uScratch[b + 3] = srcOffY;
          uScratch[b + 4] = x0 * 2;
          uScratch[b + 5] = y0 * 2;
          uScratch[b + 6] = innerW;
          uScratch[b + 7] = innerH;
          uScratch[b + 8] = TILE_PAD;
          uScratch[b + 9] = Math.max(0, slot - 1); // layerIdx 0..15 for slots 1..16
          uScratch[b + 10] = srcW;
          uScratch[b + 11] = srcH;
        }
        this.device.queue.writeBuffer(this.uniformBuf, 0, uScratch);

        const enc = this.device.createCommandEncoder({ label: `NSR_Tile_${tx}_${ty}` });
        const wgTileX = Math.ceil(tileW / 8);
        const wgTileY = Math.ceil(tileH / 8);

        // Layer 0: Conv3x3(3->64) + PReLU
        const p0 = enc.beginComputePass();
        p0.setPipeline(this.firstPipe);
        p0.setBindGroup(0, bgFirst, [0]);
        p0.dispatchWorkgroups(wgTileX, wgTileY, 1);
        p0.end();

        // Layers 1..16: 16x Conv3x3(64->64) + PReLU ping-pong
        for (let layer = 0; layer < 16; layer++) {
          const pm = enc.beginComputePass();
          pm.setPipeline(this.midPipe);
          pm.setBindGroup(0, (layer & 1) === 0 ? bgMidAtoB : bgMidBtoA, [(layer + 1) * 256]);
          pm.dispatchWorkgroups(wgTileX, wgTileY, 4);
          pm.end();
        }

        // Layer 17: Final Conv3x3(64->12) + DepthToSpace(2x CRD) + Residual Skip -> dstTex
        const pf = enc.beginComputePass();
        pf.setPipeline(this.finalPipe);
        pf.setBindGroup(0, bgFinal, [17 * 256]);
        pf.dispatchWorkgroups(Math.ceil(innerW / 8), Math.ceil(innerH / 8), 1);
        pf.end();

        this.device.queue.submit([enc.finish()]);
        tileCount++;
        // Periodically drain queue on huge 4K textures so UI stays responsive & Windows TDR never trips!
        if ((tileCount & 7) === 0) {
          await this.device.queue.onSubmittedWorkDone();
        }
      }
    }

    await this.device.queue.onSubmittedWorkDone();
    console.info(`[V38 NeuralSR] Upscaled ${srcW}x${srcH} -> ${dstW}x${dstH} (${tileCount} tiles) in ${(performance.now() - t0).toFixed(1)} ms`);
    return dstTex;
  }
}
