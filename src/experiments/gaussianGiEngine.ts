import * as THREE from 'three/webgpu';
import { GAUSSIAN_BYTES, GAUSSIAN_FLOATS, GaussianProxyHierarchy } from '../proxy/meshToGaussianProxy';
import { SceneLightDescriptor } from '../scenes/sceneTypes';
import { WebGPUTimestampProfiler } from '../metrics/gpuTimer';

import relightWGSL from './shaders/relightGaussians.wgsl?raw';
import reduceWGSL from './shaders/reduceLod.wgsl?raw';
import probeTraceWGSL from './shaders/probeMicroTrace.wgsl?raw';
import resolveGiWGSL from './shaders/resolveGi.wgsl?raw';

export interface GaussianGiSettings {
  mode: 'gaussian-probe' | 'gaussian-analytic';
  giGain: number;
  multiBounce: number;
  specGain: number;
  probeStride: number;
  temporalAlpha: number;
  aoRadius: number;
  diskExpand: number;
}

/**
 * Pure WebGPU Compute Engine for our Hierarchical Anisotropic 2D Surfel-Gaussian Light Proxy.
 *
 * Per-frame GPU Pipeline (all timed via WebGPU timestamp-query):
 *   1. Relight L0 Gaussians (direct lights + soft Gaussian shadow blockers + L2 multi-bounce feedback)
 *   2. Reduce LOD L0 -> L1 and L1 -> L2 (area-weighted bottom-up radiance propagation)
 *   3. Screen-Probe Micro-Tracing (64-ray lockstep shared-memory octahedral tracing with thin-wall occlusion)
 *   4. Bilateral Depth/Normal Resolve + Glossy Hemisphere Specular + Motion-Reprojected Temporal Filter
 */
export class GaussianGiEngine {
  private device: GPUDevice;
  public readonly profiler: WebGPUTimestampProfiler;

  private relightPipeline: GPUComputePipeline;
  private reducePipeline: GPUComputePipeline;
  private probePipeline: GPUComputePipeline;
  private resolvePipeline: GPUComputePipeline;

  // Proxy storage buffers
  private l0Buffer: GPUBuffer | null = null;
  private l1Buffer: GPUBuffer | null = null;
  private l2Buffer: GPUBuffer | null = null;
  private lightsBuffer: GPUBuffer;

  // Uniform buffers
  private relightUniformBuf: GPUBuffer;
  private reduceL1UniformBuf: GPUBuffer;
  private reduceL2UniformBuf: GPUBuffer;
  private probeUniformBuf: GPUBuffer;
  private resolveUniformBuf: GPUBuffer;

  // Staging readback for optional visualizer live-radiance refresh
  private l0ReadbackBuf: GPUBuffer | null = null;
  private l0ReadbackInFlight = false;

  // Resolution-dependent textures
  private width = 0;
  private height = 0;
  private probesX = 0;
  private probesY = 0;
  private probeStride = 12;

  private probeAtlasTex: GPUTexture | null = null;
  private probeIrradTex: GPUTexture | null = null;
  private probePosTex: GPUTexture | null = null;
  private probeNormTex: GPUTexture | null = null;

  // Ping-pong temporal GI & Specular output textures + prev worldPos texture
  private giTexPair: [GPUTexture, GPUTexture] | null = null;
  private specTexPair: [GPUTexture, GPUTexture] | null = null;
  private prevWorldPosTex: GPUTexture | null = null;
  private pingIdx = 0;

  // Stable final ExternalTexture wrappers for Three.js TSL composite (we copy current output into them)
  private finalGiTex: GPUTexture | null = null;
  private finalSpecTex: GPUTexture | null = null;
  public giThreeTex: THREE.ExternalTexture | null = null;
  public specThreeTex: THREE.ExternalTexture | null = null;

  private hierarchy: GaussianProxyHierarchy | null = null;
  private prevViewProj = new THREE.Matrix4();
  private hasPrevViewProj = false;
  private frameIndex = 0;
  private forceResetHistory = true;

  constructor(device: GPUDevice) {
    this.device = device;
    this.profiler = new WebGPUTimestampProfiler(device, 10);

    const makePipeline = (label: string, code: string) => {
      const module = device.createShaderModule({ label, code });
      return device.createComputePipeline({
        label,
        layout: 'auto',
        compute: { module, entryPoint: 'main' },
      });
    };

    this.relightPipeline = makePipeline('GaussianRelight', relightWGSL);
    this.reducePipeline = makePipeline('GaussianReduceLOD', reduceWGSL);
    this.probePipeline = makePipeline('GaussianProbeMicroTrace', probeTraceWGSL);
    this.resolvePipeline = makePipeline('GaussianResolveGI', resolveGiWGSL);

    // Up to 8 lights * 32 bytes = 256 bytes
    this.lightsBuffer = device.createBuffer({
      label: 'GaussianLights',
      size: 8 * 32,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    this.relightUniformBuf = device.createBuffer({
      size: 48,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.reduceL1UniformBuf = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.reduceL2UniformBuf = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.probeUniformBuf = device.createBuffer({
      size: 64,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.resolveUniformBuf = device.createBuffer({
      size: 128, // 4*vec4 (64) + mat4x4 (64)
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
  }

  public uploadHierarchy(hierarchy: GaussianProxyHierarchy): void {
    this.hierarchy = hierarchy;
    this.l0Buffer?.destroy();
    this.l1Buffer?.destroy();
    this.l2Buffer?.destroy();
    this.l0ReadbackBuf?.destroy();
    this.l0ReadbackBuf = null;
    this.l0ReadbackInFlight = false;

    const makeStorage = (label: string, data: Float32Array, extraUsage = 0) => {
      const byteSize = Math.max(GAUSSIAN_BYTES, data.byteLength);
      const buf = this.device.createBuffer({
        label,
        size: byteSize,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | extraUsage,
      });
      if (data.byteLength > 0) {
        this.device.queue.writeBuffer(buf, 0, data.buffer, data.byteOffset, data.byteLength);
      }
      return buf;
    };

    this.l0Buffer = makeStorage('GaussiansL0', hierarchy.l0Data, GPUBufferUsage.COPY_SRC);
    this.l1Buffer = makeStorage('GaussiansL1', hierarchy.l1Data);
    this.l2Buffer = makeStorage('GaussiansL2', hierarchy.l2Data);

    this.resetHistory();
    this.frameIndex = 0;
  }

  public resetHistory(): void {
    this.forceResetHistory = true;
    this.hasPrevViewProj = false;
  }

  public ensureTargets(width: number, height: number, stride: number): boolean {
    const pX = Math.max(1, Math.ceil(width / stride));
    const pY = Math.max(1, Math.ceil(height / stride));
    if (
      width === this.width &&
      height === this.height &&
      pX === this.probesX &&
      pY === this.probesY &&
      stride === this.probeStride &&
      this.finalGiTex !== null
    ) {
      return false;
    }

    const resizedFull = width !== this.width || height !== this.height || this.finalGiTex === null;
    this.width = width;
    this.height = height;
    this.probesX = pX;
    this.probesY = pY;
    this.probeStride = stride;

    this.probeAtlasTex?.destroy();
    this.probeIrradTex?.destroy();
    this.probePosTex?.destroy();
    this.probeNormTex?.destroy();

    const makeTex = (label: string, w: number, h: number, usage: GPUTextureUsageFlags) =>
      this.device.createTexture({
        label,
        size: [Math.max(1, w), Math.max(1, h), 1],
        format: 'rgba16float',
        usage,
      });

    const rwUsage =
      GPUTextureUsage.STORAGE_BINDING |
      GPUTextureUsage.TEXTURE_BINDING |
      GPUTextureUsage.COPY_SRC |
      GPUTextureUsage.COPY_DST;

    this.probeAtlasTex = makeTex('ProbeAtlas', pX * 8, pY * 8, rwUsage);
    this.probeIrradTex = makeTex('ProbeIrrad', pX, pY, rwUsage);
    this.probePosTex = makeTex('ProbePos', pX, pY, rwUsage);
    this.probeNormTex = makeTex('ProbeNorm', pX, pY, rwUsage);

    if (resizedFull) {
      this.giTexPair?.[0].destroy();
      this.giTexPair?.[1].destroy();
      this.specTexPair?.[0].destroy();
      this.specTexPair?.[1].destroy();
      this.prevWorldPosTex?.destroy();
      this.finalGiTex?.destroy();
      this.finalSpecTex?.destroy();

      this.giTexPair = [makeTex('GiPing', width, height, rwUsage), makeTex('GiPong', width, height, rwUsage)];
      this.specTexPair = [makeTex('SpecPing', width, height, rwUsage), makeTex('SpecPong', width, height, rwUsage)];
      this.prevWorldPosTex = makeTex('PrevWorldPos', width, height, rwUsage);
      this.finalGiTex = makeTex('FinalGiOut', width, height, GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST);
      this.finalSpecTex = makeTex('FinalSpecOut', width, height, GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST);

      this.giThreeTex = new THREE.ExternalTexture(this.finalGiTex);
      this.giThreeTex.minFilter = THREE.LinearFilter;
      this.giThreeTex.magFilter = THREE.LinearFilter;
      this.giThreeTex.needsUpdate = true;

      this.specThreeTex = new THREE.ExternalTexture(this.finalSpecTex);
      this.specThreeTex.minFilter = THREE.LinearFilter;
      this.specThreeTex.magFilter = THREE.LinearFilter;
      this.specThreeTex.needsUpdate = true;
    }

    this.resetHistory();
    return resizedFull;
  }

  public executeFrame(
    worldPosGPU: GPUTexture,
    worldNormGPU: GPUTexture,
    albedoMetGPU: GPUTexture,
    camera: THREE.PerspectiveCamera,
    lights: SceneLightDescriptor[],
    skyColor: THREE.Color,
    skyIntensity: number,
    settings: GaussianGiSettings
  ): void {
    if (
      !this.hierarchy ||
      this.hierarchy.l0Count === 0 ||
      !this.l0Buffer ||
      !this.l1Buffer ||
      !this.l2Buffer ||
      !this.giTexPair ||
      !this.specTexPair ||
      !this.probeAtlasTex ||
      !this.probeIrradTex ||
      !this.probePosTex ||
      !this.probeNormTex ||
      !this.prevWorldPosTex ||
      !this.finalGiTex ||
      !this.finalSpecTex
    ) {
      return;
    }

    const w = worldPosGPU.width;
    const h = worldPosGPU.height;
    if (w !== this.width || h !== this.height) {
      this.ensureTargets(w, h, settings.probeStride);
    }

    // 1. Upload dynamic scene lights
    const lightData = new Float32Array(8 * 8);
    const numLights = Math.min(8, lights.length);
    const tmpPos = new THREE.Vector3();
    for (let i = 0; i < numLights; i++) {
      const ld = lights[i];
      ld.light.getWorldPosition(tmpPos);
      const o = i * 8;
      if (ld.kind === 'directional') {
        tmpPos.normalize();
        lightData[o + 0] = tmpPos.x;
        lightData[o + 1] = tmpPos.y;
        lightData[o + 2] = tmpPos.z;
        lightData[o + 3] = 1.0;
      } else {
        lightData[o + 0] = tmpPos.x;
        lightData[o + 1] = tmpPos.y;
        lightData[o + 2] = tmpPos.z;
        lightData[o + 3] = 0.0;
      }
      lightData[o + 4] = ld.light.color.r * ld.light.intensity;
      lightData[o + 5] = ld.light.color.g * ld.light.intensity;
      lightData[o + 6] = ld.light.color.b * ld.light.intensity;
      lightData[o + 7] = ld.radius;
    }
    this.device.queue.writeBuffer(this.lightsBuffer, 0, lightData);

    // 2. Upload per-pass uniforms
    const relightBuf = new ArrayBuffer(48);
    const relightU32 = new Uint32Array(relightBuf, 0, 4);
    const relightF32 = new Float32Array(relightBuf, 16, 8);
    relightU32[0] = this.hierarchy.l0Count;
    relightU32[1] = this.hierarchy.l1Count;
    relightU32[2] = this.hierarchy.l2Count;
    relightU32[3] = numLights;
    relightF32[0] = settings.multiBounce;
    relightF32[1] = 0.95; // shadow strength on proxy
    relightF32[2] = skyIntensity;
    relightF32[3] = this.frameIndex;
    relightF32[4] = skyColor.r;
    relightF32[5] = skyColor.g;
    relightF32[6] = skyColor.b;
    relightF32[7] = 0;
    this.device.queue.writeBuffer(this.relightUniformBuf, 0, relightBuf);

    this.device.queue.writeBuffer(
      this.reduceL1UniformBuf,
      0,
      new Uint32Array([this.hierarchy.l1Count, this.hierarchy.l0Count, 0, 0])
    );
    this.device.queue.writeBuffer(
      this.reduceL2UniformBuf,
      0,
      new Uint32Array([this.hierarchy.l2Count, this.hierarchy.l1Count, 0, 0])
    );

    const probeBuf = new ArrayBuffer(64);
    const probeU32 = new Uint32Array(probeBuf, 0, 8);
    const probeF32 = new Float32Array(probeBuf, 32, 8);
    probeU32[0] = this.width;
    probeU32[1] = this.height;
    probeU32[2] = this.probesX;
    probeU32[3] = this.probesY;
    probeU32[4] = this.hierarchy.l1Count;
    probeU32[5] = this.probeStride;
    probeU32[6] = settings.mode === 'gaussian-probe' ? 0 : 1;
    probeU32[7] = this.frameIndex;
    probeF32[0] = settings.aoRadius;
    probeF32[1] = settings.diskExpand;
    probeF32[2] = skyIntensity;
    probeF32[3] = 0;
    probeF32[4] = skyColor.r;
    probeF32[5] = skyColor.g;
    probeF32[6] = skyColor.b;
    probeF32[7] = 0;
    this.device.queue.writeBuffer(this.probeUniformBuf, 0, probeBuf);

    const curViewProj = new THREE.Matrix4().multiplyMatrices(
      camera.projectionMatrix,
      camera.matrixWorldInverse
    );
    if (!this.hasPrevViewProj) {
      this.prevViewProj.copy(curViewProj);
    }

    const resolveBuf = new ArrayBuffer(128);
    const resolveU32 = new Uint32Array(resolveBuf, 0, 8);
    const resolveF32 = new Float32Array(resolveBuf, 32, 24);
    resolveU32[0] = this.width;
    resolveU32[1] = this.height;
    resolveU32[2] = this.probesX;
    resolveU32[3] = this.probesY;
    resolveU32[4] = this.probeStride;
    resolveU32[5] = settings.mode === 'gaussian-probe' ? 0 : 1;
    resolveU32[6] = this.frameIndex;
    resolveU32[7] = this.forceResetHistory ? 1 : 0;

    const camPos = camera.getWorldPosition(tmpPos);
    resolveF32[0] = camPos.x;
    resolveF32[1] = camPos.y;
    resolveF32[2] = camPos.z;
    resolveF32[3] = settings.temporalAlpha;

    const sceneSpan = this.hierarchy.boundsMax.distanceTo(this.hierarchy.boundsMin);
    resolveF32[4] = Math.max(0.035, sceneSpan * 0.008); // adaptive thin-wall plane sigma!
    resolveF32[5] = settings.specGain;
    resolveF32[6] = settings.giGain;
    resolveF32[7] = 0;

    // Column-major 4x4 matrix matches WGSL mat4x4<f32> directly
    const m = this.prevViewProj.elements;
    for (let k = 0; k < 16; k++) resolveF32[8 + k] = m[k];
    this.device.queue.writeBuffer(this.resolveUniformBuf, 0, resolveBuf);

    // 3. Encode all 4 GPU compute passes with exact per-pass timestamp queries
    const readIdx = this.pingIdx;
    const writeIdx = 1 - this.pingIdx;

    const encoder = this.device.createCommandEncoder({ label: 'GaussianGIFrame' });
    this.profiler.beginFrame();

    // Pass 1: Relight L0 Gaussians
    {
      const bg = this.device.createBindGroup({
        layout: this.relightPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.relightUniformBuf } },
          { binding: 1, resource: { buffer: this.l0Buffer } },
          { binding: 2, resource: { buffer: this.l1Buffer } },
          { binding: 3, resource: { buffer: this.l2Buffer } },
          { binding: 4, resource: { buffer: this.lightsBuffer } },
        ],
      });
      const pass = encoder.beginComputePass({
        label: 'RelightL0',
        timestampWrites: this.profiler.timestampWritesFor('1. Proxy Relight + Shadows'),
      });
      pass.setPipeline(this.relightPipeline);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil(this.hierarchy.l0Count / 64));
      pass.end();
    }

    // Pass 2: Reduce L0 -> L1 and L1 -> L2
    {
      const bgL1 = this.device.createBindGroup({
        layout: this.reducePipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.reduceL1UniformBuf } },
          { binding: 1, resource: { buffer: this.l0Buffer } },
          { binding: 2, resource: { buffer: this.l1Buffer } },
        ],
      });
      const bgL2 = this.device.createBindGroup({
        layout: this.reducePipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.reduceL2UniformBuf } },
          { binding: 1, resource: { buffer: this.l1Buffer } },
          { binding: 2, resource: { buffer: this.l2Buffer } },
        ],
      });
      const pass = encoder.beginComputePass({
        label: 'ReduceLOD',
        timestampWrites: this.profiler.timestampWritesFor('2. Hierarchy LOD Reduce'),
      });
      pass.setPipeline(this.reducePipeline);
      pass.setBindGroup(0, bgL1);
      pass.dispatchWorkgroups(Math.ceil(this.hierarchy.l1Count / 64));
      pass.setBindGroup(0, bgL2);
      pass.dispatchWorkgroups(Math.ceil(this.hierarchy.l2Count / 64));
      pass.end();
    }

    // Pass 3: Tile-Streamed Shared-Memory Octahedral Probe Micro-Tracing
    {
      const bg = this.device.createBindGroup({
        layout: this.probePipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.probeUniformBuf } },
          { binding: 1, resource: worldPosGPU.createView() },
          { binding: 2, resource: worldNormGPU.createView() },
          { binding: 3, resource: { buffer: this.l1Buffer } },
          { binding: 4, resource: this.probeAtlasTex.createView() },
          { binding: 5, resource: this.probeIrradTex.createView() },
          { binding: 6, resource: this.probePosTex.createView() },
          { binding: 7, resource: this.probeNormTex.createView() },
        ],
      });
      const pass = encoder.beginComputePass({
        label: 'ProbeMicroTrace',
        timestampWrites: this.profiler.timestampWritesFor('3. Probe Micro-Trace (64-ray)'),
      });
      pass.setPipeline(this.probePipeline);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(this.probesX, this.probesY, 1);
      pass.end();
    }

    // Pass 4: Bilateral Upsample + Glossy Specular + Temporal Filter
    {
      const bg = this.device.createBindGroup({
        layout: this.resolvePipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.resolveUniformBuf } },
          { binding: 1, resource: worldPosGPU.createView() },
          { binding: 2, resource: worldNormGPU.createView() },
          { binding: 3, resource: albedoMetGPU.createView() },
          { binding: 4, resource: this.probeIrradTex.createView() },
          { binding: 5, resource: this.probePosTex.createView() },
          { binding: 6, resource: this.probeNormTex.createView() },
          { binding: 7, resource: this.probeAtlasTex.createView() },
          { binding: 8, resource: this.giTexPair[readIdx].createView() },
          { binding: 9, resource: this.specTexPair[readIdx].createView() },
          { binding: 10, resource: this.prevWorldPosTex.createView() },
          { binding: 11, resource: this.giTexPair[writeIdx].createView() },
          { binding: 12, resource: this.specTexPair[writeIdx].createView() },
        ],
      });
      const pass = encoder.beginComputePass({
        label: 'ResolveGI',
        timestampWrites: this.profiler.timestampWritesFor('4. Bilateral + Spec + Temporal'),
      });
      pass.setPipeline(this.resolvePipeline);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil(this.width / 8), Math.ceil(this.height / 8), 1);
      pass.end();
    }

    // Copy current resolved GI/Spec into stable ExternalTextures + save worldPos for next frame reprojection
    encoder.copyTextureToTexture(
      { texture: this.giTexPair[writeIdx] },
      { texture: this.finalGiTex },
      [this.width, this.height, 1]
    );
    encoder.copyTextureToTexture(
      { texture: this.specTexPair[writeIdx] },
      { texture: this.finalSpecTex },
      [this.width, this.height, 1]
    );
    encoder.copyTextureToTexture(
      { texture: worldPosGPU },
      { texture: this.prevWorldPosTex },
      [this.width, this.height, 1]
    );

    this.profiler.endFrame(encoder);
    this.device.queue.submit([encoder.finish()]);
    this.profiler.submitAndScheduleRead();

    this.pingIdx = writeIdx;
    this.prevViewProj.copy(curViewProj);
    this.hasPrevViewProj = true;
    this.forceResetHistory = false;
    this.frameIndex++;
  }

  /**
   * Async non-blocking readback of live L0 Gaussian outgoing radiance for the 3D Proxy Visualizer.
   */
  public requestL0RadianceReadback(onReady: (rgb: Float32Array) => void): void {
    if (!this.hierarchy || !this.l0Buffer || this.l0ReadbackInFlight) return;
    const count = this.hierarchy.l0Count;
    const byteSize = count * GAUSSIAN_BYTES;
    if (!this.l0ReadbackBuf || this.l0ReadbackBuf.size < byteSize) {
      this.l0ReadbackBuf?.destroy();
      this.l0ReadbackBuf = this.device.createBuffer({
        size: byteSize,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
    }

    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.l0Buffer, 0, this.l0ReadbackBuf, 0, byteSize);
    this.device.queue.submit([enc.finish()]);

    const buf = this.l0ReadbackBuf;
    this.l0ReadbackInFlight = true;
    buf
      .mapAsync(GPUMapMode.READ)
      .then(() => {
        const raw = new Float32Array(buf.getMappedRange(0, byteSize));
        const rgb = new Float32Array(count * 3);
        for (let i = 0; i < count; i++) {
          const o = i * GAUSSIAN_FLOATS;
          rgb[i * 3 + 0] = raw[o + 24];
          rgb[i * 3 + 1] = raw[o + 25];
          rgb[i * 3 + 2] = raw[o + 26];
        }
        buf.unmap();
        this.l0ReadbackInFlight = false;
        onReady(rgb);
      })
      .catch(() => {
        try {
          if (buf.mapState === 'mapped') buf.unmap();
        } catch {
          // ignore
        }
        this.l0ReadbackInFlight = false;
      });
  }

  public dispose(): void {
    this.profiler.dispose();
    this.l0Buffer?.destroy();
    this.l1Buffer?.destroy();
    this.l2Buffer?.destroy();
    this.l0ReadbackBuf?.destroy();
    this.lightsBuffer.destroy();
    this.relightUniformBuf.destroy();
    this.reduceL1UniformBuf.destroy();
    this.reduceL2UniformBuf.destroy();
    this.probeUniformBuf.destroy();
    this.resolveUniformBuf.destroy();
    this.probeAtlasTex?.destroy();
    this.probeIrradTex?.destroy();
    this.probePosTex?.destroy();
    this.probeNormTex?.destroy();
    this.giTexPair?.[0].destroy();
    this.giTexPair?.[1].destroy();
    this.specTexPair?.[0].destroy();
    this.specTexPair?.[1].destroy();
    this.prevWorldPosTex?.destroy();
    this.finalGiTex?.destroy();
    this.finalSpecTex?.destroy();
  }
}
