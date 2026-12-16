/**
 * Pure WebGPU compute downsampler & async readback for exact linear HDR / ACES image evaluation.
 * Avoids unreliable ctx2d.drawImage(webgpuCanvas) swapchain reads and zero-copy validates cleanly.
 */

const DOWNSAMPLE_WGSL = /* wgsl */ `
struct Params {
  dstW: u32,
  dstH: u32,
  applyAces: u32,
  flipY: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var srcTex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> outBuf: array<vec4<f32>>;

fn acesTonemap(xIn: vec3<f32>) -> vec3<f32> {
  let x = max(xIn, vec3<f32>(0.0));
  let a = 2.51;
  let b = 0.03;
  let c = 2.43;
  let d = 0.59;
  let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.dstW || gid.y >= params.dstH) { return; }
  let dims = textureDimensions(srcTex);
  let u = (f32(gid.x) + 0.5) / f32(params.dstW);
  let vRaw = (f32(gid.y) + 0.5) / f32(params.dstH);
  let v = select(vRaw, 1.0 - vRaw, params.flipY != 0u);

  // 2x2 box filter around target texel to reduce aliasing
  let cx = clamp(i32(u * f32(dims.x)), 0, i32(dims.x) - 1);
  let cy = clamp(i32(v * f32(dims.y)), 0, i32(dims.y) - 1);
  let cx1 = min(cx + 1, i32(dims.x) - 1);
  let cy1 = min(cy + 1, i32(dims.y) - 1);

  let c00 = textureLoad(srcTex, vec2<i32>(cx, cy), 0).rgb;
  let c10 = textureLoad(srcTex, vec2<i32>(cx1, cy), 0).rgb;
  let c01 = textureLoad(srcTex, vec2<i32>(cx, cy1), 0).rgb;
  let c11 = textureLoad(srcTex, vec2<i32>(cx1, cy1), 0).rgb;
  var col = (c00 + c10 + c01 + c11) * 0.25;

  if (params.applyAces != 0u) {
    col = acesTonemap(col);
  }
  outBuf[gid.y * params.dstW + gid.x] = vec4<f32>(col, 1.0);
}
`;

export class GpuMetricReadback {
  private device: GPUDevice;
  private pipeline: GPUComputePipeline;
  private uniformBuf: GPUBuffer;
  private storageBuf: GPUBuffer;
  private readBuf: GPUBuffer;
  private inFlight = false;
  public readonly width: number;
  public readonly height: number;
  private readonly byteSize: number;

  constructor(device: GPUDevice, width = 256, height = 144) {
    this.device = device;
    this.width = width;
    this.height = height;
    this.byteSize = width * height * 16; // vec4<f32> per pixel

    const module = device.createShaderModule({ label: 'MetricDownsample', code: DOWNSAMPLE_WGSL });
    this.pipeline = device.createComputePipeline({
      label: 'MetricDownsample',
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    });

    this.uniformBuf = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.storageBuf = device.createBuffer({
      size: this.byteSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    this.readBuf = device.createBuffer({
      size: this.byteSize,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
  }

  /**
   * Reads a GPUTexture into a downsampled [width * height * 3] Float32Array (RGB).
   * Returns null if a previous async readback is still in flight (non-blocking!).
   */
  public async readRGB(
    srcTexture: GPUTexture,
    applyAces = true,
    flipY = false
  ): Promise<Float32Array | null> {
    if (this.inFlight || this.readBuf.mapState !== 'unmapped') return null;
    this.inFlight = true;

    try {
      this.device.queue.writeBuffer(
        this.uniformBuf,
        0,
        new Uint32Array([this.width, this.height, applyAces ? 1 : 0, flipY ? 1 : 0])
      );

      const bg = this.device.createBindGroup({
        layout: this.pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuf } },
          { binding: 1, resource: srcTexture.createView() },
          { binding: 2, resource: { buffer: this.storageBuf } },
        ],
      });

      const enc = this.device.createCommandEncoder({ label: 'MetricReadback' });
      const pass = enc.beginComputePass();
      pass.setPipeline(this.pipeline);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil(this.width / 8), Math.ceil(this.height / 8), 1);
      pass.end();
      enc.copyBufferToBuffer(this.storageBuf, 0, this.readBuf, 0, this.byteSize);
      this.device.queue.submit([enc.finish()]);

      await this.readBuf.mapAsync(GPUMapMode.READ);
      const mapped = new Float32Array(this.readBuf.getMappedRange(0, this.byteSize));
      const n = this.width * this.height;
      const rgb = new Float32Array(n * 3);
      for (let i = 0; i < n; i++) {
        rgb[i * 3 + 0] = mapped[i * 4 + 0];
        rgb[i * 3 + 1] = mapped[i * 4 + 1];
        rgb[i * 3 + 2] = mapped[i * 4 + 2];
      }
      this.readBuf.unmap();
      return rgb;
    } catch {
      try {
        if ((this.readBuf.mapState as string) === 'mapped') this.readBuf.unmap();
      } catch {
        // ignore
      }
      return null;
    } finally {
      this.inFlight = false;
    }
  }

  public dispose(): void {
    this.uniformBuf.destroy();
    this.storageBuf.destroy();
    this.readBuf.destroy();
  }
}
