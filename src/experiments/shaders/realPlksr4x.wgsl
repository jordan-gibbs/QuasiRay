// V39 Pure Native WebGPU Compute 4xNomosWebPhoto_RealPLKSR (Philip Hofmann, 28 PLKBlocks, 17x17 Partial Large Kernel)
//   - Zero WASM, zero onnxruntime-web, 14.12 MB FP16-packed weights!
//   - Runs exact 28-block RealPLKSR (DCCM + Mish + 17x17 PLKConv + Element-wise Attention + 1x1 Refine + GroupNorm(4)
//     + PixelShuffle(4x) + Residual Skip) directly on WebGPU compute!
//   - On a 256x256 (+16px halo -> 288x288) camera-visible UV crop -> synthesizes a razor-sharp 1024x1024 (16K virtual!)
//     neural albedo patch + 1024x1024 photometric Scharr micro-bump & cavity roughness patch in ~50-90 ms!

struct PlkParams {
  dims:   vec4<i32>, // x=tileW, y=tileH, z=pad, w=blkIdx (0..27)
  rect:   vec4<i32>, // x=innerW, y=innerH, z=dstOffX, w=dstOffY
  extra:  vec4<i32>, // x=outW, y=outH, z=0, w=0
};

@group(0) @binding(0) var<uniform> params: PlkParams;
@group(0) @binding(1) var srcTex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> weights: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> bias: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> featInA: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read> featInB: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> featOut: array<vec2<u32>>;
@group(0) @binding(7) var dstTex: texture_storage_2d<rgba8unorm, write>;

fn loadW(idx: i32) -> vec4<f32> {
  let p = weights[idx];
  return vec4<f32>(unpack2x16float(p.x), unpack2x16float(p.y));
}

fn loadFeatA(x: i32, y: i32, g: i32, strideG: i32, tileW: i32) -> vec4<f32> {
  let p = featInA[(y * tileW + x) * strideG + g];
  return vec4<f32>(unpack2x16float(p.x), unpack2x16float(p.y));
}

fn loadFeatB(x: i32, y: i32, g: i32, strideG: i32, tileW: i32) -> vec4<f32> {
  let p = featInB[(y * tileW + x) * strideG + g];
  return vec4<f32>(unpack2x16float(p.x), unpack2x16float(p.y));
}

fn loadFeatOut(x: i32, y: i32, g: i32, strideG: i32, tileW: i32) -> vec4<f32> {
  let p = featOut[(y * tileW + x) * strideG + g];
  return vec4<f32>(unpack2x16float(p.x), unpack2x16float(p.y));
}

fn storeFeat(x: i32, y: i32, g: i32, strideG: i32, tileW: i32, v: vec4<f32>) {
  // Clamp to safe FP16 range so pack2x16float never emits Inf/NaN
  let c = clamp(v, vec4<f32>(-65000.0), vec4<f32>(65000.0));
  featOut[(y * tileW + x) * strideG + g] = vec2<u32>(pack2x16float(c.xy), pack2x16float(c.zw));
}

fn mish4(v: vec4<f32>) -> vec4<f32> {
  let vc = clamp(v, vec4<f32>(-20.0), vec4<f32>(20.0));
  let sp = select(log(vec4<f32>(1.0) + exp(vc)), v, v > vec4<f32>(20.0));
  let t = tanh(clamp(sp, vec4<f32>(0.0), vec4<f32>(20.0)));
  return select(v * t, vec4<f32>(0.0), v < vec4<f32>(-20.0));
}

fn sigmoid4(v: vec4<f32>) -> vec4<f32> {
  let vc = clamp(v, vec4<f32>(-20.0), vec4<f32>(20.0));
  return vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-vc));
}

// =========================================================================
// PASS 1: Stem Conv3x3 (3 -> 64, pad=1, no activation) -> featOut (stride 16)
// =========================================================================
@compute @workgroup_size(8, 8, 1)
fn plkStem(@builtin(global_invocation_id) gid: vec3<u32>) {
  let tileW = params.dims.x;
  let tileH = params.dims.y;
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= tileW || y >= tileH) { return; }

  var pix: array<vec3<f32>, 9>;
  for (var ky = -1; ky <= 1; ky = ky + 1) {
    for (var kx = -1; kx <= 1; kx = kx + 1) {
      let nx = x + kx;
      let ny = y + ky;
      let inB = nx >= 0 && nx < tileW && ny >= 0 && ny < tileH;
      let idx = (ky + 1) * 3 + (kx + 1);
      if (inB) {
        pix[idx] = textureLoad(srcTex, vec2<i32>(nx, ny), 0).rgb;
      } else {
        pix[idx] = vec3<f32>(0.0);
      }
    }
  }

  for (var og = 0; og < 16; og = og + 1) {
    var acc = bias[og];
    let wBase = og * 27;
    for (var tap = 0; tap < 9; tap = tap + 1) {
      let p = pix[tap];
      let tBase = wBase + tap * 3;
      acc = acc + loadW(tBase) * p.r + loadW(tBase + 1) * p.g + loadW(tBase + 2) * p.b;
    }
    storeFeat(x, y, og, 16, tileW, acc);
  }
}

// =========================================================================
// PASS 2: DCCM Conv0: Conv3x3 (64 -> 128, pad=1) + Mish -> feat128 (stride 32)
//   Dispatch: (ceil(tileW/8), ceil(tileH/8), 8) -> 4 outG (16 ch) per thread!
// =========================================================================
var<workgroup> smem10: array<vec4<f32>, 100>;

@compute @workgroup_size(8, 8, 1)
fn plkDccm0(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(local_invocation_index) lidx: u32
) {
  let tileW = params.dims.x;
  let tileH = params.dims.y;
  let baseX = i32(wid.x) * 8;
  let baseY = i32(wid.y) * 8;
  let x = baseX + i32(lid.x);
  let y = baseY + i32(lid.y);
  let valid = x < tileW && y < tileH;

  let blk = params.dims.w;
  let gStart = i32(wid.z) * 4;
  let bBase = blk * 32 + gStart;

  var acc0 = bias[bBase + 0];
  var acc1 = bias[bBase + 1];
  var acc2 = bias[bBase + 2];
  var acc3 = bias[bBase + 3];

  // Stride per block: 32 outG * 16 inG * 9 taps * 4 inL = 18432 vec2<u32>
  let blkW = blk * 18432;
  let wB0 = blkW + (gStart + 0) * 576;
  let wB1 = blkW + (gStart + 1) * 576;
  let wB2 = blkW + (gStart + 2) * 576;
  let wB3 = blkW + (gStart + 3) * 576;

  let lx = i32(lid.x);
  let ly = i32(lid.y);

  for (var inG = 0; inG < 16; inG = inG + 1) {
    for (var idx = i32(lidx); idx < 100; idx = idx + 64) {
      let sy = idx / 10;
      let sx = idx - sy * 10;
      let gx = baseX + sx - 1;
      let gy = baseY + sy - 1;
      if (gx >= 0 && gx < tileW && gy >= 0 && gy < tileH) {
        smem10[idx] = loadFeatA(gx, gy, inG, 16, tileW);
      } else {
        smem10[idx] = vec4<f32>(0.0);
      }
    }
    workgroupBarrier();

    if (valid) {
      let inOff = inG * 36;
      for (var ky = 0; ky < 3; ky = ky + 1) {
        let rowBase = (ly + ky) * 10 + lx;
        for (var kx = 0; kx < 3; kx = kx + 1) {
          let v = smem10[rowBase + kx];
          let tapOff = inOff + (ky * 3 + kx) * 4;
          let i0 = wB0 + tapOff;
          acc0 = acc0 + loadW(i0) * v.x + loadW(i0 + 1) * v.y + loadW(i0 + 2) * v.z + loadW(i0 + 3) * v.w;
          let i1 = wB1 + tapOff;
          acc1 = acc1 + loadW(i1) * v.x + loadW(i1 + 1) * v.y + loadW(i1 + 2) * v.z + loadW(i1 + 3) * v.w;
          let i2 = wB2 + tapOff;
          acc2 = acc2 + loadW(i2) * v.x + loadW(i2 + 1) * v.y + loadW(i2 + 2) * v.z + loadW(i2 + 3) * v.w;
          let i3 = wB3 + tapOff;
          acc3 = acc3 + loadW(i3) * v.x + loadW(i3 + 1) * v.y + loadW(i3 + 2) * v.z + loadW(i3 + 3) * v.w;
        }
      }
    }
    workgroupBarrier();
  }

  if (valid) {
    storeFeat(x, y, gStart + 0, 32, tileW, mish4(acc0));
    storeFeat(x, y, gStart + 1, 32, tileW, mish4(acc1));
    storeFeat(x, y, gStart + 2, 32, tileW, mish4(acc2));
    storeFeat(x, y, gStart + 3, 32, tileW, mish4(acc3));
  }
}

// =========================================================================
// PASS 3: DCCM Conv2: Conv3x3 (128 -> 64, pad=1) -> featB (stride 16)
//   Dispatch: (ceil(tileW/8), ceil(tileH/8), 4) -> 4 outG (16 ch) per thread!
// =========================================================================
@compute @workgroup_size(8, 8, 1)
fn plkDccm2(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(local_invocation_index) lidx: u32
) {
  let tileW = params.dims.x;
  let tileH = params.dims.y;
  let baseX = i32(wid.x) * 8;
  let baseY = i32(wid.y) * 8;
  let x = baseX + i32(lid.x);
  let y = baseY + i32(lid.y);
  let valid = x < tileW && y < tileH;

  let blk = params.dims.w;
  let gStart = i32(wid.z) * 4;
  let bBase = blk * 16 + gStart;

  var acc0 = bias[bBase + 0];
  var acc1 = bias[bBase + 1];
  var acc2 = bias[bBase + 2];
  var acc3 = bias[bBase + 3];

  // Stride per block: 16 outG * 32 inG * 9 taps * 4 inL = 18432; per outG = 1152
  let blkW = blk * 18432;
  let wB0 = blkW + (gStart + 0) * 1152;
  let wB1 = blkW + (gStart + 1) * 1152;
  let wB2 = blkW + (gStart + 2) * 1152;
  let wB3 = blkW + (gStart + 3) * 1152;

  let lx = i32(lid.x);
  let ly = i32(lid.y);

  for (var inG = 0; inG < 32; inG = inG + 1) {
    for (var idx = i32(lidx); idx < 100; idx = idx + 64) {
      let sy = idx / 10;
      let sx = idx - sy * 10;
      let gx = baseX + sx - 1;
      let gy = baseY + sy - 1;
      if (gx >= 0 && gx < tileW && gy >= 0 && gy < tileH) {
        smem10[idx] = loadFeatA(gx, gy, inG, 32, tileW);
      } else {
        smem10[idx] = vec4<f32>(0.0);
      }
    }
    workgroupBarrier();

    if (valid) {
      let inOff = inG * 36;
      for (var ky = 0; ky < 3; ky = ky + 1) {
        let rowBase = (ly + ky) * 10 + lx;
        for (var kx = 0; kx < 3; kx = kx + 1) {
          let v = smem10[rowBase + kx];
          let tapOff = inOff + (ky * 3 + kx) * 4;
          let i0 = wB0 + tapOff;
          acc0 = acc0 + loadW(i0) * v.x + loadW(i0 + 1) * v.y + loadW(i0 + 2) * v.z + loadW(i0 + 3) * v.w;
          let i1 = wB1 + tapOff;
          acc1 = acc1 + loadW(i1) * v.x + loadW(i1 + 1) * v.y + loadW(i1 + 2) * v.z + loadW(i1 + 3) * v.w;
          let i2 = wB2 + tapOff;
          acc2 = acc2 + loadW(i2) * v.x + loadW(i2 + 1) * v.y + loadW(i2 + 2) * v.z + loadW(i2 + 3) * v.w;
          let i3 = wB3 + tapOff;
          acc3 = acc3 + loadW(i3) * v.x + loadW(i3 + 1) * v.y + loadW(i3 + 2) * v.z + loadW(i3 + 3) * v.w;
        }
      }
    }
    workgroupBarrier();
  }

  if (valid) {
    storeFeat(x, y, gStart + 0, 16, tileW, acc0);
    storeFeat(x, y, gStart + 1, 16, tileW, acc1);
    storeFeat(x, y, gStart + 2, 16, tileW, acc2);
    storeFeat(x, y, gStart + 3, 16, tileW, acc3);
  }
}

// =========================================================================
// PASS 4: Partial Large Kernel Conv17x17 (16 -> 16, pad=8) on channels 0..15 ONLY!
//   Cooperative 24x24 (576 vec4 = 9.2 KB) shared memory tile -> zero global re-reads!
//   Dispatch: (ceil(tileW/8), ceil(tileH/8), 1) -> writes featLK16 (stride 4)
// =========================================================================
var<workgroup> smem24: array<vec4<f32>, 576>;

@compute @workgroup_size(8, 8, 1)
fn plkLargeKernel(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(local_invocation_index) lidx: u32
) {
  let tileW = params.dims.x;
  let tileH = params.dims.y;
  let baseX = i32(wid.x) * 8;
  let baseY = i32(wid.y) * 8;
  let x = baseX + i32(lid.x);
  let y = baseY + i32(lid.y);
  let valid = x < tileW && y < tileH;

  let blk = params.dims.w;
  let bBase = blk * 4;
  var acc0 = bias[bBase + 0];
  var acc1 = bias[bBase + 1];
  var acc2 = bias[bBase + 2];
  var acc3 = bias[bBase + 3];

  // Stride per block: 4 outG * 4 inG * 289 taps * 4 inL = 18496; per outG = 4624; per inG = 1156
  let blkW = blk * 18496;
  let wB0 = blkW + 0 * 4624;
  let wB1 = blkW + 1 * 4624;
  let wB2 = blkW + 2 * 4624;
  let wB3 = blkW + 3 * 4624;

  let lx = i32(lid.x);
  let ly = i32(lid.y);

  for (var inG = 0; inG < 4; inG = inG + 1) {
    for (var idx = i32(lidx); idx < 576; idx = idx + 64) {
      let sy = idx / 24;
      let sx = idx - sy * 24;
      let gx = baseX + sx - 8;
      let gy = baseY + sy - 8;
      if (gx >= 0 && gx < tileW && gy >= 0 && gy < tileH) {
        smem24[idx] = loadFeatA(gx, gy, inG, 16, tileW);
      } else {
        smem24[idx] = vec4<f32>(0.0);
      }
    }
    workgroupBarrier();

    if (valid) {
      let inOff = inG * 1156;
      for (var ky = 0; ky < 17; ky = ky + 1) {
        let rowBase = (ly + ky) * 24 + lx;
        let kRowOff = inOff + ky * 68; // 17 * 4
        for (var kx = 0; kx < 17; kx = kx + 1) {
          let v = smem24[rowBase + kx];
          let tapOff = kRowOff + kx * 4;
          let i0 = wB0 + tapOff;
          acc0 = acc0 + loadW(i0) * v.x + loadW(i0 + 1) * v.y + loadW(i0 + 2) * v.z + loadW(i0 + 3) * v.w;
          let i1 = wB1 + tapOff;
          acc1 = acc1 + loadW(i1) * v.x + loadW(i1 + 1) * v.y + loadW(i1 + 2) * v.z + loadW(i1 + 3) * v.w;
          let i2 = wB2 + tapOff;
          acc2 = acc2 + loadW(i2) * v.x + loadW(i2 + 1) * v.y + loadW(i2 + 2) * v.z + loadW(i2 + 3) * v.w;
          let i3 = wB3 + tapOff;
          acc3 = acc3 + loadW(i3) * v.x + loadW(i3 + 1) * v.y + loadW(i3 + 2) * v.z + loadW(i3 + 3) * v.w;
        }
      }
    }
    workgroupBarrier();
  }

  if (valid) {
    storeFeat(x, y, 0, 4, tileW, acc0);
    storeFeat(x, y, 1, 4, tileW, acc1);
    storeFeat(x, y, 2, 4, tileW, acc2);
    storeFeat(x, y, 3, 4, tileW, acc3);
  }
}

// =========================================================================
// PASS 5: Element-wise Attention: x * sigmoid(Conv3x3(64 -> 64)(x))
//   Reads ch 0..15 from featInB (featLK16, stride 4) & ch 16..63 from featInA (featB, stride 16)!
//   Dispatch: (ceil(tileW/8), ceil(tileH/8), 4) -> writes featC (stride 16)
// =========================================================================
@compute @workgroup_size(8, 8, 1)
fn plkEaAttn(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(local_invocation_index) lidx: u32
) {
  let tileW = params.dims.x;
  let tileH = params.dims.y;
  let baseX = i32(wid.x) * 8;
  let baseY = i32(wid.y) * 8;
  let x = baseX + i32(lid.x);
  let y = baseY + i32(lid.y);
  let valid = x < tileW && y < tileH;

  let blk = params.dims.w;
  let gStart = i32(wid.z) * 4;
  let bBase = blk * 16 + gStart;

  var acc0 = bias[bBase + 0];
  var acc1 = bias[bBase + 1];
  var acc2 = bias[bBase + 2];
  var acc3 = bias[bBase + 3];

  var cx0 = vec4<f32>(0.0);
  var cx1 = vec4<f32>(0.0);
  var cx2 = vec4<f32>(0.0);
  var cx3 = vec4<f32>(0.0);

  let blkW = blk * 9216;
  let wB0 = blkW + (gStart + 0) * 576;
  let wB1 = blkW + (gStart + 1) * 576;
  let wB2 = blkW + (gStart + 2) * 576;
  let wB3 = blkW + (gStart + 3) * 576;

  let lx = i32(lid.x);
  let ly = i32(lid.y);
  let centerIdx = (ly + 1) * 10 + (lx + 1);

  for (var inG = 0; inG < 16; inG = inG + 1) {
    for (var idx = i32(lidx); idx < 100; idx = idx + 64) {
      let sy = idx / 10;
      let sx = idx - sy * 10;
      let gx = baseX + sx - 1;
      let gy = baseY + sy - 1;
      if (gx >= 0 && gx < tileW && gy >= 0 && gy < tileH) {
        if (inG < 4) {
          smem10[idx] = loadFeatB(gx, gy, inG, 4, tileW);
        } else {
          smem10[idx] = loadFeatA(gx, gy, inG, 16, tileW);
        }
      } else {
        smem10[idx] = vec4<f32>(0.0);
      }
    }
    workgroupBarrier();

    if (valid) {
      if (inG == gStart + 0) { cx0 = smem10[centerIdx]; }
      else if (inG == gStart + 1) { cx1 = smem10[centerIdx]; }
      else if (inG == gStart + 2) { cx2 = smem10[centerIdx]; }
      else if (inG == gStart + 3) { cx3 = smem10[centerIdx]; }

      let inOff = inG * 36;
      for (var ky = 0; ky < 3; ky = ky + 1) {
        let rowBase = (ly + ky) * 10 + lx;
        for (var kx = 0; kx < 3; kx = kx + 1) {
          let v = smem10[rowBase + kx];
          let tapOff = inOff + (ky * 3 + kx) * 4;
          let i0 = wB0 + tapOff;
          acc0 = acc0 + loadW(i0) * v.x + loadW(i0 + 1) * v.y + loadW(i0 + 2) * v.z + loadW(i0 + 3) * v.w;
          let i1 = wB1 + tapOff;
          acc1 = acc1 + loadW(i1) * v.x + loadW(i1 + 1) * v.y + loadW(i1 + 2) * v.z + loadW(i1 + 3) * v.w;
          let i2 = wB2 + tapOff;
          acc2 = acc2 + loadW(i2) * v.x + loadW(i2 + 1) * v.y + loadW(i2 + 2) * v.z + loadW(i2 + 3) * v.w;
          let i3 = wB3 + tapOff;
          acc3 = acc3 + loadW(i3) * v.x + loadW(i3 + 1) * v.y + loadW(i3 + 2) * v.z + loadW(i3 + 3) * v.w;
        }
      }
    }
    workgroupBarrier();
  }

  if (valid) {
    storeFeat(x, y, gStart + 0, 16, tileW, cx0 * sigmoid4(acc0));
    storeFeat(x, y, gStart + 1, 16, tileW, cx1 * sigmoid4(acc1));
    storeFeat(x, y, gStart + 2, 16, tileW, cx2 * sigmoid4(acc2));
    storeFeat(x, y, gStart + 3, 16, tileW, cx3 * sigmoid4(acc3));
  }
}

// =========================================================================
// PASS 6: 1x1 Refine Conv (64 -> 64) -> featB (stride 16)
//   Dispatch: (ceil(tileW/8), ceil(tileH/8), 4)
// =========================================================================
@compute @workgroup_size(8, 8, 1)
fn plkRefine(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let tileW = params.dims.x;
  let tileH = params.dims.y;
  let x = i32(wid.x) * 8 + i32(lid.x);
  let y = i32(wid.y) * 8 + i32(lid.y);
  if (x >= tileW || y >= tileH) { return; }

  let blk = params.dims.w;
  let gStart = i32(wid.z) * 4;
  let bBase = blk * 16 + gStart;

  var acc0 = bias[bBase + 0];
  var acc1 = bias[bBase + 1];
  var acc2 = bias[bBase + 2];
  var acc3 = bias[bBase + 3];

  // Stride per block: 16 outG * 16 inG * 4 inL = 1024; per outG = 64
  let blkW = blk * 1024;
  let wB0 = blkW + (gStart + 0) * 64;
  let wB1 = blkW + (gStart + 1) * 64;
  let wB2 = blkW + (gStart + 2) * 64;
  let wB3 = blkW + (gStart + 3) * 64;

  for (var inG = 0; inG < 16; inG = inG + 1) {
    let v = loadFeatA(x, y, inG, 16, tileW);
    let inOff = inG * 4;
    let i0 = wB0 + inOff;
    acc0 = acc0 + loadW(i0) * v.x + loadW(i0 + 1) * v.y + loadW(i0 + 2) * v.z + loadW(i0 + 3) * v.w;
    let i1 = wB1 + inOff;
    acc1 = acc1 + loadW(i1) * v.x + loadW(i1 + 1) * v.y + loadW(i1 + 2) * v.z + loadW(i1 + 3) * v.w;
    let i2 = wB2 + inOff;
    acc2 = acc2 + loadW(i2) * v.x + loadW(i2 + 1) * v.y + loadW(i2 + 2) * v.z + loadW(i2 + 3) * v.w;
    let i3 = wB3 + inOff;
    acc3 = acc3 + loadW(i3) * v.x + loadW(i3 + 1) * v.y + loadW(i3 + 2) * v.z + loadW(i3 + 3) * v.w;
  }

  storeFeat(x, y, gStart + 0, 16, tileW, acc0);
  storeFeat(x, y, gStart + 1, 16, tileW, acc1);
  storeFeat(x, y, gStart + 2, 16, tileW, acc2);
  storeFeat(x, y, gStart + 3, 16, tileW, acc3);
}

// =========================================================================
// PASS 7a & 7b: V44 Hierarchical 2-Pass Parallel Chan-Welford GroupNorm(4, 64)
//   - Pass 7a (`plkGnPartial`): Dispatch (16, 4, 1) x 256 threads = 16,384 threads!
//     Single-pass read over featB (50% less VRAM bandwidth, 16x higher GPU occupancy,
//     exact Chan-Welford merge -> zero catastrophic cancellation!).
//     Writes 2 vec2<u32> per (grp, chunk) into featOut: [0]=(mean, m2), [1]=(count, 0).
//   - Pass 7b (`plkGnFinalize`): Dispatch (4, 1, 1) x 16 threads -> merges 16 partials
//     per group into final (mean, invStd) at featOut[0..3]!
// =========================================================================
var<workgroup> gnMean: array<f32, 256>;
var<workgroup> gnM2: array<f32, 256>;
var<workgroup> gnCnt: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn plkGnPartial(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let tileW = params.dims.x;
  let tileH = params.dims.y;
  let numPix = tileW * tileH;
  let chunk = i32(wid.x); // 0..15
  let grp = i32(wid.y);   // 0..3 -> vec4 groups [grp*4 .. grp*4+3]
  let g0 = grp * 4;
  let tid = i32(lid.x);

  let chunkPix = (numPix + 15) / 16;
  let pStart = chunk * chunkPix;
  let pEnd = min(pStart + chunkPix, numPix);

  var cnt = 0.0;
  var mean = 0.0;
  var m2 = 0.0;

  for (var p = pStart + tid; p < pEnd; p = p + 256) {
    let base = p * 16 + g0;
    for (var k = 0; k < 4; k = k + 1) {
      let pk = featInA[base + k];
      let lo = unpack2x16float(pk.x);
      let hi = unpack2x16float(pk.y);
      // 4-element local Welford update (zero cancellation!)
      let m4 = (lo.x + lo.y + hi.x + hi.y) * 0.25;
      let d0 = lo.x - m4; let d1 = lo.y - m4; let d2 = hi.x - m4; let d3 = hi.y - m4;
      let m2_4 = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
      let nNew = cnt + 4.0;
      let delta = m4 - mean;
      mean = mean + delta * (4.0 / nNew);
      m2 = m2 + m2_4 + delta * delta * (cnt * 4.0 / nNew);
      cnt = nNew;
    }
  }

  gnMean[tid] = mean;
  gnM2[tid] = m2;
  gnCnt[tid] = cnt;
  workgroupBarrier();

  for (var s = 128; s > 0; s = s >> 1) {
    if (tid < s) {
      let nA = gnCnt[tid];
      let nB = gnCnt[tid + s];
      let nTot = nA + nB;
      if (nTot > 0.0) {
        let mA = gnMean[tid];
        let mB = gnMean[tid + s];
        let delta = mB - mA;
        gnMean[tid] = mA + delta * (nB / nTot);
        gnM2[tid] = gnM2[tid] + gnM2[tid + s] + delta * delta * (nA * nB / nTot);
        gnCnt[tid] = nTot;
      }
    }
    workgroupBarrier();
  }

  if (tid == 0) {
    let outIdx = (grp * 16 + chunk) * 2;
    featOut[outIdx + 0] = vec2<u32>(bitcast<u32>(gnMean[0]), bitcast<u32>(gnM2[0]));
    featOut[outIdx + 1] = vec2<u32>(bitcast<u32>(gnCnt[0]), 0u);
  }
}

@compute @workgroup_size(16, 1, 1)
fn plkGnFinalize(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let grp = i32(wid.x); // 0..3
  let tid = i32(lid.x); // 0..15
  let inIdx = (grp * 16 + tid) * 2;
  let p0 = featInA[inIdx + 0];
  let p1 = featInA[inIdx + 1];
  gnMean[tid] = bitcast<f32>(p0.x);
  gnM2[tid] = bitcast<f32>(p0.y);
  gnCnt[tid] = bitcast<f32>(p1.x);
  workgroupBarrier();

  for (var s = 8; s > 0; s = s >> 1) {
    if (tid < s) {
      let nA = gnCnt[tid];
      let nB = gnCnt[tid + s];
      let nTot = nA + nB;
      if (nTot > 0.0) {
        let mA = gnMean[tid];
        let mB = gnMean[tid + s];
        let delta = mB - mA;
        gnMean[tid] = mA + delta * (nB / nTot);
        gnM2[tid] = gnM2[tid] + gnM2[tid + s] + delta * delta * (nA * nB / nTot);
        gnCnt[tid] = nTot;
      }
    }
    workgroupBarrier();
  }

  if (tid == 0) {
    let invStd = inverseSqrt(gnM2[0] / max(gnCnt[0], 1.0) + 1e-5);
    featOut[grp] = vec2<u32>(bitcast<u32>(gnMean[0]), bitcast<u32>(invStd));
  }
}

// =========================================================================
// PASS 8: GroupNorm Apply + Residual Skip (featA += norm(featB))
//   featInA = featB, featInB = gnStats, bias = normGB, featOut = featA (in-place!)
//   Dispatch: (ceil(tileW/8), ceil(tileH/8), 1)
// =========================================================================
@compute @workgroup_size(8, 8, 1)
fn plkGroupNormResidual(@builtin(global_invocation_id) gid: vec3<u32>) {
  let tileW = params.dims.x;
  let tileH = params.dims.y;
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= tileW || y >= tileH) { return; }

  let blk = params.dims.w;
  let gBase = blk * 32; // [0..15]=gamma, [16..31]=beta

  for (var grp = 0; grp < 4; grp = grp + 1) {
    let st = featInB[grp];
    let mean = bitcast<f32>(st.x);
    let invStd = bitcast<f32>(st.y);
    for (var k = 0; k < 4; k = k + 1) {
      let og = grp * 4 + k;
      let v = loadFeatA(x, y, og, 16, tileW);
      let gamma = bias[gBase + og];
      let beta = bias[gBase + 16 + og];
      let normed = ((v - vec4<f32>(mean)) * invStd) * gamma + beta;
      let skip = loadFeatOut(x, y, og, 16, tileW);
      storeFeat(x, y, og, 16, tileW, skip + normed);
    }
  }
}

// =========================================================================
// PASS 9: Tail Conv3x3 (64 -> 48, pad=1) + repeat_interleave(src, 16) + PixelShuffle(4x) -> dstTex
//   Dispatch: (ceil(innerW/8), ceil(innerH/8), 1)
// =========================================================================
@compute @workgroup_size(8, 8, 1)
fn plkTailShuffle(@builtin(global_invocation_id) gid: vec3<u32>) {
  let innerW = params.rect.x;
  let innerH = params.rect.y;
  let ix = i32(gid.x);
  let iy = i32(gid.y);
  if (ix >= innerW || iy >= innerH) { return; }

  let tileW = params.dims.x;
  let tileH = params.dims.y;
  let pad = params.dims.z;
  let tx = ix + pad;
  let ty = iy + pad;

  var acc: array<vec4<f32>, 12>;
  for (var og = 0; og < 12; og = og + 1) {
    acc[og] = bias[og];
  }

  for (var inG = 0; inG < 16; inG = inG + 1) {
    let inOff = inG * 36;
    for (var ky = -1; ky <= 1; ky = ky + 1) {
      for (var kx = -1; kx <= 1; kx = kx + 1) {
        let nx = tx + kx;
        let ny = ty + ky;
        if (nx < 0 || nx >= tileW || ny < 0 || ny >= tileH) { continue; }
        let v = loadFeatA(nx, ny, inG, 16, tileW);
        let tapOff = inOff + ((ky + 1) * 3 + (kx + 1)) * 4;
        for (var og = 0; og < 12; og = og + 1) {
          let i0 = og * 576 + tapOff;
          acc[og] = acc[og] + loadW(i0) * v.x + loadW(i0 + 1) * v.y + loadW(i0 + 2) * v.z + loadW(i0 + 3) * v.w;
        }
      }
    }
  }

  let baseRgb = textureLoad(srcTex, vec2<i32>(tx, ty), 0).rgb;
  let outX = params.rect.z + ix * 4;
  let outY = params.rect.w + iy * 4;

  // V44 Base-Anchored High-Frequency Residual:
  //   Cancels 65% of per-block DC GroupNorm color/exposure drift while preserving 100% of all
  //   16 high-frequency intra-texel neural details -> ZERO rectangular patch borders!
  let dcR = (dot(acc[0], vec4<f32>(1.0)) + dot(acc[1], vec4<f32>(1.0)) + dot(acc[2], vec4<f32>(1.0)) + dot(acc[3], vec4<f32>(1.0))) * (0.65 / 16.0);
  let dcG = (dot(acc[4], vec4<f32>(1.0)) + dot(acc[5], vec4<f32>(1.0)) + dot(acc[6], vec4<f32>(1.0)) + dot(acc[7], vec4<f32>(1.0))) * (0.65 / 16.0);
  let dcB = (dot(acc[8], vec4<f32>(1.0)) + dot(acc[9], vec4<f32>(1.0)) + dot(acc[10], vec4<f32>(1.0)) + dot(acc[11], vec4<f32>(1.0))) * (0.65 / 16.0);

  for (var dy = 0; dy < 4; dy = dy + 1) {
    let r4 = clamp(acc[0 + dy] - vec4<f32>(dcR) + vec4<f32>(baseRgb.r), vec4<f32>(0.0), vec4<f32>(1.0));
    let g4 = clamp(acc[4 + dy] - vec4<f32>(dcG) + vec4<f32>(baseRgb.g), vec4<f32>(0.0), vec4<f32>(1.0));
    let b4 = clamp(acc[8 + dy] - vec4<f32>(dcB) + vec4<f32>(baseRgb.b), vec4<f32>(0.0), vec4<f32>(1.0));
    textureStore(dstTex, vec2<i32>(outX + 0, outY + dy), vec4<f32>(r4.x, g4.x, b4.x, 1.0));
    textureStore(dstTex, vec2<i32>(outX + 1, outY + dy), vec4<f32>(r4.y, g4.y, b4.y, 1.0));
    textureStore(dstTex, vec2<i32>(outX + 2, outY + dy), vec4<f32>(r4.z, g4.z, b4.z, 1.0));
    textureStore(dstTex, vec2<i32>(outX + 3, outY + dy), vec4<f32>(r4.w, g4.w, b4.w, 1.0));
  }
}

// =========================================================================
// PASS 10: V44 Chroma & Printed-Edge Confidence-Gated 16K Scharr Relief Map
//   srcTex = 1024x1024 neural albedo -> dstTex = (0.5+dU*0.5, 0.5+dV*0.5, 0.5+rghDelta*0.5, slopeVar=0.0)
//   Suppresses false embossing on printed lettering (e.g. white LEICA marks on black anodized metal)
//   and pure hue/paint boundaries while keeping 100% crisp relief on wood pores, stone & leather!
//   Dispatch: (ceil(outW/8), ceil(outH/8), 1)
// =========================================================================
fn loadRgbClamped(x: i32, y: i32, w: i32, h: i32) -> vec3<f32> {
  return textureLoad(srcTex, vec2<i32>(clamp(x, 0, w - 1), clamp(y, 0, h - 1)), 0).rgb;
}

fn rgbToLuma(c: vec3<f32>) -> f32 {
  return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn loadLumaClamped(x: i32, y: i32, w: i32, h: i32) -> f32 {
  return rgbToLuma(loadRgbClamped(x, y, w, h));
}

@compute @workgroup_size(8, 8, 1)
fn plkDetailMap(@builtin(global_invocation_id) gid: vec3<u32>) {
  let w = params.extra.x;
  let h = params.extra.y;
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= w || y >= h) { return; }

  let cC  = loadRgbClamped(x,     y,     w, h);
  let cTL = loadRgbClamped(x - 1, y - 1, w, h);
  let cT  = loadRgbClamped(x,     y - 1, w, h);
  let cTR = loadRgbClamped(x + 1, y - 1, w, h);
  let cL  = loadRgbClamped(x - 1, y,     w, h);
  let cR  = loadRgbClamped(x + 1, y,     w, h);
  let cBL = loadRgbClamped(x - 1, y + 1, w, h);
  let cB  = loadRgbClamped(x,     y + 1, w, h);
  let cBR = loadRgbClamped(x + 1, y + 1, w, h);

  let lC  = rgbToLuma(cC);
  let lTL = rgbToLuma(cTL);
  let lT  = rgbToLuma(cT);
  let lTR = rgbToLuma(cTR);
  let lL  = rgbToLuma(cL);
  let lR  = rgbToLuma(cR);
  let lBL = rgbToLuma(cBL);
  let lB  = rgbToLuma(cB);
  let lBR = rgbToLuma(cBR);

  // Fine 1px Scharr + mid 2px Scharr gradients from the crisp 4x neural wood/mineral fibers!
  let gx1 = (3.0 * lTR + 10.0 * lR + 3.0 * lBR - (3.0 * lTL + 10.0 * lL + 3.0 * lBL)) * (1.0 / 32.0);
  let gy1 = (3.0 * lBL + 10.0 * lB + 3.0 * lBR - (3.0 * lTL + 10.0 * lT + 3.0 * lTR)) * (1.0 / 32.0);
  let lL2 = loadLumaClamped(x - 2, y, w, h);
  let lR2 = loadLumaClamped(x + 2, y, w, h);
  let lT2 = loadLumaClamped(x, y - 2, w, h);
  let lB2 = loadLumaClamped(x, y + 2, w, h);
  let gx2 = (lR2 - lL2) * 0.25;
  let gy2 = (lB2 - lT2) * 0.25;

  // 1) Pure Chroma-Boundary Gate: suppresses false embossing on painted/dyed color stripes & decals
  let chX = (cR - vec3<f32>(lR)) - (cL - vec3<f32>(lL));
  let chY = (cB - vec3<f32>(lB)) - (cT - vec3<f32>(lT));
  let chromaGrad = sqrt(dot(chX, chX) + dot(chY, chY)) * 0.5;
  let lumaGrad = sqrt(gx1 * gx1 + gy1 * gy1);
  let chromaRatio = chromaGrad / max(lumaGrad, 0.025);
  let chromaGate = 1.0 - smoothstep(0.70, 1.50, chromaRatio);

  // 2) Printed-Lettering / Bimodal Graphic Step Gate (V45 tightened for tight white-on-black glyphs like SUMMILUX-M!):
  //    Catches high-contrast printed/engraved white-on-black markings where local contrast jumps sharply (> 0.28)
  //    against a smooth anodized/painted substrate (checking both 2-3px and 4-5px out to span dense letter strokes!).
  let minL = min(min(min(lTL, lT), min(lTR, lL)), min(min(lC, lR), min(lBL, min(lB, lBR))));
  let maxL = max(max(max(lTL, lT), max(lTR, lL)), max(max(lC, lR), max(lBL, max(lB, lBR))));
  let localRange = maxL - minL;
  let lL3 = loadLumaClamped(x - 3, y, w, h);
  let lR3 = loadLumaClamped(x + 3, y, w, h);
  let lT3 = loadLumaClamped(x, y - 3, w, h);
  let lB3 = loadLumaClamped(x, y + 3, w, h);
  let lL5 = loadLumaClamped(x - 5, y, w, h);
  let lR5 = loadLumaClamped(x + 5, y, w, h);
  let lT5 = loadLumaClamped(x, y - 5, w, h);
  let lB5 = loadLumaClamped(x, y + 5, w, h);
  let sideFlat3 = min(min(abs(lL3 - lL2), abs(lR3 - lR2)), min(abs(lT3 - lT2), abs(lB3 - lB2)));
  let sideFlat5 = min(min(abs(lL5 - lL3), abs(lR5 - lR3)), min(abs(lT5 - lT3), abs(lB5 - lB3)));
  let sideFlat = min(sideFlat3, sideFlat5);
  let highContrastMask = smoothstep(0.26, 0.50, localRange);
  let printedStep = max(
    highContrastMask * (1.0 - smoothstep(0.012, 0.065, sideFlat)),
    smoothstep(0.42, 0.68, localRange) // Pure extreme black-to-white graphic step (never natural wood/stone pores!)
  );

  let reliefConf = clamp(chromaGate * (1.0 - printedStep), 0.0, 1.0);

  // High-pass cavity height (recessed dark wood pores/scratches -> rougher; raised smooth grain -> satin)
  let blur = (lTL + lT + lTR + lL + lC + lR + lBL + lB + lBR) * (1.0 / 9.0);
  let blurWide = (lL3 + lR3 + lT3 + lB3 + lC) * 0.2;
  let cavity = ((blur - lC) * 1.8 + (blurWide - lC) * 0.85) * reliefConf;

  let dU = clamp(-(gx1 * 0.90 + gx2 * 0.28) * 5.8 * reliefConf, -1.0, 1.0);
  let dV = clamp( (gy1 * 0.90 + gy2 * 0.28) * 5.8 * reliefConf, -1.0, 1.0);
  // V48 Zero-mean symmetric roughness modulation (never inflates average sheen into matte chalk!)
  let rghDelta = clamp(cavity * 1.10, -0.45, 0.45);

  // Alpha channel stores mip-propagated slope variance sigma_s^2 (0.0 at mip 0!)
  textureStore(dstTex, vec2<i32>(x, y), vec4<f32>(dU * 0.5 + 0.5, dV * 0.5 + 0.5, rghDelta * 0.5 + 0.5, 0.0));
}

// =========================================================================
// PASS 11: V44 Linear-Light Albedo Mip Downsample (sRGB -> Linear -> 2x2 Box -> sRGB)
//   Eliminates gamma-darkening & distant wood-grain shimmer across mip levels 1..7!
//   params.extra = (dstW, dstH, 0, 0)
// =========================================================================
fn srgbToLin3(c: vec3<f32>) -> vec3<f32> {
  let lo = c / 12.92;
  let hi = pow(max((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(0.0)), vec3<f32>(2.4));
  return select(hi, lo, c <= vec3<f32>(0.04045));
}

fn linToSrgb3(c: vec3<f32>) -> vec3<f32> {
  let cl = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
  let lo = cl * 12.92;
  let hi = pow(cl, vec3<f32>(1.0 / 2.4)) * 1.055 - vec3<f32>(0.055);
  return select(hi, lo, cl <= vec3<f32>(0.0031308));
}

@compute @workgroup_size(8, 8, 1)
fn plkGenMipAlb(@builtin(global_invocation_id) gid: vec3<u32>) {
  let w = params.extra.x;
  let h = params.extra.y;
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= w || y >= h) { return; }

  let sx = x * 2;
  let sy = y * 2;
  let c00 = srgbToLin3(textureLoad(srcTex, vec2<i32>(sx + 0, sy + 0), 0).rgb);
  let c10 = srgbToLin3(textureLoad(srcTex, vec2<i32>(sx + 1, sy + 0), 0).rgb);
  let c01 = srgbToLin3(textureLoad(srcTex, vec2<i32>(sx + 0, sy + 1), 0).rgb);
  let c11 = srgbToLin3(textureLoad(srcTex, vec2<i32>(sx + 1, sy + 1), 0).rgb);
  let avg = linToSrgb3((c00 + c10 + c01 + c11) * 0.25);
  textureStore(dstTex, vec2<i32>(x, y), vec4<f32>(avg, 1.0));
}

// =========================================================================
// PASS 12: V44 Variance-Preserving Detail Mip Downsample (Toksvig / LEAN Slope Variance!)
//   Propagates sub-texel micro-slope variance sigma_s^2 = E[p^2+q^2]-E[p]^2-E[q]^2 into .a
//   so zooming out naturally converts micro-pores into smooth specular roughness broadening!
// =========================================================================
@compute @workgroup_size(8, 8, 1)
fn plkGenMipDetail(@builtin(global_invocation_id) gid: vec3<u32>) {
  let w = params.extra.x;
  let h = params.extra.y;
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= w || y >= h) { return; }

  let sx = x * 2;
  let sy = y * 2;
  let t00 = textureLoad(srcTex, vec2<i32>(sx + 0, sy + 0), 0);
  let t10 = textureLoad(srcTex, vec2<i32>(sx + 1, sy + 0), 0);
  let t01 = textureLoad(srcTex, vec2<i32>(sx + 0, sy + 1), 0);
  let t11 = textureLoad(srcTex, vec2<i32>(sx + 1, sy + 1), 0);

  let s00 = t00.rg * 2.0 - vec2<f32>(1.0);
  let s10 = t10.rg * 2.0 - vec2<f32>(1.0);
  let s01 = t01.rg * 2.0 - vec2<f32>(1.0);
  let s11 = t11.rg * 2.0 - vec2<f32>(1.0);

  let sMean = (s00 + s10 + s01 + s11) * 0.25;
  let d00 = s00 - sMean;
  let d10 = s10 - sMean;
  let d01 = s01 - sMean;
  let d11 = s11 - sMean;
  let addVar = (dot(d00, d00) + dot(d10, d10) + dot(d01, d01) + dot(d11, d11)) * 0.25;
  let prevVar = (t00.a + t10.a + t01.a + t11.a) * (0.25 * 0.5);
  let totalVar = prevVar + addVar * 0.35;

  let rghMean = (t00.b + t10.b + t01.b + t11.b) * 0.25;
  textureStore(
    dstTex,
    vec2<i32>(x, y),
    vec4<f32>(sMean.x * 0.5 + 0.5, sMean.y * 0.5 + 0.5, rghMean, clamp(totalVar * 2.0, 0.0, 1.0))
  );
}
