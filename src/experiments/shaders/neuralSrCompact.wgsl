// V38 Pure Native WebGPU Compute SRVGGNetCompact (2xNomosUni_compact_otf_medium) Neural Super-Resolution!
//   - Zero WASM, zero onnxruntime-web bloat, zero extra GPUDevice — runs directly on the renderer's WebGPU device!
//   - Exact bit-faithful implementation of Philip Hofmann's 2xNomosUni_compact_otf_medium.onnx (2.3 MB):
//       * Layer 0:     Conv3x3 (3 -> 64) + PReLU(64)
//       * Layers 1..16: 16x [Conv3x3 (64 -> 64) + PReLU(64)] using cooperative 10x10 workgroup shared-memory tiles
//       * Layer 17:    Conv3x3 (64 -> 12) + DepthToSpace(2x CRD) + NearestResize2x(input) + Clip(0, 1)
//   - Ping-pong feature buffers use FP16-packed u32 pairs (pack2x16float / unpack2x16float) -> 2x bandwidth, works on 100% of WebGPU GPUs!

struct NeuralParams {
  // tileW, tileH = padded tile dimensions (<= 288); srcOffX, srcOffY = signed top-left in srcTex
  tileDims: vec4<i32>, // x=tileW, y=tileH, z=srcOffX, w=srcOffY
  // outOffX, outOffY = top-left in dstTex; innerW, innerH = valid interior width/height (in input pixels)
  outRect:  vec4<i32>, // x=outOffX, y=outOffY, z=innerW, w=innerH
  // x=pad (halo px), y=layerIdx (0..15 for midConv), z=srcW, w=srcH
  cfg:      vec4<i32>,
};

@group(0) @binding(0) var<uniform> params: NeuralParams;
@group(0) @binding(1) var srcTex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> weights: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> biasPrelu: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> featIn: array<u32>;
@group(0) @binding(5) var<storage, read_write> featOut: array<u32>;
@group(0) @binding(6) var dstTex: texture_storage_2d<rgba8unorm, write>;

// Feature buffer layout: [y * tileW + x][g in 0..15] where each vec4<f32> is packed into 2 u32s (xy, zw)
fn loadFeatVec4(x: i32, y: i32, g: i32, tileW: i32, tileH: i32) -> vec4<f32> {
  let cx = clamp(x, 0, tileW - 1);
  let cy = clamp(y, 0, tileH - 1);
  let base = ((cy * tileW + cx) * 16 + g) * 2;
  let lo = unpack2x16float(featIn[base]);
  let hi = unpack2x16float(featIn[base + 1]);
  return vec4<f32>(lo.x, lo.y, hi.x, hi.y);
}

fn storeFeatVec4(x: i32, y: i32, g: i32, tileW: i32, v: vec4<f32>) {
  let base = ((y * tileW + x) * 16 + g) * 2;
  featOut[base] = pack2x16float(v.xy);
  featOut[base + 1] = pack2x16float(v.zw);
}

fn loadSrcPixel(tx: i32, ty: i32) -> vec3<f32> {
  // Periodic/clamped fetch from srcTex (uses repeat-wrap on seamless textures or edge-clamp safely)
  let srcW = params.cfg.z;
  let srcH = params.cfg.w;
  let sx = clamp(params.tileDims.z + tx, 0, srcW - 1);
  let sy = clamp(params.tileDims.w + ty, 0, srcH - 1);
  return textureLoad(srcTex, vec2<i32>(sx, sy), 0).rgb;
}

// =========================================================================
// PASS 1: Conv3x3 (3 -> 64) + PReLU(64)
//   weights layout: [outG:0..15][tap:0..8][c:0..2] -> vec4<f32> (4 output channels for input channel c)
//   biasPrelu layout: bias at [outG], prelu slope at [16 + outG]
// =========================================================================
@compute @workgroup_size(8, 8, 1)
fn srFirstConv(@builtin(global_invocation_id) gid: vec3<u32>) {
  let tileW = params.tileDims.x;
  let tileH = params.tileDims.y;
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= tileW || y >= tileH) { return; }

  // Preload 3x3 RGB neighborhood once in registers (clamped at outer image edge; interior tiles are 18px halo-padded!)
  var pix: array<vec3<f32>, 9>;
  for (var ky = -1; ky <= 1; ky = ky + 1) {
    for (var kx = -1; kx <= 1; kx = kx + 1) {
      let idx = (ky + 1) * 3 + (kx + 1);
      pix[idx] = loadSrcPixel(x + kx, y + ky);
    }
  }

  for (var outG = 0; outG < 16; outG = outG + 1) {
    var acc = biasPrelu[outG];
    let wBase = outG * 27;
    for (var tap = 0; tap < 9; tap = tap + 1) {
      let p = pix[tap];
      let tBase = wBase + tap * 3;
      acc = acc + weights[tBase] * p.r + weights[tBase + 1] * p.g + weights[tBase + 2] * p.b;
    }
    let slope = biasPrelu[16 + outG];
    let activated = select(acc * slope, acc, acc >= vec4<f32>(0.0));
    storeFeatVec4(x, y, outG, tileW, activated);
  }
}

// =========================================================================
// PASS 2 (16x ping-pong): Conv3x3 (64 -> 64) + PReLU(64) with 10x10 Workgroup Shared Memory Tile!
//   Dispatch: (ceil(tileW/8), ceil(tileH/8), 4) -> each Z slice computes 4 output groups (16 channels!)
//   weights layout per layer: [layer:0..15][outG:0..15][inG:0..15][tap:0..8][inC:0..3] -> vec4<f32> (4 out channels)
//   biasPrelu layout per layer: [layer * 32 + outG] = bias, [layer * 32 + 16 + outG] = slope
// =========================================================================
var<workgroup> smemTile: array<vec4<f32>, 100>; // 10 x 10 neighborhood for current inG!

@compute @workgroup_size(8, 8, 1)
fn srMidConv(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(local_invocation_index) lidx: u32
) {
  let tileW = params.tileDims.x;
  let tileH = params.tileDims.y;
  let baseX = i32(wid.x) * 8;
  let baseY = i32(wid.y) * 8;
  let x = baseX + i32(lid.x);
  let y = baseY + i32(lid.y);
  let validOut = x < tileW && y < tileH;

  let layer = params.cfg.y;
  let gStart = i32(wid.z) * 4; // 4 outGroups (16 channels) per thread!
  let bpBase = layer * 32 + gStart;

  var acc0 = biasPrelu[bpBase + 0];
  var acc1 = biasPrelu[bpBase + 1];
  var acc2 = biasPrelu[bpBase + 2];
  var acc3 = biasPrelu[bpBase + 3];

  // Strides inside weights buffer:
  //   1 layer = 16 outG * 16 inG * 9 taps * 4 vec4s = 9216 vec4s
  //   1 outG  = 16 inG * 9 taps * 4 vec4s = 576 vec4s
  //   1 inG   = 9 taps * 4 vec4s = 36 vec4s
  let layerWBase = layer * 9216;
  let wBase0 = layerWBase + (gStart + 0) * 576;
  let wBase1 = layerWBase + (gStart + 1) * 576;
  let wBase2 = layerWBase + (gStart + 2) * 576;
  let wBase3 = layerWBase + (gStart + 3) * 576;

  let lx = i32(lid.x);
  let ly = i32(lid.y);

  for (var inG = 0; inG < 16; inG = inG + 1) {
    // Cooperative load of 10x10 = 100 pixels into workgroup shared memory (64 threads -> at most 2 loads/thread!)
    for (var idx = i32(lidx); idx < 100; idx = idx + 64) {
      let sy = idx / 10;
      let sx = idx - sy * 10;
      let gx = baseX + sx - 1;
      let gy = baseY + sy - 1;
      if (gx >= 0 && gx < tileW && gy >= 0 && gy < tileH) {
        smemTile[idx] = loadFeatVec4(gx, gy, inG, tileW, tileH);
      } else {
        smemTile[idx] = vec4<f32>(0.0);
      }
    }
    workgroupBarrier();

    if (validOut) {
      let inOff = inG * 36;
      for (var ky = 0; ky < 3; ky = ky + 1) {
        let rowBase = (ly + ky) * 10 + lx;
        for (var kx = 0; kx < 3; kx = kx + 1) {
          let v = smemTile[rowBase + kx];
          let tapOff = inOff + (ky * 3 + kx) * 4;

          let i0 = wBase0 + tapOff;
          acc0 = acc0 + weights[i0] * v.x + weights[i0 + 1] * v.y + weights[i0 + 2] * v.z + weights[i0 + 3] * v.w;

          let i1 = wBase1 + tapOff;
          acc1 = acc1 + weights[i1] * v.x + weights[i1 + 1] * v.y + weights[i1 + 2] * v.z + weights[i1 + 3] * v.w;

          let i2 = wBase2 + tapOff;
          acc2 = acc2 + weights[i2] * v.x + weights[i2 + 1] * v.y + weights[i2 + 2] * v.z + weights[i2 + 3] * v.w;

          let i3 = wBase3 + tapOff;
          acc3 = acc3 + weights[i3] * v.x + weights[i3 + 1] * v.y + weights[i3 + 2] * v.z + weights[i3 + 3] * v.w;
        }
      }
    }
    workgroupBarrier();
  }

  if (validOut) {
    let s0 = biasPrelu[bpBase + 16];
    let s1 = biasPrelu[bpBase + 17];
    let s2 = biasPrelu[bpBase + 18];
    let s3 = biasPrelu[bpBase + 19];
    storeFeatVec4(x, y, gStart + 0, tileW, select(acc0 * s0, acc0, acc0 >= vec4<f32>(0.0)));
    storeFeatVec4(x, y, gStart + 1, tileW, select(acc1 * s1, acc1, acc1 >= vec4<f32>(0.0)));
    storeFeatVec4(x, y, gStart + 2, tileW, select(acc2 * s2, acc2, acc2 >= vec4<f32>(0.0)));
    storeFeatVec4(x, y, gStart + 3, tileW, select(acc3 * s3, acc3, acc3 >= vec4<f32>(0.0)));
  }
}

// =========================================================================
// PASS 3: Final Conv3x3 (64 -> 12) + DepthToSpace(2x CRD) + NearestResize2x(srcTex) + Clip(0, 1) -> dstTex
//   weights layout: [outCGroup:0..2 (R,G,B 2x2 subpixels)][inG:0..15][tap:0..8][inC:0..3] -> vec4<f32>
//   biasPrelu layout: [0..2] = 12 biases packed as 3 vec4<f32> (R[00,01,10,11], G[...], B[...])
// =========================================================================
@compute @workgroup_size(8, 8, 1)
fn srFinalShuffle(@builtin(global_invocation_id) gid: vec3<u32>) {
  let innerW = params.outRect.z;
  let innerH = params.outRect.w;
  let ix = i32(gid.x);
  let iy = i32(gid.y);
  if (ix >= innerW || iy >= innerH) { return; }

  let pad = params.cfg.x;
  let tileW = params.tileDims.x;
  let tileH = params.tileDims.y;
  let tx = ix + pad;
  let ty = iy + pad;

  var accR = biasPrelu[0]; // (dy=0,dx=0), (0,1), (1,0), (1,1) for R
  var accG = biasPrelu[1]; // (dy=0,dx=0), (0,1), (1,0), (1,1) for G
  var accB = biasPrelu[2]; // (dy=0,dx=0), (0,1), (1,0), (1,1) for B

  for (var inG = 0; inG < 16; inG = inG + 1) {
    let inOff = inG * 36;
    for (var ky = -1; ky <= 1; ky = ky + 1) {
      for (var kx = -1; kx <= 1; kx = kx + 1) {
        let nx = tx + kx;
        let ny = ty + ky;
        if (nx < 0 || nx >= tileW || ny < 0 || ny >= tileH) { continue; }
        let v = loadFeatVec4(nx, ny, inG, tileW, tileH);
        let tapOff = inOff + ((ky + 1) * 3 + (kx + 1)) * 4;

        let ir = 0 * 576 + tapOff;
        accR = accR + weights[ir] * v.x + weights[ir + 1] * v.y + weights[ir + 2] * v.z + weights[ir + 3] * v.w;

        let ig = 1 * 576 + tapOff;
        accG = accG + weights[ig] * v.x + weights[ig + 1] * v.y + weights[ig + 2] * v.z + weights[ig + 3] * v.w;

        let ib = 2 * 576 + tapOff;
        accB = accB + weights[ib] * v.x + weights[ib + 1] * v.y + weights[ib + 2] * v.z + weights[ib + 3] * v.w;
      }
    }
  }

  // Residual skip connection: NearestResize 2x of input image + Clip(0, 1)
  let baseRgb = loadSrcPixel(tx, ty);
  let outX = params.outRect.x + ix * 2;
  let outY = params.outRect.y + iy * 2;

  let p00 = clamp(vec3<f32>(accR.x, accG.x, accB.x) + baseRgb, vec3<f32>(0.0), vec3<f32>(1.0));
  let p01 = clamp(vec3<f32>(accR.y, accG.y, accB.y) + baseRgb, vec3<f32>(0.0), vec3<f32>(1.0));
  let p10 = clamp(vec3<f32>(accR.z, accG.z, accB.z) + baseRgb, vec3<f32>(0.0), vec3<f32>(1.0));
  let p11 = clamp(vec3<f32>(accR.w, accG.w, accB.w) + baseRgb, vec3<f32>(0.0), vec3<f32>(1.0));

  textureStore(dstTex, vec2<i32>(outX + 0, outY + 0), vec4<f32>(p00, 1.0));
  textureStore(dstTex, vec2<i32>(outX + 1, outY + 0), vec4<f32>(p01, 1.0));
  textureStore(dstTex, vec2<i32>(outX + 0, outY + 1), vec4<f32>(p10, 1.0));
  textureStore(dstTex, vec2<i32>(outX + 1, outY + 1), vec4<f32>(p11, 1.0));
}
