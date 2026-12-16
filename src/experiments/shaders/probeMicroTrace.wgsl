// Pass 3 (STAR INNOVATION):
// Tile-Streamed Shared-Memory Octahedral Screen-Probe Micro-Tracing against Hierarchical 2D Surfel-Gaussians!
//
// Each 8x8 workgroup = 1 Screen Probe.
// All 64 threads collaboratively stream chunks of 64 L1 Gaussians into workgroup shared memory.
// - Mode 0 (gaussian-probe): Each thread traces 1 cosine-weighted hemisphere ray with TRUE front/back Z-buffered
//   occlusion against all L1 Gaussians -> zero thin-wall leaks, zero BVH traversal, full 8x8 directional radiance
//   atlas for glossy reflections + exact diffuse irradiance + ambient occlusion!
// - Mode 1 (gaussian-analytic): Unoccluded analytical disk form-factor gather (Pixar PBGI / VPL baseline comparison
//   so you can live-toggle and witness thin-wall leaking disappear with Mode 0!).

struct Gaussian {
  posArea:    vec4<f32>,
  normalRgh:  vec4<f32>,
  tangentSu:  vec4<f32>,
  bitangSv:   vec4<f32>,
  albedoMet:  vec4<f32>,
  emissiveId: vec4<f32>,
  radCount:   vec4<f32>,
};

struct ProbeParams {
  dims:      vec4<u32>, // x = fullW, y = fullH, z = probesX, w = probesY
  counts:    vec4<u32>, // x = numL1, y = stride, z = mode (0=micro-trace, 1=analytic), w = frameIndex
  tuning:    vec4<f32>, // x = aoRadius, y = diskExpand, z = skyIntensity, w = unused
  skyColor:  vec4<f32>, // xyz = linear sky radiance, w = unused
};

@group(0) @binding(0) var<uniform> params: ProbeParams;
@group(0) @binding(1) var worldPosTex: texture_2d<f32>;
@group(0) @binding(2) var worldNormTex: texture_2d<f32>;
@group(0) @binding(3) var<storage, read> gaussiansL1: array<Gaussian>;
@group(0) @binding(4) var probeAtlasOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var probeIrradOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var probePosOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var probeNormOut: texture_storage_2d<rgba16float, write>;

// 64-Gaussian shared-memory streaming tile (~5 KB, fits easily within WebGPU's 16 KB workgroup limit)
var<workgroup> tilePosArea: array<vec4<f32>, 64>;
var<workgroup> tileNorm:    array<vec4<f32>, 64>;
var<workgroup> tileTanSu:   array<vec4<f32>, 64>;
var<workgroup> tileBitSv:   array<vec4<f32>, 64>;
var<workgroup> tileRad:     array<vec4<f32>, 64>;

// Workgroup reduction buffer for the 64 hemisphere rays -> diffuse irradiance + AO
var<workgroup> redRadAO:    array<vec4<f32>, 64>;

const PI: f32 = 3.14159265359;
const TWO_PI: f32 = 6.28318530718;

fn hash21(p: vec2<f32>) -> f32 {
  var p3 = fract(vec3<f32>(p.xyx) * 0.1031);
  p3 = p3 + vec3<f32>(dot(p3, p3.yzx + 33.33));
  return fract((p3.x + p3.y) * p3.z);
}

fn buildTBN(n: vec3<f32>) -> mat3x3<f32> {
  let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.y) < 0.9);
  let t = normalize(cross(up, n));
  let b = cross(n, t);
  return mat3x3<f32>(t, b, n);
}

// Shirley-Chiu concentric disk -> cosine-weighted upper hemisphere (uniform solid-angle PDF = cos(theta)/PI)
fn concentricCosineHemisphere(u01: vec2<f32>) -> vec3<f32> {
  let u = u01 * 2.0 - vec2<f32>(1.0);
  if (abs(u.x) < 1e-6 && abs(u.y) < 1e-6) {
    return vec3<f32>(0.0, 0.0, 1.0);
  }
  var r = 0.0;
  var theta = 0.0;
  if (abs(u.x) > abs(u.y)) {
    r = u.x;
    theta = (PI * 0.25) * (u.y / u.x);
  } else {
    r = u.y;
    theta = (PI * 0.5) - (PI * 0.25) * (u.x / u.y);
  }
  let dx = r * cos(theta);
  let dy = r * sin(theta);
  let dz = sqrt(max(0.0, 1.0 - dx * dx - dy * dy));
  return vec3<f32>(dx, dy, dz);
}

@compute @workgroup_size(8, 8, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let px = wid.x;
  let py = wid.y;
  let probesX = params.dims.z;
  let probesY = params.dims.w;
  if (px >= probesX || py >= probesY) { return; }

  let tid = lid.y * 8u + lid.x;
  let stride = params.counts.y;
  let fullW = params.dims.x;
  let fullH = params.dims.y;
  let numL1 = params.counts.x;
  let mode = params.counts.z;
  let frameIdx = params.counts.w;

  // Deterministic probe sample pixel near cell center (with slight temporal jitter in stride/4)
  let jPhase = f32(frameIdx & 15u);
  let jx = i32((fract(hash21(vec2<f32>(f32(px), f32(py)) + jPhase * 0.17)) - 0.5) * f32(stride) * 0.45);
  let jy = i32((fract(hash21(vec2<f32>(f32(py) + 17.0, f32(px)) + jPhase * 0.29)) - 0.5) * f32(stride) * 0.45);
  let sx = clamp(i32(px * stride + stride / 2u) + jx, 0, i32(fullW) - 1);
  let sy = clamp(i32(py * stride + stride / 2u) + jy, 0, i32(fullH) - 1);

  let wpSample = textureLoad(worldPosTex, vec2<i32>(sx, sy), 0);
  let wnSample = textureLoad(worldNormTex, vec2<i32>(sx, sy), 0);
  let isSurface = wpSample.w > 0.5 && dot(wnSample.xyz, wnSample.xyz) > 0.05;

  let probePos = wpSample.xyz;
  let probeNorm = select(vec3<f32>(0.0, 1.0, 0.0), normalize(wnSample.xyz), isSurface);
  let tbn = buildTBN(probeNorm);

  // Per-texel stratified direction in the 8x8 hemisphere grid + gentle temporal rotation jitter
  let rotAngle = hash21(vec2<f32>(f32(px) * 1.37 + f32(frameIdx & 31u) * 0.618, f32(py) * 2.19)) * TWO_PI * 0.125;
  let cR = cos(rotAngle);
  let sR = sin(rotAngle);

  let cellUV = (vec2<f32>(f32(lid.x), f32(lid.y)) + vec2<f32>(0.5)) / 8.0;
  let localDirRaw = concentricCosineHemisphere(cellUV);
  let localDir = vec3<f32>(
    localDirRaw.x * cR - localDirRaw.y * sR,
    localDirRaw.x * sR + localDirRaw.y * cR,
    localDirRaw.z
  );
  let rayDir = normalize(tbn * localDir);
  let rayOrigin = probePos + probeNorm * 0.045;

  var bestT: f32 = 1e6;
  var bestRad: vec3<f32> = vec3<f32>(0.0);
  var analyticSum: vec3<f32> = vec3<f32>(0.0);
  var analyticOcc: f32 = 0.0;
  let r2Cutoff = params.tuning.y; // e.g. 2.4 -> ~1.55 sigma watertight elliptical disk

  // Lockstep shared-memory streaming over all L1 Gaussians (100% uniform control flow!)
  var base = 0u;
  loop {
    if (base >= numL1) { break; }
    let gi = base + tid;
    if (gi < numL1) {
      let g = gaussiansL1[gi];
      tilePosArea[tid] = g.posArea;
      tileNorm[tid] = g.normalRgh;
      tileTanSu[tid] = g.tangentSu;
      tileBitSv[tid] = g.bitangSv;
      tileRad[tid] = g.radCount;
    } else {
      tilePosArea[tid] = vec4<f32>(0.0);
      tileNorm[tid] = vec4<f32>(0.0, 1.0, 0.0, 0.0);
      tileTanSu[tid] = vec4<f32>(1.0, 0.0, 0.0, 0.001);
      tileBitSv[tid] = vec4<f32>(0.0, 0.0, 1.0, 0.001);
      tileRad[tid] = vec4<f32>(0.0);
    }
    workgroupBarrier();

    if (isSurface) {
      let tileCount = min(64u, numL1 - base);
      if (mode == 0u) {
        // MODE 0: True Z-Buffered Micro-Tracing against Oriented Anisotropic 2D Gaussians
        for (var j = 0u; j < tileCount; j = j + 1u) {
          let gPos = tilePosArea[j].xyz;
          let gNorm = tileNorm[j].xyz;
          let denom = dot(rayDir, gNorm);
          if (abs(denom) < 1e-4) { continue; }

          let t = dot(gPos - rayOrigin, gNorm) / denom;
          if (t <= 0.03 || t >= bestT) { continue; }

          let hitP = rayOrigin + rayDir * t;
          let delta = hitP - gPos;
          let gTan = tileTanSu[j];
          let gBit = tileBitSv[j];
          let u = dot(delta, gTan.xyz) / max(gTan.w, 0.01);
          let v = dot(delta, gBit.xyz) / max(gBit.w, 0.01);
          let r2 = u * u + v * v;

          if (r2 < r2Cutoff) {
            bestT = t;
            // CRITICAL ANTI-LEAK: Front face emits radiance; back face acts as opaque black occluder!
            bestRad = select(vec3<f32>(0.0), tileRad[j].xyz, denom < 0.0);
          }
        }
      } else {
        // MODE 1: Unoccluded Analytical Disk Form-Factor Gather (split across the 64 threads!)
        // Each thread tid accumulates the j-th Gaussian when (j == tid) -> O(numL1 / 64) per thread!
        if (tid < tileCount) {
          let gPos = tilePosArea[tid].xyz;
          let gArea = tilePosArea[tid].w;
          let gNorm = tileNorm[tid].xyz;
          let gRad = tileRad[tid].xyz;

          let diff = gPos - probePos;
          let d2 = dot(diff, diff);
          if (d2 > 0.02) {
            let invD = inverseSqrt(d2);
            let wDir = diff * invD;
            let cosR = dot(probeNorm, wDir);
            let cosE = dot(gNorm, -wDir);
            if (cosR > 0.005) {
              let solidFrac = gArea / (PI * d2 + gArea);
              if (cosE > 0.005) {
                analyticSum = analyticSum + gRad * (solidFrac * cosR * cosE);
              }
              if (d2 < params.tuning.x * params.tuning.x) {
                analyticOcc = analyticOcc + solidFrac * cosR * 0.7;
              }
            }
          }
        }
      }
    }

    workgroupBarrier();
    base = base + 64u;
  }

  // Finalize per-thread ray radiance & AO
  var threadRad = vec3<f32>(0.0);
  var threadAO = 1.0;

  if (isSurface) {
    if (mode == 0u) {
      if (bestT > 5e5) {
        // Missed all scene Gaussians -> sample sky / environment background
        bestRad = params.skyColor.xyz * params.tuning.z;
        threadAO = 1.0;
      } else {
        let aoRad = max(params.tuning.x, 0.1);
        threadAO = select(1.0, smoothstep(0.0, aoRad, bestT), bestT < aoRad);
      }
      threadRad = bestRad;
    } else {
      // Scale by 64 so the mean reduction below yields the exact sum over all L1 Gaussians
      threadRad = analyticSum * 64.0;
      threadAO = clamp(1.0 - analyticOcc * 16.0, 0.15, 1.0);
    }
  }

  // Write directional hemisphere atlas texel (for glossy specular GI sampling in Pass 4!)
  let atlasCoord = vec2<i32>(i32(px * 8u + lid.x), i32(py * 8u + lid.y));
  textureStore(probeAtlasOut, atlasCoord, vec4<f32>(threadRad, min(bestT, 100.0)));

  // Parallel workgroup reduction across 64 threads -> diffuse irradiance + AO
  redRadAO[tid] = vec4<f32>(threadRad, threadAO);
  workgroupBarrier();

  if (tid < 32u) { redRadAO[tid] = redRadAO[tid] + redRadAO[tid + 32u]; }
  workgroupBarrier();
  if (tid < 16u) { redRadAO[tid] = redRadAO[tid] + redRadAO[tid + 16u]; }
  workgroupBarrier();
  if (tid < 8u) { redRadAO[tid] = redRadAO[tid] + redRadAO[tid + 8u]; }
  workgroupBarrier();
  if (tid < 4u) { redRadAO[tid] = redRadAO[tid] + redRadAO[tid + 4u]; }
  workgroupBarrier();
  if (tid < 2u) { redRadAO[tid] = redRadAO[tid] + redRadAO[tid + 2u]; }
  workgroupBarrier();

  if (tid == 0u) {
    let meanVal = (redRadAO[0] + redRadAO[1]) * (1.0 / 64.0);
    let pCoord = vec2<i32>(i32(px), i32(py));
    textureStore(probeIrradOut, pCoord, select(vec4<f32>(0.0, 0.0, 0.0, 1.0), meanVal, isSurface));
    textureStore(probePosOut, pCoord, vec4<f32>(probePos, select(0.0, 1.0, isSurface)));
    textureStore(probeNormOut, pCoord, vec4<f32>(probeNorm, wnSample.w));
  }
}
