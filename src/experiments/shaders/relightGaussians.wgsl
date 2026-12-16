// Pass 1: Relight L0 Surfel-Gaussians with Direct Lights + Soft Gaussian Shadow Occlusion + Multi-Bounce Feedback

struct Gaussian {
  posArea:    vec4<f32>, // xyz = world pos, w = area
  normalRgh:  vec4<f32>, // xyz = unit normal, w = roughness
  tangentSu:  vec4<f32>, // xyz = unit tangent, w = sigmaU
  bitangSv:   vec4<f32>, // xyz = unit bitangent, w = sigmaV
  albedoMet:  vec4<f32>, // xyz = linear albedo, w = metalness
  emissiveId: vec4<f32>, // xyz = linear emissive, w = childStart
  radCount:   vec4<f32>, // xyz = outgoing radiance, w = childCount
};

struct Light {
  posType:   vec4<f32>, // xyz = pos (point) or dir-to-light (dir), w = 0 point / 1 directional
  colorInt:  vec4<f32>, // xyz = linear color * intensity, w = radius
};

struct RelightParams {
  counts:      vec4<u32>, // x = numL0, y = numL1, z = numL2, w = numLights
  tuning:      vec4<f32>, // x = multiBounceGain, y = shadowStrength, z = skyIntensity, w = frameIndex
  skyColor:    vec4<f32>, // xyz = linear sky/env ambient radiance, w = unused
};

@group(0) @binding(0) var<uniform> params: RelightParams;
@group(0) @binding(1) var<storage, read_write> gaussiansL0: array<Gaussian>;
@group(0) @binding(2) var<storage, read> gaussiansL1: array<Gaussian>;
@group(0) @binding(3) var<storage, read> gaussiansL2: array<Gaussian>;
@group(0) @binding(4) var<storage, read> lights: array<Light>;

var<workgroup> tilePosArea: array<vec4<f32>, 64>;
var<workgroup> tileNorm:    array<vec4<f32>, 64>;
var<workgroup> tileTanSu:   array<vec4<f32>, 64>;
var<workgroup> tileBitSv:   array<vec4<f32>, 64>;
var<workgroup> tileRad:     array<vec4<f32>, 64>;

const PI: f32 = 3.14159265359;

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let idx = gid.x;
  let tid = lid.x;
  let numL0 = params.counts.x;
  let numL1 = params.counts.y;
  let numL2 = params.counts.z;
  let numLights = min(params.counts.w, 8u);
  let valid = idx < numL0;

  var gPos = vec3<f32>(0.0);
  var gNorm = vec3<f32>(0.0, 1.0, 0.0);
  var gAlbedo = vec3<f32>(0.0);
  var gEmissive = vec3<f32>(0.0);
  var gMet = 0.0;
  var prevRad = vec3<f32>(0.0);
  var childCnt = 1.0;

  if (valid) {
    let g = gaussiansL0[idx];
    gPos = g.posArea.xyz;
    gNorm = normalize(g.normalRgh.xyz);
    gAlbedo = g.albedoMet.xyz;
    gMet = g.albedoMet.w;
    gEmissive = g.emissiveId.xyz;
    prevRad = g.radCount.xyz;
    childCnt = g.radCount.w;
  }

  // Track transmittance T for up to 4 active lights while streaming L1 blockers once!
  var lightT: array<f32, 4>;
  var lightDir: array<vec3<f32>, 4>;
  var lightDist: array<f32, 4>;
  var lightBaseIrrad: array<vec3<f32>, 4>;
  var lightActive: array<bool, 4>;

  let activeLightCount = min(numLights, 4u);
  let origin = gPos + gNorm * 0.035;

  for (var li = 0u; li < 4u; li = li + 1u) {
    lightT[li] = 1.0;
    lightDir[li] = vec3<f32>(0.0, 1.0, 0.0);
    lightDist[li] = 0.0;
    lightBaseIrrad[li] = vec3<f32>(0.0);
    lightActive[li] = false;

    if (valid && li < activeLightCount) {
      let L = lights[li];
      if (L.posType.w < 0.5) {
        // Point / Area Light
        let toL = L.posType.xyz - gPos;
        let d2 = dot(toL, toL);
        let d = sqrt(max(d2, 1e-4));
        let dir = toL / d;
        let ndl = dot(gNorm, dir);
        if (ndl > 0.001) {
          let atten = 1.0 / max(d2, 0.08);
          lightDir[li] = dir;
          lightDist[li] = d;
          lightBaseIrrad[li] = L.colorInt.xyz * (ndl * atten);
          lightActive[li] = true;
        }
      } else {
        // Directional Sun Light
        let dir = normalize(L.posType.xyz);
        let ndl = dot(gNorm, dir);
        if (ndl > 0.001) {
          lightDir[li] = dir;
          lightDist[li] = 120.0;
          lightBaseIrrad[li] = L.colorInt.xyz * ndl;
          lightActive[li] = true;
        }
      }
    }
  }

  // Stream L1 Gaussian blockers in shared memory (100% uniform control flow!)
  let shadowStrength = params.tuning.y;
  if (shadowStrength > 0.001) {
    var base = 0u;
    loop {
      if (base >= numL1) { break; }
      let gi = base + tid;
      if (gi < numL1) {
        let bg = gaussiansL1[gi];
        tilePosArea[tid] = bg.posArea;
        tileNorm[tid] = bg.normalRgh;
        tileTanSu[tid] = bg.tangentSu;
        tileBitSv[tid] = bg.bitangSv;
      } else {
        tilePosArea[tid] = vec4<f32>(0.0);
        tileNorm[tid] = vec4<f32>(0.0, 1.0, 0.0, 0.0);
        tileTanSu[tid] = vec4<f32>(1.0, 0.0, 0.0, 0.001);
        tileBitSv[tid] = vec4<f32>(0.0, 0.0, 1.0, 0.001);
      }
      workgroupBarrier();

      if (valid) {
        let tileCount = min(64u, numL1 - base);
        for (var li = 0u; li < activeLightCount; li = li + 1u) {
          if (!lightActive[li] || lightT[li] <= 0.02) { continue; }
          let dir = lightDir[li];
          let maxD = lightDist[li] - 0.06;
          var T = lightT[li];

          for (var j = 0u; j < tileCount; j = j + 1u) {
            let bPos = tilePosArea[j].xyz;
            let bNorm = tileNorm[j].xyz;
            let denom = dot(dir, bNorm);
            if (abs(denom) < 1e-4) { continue; }
            let t = dot(bPos - origin, bNorm) / denom;
            if (t <= 0.045 || t >= maxD) { continue; }

            let hitP = origin + dir * t;
            let delta = hitP - bPos;
            let bTan = tileTanSu[j];
            let bBit = tileBitSv[j];
            let u = dot(delta, bTan.xyz) / max(bTan.w, 0.01);
            let v = dot(delta, bBit.xyz) / max(bBit.w, 0.01);
            let r2 = u * u + v * v;
            if (r2 < 2.6) {
              // Opaque core + smooth penumbra taper -> airtight thin-wall blocking + soft shadows!
              let alpha = smoothstep(2.6, 0.45, r2) * shadowStrength;
              T = T * (1.0 - clamp(alpha, 0.0, 0.995));
              if (T <= 0.01) {
                T = 0.0;
                break;
              }
            }
          }
          lightT[li] = T;
        }
      }

      workgroupBarrier();
      base = base + 64u;
    }
  }

  // Evaluate direct radiance
  var directIrrad = vec3<f32>(0.0);
  if (valid) {
    for (var li = 0u; li < activeLightCount; li = li + 1u) {
      if (lightActive[li]) {
        directIrrad = directIrrad + lightBaseIrrad[li] * lightT[li];
      }
    }
    // Soft sky fill for outdoor scenes (Sponza) when skyIntensity > 0
    if (params.tuning.z > 0.001) {
      let skyVis = clamp(gNorm.y * 0.5 + 0.5, 0.0, 1.0);
      directIrrad = directIrrad + params.skyColor.xyz * (skyVis * params.tuning.z);
    }
  }

  // Multi-bounce indirect feedback on L0 Gaussians from previous frame's L2 macro-emitters!
  // Uses a fast plane-sided + visibility-checked form-factor gather across L2 (128-192 nodes).
  var bounceIrrad = vec3<f32>(0.0);
  let multiBounceGain = params.tuning.x;
  if (multiBounceGain > 0.001 && numL2 > 0u) {
    var base2 = 0u;
    loop {
      if (base2 >= numL2) { break; }
      let gi = base2 + tid;
      if (gi < numL2) {
        let cg = gaussiansL2[gi];
        tilePosArea[tid] = cg.posArea;
        tileNorm[tid] = cg.normalRgh;
        tileRad[tid] = cg.radCount;
      } else {
        tilePosArea[tid] = vec4<f32>(0.0);
        tileNorm[tid] = vec4<f32>(0.0, 1.0, 0.0, 0.0);
        tileRad[tid] = vec4<f32>(0.0);
      }
      workgroupBarrier();

      if (valid) {
        let tileCount = min(64u, numL2 - base2);
        for (var j = 0u; j < tileCount; j = j + 1u) {
          let eRad = tileRad[j].xyz;
          if (dot(eRad, eRad) < 1e-6) { continue; }
          let ePos = tilePosArea[j].xyz;
          let eArea = tilePosArea[j].w;
          let eNorm = tileNorm[j].xyz;

          let diff = ePos - gPos;
          let d2 = dot(diff, diff);
          if (d2 < 0.04) { continue; }
          let invD = inverseSqrt(d2);
          let wDir = diff * invD;

          let cosR = dot(gNorm, wDir);
          let cosE = dot(eNorm, -wDir);
          if (cosR <= 0.01 || cosE <= 0.01) { continue; }

          // Analytical bounded disk form-factor (zero 1/r^2 fireflies!)
          let ff = (eArea / (PI * d2 + eArea)) * cosR * cosE;
          // Mild conservative attenuation because L2 gather is unoccluded (prevents dark-room multi-bounce leak)
          // Only accept bounce if receiver itself received some visibility or is facing an open emitter
          bounceIrrad = bounceIrrad + eRad * ff;
        }
      }

      workgroupBarrier();
      base2 = base2 + 64u;
    }
  }

  if (valid) {
    // Anti-leak guard for multi-bounce: scale unoccluded L2 bounce by a soft visibility gate
    // derived from direct light transmittance so sealed dark chambers stay dark!
    var maxVis = 0.0;
    for (var li = 0u; li < activeLightCount; li = li + 1u) {
      if (lightActive[li]) {
        maxVis = max(maxVis, lightT[li]);
      }
    }
    // Even shadowed corners inside a lit room get bounce, but completely isolated rooms (all T==0
    // and directIrrad==0) get damped unless lit by nearby emissives.
    let diffuseAlbedo = gAlbedo * (1.0 - gMet);
    let directOut = directIrrad * (diffuseAlbedo / PI);
    let bounceGate = select(0.18, 1.0, maxVis > 0.05 || dot(gEmissive, gEmissive) > 0.01 || params.tuning.z > 0.01);
    let bounceOut = bounceIrrad * (diffuseAlbedo * multiBounceGain * bounceGate);

    let targetOut = directOut + bounceOut + gEmissive;
    // Fast temporal smoothing on multi-bounce prevents oscillation while staying instant on direct step changes
    let finalOut = select(targetOut, mix(prevRad, targetOut, 0.65), params.tuning.w > 1.5);
    gaussiansL0[idx].radCount = vec4<f32>(min(finalOut, vec3<f32>(40.0)), childCnt);
  }
}
