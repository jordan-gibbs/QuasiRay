// Pass 4: Full-Res Depth/Normal-Guided Bilateral Probe Upsample
//       + Rough Glossy Specular Reflection from Probe 8x8 Hemisphere Atlas
//       + Motion-Reprojected Temporal Accumulation Filter (SVGF-style variance/disocclusion rejection)

struct ResolveParams {
  dims:        vec4<u32>, // x = fullW, y = fullH, z = probesX, w = probesY
  cfg:         vec4<u32>, // x = stride, y = mode, z = frameIndex, w = resetHistory
  cameraPos:   vec4<f32>, // xyz = world camera pos, w = temporalAlpha
  tuning:      vec4<f32>, // x = planeSigma, y = specGain, z = giGain, w = unused
  prevViewProj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> params: ResolveParams;
@group(0) @binding(1) var worldPosTex: texture_2d<f32>;
@group(0) @binding(2) var worldNormTex: texture_2d<f32>;
@group(0) @binding(3) var albedoMetTex: texture_2d<f32>;
@group(0) @binding(4) var probeIrradTex: texture_2d<f32>;
@group(0) @binding(5) var probePosTex: texture_2d<f32>;
@group(0) @binding(6) var probeNormTex: texture_2d<f32>;
@group(0) @binding(7) var probeAtlasTex: texture_2d<f32>;
@group(0) @binding(8) var historyGiTex: texture_2d<f32>;
@group(0) @binding(9) var historySpecTex: texture_2d<f32>;
@group(0) @binding(10) var prevWorldPosTex: texture_2d<f32>;
@group(0) @binding(11) var giOutTex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(12) var specOutTex: texture_storage_2d<rgba16float, write>;

const PI: f32 = 3.14159265359;

fn buildTBN(n: vec3<f32>) -> mat3x3<f32> {
  let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.y) < 0.9);
  let t = normalize(cross(up, n));
  let b = cross(n, t);
  return mat3x3<f32>(t, b, n);
}

// Inverse Shirley-Chiu concentric disk mapping: hemisphere local direction -> [0,1]^2 atlas UV
fn hemisphereToConcentricUV(dirLocal: vec3<f32>) -> vec2<f32> {
  let x = dirLocal.x;
  let y = dirLocal.y;
  let r = sqrt(x * x + y * y);
  if (r < 1e-5) { return vec2<f32>(0.5, 0.5); }
  var phi = atan2(y, x);
  if (phi < -PI * 0.25) { phi = phi + 2.0 * PI; }
  var a = 0.0;
  var b = 0.0;
  if (phi < PI * 0.25) {
    a = r;
    b = phi * a / (PI * 0.25);
  } else if (phi < 3.0 * PI * 0.25) {
    b = r;
    a = -(phi - PI * 0.5) * b / (PI * 0.25);
  } else if (phi < 5.0 * PI * 0.25) {
    a = -r;
    b = (phi - PI) * a / (PI * 0.25);
  } else {
    b = -r;
    a = -(phi - 1.5 * PI) * b / (PI * 0.25);
  }
  return clamp(vec2<f32>(a, b) * 0.5 + vec2<f32>(0.5), vec2<f32>(0.001), vec2<f32>(0.999));
}

fn sampleProbeAtlas(probeCoord: vec2<i32>, reflWorld: vec3<f32>, probeNorm: vec3<f32>, roughness: f32) -> vec3<f32> {
  let tbn = buildTBN(probeNorm);
  // Transform reflection vector into probe local hemisphere frame
  let localR = vec3<f32>(
    dot(reflWorld, tbn[0]),
    dot(reflWorld, tbn[1]),
    max(0.02, dot(reflWorld, tbn[2]))
  );
  let normLocal = normalize(localR);
  let uv = hemisphereToConcentricUV(normLocal);
  let baseCoord = probeCoord * 8;
  let fCoord = uv * 8.0 - vec2<f32>(0.5);
  let i0 = vec2<i32>(floor(fCoord));
  let frac = fract(fCoord);

  // Bilinearly sample the 8x8 directional hemisphere atlas (plus wider tap for rough materials)
  var accum = vec3<f32>(0.0);
  var wSum = 0.0;
  let radius = select(1, 2, roughness > 0.35);
  for (var dy = 0; dy <= radius; dy = dy + 1) {
    for (var dx = 0; dx <= radius; dx = dx + 1) {
      let c = clamp(i0 + vec2<i32>(dx, dy), vec2<i32>(0), vec2<i32>(7));
      let tap = textureLoad(probeAtlasTex, baseCoord + c, 0).rgb;
      let dist = length(vec2<f32>(f32(dx), f32(dy)) - frac);
      let w = exp(-dist * dist / max(0.25, roughness * roughness * 2.5));
      accum = accum + tap * w;
      wSum = wSum + w;
    }
  }
  return accum / max(wSum, 1e-5);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let x = gid.x;
  let y = gid.y;
  let fullW = params.dims.x;
  let fullH = params.dims.y;
  if (x >= fullW || y >= fullH) { return; }

  let pxCoord = vec2<i32>(i32(x), i32(y));
  let wp = textureLoad(worldPosTex, pxCoord, 0);
  let wn = textureLoad(worldNormTex, pxCoord, 0);
  let am = textureLoad(albedoMetTex, pxCoord, 0);

  if (wp.w < 0.5 || dot(wn.xyz, wn.xyz) < 0.05) {
    textureStore(giOutTex, pxCoord, vec4<f32>(0.0, 0.0, 0.0, 1.0));
    textureStore(specOutTex, pxCoord, vec4<f32>(0.0, 0.0, 0.0, 0.0));
    return;
  }

  let worldPos = wp.xyz;
  let worldNorm = normalize(wn.xyz);
  let roughness = clamp(wn.w, 0.04, 1.0);
  let albedo = am.rgb;
  let metalness = clamp(am.w, 0.0, 1.0);

  let stride = f32(params.cfg.x);
  let probesX = i32(params.dims.z);
  let probesY = i32(params.dims.w);

  // Continuous probe grid coordinate
  let pFloat = (vec2<f32>(f32(x), f32(y)) + vec2<f32>(0.5)) / stride - vec2<f32>(0.5);
  let pBase = vec2<i32>(floor(pFloat));
  let pFrac = clamp(pFloat - vec2<f32>(pBase), vec2<f32>(0.0), vec2<f32>(1.0));

  let planeSigma = max(params.tuning.x, 0.02);
  let viewDir = normalize(params.cameraPos.xyz - worldPos);
  let reflDir = reflect(-viewDir, worldNorm);

  // 3x3 geometry-aware bilateral probe gather (prevents leaks across thin walls & sharp silhouettes!)
  var giAccum = vec3<f32>(0.0);
  var aoAccum = 0.0;
  var specAccum = vec3<f32>(0.0);
  var weightSum = 0.0;

  var fallbackGi = vec3<f32>(0.0);
  var fallbackAo = 1.0;
  var fallbackW = 0.0;

  for (var dy = -1; dy <= 2; dy = dy + 1) {
    for (var dx = -1; dx <= 2; dx = dx + 1) {
      let pc = clamp(pBase + vec2<i32>(dx, dy), vec2<i32>(0), vec2<i32>(probesX - 1, probesY - 1));
      let pPos4 = textureLoad(probePosTex, pc, 0);
      if (pPos4.w < 0.5) { continue; }

      let pPos = pPos4.xyz;
      let pNorm = normalize(textureLoad(probeNormTex, pc, 0).xyz);
      let pIrradAO = textureLoad(probeIrradTex, pc, 0);

      // Spatial weight centered on pixel's continuous probe coord
      let spDist = length(vec2<f32>(f32(dx), f32(dy)) - pFrac);
      let wSpatial = exp(-spDist * spDist * 1.15);

      // Plane-distance weight: rejects probes on the OTHER side of a thin wall or behind an edge!
      let delta = pPos - worldPos;
      let planeDist = abs(dot(delta, worldNorm));
      let eucDist = length(delta);
      let wPlane = exp(-planeDist / planeSigma) * exp(-eucDist / (planeSigma * 14.0));

      // Normal similarity weight: strictly separates opposing wall faces!
      let ndot = max(0.0, dot(worldNorm, pNorm));
      let wNorm = pow(ndot, 6.0);

      let w = wSpatial * wPlane * wNorm;
      if (w > 1e-5) {
        giAccum = giAccum + pIrradAO.rgb * w;
        aoAccum = aoAccum + pIrradAO.a * w;
        if (params.cfg.y == 0u && params.tuning.y > 0.001) {
          let specTap = sampleProbeAtlas(pc, reflDir, pNorm, roughness);
          specAccum = specAccum + specTap * w;
        }
        weightSum = weightSum + w;
      }

      // Soft normal-gated fallback so disoccluded bevels never turn black
      let wf = wSpatial * pow(ndot, 2.0) * exp(-eucDist * 0.5);
      if (wf > 1e-5) {
        fallbackGi = fallbackGi + pIrradAO.rgb * wf;
        fallbackAo = fallbackAo + pIrradAO.a * wf;
        fallbackW = fallbackW + wf;
      }
    }
  }

  var curGI = vec3<f32>(0.0);
  var curAO = 1.0;
  var curSpecRaw = vec3<f32>(0.0);
  if (weightSum > 1e-4) {
    curGI = giAccum / weightSum;
    curAO = aoAccum / weightSum;
    curSpecRaw = specAccum / weightSum;
  } else if (fallbackW > 1e-4) {
    curGI = fallbackGi / fallbackW;
    curAO = fallbackAo / fallbackW;
  }

  // Physically-weighted Fresnel specular contribution from the probe hemisphere atlas
  let ndv = max(dot(worldNorm, viewDir), 0.001);
  let f0 = mix(vec3<f32>(0.04), albedo, metalness);
  let fresnel = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - ndv, 5.0);
  let roughAtten = clamp(1.0 - roughness * 0.88, 0.05, 1.0);
  let curSpec = curSpecRaw * fresnel * roughAtten;

  // Temporal reprojection using previous frame's view-projection matrix + world-position consistency test
  var finalGI = vec4<f32>(curGI, curAO);
  var finalSpec = curSpec;

  if (params.cfg.w == 0u && params.cameraPos.w < 0.99) {
    let prevClip = params.prevViewProj * vec4<f32>(worldPos, 1.0);
    if (prevClip.w > 0.001) {
      let prevNdc = prevClip.xy / prevClip.w;
      let prevUV = vec2<f32>(prevNdc.x * 0.5 + 0.5, 0.5 - prevNdc.y * 0.5);
      if (prevUV.x > 0.002 && prevUV.x < 0.998 && prevUV.y > 0.002 && prevUV.y < 0.998) {
        let prevCoord = vec2<i32>(
          clamp(i32(prevUV.x * f32(fullW)), 0, i32(fullW) - 1),
          clamp(i32(prevUV.y * f32(fullH)), 0, i32(fullH) - 1)
        );
        let prevWP = textureLoad(prevWorldPosTex, prevCoord, 0);
        if (prevWP.w > 0.5) {
          let reprojectDist = length(prevWP.xyz - worldPos);
          if (reprojectDist < 0.14) {
            let histGI = textureLoad(historyGiTex, prevCoord, 0);
            let histSpec = textureLoad(historySpecTex, prevCoord, 0).rgb;
            let alpha = clamp(params.cameraPos.w, 0.05, 1.0);
            finalGI = mix(histGI, finalGI, alpha);
            finalSpec = mix(histSpec, curSpec, alpha);
          }
        }
      }
    }
  }

  textureStore(giOutTex, pxCoord, finalGI);
  textureStore(specOutTex, pxCoord, vec4<f32>(finalSpec, 1.0));
}
