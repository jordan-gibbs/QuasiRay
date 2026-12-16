// Pass 3 (V9 Velocity-Adaptive Zero-Lag Split SVGF Temporal Accumulation + Silky Brushed-Metal Convergence + Crisp Glass/Mirror):
//   - Exact unjittered screen motion vector (motionUV = prevUVProj - curUV == (0,0) when static -> ZERO wobble!)
//   - Direct 1-tap static fetch + 3x3 same-surface fallback -> Halton-jittered silhouette creases NEVER reset to 1 spp!
//   - Relaxed normal dot threshold (0.86) with strict FP32 planeDist -> smooth temporal lock on fine normal maps!
//   - Velocity-adaptive alpha (moveT): silky 48-frame diffuse & 24..40-frame brushed-metal static convergence, instant ~4-frame diffuse & razor-sharp glass/metal tracking while orbiting!
//   - Specular stays in Fresnel-demodulated space with ray-to-AABB + luma-preserving clamp (ZERO metallic pearlescence & ZERO parallax smear!)
//   - Identified stationary glass can use the full history. Negative hit distances
//     still identify mirrors, and zero marks transmission for the spatial pass.

struct TemporalParams {
  dims:         vec4<u32>,   // 0..15:    x = traceW, y = traceH, z = fullW, w = fullH
  cfg:          vec4<u32>,   // 16..31:   x = scaleDiv, y = resetHistory, z = lightChanged, w = disocclusion sample seed (0 disables)
  tuning:       vec4<f32>,   // 32..47:   x = minAlphaDiff, y = minAlphaSpec, z = planeSigma, w = maxHistory
  curViewProj:  mat4x4<f32>, // 48..111:  unjittered current VP
  prevViewProj: mat4x4<f32>, // 112..175: unjittered previous VP
  cameraPos:    vec4<f32>,   // 176..191: xyz = camPos, w = numLights
  reflections:  vec4<f32>,   // 192..207: camera motion, recent motion, filter glossy reflections, recent orbit weight
};

@group(0) @binding(0) var<uniform> params: TemporalParams;
@group(0) @binding(1) var worldPosTex: texture_2d<f32>;     // rgba32float exact FP32!
@group(0) @binding(2) var worldNormTex: texture_2d<f32>;
@group(0) @binding(3) var rawDirectTex: texture_2d<f32>;
@group(0) @binding(4) var rawIndirectTex: texture_2d<f32>;
@group(0) @binding(5) var rawSpecTex: texture_2d<f32>;      // rgb = demod spec, a = hitDist
@group(0) @binding(6) var prevWorldPosTex: texture_2d<f32>; // rgba32float exact FP32!
@group(0) @binding(7) var prevGeomNormTex: texture_2d<f32>; // V20 precomputed prev geomNorm!
@group(0) @binding(8) var histDirectTex: texture_2d<f32>;
@group(0) @binding(9) var histIndirectTex: texture_2d<f32>;
@group(0) @binding(10) var histSpecTex: texture_2d<f32>;
@group(0) @binding(11) var histMomentsTex: texture_2d<f32>; // r=E[L_ind], g=E[L_ind^2], b=histLen, a=ao
@group(0) @binding(12) var outDirectTex: texture_storage_2d<rgba16float, write>;   // rgb=direct, a=dirVar
@group(0) @binding(13) var outIndirectTex: texture_storage_2d<rgba16float, write>; // rgb=indirect, a=indVar
@group(0) @binding(14) var outSpecTex: texture_storage_2d<rgba16float, write>;     // rgb=demod spec, a=hitDist
@group(0) @binding(15) var outMomentsTex: texture_storage_2d<rgba16float, write>;  // r=E[L], g=E[L^2], b=histLen, a=ao
@group(0) @binding(16) var geomNormTex: texture_2d<f32>;     // V20 precomputed in Pass 0!
@group(0) @binding(17) var prevPosPredTex: texture_2d<f32>;  // V20 exact per-object rigid-body predicted prev worldPos!

fn luma(c: vec3<f32>) -> f32 {
  return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// Luma-preserving clamp: scales luminance into [lo, hi] WITHOUT distorting RGB hue ratios!
fn clampLumaPreserving(c: vec3<f32>, loLum: f32, hiLum: f32) -> vec3<f32> {
  let l = luma(c);
  if (l < 1e-5) { return c; }
  let targetL = clamp(l, loLum, hiLum);
  return c * (targetL / l);
}

// Playdead/Unreal Ray-to-AABB clip: projects hist along exact straight ray toward AABB center ->
// preserves true RGB color linearity (ZERO pearlescence) while immediately rejecting stale parallax chroma!
fn clipToAABB(aabbMin: vec3<f32>, aabbMax: vec3<f32>, hist: vec3<f32>, cur: vec3<f32>) -> vec3<f32> {
  let center = 0.5 * (aabbMax + aabbMin);
  let extents = max(0.5 * (aabbMax - aabbMin), vec3<f32>(1e-4));
  let offset = hist - center;
  let vUnit = offset / extents;
  let absUnit = abs(vUnit);
  let maxUnit = max(absUnit.x, max(absUnit.y, absUnit.z));
  if (maxUnit > 1.0) {
    return center + offset / maxUnit;
  }
  return hist;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let tx = gid.x;
  let ty = gid.y;
  let traceW = params.dims.x;
  let traceH = params.dims.y;
  if (tx >= traceW || ty >= traceH) { return; }

  let tCoord = vec2<i32>(i32(tx), i32(ty));
  let scaleDiv = i32(params.cfg.x);
  let fullW = i32(params.dims.z);
  let fullH = i32(params.dims.w);
  let fullCoord = vec2<i32>(min(i32(tx) * scaleDiv, fullW - 1), min(i32(ty) * scaleDiv, fullH - 1));

  let wp = textureLoad(worldPosTex, fullCoord, 0);
  let wn = textureLoad(worldNormTex, fullCoord, 0);
  let curDirectAO = textureLoad(rawDirectTex, tCoord, 0);
  let rawIrrad = textureLoad(rawIndirectTex, tCoord, 0);
  let curIndirectRaw = rawIrrad.rgb;
  let curSpec4 = textureLoad(rawSpecTex, tCoord, 0);

  if (wp.w < 0.5 || dot(wn.xyz, wn.xyz) < 0.05) {
    textureStore(outDirectTex, tCoord, vec4<f32>(0.0));
    textureStore(outIndirectTex, tCoord, vec4<f32>(0.0));
    textureStore(outSpecTex, tCoord, vec4<f32>(0.0, 0.0, 0.0, 100.0));
    textureStore(outMomentsTex, tCoord, vec4<f32>(0.0, 0.0, 0.0, 1.0));
    return;
  }

  let worldPos = wp.xyz;
  let worldNorm = normalize(wn.xyz);
  let geom = textureLoad(geomNormTex, fullCoord, 0);
  let geomNorm = geom.xyz;
  // reconstructPos32 stores exact negative fractional keys for static glass.
  // Dynamic objects and unknown materials retain the conservative path.
  let trackedGlass = geom.w < 0.0 && geom.w > -1.0 && abs(curSpec4.a) <= 0.001;
  var peakNeighbor = vec3f(0.0);
  var glassNeighbors = 0u;
  let predPrevWP = textureLoad(prevPosPredTex, fullCoord, 0).xyz;
  let roughness = clamp(wn.w, 0.04, 1.0);
  // V43: Scale-adaptive SVGF plane tolerance (0.6mm at 10cm macro -> 18mm+ at room scale)
  let camDist = length(params.cameraPos.xyz - worldPos);
  // Match ReSTIR's separate normal and lateral tolerances. Jitter can move
  // across a large footprint on a wall without crossing onto its molding.
  let footprint = clamp(camDist * 0.014, 0.0006, max(params.tuning.z, 0.018));
  let matteSurface = smoothstep(0.68, 0.82, roughness);
  let planeThresh = mix(footprint, min(footprint, 0.006), matteSurface);

  // Geometry-aware 3x3 Neighborhood Statistics + Checkerboard Per-Light Shadow Sentinel Reconstruction!
  // Uses geomNorm (normal-map-free) so bumpy walls & leather seams stay locked while 90-deg corners stay crisp.
  var indMean = vec3<f32>(0.0);
  var indM2 = vec3<f32>(0.0);
  var indNeighLumMean = 0.0;
  var indNeighLumM2 = 0.0;
  var indNeighCnt = 0.0;
  var dirMean3 = vec3<f32>(0.0);
  var dirM2_3 = vec3<f32>(0.0);
  var dirCnt3 = vec3<f32>(0.0);
  var dirRecSum = vec3<f32>(0.0);
  var dirRecCnt = vec3<f32>(0.0);
  var skyCount = 0.0;
  var specMean = vec3<f32>(0.0);
  var specM2 = vec3<f32>(0.0);
  var specLumMean = 0.0;
  var specLumM2 = 0.0;
  var aoNeighSum = 0.0;
  var aoNeighCnt = 0.0;
  var nCnt = 0.0;

  let maxTC = vec2<i32>(i32(traceW) - 1, i32(traceH) - 1);
  for (var dy = -1; dy <= 1; dy = dy + 1) {
    for (var dx = -1; dx <= 1; dx = dx + 1) {
      let nx = tCoord.x + dx;
      let ny = tCoord.y + dy;
      if (nx < 0 || nx >= i32(traceW) || ny < 0 || ny >= i32(traceH)) { continue; }
      let nc = vec2<i32>(nx, ny);
      let nfc = vec2<i32>(min(nc.x * scaleDiv, fullW - 1), min(nc.y * scaleDiv, fullH - 1));
      var gNdot = 1.0;
      var gPlaneDist = 0.0;
      let isNeighbor = (dx != 0 || dy != 0);
      if (isNeighbor) {
        let nWP = textureLoad(worldPosTex, nfc, 0);
        let surface = textureLoad(geomNormTex, nfc, 0);
        if (trackedGlass && surface.w != geom.w) { continue; }
        let nGeom = surface.xyz;
        if (nWP.w < 0.5 || dot(nGeom, nGeom) < 0.05) { continue; }
        gNdot = dot(geomNorm, nGeom);
        gPlaneDist = abs(dot(nWP.xyz - worldPos, geomNorm));
        if (gNdot < 0.72 || gPlaneDist > planeThresh * 1.65) {
          continue;
        }
      }
      let dTap4 = textureLoad(rawDirectTex, nc, 0);
      let dTap = dTap4.rgb;
      if (dTap4.a >= 0.0) {
        aoNeighSum = aoNeighSum + dTap4.a;
        aoNeighCnt = aoNeighCnt + 1.0;
      }
      // Checkerboard per-light shadow reconstruction from the 4 orthogonal trace neighbors (skipping -1.0 sentinels!)
      let isOrtho = (abs(dx) + abs(dy)) == 1;
      if (isOrtho && gNdot > 0.78 && gPlaneDist < planeThresh * 1.35) {
        if (dTap.r >= -0.5) {
          dirRecSum.r = dirRecSum.r + max(dTap.r, 0.0);
          dirRecCnt.r = dirRecCnt.r + 1.0;
        }
        if (dTap.g >= -0.5) {
          dirRecSum.g = dirRecSum.g + max(dTap.g, 0.0);
          dirRecCnt.g = dirRecCnt.g + 1.0;
        }
        if (dTap.b >= -0.5) {
          dirRecSum.b = dirRecSum.b + max(dTap.b, 0.0);
          dirRecCnt.b = dirRecCnt.b + 1.0;
        }
      }
      // Per-channel shadow stats: skip any -1.0 sentinel channels so sentinels NEVER corrupt shadow variance!
      if (dTap.r >= -0.5) {
        let vr = max(dTap.r, 0.0);
        dirMean3.r = dirMean3.r + vr;
        dirM2_3.r = dirM2_3.r + vr * vr;
        dirCnt3.r = dirCnt3.r + 1.0;
      }
      if (dTap.g >= -0.5) {
        let vg = max(dTap.g, 0.0);
        dirMean3.g = dirMean3.g + vg;
        dirM2_3.g = dirM2_3.g + vg * vg;
        dirCnt3.g = dirCnt3.g + 1.0;
      }
      if (dTap.b >= -0.5) {
        let vb = max(dTap.b, 0.0);
        dirMean3.b = dirMean3.b + vb;
        dirM2_3.b = dirM2_3.b + vb * vb;
        dirCnt3.b = dirCnt3.b + 1.0;
      }
      let iTap = textureLoad(rawIndirectTex, nc, 0).rgb;
      let reflected = textureLoad(rawSpecTex, nc, 0);
      let sTap = reflected.rgb;
      // evalIndirectSpecular encodes a first-ray environment miss as 40.
      if (reflected.a == 40.0) { skyCount += 1.0; }
      let sl = luma(sTap);
      if (trackedGlass && isNeighbor) {
        peakNeighbor = max(peakNeighbor, sTap);
        glassNeighbors++;
      }
      if (isNeighbor) {
        let il = luma(iTap);
        indMean = indMean + iTap;
        indM2 = indM2 + iTap * iTap;
        indNeighLumMean = indNeighLumMean + il;
        indNeighLumM2 = indNeighLumM2 + il * il;
        indNeighCnt = indNeighCnt + 1.0;
      }
      specMean = specMean + sTap;
      specM2 = specM2 + sTap * sTap;
      specLumMean = specLumMean + sl;
      specLumM2 = specLumM2 + sl * sl;
      nCnt = nCnt + 1.0;
    }
  }
  let invN = 1.0 / max(nCnt, 1.0);
  let dirMeanR = dirMean3.r / max(dirCnt3.r, 1.0);
  let dirMeanG = dirMean3.g / max(dirCnt3.g, 1.0);
  let dirMeanB = dirMean3.b / max(dirCnt3.b, 1.0);
  let dirVarR = select(0.0, max(0.0, dirM2_3.r / max(dirCnt3.r, 1.0) - dirMeanR * dirMeanR), dirCnt3.r > 1.5);
  let dirVarG = select(0.0, max(0.0, dirM2_3.g / max(dirCnt3.g, 1.0) - dirMeanG * dirMeanG), dirCnt3.g > 1.5);
  let dirVarB = select(0.0, max(0.0, dirM2_3.b / max(dirCnt3.b, 1.0) - dirMeanB * dirMeanB), dirCnt3.b > 1.5);
  let dirSpatialVar = max(dirVarR, max(dirVarG, dirVarB));
  // V28 Leave-Center-Out 8-Neighbor Indirect GI Statistics (center firefly can no longer inflate its own variance ceiling!)
  if (indNeighCnt >= 1.5) {
    let invIndN = 1.0 / indNeighCnt;
    indMean = indMean * invIndN;
    indNeighLumMean = indNeighLumMean * invIndN;
  } else {
    indMean = curIndirectRaw;
    indNeighLumMean = luma(curIndirectRaw);
  }
  let indStd = select(
    vec3<f32>(0.25),
    sqrt(max(indM2 / max(indNeighCnt, 1.0) - indMean * indMean, vec3<f32>(0.0))),
    indNeighCnt >= 1.5
  );
  let indNeighLumStd = select(
    0.25,
    sqrt(max(indNeighLumM2 / max(indNeighCnt, 1.0) - indNeighLumMean * indNeighLumMean, 0.0)),
    indNeighCnt >= 1.5
  );
  specMean = specMean * invN;
  let specStd = sqrt(max(specM2 * invN - specMean * specMean, vec3<f32>(0.0)));
  specLumMean = specLumMean * invN;
  let specLumStd = sqrt(max(specLumM2 * invN - specLumMean * specLumMean, 0.0));

  let curDirectRaw = curDirectAO.rgb;
  let hasFreshR = curDirectRaw.r >= -0.5;
  let hasFreshG = curDirectRaw.g >= -0.5;
  let hasFreshB = curDirectRaw.b >= -0.5;
  let hasDirR = hasFreshR || dirRecCnt.r > 0.5;
  let hasDirG = hasFreshG || dirRecCnt.g > 0.5;
  let hasDirB = hasFreshB || dirRecCnt.b > 0.5;
  let curDirect = vec3<f32>(
    select(select(0.0, dirRecSum.r / max(dirRecCnt.r, 1.0), dirRecCnt.r > 0.5), max(curDirectRaw.r, 0.0), hasFreshR),
    select(select(0.0, dirRecSum.g / max(dirRecCnt.g, 1.0), dirRecCnt.g > 0.5), max(curDirectRaw.g, 0.0), hasFreshG),
    select(select(0.0, dirRecSum.b / max(dirRecCnt.b, 1.0), dirRecCnt.b > 0.5), max(curDirectRaw.b, 0.0), hasFreshB)
  );
  let hasFreshAO = curDirectAO.a >= 0.0;
  let curAO = select(select(1.0, aoNeighSum / max(aoNeighCnt, 1.0), aoNeighCnt > 0.5), curDirectAO.a, hasFreshAO);
  // V28/V52.1 Motion-Adaptive Leave-Center-Out Firefly Guard (will be tightened further after motionPx is known below!)
  let indLumCeilBase = max(indNeighLumMean * 2.4 + indNeighLumStd * 2.5 + 0.10, 0.26);
  var curIndirect = select(
    min(curIndirectRaw, vec3<f32>(18.0)),
    clampLumaPreserving(curIndirectRaw, 0.0, indLumCeilBase),
    indNeighCnt >= 1.5
  );
  let curHitDist = curSpec4.a;
  // V52 Specular Ray Reconstruction:
  //   - curHitDist == 0.0 (|hit| <= 0.001): transmissive glass (no planar reflection virtual-point)
  //   - curHitDist < -0.001: mirror carrying its physical hit distance in abs(curHitDist)
  //   - curHitDist >  0.001: glossy / brushed metal / dielectric specular with physical hit distance
  let isGlass = abs(curHitDist) <= 0.001;
  let isMirror = curHitDist < -0.001;
  let isGlassOrMirror = isGlass || isMirror;
  let curPhysHitDist = abs(curHitDist);

  // Exact Unjittered Screen Motion Vector Reprojection (motionUV == (0,0) when static!)
  var histDir = vec3<f32>(0.0);
  var histInd = vec3<f32>(0.0);
  var histSpec = vec3<f32>(0.0);
  var histHitDist = curHitDist;
  var histMom = vec4<f32>(0.0);
  var histW = 0.0;
  var motionPx = 0.0;
  let centerUV = (vec2<f32>(f32(tx), f32(ty)) + vec2<f32>(0.5)) / vec2<f32>(f32(traceW), f32(traceH));

  if (params.cfg.y == 0u) {
    let curClip = params.curViewProj * vec4<f32>(worldPos, 1.0);
    let prevClip = params.prevViewProj * vec4<f32>(predPrevWP, 1.0);
    if (curClip.w > 0.001 && prevClip.w > 0.001) {
      let curNdc = curClip.xy / curClip.w;
      let prevNdc = prevClip.xy / prevClip.w;
      let curUV = vec2<f32>(curNdc.x * 0.5 + 0.5, 0.5 - curNdc.y * 0.5);
      let prevUVProj = vec2<f32>(prevNdc.x * 0.5 + 0.5, 0.5 - prevNdc.y * 0.5);
      let motionUV = prevUVProj - curUV;

      let prevUV = centerUV + motionUV;
      motionPx = length(motionUV * vec2<f32>(f32(traceW), f32(traceH)));

      if (prevUV.x > 0.001 && prevUV.x < 0.999 && prevUV.y > 0.001 && prevUV.y < 0.999) {
        var tap1Dir = vec3<f32>(0.0);
        var tap1Ind = vec3<f32>(0.0);
        var tap1Spec = vec3<f32>(0.0);
        var tap1HitDist = curHitDist;
        var tap1Mom = vec4<f32>(0.0);
        var hasTap1 = false;

        if (motionPx < 0.22) {
          let prevWP = textureLoad(prevWorldPosTex, fullCoord, 0);
          let oldSurface = textureLoad(prevGeomNormTex, fullCoord, 0);
          let pGeom = oldSurface.xyz;
          if ((!trackedGlass || oldSurface.w == geom.w) && prevWP.w > 0.5 && dot(pGeom, pGeom) > 0.05) {
            let delta = prevWP.xyz - predPrevWP;
            if (dot(geomNorm, pGeom) > 0.78 && abs(dot(delta, pGeom)) < planeThresh * 1.25 && length(delta) < footprint * 5.5) {
              tap1Dir = textureLoad(histDirectTex, tCoord, 0).rgb;
              tap1Ind = textureLoad(histIndirectTex, tCoord, 0).rgb;
              let hs4 = textureLoad(histSpecTex, tCoord, 0);
              tap1Spec = hs4.rgb;
              tap1HitDist = hs4.a;
              tap1Mom = textureLoad(histMomentsTex, tCoord, 0);
              hasTap1 = true;
            }
          }
        }

        if (motionPx < 0.01 && hasTap1) {
          histDir = tap1Dir;
          histInd = tap1Ind;
          histSpec = tap1Spec;
          histHitDist = tap1HitDist;
          histMom = tap1Mom;
          histW = 1.0;
        } else {
          // MOVING CAMERA OR ROTATING DYNAMIC OBJECT: Exact rigid-body 2x2 bilinear reprojection
          let pF = prevUV * vec2<f32>(f32(traceW), f32(traceH)) - vec2<f32>(0.5);
          let p0 = vec2<i32>(floor(pF));
          let frac = clamp(pF - vec2<f32>(p0), vec2<f32>(0.0), vec2<f32>(1.0));
          var hitDistAcc = 0.0;

          for (var dy = 0; dy <= 1; dy = dy + 1) {
            for (var dx = 0; dx <= 1; dx = dx + 1) {
              let tc = clamp(p0 + vec2<i32>(dx, dy), vec2<i32>(0), maxTC);
              let fc = vec2<i32>(min(tc.x * scaleDiv, fullW - 1), min(tc.y * scaleDiv, fullH - 1));
              let prevWP = textureLoad(prevWorldPosTex, fc, 0);
              if (prevWP.w < 0.5) { continue; }
              let oldSurface = textureLoad(prevGeomNormTex, fc, 0);
              let pGeom = oldSurface.xyz;
              if ((trackedGlass && oldSurface.w != geom.w) || dot(pGeom, pGeom) < 0.05) { continue; }

              let ndot = dot(geomNorm, pGeom);
              let delta = prevWP.xyz - predPrevWP;
              let planeDist = abs(dot(delta, pGeom));
              let eucDist = length(delta);

              if (ndot > 0.72 && planeDist < planeThresh * 1.35 && eucDist < footprint * 6.5) {
                let wx = select(1.0 - frac.x, frac.x, dx == 1);
                let wy = select(1.0 - frac.y, frac.y, dy == 1);
                let nW = pow(clamp(ndot, 0.0, 1.0), 4.0);
                let w = max(wx * wy, 0.005) * nW;
                histDir = histDir + textureLoad(histDirectTex, tc, 0).rgb * w;
                histInd = histInd + textureLoad(histIndirectTex, tc, 0).rgb * w;
                let hs4 = textureLoad(histSpecTex, tc, 0);
                histSpec = histSpec + hs4.rgb * w;
                hitDistAcc = hitDistAcc + hs4.a * w;
                histMom = histMom + textureLoad(histMomentsTex, tc, 0) * w;
                histW = histW + w;
              }
            }
          }
          if (histW > 0.01) {
            let invBW = 1.0 / histW;
            var bDir = histDir * invBW;
            var bInd = histInd * invBW;
            var bSpec = histSpec * invBW;
            var bHD = hitDistAcc * invBW;
            var bMom = histMom * invBW;
            if (hasTap1) {
              let bMix = smoothstep(0.01, 0.22, motionPx);
              bDir = mix(tap1Dir, bDir, bMix);
              bInd = mix(tap1Ind, bInd, bMix);
              bSpec = mix(tap1Spec, bSpec, bMix);
              bHD = mix(tap1HitDist, bHD, bMix);
              bMom = mix(tap1Mom, bMom, bMix);
            }
            histDir = bDir;
            histInd = bInd;
            histSpec = bSpec;
            histHitDist = bHD;
            histMom = bMom;
            histW = 1.0;
          } else if (hasTap1) {
            histDir = tap1Dir;
            histInd = tap1Ind;
            histSpec = tap1Spec;
            histHitDist = tap1HitDist;
            histMom = tap1Mom;
            histW = 1.0;
          }
        }

        // 3x3 Same-Surface Fallback for Halton-jittered diagonal contact creases & pebbled micro-relief!
        if (histW < 0.01) {
          let baseTC = clamp(vec2<i32>(floor(prevUV * vec2<f32>(f32(traceW), f32(traceH)))), vec2<i32>(0), maxTC);
          var bestDist = 1e9;
          var bestTC = baseTC;
          var found = false;

          for (var oy = -1; oy <= 1; oy = oy + 1) {
            for (var ox = -1; ox <= 1; ox = ox + 1) {
              if (ox == 0 && oy == 0) { continue; }
              let tc = clamp(baseTC + vec2<i32>(ox, oy), vec2<i32>(0), maxTC);
              let fc = vec2<i32>(min(tc.x * scaleDiv, fullW - 1), min(tc.y * scaleDiv, fullH - 1));
              let prevWP = textureLoad(prevWorldPosTex, fc, 0);
              if (prevWP.w < 0.5) { continue; }
              let oldSurface = textureLoad(prevGeomNormTex, fc, 0);
              let pGeom = oldSurface.xyz;
              if ((trackedGlass && oldSurface.w != geom.w) || dot(pGeom, pGeom) < 0.05) { continue; }
              let delta = prevWP.xyz - predPrevWP;
              let dist = length(delta);
              if (dot(geomNorm, pGeom) > 0.72 && abs(dot(delta, pGeom)) < planeThresh * 1.35 && dist < footprint * 6.5 && dist < bestDist) {
                bestDist = dist;
                bestTC = tc;
                found = true;
              }
            }
          }

          if (found) {
            histDir = textureLoad(histDirectTex, bestTC, 0).rgb;
            histInd = textureLoad(histIndirectTex, bestTC, 0).rgb;
            let hs4 = textureLoad(histSpecTex, bestTC, 0);
            histSpec = hs4.rgb;
            histHitDist = hs4.a;
            histMom = textureLoad(histMomentsTex, bestTC, 0);
            histW = 1.0;
          }
        }
      }
    }
  }

  // V15.3 / v1.1 / V52.1 Roughness- & Motion-Adaptive Specular + Indirect Firefly Guard:
  let moveTPre = smoothstep(0.12, 2.2, motionPx);
  if (moveTPre > 0.05 && indNeighCnt >= 1.5) {
    // Tighten indirect GI ceiling during camera motion -> kills warm orange/yellow plaster speckles while orbiting!
    let moveIndCeil = max(indNeighLumMean * mix(2.4, 1.65, moveTPre) + indNeighLumStd * mix(2.5, 1.55, moveTPre) + 0.07, 0.20);
    curIndirect = clampLumaPreserving(curIndirect, 0.0, moveIndCeil);
  }
  // Reuse the already loaded, same-surface neighbors to suppress checkerboard
  // GI noise on continuous matte surfaces. Avoid silhouettes and neighborhoods
  // dominated by a single bright sample. The full-resolution albedo, shadow
  // visibility and specular radiance stay out of this irradiance-only filter.
  let matteInterior = matteSurface * smoothstep(4.0, 8.0, indNeighCnt);
  let relativeSpread = indNeighLumStd / max(indNeighLumMean, 0.001);
  // The diffuse light under an HDR reflection has the same low bandwidth
  // as a matte bounce. Reuse only the plane-tested interior of a static
  // surface. Leave glass, scattering materials and lighting changes alone.
  let diffuseBase = params.reflections.z > 0.5 && roughness > 0.12 && geom.w == 0.0 &&
                    !isGlassOrMirror && params.cfg.z == 0u;
  let interior = select(matteInterior, smoothstep(5.0, 8.0, indNeighCnt), diffuseBase);
  let spatialTrust = interior * (1.0 - smoothstep(1.35, 2.35, relativeSpread));
  let strength = select(mix(0.30, 0.48, moveTPre), 0.82, diffuseBase);
  curIndirect = mix(curIndirect, indMean, spatialTrust * strength);

  // Seed bounced light on newly exposed, matte surfaces with wider
  // samples on the same plane. Fade out by frame ten. Direct shadows,
  // albedo, transmission and reflections bypass this gather.
  let oldLength = histMom.z / max(histW, 0.01);
  let opening = (1.0 - smoothstep(4.0, 10.0, oldLength)) * matteInterior;
  if (params.cfg.w != 0u && motionPx > 0.1 && opening > 0.0 && rawIrrad.w >= 0.0 && !isGlassOrMirror) {
    let key = textureLoad(geomNormTex, fullCoord, 0).w;
    var acc = vec3<f32>(0.0);
    var mass = 0.0;
    var bits = (tx * 1664525u + ty * 2654435761u + params.cfg.w * 2246822519u);
    bits ^= bits >> 16u;
    let angle = f32(bits & 1023u) * 0.006135923;
    var offset = vec2<f32>(cos(angle), sin(angle));
    // Successive points rotate by the golden angle to avoid directional streaks.
    for (var j = 0u; j < 12u; j++) {
      let tc = tCoord + vec2<i32>(round(offset * (6.0 + f32(j) * 2.95)));
      offset = vec2<f32>(-0.737369 * offset.x - 0.67549 * offset.y, 0.67549 * offset.x - 0.737369 * offset.y);
      if (any(tc < vec2<i32>(0)) || any(tc >= vec2<i32>(i32(traceW), i32(traceH)))) { continue; }
      let f = tc * scaleDiv;
      let p = textureLoad(worldPosTex, f, 0);
      let n = textureLoad(geomNormTex, f, 0);
      let d = p.xyz - worldPos;
      if (p.w < 0.5 || n.w != key || dot(geomNorm, n.xyz) < 0.96 ||
          max(abs(dot(d, geomNorm)), abs(dot(d, n.xyz))) > planeThresh || dot(d, d) > footprint * footprint * 90.0) { continue; }
      let val = textureLoad(rawIndirectTex, tc, 0);
      acc += clampLumaPreserving(val.rgb, 0.0, 8.0);
      mass += 1.0;
    }
    if (mass >= 4.0) {
      let blend = opening * smoothstep(2.0, 7.0, mass);
      curIndirect = mix(curIndirect, acc / mass, blend * 0.94);
    }
  }

  // Estimate variance from the same sample actually fed to temporal history.
  let curIndLum = luma(curIndirect);
  let curMoments = vec2<f32>(curIndLum, curIndLum * curIndLum);

  let glossyStaticLim = max(specLumMean * 4.5 + specLumStd * 5.0 + 3.0, 10.0);
  let satinStaticLim = specLumMean * 2.8 + specLumStd * 3.2 + 0.45;
  let roughStaticLim = specLumMean * 2.2 + specLumStd * 2.4 + 0.35;
  let midSpecLim = mix(glossyStaticLim, satinStaticLim, smoothstep(0.24, 0.44, roughness));
  let staticSpecLimit = mix(midSpecLim, roughStaticLim, smoothstep(0.44, 0.65, roughness));
  let movingSpecLimit = select(
    specLumMean + specLumStd * 2.2 + 0.35,
    specLumMean + specLumStd * 3.5 + 0.65,
    roughness <= 0.14
  );
  let specFireflyLimit = mix(staticSpecLimit, movingSpecLimit, moveTPre);
  var curSpec = select(
    clampLumaPreserving(curSpec4.rgb, 0.0, specFireflyLimit),
    clampLumaPreserving(curSpec4.rgb, 0.0, 48.0),
    isGlassOrMirror
  );

  // A single tinted path can have high channel energy at modest luma.
  // Use the other pixels on the same surface to validate it before history.
  // Ignore modest deviations and scale all channels together to preserve hue.
  if (trackedGlass && glassNeighbors >= 3u) {
    let excess = curSpec / (peakNeighbor * 5.0 + 0.85);
    let reject = smoothstep(1.0, 3.0, max(excess.r, max(excess.g, excess.b)));
    if (reject > 0.0) {
      let ratio = curSpec / (peakNeighbor * 1.6 + 0.06);
      let scale = max(1.0, max(ratio.r, max(ratio.g, ratio.b)));
      curSpec *= mix(1.0, 1.0 / scale, reject);
    }
  }

  var outDir = curDirect;
  var outInd = curIndirect;
  var outSpec = curSpec;
  var outHitDist = curHitDist;
  var outMom = curMoments;
  var outHistLen = 1.0;
  var outAO = curAO;
  var effDirLen = 1.0;

  if (histW > 0.01) {
    let invW = 1.0 / histW;
    let prevD = histDir * invW;
    let prevI = histInd * invW;
    var prevS = histSpec * invW;
    let prevM = histMom * invW;

    // V52 NVIDIA NRD Virtual Hit-Point Specular Motion Reprojection (NOW ALSO WORKS ON OPTICAL MIRRORS!):
    // Reprojects virtual reflected hit point behind surface with hit-distance consistency gating so
    // chrome/mirror/enamel reflections glide parallax-free without smearing across depth discontinuities!
    if (params.cfg.y == 0u && motionPx > 0.15 && !isGlass && roughness < 0.40 && curPhysHitDist > 0.03 && curPhysHitDist < 30.0) {
      let toCam = params.cameraPos.xyz - worldPos;
      let viewDir = normalize(select(vec3<f32>(0.0, 0.0, 1.0), toCam, dot(toCam, toCam) > 1e-10));
      let virtPos = worldPos - viewDir * min(curPhysHitDist, 12.0);
      let curVirtClip = params.curViewProj * vec4<f32>(virtPos, 1.0);
      let prevVirtClip = params.prevViewProj * vec4<f32>(virtPos, 1.0);
      if (curVirtClip.w > 0.001 && prevVirtClip.w > 0.001) {
        let curVirtNdc = curVirtClip.xy / curVirtClip.w;
        let prevVirtNdc = prevVirtClip.xy / prevVirtClip.w;
        let curVirtUV = vec2<f32>(curVirtNdc.x * 0.5 + 0.5, 0.5 - curVirtNdc.y * 0.5);
        let prevVirtUV = vec2<f32>(prevVirtNdc.x * 0.5 + 0.5, 0.5 - prevVirtNdc.y * 0.5);
        let virtMotionUV = prevVirtUV - curVirtUV;
        let prevSpecUV = centerUV + virtMotionUV;
        if (prevSpecUV.x > 0.001 && prevSpecUV.x < 0.999 && prevSpecUV.y > 0.001 && prevSpecUV.y < 0.999) {
          let spF = prevSpecUV * vec2<f32>(f32(traceW), f32(traceH)) - vec2<f32>(0.5);
          let sp0 = vec2<i32>(floor(spF));
          let sFrac = clamp(spF - vec2<f32>(sp0), vec2<f32>(0.0), vec2<f32>(1.0));
          var specVirtAcc = vec3<f32>(0.0);
          var specVirtW = 0.0;
          for (var sdy = 0; sdy <= 1; sdy = sdy + 1) {
            for (var sdx = 0; sdx <= 1; sdx = sdx + 1) {
              let stc = clamp(sp0 + vec2<i32>(sdx, sdy), vec2<i32>(0), maxTC);
              let sfc = vec2<i32>(min(stc.x * scaleDiv, fullW - 1), min(stc.y * scaleDiv, fullH - 1));
              let prevWP = textureLoad(prevWorldPosTex, sfc, 0);
              if (prevWP.w < 0.5) { continue; }
              let pGeom = textureLoad(prevGeomNormTex, sfc, 0).xyz;
              if (dot(pGeom, pGeom) < 0.05) { continue; }
              let gNdot = dot(geomNorm, pGeom);
              let planeDist = abs(dot(prevWP.xyz - predPrevWP, pGeom));
              if (gNdot > 0.72 && planeDist < planeThresh * 2.5) {
                let shs4 = textureLoad(histSpecTex, stc, 0);
                let tapPhysHit = abs(shs4.a);
                let hitRelDiff = abs(tapPhysHit - curPhysHitDist) / max(max(tapPhysHit, curPhysHitDist), 0.25);
                if (tapPhysHit > 0.001 && hitRelDiff < 0.75) {
                  let swx = select(1.0 - sFrac.x, sFrac.x, sdx == 1);
                  let swy = select(1.0 - sFrac.y, sFrac.y, sdy == 1);
                  let hitW = exp(-hitRelDiff * 2.0);
                  let sw = max(swx * swy, 0.005) * pow(clamp(gNdot, 0.0, 1.0), 4.0) * hitW;
                  specVirtAcc = specVirtAcc + shs4.rgb * sw;
                  specVirtW = specVirtW + sw;
                }
              }
            }
          }
          if (specVirtW > 0.05) {
            let virtSpec = specVirtAcc / specVirtW;
            let virtBlend = 1.0 - smoothstep(0.10, 0.40, roughness);
            prevS = mix(prevS, virtSpec, virtBlend);
          }
        }
      }
    }

    let maxHist = params.tuning.w;
    let lightStep = params.cfg.z == 1u;
    let lightGlide = params.cfg.z == 2u;
    let prevLen = select(select(prevM.b, min(prevM.b, 14.0), lightGlide), min(prevM.b, 2.0), lightStep);
    outHistLen = min(prevLen + 1.0, maxHist);

    // Smooth camera-motion factor: static = 0.0 (silky 48-frame convergence), orbiting -> 1.0 (zero-lag tracking!)
    let moveT = smoothstep(0.12, 2.2, motionPx);

    // Split direct-shadow vs indirect-GI temporal reactivity:
    //   - Indirect GI stays silky & boil-free during smooth scroll/sun glide (alpha ~0.11, M<=14!)
    //   - Direct soft shadows track moving gobos smoothly & shimmer-free (alpha ~0.28 + 4-tap Vogel disk + 3x3 clamp!)
    let minAlphaInd = select(select(params.tuning.x, max(params.tuning.x, 0.11), lightGlide), max(params.tuning.x, 0.42), lightStep);
    let effMinAlphaInd = mix(minAlphaInd, max(minAlphaInd, 0.15), moveT);
    // Smooth diffuse bounce light for longer on reprojected matte interiors.
    // A lighting change, history mismatch or silhouette restores normal response.
    // Direct visibility and the glossy lobes keep their own, faster response.
    let baseAlpha = max(1.0 / outHistLen, effMinAlphaInd);
    let histDelta = abs(luma(prevI) - indNeighLumMean);
    let stable = 1.0 - smoothstep(0.06, 0.30, histDelta / max(indNeighLumMean + indNeighLumStd, 0.035));
    let trust = select(spatialTrust * stable, 0.0, lightStep || lightGlide);
    let matteAlpha = max(1.0 / outHistLen, mix(0.015625, 0.06, moveT));
    // Limit cascaded history on the diffuse contribution under glossy reflections.
    let alphaInd = max(mix(baseAlpha, min(baseAlpha, matteAlpha), trust), params.reflections.w * 0.043);
    let alphaDir = select(select(baseAlpha, max(baseAlpha, 0.28), lightGlide), max(baseAlpha, 0.48), lightStep);
    effDirLen = min(outHistLen, 1.0 / max(alphaDir, 0.01));

    // Velocity-adaptive specular & glass:
    let baseSpecMaxLen = mix(24.0, 56.0, smoothstep(0.08, 0.52, roughness));
    let specMaxLen = select(baseSpecMaxLen, 24.0, isGlassOrMirror);
    let specMinFloor = mix(params.tuning.y * 0.88, params.tuning.y * 0.50, smoothstep(0.30, 0.55, roughness));
    let minAlphaSpec = select(select(max(1.0 / specMaxLen, specMinFloor), 0.16, lightGlide), 0.5, lightStep);
    var baseAlphaSpec = max(1.0 / min(outHistLen, specMaxLen), minAlphaSpec);
    // Keep the full history for steady glass only. Motion and lighting
    // changes use the existing short-response reprojection path.
    if (trackedGlass && !lightGlide && !lightStep) {
      let steadyAlpha = max(1.0 / outHistLen, params.tuning.y * 0.4);
      baseAlphaSpec = mix(steadyAlpha, baseAlphaSpec, smoothstep(0.01, 0.35, motionPx));
    }

    var targetMoveSpecAlpha = 0.16;
    if (isGlassOrMirror || roughness < 0.12) {
      targetMoveSpecAlpha = 0.78;
    } else if (roughness < 0.42) {
      targetMoveSpecAlpha = 0.28;
    }
    let alphaSpec = mix(baseAlphaSpec, max(baseAlphaSpec, targetMoveSpecAlpha), moveT);

    // Smooth specular history clamp during motion: prevents ghosting without discarding converged brushed-metal history!
    let specGamma = mix(2.5, 1.9, moveT);
    let specLo = max(0.0, specLumMean - specLumStd * specGamma);
    let specHi = specLumMean + specLumStd * specGamma + mix(0.2, 0.14, moveT);
    var clampedPrevS = prevS;
    if (moveT > 0.15) {
      let sBoxMin = max(vec3<f32>(0.0), min(specMean - specStd * specGamma, curSpec));
      let sBoxMax = max(specMean + specStd * specGamma + vec3<f32>(0.08), curSpec);
      clampedPrevS = clampLumaPreserving(clipToAABB(sBoxMin, sBoxMax, prevS, curSpec), specLo, specHi);
    } else if (lightStep || outHistLen < 5.0) {
      clampedPrevS = clampLumaPreserving(prevS, specLo, specHi);
    }

    // Clamp stale shadow history smoothly to fresh 3x3 neighborhood when lights glide/step -> ZERO trailing gobo ghosts or shimmer!
    var clampedPrevD = prevD;
    if (lightStep || lightGlide) {
      let dirStd3 = sqrt(vec3<f32>(dirVarR, dirVarG, dirVarB));
      let dirMeanVec = vec3<f32>(dirMeanR, dirMeanG, dirMeanB);
      let dPad = select(0.11, 0.06, lightStep);
      let dLo = max(vec3<f32>(0.0), dirMeanVec - dirStd3 * 1.75 - vec3<f32>(dPad));
      let dHi = min(vec3<f32>(1.0), dirMeanVec + dirStd3 * 1.75 + vec3<f32>(dPad));
      clampedPrevD = clamp(prevD, dLo, dHi);
    }

    // V27 Motion & Light-Change Indirect GI History Clamp: eliminates stale GI trailing/flashes while orbiting or sweeping lights!
    var clampedPrevI = prevI;
    if (moveT > 0.12 || lightStep || lightGlide) {
      let indGamma = select(mix(2.6, 1.85, moveT), 1.65, lightStep);
      let indPad = vec3<f32>(select(0.06, 0.03, lightStep)) + indMean * 0.12;
      let iBoxMin = max(vec3<f32>(0.0), min(indMean - indStd * indGamma - indPad, curIndirect));
      let iBoxMax = max(indMean + indStd * indGamma + indPad, curIndirect);
      clampedPrevI = clipToAABB(iBoxMin, iBoxMax, prevI, curIndirect);
    }

    let curDirResolved = vec3<f32>(
      select(clampedPrevD.r, curDirect.r, hasDirR),
      select(clampedPrevD.g, curDirect.g, hasDirG),
      select(clampedPrevD.b, curDirect.b, hasDirB)
    );
    outDir = mix(clampedPrevD, curDirResolved, alphaDir);
    outInd = mix(clampedPrevI, curIndirect, alphaInd);
    // Combine samples from the existing geometry-tested neighborhood before
    // updating history. Use continuous sky coverage so a single new miss
    // cannot toggle between a sharp and a filtered reflection.
    var specObservation = curSpec;
    var specResponse = alphaSpec;
    if (params.reflections.z > 0.5 && !isGlassOrMirror && roughness > 0.12) {
      let coverage = smoothstep(0.0, 0.56, skyCount * invN);
      let motion = max(params.reflections.x, params.reflections.y * 0.50);
      let support = smoothstep(0.12, 0.18, roughness);
      // The neighboring pixels cover different directions in the same
      // frame. Keep that coverage as motion decays after a drag.
      specObservation = mix(curSpec, specMean, support);
      let response = max(0.10 * params.reflections.w, mix(0.29, 0.78, coverage) * motion);
      specResponse = max(alphaSpec, response * support);
    }
    outSpec = mix(clampedPrevS, specObservation, specResponse);

    // V52 Preserve sign: negative physHitDist for mirrors, 0.0 for glass, positive smoothed physHitDist for glossy!
    let prevPhysHit = abs(histHitDist);
    let smoothPhysHit = select(curPhysHitDist, mix(prevPhysHit, curPhysHitDist, max(alphaSpec, 0.25)), prevPhysHit > 0.001);
    outHitDist = select(select(smoothPhysHit, -smoothPhysHit, isMirror), 0.0, isGlass);
    outMom = mix(prevM.rg, curMoments, max(alphaInd, 0.08));
    // On off-checkerboard pixels, hold converged prevM.a smoothly so AO has zero checkerboard flicker!
    outAO = select(prevM.a, mix(prevM.a, curAO, baseAlpha), hasFreshAO);
    // A reused sample is not a new Monte Carlo observation. Preserve
    // the moments and avoid recursively filtering an already stable signal.
    if (rawIrrad.w < 0.0) {
      outInd = select(curIndirectRaw, mix(curIndirectRaw, prevI, 0.65), moveT > 0.1);
      outMom = prevM.rg;
      outAO = prevM.a;
      if (rawIrrad.w < -1.5) {
        outSpec = curSpec4.rgb;
        outDir = mix(curDirectAO.rgb, prevD, moveT * 0.45);
        outHitDist = curSpec4.a;
      }
    }
  }

  var dirVar = dirSpatialVar / max(effDirLen * 0.65, 1.0);
  if (params.cfg.z == 2u && dirSpatialVar > 0.002) {
    // Boost penumbra variance floor strictly inside active moving shadow edges so A-Trous Pass 0..2 fuses them velvet-smooth!
    dirVar = max(dirVar, 0.045);
  }
  var indVar = max(0.0, outMom.y - outMom.x * outMom.x);
  if (outHistLen < 4.0) {
    indVar = max(indVar, luma(indStd * indStd) * 1.5);
  }
  // V52.1 Motion-adaptive spatial variance floor lets A-Trous fuse moving interior walls silky-smooth without corner bleed!
  if (moveTPre > 0.05) {
    indVar = max(indVar, luma(indStd * indStd) * mix(0.0, 1.45, moveTPre));
  }

  textureStore(outDirectTex, tCoord, vec4<f32>(outDir, dirVar));
  textureStore(outIndirectTex, tCoord, vec4<f32>(outInd, indVar));
  textureStore(outSpecTex, tCoord, vec4<f32>(outSpec, outHitDist));
  textureStore(outMomentsTex, tCoord, vec4<f32>(outMom.x, outMom.y, outHistLen, outAO));
}
