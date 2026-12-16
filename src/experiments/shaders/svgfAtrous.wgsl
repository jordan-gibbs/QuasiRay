// Pass 4. A-trous filtering for shadow visibility, GI, glossy surfaces and glass.
//   - Direct Shadow Transmittance (vis in [0..1], NO N.L bumps baked in!):
//       Filtered on Pass 0 & 1 with gentler normal power (16) + strict dirPlaneSigma (0.72 * planeSigma)
//       -> silky soft shadow penumbras across normal-mapped stone/metal with ZERO leak across geometric creases!
//   - ReSTIR Indirect GI: Filtered smoothly across Passes 0, 1, 2 -> silky Cycles-grade diffuse color bleed!
//   - Fresnel-Demodulated Specular & Glass:
//       * Known glass only gathers similar colors from its own surface.
//       * Mirrors and unidentified sharp interfaces bypass the glass filter.
//       * Curved brushed metals (gold/satin): curvature-adaptive normal weight (specNormPower) so curved
//         spheres denoise silky-smooth instead of speckling or smearing!

struct AtrousParams {
  dims:   vec4<u32>, // x = traceW, y = traceH, z = fullW, w = fullH
  cfg:    vec4<u32>, // x = stepSize (1,2,4), y = scaleDiv, z = passIdx (0,1,2), w = unused
  tuning: vec4<f32>, // x = phiIndirect, y = planeSigma, z = filter glossy reflections, w = phiDirect
};

@group(0) @binding(0) var<uniform> params: AtrousParams;
@group(0) @binding(1) var worldPosTex: texture_2d<f32>;  // rgba32float exact FP32!
@group(0) @binding(2) var worldNormTex: texture_2d<f32>;
@group(0) @binding(3) var dirInTex: texture_2d<f32>;     // rgb = pure RGB shadow transmittance vis [0..1], a = dirVar
@group(0) @binding(4) var indInTex: texture_2d<f32>;     // rgb = indirectDiff, a = indVar
@group(0) @binding(5) var specInTex: texture_2d<f32>;    // rgb = demod specRad, a = hitDist
@group(0) @binding(6) var dirOutTex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var indOutTex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var specOutTex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(9) var geomNormTex: texture_2d<f32>; // V20 precomputed in Pass 0 -> eliminates 135 rgba32float reads/px!

fn luma(c: vec3<f32>) -> f32 {
  return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let tx = gid.x;
  let ty = gid.y;
  let traceW = params.dims.x;
  let traceH = params.dims.y;
  if (tx >= traceW || ty >= traceH) { return; }

  let tCoord = vec2<i32>(i32(tx), i32(ty));
  let scaleDiv = i32(params.cfg.y);
  let fullW = i32(params.dims.z);
  let fullH = i32(params.dims.w);
  let fcCenter = vec2<i32>(min(tCoord.x * scaleDiv, fullW - 1), min(tCoord.y * scaleDiv, fullH - 1));

  let passIdx = params.cfg.z;
  let wpC = textureLoad(worldPosTex, fcCenter, 0);
  let wnC = textureLoad(worldNormTex, fcCenter, 0);
  let indC = textureLoad(indInTex, tCoord, 0);
  let dirC = textureLoad(dirInTex, tCoord, 0);
  let specC = textureLoad(specInTex, tCoord, 0);

  if (wpC.w < 0.5 || dot(wnC.xyz, wnC.xyz) < 0.05) {
    textureStore(indOutTex, tCoord, indC);
    textureStore(specOutTex, tCoord, specC);
    textureStore(dirOutTex, tCoord, dirC);
    return;
  }

  let posC = wpC.xyz;
  let normC = normalize(wnC.xyz);
  let surfaceC = textureLoad(geomNormTex, fcCenter, 0);
  let geomNormC = surfaceC.xyz;
  let filterGlass = surfaceC.w < 0.0 && surfaceC.w > -1.0 && abs(specC.a) <= 0.001;
  let roughness = clamp(wnC.w, 0.04, 1.0);
  let rawHitDistC = specC.a;
  let hitDistC = max(rawHitDistC, 0.05);
  let indLumC = luma(indC.rgb);
  let specLumC = luma(specC.rgb);

  let stepSize = i32(params.cfg.x);
  // V43: Scale-adaptive A-Trous planeSigma from local pixel footprint (preserves 1mm macro creases without blurring!)
  let basePlaneSigma = max(params.tuning.y, 0.015);
  let fcR = vec2<i32>(min(fcCenter.x + 1, fullW - 1), fcCenter.y);
  let fcD = vec2<i32>(fcCenter.x, min(fcCenter.y + 1, fullH - 1));
  let wpR = textureLoad(worldPosTex, fcR, 0);
  let wpD = textureLoad(worldPosTex, fcD, 0);
  let pxStepR = select(1e6, length(wpR.xyz - posC), wpR.w > 0.5);
  let pxStepD = select(1e6, length(wpD.xyz - posC), wpD.w > 0.5);
  let localPxStep = min(pxStepR, pxStepD);
  let planeSigma = select(basePlaneSigma, clamp(localPxStep * 8.0, 0.0006, basePlaneSigma), localPxStep < 1e5);
  // Do not let the widest wavelet pass reconnect adjacent parallel matte
  // surfaces that the temporal and reservoir passes separated. Retain the
  // original curvature tolerance for nonparallel taps.
  let matteSurface = smoothstep(0.68, 0.82, roughness);
  let parallelLimit = mix(basePlaneSigma * 8.0, 0.010, matteSurface);
  let dirPlaneSigma = planeSigma * 0.72;

  // Direct shadow transmittance (vis) runs on Passes 0 & 1 everywhere, plus Pass 2 (step=4) inside soft penumbras (dirC.a > 0.008)!
  let filterDirect = (passIdx < 2u) || (dirC.a > 0.008);
  var specPassAllowed = false;
  if (passIdx == 0u) {
    specPassAllowed = true;
  } else if (passIdx == 1u) {
    specPassAllowed = roughness > 0.34;
  } else {
    specPassAllowed = roughness > 0.38;
  }
  // V19 Fix: NEVER cut off specular denoising at roughness >= 0.68 (patinated rough metals need full wavelet denoising up to r=1.0!)
  // Use the same wavelet support during motion and at rest. A rough
  // reflection can alternate between a nearby object and the environment.
  // Keep filtering both dark and bright samples across that transition.
  let support = params.tuning.z * smoothstep(0.12, 0.18, roughness)
              * (0.73 + 0.27 * smoothstep(0.08, 1.5, rawHitDistC));
  let passScale = select(support, 1.0, specPassAllowed);
  specPassAllowed = specPassAllowed || support > 0.0;
  let filterSpec = rawHitDistC > 0.001 && roughness > 0.10 && (specLumC > 1e-4 || support > 0.0) && specPassAllowed;

  // Smooth glossy metals preserve crisp bumped normals; rough metals blend toward geometric normals so 4K mane/pit bumps don't reject all 8 taps!
  let roughSpecGeomMix = smoothstep(0.28, 0.54, roughness);
  var specNormPower = 18.0;
  var phiSpec = 0.42 + specLumC * 0.24;
  if (roughness <= 0.26) {
    specNormPower = mix(96.0, 48.0, smoothstep(0.10, 0.26, roughness));
    phiSpec = 0.34 + specLumC * 0.22;
  } else if (roughness <= 0.45) {
    specNormPower = mix(48.0, 22.0, smoothstep(0.26, 0.45, roughness));
    phiSpec = 0.52 + specLumC * 0.28;
  } else {
    specNormPower = mix(22.0, 8.0, smoothstep(0.45, 0.78, roughness));
    let lobeScale = smoothstep(0.08, 0.45, roughness) * clamp(hitDistC * 0.8, 0.45, 2.2);
    phiSpec = mix(0.65, 2.2, lobeScale) + specLumC * 0.35;
  }
  phiSpec = mix(phiSpec, 18.0, support);
  // Tighten the widest pass on curved surfaces to preserve small highlights.
  specNormPower = mix(specNormPower, select(32.0, 72.0, passIdx == 2u), support);
  let specPlaneSigma = planeSigma * mix(0.85, 2.0, smoothstep(0.10, 0.52, roughness));

  // V15/V29 Geometry-Compatible Pass-0 Variance Pre-Filter (prevents bright sunlit silhouettes bleeding variance into dark surfaces!)
  var indVarEff = max(indC.a, 0.0);
  if (passIdx == 0u) {
    var indVarC = indC.a * 0.25;
    var varW = 0.25;
    let maxTC = vec2<i32>(i32(traceW) - 1, i32(traceH) - 1);
    for (var dy = -1; dy <= 1; dy = dy + 1) {
      for (var dx = -1; dx <= 1; dx = dx + 1) {
        if (dx == 0 && dy == 0) { continue; }
        let nc = clamp(tCoord + vec2<i32>(dx, dy), vec2<i32>(0), maxTC);
        let nfc = vec2<i32>(min(nc.x * scaleDiv, fullW - 1), min(nc.y * scaleDiv, fullH - 1));
        let nWP = textureLoad(worldPosTex, nfc, 0);
        if (nWP.w < 0.5) { continue; }
        let nGN = textureLoad(geomNormTex, nfc, 0).xyz;
        let nd = dot(geomNormC, nGN);
        let maxPlane = select(planeSigma * 1.65, min(planeSigma * 1.65, parallelLimit), nd > 0.98);
        if (nd < 0.72 || abs(dot(nWP.xyz - posC, geomNormC)) > maxPlane) { continue; }
        let kw = select(0.0625, 0.125, dx == 0 || dy == 0);
        indVarC = indVarC + textureLoad(indInTex, nc, 0).a * kw;
        varW = varW + kw;
      }
    }
    indVarEff = max(indVarC / varW, 0.0);
  }
  let stdInd = sqrt(indVarEff);
  let stdDir = sqrt(max(dirC.a, 0.0));

  // V27/V52.3 Weber-Fechner Perceptual Wavelet Edge-Stopping:
  // Pre-albedo indirect irradiance has zero texture detail -> generous relative luminance floor (0.16) melts
  // shadowed indoor plaster blotches into glass-smooth bounce light while strict wGeom keeps 90-deg corners razor-sharp!
  let invPhiInd = 1.0 / (max(params.tuning.x, 0.4) * stdInd + 0.022 + indLumC * 0.16);
  let invPhiDir = 1.0 / (max(params.tuning.w, 0.4) * stdDir + 0.018);
  let invPhiSpec = 1.0 / max(phiSpec, 1e-4);
  let stepScale = 1.0 + f32(stepSize) * 0.2;
  let invPlaneSigma = 1.0 / (planeSigma * stepScale);
  let invDirPlaneSigma = 1.0 / (dirPlaneSigma * stepScale);
  let invSpecPlaneSigma = 1.0 / (specPlaneSigma * stepScale);
  // Geometric-normal diffuse GI stopping: 100% silky across flat bumpy plaster walls AND razor-sharp at 90-deg wall corners & furniture edges!
  let indNormPower = mix(36.0, 12.0, smoothstep(0.30, 0.85, roughness));

  var dirSum = dirC.rgb;
  var dirVarSum = dirC.a;
  var dirWSum3 = vec3<f32>(1.0);
  var dirVarWSum = 1.0;

  var indSum = indC.rgb;
  var indVarSum = indC.a;
  var indWSum = 1.0;

  var specSum = specC.rgb;
  var specWSum = 1.0;

  for (var dy = -1; dy <= 1; dy = dy + 1) {
    for (var dx = -1; dx <= 1; dx = dx + 1) {
      if (dx == 0 && dy == 0) { continue; }
      let sx = tCoord.x + dx * stepSize;
      let sy = tCoord.y + dy * stepSize;
      if (sx < 0 || sx >= i32(traceW) || sy < 0 || sy >= i32(traceH)) { continue; }

      let tapCoord = vec2<i32>(sx, sy);
      let fcTap = vec2<i32>(min(sx * scaleDiv, fullW - 1), min(sy * scaleDiv, fullH - 1));
      let wpT = textureLoad(worldPosTex, fcTap, 0);
      if (wpT.w < 0.5) { continue; }
      let surfaceT = textureLoad(geomNormTex, fcTap, 0);
      let geomNormT = surfaceT.xyz;
      if (dot(geomNormT, geomNormT) < 0.05) { continue; }

      let posT = wpT.xyz;
      let k = select(0.25, 0.5, dx == 0 || dy == 0);
      let rawGNdot = max(0.0, dot(geomNormC, geomNormT));
      // V27 Bandwidth Win: Skip full-res worldNormTex fetch on coplanar flat walls/floors/tables when !filterSpec!
      var wnT = vec4<f32>(0.0);
      var normT = geomNormT;
      var gNdot = rawGNdot;
      if (filterSpec || rawGNdot < 0.90) {
        wnT = textureLoad(worldNormTex, fcTap, 0);
        if (dot(wnT.xyz, wnT.xyz) < 0.05) { continue; }
        normT = normalize(wnT.xyz);
        let smoothNdot = max(0.0, dot(normC, normT));
        gNdot = max(rawGNdot, smoothstep(0.88, 0.98, smoothNdot) * 0.96);
      }
      let delta = posT - posC;
      // Geometric plane distance: flat bumpy plaster walls have planeDist == 0.000 instead of ~0.02m!
      let planeDist = abs(dot(delta, geomNormC));
      if (rawGNdot > 0.98 && planeDist > parallelLimit) { continue; }

      let wNorm = select(0.0, pow(max(gNdot, 1e-5), indNormPower), gNdot > 1e-4);
      let wPlane = exp(-planeDist * invPlaneSigma);
      let wGeom = k * wNorm * wPlane;

      if (wGeom > 1e-5) {
        // Indirect GI wavelet tap
        let indT = textureLoad(indInTex, tapCoord, 0);
        let wInd = wGeom * exp(-abs(indLumC - luma(indT.rgb)) * invPhiInd);
        indSum = indSum + indT.rgb * wInd;
        indVarSum = indVarSum + indT.a * wInd * wInd;
        indWSum = indWSum + wInd;
      }

      // Direct soft-shadow transmittance (vis) per-channel wavelet tap (only Pass 0 & 1!):
      // Uses geomNorm + per-channel edge stopping so independent RGB light shadows stay crisp with zero cross-talk!
      if (filterDirect && gNdot > 0.05) {
        let wDirGeom = k * pow(gNdot, 24.0) * exp(-planeDist * invDirPlaneSigma);
        if (wDirGeom > 1e-5) {
          let dirT = textureLoad(dirInTex, tapCoord, 0);
          let wDir3 = wDirGeom * exp(-abs(dirC.rgb - dirT.rgb) * invPhiDir);
          dirSum = dirSum + dirT.rgb * wDir3;
          dirWSum3 = dirWSum3 + wDir3;
          let wDirScalar = (wDir3.r + wDir3.g + wDir3.b) * (1.0 / 3.0);
          dirVarSum = dirVarSum + dirT.a * wDirScalar * wDirScalar;
          dirVarWSum = dirVarWSum + wDirScalar;
        }
      }

      // Reconstruct noisy optical paths at trace resolution before any
      // upsampling. Keep labeled surfaces and unrelated layers out of the
      // kernel. Direct highlights are evaluated after this pass.
      if (filterGlass && surfaceT.w == surfaceC.w && rawGNdot > 0.90 && planeDist < planeSigma) {
        let tap = textureLoad(specInTex, tapCoord, 0);
        let diff = tap.rgb - specC.rgb;
        let energy = tap.rgb + specC.rgb;
        let rel = dot(diff, diff) / (0.0004 + dot(energy, energy));
        // Tighten the range test at wider strides so reflected detail
        // survives. Downweight the widest pass to avoid flattening gradients.
        let phi = 22.0 + 26.0 * f32(passIdx);
        let w = k * select(1.0, 0.55, passIdx == 2u) * exp2(-phi * rel) * smoothstep(0.90, 0.99, rawGNdot);
        specSum += tap.rgb * w;
        specWSum += w;
      }
      // Curved glossy materials blend the mapped and geometric normals.
      if (filterSpec) {
        let ndot = max(0.0, dot(normC, normT));
        let specNdot = mix(ndot, gNdot, roughSpecGeomMix);
        let minSpecNdot = mix(0.55, 0.25, roughSpecGeomMix);
        let rDiff = abs(roughness - clamp(wnT.w, 0.04, 1.0));
        let maxRDiff = mix(0.25, 0.34, roughSpecGeomMix);
        if (rDiff < maxRDiff && specNdot > minSpecNdot) {
          let wSpecGeom = k * pow(specNdot, specNormPower) * exp(-planeDist * invSpecPlaneSigma);
          if (wSpecGeom > 1e-5) {
            let specT = textureLoad(specInTex, tapCoord, 0);
            // V52 Hit-Distance-Aware Specular Ray Reconstruction:
            // Never pull glass/mirror taps (hitDist <= 0.001) into glossy metallic specular lobes,
            // AND stop near reflected objects from smearing into distant background reflections!
            if (specT.a > 0.001 && (support == 0.0 || surfaceT.w == surfaceC.w)) {
              let wRough = exp(-rDiff * mix(18.0, 10.0, roughSpecGeomMix));
              let hitRelDiff = abs(hitDistC - specT.a) / max(max(hitDistC, specT.a), 0.18);
              let wHit = exp(-hitRelDiff * mix(3.0, 0.9, smoothstep(0.10, 0.55, roughness)));
              let range = exp(-abs(specLumC - luma(specT.rgb)) * invPhiSpec);
              // Individual rough rays hit different depths at the edge of
              // a reflection. Keep the surface geometry tests throughout.
              // Allow slight variation within one textured surface. The
              // normal, plane, surface key and mirror rejection still apply.
              let roughWeight = mix(wRough, 1.0 - smoothstep(0.07, 0.22, rDiff), support);
              let wSpec = passScale * wSpecGeom * roughWeight * mix(wHit, 1.0, support) * range;
              specSum = specSum + specT.rgb * wSpec;
              specWSum = specWSum + wSpec;
            }
          }
        }
      }
    }
  }

  let outInd = indSum / max(indWSum, 1e-5);
  let outIndVar = indVarSum / max(indWSum * indWSum, 1e-5);
  let outSpec = select(specC.rgb, specSum / max(specWSum, 1e-5), filterSpec || filterGlass);
  textureStore(indOutTex, tCoord, vec4<f32>(outInd, outIndVar));
  textureStore(specOutTex, tCoord, vec4<f32>(outSpec, specC.a));
  let outDir = select(dirC.rgb, dirSum / max(dirWSum3, vec3<f32>(1e-5)), filterDirect);
  let outDirVar = select(dirC.a, dirVarSum / max(dirVarWSum * dirVarWSum, 1e-5), filterDirect);
  textureStore(dirOutTex, tCoord, vec4<f32>(outDir, outDirVar));
}
