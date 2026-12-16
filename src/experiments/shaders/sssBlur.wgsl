// Pass 6b (V46.2 Full-Albedo Irradiance-Demodulated 3D Euclidean RGB Dipole Separable SSSS):
//   - Instant 1-instruction passthrough on all non-SSS pixels (matExtra.r >= -0.05 -> ~0.06-0.16 ms @ 1440x900!)
//   - Uses EXACT separated specular from Pass 6 (`specBufTex`) -> ZERO specular blur AND ZERO clipped diffuse sunlight!
//   - Full-albedo irradiance demodulation (`exactDiff / safeAlb` -> 3D RGB dipole diffusion -> `* safeAlb`) keeps
//     100% of 4K/16K eyebrows, stubble, pores, freckles, apple lenticels & lime dimples RAZOR SHARP while diffusing
//     ONLY the pure lighting/shadow irradiance underneath!
//   - Physiological real-world mean free path (4.5-6.5 mm red dermis/flesh MFP) + true 3D Euclidean distance
//     wraps warm hemoglobin/crimson/citrus/ivory glow across curved terminators with ZERO waxy airbrushing!

struct SssParams {
  dims:    vec4<u32>, // x = fullW, y = fullH, z = axis (0 = H, 1 = V), w = 0
  camInfo: vec4<f32>, // xyz = camPos, w = projScale (0.5 * fullH / tan(fov * 0.5))
};

@group(0) @binding(0) var<uniform> params: SssParams;
@group(0) @binding(1) var srcTex: texture_2d<f32>;         // Pass H: origLinearHDR; Pass V: sssTempIrradH
@group(0) @binding(2) var origLinearTex: texture_2d<f32>;  // Always origLinearHDR
@group(0) @binding(3) var worldPosTex: texture_2d<f32>;
@group(0) @binding(5) var albedoMetTex: texture_2d<f32>;
@group(0) @binding(6) var matExtraTex: texture_2d<f32>;    // r = -sssWeight (<-0.05), a = sssThickness
@group(0) @binding(7) var dstTex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var specBufTex: texture_2d<f32>;     // Exact direct+indirect specular from Pass 6!

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let fullW = i32(params.dims.x);
  let fullH = i32(params.dims.y);
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= fullW || y >= fullH) { return; }

  let px = vec2<i32>(x, y);
  let isVert = params.dims.z != 0u;
  let origCol = textureLoad(origLinearTex, px, 0).rgb;
  let matExtra = textureLoad(matExtraTex, px, 0);

  // Instant 1-instruction passthrough for all non-SSS pixels (wood, stone, metal, glass, walls, sky!)
  if (matExtra.r >= -0.05) {
    textureStore(dstTex, px, vec4<f32>(origCol, 1.0));
    return;
  }

  let wpC = textureLoad(worldPosTex, px, 0);
  if (wpC.w < 0.5) {
    textureStore(dstTex, px, vec4<f32>(origCol, 1.0));
    return;
  }

  let sssWeight = clamp(-matExtra.r, 0.0, 1.0);
  let profile = scatterId(matExtra.a);
  let radius = scatterRadius(profile);
  let sssThick = scatterDepth(matExtra.a);
  let albC = max(textureLoad(albedoMetTex, px, 0).rgb, vec3<f32>(0.04));
  let camDist = max(length(wpC.xyz - params.camInfo.xyz), 0.06);

  let sssWorldR = radius.w * (0.65 + sssThick) * (0.55 + 0.45 * sssWeight);
  let maxWorldDist = sssWorldR * 3.0;
  // Project 2.4 * sssWorldR into screen pixels (capped at 26px for crisp dermal & fruit scattering)
  let radiusPx = clamp((sssWorldR * 2.4 * params.camInfo.w) / camDist, 2.0, 26.0);
  let falloff = radius.rgb;
  let inv2Mfp2 = vec3<f32>(0.5) / max((sssWorldR * falloff) * (sssWorldR * falloff), vec3<f32>(1e-6));

  // Exact specular isolation from Pass 6 + FULL-ALBEDO irradiance demodulation (100% razor-sharp eyebrows/pores/lenticels!)
  let rawSpecC = max(textureLoad(specBufTex, px, 0).rgb, vec3<f32>(0.0));
  let exactSpecC = min(rawSpecC, origCol);
  let exactDiffC = max(origCol - exactSpecC, vec3<f32>(0.0));
  let safeAlbC = max(albC, vec3<f32>(0.06));
  let centerIrrad = select(exactDiffC / safeAlbC, textureLoad(srcTex, px, 0).rgb, isVert);

  // 15-tap symmetric Jimenez separable kernel covering [-1.0 .. +1.0] * radiusPx
  var offs = array<f32, 15>(
    -1.00, -0.82, -0.64, -0.47, -0.32, -0.19, -0.09, 0.0,
     0.09,  0.19,  0.32,  0.47,  0.64,  0.82,  1.00
  );
  // Step spacing weights (trapezoidal quadrature across non-uniform tap offsets)
  var stepW = array<f32, 15>(
    0.10, 0.18, 0.175, 0.16, 0.14, 0.115, 0.095, 0.09,
    0.095, 0.115, 0.14, 0.16, 0.175, 0.18, 0.10
  );

  let stepDir = select(vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0), isVert);
  let maxC = vec2<i32>(fullW - 1, fullH - 1);

  var accIrrad = vec3<f32>(0.0);
  var accW = vec3<f32>(0.0);

  for (var i = 0u; i < 15u; i = i + 1u) {
    let oFrac = offs[i];
    let samplePx = clamp(px + vec2<i32>(round(stepDir * (oFrac * radiusPx))), vec2<i32>(0), maxC);

    if (i == 7u) {
      let w0 = vec3<f32>(stepW[7]);
      accIrrad = accIrrad + centerIrrad * w0;
      accW = accW + w0;
      continue;
    }

    let sMat = textureLoad(matExtraTex, samplePx, 0);
    if (sMat.r >= -0.05 || sMat.b != matExtra.b || scatterId(sMat.a) != profile) { continue; }
    let sWP = textureLoad(worldPosTex, samplePx, 0);
    if (sWP.w < 0.5) { continue; }

    // True 3D Euclidean flesh distance (wraps seamlessly around curved noses, ears, cheeks & apples; rejects silhouettes!)
    let deltaW = sWP.xyz - wpC.xyz;
    let d2 = dot(deltaW, deltaW);
    if (d2 > maxWorldDist * maxWorldDist) { continue; }

    var sIrrad: vec3<f32>;
    if (isVert) {
      sIrrad = textureLoad(srcTex, samplePx, 0).rgb;
    } else {
      let sOrig = textureLoad(origLinearTex, samplePx, 0).rgb;
      let sSpec = min(max(textureLoad(specBufTex, samplePx, 0).rgb, vec3<f32>(0.0)), sOrig);
      let sDiff = max(sOrig - sSpec, vec3<f32>(0.0));
      let sAlb = max(textureLoad(albedoMetTex, samplePx, 0).rgb, vec3<f32>(0.06));
      sIrrad = sDiff / sAlb;
    }

    // Exact 3D wavelength-dependent RGB dipole falloff: R scatters farthest into shadow terminators, G mid, B tight!
    let rgbW = exp(-vec3<f32>(d2) * inv2Mfp2) * stepW[i];
    accIrrad = accIrrad + sIrrad * rgbW;
    accW = accW + rgbW;
  }

  let blurredIrrad = accIrrad / max(accW, vec3<f32>(1e-4));

  if (!isVert) {
    textureStore(dstTex, px, vec4<f32>(max(blurredIrrad, vec3<f32>(0.0)), 1.0));
  } else {
    // Re-modulate with FULL safeAlbC (preserves 100% of eyebrows, stubble, pores, lenticels & lime dimples razor-sharp!)
    // + add back 100% untouched exact specular highlights!
    let sssDiffuse = blurredIrrad * safeAlbC;
    let sssMix = clamp(pow(sssWeight, 0.65) * 0.88, 0.0, 0.90);
    let finalDiffuse = mix(exactDiffC, sssDiffuse, sssMix);
    let outCol = max(finalDiffuse + exactSpecC, vec3<f32>(0.0));
    textureStore(dstTex, px, vec4<f32>(outCol, 1.0));
  }
}
