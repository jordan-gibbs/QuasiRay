// Pass V6 (Gaussian Surfel Caustic Photon Splatting — < 0.4 ms):
// Concatenated after bvhCommon.wgsl.
//   Entry 1: traceCaustics   — Fires stratified photons from Light 0 into the transmissive bounding sphere,
//                              refracts/TIRs through glass BVH with Beer-Lambert volume absorption, and
//                              splats caustic irradiance into L0 surfels via fixed-point atomicAdd.
//   Entry 2: resolveCaustics — Atomically drains causticAccum and temporally filters into causticSmooth.

struct CausticParams {
  counts:      vec4<u32>, // x = numPhotons (16384), y = numLights, z = tableMask, w = frameIndex
  counts2:     vec4<u32>, // x = numL0, y = lightChanged, z = resetFlag, w = numInstances
  transBounds: vec4<f32>, // xyz = glass bounding sphere center, w = radius
  tuning:      vec4<f32>, // x = cellSize, y = causticGain, z = 0, w = 0
  lights:      array<Light, 8>,
  instances:   array<TlasInstance, 16>,
};

@group(0) @binding(0) var<uniform> params: CausticParams;
@group(0) @binding(1) var<storage, read> bvhNodes: array<BvhNode>;
@group(0) @binding(2) var<storage, read> triGeom: array<TriGeom>;
@group(0) @binding(3) var<storage, read> triShade: array<TriShade>;
@group(0) @binding(4) var<storage, read> hashMeta: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read> hashIndices: array<u32>;
@group(0) @binding(6) var<storage, read_write> causticAccum: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read> gaussians: array<Gaussian>;
@group(0) @binding(8) var<storage, read_write> causticSmooth: array<vec4<f32>>;

fn traceClosestHit(orig: vec3<f32>, dir: vec3<f32>, tMin: f32, tMaxIn: f32) -> HitInfo {
  let invDirW = safeInvDir(dir);
  let numInst = min(params.counts2.w, 16u);
  var stack: array<u32, 32>;
  var bestT = tMaxIn;
  var bestTri = 0u;
  var bestU = 0.0;
  var bestV = 0.0;
  var bestInst = 0u;
  var didHit = false;

  for (var ii = 0u; ii < numInst; ii = ii + 1u) {
    let instIdx = numInst - 1u - ii;
    if (params.instances[instIdx].aabbMaxActive.w < 0.5) { continue; }
    let blasRoot = bitcast<u32>(params.instances[instIdx].aabbMinRoot.w);

    var rOrig: vec3<f32>;
    var rDir: vec3<f32>;
    var rInvDir: vec3<f32>;
    if (instIdx == 0u) {
      rOrig = orig;
      rDir = dir;
      rInvDir = invDirW;
    } else {
      if (intersectAABB(
        orig,
        invDirW,
        tMin,
        bestT,
        params.instances[instIdx].aabbMinRoot.xyz,
        params.instances[instIdx].aabbMaxActive.xyz
      ) >= 1e29) {
        continue;
      }
      let im = params.instances[instIdx].invMatrix;
      rOrig = (im * vec4<f32>(orig, 1.0)).xyz;
      rDir = (im * vec4<f32>(dir, 0.0)).xyz;
      rInvDir = safeInvDir(rDir);
    }

    let rNegOrigInv = -rOrig * rInvDir;
    var sp = 0;
    var nodeMeta = blasRoot;

    loop {
      let triCount = nodeMeta >> 24u;
      if (triCount > 0u) {
        let firstTri = nodeMeta & 0x00ffffffu;
        for (var i = 0u; i < triCount; i = i + 1u) {
          let tid = firstTri + i;
          let tg = triGeom[tid];
          let pvec = cross(rDir, tg.e2.xyz);
          let det = dot(tg.e1.xyz, pvec);
          if (abs(det) < 1e-7) { continue; }
          let invDet = 1.0 / det;
          let tvec = rOrig - tg.v0.xyz;
          let u = dot(tvec, pvec) * invDet;
          if (u < 0.0 || u > 1.0) { continue; }
          let qvec = cross(tvec, tg.e1.xyz);
          let v = dot(rDir, qvec) * invDet;
          if (v < 0.0 || u + v > 1.0) { continue; }
          let t = dot(tg.e2.xyz, qvec) * invDet;
          if (t > tMin && t < bestT) {
            bestT = t;
            bestTri = tid;
            bestU = u;
            bestV = v;
            bestInst = instIdx;
            didHit = true;
          }
        }
        if (sp == 0) { break; }
        sp = sp - 1;
        nodeMeta = stack[sp];
      } else {
        let node = bvhNodes[nodeMeta];
        let d4 = intersectBvh4(rNegOrigInv, rInvDir, tMin, bestT, node);
        let thresh = min(bestT, 1e29);
        var d0 = d4.x; var m0 = node.childMeta.x;
        var d1 = d4.y; var m1 = node.childMeta.y;
        var d2 = d4.z; var m2 = node.childMeta.z;
        var d3 = d4.w; var m3 = node.childMeta.w;
        if (min(min(d0, d1), min(d2, d3)) >= thresh) {
          if (sp == 0) { break; }
          sp = sp - 1;
          nodeMeta = stack[sp];
        } else {
          if (d0 > d1) { let td = d0; d0 = d1; d1 = td; let tm = m0; m0 = m1; m1 = tm; }
          if (d2 > d3) { let td = d2; d2 = d3; d3 = td; let tm = m2; m2 = m3; m3 = tm; }
          if (d0 > d2) { let td = d0; d0 = d2; d2 = td; let tm = m0; m0 = m2; m2 = tm; }
          if (d1 > d3) { let td = d1; d1 = d3; d3 = td; let tm = m1; m1 = m3; m3 = tm; }
          if (d1 > d2) { let td = d1; d1 = d2; d2 = td; let tm = m1; m1 = m2; m2 = tm; }
          if (d3 < thresh && sp < 32) { stack[sp] = m3; sp = sp + 1; }
          if (d2 < thresh && sp < 32) { stack[sp] = m2; sp = sp + 1; }
          if (d1 < thresh && sp < 32) { stack[sp] = m1; sp = sp + 1; }
          nodeMeta = m0;
        }
      }
    }
  }

  var info: HitInfo;
  info.hit = didHit;
  info.t = bestT;
  info.triIdx = bestTri;
  if (didHit) {
    let tg = triGeom[bestTri];
    let ts = triShade[bestTri];
    info.pos = orig + dir * bestT;
    let geomNL = ts.normalRgh.xyz;
    let smoothNL = interpolateTriNormal(ts, bestU, bestV);
    var geomN: vec3<f32>;
    var smoothN: vec3<f32>;
    if (bestInst == 0u) {
      geomN = normalize(geomNL);
      smoothN = normalize(smoothNL);
    } else {
      let im = params.instances[bestInst].invMatrix;
      geomN = normalize(vec3<f32>(
        dot(im[0].xyz, geomNL),
        dot(im[1].xyz, geomNL),
        dot(im[2].xyz, geomNL)
      ));
      smoothN = normalize(vec3<f32>(
        dot(im[0].xyz, smoothNL),
        dot(im[1].xyz, smoothNL),
        dot(im[2].xyz, smoothNL)
      ));
    }
    if (dot(smoothN, geomN) < 0.0) { smoothN = -smoothN; }
    let front = dot(geomN, dir) <= 0.0;
    info.isFrontFace = front;
    info.normal = select(-smoothN, smoothN, front);
    info.roughness = ts.normalRgh.w;
    info.albedo = ts.albedoMet.xyz;
    info.metalness = ts.albedoMet.w;
    info.emissive = ts.emissiveTrans.xyz;
    let w0 = 1.0 - bestU - bestV;
    info.uv = ts.uv01.xy * w0 + ts.uv01.zw * bestU + ts.uv2Meta.xy * bestV;
    info.atlasIdx = ts.uv2Meta.z;
    info.flipY = ts.uv2Meta.w;
    info.transmission = ts.emissiveTrans.w;
    info.ior = max(tg.v0.w, 1.0);
    info.attenuationDist = tg.e1.w;
  }
  return info;
}

@compute @workgroup_size(64, 1, 1)
fn traceCaustics(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let numPhotons = params.counts.x;
  if (idx >= numPhotons) { return; }
  if (params.counts.y == 0u || params.counts2.x == 0u) { return; }
  if (params.transBounds.w <= 1e-4 || params.tuning.x <= 1e-5 || params.tuning.y <= 1e-5) { return; }

  let frame = params.counts.w;
  var seed = pcgHash(idx * 1973u + frame * 9277u + 31337u);

  // Cranley-Patterson shifted Hammersley 2D low-discrepancy sample across all photons
  var frameSeed = pcgHash(frame * 9277u + 2654435761u);
  let shift = vec2<f32>(randFloat(&frameSeed), randFloat(&frameSeed));
  let uSample = vec2<f32>(
    fract((f32(idx) + 0.5) / f32(numPhotons) + shift.x),
    fract(f32(reverseBits(idx)) * (1.0 / 4294967296.0) + shift.y)
  );

  let L = params.lights[0];
  let center = params.transBounds.xyz;
  let radius = params.transBounds.w;

  var rayOrig: vec3<f32>;
  var rayDir: vec3<f32>;
  var photonFlux: vec3<f32>;
  var firstMaxT: f32;

  if (L.posType.w < 0.5) {
    // Point / area light: sample uniformly inside solid-angle cone subtending transBounds
    let lightPos = L.posType.xyz;
    let toCenter = center - lightPos;
    let distC = length(toCenter);
    let axis = select(vec3<f32>(0.0, -1.0, 0.0), toCenter / max(distC, 1e-4), distC > 1e-4);
    let sinMax = min(0.99, radius / max(distC, 0.05));
    let cosMax = sqrt(max(1.0 - sinMax * sinMax, 0.0));
    let cosTheta = mix(cosMax, 1.0, uSample.x);
    let sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
    let phi = TWO_PI * uSample.y;
    let tbn = buildTBN(axis);
    let localDir = vec3<f32>(sinTheta * cos(phi), sinTheta * sin(phi), cosTheta);

    rayOrig = lightPos;
    rayDir = normalize(tbn * localDir);
    let solidAngle = TWO_PI * (1.0 - cosMax);
    photonFlux = L.colorInt.xyz * (solidAngle / f32(numPhotons));
    firstMaxT = distC + radius + 1.0;
  } else {
    // Directional light: sample disk of radius transBounds.w orthogonal to -lightDir
    let lLen = length(L.posType.xyz);
    if (lLen < 1e-5) { return; }
    let toLight = L.posType.xyz / lLen;
    rayDir = -toLight;
    let tbn = buildTBN(rayDir);
    let disk = sampleDiskOffset(uSample) * radius;
    let launchDist = radius + 15.0;

    rayOrig = center + toLight * launchDist + tbn[0] * disk.x + tbn[1] * disk.y;
    let diskArea = PI * radius * radius;
    photonFlux = L.colorInt.xyz * (diskArea / f32(numPhotons));
    firstMaxT = launchDist + radius + 10.0;
  }

  // First hit: must intersect transmissive glass
  let hit = traceClosestHit(rayOrig, rayDir, 0.001, firstMaxT);
  if (!hit.hit || hit.transmission <= 0.05) { return; }

  // Enter glass surface via Snell refraction with zero-cost Monte Carlo Spectral RGB Cauchy Dispersion
  let specCh = (idx + params.counts.w) % 3u;
  let dispShift = select(select(-0.018, 0.0, specCh == 1u), 0.022, specCh == 2u);
  let specMask = select(
    select(vec3<f32>(3.0, 0.0, 0.0), vec3<f32>(0.0, 3.0, 0.0), specCh == 1u),
    vec3<f32>(0.0, 0.0, 3.0),
    specCh == 2u
  );

  var inGlass = true;
  var attenCol = hit.albedo;
  var attenDist = hit.attenuationDist;

  let ior0 = max(hit.ior + dispShift, 1.02);
  let eta0 = 1.0 / ior0;
  let refractDir0 = refract(rayDir, hit.normal, eta0);
  if (dot(refractDir0, refractDir0) < 1e-4) { return; }

  var throughput = specMask * hit.transmission * (1.0 - dielectricFresnel(dot(-rayDir, hit.normal), ior0));
  if (max(throughput.x, max(throughput.y, throughput.z)) < 1e-4) { return; }

  var orig = hit.pos - hit.normal * 0.0015;
  var dir = normalize(refractDir0);

  let cellSize = params.tuning.x;
  let invCell = 1.0 / cellSize;
  let maxPlane = cellSize * 0.35;
  let maxD2 = cellSize * cellSize * 0.48;
  let inv2Sig2 = 1.0 / max(2.0 * cellSize * cellSize * 0.16, 1e-4);

  // Trace up to 6 bounces through glass (refraction, Beer-Lambert, TIR) until opaque diffuse receiver
  for (var b = 0u; b < 6u; b = b + 1u) {
    let h = traceClosestHit(orig, dir, 0.001, 40.0);
    if (!h.hit) { return; }

    if (inGlass) {
      throughput = throughput * beerLambert(attenCol, attenDist, h.t);
      if (max(throughput.x, max(throughput.y, throughput.z)) < 1e-4) { return; }
    }

    if (h.transmission > 0.05) {
      let iorStep = max(h.ior + dispShift, 1.02);
      let etaStep = select(1.0 / iorStep, iorStep, inGlass);
      let tDir = refract(dir, h.normal, etaStep);
      if (dot(tDir, tDir) < 1e-4) {
        // Total Internal Reflection — stay inside current medium
        dir = normalize(reflect(dir, h.normal));
        orig = h.pos + h.normal * 0.0015;
      } else {
        let nextDir = normalize(tDir);
        let cosAir = select(abs(dot(dir, h.normal)), abs(dot(nextDir, h.normal)), inGlass);
        throughput = throughput * (1.0 - dielectricFresnel(cosAir, iorStep));
        if (max(throughput.x, max(throughput.y, throughput.z)) < 1e-4) { return; }
        if (!inGlass) {
          attenCol = h.albedo;
          attenDist = h.attenuationDist;
        }
        dir = nextDir;
        orig = h.pos - h.normal * 0.0015;
        inGlass = !inGlass;
      }
    } else {
      // Hit opaque diffuse receiver — splat caustic flux into matching L0 surfels
      let cell = vec3<i32>(floor(h.pos * invCell));
      let nb = normalBucket6(h.normal);
      let bucket = hashCell4(cell, nb, params.counts.z);
      let bucketInfo = hashMeta[bucket];
      let offset = bucketInfo.x;
      let count = min(bucketInfo.y, 24u);

      var wSum = 0.0;
      for (var i = 0u; i < count; i = i + 1u) {
        let sIdx = hashIndices[offset + i];
        if (sIdx >= params.counts2.x) { continue; }
        let g = gaussians[sIdx];
        if (dot(h.normal, g.normalRgh.xyz) <= 0.65) { continue; }
        let delta = g.posArea.xyz - h.pos;
        let planeDist = abs(dot(delta, h.normal));
        if (planeDist >= maxPlane) { continue; }
        let d2 = dot(delta, delta);
        if (d2 >= maxD2) { continue; }
        wSum = wSum + exp(-d2 * inv2Sig2);
      }

      if (wSum > 1e-5) {
        let invWSum = 1.0 / max(wSum, 1.0);
        let baseFlux = photonFlux * throughput * params.tuning.y;
        for (var i = 0u; i < count; i = i + 1u) {
          let sIdx = hashIndices[offset + i];
          if (sIdx >= params.counts2.x) { continue; }
          let g = gaussians[sIdx];
          if (dot(h.normal, g.normalRgh.xyz) <= 0.65) { continue; }
          let delta = g.posArea.xyz - h.pos;
          let planeDist = abs(dot(delta, h.normal));
          if (planeDist >= maxPlane) { continue; }
          let d2 = dot(delta, delta);
          if (d2 >= maxD2) { continue; }

          let w = exp(-d2 * inv2Sig2) * invWSum;
          let flux = min(baseFlux / max(g.posArea.w, 0.015), vec3<f32>(12.0)) * w;
          let rVal = clamp(flux.x * CAUSTIC_FIXED_SCALE, 0.0, 2000000.0);
          let gVal = clamp(flux.y * CAUSTIC_FIXED_SCALE, 0.0, 2000000.0);
          let bVal = clamp(flux.z * CAUSTIC_FIXED_SCALE, 0.0, 2000000.0);

          let baseSlot = sIdx * 4u;
          let rFixed = select(0u, u32(rVal + min(randFloat(&seed), 0.99999)), rVal > 1e-5);
          let gFixed = select(0u, u32(gVal + min(randFloat(&seed), 0.99999)), gVal > 1e-5);
          let bFixed = select(0u, u32(bVal + min(randFloat(&seed), 0.99999)), bVal > 1e-5);
          if (rFixed > 0u) { atomicAdd(&causticAccum[baseSlot + 0u], rFixed); }
          if (gFixed > 0u) { atomicAdd(&causticAccum[baseSlot + 1u], gFixed); }
          if (bFixed > 0u) { atomicAdd(&causticAccum[baseSlot + 2u], bFixed); }
        }
      }
      break;
    }
  }
}

@compute @workgroup_size(64, 1, 1)
fn resolveCaustics(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= params.counts2.x) { return; }

  let baseSlot = idx * 4u;
  let r = f32(atomicExchange(&causticAccum[baseSlot + 0u], 0u)) / CAUSTIC_FIXED_SCALE;
  let g = f32(atomicExchange(&causticAccum[baseSlot + 1u], 0u)) / CAUSTIC_FIXED_SCALE;
  let b = f32(atomicExchange(&causticAccum[baseSlot + 2u], 0u)) / CAUSTIC_FIXED_SCALE;

  let curCaustic = min(vec3<f32>(r, g, b), vec3<f32>(16.0));
  let prev = causticSmooth[idx];

  let reset = params.counts2.z != 0u || params.counts.w < 2u;
  let lightChanged = params.counts2.y != 0u;
  let alpha = select(select(0.06, 0.45, lightChanged), 1.0, reset);

  let blended = select(mix(prev.rgb, curCaustic, alpha), curCaustic, reset);
  let sampleCount = select(min(prev.w + 1.0, 256.0), 1.0, reset);
  causticSmooth[idx] = vec4<f32>(blended, sampleCount);
}
