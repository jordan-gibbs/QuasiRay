// Primary glass transport and transparent shadow connections.
// Combined with bvhCommon, surfaceHit and traceDielectric by the hybrid engine.

struct TraceParams {
  dims:        vec4<u32>, // 0..15:   x = traceW, y = traceH, z = fullW, w = fullH
  counts:      vec4<u32>, // 16..31:  x = numLights, y = tableMask, z = frameIndex, w = scaleDiv
  counts2:     vec4<u32>, // 32..47:  x = numEmissive, y = atlasTexCount, z = hasTransmissive, w = numInstances
  cameraPos:   vec4<f32>, // 48..63:  xyz = world cam pos, w = cellSize
  tuning:      vec4<f32>, // 64..79:  x = giGain, y = specGain, z = skyIntensity, w = hasHdriEnv (>0.5)
  skyColor:    vec4<f32>, // 80..95:  xyz = linear sky radiance, w = hdriExposure
  transBounds: vec4<f32>, // 96..111: xyz = glass bounding sphere center, w = radius
  lights:      array<Light, 8>,         // 112..367  (256 bytes)
  atlasRects:  array<vec4<f32>, 64>,    // 368..1391 (1024 bytes)
  instances:   array<TlasInstance, 16>, // 1392..3951 (2560 bytes)
  envCdfInfo:  vec4<f32>,               // 3952..3967 (x=envW, y=envH, z=totalLum, w=hasCdf)
  aperturePadding: array<vec4<f32>, 3>,
  rects: array<RectFrame, 8>,
};

@group(0) @binding(0) var<uniform> params: TraceParams;
@group(0) @binding(1) var worldPosTex: texture_2d<f32>;     // rgba32float exact FP32
@group(0) @binding(2) var worldNormTex: texture_2d<f32>;
@group(0) @binding(3) var albedoMetTex: texture_2d<f32>;
@group(0) @binding(4) var matExtraTex: texture_2d<f32>;     // r=transmission, g=ior, b=ao, a=invAttenDist
@group(0) @binding(5) var albedoAtlasTex: texture_2d<f32>;  // rgba8unorm-srgb
@group(0) @binding(6) var atlasSampler: sampler;
@group(0) @binding(7) var rawDirectIn: texture_2d<f32>;     // from opaque hybridTrace.wgsl
@group(0) @binding(8) var rawSpecIn: texture_2d<f32>;       // from opaque hybridTrace.wgsl
@group(0) @binding(9) var<storage, read> bvhNodes: array<BvhNode>;
@group(0) @binding(10) var<storage, read> triGeom: array<TriGeom>;
@group(0) @binding(11) var<storage, read> triShade: array<TriShade>;
@group(0) @binding(12) var<storage, read> gaussians: array<Gaussian>;
@group(0) @binding(13) var<storage, read> hashMeta: array<vec2<u32>>;
@group(0) @binding(14) var<storage, read> hashIndices: array<u32>;
@group(0) @binding(15) var rawDirectOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(16) var rawSpecOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(17) var envTex: texture_2d<f32>;
@group(0) @binding(18) var envSampler: sampler;

fn evalEnvRadiance(dir: vec3<f32>, sunDir: vec3<f32>) -> vec3<f32> {
  if (params.tuning.w > 0.5) {
    let eUV = dirToEquirectUV(dir);
    return textureSampleLevel(envTex, envSampler, eUV, 0.0).rgb * max(params.skyColor.w, 0.0);
  }
  return evalPhysicalSky(dir, sunDir, params.skyColor.xyz, params.tuning.z);
}

fn sampleHitAlbedo(hit: HitInfo) -> vec3<f32> {
  if (hit.atlasIdx >= 0.0 && params.counts2.y > 0u) {
    let idx = min(u32(hit.atlasIdx + 0.5), 63u);
    let rect = params.atlasRects[idx];
    let u = fract(hit.uv.x);
    let vRaw = fract(hit.uv.y);
    let v = select(vRaw, 1.0 - vRaw, hit.flipY > 0.5);
    let atlasUV = rect.xy + vec2<f32>(u, v) * rect.zw;
    let texCol = textureSampleLevel(albedoAtlasTex, atlasSampler, atlasUV, 0.0).rgb;
    return hit.albedo * texCol;
  }
  return hit.albedo;
}

// Single lean 2-Level Dynamic BLAS/TLAS 4-Wide SoA BVH4 traversal with compact 32-entry stack
fn traceClosestHit(orig: vec3<f32>, dir: vec3<f32>, tMin: f32, tMaxIn: f32) -> HitInfo {
  return traceSurface(orig, dir, tMin, tMaxIn, false);
}

// Shading an opaque endpoint only needs a yes/no connection to the light.
// Keep the closest hit for refraction and for ordered, tinted shadow paths.
fn traceSurface(orig: vec3<f32>, dir: vec3<f32>, tMin: f32, tMaxIn: f32, visibilityOnly: bool) -> HitInfo {
  let invDirW = safeInvDir(dir);
  let numInst = min(max(params.counts2.w, 1u), 16u);
  var stack: array<u32, 32>;
  var bestT = tMaxIn;
  var bestTri = 0u;
  var bestInst = 0u;
  var bestU = 0.0;
  var bestV = 0.0;
  var didHit = false;

  // Dynamic-first TLAS order: hero glass/metal in BLAS 1+ shrinks bestT immediately!
  for (var ii = 0u; ii < numInst; ii = ii + 1u) {
    let instIdx = numInst - 1u - ii;
    if (params.instances[instIdx].aabbMaxActive.w < 0.5) { continue; }

    var rOrig = orig;
    var rDir = dir;
    var rInvDir = invDirW;
    if (instIdx > 0u) {
      let dInst = intersectAABB(
        orig,
        invDirW,
        tMin,
        bestT,
        params.instances[instIdx].aabbMinRoot.xyz,
        params.instances[instIdx].aabbMaxActive.xyz
      );
      if (dInst >= bestT) { continue; }
      let im = params.instances[instIdx].invMatrix;
      rOrig = (im * vec4<f32>(orig, 1.0)).xyz;
      rDir = (im * vec4<f32>(dir, 0.0)).xyz;
      rInvDir = safeInvDir(rDir);
    }

    let rNegOrigInv = -rOrig * rInvDir;
    var sp = 0;
    var nodeMeta = bitcast<u32>(params.instances[instIdx].aabbMinRoot.w);

    loop {
      let triCount = nodeMeta >> 24u;
      if (triCount > 0u) {
        let firstTri = nodeMeta & 0x00ffffffu;
        for (var i = 0u; i < triCount; i = i + 1u) {
          let tid = firstTri + i;
          let tg = triGeom[tid];
          let tri = intersectTriangle(rOrig, rDir, tg, tMin, bestT, 1e-9);
          if (tri.hit) {
            if (visibilityOnly) {
              var block: HitInfo;
              block.hit = true;
              return block;
            }
            bestT = tri.t;
            bestTri = tid;
            bestInst = instIdx;
            bestU = tri.u;
            bestV = tri.v;
            didHit = true;
          }
        }
        if (sp == 0) { break; }
        sp = sp - 1;
        nodeMeta = stack[sp];
      } else {
        let node = bvhNodes[nodeMeta];
        let d4 = intersectBvh4(rNegOrigInv, rInvDir, tMin, bestT, node);
        let hitMax = min(bestT, 1e29);
        let h0 = d4.x < hitMax;
        let h1 = d4.y < hitMax;
        let h2 = d4.z < hitMax;
        let h3 = d4.w < hitMax;
        let hitMask = select(0u, 1u, h0) | select(0u, 2u, h1) | select(0u, 4u, h2) | select(0u, 8u, h3);
        if (hitMask == 0u) {
          if (sp == 0) { break; }
          sp = sp - 1;
          nodeMeta = stack[sp];
        } else if ((hitMask & (hitMask - 1u)) == 0u) {
          nodeMeta = select(
            select(node.childMeta.z, node.childMeta.w, h3),
            select(node.childMeta.x, node.childMeta.y, h1),
            h0 || h1
          );
        } else {
          var d0 = select(1e30, d4.x, h0); var m0 = node.childMeta.x;
          var d1 = select(1e30, d4.y, h1); var m1 = node.childMeta.y;
          var d2 = select(1e30, d4.z, h2); var m2 = node.childMeta.z;
          var d3 = select(1e30, d4.w, h3); var m3 = node.childMeta.w;
          if (d0 > d1) { let td = d0; d0 = d1; d1 = td; let tm = m0; m0 = m1; m1 = tm; }
          if (d2 > d3) { let td = d2; d2 = d3; d3 = td; let tm = m2; m2 = m3; m3 = tm; }
          if (d0 > d2) { let td = d0; d0 = d2; d2 = td; let tm = m0; m0 = m2; m2 = tm; }
          if (d1 > d3) { let td = d1; d1 = d3; d3 = td; let tm = m1; m1 = m3; m3 = tm; }
          if (d1 > d2) { let td = d1; d1 = d2; d2 = td; let tm = m1; m1 = m2; m2 = tm; }
          if (d3 < 1e29 && sp < 32) { stack[sp] = m3; sp = sp + 1; }
          if (d2 < 1e29 && sp < 32) { stack[sp] = m2; sp = sp + 1; }
          if (d1 < 1e29 && sp < 32) { stack[sp] = m1; sp = sp + 1; }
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
    let tgBest = triGeom[bestTri];
    let ts = triShade[bestTri];
    info.pos = orig + dir * bestT;
    let geomNLocal = ts.normalRgh.xyz;
    let smoothNLocal = interpolateTriNormal(ts, bestU, bestV);
    var geomN: vec3<f32>;
    var smoothN: vec3<f32>;
    if (bestInst > 0u) {
      let im = params.instances[bestInst].invMatrix;
      geomN = normalize(vec3<f32>(
        dot(im[0].xyz, geomNLocal),
        dot(im[1].xyz, geomNLocal),
        dot(im[2].xyz, geomNLocal)
      ));
      smoothN = normalize(vec3<f32>(
        dot(im[0].xyz, smoothNLocal),
        dot(im[1].xyz, smoothNLocal),
        dot(im[2].xyz, smoothNLocal)
      ));
    } else {
      geomN = normalize(geomNLocal);
      smoothN = normalize(smoothNLocal);
    }
    if (dot(smoothN, geomN) < 0.0) { smoothN = -smoothN; }
    let front = dot(geomN, dir) < 0.0;
    info.isFrontFace = front;
    info.normal = select(-smoothN, smoothN, front);
    info.geomNormal = select(-geomN, geomN, front);
    let surfaceId = u32(abs(ts.vNormPack.w));
    info.materialId = surfaceId & 255u;
    info.objectId = surfaceId >> 8u;
    info.instanceId = bestInst;
    info.roughness = ts.normalRgh.w;
    info.albedo = ts.albedoMet.xyz;
    info.metalness = ts.albedoMet.w;
    info.emissive = ts.emissiveTrans.xyz;
    let w0 = max(0.0, 1.0 - bestU - bestV);
    info.uv = ts.uv01.xy * w0 + ts.uv01.zw * bestU + ts.uv2Meta.xy * bestV;
    info.atlasIdx = ts.uv2Meta.z;
    info.flipY = ts.uv2Meta.w;
    info.transmission = ts.emissiveTrans.w;
    if (info.transmission > 0.05) {
      info.ior = tgBest.v0.w;
      info.attenuationDist = tgBest.e1.w;
      let medium = hitMaterials[info.materialId].absorptionThin;
      info.attenuationColor = medium.rgb;
      info.thinWall = medium.w > 0.5;
      if (info.materialId != 0u) { info.albedo = hitMaterials[info.materialId].tintFlags.rgb; }
    }
  }
  return info;
}

// O(1) Albedo-Demodulated Gaussian Surfel Cache irradiance (includes BVH-occluded direct soft shadows + multi-bounce)
fn queryGaussianCacheIrrad(pos: vec3<f32>, normal: vec3<f32>) -> vec4<f32> {
  let cellSize = params.cameraPos.w;
  let invCell = 1.0 / cellSize;
  let cell = vec3<i32>(floor(pos * invCell));
  let nb = normalBucket6(normal);
  let bucket = hashCell4(cell, nb, params.counts.y);
  let bucketInfo = hashMeta[bucket];
  let offset = bucketInfo.x;
  let count = min(bucketInfo.y, 24u);

  var irradSum = vec3<f32>(0.0);
  var wSum = 0.0;
  let inv2Sig2 = 1.0 / max(2.0 * cellSize * cellSize * 0.45, 1e-4);

  for (var i = 0u; i < count; i = i + 1u) {
    let g = gaussians[hashIndices[offset + i]];
    let gNorm = g.normalRgh.xyz;
    let ndot = dot(normal, gNorm);
    if (ndot < 0.55) { continue; }
    let delta = g.posArea.xyz - pos;
    let planeDist = abs(dot(delta, normal));
    if (planeDist > cellSize * 0.30) { continue; }
    let gDiffAlb = g.albedoMet.xyz * (1.0 - g.albedoMet.w);
    if (max(gDiffAlb.r, max(gDiffAlb.g, gDiffAlb.b)) < 0.03) { continue; }
    let d2 = dot(delta, delta);
    let w = exp(-d2 * inv2Sig2) * (ndot * ndot);
    let nonEmiRad = max(g.radCount.xyz - g.emissiveId.xyz, vec3<f32>(0.0));
    let gIrrad = min(nonEmiRad / max(gDiffAlb, vec3<f32>(0.04)), vec3<f32>(16.0));
    irradSum = irradSum + gIrrad * w;
    wSum = wSum + w;
  }

  if (wSum > 1e-5) {
    return vec4<f32>(irradSum / wSum, min(wSum, 1.0));
  }
  return vec4<f32>(0.0);
}

struct GlassLightSample {
  dir: vec3<f32>,
  flux: vec3<f32>,
  maxT: f32,
};

fn glassLightAt(li: u32, p: vec3<f32>, u: vec2<f32>) -> GlassLightSample {
  let light = params.lights[li];
  if (light.posType.w >= 0.5) {
    return GlassLightSample(normalize(sampleShadowVector(light.posType.xyz, light.colorInt.w, u)), light.colorInt.rgb, 140.0);
  }
  let rect = light.posType.w < -0.5;
  var center = light.posType.xyz;
  if (rect) { center = rectPosition(light, params.rects[li], u); }
  let delta = sampleShadowVector(center - p, light.colorInt.w, u);
  let d2 = max(dot(delta, delta), 1e-8);
  let dist = sqrt(d2);
  let dir = delta / dist;
  var flux = light.colorInt.rgb / max(d2, 1e-5);
  if (rect) { flux *= rectCosine(params.rects[li], dir); }
  return GlassLightSample(dir, flux, max(dist - 0.001, 0.0001));
}

// Straight connections to the sampled light. A transparent surface attenuates
// the connection and traversal continues, so a second opaque blocker still wins.
// Alpha marks whether the connection actually touched any transparent geometry.
fn glassVisibility(origin: vec3<f32>, light: GlassLightSample) -> vec4<f32> {
  var pos = origin;
  var remain = light.maxT;
  var vis = vec3<f32>(1.0);
  var crossed = 0.0;
  var media = airMedia();
  for (var step = 0u; step < 17u; step++) {
    let h = traceClosestHit(pos, light.dir, 0.0001, remain);
    if (!h.hit) { return vec4<f32>(vis, crossed); }
    if (h.transmission <= 0.05) { return vec4<f32>(0.0); }
    crossed = 1.0;
    let next = crossInterface(media, h);
    let eta = media.inner.w / select(next.inner.w, max(h.ior, 1.0), h.thinWall);
    let f = interfaceFresnel(abs(dot(h.normal, light.dir)), eta, h.thinWall);
    vis *= exp(-media.inner.xyz * h.t);
    if (!buriedExit(media, h)) {
      vis *= glassTint(sampleHitAlbedo(h), h.thinWall) * ((1.0 - f) * h.transmission);
    }
    if (max(vis.r, max(vis.g, vis.b)) < 0.001) { return vec4<f32>(0.0); }
    media = next;
    pos = h.pos + light.dir * 0.0002;
    remain -= h.t + 0.0002;
    if (remain <= 0.0001) { return vec4<f32>(vis, crossed); }
  }
  return vec4<f32>(0.0);
}

// Resolve the endpoint of a reflected ray from the light cache and the
// detailed surface atlas. Its path weight already accounts for any windows.
fn glassEndpoint(path: GlassPath, sunDir: vec3<f32>) -> vec3<f32> {
  if (all(path.weight <= vec3<f32>(0.0))) { return vec3<f32>(0.0); }
  let h = path.surface;
  if (!h.hit) { return path.weight * evalEnvRadiance(path.dir, sunDir); }
  let alb = sampleHitAlbedo(h);
  let f0 = mix(surfaceDielectricF0(h), alb, h.metalness);
  let brdf = envBRDFApprox(f0, h.roughness, max(-dot(path.dir, h.normal), 0.001));
  let diff = (vec3<f32>(1.0) - brdf) * alb * (1.0 - h.metalness);
  // An opaque termination inside a barrel cannot receive an unoccluded
  // copy of the studio environment. Only a ray miss reaches the sky.
  let cached = queryGaussianCacheIrrad(h.pos, h.normal);
  return path.weight * (h.emissive + diff * cached.rgb);
}

// A primary transmitted ray can end on a nearby surface inside a housing.
// Use the actual mapped normal and roughness and trace the outgoing glossy
// sample through glass again so the barrel can occlude the environment.
fn shadeThroughGlass(path: GlassPath, sunDir: vec3<f32>, px: vec2<u32>, frame: u32) -> vec3<f32> {
  let h = path.surface;
  if (!h.hit) { return glassEndpoint(path, sunDir); }
  let view = -path.dir;
  let n = h.normal;
  let nv = max(dot(view, n), 0.001);
  let r = clamp(h.roughness, 0.04, 1.0);
  let alb = sampleHitAlbedo(h);
  let f0 = mix(surfaceDielectricF0(h), alb, h.metalness);
  let diff = (vec3<f32>(1.0) - envBRDFApprox(f0, r, nv)) * alb * (1.0 - h.metalness);
  let origin = h.pos + h.geomNormal * 0.0002;
  var directDiff = vec3<f32>(0.0);
  var directSpec = vec3<f32>(0.0);
  for (var li = 0u; li < min(params.counts.x, 8u); li++) {
    let light = glassLightAt(li, h.pos, pixelR2Sample(px, frame, 1u + 2u * li));
    let nl = dot(n, light.dir);
    if (nl > 0.0 && dot(h.geomNormal, light.dir) > 0.0) {
      // As in the reference, a direct connection from an interior hit
      // cannot cross another solid refractor. That path needs a new bounce.
      let block = traceSurface(origin, light.dir, 0.0001, light.maxT, true);
      if (block.hit) { continue; }
      let flux = light.flux * nl;
      directDiff += flux * INV_PI;
      directSpec += evalDirectGGX(n, view, light.dir, f0, r) * flux;
    }
  }

  var indirect = vec3<f32>(0.0);
  if (path.remaining > 0u) {
    // One importance-sampled continuation for either diffuse or glossy
    // transport. The enclosure itself can now block softboxes and skylight.
    let pSpec = clamp(max(f0.r, max(f0.g, f0.b)), 0.08, 0.98);
    let u = pixelR2Sample(px, frame, 43u);
    var outDir = vec3<f32>(0.0);
    var factor = vec3<f32>(0.0);
    var cone = 1.0;
    if (randIndep(px, frame, 45u) < pSpec) {
      let basis = buildTBN(n);
      let alpha = max(r * r, 0.0016);
      let halfVec = normalize(basis * sampleGGXVNDF(transpose(basis) * view, alpha, u));
      outDir = reflect(path.dir, halfVec);
      factor = fresnelSchlick(max(dot(view, halfVec), 0.0), f0) * smithG2OverG1(nv, max(0.0, dot(outDir, n)), alpha) / pSpec;
      cone = r;
    } else {
      outDir = sampleCosineHemisphere(u, n);
      factor = diff / (1.0 - pSpec);
    }
    if (dot(outDir, h.geomNormal) > 0.0 && dot(outDir, n) > 0.0) {
      let first = traceClosestHit(origin, outDir, 0.0001, 120.0);
      let bounce = followSpecular(first, outDir, cone, px, frame, 500u, path.remaining);
      indirect = factor * glassEndpoint(bounce, sunDir);
    }
  }
  return path.weight * (h.emissive + directDiff * diff + directSpec + indirect);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let tx = gid.x;
  let ty = gid.y;
  let traceW = params.dims.x;
  let traceH = params.dims.y;
  if (tx >= traceW || ty >= traceH) { return; }

  let scaleDiv = params.counts.w;
  let sx = min(tx * scaleDiv, params.dims.z - 1u);
  let sy = min(ty * scaleDiv, params.dims.w - 1u);
  let fullCoord = vec2<i32>(i32(sx), i32(sy));
  let outCoord = vec2<i32>(i32(tx), i32(ty));

  let probe = textureLoad(rawDirectIn, outCoord, 0);
  var curDirect = vec4<f32>(select(probe.rgb, vec3<f32>(0.0), probe.rgb > vec3<f32>(1.5)), probe.a);
  let curSpec = textureLoad(rawSpecIn, outCoord, 0);
  let matExtra = textureLoad(matExtraTex, fullCoord, 0);

  // Do not revisit every opaque shadow in an interior with a small glass
  // object. The first pass recorded exactly which light rays hit glass.
  let needsShadow = any(probe.rgb > vec3<f32>(1.5));
  // A fresh optical path always writes AO=1. Negative AO on glass
  // marks validated static history, with refraction already in curSpec.
  if ((matExtra.r <= 0.05 || probe.a < 0.0) && !needsShadow) {
    textureStore(rawDirectOut, outCoord, curDirect);
    textureStore(rawSpecOut, outCoord, curSpec);
    return;
  }
  let wp = textureLoad(worldPosTex, fullCoord, 0);
  let wn = textureLoad(worldNormTex, fullCoord, 0);
  let am = textureLoad(albedoMetTex, fullCoord, 0);

  if (wp.w < 0.5 || dot(wn.xyz, wn.xyz) < 0.05) {
    textureStore(rawDirectOut, outCoord, curDirect);
    textureStore(rawSpecOut, outCoord, curSpec);
    return;
  }

  let worldPos = wp.xyz;
  let worldNorm = normalize(wn.xyz);
  let rawRoughness = clamp(wn.w, 0.0, 1.0);
  let viewDir = normalize(params.cameraPos.xyz - worldPos);

  let frame = params.counts.z;
  let numLights = min(params.counts.x, 8u);
  let px = vec2<u32>(tx, ty);

  var sunDir = normalize(vec3<f32>(0.3, 0.9, 0.3));
  if (numLights > 0u && params.lights[0].posType.w >= 0.5 && dot(params.lights[0].posType.xyz, params.lights[0].posType.xyz) > 1e-6) {
    sunDir = normalize(params.lights[0].posType.xyz);
  }

  let rawFace = evalGeomNormal(worldPosTex, fullCoord, i32(params.dims.z), i32(params.dims.w), worldNorm);
  let face = select(rawFace, worldNorm, dot(rawFace, viewDir) <= 0.0);
  if (needsShadow) {
    let count = select(numLights, 2u, numLights > 3u);
    let origin = worldPos + face * 0.0004;
    for (var li = 0u; li < count; li++) {
      if (probe[li] < 1.5) { continue; }
      let light = glassLightAt(li, worldPos, pixelR2Sample(px, frame, 1u + li * 2u));
      let vis = glassVisibility(origin, light);
      if (vis.a > 0.5) {
        if (numLights == 1u) {
          curDirect = vec4<f32>(vis.rgb, curDirect.a);
        } else {
          curDirect[li] = dot(vis.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        }
      }
    }
  }

  if (matExtra.r > 0.05) {
    let thin = am.w < -0.5;
    let id = select(am.w, -1.0 - am.w, thin);
    let ior = clamp(matExtra.g, 1.0, 4.0);
    // Only the optical path changes position. Keep shadow connections
    // at the original pixel and never step across a label, layer or rim.
    var origin = worldPos;
    var normal = worldNorm;
    var incident = -viewDir;
    var surface = face;
    let phase = (vec2u(params.counts2.z) >> vec2u(24u, 26u)) & vec2u(3u);
    if (any(phase != vec2u(0u))) {
      let delta = vec2i(phase & vec2u(1u)) - vec2i(phase >> vec2u(1u));
      let alt = clamp(fullCoord + delta, vec2i(0), vec2i(params.dims.zw) - 1);
      let wp2 = textureLoad(worldPosTex, alt, 0);
      let wn2 = textureLoad(worldNormTex, alt, 0).xyz;
      let altMat = textureLoad(matExtraTex, alt, 0);
      if (wp2.w > 0.5 && dot(wn2, normal) > 0.995 &&
          abs(dot(wp2.xyz - worldPos, face)) < 0.00018 &&
          altMat.r > 0.05 && altMat.g == matExtra.g && textureLoad(albedoMetTex, alt, 0).w == am.w) {
        origin = wp2.xyz;
        normal = normalize(wn2);
        incident = normalize(origin - params.cameraPos.xyz);
        surface = evalGeomNormal(worldPosTex, alt, i32(params.dims.z), i32(params.dims.w), normal);
        if (dot(surface, incident) >= 0.0) { surface = normal; }
      }
    }
    let front = scatterGlass(incident, normal, surface, 1.0 / ior, rawRoughness, thin,
                             pixelR2Sample(px, frame, 37u));
    let optical = (u32(hitMaterials[u32(clamp(id, 0.0, 255.0))].tintFlags.w) & 8u) != 0u;
    let detailed = (params.counts2.z & 16u) != 0u || optical;
    let transWeight = (1.0 - front.F) * front.transmitG * glassTint(am.rgb, thin);
    var radiance = vec3<f32>(0.0);
    var ghost: InternalReflection;
    // Keep a single copy of the expensive traversal in the GPU program.
    // Reflection, transmission and one sampled internal reflection take turns.
    for (var branch = 0u; branch < 3u; branch++) {
      var start = origin + surface * 0.0002;
      var dir = front.reflected;
      var media = airMedia();
      var weight = vec3<f32>(front.F * front.reflectG);
      var limit = glassBudget();
      if (branch == 1u) {
        if (front.F >= 1.0) { break; }
        start = origin - surface * 0.0002;
        dir = front.transmitted;
        weight = transWeight;
        if (!thin) {
          let dist = select(1000.0, 1.0 / max(matExtra.a, 1e-6), matExtra.a > 0.0);
          media.inner = glassLayer(ior, glassAbsorption(id), dist);
          media.ids = u32(id);
        }
      } else if (branch == 2u) {
        if (ghost.total <= 0.0001 || ghost.remaining == 0u) { break; }
        start = ghost.origin;
        dir = ghost.dir;
        media = ghost.media;
        weight = transWeight * ghost.weight * ghost.total;
        limit = ghost.remaining;
      }
      if (max(weight.x, max(weight.y, weight.z)) < 0.0001) { continue; }
      let first = traceClosestHit(start, dir, 0.0001, 120.0);
      let path = walkGlass(first, dir, media, rawRoughness, px, frame, (branch + 1u) * 100u,
                           limit, branch == 1u && detailed, optical, &ghost);
      // For coated optics the barrel is lit from the cache. A second
      // stochastic continuation here would add fireflies to a sharp image.
      if (optical) {
        radiance += weight * glassEndpoint(path, sunDir);
      } else {
        radiance += weight * shadeThroughGlass(path, sunDir, px, frame);
      }
    }
    // The opaque pass supplies direct visibility at this very interface.
    // Clamp only the final weighted energy to the representable FP16 range.
    textureStore(rawDirectOut, outCoord, curDirect);
    let finalColor = clamp(radiance * params.tuning.y, vec3<f32>(0.0), vec3<f32>(65504.0));
    textureStore(rawSpecOut, outCoord, vec4<f32>(finalColor, 0.0));
    return;
  }

  textureStore(rawDirectOut, outCoord, curDirect);
  textureStore(rawSpecOut, outCoord, curSpec);
}
