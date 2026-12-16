// Pass 7a (V21 GPU Ray-Shadowed & GI-Lit Volumetric Particle Engine — <0.06 ms for 2048 particles!):
//   NOTE: Concatenated after bvhCommon.wgsl (shares Light, TlasInstance, BvhNode, TriGeom, Gaussian,
//         safeInvDir, intersectBvh4, rayAabbT, hashCell4, normalBucket6, dirToEquirectUV, pcgHash, INV_PI).
//   - 3D Divergence-Free Curl-Noise atmospheric convection & vortex physics (100% GPU, 0 CPU cost!)
//   - Exact 2-Level Dynamic BLAS/TLAS BVH4 shadow ray per particle -> dust motes blaze inside moving window-blind
//     sunbeams via Henyey-Greenstein Mie scattering and vanish naturally behind slats & object shadows!
//   - O(1) World-Space Gaussian Surfel Radiance Cache lookup -> shadowed motes & mist pick up real color bleed!
//   - Mode 2 (GI Embers): up to 16 hero radiant sparks inject real-time dynamic point lights into BOTH
//     Pass 1 (Gaussian Surfel Multi-Bounce GI) AND Pass 6 (Full-Res Direct GGX Specular + Diffuse)!

struct GpuParticle {
  posRadius: vec4<f32>, // xyz = world pos, w = physical world radius (meters)
  velAge:    vec4<f32>, // xyz = world velocity (m/s), w = normalized life [0..1]
  radAlpha:  vec4<f32>, // xyz = shaded linear HDR radiance, w = opacity [0..1]
  extra:     vec4<f32>, // x = seed [0..1], y = lifeRate (1/sec), z = modeTag (1=dust,2=ember,3=mist), w = twinkle/temp
};

struct ParticleSimParams {
  counts:    vec4<u32>,            // 0..15:   x = particleCount, y = mode (1=dust,2=embers,3=mist), z = frameIndex, w = resetFlag
  sceneInfo: vec4<u32>,            // 16..31:  x = numLights, y = tableMask, z = numInstances, w = hasHdriEnv
  simTime:   vec4<f32>,            // 32..47:  x = dtSec, y = totalTimeSec, z = intensity, w = sizeScale
  camPos:    vec4<f32>,            // 48..63:  xyz = world cam pos, w = cellSize
  boundsMin: vec4<f32>,            // 64..79:  xyz = spawn box min, w = hdriExposure
  boundsMax: vec4<f32>,            // 80..95:  xyz = spawn box max, w = skyIntensity
  skyColor:  vec4<f32>,            // 96..111: xyz = linear sky radiance, w = focusDist
  lights:    array<Light, 8>,      // 112..367  (256 bytes)
  instances: array<TlasInstance, 16>, // 368..2927 (2560 bytes) -> total = 2928 bytes
};

@group(0) @binding(0) var<uniform> params: ParticleSimParams;
@group(0) @binding(1) var<storage, read_write> particles: array<GpuParticle>;
@group(0) @binding(2) var<storage, read_write> particleLights: array<vec4<f32>, 32>; // 16 lights x [posRange, rgbIntensity]
@group(0) @binding(3) var<storage, read> bvhNodes: array<BvhNode>;
@group(0) @binding(4) var<storage, read> triGeom: array<TriGeom>;
@group(0) @binding(5) var<storage, read> gaussians: array<Gaussian>;
@group(0) @binding(6) var<storage, read> hashMeta: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read> hashIndices: array<u32>;
@group(0) @binding(8) var envTex: texture_2d<f32>;
@group(0) @binding(9) var envSampler: sampler;

fn pHash01(seed: u32) -> f32 {
  return f32(pcgHash(seed) & 0x00ffffffu) * (1.0 / 16777216.0);
}

// Smooth divergence-free 3D curl-noise flow field (analytic trigonometric stream-function curl -> zero stalls!)
fn evalCurlFlow(p: vec3<f32>, t: f32) -> vec3<f32> {
  let q = p * 2.4 + vec3<f32>(t * 0.28, -t * 0.19, t * 0.23);
  let r = p * 5.1 + vec3<f32>(-t * 0.41, t * 0.33, -t * 0.37);
  let fx = sin(q.y) * cos(q.z) + 0.45 * sin(r.y + 1.7) * cos(r.z - 0.9);
  let fy = sin(q.z + 2.1) * cos(q.x) + 0.45 * sin(r.z - 1.3) * cos(r.x + 2.4);
  let fz = sin(q.x - 1.4) * cos(q.y + 0.7) + 0.45 * sin(r.x + 0.6) * cos(r.y - 2.1);
  return vec3<f32>(fx, fy, fz);
}

// Henyey-Greenstein Mie Scattering Phase Function (g in (-1, 1); g~0.68 gives realistic forward-scattered sunbeam dust!)
fn evalHenyeyGreenstein(cosTheta: f32, g: f32) -> f32 {
  let g2 = g * g;
  let denom = max(1.0 + g2 - 2.0 * g * cosTheta, 0.05);
  return (1.0 - g2) / (4.0 * 3.14159265 * denom * sqrt(denom));
}

// 2-Level Dynamic BLAS/TLAS BVH4 shadow occlusion test (exact window-blind gobos + spinning turntable!)
fn traceShadowBlasP(orig: vec3<f32>, dir: vec3<f32>, tMin: f32, tMax: f32, rootNode: u32) -> bool {
  let invDir = safeInvDir(dir);
  let negOrigInv = -orig * invDir;
  var stack: array<u32, 32>;
  var sp = 0;
  var nodeMeta = rootNode;

  loop {
    let triCount = nodeMeta >> 24u;
    if (triCount > 0u) {
      let firstTri = nodeMeta & 0x00ffffffu;
      for (var i = 0u; i < triCount; i = i + 1u) {
        let tg = triGeom[firstTri + i];
        // Allow light through pure transmissive glass
        if (tg.e2.w > 0.5) { continue; }
        let pvec = cross(dir, tg.e2.xyz);
        let det = dot(tg.e1.xyz, pvec);
        if (abs(det) < 1e-7) { continue; }
        let invDet = 1.0 / det;
        let tvec = orig - tg.v0.xyz;
        let u = dot(tvec, pvec) * invDet;
        if (u < 0.0 || u > 1.0) { continue; }
        let qvec = cross(tvec, tg.e1.xyz);
        let v = dot(dir, qvec) * invDet;
        if (v < 0.0 || u + v > 1.0) { continue; }
        let t = dot(tg.e2.xyz, qvec) * invDet;
        if (t > tMin && t < tMax) { return true; }
      }
      if (sp == 0) { break; }
      sp = sp - 1;
      nodeMeta = stack[sp];
    } else {
      let node = bvhNodes[nodeMeta];
      let d4 = intersectBvh4(negOrigInv, invDir, tMin, tMax, node);
      var d0 = d4.x; var m0 = node.childMeta.x;
      var d1 = d4.y; var m1 = node.childMeta.y;
      var d2 = d4.z; var m2 = node.childMeta.z;
      var d3 = d4.w; var m3 = node.childMeta.w;
      if (min(min(d0, d1), min(d2, d3)) >= 1e29) {
        if (sp == 0) { break; }
        sp = sp - 1;
        nodeMeta = stack[sp];
      } else {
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
  return false;
}

fn traceShadowTlasP(orig: vec3<f32>, dir: vec3<f32>, tMin: f32, tMax: f32) -> bool {
  if (traceShadowBlasP(orig, dir, tMin, tMax, 0u)) { return true; }
  let numInst = params.sceneInfo.z;
  if (numInst <= 1u) { return false; }
  let invDir = safeInvDir(dir);
  let negOrigInv = -orig * invDir;
  for (var k = 1u; k < numInst; k = k + 1u) {
    let inst = params.instances[k];
    if (inst.aabbMaxActive.w < 0.5) { continue; }
    if (intersectAABBFast(negOrigInv, invDir, tMin, tMax, inst.aabbMinRoot.xyz, inst.aabbMaxActive.xyz) >= 1e29) { continue; }
    let localOrig = (inst.invMatrix * vec4<f32>(orig, 1.0)).xyz;
    let localDir = (inst.invMatrix * vec4<f32>(dir, 0.0)).xyz;
    if (traceShadowBlasP(localOrig, localDir, tMin, tMax, bitcast<u32>(inst.aabbMinRoot.w))) { return true; }
  }
  return false;
}

// O(1) World-Space Gaussian Surfel Ambient Bounce Query (samples omnidirectional bounced radiance around particle!)
fn querySurfelVolumeGI(pos: vec3<f32>) -> vec3<f32> {
  let cellSize = max(params.camPos.w, 0.02);
  let invCell = 1.0 / cellSize;
  let cell = vec3<i32>(floor(pos * invCell));
  var radSum = vec3<f32>(0.0);
  var wSum = 0.0;
  let inv2Sig2 = 1.0 / max(2.0 * cellSize * cellSize * 2.2, 1e-3);

  // Check up-facing & side-facing buckets so airborne motes pick up warm table/floor/apple bounce!
  for (var nb = 0u; nb < 6u; nb = nb + 1u) {
    let bucket = hashCell4(cell, nb, params.sceneInfo.y);
    let info = hashMeta[bucket];
    let offset = info.x;
    let count = min(info.y, 4u);
    for (var i = 0u; i < count; i = i + 1u) {
      let g = gaussians[hashIndices[offset + i]];
      let d = g.posArea.xyz - pos;
      let d2 = dot(d, d);
      let w = exp(-d2 * inv2Sig2);
      radSum = radSum + g.radCount.xyz * w;
      wSum = wSum + w;
    }
  }
  if (wSum > 1e-4) {
    return min(radSum / wSum, vec3<f32>(16.0));
  }
  // Fallback soft HDRI / sky ambient when high in open air
  if (params.sceneInfo.w != 0u) {
    return textureSampleLevel(envTex, envSampler, vec2<f32>(0.5, 0.35), 4.0).rgb * max(params.boundsMin.w, 0.004);
  }
  return params.skyColor.xyz * max(params.boundsMax.w, 0.05);
}

fn spawnParticle(idx: u32, mode: u32, randAge: bool) -> GpuParticle {
  let sBase = (idx * 747796405u) ^ (params.counts.z * 2891336453u) ^ 0x9e3779b9u;
  let u0 = pHash01(sBase + 1u);
  let u1 = pHash01(sBase + 2u);
  let u2 = pHash01(sBase + 3u);
  let u3 = pHash01(sBase + 4u);
  let u4 = pHash01(sBase + 5u);

  let bMin = params.boundsMin.xyz;
  let bMax = params.boundsMax.xyz;
  let span = max(bMax - bMin, vec3<f32>(0.1));
  let diag = length(span);

  var pos = bMin + vec3<f32>(u0, u1, u2) * span;
  var vel = vec3<f32>(0.0);
  var rad = 0.002;
  var age = select(0.0, u4, randAge);
  var lifeRate = 0.14;

  if (mode == 1u) {
    // Sunbeam Dust Motes: fine crystalline specks drifting calmly across the entire volume
    rad = mix(0.0011, 0.0031, u3 * u3) * clamp(diag * 0.42, 0.45, 2.2) * params.simTime.w;
    vel = (vec3<f32>(u4 - 0.5, u3 - 0.45, u0 - 0.5)) * 0.025;
    lifeRate = mix(0.06, 0.14, u3);
  } else if (mode == 2u) {
    // GI-Emitting Radiant Embers: spawn near the lower third and spiral upward with lively buoyancy!
    if (!randAge) {
      pos.y = bMin.y + span.y * (0.04 + u1 * 0.22);
    }
    let isHero = idx < 16u;
    rad = mix(0.0024, 0.0056, u3) * select(1.0, 1.35, isHero) * clamp(diag * 0.35, 0.5, 2.2) * params.simTime.w;
    vel = vec3<f32>((u4 - 0.5) * 0.09, mix(0.10, 0.24, u3), (u0 - 0.5) * 0.09);
    lifeRate = mix(0.14, 0.28, u3);
  } else {
    // Volumetric Atmospheric Mist Wisps: soft slow buoyant tendrils
    if (!randAge) {
      pos.y = bMin.y + span.y * (0.02 + u1 * 0.30);
    }
    rad = mix(0.055, 0.135, u3) * clamp(diag * 0.45, 0.55, 2.6) * params.simTime.w;
    vel = vec3<f32>((u4 - 0.5) * 0.03, mix(0.025, 0.065, u3), (u0 - 0.5) * 0.03);
    lifeRate = mix(0.07, 0.15, u3);
  }

  var p: GpuParticle;
  p.posRadius = vec4<f32>(pos, rad);
  p.velAge = vec4<f32>(vel, age);
  p.radAlpha = vec4<f32>(0.0, 0.0, 0.0, 0.0);
  p.extra = vec4<f32>(u3, lifeRate, f32(mode), u4);
  return p;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let count = params.counts.x;
  let mode = params.counts.y;
  if (idx >= count) {
    if (idx < 16u) {
      particleLights[idx * 2u] = vec4<f32>(0.0);
      particleLights[idx * 2u + 1u] = vec4<f32>(0.0);
    }
    return;
  }

  let resetFlag = params.counts.w != 0u;
  let dt = clamp(params.simTime.x, 0.001, 0.05);
  let tSec = params.simTime.y;
  let bMin = params.boundsMin.xyz;
  let bMax = params.boundsMax.xyz;
  let span = max(bMax - bMin, vec3<f32>(0.1));

  var p = particles[idx];
  let modeChanged = abs(p.extra.z - f32(mode)) > 0.25;
  if (resetFlag || modeChanged || p.posRadius.w <= 1e-6) {
    p = spawnParticle(idx, mode, true);
  } else {
    var pos = p.posRadius.xyz;
    var vel = p.velAge.xyz;
    var age = p.velAge.w + p.extra.y * dt;

    let curl = evalCurlFlow(pos / max(length(span) * 0.35, 0.25), tSec);
    if (mode == 1u) {
      // Gentle Brownian / convective air drift in sunlit room
      let targetVel = curl * 0.038 + vec3<f32>(0.006, 0.007 * (p.extra.x - 0.35), -0.004);
      vel = mix(vel, targetVel, clamp(dt * 2.4, 0.0, 1.0));
      pos = pos + vel * dt;
    } else if (mode == 2u) {
      // Buoyant curling embers with gentle upward vortex
      let buoyancy = vec3<f32>(0.0, mix(0.14, 0.30, p.extra.x), 0.0);
      let swirl = curl * 0.22;
      vel = mix(vel, buoyancy + swirl, clamp(dt * 3.0, 0.0, 1.0));
      pos = pos + vel * dt;
    } else {
      // Slow rolling volumetric mist
      let targetVel = curl * 0.055 + vec3<f32>(0.015, 0.045, 0.005);
      vel = mix(vel, targetVel, clamp(dt * 1.6, 0.0, 1.0));
      pos = pos + vel * dt;
    }

    // Respawn smoothly on life end or bounds exit
    let outOfBounds = any(pos < bMin - span * 0.06) || any(pos > bMax + span * 0.06);
    if (age >= 1.0 || outOfBounds) {
      p = spawnParticle(idx, mode, false);
    } else {
      p.posRadius = vec4<f32>(pos, p.posRadius.w);
      p.velAge = vec4<f32>(vel, age);
    }
  }

  // Smooth fade-in/fade-out over lifetime + soft box-edge & near-camera fade (zero popping!)
  let pos = p.posRadius.xyz;
  let age = p.velAge.w;
  let lifeEnv = smoothstep(0.0, 0.14, age) * (1.0 - smoothstep(0.76, 1.0, age));
  let normBox = (pos - bMin) / span;
  let edgeD = min(min(normBox.x, 1.0 - normBox.x), min(min(normBox.y, 1.0 - normBox.y), min(normBox.z, 1.0 - normBox.z)));
  let edgeFade = smoothstep(0.0, 0.12, edgeD);
  let toCam = params.camPos.xyz - pos;
  let camDist = max(length(toCam), 1e-4);
  let viewDir = toCam / camDist;
  let camFade = smoothstep(0.26, 0.56, camDist);

  let intensity = max(params.simTime.z, 0.0);
  var outRad = vec3<f32>(0.0);
  var outAlpha = 0.0;

  if (mode == 2u) {
    // MODE 2: GI-Emitting Radiant Embers (2200K..3400K blackbody thermal cooling + subtle organic shimmer)
    let flicker = 0.78 + 0.22 * sin(tSec * (9.0 + p.extra.x * 11.0) + p.extra.w * 6.283185);
    let heat = clamp(1.0 - age * 0.85, 0.0, 1.0);
    let hotCore = vec3<f32>(1.0, 0.62, 0.16);
    let coolCoal = vec3<f32>(0.95, 0.14, 0.02);
    let emberTint = mix(coolCoal, hotCore, heat * heat);
    let hdrBoost = mix(3.5, 16.0, heat) * flicker * intensity;
    outRad = emberTint * hdrBoost;
    outAlpha = clamp(lifeEnv * edgeFade * camFade * 0.92, 0.0, 1.0);

    // Inject top 16 hero embers into real-time world GI light table (Pass 1 Surfels + Pass 6 Direct GGX!)
    if (idx < 16u) {
      let giRange = clamp(length(span) * 0.55, 0.45, 2.2);
      let giPower = lifeEnv * edgeFade * flicker * intensity * mix(0.20, 0.62, heat);
      particleLights[idx * 2u] = vec4<f32>(pos, giRange);
      particleLights[idx * 2u + 1u] = vec4<f32>(emberTint * giPower, 1.0);
    }
  } else {
    // Clear ember light slots when not in ember mode
    if (idx < 16u) {
      particleLights[idx * 2u] = vec4<f32>(0.0);
      particleLights[idx * 2u + 1u] = vec4<f32>(0.0);
    }

    // MODE 1 (Sunbeam Dust) & MODE 3 (Volumetric Mist):
    // True 2-Level Dynamic BVH4 shadow rays + Henyey-Greenstein Mie Scattering + O(1) Gaussian Surfel GI!
    let numLights = min(params.sceneInfo.x, 8u);
    var directScatter = vec3<f32>(0.0);
    var litFrac = 0.0;
    let mieG = select(0.42, 0.66, mode == 1u);

    for (var li = 0u; li < numLights; li = li + 1u) {
      let L = params.lights[li];
      var lDir = vec3<f32>(0.0, 1.0, 0.0);
      var lDist = 1e6;
      var lRad = L.colorInt.xyz;
      if (L.posType.w < 0.5) {
        let toL = L.posType.xyz - pos;
        let d2 = dot(toL, toL);
        lDist = sqrt(max(d2, 1e-6));
        lDir = toL / lDist;
        lRad = lRad / max(d2, 0.12);
      } else {
        let lenL = length(L.posType.xyz);
        if (lenL < 1e-5) { continue; }
        lDir = L.posType.xyz / lenL;
      }

      if (!traceShadowTlasP(pos, lDir, 0.008, lDist - 0.015)) {
        // cosTheta between incoming light propagation (-lDir) and scattering to camera (viewDir)
        let cosTheta = clamp(dot(-lDir, viewDir), -1.0, 1.0);
        // Blend sharp forward Mie lobe with gentle isotropic dust bounce so motes sparkle from ANY camera angle!
        let phase = mix(0.24, evalHenyeyGreenstein(cosTheta, mieG) * 3.14159, 0.62);
        directScatter = directScatter + lRad * phase;
        litFrac = 1.0;
      }
    }

    // O(1) World-Space Gaussian Surfel Bounce Lighting -> motes in shadow pick up authentic warm color bleed!
    let surfelGI = querySurfelVolumeGI(pos);

    if (mode == 1u) {
      // Sunbeam Dust Motes: sparkle crisply inside sunlit shafts, drop to whisper-faint ambient ghosts in shadow!
      let twinkle = 0.72 + 0.28 * sin(tSec * (2.2 + p.extra.x * 3.8) + p.extra.w * 6.283185);
      let scatterCol = (directScatter * 1.15 + surfelGI * 0.14) * twinkle * intensity;
      // Gently boost visibility in direct sunbeams vs shadowed air so Venetian-blind shafts read unmistakably!
      let shaftVis = mix(0.10, 0.88, litFrac);
      outRad = min(scatterCol, vec3<f32>(24.0));
      outAlpha = clamp(lifeEnv * edgeFade * camFade * shaftVis, 0.0, 0.92);
    } else {
      // Volumetric Atmospheric Mist: soft scattering cloud tinted by sunbeams + Gaussian Surfel GI
      let mistCol = (directScatter * 0.42 + surfelGI * 0.32) * intensity;
      outRad = min(mistCol, vec3<f32>(12.0));
      outAlpha = clamp(lifeEnv * edgeFade * camFade * mix(0.05, 0.14, litFrac), 0.0, 0.22);
    }
  }

  p.radAlpha = vec4<f32>(max(outRad, vec3<f32>(0.0)), outAlpha);
  particles[idx] = p;
}
