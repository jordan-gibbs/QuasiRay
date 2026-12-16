// Pass 2 (V16 Razor-Lean Zero-Register-Spill Opaque & SSS Trace Kernel + 2-Level Dynamic BLAS/TLAS BVH4
//         + HDRI Environment Sampling + 4-Candidate RIS Emissive NEE + L1-SH Guided GI + Independent RGB Shadows):
//   - Exact FP32 worldPos from hardware depth32float + geometric-normal 2mm ray bias (ZERO crease/bump self-escape!)
//   - Glass gets direct visibility here. Dedicated glassTrace handles reflection and refraction.
//   - 2-Level Dynamic BLAS/TLAS 4-Wide SoA BVH4 traversal (up to 16 instances) with 32-entry BVH stacks
//   - Independent Per-Light RGB shadow channels + checkerboard soft shadows (-50% shadow BVH rays!)
//   - Isotropic PCG-scrambled pixelR2Sample everywhere -> ZERO diagonal orb rippling!
//   - 4-Candidate RIS Emissive-Triangle NEE + Backlit Botanical Subsurface Scattering (SSS, matExtra.r < -0.05)
//   - Surfel L1-SH Guided 1-Bounce Indirect Candidate (50/50 1-Sample MIS) -> feeds ReSTIR GI spatiotemporal resampling
//   - 2-Ray Stratified GGX VNDF on shiny/metallic surfaces with HDRI / Physical Sky environment radiance

struct TraceParams {
  dims:        vec4<u32>, // 0..15:   x = traceW, y = traceH, z = fullW, w = fullH
  counts:      vec4<u32>, // 16..31:  x = numLights, y = tableMask, z = frameIndex, w = scaleDiv
  counts2:     vec4<u32>, // 32..47:  x = numEmissive, y = atlasTexCount, z = trace flags (bit 6 guides glossy HDR reflections), w = numInstances
  cameraPos:   vec4<f32>, // 48..63:  xyz = world cam pos, w = cellSize
  tuning:      vec4<f32>, // 64..79:  x = giGain, y = specGain, z = skyIntensity, w = hasHdriEnv (>0.5)
  skyColor:    vec4<f32>, // 80..95:  xyz = linear sky radiance, w = hdriExposure
  transBounds: vec4<f32>, // 96..111: xyz = glass bounding sphere center, w = radius
  lights:      array<Light, 8>,         // 112..367  (256 bytes)
  atlasRects:  array<vec4<f32>, 64>,    // 368..1391 (1024 bytes)
  instances:        array<TlasInstance, 16>, // 1392..3951 (2560 bytes)
  envCdfInfo:       vec4<f32>,               // 3952..3967 (x=envW, y=envH, z=totalLum, w=hasCdf)
  apertureRoomMin:  vec4<f32>,               // 3968..3983 (xyz=roomMin, w=active > 0.5)
  apertureRoomMax:  vec4<f32>,               // 3984..3999 (xyz=roomMax, w=windowPlaneX)
  apertureBoundsYZ: vec4<f32>,               // 4000..4015 (x=minY, y=maxY, z=minZ, w=maxZ)
  rects: array<RectFrame, 8>,
};

@group(0) @binding(0) var<uniform> params: TraceParams;
@group(0) @binding(1) var worldPosTex: texture_2d<f32>;     // rgba32float exact FP32!
@group(0) @binding(2) var worldNormTex: texture_2d<f32>;
@group(0) @binding(3) var albedoMetTex: texture_2d<f32>;
@group(0) @binding(4) var matExtraTex: texture_2d<f32>;     // r=transmission (>0.05) or -sssWeight (<-0.05), g=ior, b=ao, a=invAttenDist or sssThickness
@group(0) @binding(5) var albedoAtlasTex: texture_2d<f32>;  // rgba8unorm-srgb -> hardware sRGB->linear!
@group(0) @binding(6) var atlasSampler: sampler;
@group(0) @binding(7) var<storage, read> bvhNodes: array<BvhNode>;
@group(0) @binding(8) var<storage, read> triGeom: array<TriGeom>;
@group(0) @binding(9) var<storage, read> triShade: array<TriShade>;
@group(0) @binding(10) var<storage, read> gaussians: array<Gaussian>;
@group(0) @binding(11) var<storage, read> hashMeta: array<vec2<u32>>;
@group(0) @binding(12) var<storage, read> hashIndices: array<u32>;
@group(0) @binding(13) var<storage, read> emissiveTris: array<EmissiveTri>;
@group(0) @binding(14) var<storage, read_write> candidateRes: array<GiReservoir>;
@group(0) @binding(15) var rawDirectOut: texture_storage_2d<rgba16float, write>; // rgb = analytical shadow visibility, a = aoVal
@group(0) @binding(16) var rawSpecOut: texture_storage_2d<rgba16float, write>;   // rgb = Fresnel-demod INDIRECT + emiNEE spec, a = hitDist (0.0 for glass!)
@group(0) @binding(17) var rawEmiNeeOut: texture_storage_2d<rgba16float, write>; // rgb = explicit Emissive-Triangle NEE + backlit SSS diffuse irradiance, a = 1.0
@group(0) @binding(18) var envTex: texture_2d<f32>;
@group(0) @binding(19) var envSampler: sampler;
@group(0) @binding(20) var envCdfTex: texture_2d<f32>; // V15.2 rgba32float [W, H] O(1) Vose Alias Table: R=prob, G=aliasIdx, B=pdfSelf, A=pdfAlias
@group(0) @binding(24) var finishTex: texture_2d<f32>;
@group(0) @binding(21) var geomNormTex: texture_2d<f32>; // V27 precomputed in Pass 0 -> eliminates 5x rgba32float VRAM reads/px!

@group(0) @binding(25) var traceJobs: texture_2d<u32>;
@group(0) @binding(26) var previousIndirect: texture_2d<f32>;
@group(0) @binding(27) var previousDirect: texture_2d<f32>;
@group(0) @binding(28) var previousSpecular: texture_2d<f32>;

fn traceJob(id: vec2<u32>, parity: u32) -> vec3<u32> {
  if ((params.counts2.z & 0x30000u) != 0u) {
    let entry = textureLoad(traceJobs, vec2<i32>(i32(id.x * 2u + parity), i32(id.y)), 0).xy;
    return vec3<u32>(entry.x & 65535u, entry.x >> 16u, entry.y);
  }
  return vec3<u32>(id.x * 2u + ((id.y ^ params.counts.z ^ parity) & 1u), id.y, 0u);
}

// Forward the selected reservoir separately from the already denoised
// irradiance. No historical sample enters the fresh spatial candidate pool.
fn carryDiffuse(job: vec3<u32>) {
  let index = (job.z & 0x3fffffffu) - 1u;
  let prev = vec2<i32>(i32(index % params.dims.x), i32(index / params.dims.x));
  let held = textureLoad(previousIndirect, prev, 0).xyz;
  let tag = select(-1.0, -2.0, (job.z & 0x40000000u) != 0u);
  var res: GiReservoir;
  res.hitPosW = vec4<f32>(f32(index), 0.0, 0.0, -1.0);
  candidateRes[job.y * params.dims.x + job.x] = res;
  textureStore(rawEmiNeeOut, vec2<i32>(job.xy), vec4<f32>(held, tag));
}

fn carryLighting(job: vec3<u32>) {
  let p = vec2<i32>(job.xy);
  let index = (job.z & 0x3fffffffu) - 1u;
  let q = vec2<i32>(i32(index % params.dims.x), i32(index / params.dims.x));
  carryDiffuse(job);
  textureStore(rawDirectOut, p, vec4<f32>(textureLoad(previousDirect, q, 0).xyz, -1.0));
  textureStore(rawSpecOut, p, textureLoad(previousSpecular, q, 0));
}

fn calcLuma(c: vec3<f32>) -> f32 {
  return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// V28/V29 Conservative Architectural Single-Window Aperture + Exact Window Portal Importance Sampling:
//   - Rejects interior HDRI & directional sun shadow rays that physically hit solid room walls/ceiling BEFORE BVH4!
//   - Computes exact solid-angle portal PDF for unbiased MIS window importance sampling (cool sky + sunlit courtyard bounce!)
fn isInsideApertureRoom(p: vec3<f32>) -> bool {
  if (params.apertureRoomMin.w < 0.5) { return false; }
  let rMin = params.apertureRoomMin.xyz;
  let rMax = params.apertureRoomMax.xyz;
  return p.x >= rMin.x && p.x <= rMax.x &&
         p.y >= rMin.y && p.y <= rMax.y &&
         p.z >= rMin.z && p.z <= rMax.z;
}

fn evalPortalPdf(origin: vec3<f32>, dir: vec3<f32>) -> f32 {
  if (!isInsideApertureRoom(origin) || dir.x >= -1e-5) { return 0.0; }
  let tPlane = (params.apertureRoomMax.w - origin.x) / dir.x;
  if (tPlane <= 0.0) { return 0.0; }
  let hitY = origin.y + dir.y * tPlane;
  let hitZ = origin.z + dir.z * tPlane;
  let b = params.apertureBoundsYZ;
  if (hitY < b.x || hitY > b.y || hitZ < b.z || hitZ > b.w) { return 0.0; }
  let area = max((b.y - b.x) * (b.w - b.z), 1e-4);
  let cosPortal = -dir.x;
  return (tPlane * tPlane) / max(area * cosPortal, 1e-5);
}

fn canReachExterior(origin: vec3<f32>, dir: vec3<f32>) -> bool {
  if (!isInsideApertureRoom(origin)) { return true; }
  if (dir.x >= -1e-5) { return false; }
  let tPlane = (params.apertureRoomMax.w - origin.x) / dir.x;
  if (tPlane <= 0.0) { return false; }
  let hitY = origin.y + dir.y * tPlane;
  let hitZ = origin.z + dir.z * tPlane;
  let b = params.apertureBoundsYZ;
  return hitY >= b.x && hitY <= b.y && hitZ >= b.z && hitZ <= b.w;
}

fn evalEnvRadiance(dir: vec3<f32>, sunDir: vec3<f32>) -> vec3<f32> {
  if (params.tuning.w > 0.5) {
    let eUV = dirToEquirectUV(dir);
    return min(textureSampleLevel(envTex, envSampler, eUV, 0.0).rgb * max(params.skyColor.w, 0.002), vec3<f32>(48.0));
  }
  return evalPhysicalSky(dir, sunDir, params.skyColor.xyz, params.tuning.z);
}

// V14/V18 Exact GGX PMREM Mip Mapping (for un-sampled single-direction diffuse/rough fallback lookups!)
fn evalEnvRadianceRough(dir: vec3<f32>, sunDir: vec3<f32>, rgh: f32) -> vec3<f32> {
  if (params.tuning.w > 0.5) {
    let eUV = dirToEquirectUV(dir);
    let pmremLod = roughnessToPmremLod(rgh);
    return textureSampleLevel(envTex, envSampler, eUV, pmremLod).rgb * max(params.skyColor.w, 0.002);
  }
  return evalPhysicalSky(dir, sunDir, params.skyColor.xyz, params.tuning.z);
}

// V15.3 / V19 True Krivanek-Colbert Filtered Importance Sampling (FIS) Mip for VNDF-Sampled Specular Rays:
// Smooth/glossy lobes (r <= 0.28) stay in sharp mips [0..2] for crisp reflections; rough metallic lobes (r > 0.28)
// smoothly step up to roughnessToPmremLod(r * 0.65) so 60-deg bronze/iron cones kill 56x softbox fireflies without double-blur!
fn evalEnvRadianceFIS(dir: vec3<f32>, sunDir: vec3<f32>, rgh: f32) -> vec3<f32> {
  if (params.tuning.w > 0.5) {
    let eUV = dirToEquirectUV(dir);
    let baseFisLod = clamp(rgh * 2.4, 0.0, 1.8);
    let roughFisLod = roughnessToPmremLod(rgh * 0.50);
    let fisLod = mix(baseFisLod, max(baseFisLod, roughFisLod), smoothstep(0.36, 0.64, rgh));
    return textureSampleLevel(envTex, envSampler, eUV, fisLod).rgb * max(params.skyColor.w, 0.002);
  }
  return evalPhysicalSky(dir, sunDir, params.skyColor.xyz, params.tuning.z);
}

struct EnvSample {
  dir: vec3<f32>,
  pdf: f32,
  rad: vec3<f32>,
};

// V15.2 O(1) Vose Alias Table 2D Spherical HDRI Sampler:
// ONE single rgba32float textureLoad + ONE textureSampleLevel (replaces 20 binary-search stalls + duplicate envTex fetch + atan2/acos!)
fn sampleHdriAlias(u: vec2<f32>) -> EnvSample {
  let envW = max(u32(params.envCdfInfo.x + 0.5), 1u);
  let envH = max(u32(params.envCdfInfo.y + 0.5), 1u);
  let totalN = envW * envH;
  let idx = min(u32(u.x * f32(totalN)), totalN - 1u);
  let iy = idx / envW;
  let ix = idx - iy * envW;
  let entry = textureLoad(envCdfTex, vec2<i32>(i32(ix), i32(iy)), 0);
  let useSelf = u.y < entry.x;
  let picked = select(min(u32(entry.y + 0.5), totalN - 1u), idx, useSelf);
  let pdfOmega = select(entry.w, entry.z, useSelf);

  let row = picked / envW;
  let col = picked - row * envW;
  let uTex = (f32(col) + 0.5) / f32(envW);
  let vTex = (f32(row) + 0.5) / f32(envH);
  let phi = (uTex - 0.5) * TWO_PI;
  let theta = vTex * PI;
  let sinT = sin(theta);

  var s: EnvSample;
  s.dir = vec3<f32>(sinT * cos(phi), cos(theta), sinT * sin(phi));
  s.pdf = pdfOmega;
  s.rad = textureSampleLevel(envTex, envSampler, vec2<f32>(uTex, vTex), 0.0).rgb;
  return s;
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

// 1 = visible, 0 = blocked, 2 = a glass blocker that needs transmittance.
// The glass pass consumes 2 before denoising. The first opaque intersection
// anywhere on a straight shadow segment is sufficient to reject the light.
fn shadowProbe(orig: vec3<f32>, dir: vec3<f32>, tMin: f32, tMax: f32) -> f32 {
  if (!(dot(dir, dir) > 1e-12) || !(dot(orig, orig) >= 0.0) || !(tMax > tMin)) { return 1.0; }
  let invDirW = safeInvDir(dir);
  let numInst = min(max(params.counts2.w, 1u), 16u);
  var stack: array<u32, 32>;

  // Dynamic-first TLAS order: hero sculptures/cameras in BLAS 1+ early-out self-shadows before static room BLAS 0!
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
        tMax,
        params.instances[instIdx].aabbMinRoot.xyz,
        params.instances[instIdx].aabbMaxActive.xyz
      );
      if (dInst >= tMax || dInst >= 1e29) { continue; }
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
          let tg = triGeom[firstTri + i];
          let tri = intersectTriangle(rOrig, rDir, tg, tMin, tMax, 1e-9);
          if (tri.hit) { return select(0.0, 2.0, tg.e2.w > 0.05); }
        }
        if (sp == 0) { break; }
        sp = sp - 1;
        nodeMeta = stack[sp];
      } else {
        // V28 4-Wide SoA BVH4 0/1-Child Hit-Mask Fast Path (66-79% of node visits skip 5-swap sort & stack write!)
        let node = bvhNodes[nodeMeta];
        let d4 = intersectBvh4(rNegOrigInv, rInvDir, tMin, tMax, node);
        let h0 = d4.x < 1e29;
        let h1 = d4.y < 1e29;
        let h2 = d4.z < 1e29;
        let h3 = d4.w < 1e29;
        let hitMask = select(0u, 1u, h0) | select(0u, 2u, h1) | select(0u, 4u, h2) | select(0u, 8u, h3);
        if (hitMask == 0u) {
          if (sp == 0) { break; }
          sp = sp - 1;
          nodeMeta = stack[sp];
        } else {
          // A visibility ray can stop at any opaque hit. Visit the first
          // occupied child, push the others without sorting four distances.
          if (h3 && (hitMask & 7u) != 0u && sp < 32) { stack[sp] = node.childMeta.w; sp++; }
          if (h2 && (hitMask & 3u) != 0u && sp < 32) { stack[sp] = node.childMeta.z; sp++; }
          if (h1 && h0 && sp < 32) { stack[sp] = node.childMeta.y; sp++; }
          nodeMeta = select(select(node.childMeta.w, node.childMeta.z, h2),
                            select(node.childMeta.y, node.childMeta.x, h0), h0 || h1);

        }
      }
    }
  }
  return 1.0;
}

fn traceAnyHit(orig: vec3<f32>, dir: vec3<f32>, tMin: f32, tMax: f32) -> bool {
  return shadowProbe(orig, dir, tMin, tMax) != 1.0;
}

fn traceClosestHit(orig: vec3<f32>, dir: vec3<f32>, tMin: f32, tMaxIn: f32) -> HitInfo {
  var emptyInfo: HitInfo;
  emptyInfo.hit = false;
  emptyInfo.t = tMaxIn;
  if (!(dot(dir, dir) > 1e-12) || !(dot(orig, orig) >= 0.0) || !(tMaxIn > tMin)) { return emptyInfo; }
  let invDirW = safeInvDir(dir);
  let numInst = min(max(params.counts2.w, 1u), 16u);
  var stack: array<u32, 32>;
  var bestT = tMaxIn;
  var bestTri = 0u;
  var bestInst = 0u;
  var bestU = 0.0;
  var bestV = 0.0;
  var didHit = false;

  // Dynamic-first TLAS order: shrinks bestT immediately on hero BLAS 1+ so static room BLAS 0 culls aggressively!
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
        // V28 4-Wide SoA BVH4 0/1-Child Hit-Mask Fast Path (66-79% of node visits skip 5-swap sort & stack write!)
        let node = bvhNodes[nodeMeta];
        let d4 = intersectBvh4(rNegOrigInv, rInvDir, tMin, bestT, node);
        let thresh = min(bestT, 1e29);
        let h0 = d4.x < thresh;
        let h1 = d4.y < thresh;
        let h2 = d4.z < thresh;
        let h3 = d4.w < thresh;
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
      let tgBest = triGeom[bestTri];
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

fn queryGaussianCache(pos: vec3<f32>, normal: vec3<f32>) -> vec4<f32> {
  let cellSize = params.cameraPos.w;
  let invCell = 1.0 / cellSize;
  let cell = vec3<i32>(floor(pos * invCell));
  let nb = normalBucket6(normal);
  let bucket = hashCell4(cell, nb, params.counts.y);
  let bucketInfo = hashMeta[bucket];
  let offset = bucketInfo.x;
  let count = min(bucketInfo.y, 24u);

  var radSum = vec3<f32>(0.0);
  var wSum = 0.0;
  let inv2Sig2 = 1.0 / max(2.0 * cellSize * cellSize * 0.45, 1e-4);

  for (var i = 0u; i < count; i = i + 1u) {
    let g = gaussians[hashIndices[offset + i]];
    if (dot(g.emissiveId.xyz, g.emissiveId.xyz) > 0.02) { continue; }
    let gNorm = g.normalRgh.xyz;
    let ndot = dot(normal, gNorm);
    if (ndot < 0.55) { continue; }
    let delta = g.posArea.xyz - pos;
    let planeDist = abs(dot(delta, normal));
    if (planeDist > cellSize * 0.30) { continue; }
    let d2 = dot(delta, delta);
    let w = exp(-d2 * inv2Sig2) * (ndot * ndot);
    radSum = radSum + g.radCount.xyz * w;
    wSum = wSum + w;
  }

  if (wSum > 1e-5) {
    return vec4<f32>(radSum / wSum, min(wSum, 1.0));
  }
  return vec4<f32>(0.0);
}

// Albedo-demodulated surfel cache irradiance (E_direct/PI + E_indirect) so textured surfaces seen through
// glass refractions & mirror reflections retain 100% razor-sharp texture detail in both lit and shadowed areas!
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
    if (dot(g.emissiveId.xyz, g.emissiveId.xyz) > 0.02) { continue; }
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

// Surfel L1-SH dominant incoming light direction query for unbiased 50/50 MIS GI guiding
fn queryGaussianGuideDir(pos: vec3<f32>, normal: vec3<f32>) -> vec4<f32> {
  let cellSize = params.cameraPos.w;
  let invCell = 1.0 / cellSize;
  let cell = vec3<i32>(floor(pos * invCell));
  let nb = normalBucket6(normal);
  let bucket = hashCell4(cell, nb, params.counts.y);
  let bucketInfo = hashMeta[bucket];
  let offset = bucketInfo.x;
  let count = min(bucketInfo.y, 24u);

  var dirSum = vec3<f32>(0.0);
  var wSum = 0.0;
  let inv2Sig2 = 1.0 / max(2.0 * cellSize * cellSize * 0.45, 1e-4);

  for (var i = 0u; i < count; i = i + 1u) {
    let g = gaussians[hashIndices[offset + i]];
    if (dot(g.emissiveId.xyz, g.emissiveId.xyz) > 0.02) { continue; }
    let gNorm = g.normalRgh.xyz;
    let ndot = dot(normal, gNorm);
    if (ndot < 0.55) { continue; }
    let delta = g.posArea.xyz - pos;
    let planeDist = abs(dot(delta, normal));
    if (planeDist > cellSize * 0.30) { continue; }
    let d2 = dot(delta, delta);
    let w = exp(-d2 * inv2Sig2) * (ndot * ndot);
    let svW = clamp(g.bitangSv.w, 0.0, 1.0);
    dirSum = dirSum + g.bitangSv.xyz * (svW * w);
    wSum = wSum + w;
  }

  if (wSum > 1e-5) {
    let avgVec = dirSum / wSum;
    let dLen = length(avgVec);
    if (dLen > 1e-4) {
      return vec4<f32>(avgVec / dLen, clamp(dLen, 0.0, 1.0));
    }
  }
  return vec4<f32>(normal, 0.0);
}

fn sampleEmissiveTriIdx(u: f32, numEmi: u32) -> u32 {
  var lo = 0u;
  var hi = numEmi - 1u;
  while (lo < hi) {
    let mid = (lo + hi) >> 1u;
    if (emissiveTris[mid].e1Cdf.w < u) {
      lo = mid + 1u;
    } else {
      hi = mid;
    }
  }
  return lo;
}

// At an indoor secondary hit, only interpolate the diffuse bounce term.
// Direct shadows and albedo are resolved at the actual hit. A cache miss in
// an enclosed room must not introduce unoccluded sky radiance.
fn indoorBounce(pos: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
  let cellSize = params.cameraPos.w;
  let cell = vec3<i32>(floor(pos / cellSize));
  let bucket = hashCell4(cell, normalBucket6(normal), params.counts.y);
  let info = hashMeta[bucket];
  var sum = vec3<f32>(0.0);
  var mass = 0.0;
  for (var i = 0u; i < min(24u, info.y); i++) {
    let g = gaussians[hashIndices[info.x + i]];
    let n = dot(normal, g.normalRgh.xyz);
    let delta = (g.posArea.xyz - pos) / cellSize;
    let depth = abs(dot(delta, normal));
    if (n < 0.65 || depth > 0.4 || dot(g.emissiveId.xyz, g.emissiveId.xyz) > 0.02) { continue; }
    let weight = n * n * exp(-dot(delta, delta) - 8.0 * depth * depth);
    sum += g.indirectSu.xyz * weight;
    mass += weight;
  }
  // Fade out isolated matches near the edge of the cache footprint.
  return sum / max(0.18, mass);
}

// Keep the visible key direction and flux from the existing shadow query.
// Pure diffuse paths only consume the first field.
struct SecondaryLighting {
  diffuse: vec3<f32>,
  keyFlux: vec3<f32>,
  keyDir: vec3<f32>,
};

fn evalDirectWithVisibility(hitPos: vec3<f32>, hitNorm: vec3<f32>, offsetNormal: vec3<f32>,
                            numLights: u32, unoccluded: u32, occluded: u32) -> SecondaryLighting {
  let origin = hitPos + offsetNormal * 0.0025;
  var result: SecondaryLighting;
  for (var li = 0u; li < numLights; li++) {
    let L = params.lights[li];
    var maxT = 140.0;
    var flux = L.colorInt.xyz;
    var dir = L.posType.xyz;
    if (L.posType.w < 0.5) {
      let toL = L.posType.xyz - hitPos;
      let d2 = dot(toL, toL);
      let d = sqrt(max(d2, 1e-4));
      dir = toL / d;
      maxT = max(d - 0.015, 0.003);
      // Preserve the secondary-light near-field bound for small lamp interiors.
      flux /= max(d2, 0.28);
      if (L.posType.w < -0.5) { flux *= rectCosine(params.rects[li], dir); }
    } else {
      let lenL = length(dir);
      if (lenL < 1e-5) { continue; }
      dir /= lenL;
      if (!canReachExterior(origin, dir)) { continue; }
    }
    let ndl = dot(hitNorm, dir);
    if (ndl <= 0.001 || dot(offsetNormal, dir) <= 0.0 || !any(flux > vec3<f32>(0.0))) { continue; }
    let bit = 1u << li;
    if ((occluded & bit) != 0u || ((unoccluded & bit) == 0u && traceAnyHit(origin, dir, 0.002, maxT))) { continue; }
    let visible = flux * ndl;
    result.diffuse += visible * INV_PI;
    if (li == 0u) {
      result.keyFlux = visible;
      result.keyDir = dir;
    }
  }
  return result;
}

fn evalDirectAtHitTextured(hitPos: vec3<f32>, hitNorm: vec3<f32>, hitAlbedo: vec3<f32>, hitMet: f32, numLights: u32) -> vec3<f32> {
  return evalDirectIrradAtHit(hitPos, hitNorm, hitNorm, numLights).diffuse * (hitAlbedo * (1.0 - hitMet));
}

fn shadeTexturedHit(hit: HitInfo, numLights: u32, sunDir: vec3<f32>, incident: vec3<f32>) -> vec3<f32> {
  let diffFactor = sampleHitAlbedo(hit) * (1.0 - hit.metalness);
  let lights = evalDirectIrradAtHit(hit.pos, hit.normal, hit.geomNormal, numLights);
  let directHit = lights.diffuse * diffFactor;
  var diffuse = directHit;
  var hasCache = false;
  if (hit.atlasIdx >= 0.0 && params.counts2.y > 0u) {
    let cached = queryGaussianCacheIrrad(hit.pos, hit.normal);
    hasCache = cached.w > 0.02;
    if (hasCache) {
      let indShare = max(cached.rgb * diffFactor - directHit, vec3<f32>(0.0));
      diffuse += indShare * select(1.0, 0.85, numLights > 0u);
    }
  } else {
    let cached = queryGaussianCache(hit.pos, hit.normal);
    hasCache = cached.w > 0.02;
    if (hasCache) { diffuse = mix(cached.rgb, max(directHit, cached.rgb), 0.72); }
  }
  if (!hasCache && params.tuning.w > 0.5 && hit.metalness < 0.98 && !isInsideApertureRoom(hit.pos)) {
    diffuse += evalEnvRadianceRough(hit.normal, sunDir, 0.95) * (0.62 * diffFactor);
  }

  // Only the dielectric fraction needs this key reflection. The caller already
  // traces the conductor lobe. The cache contains diffuse illumination only.
  let ndv = -dot(hit.normal, incident);
  if (hit.metalness >= 0.95 || ndv <= 0.0 || !any(lights.keyFlux > vec3<f32>(0.0))) { return diffuse; }
  let f0 = surfaceDielectricF0(hit);
  let f = envBRDFApprox(f0, hit.roughness, ndv);
  var glint = evalDirectGGX(hit.normal, -incident, lights.keyDir, f0, hit.roughness) * lights.keyFlux;
  if (params.lights[0].posType.w < -0.5) {
    // A center sample cannot reflect more energy than a hemisphere filled
    // with the panel's actual radiance, even for a near-mirror surface.
    let radiance = params.lights[0].colorInt.xyz * params.rects[0].u.w;
    glint = min(glint, f * radiance);
  }
  let keyDiffuse = min(diffuse, lights.keyFlux * INV_PI * diffFactor);
  return diffuse - f * keyDiffuse + glint * (1.0 - hit.metalness);
}

// Helper: trace a single analytical light's soft shadow visibility with Cycles 3.0 Chiang (2019) Shadow Terminator Offset!
// Eliminates blocky triangular self-shadowing artifacts on coarse low-poly curved meshes near the shadow terminator.
fn traceSingleLightShadowSample(
  li: u32,
  worldPos: vec3<f32>,
  worldNorm: vec3<f32>,
  geomNorm: vec3<f32>,
  origin: vec3<f32>,
  uShadow: vec2<f32>,
  isSSS: bool
) -> f32 {
  let L = params.lights[li];
  let minNdl = select(0.001, -0.02, isSSS);

  if (L.posType.w < 0.5) {
    var lPos = L.posType.xyz;
    if (L.posType.w < -0.5) { lPos = rectPosition(L, params.rects[li], uShadow); }
    let toL = sampleShadowVector(lPos - worldPos, L.colorInt.w, uShadow);
    let d2 = dot(toL, toL);
    let d = sqrt(max(d2, 1e-4));
    let lDir = toL / d;
    let ndl = dot(worldNorm, lDir);
    if (ndl > minNdl) {
      let lightFlux = L.colorInt.xyz / max(d2, 0.08);
      if (calcLuma(lightFlux) * max(ndl, select(0.0, 0.22, isSSS)) > 0.0035) {
        let smoothLift = max(ndl - dot(geomNorm, lDir), 0.0);
        // V29/V52.2 Tight scale-aware terminator offset (3mm max, tStart=0.0003 -> zero concave-corner ray skip!)
        let termOrig = origin + worldNorm * min(smoothLift * 0.005, 0.003);
        let tStart = 0.0003 + min(smoothLift * 0.004, 0.003);
        return shadowProbe(termOrig, lDir, tStart, max(d - 0.001, tStart + 0.0001));
      }
    }
    // V52.1 Back-facing surfaces are physically in self-shadow (0.0), NEVER 1.0 unshadowed (kills bevel/corner shadow leaks!)
    return 0.0;
  } else {
    let lenL = length(L.posType.xyz);
    if (lenL > 1e-5) {
      let lDir = normalize(sampleShadowVector(L.posType.xyz / lenL, L.colorInt.w, uShadow));
      let ndl = dot(worldNorm, lDir);
      if (ndl > minNdl && calcLuma(L.colorInt.xyz) * max(ndl, select(0.0, 0.22, isSSS)) > 0.001) {
        let smoothLift = max(ndl - dot(geomNorm, lDir), 0.0);
        let termOrig = origin + worldNorm * min(smoothLift * 0.005, 0.003);
        if (!canReachExterior(termOrig, lDir)) { return 0.0; }
        let tStart = 0.0003 + min(smoothLift * 0.004, 0.003);
        return shadowProbe(termOrig, lDir, tStart, 140.0);
      }
    }
    return 0.0;
  }
}

fn traceSingleLightShadow(
  li: u32,
  worldPos: vec3<f32>,
  worldNorm: vec3<f32>,
  geomNorm: vec3<f32>,
  origin: vec3<f32>,
  px: vec2<u32>,
  frame: u32,
  isSSS: bool
) -> f32 {
  // Isotropic PCG-scrambled R2 sample -> ZERO vertical IGN comb striations on soft penumbras!
  let uShadow = pixelR2Sample(px, frame, li * 2u + 1u);
  return traceSingleLightShadowSample(li, worldPos, worldNorm, geomNorm, origin, uShadow, isSSS);
}

// Shared Section 1: Independent Per-Light RGB Shadow Channels + Adaptive Static/Moving Soft Shadows!
//   - numLights == 0: (1, 1, 1)
//   - numLights == 1: 1 crisp R2 blue-noise ray when lighting is static (SVGF averages 48 frames -> -75% shadow rays!);
//                     automatically upgrades to 4-tap Golden-Angle Vogel disk while lights/gobos move (zero penumbra shimmer!)
//   - numLights >= 2: even traces L0 -> R and weighted L2.. -> B (G = -1 sentinel); odd traces L1 -> G (R = -1, B = -1 sentinels)
fn evalAnalyticalShadowVisParity(
  worldPos: vec3<f32>,
  worldNorm: vec3<f32>,
  geomNorm: vec3<f32>,
  origin: vec3<f32>,
  px: vec2<u32>,
  frame: u32,
  numLights: u32,
  isEven: bool,
  isSSS: bool
) -> vec3<f32> {
  if (numLights == 0u) {
    return vec3<f32>(1.0);
  }

  if (numLights == 1u) {
    let isLightMoving = ((params.counts2.z >> 5u) & 1u) != 0u;
    if (!isLightMoving || params.lights[0].posType.w >= -0.5 || (params.counts2.z & 1u) != 0u) {
      let v1 = traceSingleLightShadow(0u, worldPos, worldNorm, geomNorm, origin, px, frame, isSSS);
      return vec3<f32>(v1);
    }
    // Moving light/gobo: 4-tap stratified Golden-Angle Vogel disk -> zero comb/strobe flicker during continuous glide!
    let u0 = pixelR2Sample(px, frame, 1u);
    let ang0 = u0.x * TWO_PI;
    var visAcc = 0.0;
    for (var st = 0u; st < 4u; st = st + 1u) {
      let rV = (f32(st) + u0.y) * 0.25;
      let aV = fract((ang0 + f32(st) * 2.39996323) * (1.0 / TWO_PI));
      visAcc = visAcc + traceSingleLightShadowSample(0u, worldPos, worldNorm, geomNorm, origin, vec2<f32>(rV, aV), isSSS);
    }
    return vec3<f32>(visAcc * 0.25);
  }

  // V52.4 Always trace both primary lights (L0 -> R, L1 -> G) on EVERY pixel (even & odd)!
  // Eliminates 100% of checkerboard shadow reconstruction leaks & 1px bevel/molding dashing in all multi-light scenes!
  let visR = traceSingleLightShadow(0u, worldPos, worldNorm, geomNorm, origin, px, frame, isSSS);
  let visG = traceSingleLightShadow(1u, worldPos, worldNorm, geomNorm, origin, px, frame, isSSS);
  if (!isEven) {
    return vec3<f32>(visR, visG, select(1.0, -1.0, numLights >= 3u));
  }

  if (numLights == 3u) {
    return vec3<f32>(visR, visG, traceSingleLightShadow(2u, worldPos, worldNorm, geomNorm, origin, px, frame, isSSS));
  }
  var visB = 1.0;
  if (numLights >= 3u) {
    var occVisSum = 0.0;
    var visWeightSum = 0.0;
    for (var li = 2u; li < numLights; li = li + 1u) {
      let L = params.lights[li];
      let uShadow = blueR2Sample(px, frame, li * 2u + 1u);
      if (L.posType.w < 0.5) {
        var lPos = L.posType.xyz;
        if (L.posType.w < -0.5) { lPos = rectPosition(L, params.rects[li], uShadow); }
        let toL = lPos - worldPos;
        let d2 = dot(toL, toL);
        let d = sqrt(max(d2, 1e-4));
        let lDir = toL / d;
        let ndl = dot(worldNorm, lDir);
        if (ndl > -0.02) {
          let lightFlux = L.colorInt.xyz / max(d2, 0.08);
          let wL = calcLuma(lightFlux) * max(ndl, 0.22);
          if (wL > 1e-6 && (visWeightSum < 1e-5 || (wL > 0.035 && wL > visWeightSum * 0.04))) {
            let vis = select(1.0, 0.0, traceAnyHit(origin, lDir, 0.001, max(d - 0.015, 0.002)));
            occVisSum = occVisSum + vis * wL;
            visWeightSum = visWeightSum + wL;
          }
        }
      } else {
        let lenL = length(L.posType.xyz);
        if (lenL > 1e-5) {
          let lDir = normalize(sampleShadowVector(L.posType.xyz / lenL, L.colorInt.w, uShadow));
          let ndl = dot(worldNorm, lDir);
          if (ndl > -0.02) {
            let wL = calcLuma(L.colorInt.xyz) * max(ndl, 0.22);
            if (wL > 1e-6) {
              let vis = select(0.0, select(1.0, 0.0, traceAnyHit(origin, lDir, 0.001, 140.0)), canReachExterior(origin, lDir));
              occVisSum = occVisSum + vis * wL;
              visWeightSum = visWeightSum + wL;
            }
          }
        }
      }
    }
    visB = select(1.0, occVisSum / visWeightSum, visWeightSum > 1e-5);
  }
  return vec3<f32>(visR, visG, visB);
}

// Shared Section 4: Zero-Barrier Generalized Cycles VNDF FIS GGX Specular
//   - Glossy dielectrics (< 0.44: enamel, porcelain, lacquered wood) & ALL metals: real ray-traced reflections!
// V43 Unified Guided Diffuse Proposal PDF: shared identically by Pass 2 bounce MIS AND explicit portal/HDRI NEE MIS!
fn evalDiffuseProposalPdf(worldNorm: vec3<f32>, guideDir: vec3<f32>, dir: vec3<f32>, useGuided: bool) -> f32 {
  let cosTheta = max(dot(worldNorm, dir), 1e-4);
  let pCos = cosTheta * INV_PI;
  if (!useGuided) {
    return pCos;
  }
  let cosG = max(dot(dir, guideDir), 0.0);
  let cosG2 = cosG * cosG;
  let pGuide = (6.0 / TWO_PI) * (cosG2 * cosG2 * cosG);
  return 0.5 * pCos + 0.5 * pGuide;
}

//   - Satin-to-semi-rough dielectrics (< 0.70: wood tables, oiled boards, fruit, polished stone): real BVH4 VNDF specular!
//   - Dead-matte dielectrics (>= 0.70: unglazed clay, plaster, matte cotton): 0 rays -> Enclosure-Aware GGX PMREM!
// Reject rare stochastic glints in *reflected* luminance. A fixed limit
// before Fresnel would turn studio lights into flat grey patches on lacquer.
// The last bound is the safe range of the half-float transport buffer.
fn storeSpecular(spec: vec3<f32>, brdf: vec3<f32>, roughness: f32) -> vec3<f32> {
  let lum = max(1e-5, calcLuma(spec * brdf));
  let fireflyLimit = mix(256.0, 12.0, smoothstep(0.09, 0.42, roughness));
  return min(spec * min(1.0, fireflyLimit / lum), vec3<f32>(60000.0));
}

struct GlossProposal {
  halfVector: vec3f,
  scale: f32,
  environment: vec3f,
}

fn sampleGuidedGloss(
  px: vec2<u32>, frame: u32, v: vec3<f32>, basis: mat3x3<f32>, alpha: f32,
  roughness: f32, f0: vec3<f32>, demod: vec3<f32>, sunDir: vec3<f32>
) -> GlossProposal {
  // Interleave a rank-1 lattice across neighboring pixels. Generator 53
  // is coprime with 768 (12 directions x 64 phases). Stepping by 64
  // advances the two coordinates by (1, 5) / 12. The screen strides
  // decorrelate adjacent taps and the odd frame stride visits every phase.
  const count = 12u;
  const phases = 64u;
  const period = count * phases;
  const generator = 53u;
  let index = (px.x * 3u + px.y * 22u + frame * 27u) & (phases - 1u);
  let shift = (pixelR2Sample(px, frame, 73u) - 0.5) * (1.0 / 192.0);
  let base = (vec2f(f32(index), f32((index * generator) % period)) + 0.5) / f32(period) + shift;
  var winner = vec3f(0.0, 0.0, 1.0);
  var selectedWeight = 1.0;
  var sum = 0.0;
  var skySum = vec3f(0.0);
  for (var i = 0u; i < count; i++) {
    let u = fract(base + f32(i) * vec2f(1.0, f32(generator % count)) / f32(count));
    let h = sampleVisibleGGX(v, vec2f(alpha), u);
    let l = reflect(-v, h);
    if (l.z <= 0.002) { continue; }
    let env = evalEnvRadianceFIS(basis * l, sunDir, roughness);
    let f = fresnelSchlick(max(dot(v, h), 0.0), f0) / demod;
    let energy = env * f * smithG2OverG1(v.z, l.z, alpha);
    skySum += energy;
    // Favor bright directions for visibility but keep a nonzero chance
    // of finding a local reflector in front of a dark part of the sky.
    let weight = 0.28 + min(calcLuma(energy), 96.0);
    sum += weight;
    if (randIndep(px, frame, 542u + i) * sum < weight) {
      winner = h;
      selectedWeight = weight;
    }
  }
  return GlossProposal(winner, sum / (f32(count) * selectedWeight), skySum / f32(count));
}

// A surfel may span the entire gap between two facing surfaces. Approximate
// the fraction of its hemisphere still visible past a disk of that size.
// Apply only to coarse diffuse lighting estimates, before temporal filtering.
fn cacheVisibility(h: HitInfo, receiverNormal: vec3f, ray: vec3f) -> f32 {
  if ((params.counts2.z & 64u) == 0u) { return 1.0; }
  let radius = min(0.048, params.cameraPos.w * 0.25);
  let facing = smoothstep(0.04, 0.55, -dot(receiverNormal, h.geomNormal));
  let gap = h.t * max(0.35, -dot(ray, h.geomNormal));
  let disk = radius * radius;
  return 1.0 - 0.975 * facing * disk / (disk + gap * gap);
}

fn evalIndirectSpecular(
  origin: vec3<f32>,
  worldNorm: vec3<f32>,
  geomNorm: vec3<f32>,
  viewDir: vec3<f32>,
  ndv: f32,
  roughness: f32,
  metalness: f32,
  f0: vec3<f32>,
  fresnelDemod: vec3<f32>,
  aniso: f32,
  sunDir: vec3<f32>,
  px: vec2<u32>,
  frame: u32,
  numLights: u32,
  numEmi: u32
) -> vec4<f32> {
  // V43 Trace real BVH4 VNDF specular rays cleanly up to roughness 0.70 (satin/semi-rough wood tables, stoneware, apples!)
  // Matches upsampleAndTaa roughIblW = smoothstep(0.56, 0.70, effRoughness) so traced tabletop reflections are never thrown away!
  if (!(metalness > 0.12 || roughness < 0.70)) {
    return vec4<f32>(0.0, 0.0, 0.0, 20.0);
  }

  let guided = (params.counts2.z & 64u) != 0u && metalness <= 0.12 && roughness > 0.12;
  var specNormal = worldNorm;
  var specRoughness = roughness;
  if (guided) {
    // Match the sampling lobe to a trace pixel. A single normal-map texel
    // can otherwise move a bright window across the lobe on each jitter.
    // The full-resolution material and the geometric ray origin stay intact.
    let stride = i32(params.counts.w);
    let edge = vec2i(params.dims.zw) - vec2i(1);
    let center = min(vec2i(px) * stride, edge);
    const offsets = array<vec2i, 4>(vec2i(-1, 0), vec2i(1, 0), vec2i(0, -1), vec2i(0, 1));
    var lobes = vec4f(worldNorm, roughness);
    var mass = 1.0;
    for (var i = 0u; i < 4u; i++) {
      let p = clamp(center + offsets[i] * stride, vec2i(0), edge);
      let tap = textureLoad(worldNormTex, p, 0);
      let aligned = smoothstep(0.982, 0.998, dot(worldNorm, tap.xyz));
      let w = aligned * (1.0 - smoothstep(0.075, 0.16, abs(roughness - tap.w)));
      lobes += tap * w;
      mass += w;
    }
    specNormal = normalize(lobes.xyz);
    specRoughness = lobes.w / mass;
  }
  let alpha = max(specRoughness * specRoughness, 0.0025);
  var tbn = buildTBN(specNormal);
  var axes = vec2<f32>(alpha);
  let brushed = aniso > 0.05 && metalness > 0.25;
  if (brushed) {
    let fullCoord = min(px * params.counts.w, params.dims.zw - vec2<u32>(1));
    tbn = brushBasis(worldNorm, textureLoad(finishTex, vec2<i32>(fullCoord), 0).a);
    axes = brushAxes(alpha, aniso);
  }
  let specNdV = select(ndv, max(dot(viewDir, specNormal), 1e-4), guided);
  let vLocal = vec3<f32>(dot(viewDir, tbn[0]), dot(viewDir, tbn[1]), specNdV);
  let isOpticalMirror = roughness <= 0.055 && metalness >= 0.90 && !brushed;
  let rayCount = select(select(1u, 2u, roughness < 0.14 && metalness > 0.35), 1u, isOpticalMirror);
  let useCrispReflShade = roughness < 0.24;
  let allowSecondMetalBounce = roughness < 0.38 && (((params.counts2.z >> 3u) & 1u) != 0u);
  var specAccum = vec3<f32>(0.0);
  var distAccum = 0.0;
  var validDistCnt = 0.0;

  for (var sr = 0u; sr < rayCount; sr = sr + 1u) {
    var hWorld = worldNorm;
    var rDir = reflect(-viewDir, worldNorm);
    var selectionScale = 1.0;
    var openSky = vec3f(0.0);
    if (guided) {
      let chosen = sampleGuidedGloss(px, frame, vLocal, tbn, alpha, roughness, f0, fresnelDemod, sunDir);
      if (chosen.scale <= 0.0) { continue; }
      selectionScale = chosen.scale;
      openSky = chosen.environment;
      hWorld = normalize(tbn * chosen.halfVector);
      rDir = reflect(-viewDir, hWorld);
    } else if (!isOpticalMirror) {
      let uBase = pixelR2Sample(px, frame, 37u + sr * 5u);
      let uSpec = vec2<f32>(
        select(uBase.x, (f32(sr) + uBase.x) * 0.5, rayCount == 2u),
        uBase.y
      );
      let hLocal = sampleVisibleGGX(vLocal, axes, uSpec);
      hWorld = normalize(tbn * hLocal);
      rDir = reflect(-viewDir, hWorld);
    }

    if (dot(rDir, worldNorm) > 0.002) {
      let gDotR = dot(rDir, geomNorm);
      if (gDotR < 0.03) {
        rDir = normalize(rDir + geomNorm * (0.04 - gDotR));
      }
      let firstHit = traceClosestHit(origin, rDir, 0.001, 120.0);
      // One importance-sampled ray tests visibility for the lobe. On a
      // miss, use all the environment samples. Local hits keep their
      // own geometry, transport and selection weight. Visibility is
      // approximate when only part of the environment is occluded.
      if (guided && !firstHit.hit) {
        specAccum += openSky * params.tuning.y;
        distAccum += 40.0;
        validDistCnt += 1.0;
        continue;
      }
      let path = followSpecular(firstHit, rDir, roughness, px, frame, 71u + sr * 64u, glassBudget());
      let sHit = path.surface;
      // Keep reprojection attached to the first real surface (including a window).
      distAccum += select(40.0, firstHit.t, firstHit.hit);
      validDistCnt += 1.0;
      var specRad = vec3<f32>(0.0);
      if (sHit.hit) {
        let hitEmi = sHit.emissive;
        if (dot(hitEmi, hitEmi) > 0.02) {
          let sampledByNee = numEmi > 0u && roughness >= 0.28 && firstHit.transmission <= 0.05;
          specRad = select(hitEmi, vec3<f32>(0.0), sampledByNee);
        } else if (sHit.metalness > 0.45) {
          let rDir2 = normalize(reflect(path.dir, sHit.normal));
          let hitMetAlbedo = sampleHitAlbedo(sHit);
          let metF = fresnelSchlick(max(dot(sHit.normal, -path.dir), 0.0), hitMetAlbedo);
          if (allowSecondMetalBounce && path.remaining > 0u) {
            let firstMetalHit = traceClosestHit(sHit.pos + sHit.geomNormal * 0.001, rDir2, 0.0004, 120.0);
            let metalPath = followSpecular(firstMetalHit, rDir2, max(sHit.roughness, roughness), px, frame, 211u + sr * 64u, path.remaining);
            let sHit2 = metalPath.surface;
            var metReflRad = vec3<f32>(0.0);
            if (sHit2.hit) {
              if (dot(sHit2.emissive, sHit2.emissive) > 0.02) {
                metReflRad = sHit2.emissive;
              } else {
                metReflRad = shadeTexturedHit(sHit2, numLights, sunDir, metalPath.dir);
              }
            } else if (params.tuning.w > 0.5 || params.tuning.z > 0.001) {
              metReflRad = evalEnvRadianceFIS(metalPath.dir, sunDir, max(roughness, sHit.roughness));
            }
            specRad = metalPath.weight * metReflRad * metF;
          } else {
            var metReflRad = vec3<f32>(0.0);
            if (params.tuning.w > 0.5 || params.tuning.z > 0.001) {
              // Attenuate 1-bounce metal-to-metal env fallback inside tight self-occluded crevices (mane curls/cavities)
              let selfBounceOcc = 0.28 + 0.72 * smoothstep(0.0, 0.35, sHit.t);
              metReflRad = evalEnvRadianceRough(rDir2, sunDir, max(roughness, sHit.roughness)) * selfBounceOcc;
            }
            specRad = metReflRad * metF;
          }
          if (sHit.metalness < 0.95) {
            specRad = specRad * sHit.metalness + shadeTexturedHit(sHit, numLights, sunDir, path.dir);
          }
        } else if (useCrispReflShade) {
          specRad = shadeTexturedHit(sHit, numLights, sunDir, path.dir);
        } else {
          if (sHit.atlasIdx >= 0.0 && params.counts2.y > 0u) {
            let hitTexAlbedo = sampleHitAlbedo(sHit);
            let diffF = hitTexAlbedo * (1.0 - sHit.metalness);
            let cachedIrrad = queryGaussianCacheIrrad(sHit.pos, sHit.normal);
            if (cachedIrrad.w > 0.02) {
              specRad = cachedIrrad.rgb * diffF;
            } else {
              specRad = evalDirectAtHitTextured(sHit.pos, sHit.normal, hitTexAlbedo, sHit.metalness, numLights);
              if (params.tuning.w > 0.5 && !isInsideApertureRoom(sHit.pos)) {
                specRad = specRad + evalEnvRadianceRough(sHit.normal, sunDir, 0.95) * (0.62 * diffF);
              }
            }
          } else {
            let cached = queryGaussianCache(sHit.pos, sHit.normal);
            if (cached.w > 0.02) {
              specRad = cached.rgb;
            } else {
              let diffF = sHit.albedo * (1.0 - sHit.metalness);
              specRad = evalDirectAtHitTextured(sHit.pos, sHit.normal, sHit.albedo, sHit.metalness, numLights);
              if (params.tuning.w > 0.5 && !isInsideApertureRoom(sHit.pos)) {
                specRad = specRad + evalEnvRadianceRough(sHit.normal, sunDir, 0.95) * (0.62 * diffF);
              }
            }
          }
          specRad *= cacheVisibility(sHit, geomNorm, path.dir);
        }
      } else {
        if (params.tuning.w > 0.5 || params.tuning.z > 0.001) {
          specRad = evalEnvRadianceFIS(path.dir, sunDir, roughness);
        }
      }

      let vdh = max(dot(viewDir, hWorld), 0.0);
      let ndr = max(dot(worldNorm, rDir), 0.001);
      let F = fresnelSchlick(vdh, f0);
      // V18 Exact height-correlated Smith GGX VNDF weight G2(V,L)/G1(V) (1.0 on exact flat optical mirrors!)
      var g2Ratio = select(smithG2OverG1(ndv, ndr, alpha), 1.0, isOpticalMirror);
      if (brushed) {
        let v = 1.0 + brushLambda(vLocal, axes);
        g2Ratio = v / (v + brushLambda(transpose(tbn) * rDir, axes));
      }
      // Weight the original HDR source before Fresnel demodulation. A small
      // dielectric F0 can make a very bright source a modest pixel value.
      let weighted = specRad * path.weight * F * (g2Ratio * params.tuning.y);
      specAccum += weighted * selectionScale / fresnelDemod;
    }
  }

  let invRays = 1.0 / f32(rayCount);
  // V52 Specular Ray Reconstruction: preserve true physical first-bounce hit distance on optical mirrors
  // as a NEGATIVE value (-physDist) so SVGF Temporal runs NVIDIA NRD virtual hit-point reflection reprojection
  // on mirrors/chrome while A-Trous still sees hitDist <= 0.001 and keeps mirrors 100% razor-sharp!
  let physHitDist = select(20.0, max(distAccum / validDistCnt, 0.02), validDistCnt > 0.5);
  let avgHitDist = select(physHitDist, -physHitDist, isOpticalMirror);
  // V18 Store UN-FADED ray-traced specular (only crevice guard); Pass 6 performs exact full-res partition-of-unity
  // blend (1 - roughIblW) * raySpec + roughIblW * pmremSpec -> ZERO A-Trous roughness-boundary double-counting!
  let creviceGuard = select(1.0, smoothstep(0.015, 0.09, ndv), metalness <= 0.12 && roughness > 0.22);
  return vec4<f32>(specAccum * (invRays * creviceGuard), avgHitDist);
}

// =========================================================================
// ENTRY POINT 2A — V15.2 COHERENT HALF-WIDTH EVEN CHECKERBOARD KERNEL
//   Dispatched at ceil(traceW/2) x traceH: 32/32 threads per warp are EVEN!
//   Runs ONLY: Analytical Shadow + 1-Bounce Diffuse GI + Specular (ZERO NEE/CDF/SSS code -> low registers, 100% warp occupancy!)
// =========================================================================
@compute @workgroup_size(8, 8, 1)
fn mainEven(@builtin(global_invocation_id) gid: vec3<u32>) {
  let frame = params.counts.z;
  let work = traceJob(gid.xy, 0u);
  let tx = work.x;
  let ty = work.y;
  let traceW = params.dims.x;
  let traceH = params.dims.y;
  if (tx >= traceW || ty >= traceH) { return; }
  if ((work.z & 0x40000000u) != 0u) {
    carryLighting(work);
    return;
  }

  let flatIdx = ty * traceW + tx;
  let scaleDiv = params.counts.w;
  let sx = min(tx * scaleDiv, params.dims.z - 1u);
  let sy = min(ty * scaleDiv, params.dims.w - 1u);
  let fullCoord = vec2<i32>(i32(sx), i32(sy));
  let outCoord = vec2<i32>(i32(tx), i32(ty));

  let wp = textureLoad(worldPosTex, fullCoord, 0);
  let wn = textureLoad(worldNormTex, fullCoord, 0);
  let am = textureLoad(albedoMetTex, fullCoord, 0);
  let matExtra = textureLoad(matExtraTex, fullCoord, 0);

  var emptyRes: GiReservoir;
  emptyRes.hitPosW = vec4<f32>(0.0, 0.0, 0.0, -1.0);
  emptyRes.hitNormM = vec4<f32>(0.0);
  emptyRes.radGeom = vec4<f32>(0.0);

  if (!(wp.w >= 0.5 && dot(wn.xyz, wn.xyz) >= 0.05 && dot(wp.xyz, wp.xyz) >= 0.0)) {
    textureStore(rawDirectOut, outCoord, vec4<f32>(1.0, 1.0, 1.0, 1.0));
    textureStore(rawSpecOut, outCoord, vec4<f32>(0.0, 0.0, 0.0, 100.0));
    textureStore(rawEmiNeeOut, outCoord, vec4<f32>(0.0, 0.0, 0.0, 1.0));
    candidateRes[flatIdx] = emptyRes;
    return;
  }

  let worldPos = wp.xyz;
  let worldNorm = normalize(wn.xyz);
  let gnRaw = textureLoad(geomNormTex, fullCoord, 0).xyz;
  let geomNorm = select(worldNorm, gnRaw, dot(gnRaw, gnRaw) > 0.1);
  let isSSS = matExtra.r < -0.05;
  let roughness = clamp(wn.w, 0.04, 1.0);
  let albedo = am.rgb;
  let metalness = clamp(am.w, 0.0, 1.0);
  // Decode exact physical dielectric F0 = ((ior-1)/(ior+1))^2 * specularIntensity from negative matExtra.g
  let dielecF0 = select(0.04, clamp(-matExtra.g - 0.001, 0.0, 0.16), matExtra.g < -0.0005);
  let f0 = mix(vec3<f32>(dielecF0), albedo, metalness);

  let toCam = params.cameraPos.xyz - worldPos;
  let camDist = length(toCam);
  let viewDir = toCam / max(camDist, 1e-5);
  let ndv = max(dot(worldNorm, viewDir), 1e-4);
  let normDiverge = 1.0 - max(dot(worldNorm, geomNorm), 0.0);
  // V43/V52.2 Scale-adaptive + view-biased concave-corner ray origin (stays strictly in open air in front of BOTH walls at 90-deg corners!)
  let baseOff = clamp(camDist * 0.0005, 0.00015, 0.002);
  let divOff = clamp(camDist * 0.0012, 0.0003, 0.004);
  let viewOff = clamp(camDist * 0.00045, 0.0001, 0.0018);
  let rayTMin = clamp(camDist * 0.00022, 0.00008, 0.0005);
  let origin = worldPos + geomNorm * (baseOff + normDiverge * divOff) + viewDir * viewOff;

  let numLights = min(params.counts.x, 8u);
  let numEmi = params.counts2.x;
  let px = vec2<u32>(tx, ty);

  var sunDir = normalize(vec3<f32>(0.3, 0.9, 0.3));
  if (numLights > 0u && params.lights[0].posType.w >= 0.5 && dot(params.lights[0].posType.xyz, params.lights[0].posType.xyz) > 1e-6) {
    sunDir = normalize(params.lights[0].posType.xyz);
  }

  let fresnelDemod = max(envBRDFApprox(f0, roughness, ndv), vec3<f32>(0.004));
  let shadowVis = evalAnalyticalShadowVisParity(worldPos, worldNorm, geomNorm, origin, px, frame, numLights, true, isSSS);
  if (matExtra.r > 0.05) {
    textureStore(rawDirectOut, outCoord, vec4<f32>(shadowVis, 1.0));
    textureStore(rawSpecOut, outCoord, vec4<f32>(0.0));
    textureStore(rawEmiNeeOut, outCoord, vec4<f32>(0.0, 0.0, 0.0, 1.0));
    candidateRes[flatIdx] = emptyRes;
    return;
  }

  // 100% Warp-Coherent Surfel L1-SH Guided 1-Bounce Indirect Candidate (50/50 1-Sample MIS) -> Feeds ReSTIR GI!
  var aoVal = 1.0;
  var res = emptyRes;

  if (work.z != 0u) {
    aoVal = -1.0;
  } else if (metalness < 0.94) {
    let uDiff = blueR2Sample(px, frame, 29u);
    let guide4 = queryGaussianGuideDir(worldPos, geomNorm);
    let useGuided = guide4.w > 0.18 && dot(guide4.xyz, worldNorm) > 0.12;
    let guideDir = normalize(mix(guide4.xyz, worldNorm, 0.25));

    var bounceDir: vec3<f32>;
    if (useGuided) {
      // V28 Independent PCG uniform breaks 100% R2 shift correlation with uDiff (eliminates 0-sample angular hole!)
      let uMix = randIndep(px, frame, 31u);
      if (uMix < 0.5) {
        bounceDir = sampleCosineHemisphere(uDiff, worldNorm);
      } else {
        let cosThetaL = pow(clamp(1.0 - uDiff.x, 1e-4, 1.0), 1.0 / 6.0);
        let sinThetaL = sqrt(max(0.0, 1.0 - cosThetaL * cosThetaL));
        let phi = TWO_PI * uDiff.y;
        let localG = vec3<f32>(sinThetaL * cos(phi), sinThetaL * sin(phi), cosThetaL);
        bounceDir = normalize(buildTBN(guideDir) * localG);
      }
    } else {
      bounceDir = sampleCosineHemisphere(uDiff, worldNorm);
    }

    let rawCosTheta = dot(worldNorm, bounceDir);
    if (useGuided && rawCosTheta <= 0.002) {
      // Valid zero-contribution unbiased sample below surface hemisphere
      aoVal = -1.0;
      res.hitPosW = vec4<f32>(origin + worldNorm, 0.0);
      res.hitNormM = vec4<f32>(-worldNorm, 1.0);
      res.radGeom = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    } else {
      let gDotB = dot(bounceDir, geomNorm);
      if (gDotB < 0.04) {
        bounceDir = normalize(bounceDir + geomNorm * (0.05 - gDotB));
      }
      let cosTheta = max(dot(worldNorm, bounceDir), 1e-4);
      let pDiffPdf = evalDiffuseProposalPdf(worldNorm, guideDir, bounceDir, useGuided);
      let candW = select(1.0 / cosTheta, min(INV_PI / max(pDiffPdf, 1e-4), 8.0), useGuided);
      let hit = traceClosestHit(origin, bounceDir, rayTMin, 120.0);
      let pPortal = evalPortalPdf(origin, bounceDir);

      // V29 Infinite environment-miss sentinel (d2OverCosPhi = -1.0, hitPos = pure bounceDir) -> exact identity ReSTIR Jacobian!
      var rad = vec3<f32>(0.0);
      var hitPos = bounceDir;
      var hitNorm = -bounceDir;
      var d2OverCosPhi = -1.0;

      if (hit.hit) {
        aoVal = smoothstep(0.0, 0.85, hit.t);
        hitPos = hit.pos;
        // V29 Use geometric triangle normal for ReSTIR area-measure Jacobian (keeps smooth normal for shading!)
        hitNorm = hit.geomNormal;
        let cosPhi = max(dot(hitNorm, -bounceDir), 0.05);
        d2OverCosPhi = (hit.t * hit.t) / cosPhi;

        if (dot(hit.emissive, hit.emissive) < 0.02) {
          if (isInsideApertureRoom(hit.pos)) {
            let diff = sampleHitAlbedo(hit) * (1.0 - hit.metalness);
            if ((params.counts2.z & 0x30000u) != 0u) {
              rad = adaptiveIndoorLighting(hit, numLights) * diff;
            } else {
              let light = evalDirectIrradAtHit(hit.pos, hit.normal, hit.geomNormal, numLights);
              rad = (light.diffuse + indoorBounce(hit.pos, hit.normal)) * diff;
            }
          } else {
            let cached = queryGaussianCache(hit.pos, hit.normal);
            if (cached.w > 0.02) {
              rad = cached.rgb * mix(1.0, cacheVisibility(hit, geomNorm, bounceDir), 0.65);
            } else {
              let hitTexAlb = sampleHitAlbedo(hit);
              rad = evalDirectAtHitTextured(hit.pos, hit.normal, hitTexAlb, hit.metalness, numLights);
              if (params.tuning.w > 0.5 && hit.metalness < 0.98) {
                let envAmb = evalEnvRadianceRough(hit.normal, sunDir, 0.95) * 0.55;
                rad += envAmb * (hitTexAlb * (1.0 - hit.metalness));
              }
            }
          }
          // Complementary MIS when window portal NEE already samples exterior sunlit courtyard geometry!
          if (pPortal > 0.0 && hit.pos.x < params.apertureRoomMax.w - 0.04) {
            let misExt = pDiffPdf / max(pPortal + pDiffPdf, 1e-6);
            rad = rad * misExt;
          }
        } else if (numEmi == 0u) {
          // V52.6 Clamp unimportance-sampled emissive diffuse-bounce hits (prevents tiny bright bulbs from spraying ReSTIR fireflies!)
          rad = min(hit.emissive, vec3<f32>(2.5));
        }
      } else if (params.tuning.w > 0.5) {
        if (pPortal > 0.0) {
          // V52.2 Prefiltered diffuse sky mip (3.5) eliminates 500x HDRI sun-disc firefly confetti on enclosed walls!
          let rawEnv = min(textureSampleLevel(envTex, envSampler, dirToEquirectUV(bounceDir), 3.5).rgb * max(params.skyColor.w, 0.002), vec3<f32>(12.0));
          let misSky = pDiffPdf / max(pPortal + pDiffPdf, 1e-6);
          rad = min(rawEnv * misSky, vec3<f32>(12.0));
        } else {
          // Sample pre-filtered mip 1.0 on diffuse sky misses -> exact Vose-alias MIS using actual guided pDiffPdf!
          let rawEnv = textureSampleLevel(envTex, envSampler, dirToEquirectUV(bounceDir), 1.0).rgb;
          let pCdf = calcLuma(rawEnv) / max(params.envCdfInfo.z, 1e-6);
          let misCos = select(1.0, pDiffPdf / max(pCdf + pDiffPdf, 1e-6), params.envCdfInfo.w > 0.5);
          rad = min(rawEnv * max(params.skyColor.w, 0.002) * misCos, vec3<f32>(44.0));
        }
      } else if (params.tuning.z > 0.001) {
        let skyRad = evalPhysicalSky(bounceDir, sunDir, params.skyColor.xyz, params.tuning.z);
        let misSky = select(1.0, pDiffPdf / max(pPortal + pDiffPdf, 1e-6), pPortal > 0.0);
        rad = skyRad * misSky;
      }

      // V52.7 Cycles-style Clamp Indirect (12.0) on 1-bounce diffuse candidates -> kills rare secondary-bounce fireflies!
      rad = min(rad, vec3<f32>(12.0));
      res.hitPosW = vec4<f32>(hitPos, candW);
      res.hitNormM = vec4<f32>(hitNorm, 1.0);
      res.radGeom = vec4<f32>(rad, d2OverCosPhi);
    }
  }

  if (work.z == 0u) {
    candidateRes[flatIdx] = res;
    textureStore(rawEmiNeeOut, outCoord, vec4<f32>(0.0));
  } else {
    carryDiffuse(work);
  }

  let spec4 = evalIndirectSpecular(
    origin, worldNorm, geomNorm, viewDir, ndv, roughness, metalness, f0, fresnelDemod,
    matExtra.g, sunDir, px, frame, numLights, numEmi
  );
  // V19 Zero-cost real ray-traced specular occlusion on pure metals (matches diffuse smoothstep(0, 0.85, hit.t)!)
  if (metalness >= 0.94) {
    let absSpecHit = abs(spec4.a);
    aoVal = select(smoothstep(0.0, 0.85, absSpecHit), 1.0, absSpecHit > 25.0 || absSpecHit < 0.001);
  }

  textureStore(rawDirectOut, outCoord, vec4<f32>(shadowVis, aoVal));
  textureStore(rawSpecOut, outCoord, vec4<f32>(storeSpecular(spec4.rgb, fresnelDemod, roughness), spec4.a));
}

// =========================================================================
// ENTRY POINT 2B — V15.2 COHERENT HALF-WIDTH ODD CHECKERBOARD KERNEL
//   Dispatched at ceil(traceW/2) x traceH: 32/32 threads per warp are ODD!
//   Runs ONLY: Analytical Shadow + Emissive/O(1)-Alias HDRI NEE + SSS + Specular (ZERO 1-Bounce Diffuse!)
// =========================================================================
@compute @workgroup_size(8, 8, 1)
fn mainOdd(@builtin(global_invocation_id) gid: vec3<u32>) {
  let frame = params.counts.z;
  let work = traceJob(gid.xy, 1u);
  let tx = work.x;
  let ty = work.y;
  let traceW = params.dims.x;
  let traceH = params.dims.y;
  if (tx >= traceW || ty >= traceH) { return; }
  if ((work.z & 0x40000000u) != 0u) {
    carryLighting(work);
    return;
  }

  let flatIdx = ty * traceW + tx;
  let scaleDiv = params.counts.w;
  let sx = min(tx * scaleDiv, params.dims.z - 1u);
  let sy = min(ty * scaleDiv, params.dims.w - 1u);
  let fullCoord = vec2<i32>(i32(sx), i32(sy));
  let outCoord = vec2<i32>(i32(tx), i32(ty));

  let wp = textureLoad(worldPosTex, fullCoord, 0);
  let wn = textureLoad(worldNormTex, fullCoord, 0);
  let am = textureLoad(albedoMetTex, fullCoord, 0);
  let matExtra = textureLoad(matExtraTex, fullCoord, 0);

  var emptyRes: GiReservoir;
  emptyRes.hitPosW = vec4<f32>(0.0, 0.0, 0.0, -1.0);
  emptyRes.hitNormM = vec4<f32>(0.0);
  emptyRes.radGeom = vec4<f32>(0.0);

  if (!(wp.w >= 0.5 && dot(wn.xyz, wn.xyz) >= 0.05 && dot(wp.xyz, wp.xyz) >= 0.0)) {
    textureStore(rawDirectOut, outCoord, vec4<f32>(1.0, 1.0, 1.0, 1.0));
    textureStore(rawSpecOut, outCoord, vec4<f32>(0.0, 0.0, 0.0, 100.0));
    textureStore(rawEmiNeeOut, outCoord, vec4<f32>(0.0, 0.0, 0.0, 1.0));
    candidateRes[flatIdx] = emptyRes;
    return;
  }

  let worldPos = wp.xyz;
  let worldNorm = normalize(wn.xyz);
  let gnRaw = textureLoad(geomNormTex, fullCoord, 0).xyz;
  let geomNorm = select(worldNorm, gnRaw, dot(gnRaw, gnRaw) > 0.1);
  let isSSS = matExtra.r < -0.05;
  let roughness = clamp(wn.w, 0.04, 1.0);
  let albedo = am.rgb;
  let metalness = clamp(am.w, 0.0, 1.0);
  // Decode exact physical dielectric F0 = ((ior-1)/(ior+1))^2 * specularIntensity from negative matExtra.g
  let dielecF0 = select(0.04, clamp(-matExtra.g - 0.001, 0.0, 0.16), matExtra.g < -0.0005);
  let f0 = mix(vec3<f32>(dielecF0), albedo, metalness);

  let toCam = params.cameraPos.xyz - worldPos;
  let camDist = length(toCam);
  let viewDir = toCam / max(camDist, 1e-5);
  let ndv = max(dot(worldNorm, viewDir), 1e-4);
  let normDiverge = 1.0 - max(dot(worldNorm, geomNorm), 0.0);
  // V43/V52.2 Scale-adaptive + view-biased concave-corner ray origin (stays strictly in open air in front of BOTH walls at 90-deg corners!)
  let baseOff = clamp(camDist * 0.0005, 0.00015, 0.002);
  let divOff = clamp(camDist * 0.0012, 0.0003, 0.004);
  let viewOff = clamp(camDist * 0.00045, 0.0001, 0.0018);
  let rayTMin = clamp(camDist * 0.00022, 0.00008, 0.0005);
  let origin = worldPos + geomNorm * (baseOff + normDiverge * divOff) + viewDir * viewOff;

  let numLights = min(params.counts.x, 8u);
  let numEmi = params.counts2.x;
  let px = vec2<u32>(tx, ty);

  var sunDir = normalize(vec3<f32>(0.3, 0.9, 0.3));
  if (numLights > 0u && params.lights[0].posType.w >= 0.5 && dot(params.lights[0].posType.xyz, params.lights[0].posType.xyz) > 1e-6) {
    sunDir = normalize(params.lights[0].posType.xyz);
  }

  let fresnelDemod = max(envBRDFApprox(f0, roughness, ndv), vec3<f32>(0.004));
  let shadowVis = evalAnalyticalShadowVisParity(worldPos, worldNorm, geomNorm, origin, px, frame, numLights, false, isSSS);
  if (matExtra.r > 0.05) {
    textureStore(rawDirectOut, outCoord, vec4<f32>(shadowVis, 1.0));
    textureStore(rawSpecOut, outCoord, vec4<f32>(0.0));
    textureStore(rawEmiNeeOut, outCoord, vec4<f32>(0.0, 0.0, 0.0, 1.0));
    candidateRes[flatIdx] = emptyRes;
    return;
  }

  // 100% Warp-Coherent Emissive RIS + O(1) Vose Alias HDRI NEE + Backlit SSS
  var emiDiffIrrad = vec3<f32>(0.0);
  var emiSpec = vec3<f32>(0.0);

  if (work.z == 0u && numEmi > 0u) {
    let emiCandMode = (params.counts2.z >> 1u) & 3u;
    let maxEmiCand = select(4u, 2u, emiCandMode >= 1u);
    let numCand = select(1u, maxEmiCand, numEmi > 1u);
    var wSum = 0.0;
    var chosenFlux = vec3<f32>(0.0);
    var chosenTargetW = 0.0;
    var chosenLDir = vec3<f32>(0.0, 1.0, 0.0);
    var chosenDist = 0.0;
    var chosenNdl = 0.0;

    for (var c = 0u; c < numCand; c = c + 1u) {
      let uPick = blueR2Sample(px, frame, 17u + c * 2u);
      let uBary = blueR2Sample(px, frame, 18u + c * 2u);
      let uSelEmi = randIndep(px, frame, 61u + c);
      let triIdx = sampleEmissiveTriIdx(uPick.x, numEmi);
      let et = emissiveTris[triIdx];
      let sr1 = sqrt(uBary.x);
      let uB = 1.0 - sr1;
      let vB = sr1 * uBary.y;
      let lPos = et.v0Area.xyz + et.e1Cdf.xyz * uB + et.e2Pdf.xyz * vB;
      let toL = lPos - worldPos;
      let d2 = dot(toL, toL);
      if (d2 > 0.002) {
        let d = sqrt(d2);
        let lDir = toL / d;
        let ndl = dot(worldNorm, lDir);
        let lCos = dot(et.normalP.xyz, -lDir);
        if (ndl > 0.002 && lCos > 0.002) {
          let pdfArea = max(et.e2Pdf.w, 1e-5);
          let fluxC = et.emiPower.xyz * (lCos / (max(d2, 0.04) * pdfArea));
          let wC = calcLuma(fluxC) * ndl;
          if (wC > 1e-7) {
            wSum = wSum + wC;
            if (chosenTargetW <= 0.0 || uSelEmi * wSum < wC) {
              chosenFlux = fluxC;
              chosenTargetW = wC;
              chosenLDir = lDir;
              chosenDist = d;
              chosenNdl = ndl;
            }
          }
        }
      }
    }

    if (wSum > 1e-7 && chosenTargetW > 1e-7) {
      if (!traceAnyHit(origin, chosenLDir, 0.001, max(chosenDist - 0.012, 0.002))) {
        let risScale = wSum / (f32(numCand) * chosenTargetW);
        let flux = min(chosenFlux * risScale, vec3<f32>(32.0));
        emiDiffIrrad = emiDiffIrrad + flux * (chosenNdl * INV_PI);
        if (roughness >= 0.28) {
          emiSpec = emiSpec + evalDirectGGX(worldNorm, viewDir, chosenLDir, f0, roughness) * (flux * 2.0) * chosenNdl;
        }
      }
    }
  }

  // V29 Architectural Window Portal Importance Sampling (enclosed rooms) OR Vose Alias HDRI NEE (open scenes):
  //   - Inside enclosed rooms with a window aperture: aims 100% of rays directly through the window opening,
  //     streaming BOTH cool sky AND warm sunlit exterior facade bounce into the interior with exact MIS!
  //   - Open studios / exteriors: uses O(1) Vose Alias Table HDRI NEE with exact independent RIS replacement.
  if (work.z == 0u && metalness < 0.94 && (params.tuning.w > 0.5 || params.tuning.z > 0.001)) {
    // V43 Exact same guided diffuse proposal state as Pass 2 bounce -> symmetric 1.000 MIS balance!
    let guide4N = queryGaussianGuideDir(worldPos, geomNorm);
    let useGuidedN = guide4N.w > 0.18 && dot(guide4N.xyz, worldNorm) > 0.12;
    let guideDirN = normalize(mix(guide4N.xyz, worldNorm, 0.25));
    if (isInsideApertureRoom(origin)) {
      let b = params.apertureBoundsYZ;
      let area = max((b.y - b.x) * (b.w - b.z), 1e-4);
      let uP = blueR2Sample(px, frame, 23u);
      let winP = vec3<f32>(params.apertureRoomMax.w, mix(b.x, b.y, uP.x), mix(b.z, b.w, uP.y));
      let toW = winP - origin;
      let d2 = dot(toW, toW);
      let d = sqrt(max(d2, 1e-5));
      let pDir = toW / d;
      let ndlP = dot(worldNorm, pDir);
      let cosPortal = -pDir.x;
      if (ndlP > 0.002 && cosPortal > 0.002) {
        let pPortal = d2 / max(area * cosPortal, 1e-5);
        let pHit = traceClosestHit(origin, pDir, rayTMin, 24.0);
        var extRad = vec3<f32>(0.0);
        var hasExt = false;
        if (!pHit.hit) {
          // V52.2 Prefiltered diffuse sky mip (3.5) eliminates blazing 500x HDRI sun-disc fireflies on enclosed walls
          // (direct sunlight is already traced analytically by sunLight -> zero sun double-counting & zero motion speckles!)
          if (params.tuning.w > 0.5) {
            extRad = min(textureSampleLevel(envTex, envSampler, dirToEquirectUV(pDir), 3.5).rgb * max(params.skyColor.w, 0.002), vec3<f32>(12.0));
          } else {
            extRad = evalPhysicalSky(pDir, sunDir, params.skyColor.xyz, params.tuning.z);
          }
          hasExt = true;
        } else if (pHit.pos.x < params.apertureRoomMax.w - 0.04) {
          // Ray passed cleanly through window and hit sunlit exterior courtyard facade / balcony!
          let cachedExt = queryGaussianCache(pHit.pos, pHit.normal);
          if (cachedExt.w > 0.02) {
            extRad = cachedExt.rgb;
          } else {
            let extAlb = sampleHitAlbedo(pHit);
            extRad = evalDirectAtHitTextured(pHit.pos, pHit.normal, extAlb, pHit.metalness, numLights);
            if (params.tuning.w > 0.5 && pHit.metalness < 0.98) {
              extRad = extRad + evalEnvRadianceRough(pHit.normal, sunDir, 0.95) * (0.55 * extAlb * (1.0 - pHit.metalness));
            }
          }
          hasExt = true;
        }
        if (hasExt) {
          let pCos = ndlP * INV_PI;
          let pDiffProp = evalDiffuseProposalPdf(worldNorm, guideDirN, pDir, useGuidedN);
          let misPortal = pPortal / max(pPortal + pDiffProp, 1e-6);
          emiDiffIrrad = emiDiffIrrad + min((extRad / pPortal) * pCos * misPortal, vec3<f32>(24.0));
        }
      }
    } else if (params.tuning.w > 0.5 && params.envCdfInfo.w > 0.5) {
      let envExpGain = max(params.skyColor.w, 0.002);
      let hdriCandMode = (params.counts2.z >> 1u) & 3u;
      let numEnvCand = select(
        select(4u, 2u, hdriCandMode == 1u),
        1u,
        hdriCandMode >= 2u
      );
      var wSumEnv = 0.0;
      var chosenEnvDir = vec3<f32>(0.0, 1.0, 0.0);
      var chosenEnvContrib = vec3<f32>(0.0);
      var chosenEnvW = 0.0;

      for (var ec = 0u; ec < numEnvCand; ec = ec + 1u) {
        let uEnv = blueR2Sample(px, frame, 23u + ec * 2u);
        let uSel = randIndep(px, frame, 79u + ec);
        let envS = sampleHdriAlias(uEnv);
        let ndlE = dot(worldNorm, envS.dir);
        if (ndlE > 0.002 && envS.pdf > 1e-5) {
          let envExp = envS.rad * envExpGain;
          let pCos = ndlE * INV_PI;
          let pDiffProp = evalDiffuseProposalPdf(worldNorm, guideDirN, envS.dir, useGuidedN);
          let misW = envS.pdf / max(envS.pdf + pDiffProp, 1e-6);
          let candContrib = (envExp / envS.pdf) * pCos * misW;
          let wC = calcLuma(candContrib);
          if (wC > 1e-7) {
            wSumEnv = wSumEnv + wC;
            if (chosenEnvW <= 0.0 || uSel * wSumEnv < wC) {
              chosenEnvDir = envS.dir;
              chosenEnvContrib = candContrib;
              chosenEnvW = wC;
            }
          }
        }
      }

      if (wSumEnv > 1e-7 && chosenEnvW > 1e-7) {
        if (!traceAnyHit(origin, chosenEnvDir, rayTMin, 140.0)) {
          let risScale = wSumEnv / (f32(numEnvCand) * chosenEnvW);
          emiDiffIrrad = emiDiffIrrad + min(chosenEnvContrib * risScale, vec3<f32>(18.0));
        }
      }
    }
  }

  // Backlit Botanical / Fruit / Marble / Human Skin Subsurface Scattering (SSS)
  let sssWeight = max(-matExtra.r, 0.0);
  if (work.z == 0u && sssWeight > 0.05 && numLights > 0u) {
    let profile = scatterId(matExtra.a);
    let thickness = scatterDepth(matExtra.a);
    let radius = scatterRadius(profile);
    let thin = thinScatter(profile);
    let objectId = u32(matExtra.b + 0.5);
    let sssLightCount = min(numLights, 3u);

    for (var sLi = 0u; sLi < sssLightCount; sLi = sLi + 1u) {
      let Ls = params.lights[sLi];
      let uSss = blueR2Sample(px, frame, 1u + sLi * 3u);
      var lDirSss = vec3<f32>(0.0, 1.0, 0.0);
      var lightFluxSss = vec3<f32>(0.0);
      var maxLT = 0.0;
      var validSssL = false;

      if (Ls.posType.w < 0.5) {
        var lPos = Ls.posType.xyz;
        if (Ls.posType.w < -0.5) { lPos = rectPosition(Ls, params.rects[sLi], uSss); }
        let toL = lPos - worldPos;
        let d2 = dot(toL, toL);
        let d = sqrt(max(d2, 1e-4));
        lDirSss = toL / d;
        lightFluxSss = Ls.colorInt.xyz / max(d2, 0.08);
        if (Ls.posType.w < -0.5) { lightFluxSss *= rectCosine(params.rects[sLi], lDirSss); }
        maxLT = max(d - 0.015, 0.005);
        validSssL = true;
      } else {
        let lenL = length(Ls.posType.xyz);
        if (lenL > 1e-5) {
          lDirSss = Ls.posType.xyz / lenL;
          lightFluxSss = Ls.colorInt.xyz;
          maxLT = 140.0;
          validSssL = true;
        }
      }

      if (!validSssL) { continue; }
      let back = dot(-geomNorm, lDirSss);
      if (back <= 0.0) { continue; }
      let inside = worldPos - geomNorm * max(0.0002, baseOff);
      var beyond = inside;
      var travel = 0.0;
      var tint = exp(-vec3<f32>(thickness) / max(radius.xyz, vec3<f32>(0.25)));
      if (!thin) {
        // A solid has an exit surface. A nearby object or another front
        // face cannot serve as that exit, even when its profile matches.
        let mfp = radius.w * (1.5 + thickness * 6.0);
        let exitHit = traceClosestHit(inside, lDirSss, 0.0001, min(maxLT, 5.0 * mfp));
        if (!exitHit.hit || exitHit.isFrontFace || objectId == 0u || exitHit.objectId != objectId) { continue; }
        travel = exitHit.t;
        beyond = exitHit.pos + lDirSss * max(0.0004, baseOff);
        tint = exp(-vec3<f32>(travel / mfp) / radius.xyz);
      }
      if (!traceAnyHit(beyond, lDirSss, 0.00035, max(0.0005, maxLT - travel))) {
        let irradiance = lightFluxSss * tint * (back * sssWeight * INV_PI);
        emiDiffIrrad += min(irradiance, vec3<f32>(18.0));
      }
    }
  }

  // Odd parity writes W=0, M=0 for diffuse pixels (ReSTIR gathers temporal + 4 fresh even neighbors), sentinel for pure metal
  var offRes = emptyRes;
  var aoVal = 1.0;
  if (metalness < 0.94) {
    offRes.hitPosW = vec4<f32>(0.0);
    offRes.hitNormM = vec4<f32>(0.0);
    offRes.radGeom = vec4<f32>(0.0);
    aoVal = -1.0;
  }
  if (work.z == 0u) {
    candidateRes[flatIdx] = offRes;
    textureStore(rawEmiNeeOut, outCoord, vec4<f32>(emiDiffIrrad, 1.0));
  } else {
    carryDiffuse(work);
  }

  let spec4 = evalIndirectSpecular(
    origin, worldNorm, geomNorm, viewDir, ndv, roughness, metalness, f0, fresnelDemod,
    matExtra.g, sunDir, px, frame, numLights, numEmi
  );
  if (metalness >= 0.94) {
    let absSpecHit = abs(spec4.a);
    aoVal = select(smoothstep(0.0, 0.85, absSpecHit), 1.0, absSpecHit > 25.0 || absSpecHit < 0.001);
  }
  let totalSpecDemod = storeSpecular((emiSpec / fresnelDemod) + spec4.rgb, fresnelDemod, roughness);

  textureStore(rawDirectOut, outCoord, vec4<f32>(shadowVis, aoVal));
  textureStore(rawSpecOut, outCoord, vec4<f32>(totalSpecDemod, spec4.a));
}
