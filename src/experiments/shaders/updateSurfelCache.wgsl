// Update the directional incident light and direct sources on mesh Gaussians.
// A rectangle uses two rays, a point or sun uses one. Two further rays
// sample emissive triangles. Linked worlds propagate bounces separately.
// Other scenes trace cosine-weighted rays against the previous field.
struct SurfelUpdateParams {
  counts:    vec4<u32>, // 0..15:   x = numL0, y = numLights, z = tableMask, w = frameIndex
  counts2:   vec4<u32>, // 16..31:  x = numEmissive, y = lightChanged, z = reset (1) | optical cache (2), w = numParticleLights
  tuning:    vec4<f32>, // 32..47:  x = cellSize, y = multiBounceGain, z = skyIntensity, w = hasHdriEnv (>0.5)
  skyColor:  vec4<f32>, // 48..63:  xyz = sky linear radiance, w = hdriExposure
  lights:    array<Light, 8>,          // 64..319   (256 bytes)
  tlasCfg:   vec4<u32>,                // 320..335  (x = numInstances, y = refitting, z = cache visibility, w = stable updates)
  instances: array<TlasInstance, 16>,  // 336..2895 (2560 bytes)
  rects:     array<RectFrame, 8>,
  transport: vec4<u32>, // x = directions | sky guide << 7 | mobile count << 8, y = 1 on first build, else moved slots << 1
  dirtyMin:  vec4<f32>, // swept world bounds of all changed rigid instances
  dirtyMax:  vec4<f32>,
  visit: VisitSet,
};

struct ParticleLightBlock {
  entries: array<vec4<f32>, 32>, // 16 dynamic GI particle lights x [posRange, rgbActive]
};

@group(0) @binding(0) var<uniform> params: SurfelUpdateParams;
@group(0) @binding(1) var<storage, read> bvhNodes: array<BvhNode>;
@group(0) @binding(2) var<storage, read> triGeom: array<TriGeom>;
@group(0) @binding(3) var<storage, read> triShade: array<TriShade>;
@group(0) @binding(4) var<storage, read> gaussiansIn: array<Gaussian>;
@group(0) @binding(5) var<storage, read_write> gaussiansOut: array<Gaussian>;
// Binding 6 is supplied by fieldBinding. Only the field variants write the suffix.
@group(0) @binding(7) var<storage, read> hashIndices: array<u32>;
@group(0) @binding(8) var<storage, read> emissiveTris: array<EmissiveTri>;
@group(0) @binding(9) var envTex: texture_2d<f32>;
@group(0) @binding(10) var envSampler: sampler;
@group(0) @binding(11) var<uniform> particleLights: ParticleLightBlock;

fn luma(c: vec3<f32>) -> f32 {
  return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn surfelTransmits(tag:f32,triId:u32,orig:vec3f,dir:vec3f)->bool{
  // Transmitted light contributes to the surfel as before. Never
  // promote a glass or stochastic foliage pass to a clear segment.
  if (tag > 0.5) { return true; }
  // Support translucent SSS leaves (tag < -0.05): allow partial stochastic light transmission through thin foliage
  if (tag < -0.05) {
    let sssTrans = select(clamp(-tag * 0.5, 0.0, 0.35), 0.35, tag < -0.5);
    let leafH = pcgHash(
      (triId * 668265263u) ^
      (params.counts.w * 374761393u) ^
      bitcast<u32>(orig.x) ^
      (bitcast<u32>(orig.y) * 1664525u) ^
      (bitcast<u32>(orig.z) * 1013904223u) ^
      (bitcast<u32>(dir.x) * 2246822519u) ^
      (bitcast<u32>(dir.z) * 3266489917u)
    );
    if (f32(leafH & 0x00ffffffu) * (1.0 / 16777216.0) < sssTrans) { return true; }
  }
  return false;
}

// 1 = blocked, 2 = clear, 4 = light reaches the surfel but the observation
// is unsuitable for hard-shadow reuse (transmitted or degenerate segment).
// A single traversal serves both indirect lighting and the visibility cache.
fn surfelShadow(orig: vec3<f32>, dir: vec3<f32>, tMin: f32, tMax: f32) -> u32 {
  if (!(dot(dir, dir) > 1e-12) || !(dot(orig, orig) >= 0.0) || !(tMax > tMin)) { return 4u; }
  var visibility = 2u;
  let invDirW = safeInvDir(dir);
  let numInst = min(max(params.tlasCfg.x, 1u), 16u);
  var stack: array<u32, 32>;

  // V28 2-Level Dynamic BLAS/TLAS traversal (dynamic-first): Pass 1 sees 100% of hero/furniture instances!
  var visits=0u;
  if(qr_instMask){visits=instanceMask(orig,invDirW,dir,0.,tMin,tMax,0u,numInst,false);}
  for (var ii = 0u; ii < numInst; ii = ii + 1u) {
    var instIdx = numInst - 1u - ii;
    if(qr_instMask){
      if(visits==0u){break;}
      instIdx=firstLeadingBit(visits);
      visits^=1u<<instIdx;
    }else if (params.instances[instIdx].aabbMaxActive.w < 0.5) { continue; }

    var rOrig = orig;
    var rDir = dir;
    var rInvDir = invDirW;
    if (instIdx > 0u) {
      if(!qr_instMask){
        let dInst = intersectAABB(
          orig,
          invDirW,
          tMin,
          tMax,
          params.instances[instIdx].aabbMinRoot.xyz,
          params.instances[instIdx].aabbMaxActive.xyz
        );
        if (dInst >= tMax || dInst >= 1e29) { continue; }
      }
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
        // Independent triangle tests, original order and world-space leaf
        // hash. A transmitted hit cannot hide an opaque hit behind it.
        if(qr_sharedRays){
          for(var i=0u;i<triCount;i+=2u){
            let ai=firstTri+i;
            let bi=firstTri+min(i+1u,triCount-1u);
            let a=triGeom[ai];
            let b=triGeom[bi];
            let ha=intersectTriangle(rOrig,rDir,a,tMin,tMax,1e-7).hit;
            let hb=intersectTriangle(rOrig,rDir,b,tMin,tMax,1e-7).hit;
            if(ha){
              if(!surfelTransmits(a.e2.w,ai,orig,dir)){return 1u;}
              visibility=4u;
            }
            if(hb && ai!=bi){
              if(!surfelTransmits(b.e2.w,bi,orig,dir)){return 1u;}
              visibility=4u;
            }
          }
        }else{
          for (var i = 0u; i < triCount; i = i + 1u) {
            let triId = firstTri + i;
            let tg = triGeom[triId];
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
            if (!(t > tMin && t < tMax)) { continue; }
            if(!surfelTransmits(tg.e2.w,triId,orig,dir)){return 1u;}
            visibility=4u;
          }
        }
        if (sp == 0) { break; }
        sp = sp - 1;
        nodeMeta = stack[sp];
      } else {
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
  return visibility;
}

// A half-open instance range separates immutable architecture from moving props.
fn traceSegment(orig: vec3<f32>, dir: vec3<f32>, tMin: f32, tMaxIn: f32, first: u32, end: u32) -> HitInfo {
  var emptyInfo: HitInfo;
  emptyInfo.hit = false;
  emptyInfo.t = tMaxIn;
  if (!(dot(dir, dir) > 1e-12) || !(dot(orig, orig) >= 0.0) || !(tMaxIn > tMin)) { return emptyInfo; }
  let invDirW = safeInvDir(dir);
  let numInst = min(end, 16u);
  var stack: array<u32, 32>;
  var bestT = tMaxIn;
  var bestTri = 0u;
  var bestInst = 0u;
  var bestU = 0.0;
  var bestV = 0.0;
  var didHit = false;

  var visits=0u;
  if(qr_instMask){visits=instanceMask(orig,invDirW,dir,0.,tMin,tMaxIn,first,numInst,false);}
  for (var ii = 0u; ii + first < numInst; ii = ii + 1u) {
    var instIdx = numInst - 1u - ii;
    if(qr_instMask){
      if(visits==0u){break;}
      instIdx=firstLeadingBit(visits);
      visits^=1u<<instIdx;
    }else if (params.instances[instIdx].aabbMaxActive.w < 0.5) { continue; }

    var rOrig = orig;
    var rDir = dir;
    var rInvDir = invDirW;
    if (instIdx > 0u) {
      if(!qr_instMask || bestT<tMaxIn){
        let dInst = intersectAABB(
          orig,
          invDirW,
          tMin,
          bestT,
          params.instances[instIdx].aabbMinRoot.xyz,
          params.instances[instIdx].aabbMaxActive.xyz
        );
        if (dInst >= bestT) { continue; }
      }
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
            bestInst = instIdx;
            bestU = u;
            bestV = v;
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
  info.instanceId = bestInst;
  if (didHit) {
    let tg = triGeom[bestTri];
    let ts = triShade[bestTri];
    info.pos = orig + dir * bestT;
    let rawNLocal = ts.normalRgh.xyz;
    var rawN: vec3<f32>;
    if (bestInst > 0u) {
      let im = params.instances[bestInst].invMatrix;
      rawN = normalize(vec3<f32>(
        dot(im[0].xyz, rawNLocal),
        dot(im[1].xyz, rawNLocal),
        dot(im[2].xyz, rawNLocal)
      ));
    } else {
      rawN = normalize(rawNLocal);
    }
    let front = dot(rawN, dir) <= 0.0;
    info.isFrontFace = front;
    info.normal = select(-rawN, rawN, front);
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

fn queryGaussianCacheIn(pos: vec3<f32>, normal: vec3<f32>) -> vec4<f32> {
  let cellSize = params.tuning.x;
  let invCell = 1.0 / cellSize;
  let cell = vec3<i32>(floor(pos * invCell));
  let nb = normalBucket6(normal);
  let bucket = hashCell4(cell, nb, params.counts.z);
  let bucketInfo = hashMeta[bucket];
  let offset = bucketInfo.x;
  let count = min(bucketInfo.y, 24u);

  var radSum = vec3<f32>(0.0);
  var wSum = 0.0;
  let inv2Sig2 = 1.0 / max(2.0 * cellSize * cellSize * 0.45, 1e-4);

  for (var i = 0u; i < count; i = i + 1u) {
    let g = gaussiansIn[hashIndices[offset + i]];
    // Emission belongs to the actual emitting triangles, never a nearby hit.
    if (dot(g.emissiveId.xyz, g.emissiveId.xyz) > 0.02) { continue; }
    let gNorm = g.normalRgh.xyz;
    let ndot = dot(normal, gNorm);
    if (ndot < 0.55) { continue; }
    let delta = g.posArea.xyz - pos;
    let planeDist = abs(dot(delta, normal));
    if (planeDist > cellSize * 0.35) { continue; }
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

// Binary search power-weighted CDF of emissive scene triangles -> O(log M) explicit NEE!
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

// Trace independent direct-light tests together. Keep the original source
// order and sample sequence for the reduction, including the two emissive
// draws after all analytic lights. Eight rectangles plus two triangle rays
// are the largest possible packet. Each lane handles at most three tests.
var<workgroup> sourceHits:array<u32,144>;
var<workgroup> sourceCache:array<u32,8>;

fn packetHit(which:u32,initial:u32,old:u32,flags:u32,pos:vec3f,normal:vec3f,origin:vec3f)->u32 {
  var seed=initial;
  var k=which;
  var ray=vec3f(0.);
  var far=140.;
  let count=min(params.counts.y,8u);
  var li=0u;
  for(;li<count;li++){
    let L=params.lights[li];
    let rect=L.posType.w< -.5;
    let countHere=select(1u,2u,rect);
    if(k<countHere){
      if(!rect && (flags&2u)!=0u && (flags&(4u<<li))!=0u && ((old>>(3u*li))&7u)!=0u){return 0u;}
      if(L.posType.w>=.5){
        ray=normalize(L.posType.xyz);
      }else{
        var point=L.posType.xyz;
        if(rect){
          if(k>0u){seed=pcgHash(pcgHash(seed));}
          let u=vec2f(randFloat(&seed),randFloat(&seed));
          point=rectPosition(L,params.rects[li],u);
        }
        let delta=point-pos;
        let d=sqrt(max(dot(delta,delta),1e-4));
        ray=delta/d;
        far=d-.02;
      }
      if(!(dot(normal,ray)>.001)){return 0u;}
      break;
    }
    k-=countHere;
    seed=pcgHash(pcgHash(seed));
    if(rect){seed=pcgHash(pcgHash(seed));}
  }
  if(li>=count){
    if(params.counts2.x==0u || k>1u){return 0u;}
    if(k==1u){seed=pcgHash(pcgHash(pcgHash(seed)));}
    let tri=emissiveTris[sampleEmissiveTriIdx(randFloat(&seed),params.counts2.x)];
    let root=sqrt(randFloat(&seed));
    let v=root*randFloat(&seed);
    let delta=(tri.v0Area.xyz+tri.e1Cdf.xyz*(1.-root)+tri.e2Pdf.xyz*v)-pos;
    let d2=dot(delta,delta);
    if(d2<.002){return 0u;}
    let d=sqrt(d2);
    ray=delta/d;
    far=d-.02;
    if(!(dot(normal,ray)>.002 && dot(tri.normalP.xyz,-ray)>.002)){return 0u;}
  }
  return surfelShadow(origin,ray,.004,far);
}

fn directHit(key:u32,origin:vec3f,dir:vec3f,far:f32)->u32 {
  // A skipped or borderline test must still be evaluated if requested.
  if(qr_parallelSource && sourceHits[key]!=0u){return sourceHits[key];}
  return surfelShadow(origin,dir,.004,far);
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index=gid.x / select(1u,8u,qr_parallelSource);
  let idx=min(index,params.counts.x-1u);
  let lane=gid.x&7u;
  let groupId=(gid.x&63u)>>3u;
  let base=18u*groupId;

  var g = gaussiansIn[idx];
  let mobileCount = params.transport.x >> 8u;
  let firstMoving = params.counts.x - mobileCount;
  let moving = qr_mobileField && idx >= firstMoving;
  if (moving) {
    let row = arrayLength(&hashIndices)-4u-8u*(params.counts.x-idx);
    let point = bitcast<vec3f>(vec3u(hashIndices[row],hashIndices[row+1u],hashIndices[row+2u]));
    let n = bitcast<vec3f>(vec3u(hashIndices[row+4u],hashIndices[row+5u],hashIndices[row+6u]));
    let t = params.instances[hashIndices[row+3u]];
    let basis = mat3x3f(t.worldMatrix[0].xyz,t.worldMatrix[1].xyz,t.worldMatrix[2].xyz);
    let transformed = (transpose(t.invMatrix)*vec4f(n,0.0)).xyz;
    let area = bitcast<f32>(hashIndices[row+7u])*abs(determinant(basis))*length(transformed);
    g.posArea = vec4f((t.worldMatrix*vec4f(point,1.0)).xyz,area);
    g.normalRgh = vec4f(normalize(transformed),g.normalRgh.w);
  }
  let pos = g.posArea.xyz;
  let normal = normalize(g.normalRgh.xyz);
  let albedo = g.albedoMet.xyz;
  let met = g.albedoMet.w;
  let emissive = g.emissiveId.xyz;
  let prevRad = g.radCount.xyz;

  var seed = pcgHash(idx * 1973u + params.counts.w * 9277u + 1337u);
  let origin = pos + normal * 0.008;
  let numLights = min(params.counts.y, 8u);
  let numEmi = params.counts2.x;

  // 1. Direct lighting with per-source visibility.
  var directIrrad = vec3<f32>(0.0);
  var dirAccum = vec3<f32>(0.0);
  var energyAccum = 0.0;
  var litMask = 0u;
  var reliableMask = 0u;
  let flags = bitcast<u32>(params.visit.hi.w);
  let fieldActive = qr_fieldReuse && (flags & 2u) != 0u;
  // Keep the 17 vec2 rows of angular lookup per surface ahead of this
  // cache. The motion grid remains at the very end of the same buffer.
  let fieldBase = params.counts.z + 1u + select(0u,53u*params.counts.x,qr_dirTable);
  var oldVisibility = 0u;
  var newVisibility = 0u;
  var rectSlot = 0u;
  if (fieldActive && index<params.counts.x && (!qr_parallelSource || lane==0u)) { oldVisibility = hashMeta[fieldBase+idx].x; }
  if(qr_parallelSource){
    if(lane==0u){sourceCache[groupId]=oldVisibility;}
    workgroupBarrier();
    // The last, possibly partial workgroup must reach both barriers.
    let upper=select(0u,numLights*2u+select(0u,2u,numEmi>0u),index<params.counts.x);
    for(var k=lane;k<upper;k+=8u){
      sourceHits[base+k]=packetHit(k,seed,sourceCache[groupId],flags,pos,normal,origin);
    }
    workgroupBarrier();
    if(lane!=0u){return;}
  }
  if(index>=params.counts.x){return;}
  if (!moving && (params.transport.w & 1u) != 0u && params.counts2.x == 0u && params.counts.w >= 2u) {
    let center = (params.dirtyMax.xyz+params.dirtyMin.xyz)*0.5;
    let radius = length(params.dirtyMax.xyz-params.dirtyMin.xyz)*0.5;
    var affected = false;
    for (var i=0u;i<min(params.counts.y,8u);i++) {
      if (mayCrossShadow(center-pos,radius,pos,params.lights[i],params.rects[i])) {
        affected = true;
        break;
      }
    }
    if (!affected) {
      // Preserve converged area-light samples when the prop moved elsewhere.
      // Bounce propagation still updates indirect light over the whole graph.
      var o = g;
      o.radCount = vec4f(max(vec3f(0.0),prevRad - g.indirectSu.xyz*mix(albedo,vec3f(1.),.04*smoothstep(.38,.75,g.normalRgh.w))*(1.0-met)),g.radCount.w);
      o.indirectSu = vec4f(0.0);
      if((flags&0x2000000u)!=0u){o.radCount=g.radCount;o.indirectSu=g.indirectSu;}
      gaussiansOut[idx] = o;
      return;
    }
  }

  var cursor=base;
  for (var li = 0u; li < numLights; li = li + 1u) {
    let L = params.lights[li];
    var lightAccum = vec3<f32>(0.0);
    let rectangle = L.posType.w < -0.5;
    let keep = fieldActive && (flags & (4u << li)) != 0u;
    let cachedHit = select(0u,(oldVisibility >> (3u*li)) & 7u,keep && !rectangle);
    let bank = qr_fieldIntegral && fieldActive && rectangle && rectSlot < ((flags >> 10u) & 15u);
    let row = fieldBase + params.counts.x + 4u * (rectSlot * params.counts.x + idx);
    let beforeMoment = vec4f(dirAccum,energyAccum);
    var priorWindow = WindowIntegral();
    if (bank) {
      rectSlot++;
      if (keep) { priorWindow = loadWindow(row); }
      // During a different source's edit the linked path discards the old
      // combined source. Reuse only this independent, mature area integral.
      // Static passes still use the original estimator and refine the bank.
      if (params.counts2.y != 0u && priorWindow.count >= 24.0) {
        directIrrad += priorWindow.energy;
        dirAccum += priorWindow.moment.xyz;
        energyAccum += priorWindow.moment.w;
        // Two samples each consume two PCG draws. Later sources and
        // emissive NEE must see the same sequence with either branch.
        seed = pcgHash(pcgHash(pcgHash(pcgHash(seed))));
        // Visibility evidence is disabled for light edits below.
        continue;
      }
    }
    let samples = select(1u, 2u, rectangle);
    let invSamples = 1.0 / f32(samples);
    // A rectangle contributes evidence only if both sampled points agree.
    var consensus = 3u;
    for (var s = 0u; s < samples; s = s + 1u) {
      // Advance even for cached, back-facing or degenerate samples.
      cursor++;
      let u = vec2<f32>(randFloat(&seed), randFloat(&seed));
      if (L.posType.w < 0.5) {
        var lPos = L.posType.xyz;
        if (rectangle) { lPos = rectPosition(L, params.rects[li], u); }
        let toL = lPos - pos;
        let d2 = dot(toL, toL);
        let d = sqrt(max(d2, 1e-4));
        let dir = toL / d;
        let ndl = dot(normal, dir);
        if (!(ndl > 0.001)) { consensus = 0u; continue; }
        var observed = cachedHit;
        if (observed == 0u) { observed = directHit(cursor-1u,origin,dir,d-.02); }
        if (fieldActive && !rectangle) { newVisibility |= observed << (3u*li); }
        consensus &= select(0u, observed, ndl > 0.08 && d > 0.12);
        if (observed != 1u) {
          var cosEmitter = 1.0;
          if (rectangle) { cosEmitter = rectCosine(params.rects[li], dir); }
          let lightContrib = L.colorInt.xyz * (ndl * cosEmitter / max(d2, 0.08));
          lightAccum = lightAccum + lightContrib;
          let eW = max(luma(lightContrib), 0.0) * (invSamples * INV_PI);
          dirAccum = dirAccum + dir * eW;
          energyAccum = energyAccum + eW;
        }
      } else {
        let dir = normalize(L.posType.xyz);
        let ndl = dot(normal, dir);
        if (!(ndl > 0.001)) { consensus = 0u; continue; }
        var observed = cachedHit;
        if (observed == 0u) { observed = directHit(cursor-1u,origin,dir,140.); }
        if (fieldActive && !rectangle) { newVisibility |= observed << (3u*li); }
        consensus &= select(0u, observed, ndl > 0.08);
        if (observed != 1u) {
          let lightContrib = L.colorInt.xyz * ndl;
          lightAccum = lightAccum + lightContrib;
          let eW = max(luma(lightContrib), 0.0) * (invSamples * INV_PI);
          dirAccum = dirAccum + dir * eW;
          energyAccum = energyAccum + eW;
        }
      }
    }
    let bit = 1u << li;
    litMask |= select(0u, bit, consensus == 2u);
    reliableMask |= select(0u, bit, consensus != 0u);
    directIrrad = directIrrad + lightAccum * invSamples;
    if (bank) {
      extendWindow(row,priorWindow,lightAccum*invSamples,vec4f(dirAccum,energyAccum)-beforeMoment);
    }
  }
  if (fieldActive) { putField(fieldBase+idx,vec2u(newVisibility,0u)); }

  // 2. Explicit Emissive-Triangle NEE (2 stratified samples -> smooth orb & ceiling light on surfels!)
  if (numEmi > 0u) {
    var emiAccum = vec3<f32>(0.0);
    for (var s = 0u; s < 2u; s = s + 1u) {
      cursor++;
      let triIdx = sampleEmissiveTriIdx(randFloat(&seed), numEmi);
      let et = emissiveTris[triIdx];
      let sr1 = sqrt(randFloat(&seed));
      let uB = 1.0 - sr1;
      let vB = sr1 * randFloat(&seed);
      let lPos = et.v0Area.xyz + et.e1Cdf.xyz * uB + et.e2Pdf.xyz * vB;
      let toL = lPos - pos;
      let d2 = dot(toL, toL);
      if (d2 < 0.002) { continue; }
      let d = sqrt(d2);
      let dir = toL / d;
      let ndl = dot(normal, dir);
      let lCos = dot(et.normalP.xyz, -dir);
      if (ndl > 0.002 && lCos > 0.002) {
        if (directHit(cursor-1u,origin,dir,d-.02) != 1u) {
          let geomTerm = (ndl * lCos) / max(d2, 0.04);
          let pdfArea = max(et.e2Pdf.w, 1e-5);
          // Clamp extreme close-range Jacobian singularities gently
          let emiContrib = min(et.emiPower.xyz * (geomTerm / pdfArea), vec3<f32>(45.0));
          emiAccum = emiAccum + emiContrib;
          let eW = max(luma(emiContrib), 0.0) * (0.5 * INV_PI);
          dirAccum = dirAccum + dir * eW;
          energyAccum = energyAccum + eW;
        }
      }
    }
    directIrrad = directIrrad + emiAccum * 0.5;
  }

  // 2b. V21 Real-Time Radiant Particle -> World Multi-Bounce GI Injection (0.00 ms when numParticleLights == 0!)
  let numPL = min(params.counts2.w, 16u);
  if (numPL > 0u) {
    for (var pi = 0u; pi < numPL; pi = pi + 1u) {
      let pPosR = particleLights.entries[pi * 2u];
      let pColA = particleLights.entries[pi * 2u + 1u];
      if (pColA.w < 0.5 || pPosR.w <= 0.01) { continue; }
      let toP = pPosR.xyz - pos;
      let d2 = dot(toP, toP);
      let maxR = pPosR.w;
      if (d2 >= maxR * maxR || d2 < 1e-5) { continue; }
      let d = sqrt(d2);
      let dir = toP / d;
      let ndl = dot(normal, dir);
      if (ndl > 0.002) {
        let win = clamp(1.0 - d / maxR, 0.0, 1.0);
        let atten = (win * win) / max(d2, 0.025);
        let contrib = min(pColA.xyz * (ndl * atten), vec3<f32>(18.0));
        directIrrad = directIrrad + contrib;
        let eW = max(luma(contrib), 0.0) * INV_PI;
        dirAccum = dirAccum + dir * eW;
        energyAccum = energyAccum + eW;
      }
    }
  }

  // 3. Diffuse transport through the scene BVH.
  var bounceSum = vec3<f32>(0.0);
  let multiBounceGain = params.tuning.y;
  // The linked path gathers after the direct sources are complete.
  let linked = params.transport.x != 0u;
  // A refracted view magnifies differences between nearby cache samples.
  // Cover every azimuth stratum once with a random rotation per surfel.
  // The first two updates replace history, so use a denser lattice there.
  let reset = (params.counts2.z & 1u) != 0u || params.counts.w < 2u;
  let optical = (params.counts2.z & 2u) != 0u;
  let rays = select(4u, select(8u, 16u, reset), optical);
  let invRays = 1.0 / f32(rays);
  var jitter: vec2f;
  if (optical) { jitter = pixelR2Sample(vec2u(idx, 0u), params.counts.w, 0u); }
  for (var b = 0u; b < select(rays, 0u, linked); b = b + 1u) {
    var u: vec2f;
    if (optical) {
      let step = select(3.0 / 8.0, 7.0 / 16.0, rays == 16u);
      u = vec2f((f32(b) + jitter.x) * invRays, fract(jitter.y + f32(b) * step));
    } else {
      u = vec2f((f32(b) + randFloat(&seed)) * 0.25, randFloat(&seed));
    }
    let bDir = sampleCosineHemisphere(u, normal);
    let hit = traceSegment(origin, bDir, 0.004, 120.0, 0u, params.tlasCfg.x);
    var bounceSample = vec3<f32>(0.0);
    if (hit.hit) {
      // Skip emissive hits in indirect bounce since emissives are already explicitly NEE-sampled above!
      if (dot(hit.emissive, hit.emissive) < 0.02) {
        let cached = queryGaussianCacheIn(hit.pos, hit.normal);
        bounceSample = cached.rgb;
      }
    } else if (params.tuning.w > 0.5) {
      let eUV = dirToEquirectUV(bDir);
      // V19.2 Sample pre-filtered mip 2.0 with full 36.0 HDR headroom so surfel bounces capture 100%
      // of sunlit HDRI windows -> restores rich warm wood-table & interior color bleed onto light clay/plaster!
      bounceSample = min(textureSampleLevel(envTex, envSampler, eUV, 2.0).rgb * max(params.skyColor.w, 0.002), vec3<f32>(36.0));
    } else if (params.tuning.z > 0.001) {
      let sunDir = select(
        normalize(vec3<f32>(0.3, 0.9, 0.3)),
        normalize(params.lights[0].posType.xyz),
        numLights > 0u && params.lights[0].posType.w >= 0.5
      );
      bounceSample = evalPhysicalSky(bDir, sunDir, params.skyColor.xyz, params.tuning.z);
    }
    bounceSum = bounceSum + bounceSample;
    let bW = max(luma(bounceSample), 0.0) * (invRays * multiBounceGain);
    if (bW > 0.0) {
      dirAccum = dirAccum + bDir * bW;
      energyAccum = energyAccum + bW;
    }
  }
  let bounceIrrad = bounceSum * invRays;

  let diffAlbedo = mix(albedo,vec3f(1.),.04*smoothstep(.38,.75,g.normalRgh.w)) * (1.0 - met);
  let targetOut = directIrrad * (diffAlbedo * INV_PI) + bounceIrrad * (diffAlbedo * multiBounceGain) + emissive;
  let clampedTarget = min(targetOut, vec3<f32>(60.0));

  // Rock-solid temporal stability:
  //   - static (0): alpha = 0.045 (zero boil!)
  //   - smooth glide (2): alpha = 0.14 (tracks continuous light/scroll arcs smoothly with ZERO 8-ray surfel boil!)
  //   - discrete step (1): alpha = 0.55 (instant step-response snap!)
  let lightMode = params.counts2.y;
  let dynAlpha = select(select(0.045, 0.14, lightMode == 2u), 0.55, lightMode == 1u);
  // The first two updates initialize the cache. Average the following
  // samples until the normal exponential weight is large enough.
  let startupAlpha = 1.0 / max(f32(params.counts.w), 1.0);
  // After the first few bounces propagate, average the remaining static
  // updates so a single bright window sample cannot dominate the saved field.
  let staticWeight = 1.0 / max(f32(params.tlasCfg.w) - 8.0, 1.0);
  let alpha = select(min(max(dynAlpha, startupAlpha), staticWeight), 1.0, reset);

  // V9 Directional L1 Spherical-Harmonic (SH) dominant incoming light direction in bitangSv
  let curLen = length(dirAccum);
  let curDomDir = select(normal, dirAccum / max(curLen, 1e-5), curLen > 1e-5);
  let curDirWeight = clamp(curLen / max(energyAccum, 1e-4), 0.0, 1.0);

  var outG = g;
  // Keep indirect lighting independent of the proxy's albedo and direct
  // exposure. Its tangent is unused by the hybrid tracer. Initialize on reset.
  let indirect = bounceIrrad * multiBounceGain;
  let filtered = select(mix(g.indirectSu.xyz, indirect, alpha), indirect, reset);
  outG.indirectSu = vec4<f32>(filtered, g.indirectSu.w);
  // The hybrid proxy's unused child count is an exact 24-bit integer in f32.
  // Low, middle, high bytes = lit, reliable this update, reliable and unchanged
  // for two updates. Clear all history on edits and when reuse is disabled.
  var history = 0u;
  if (params.tlasCfg.z != 0u && params.tlasCfg.y == 0u && lightMode == 0u && !reset) {
    let previous = u32(g.radCount.w);
    let stable = reliableMask & (previous >> 8u) & ~(litMask ^ previous);
    history = litMask | (reliableMask << 8u) | (stable << 16u);
  }
  outG.radCount = vec4<f32>(mix(prevRad, clampedTarget, alpha), f32(history));
  if (linked) {
    // Keep only the direct source between edits. Feedback from the old light
    // would otherwise be added again every time the graph is evaluated.
    let previousSource = max(vec3f(0.0), prevRad - diffAlbedo * g.indirectSu.xyz);
    let sourceAlpha = select(alpha, 1.0, lightMode != 0u || params.tlasCfg.y != 0u || reset);
    outG.indirectSu = vec4f(0.0);
    outG.radCount = vec4f(mix(previousSource, clampedTarget, sourceAlpha), f32(history));
    if((flags&0x2000000u)!=0u){
      let seed=max(vec3f(0.),min(g.indirectSu.xyz,(vec3f(60.)-outG.radCount.xyz)/max(diffAlbedo,vec3f(1e-6))));
      outG.indirectSu=vec4f(seed,0.);
      outG.radCount=vec4f(outG.radCount.xyz+diffAlbedo*seed,f32(history));
    }
  }
  if (reset) {
    outG.bitangSv = vec4<f32>(curDomDir, curDirWeight);
  } else {
    let prevDir = g.bitangSv.xyz * clamp(g.bitangSv.w, 0.0, 1.0);
    let blendedVec = mix(prevDir, curDomDir * curDirWeight, alpha);
    let bLen = length(blendedVec);
    outG.bitangSv = vec4<f32>(
      select(normal, blendedVec / max(bLen, 1e-5), bLen > 1e-5),
      clamp(bLen, 0.0, 1.0)
    );
  }
  gaussiansOut[idx] = outG;
}
