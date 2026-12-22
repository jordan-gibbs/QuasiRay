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
  lightMotion: vec4<u32>,
  visit: VisitSet, emitterBounds: vec4f,
  shadowBounds:array<vec4f,32>, // center + signed inner radius, inverse axes + outer radius squared
  transmissionSpheres:array<vec4f,16>,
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
@group(0) @binding(21) var geomNormTex: texture_2d<f32>;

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
var<private> exitId:u32;
// Scratch for one ray in this invocation. Zero asks for a fresh traversal.
// A hit retains the BVH's 24-bit triangle, 4-bit instance, a critical-angle
// contact flag and the original f32 t, u and v. Misses use the all-ones key.
var<private> opticalRecord:vec4u;
var<private> criticalCosine2:f32;
fn traceSurface(orig: vec3<f32>, dir: vec3<f32>, tMin: f32, tMaxIn: f32, visibilityOnly: bool) -> HitInfo {
  opticalRecord=vec4u(0u);
  return traceOpticalSurface(orig,dir,tMin,tMaxIn,visibilityOnly);
}
fn traceOpticalSurface(orig:vec3f, dir:vec3f, tMin:f32, tMaxIn:f32, visibilityOnly:bool)->HitInfo {
  // At an exit shared with an opaque surface, accepting the dielectric
  // first would offset the next ray underneath the receiver. Reserve a
  // small tie interval only at a back face. Keep the actual intersection
  // distance for shading, and never merge two transparent boundaries.
  const contactEps=.00002;
  var actual=tMaxIn;
  var opaque=false;
  var critical=false;
  var nearestSolid=tMaxIn;
  let invDirW = safeInvDir(dir);
  let numInst = min(max(params.counts2.w, 1u), 16u);
  // Use the lane-owned workgroup traversal stack.
  var bestT = tMaxIn;
  var bestTri = 0u;
  var bestInst = 0u;
  var bestU = 0.0;
  var bestV = 0.0;
  var didHit = false;

  let cached=opticalRecord;
  var contact=(cached.x&0x10000000u)!=0u;
  if(cached.x!=0u){
    didHit=cached.x!=0xffffffffu;
    bestTri=select(0u,cached.x&0xffffffu,didHit);
    bestInst=(cached.x>>24u)&15u;
    actual=bitcast<f32>(cached.y);
    bestU=bitcast<f32>(cached.z);
    bestV=bitcast<f32>(cached.w);
  }else{
    // Dynamic-first TLAS order: hero glass/metal in BLAS 1+ shrinks bestT immediately!
    var visits=0u;
    let startShell=qr_deferVisits && (params.counts2.z&1u)==0u && params.instances[0].aabbMaxActive.w>=.5;
    if(qr_instMask && !startShell){visits=instanceMask(orig,invDirW,dir,0.,tMin,tMaxIn,0u,numInst,false);}
    for (var ii = 0u; ii < numInst; ii = ii + 1u) {
      var instIdx = numInst - 1u - ii;
      if(startShell && ii==0u){
        instIdx=0u;
      }else if(qr_instMask){
        if(startShell && ii==1u){
          visits=instanceMask(orig,invDirW,dir,0.,tMin,bestT,1u,numInst,false);
        }
        if(visits==0u){break;}
        instIdx=select(firstLeadingBit(visits),0u,qr_frontRay && (params.counts2.z&1u)==0u && (visits&1u)!=0u);
        visits^=1u<<instIdx;
      }else if (params.instances[instIdx].aabbMaxActive.w < 0.5) { continue; }

      var rOrig = orig;
      var rDir = dir;
      var rInvDir = invDirW;
      if (instIdx > 0u) {
        if(!qr_instMask || (!startShell && bestT<tMaxIn)){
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
        if ((nodeMeta >> 24u) == 0u) {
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
            nodeMeta = traversalStack[traversalIndex(sp)];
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
            if (d3 < 1e29 && sp < 32) { traversalStack[traversalIndex(sp)] = m3; sp = sp + 1; }
            if (d2 < 1e29 && sp < 32) { traversalStack[traversalIndex(sp)] = m2; sp = sp + 1; }
            if (d1 < 1e29 && sp < 32) { traversalStack[traversalIndex(sp)] = m1; sp = sp + 1; }
            nodeMeta = m0;
          }
        }
        // Consume the selected leaf immediately, including after a stack pop.
        let triCount = nodeMeta >> 24u;
        if (triCount > 0u) {
          let firstTri = nodeMeta & 0x00ffffffu;
          // This shortcut is restricted to binary visibility. Closest-hit
          // glass paths still need the material, position and barycentrics.
          let a=triGeom[firstTri];
          let b=triGeom[firstTri+triCount-1u];
          let ha=intersectTriangle(rOrig,rDir,a,tMin,bestT,1e-9);
          let hb=intersectTriangle(rOrig,rDir,b,tMin,bestT,1e-9);
          if(visibilityOnly){
            if(ha.hit | hb.hit){
              var block:HitInfo;
              block.hit=true;
              return block;
            }
          }else{
            // Test each actual hit once and preserve leaf order. Only a
            // second hit still inside the updated contact interval can win.
            let validB=hb.hit && triCount>1u;
            if(ha.hit || validB){
              var second=!ha.hit;
              loop{
                let t=select(ha.t,hb.t,second);
                let tid=firstTri+u32(second);
                // The BVH stores the same transmission in both records.
                // Opaque candidates need no shading fetch for the tie test.
                let solid=select(a.e2.w,b.e2.w,second)<=.05;
                var leaving=false;
                var total=false;
                if(!solid){
                  let material=triShade[tid];
                  leaving=dot(material.normalRgh.xyz,rDir)>0.;
                  if(leaving && criticalCosine2>0. && (u32(abs(material.vNormPack.w))&255u)==exitId){
                    var n=material.normalRgh.xyz;
                    if(instIdx!=0u){
                      let im=params.instances[instIdx].invMatrix;
                      n=vec3f(dot(im[0].xyz,n),dot(im[1].xyz,n),dot(im[2].xyz,n));
                    }
                    let projected=dot(n,dir);
                    total=projected*projected<=criticalCosine2*dot(n,n);
                  }
                }
                if(solid){nearestSolid=min(nearestSolid,t);}
                let tie=abs(t-actual)<=contactEps;
                var take=t<actual;
                if(tie && didHit){
                  if(opaque && leaving){take=total;}
                  if(solid && !opaque && bestT>actual){take=!critical;}
                }
                if(take){
                  actual=t;
                  opaque=solid;
                  critical=total;
                  bestT=min(tMaxIn,t+select(0.,contactEps,leaving || (solid && criticalCosine2>0.)));
                  bestTri=tid;
                  bestInst=instIdx;
                  bestU=select(ha.u,hb.u,second);
                  bestV=select(ha.v,hb.v,second);
                  didHit=true;
                }
                if(second || !validB || hb.t>=bestT){break;}
                second=true;
              }
            }
          }
          if (sp == 0) { break; }
          sp = sp - 1;
          nodeMeta = traversalStack[traversalIndex(sp)];

        }
      }
    }

    contact=critical && abs(nearestSolid-actual)<=contactEps && nearestSolid<tMaxIn;
  }
  var info: HitInfo;
  info.hit = didHit;
  info.t = actual;
  info.triIdx = bestTri;
  opticalRecord=vec4u(select(0xffffffffu,0x80000000u|bestTri|(bestInst<<24u)|select(0u,0x10000000u,contact),didHit),
    bitcast<u32>(actual),bitcast<u32>(bestU),bitcast<u32>(bestV));
  if (didHit) {
    let tgBest = triGeom[bestTri];
    let ts = triShade[bestTri];
    info.pos = orig + dir * actual;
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
    if(contact){
      info.normal=info.geomNormal;
    }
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
    if(!visibilityOnly && info.materialId!=0u){
      let slot=hitMaterials[info.materialId].emission;
      if(slot.w>0.){
        let rect=params.atlasRects[u32(slot.w)-1u];
        let u=hitMaterials[info.materialId].glowU;
        let v=hitMaterials[info.materialId].glowV;
        let src=vec3f(info.uv,1.);
        let uv=vec2f(surfaceWrap(dot(src,u.xyz),u.w),surfaceWrap(dot(src,v.xyz),v.w));
        let pad=.5/vec2f(textureDimensions(albedoAtlasTex,0));
        let at=clamp(rect.xy+uv*rect.zw,rect.xy+pad,rect.xy+rect.zw-pad);
        info.emissive=slot.rgb*textureSampleLevel(albedoAtlasTex,atlasSampler,at,0.).rgb;
      }
    }
    info.transmission = ts.emissiveTrans.w;
    if(info.transmission>.05 && (u32(hitMaterials[info.materialId].tintFlags.w)&16u)!=0u){
      let v=hitMaterials[info.materialId].factors;
      var coverage=1.;
      if(info.atlasIdx>=0.){
        let tile=params.atlasRects[min(63u,u32(info.atlasIdx))];
        let xy=vec2f(surfaceWrap(info.uv.x,v.x),surfaceWrap(info.uv.y,select(v.y,-v.y,info.flipY>0.)));
        let halfPixel=.5/vec2f(textureDimensions(albedoAtlasTex,0));
        let coord=clamp(tile.xy+tile.zw*xy,tile.xy+halfPixel,tile.xy+tile.zw-halfPixel);
        coverage=textureSampleLevel(albedoAtlasTex,atlasSampler,coord,0.).a;
      }
      info.transmission=clamp(1.-v.z*coverage,0.,1.);
      // Nearly opaque ray hits retain the original color.
      if(info.transmission>.05){info.atlasIdx=-1.;}
    }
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
  focused:bool,
  dir: vec3<f32>,
  flux: vec3<f32>,
  maxT: f32,
};

fn glassLightAt(li: u32, p: vec3<f32>, u: vec2<f32>) -> GlassLightSample {
  let light = params.lights[li];
  if (light.posType.w >= 0.5) {
    let axis=select(light.posType.xyz,normalize(light.posType.xyz),qr_visibilityPass);
    return GlassLightSample((params.lightMotion.w&256u)!=0u,normalize(sampleShadowVector(axis, light.colorInt.w, u)), light.colorInt.rgb, 140.0);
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
  return GlassLightSample(((li==0u && (params.lightMotion.w&1024u)!=0u) || params.rects[li].v.w>0.) && (params.lightMotion.w&256u)!=0u,dir, flux, max(dist - 0.001, 0.0001));
}

// Straight connections to the sampled light. A transparent surface attenuates
// the connection and traversal continues, so a second opaque blocker still wins.
// Alpha marks whether the connection actually touched any transparent geometry.
fn binaryVisibility(orig: vec3<f32>, dir: vec3<f32>, tMin: f32, tMax: f32) -> f32 {
  if (!(dot(dir, dir) > 1e-12) || !(dot(orig, orig) >= 0.0) || !(tMax > tMin)) { return 1.0; }
  let invDirW = safeInvDir(dir);
  let numInst = min(max(params.counts2.w, 1u), 16u);

  // With opaque geometry, a shell hit can avoid testing movable bounds.
  var visits=0u;
  let startShell=qr_deferVisits && (params.counts2.z&1u)==0u && params.instances[0].aabbMaxActive.w>=.5;
  if(qr_instMask && !startShell){visits=instanceMask(orig,invDirW,dir,0.,tMin,tMax,0u,numInst,false);}
  for (var ii = 0u; ii < numInst; ii = ii + 1u) {
    var instIdx = numInst - 1u - ii;
    if(startShell && ii==0u){
      instIdx=0u;
    }else if(qr_instMask){
      if(startShell && ii==1u){
        visits=instanceMask(orig,invDirW,dir,0.,tMin,tMax,1u,numInst,false);
      }
      if(visits==0u){break;}
      instIdx=select(firstLeadingBit(visits),0u,qr_frontRay && (params.counts2.z&1u)==0u && (visits&1u)!=0u);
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
      let known=boundVisibility(instIdx,rOrig,rDir,tMin,tMax);
      if(known==1.){continue;}
      if(known==0.){return 0.;}
      rInvDir = safeInvDir(rDir);
    }

    let rNegOrigInv = -rOrig * rInvDir;
    var sp = 0;
    var nodeMeta = bitcast<u32>(params.instances[instIdx].aabbMinRoot.w);

    loop {
      if ((nodeMeta >> 24u) == 0u) {
        // V28 4-Wide SoA BVH4 0/1-Child Hit-Mask Fast Path (66-79% of node visits skip 5-swap sort & stack write!)
        let node=bvhNodes[nodeMeta];let childMeta=node.childMeta;
        let d4 = intersectBvh4(rNegOrigInv,rInvDir,tMin,tMax,node);
        let h0 = d4.x < 1e29;
        let h1 = d4.y < 1e29;
        let h2 = d4.z < 1e29;
        let h3 = d4.w < 1e29;
        let hitMask = select(0u, 1u, h0) | select(0u, 2u, h1) | select(0u, 4u, h2) | select(0u, 8u, h3);
        if (hitMask == 0u) {
          if (sp == 0) { break; }
          sp = sp - 1;
          nodeMeta = traversalStack[traversalIndex(sp)];
        } else {
          // A visibility ray can stop at any opaque hit. Visit the first
          // occupied child, push the others without sorting four distances.
          if (h3 && (hitMask & 7u) != 0u && sp < 32) { traversalStack[traversalIndex(sp)] = childMeta.w; sp++; }
          if (h2 && (hitMask & 3u) != 0u && sp < 32) { traversalStack[traversalIndex(sp)] = childMeta.z; sp++; }
          if (h1 && h0 && sp < 32) { traversalStack[traversalIndex(sp)] = childMeta.y; sp++; }
          nodeMeta = select(select(childMeta.w, childMeta.z, h2),
                            select(childMeta.y, childMeta.x, h0), h0 || h1);

        }
        // When this lane already selected a leaf, consume it immediately.
        // Every hit is equivalent on this segment.
        if (!qr_fused) { continue; }
      }
      let triCount = nodeMeta >> 24u;
      if (triCount > 0u) {
        let firstTri = nodeMeta & 0x00ffffffu;
        // Prefer the first hit in a pair, even for mixed glass/opaque
        // leaves. Repeat the last index at odd lengths to stay in bounds.
        let a=triGeom[firstTri];
        let b=triGeom[firstTri+triCount-1u];
        let ha=intersectTriangle(rOrig,rDir,a,tMin,tMax,1e-9).hit;
        let hb=intersectTriangle(rOrig,rDir,b,tMin,tMax,1e-9).hit;
        if(ha|hb){return 0.;}
        if (sp == 0) { break; }
        sp = sp - 1;
        nodeMeta = traversalStack[traversalIndex(sp)];
      }
    }
  }
  return 1.0;
}
fn unrelatedGlass(start:vec3f,d:vec3f,t:f32)->bool{
  let offset=params.emitterBounds.xyz-start;
  let z=clamp(dot(offset,d)/max(dot(d,d),1.e-9),0.,t);
  let v=offset-d*z;
  let radius=params.emitterBounds.w+.001+.00001*(length(start)+length(offset));
  return params.emitterBounds.w>0. && dot(v,v)>radius*radius;
}
fn glassVisibility(origin: vec3<f32>, light: GlassLightSample,n:vec3f,gn:vec3f) -> vec4<f32> {
  return segmentVisibility(origin,light,n,gn,true);
}
fn segmentVisibility(origin:vec3f,light:GlassLightSample,n:vec3f,gn:vec3f,allowBinary:bool)->vec4f {
  var pos = origin;
  var minimum=0.0001;
  if(qr_visibilityPass){
    // Match the terminator adjustment in traceSingleLightShadowSample.
    let lift=max(0.0,dot(n,light.dir)-dot(gn,light.dir));
    pos+=n*min(lift*0.005,0.003);
    minimum=0.0003+min(lift*0.004,0.003);
  }
  var remain = light.maxT;
  var vis = vec3<f32>(1.0);
  var crossed = 0.0;
  var deflected=light.dir;
  var media = airMedia();
  for (var step = 0u; step < 17u; step++) {
    if(allowBinary && step==0u && unrelatedGlass(pos,light.dir,remain)){
      let value=binaryVisibility(pos,light.dir,minimum,remain);
      return vec4f(vec3f(value),0.);
    }
    let h = traceClosestHit(pos, light.dir, minimum, remain);
    minimum=0.0001;
    if (!h.hit) { return vec4<f32>(vis, crossed); }
    if (h.transmission <= 0.05) { return vec4<f32>(0.0); }
    crossed = 1.0;
    let next = crossInterface(media, h);
    let eta = media.inner.w / select(next.inner.w, max(h.ior, 1.0), h.thinWall);

    // Keep the blocker query on the straight segment to the emitter.
    // Fresnel needs the actual angle inside each medium. Reusing the
    // exterior angle at the far side of a flat pane can spuriously
    // exceed the critical angle and black out its transmitted shadow.
    let incident=deflected;
    let buried=buriedExit(media,h);
    if(!h.thinWall && !buried){
      deflected=refract(incident,h.normal,eta);
      let turn=deflected-light.dir;
      if(dot(deflected,deflected)<.01 || (light.focused && next.inner.w==1. && dot(turn,turn)>1.e-8)){
        return vec4f(0.,0.,0.,1.);
      }
    }
    // Match the thickness along the geometric normal. Exact for parallel
    // panes, a local plane approximation for curved interfaces.
    let projected=abs(dot(h.geomNormal,light.dir));
    let distanceInMedium=h.t*(projected/max(.0001,abs(dot(h.geomNormal,incident))));
    vis *= exp(-media.inner.xyz * distanceInMedium);
    if (!buried) {
      let f = interfaceFresnel(abs(dot(h.normal,incident)), eta, h.thinWall);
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
      if (binaryVisibility(origin, light.dir, 0.0001, light.maxT) == 0.) { continue; }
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
      var first: HitInfo;
      let bounce = followSpecular(origin, .0001, outDir, cone, px, frame, 500u, path.remaining, true, &first);
      indirect = factor * glassEndpoint(bounce, sunDir);
    }
  }
  return path.weight * (h.emissive + directDiff * diff + directSpec + indirect);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,@builtin(local_invocation_index) local:u32) {
  traversalLane=local;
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
    let count = select(numLights, select(2u,3u,(params.lightMotion.x&256u)!=0u), numLights > 3u);
    let raw=textureLoad(geomNormTex,fullCoord,0).xyz;
    let gn=select(worldNorm,raw,dot(raw,raw)>0.1);
    let origin=select(worldPos+face*0.0004,shadowOrigin(worldPos,worldNorm,gn,params.cameraPos.xyz-worldPos),qr_visibilityPass);
    for (var li = 0u; li < count; li++) {
      if (probe[li] < 1.5) { continue; }
      let shadowTick=shadowFrame(frame);
      // Decode the same two ternary outcomes used by the primary pass.
      // A single sample retains the original direct result unless it
      // actually passed through glass. Both cases share one traversal.
      let paired=qr_visibilityPass && probe[li]>=4.;
      let panel=panelPair(li);
      var sample=vec2f(0.);
      var density=vec4f(0.);
      var pair=0u;
      if(paired){pair=u32(probe[li])-4u;}
      // A distributed single ray also uses the disk map. Continue the
      // exact primary connection if that ray encountered glass.
      if((paired && !panel) || spreadDiskPair(li)){
        sample=pairedDisk(px,shadowTick,li,qrScreenSeed);
      }else{
        sample=shadowSequence(px,shadowTick,li);
        if(panel){density=panelDensity(li,worldPos,worldNorm);}
      }
      var sum=vec3f(0.);
      var replace=paired;
      for(var k=0u;k<select(1u,2u,paired);k++){
        let outcome=select(pair/3u,pair%3u,k==1u);
        if(paired && outcome!=2u){sum+=vec3f(f32(outcome));continue;}
        var uv=select(sample,fract(sample+vec2f(0.,.5*f32(k))),paired);
        if(panel){uv=panelPoint(density,sample,k==1u);}
        let vis=glassVisibility(origin,glassLightAt(li,worldPos,uv),worldNorm,gn);
        sum+=vis.rgb;
        replace=replace || vis.a>.5;
      }
      if(replace){
        let vis=sum*select(1.,.5,paired);
        if(numLights==1u){curDirect=vec4f(vis,curDirect.a);}
        else{curDirect[li]=dot(vis,vec3f(.2126,.7152,.0722));}
      }
    }
  }

  if (matExtra.r > 0.05) {
    // A minimum-size dispatch may pad the grid at a clamped corner.
    if(all(gid.xy*scaleDiv<params.dims.zw) && shareOptical(wn,wp,am)){
      textureStore(rawDirectOut,outCoord,curDirect);
      textureStore(rawSpecOut,outCoord,curSpec);
      return;
    }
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
    // With a pinhole camera split Fresnel energy on the first frame. The
    // wavelet passes combine neighboring GGX sites on the same surface.
    // Keep the sampled paths for lens jitter and the coated-lens endpoint.
    let coated = (u32(hitMaterials[u32(clamp(id, 0.0, 255.0))].tintFlags.w) & 8u) != 0u;
    let lens = (params.lightMotion.w & 512u) != 0u && !thin && (rawRoughness <= .045 || (!coated && id > 0.));
    let roughBeam = lens && rawRoughness > .045;
    let optical = thin || lens || coated;
    let front = scatterGlass(incident, normal, surface, 1.0 / ior, select(rawRoughness,0.,thin), false,
                             select(pixelR2Sample(px, frame, 37u), glassSite(px, rawRoughness, false, 0u), roughBeam));
    let detailed = (params.counts2.z & 16u) != 0u || optical;
    let transWeight = (1.0 - front.F) * front.transmitG * glassTint(am.rgb, thin);
    var radiance = vec3<f32>(0.0);
    var ghost: InternalReflection;
    // Keep a single copy of the expensive traversal in the GPU program.
    // Reflection, transmission and one sampled internal reflection take turns.
    // A reflected direction rotates twice as fast as a microfacet.
    // For transmission use the small-angle Snell slope for two independent
    // interfaces. Ramp the ring energy in at small angular footprints.
    let alphaSheet=select(0.,rawRoughness*rawRoughness,thin);
    let widthT=2.0*alphaSheet*(1.-1./ior);
    let widthR=2.*alphaSheet;
    let ringT=.68*smoothstep(.0018,.009,widthT);
    let ringR=0.;
    let nr=select(1u,3u,ringR>0.);
    var nt=select(1u,3u,ringT>0.);
    for(var j=0u;j<nr+nt+1u;j++){
      let branch=select(select(0u,1u,j>=nr),2u,j==nr+nt);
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
      if(thin && branch<2u){
        let through=branch==1u;
        let site=select(j,j-nr,through);
        let ring=select(ringR,ringT,through);
        if(through && nt>1u){
          let basis=buildTBN(surface);
          let axis=array<vec2f,3>(vec2f(1.,0.),vec2f(-.5,.8660254),vec2f(-.5,-.8660254))[site];
          dir=normalize(dir+(basis[0]*axis.x+basis[1]*axis.y)*(widthT*sqrt(ringT)));
          weight*=1./3.;
        }
      }
      if (max(weight.x, max(weight.y, weight.z)) < 0.0001) { continue; }
      var first: HitInfo;
      var sampling: LayerSampling;
      sampling.splitReflection = j == nr && detailed;
      sampling.optical = optical;
      sampling.roughBeam = roughBeam;
      sampling.sheetSite = select(-1, 3, thin);
      if (thin && branch == 1u && nt == 3u) { sampling.sheetSite = i32(j - nr); }
      // If a smooth sheet reveals a rough pane, this path already used
      // site zero. Split its energy with the two remaining directions.
      sampling.detectSheet = thin && j == nr && nt == 1u;
      let path = walkGlassLayers(start, .0001, dir, media, rawRoughness, px, frame, (branch + 1u) * 100u,
                                 limit, sampling, &first, &ghost);
      if (sampling.detectSheet && roughSheet(first)) {
        nt = 3u;
        weight *= 1. / 3.;
      }
      // The reflection direction turns twice as fast as the microfacet.
      // For transmission combine the Snell slopes of two rough interfaces.
      let slope = select(2., 1.414214 * (ior - 1.), branch == 1u);
      // Approximate the unsampled part within one quadrature site.
      // Using the full lobe here would broaden glints twice.
      let width = select(0., rawRoughness * rawRoughness * slope * .32, roughBeam);
      let emitter = glassEmitter(path, width);
      if (emitter.a > 0.) {
        radiance += weight * path.weight * emitter.rgb;
        if (emitter.a >= 1.) { continue; }
        weight *= 1. - emitter.a;
      }
      if (lens || thin) {
        radiance += weight * lensRadiance(path,sunDir,branch,weight,false);
      } else if (optical) {
        radiance += weight * glassEndpoint(path, sunDir);
      } else {
        radiance += weight * shadeThroughGlass(path, sunDir, px, frame);
      }
    }
    // The opaque pass supplies direct visibility at this very interface.
    // Clamp only the final weighted energy to the representable FP16 range.
    textureStore(rawDirectOut, outCoord, curDirect);
    let finalColor = clamp(radiance * params.tuning.y, vec3<f32>(0.0), vec3<f32>(65504.0));
    // Specular alpha reserves |a| <= .001 for glass. Other hits start
    // at .02. Encode material IDs 1..255 exactly in normal fp16 values
    // between 2^-11 and 2^-10. Zero keeps the sampled glass history.
    let glassKey = select(0., (256. + id) / 524288., roughBeam);
    textureStore(rawSpecOut, outCoord, vec4<f32>(finalColor, glassKey));
    return;
  }

  textureStore(rawDirectOut, outCoord, curDirect);
  textureStore(rawSpecOut, outCoord, curSpec);
}


// Resolve the receiving surface with the current direct shadows. Estimate
// diffuse bounce with a small fixed quadrature rather than one stochastic
// continuation or a potentially missing surfel at the optical endpoint.

// Lookup only when the mobile table is present. The tail can include
// another optical field in front of the per-instance grid.
fn opticalCell(h:HitInfo)->vec4u{
  let slot=h.instanceId;
  let count=params.counts2.w;
  if(!qr_prismWeave || !qr_mobileField || (params.counts2.z&0x4000u)==0u){return vec4u(0xffffffffu);}
  return mobileCellAt(h.pos,slot,count).ids;
}
fn opticalWeight(g:Gaussian,p:vec3f,n:vec3f)->f32{
  let delta=g.posArea.xyz-p;
  let d2=dot(delta,delta);
  let area=max(g.posArea.w,1.e-7);
  let cosine=dot(n,g.normalRgh.xyz);
  if(d2>=4.*area || cosine<=.8){return 0.;}
  let a=dot(delta,n);
  let b=dot(delta,g.normalRgh.xyz);
  let depth=max(abs(a),abs(b));
  let eps=min(.002,.01*sqrt(area));
  if(a*b>0.&&min(abs(a),abs(b))>eps){return 0.;}
  if(depth>eps+sqrt(max(0.,.65*(1.-cosine)*d2))){return 0.;}
  // Compact quadratic support over the same area used by mobileWeight.
  // No inverse-distance spike as the moving image crosses a sample.
  let v=1.-.25*d2/area;
  return v*v*cosine*cosine;
}
// A chord of a convex or concave surface has opposite signed projections
// on the two normals. Reject parallel layers, excessive depth, creases,
// and samples past the original two-radius cutoff. The envelope is
// |delta| * sin(angle). The interpolated normal only controls the weight.
fn curveSupport(g:Gaussian,h:HitInfo)->f32{
  let n=h.geomNormal;
  let m=g.normalRgh.xyz;
  let cosine=dot(m,n);
  let delta=g.posArea.xyz-h.pos;
  let d2=dot(delta,delta);
  let area=max(g.posArea.w,1.e-7);
  if(cosine<=.18 || d2>=4.*area){return 0.;}
  let a=dot(delta,n);
  let b=dot(delta,m);
  let eps=min(.002,.01*sqrt(area));
  if(a*b>0.&&min(abs(a),abs(b))>eps){return 0.;}
  let bound=max(abs(a),abs(b));
  let oblique=eps+sqrt(max(0.,1.-cosine*cosine)*d2);
  if(bound>oblique){return 0.;}
  let radial=1.-.25*d2/area;
  let alignment=dot(h.normal,m);
  return radial*radial*smoothstep(.32,.94,alignment);
}
fn lensBounce(h:HitInfo,full:bool)->vec4f{
  if(h.instanceId==0u || (params.counts2.z&0x4000u)==0u){
    return secondaryBounce(h.pos,h.normal,full);
  }
  // Rigid bodies are sampled in their own frame. Do not let a moving
  // receiver pick up the floor surfel it happens to be passing near.
  let ids=mobileCandidates(h.triIdx,h.pos,h.instanceId,params.counts2.w);
  let cells=opticalCell(h);
  var support=vec4f(0.);
  var sum=vec4f(0.);
  for(var i=0u;i<12u;i++){
    var id=0xffffffffu;
    if(i<4u){
      id=ids[i];
      if(id==0xffffffffu){continue;}
    }else{
      id=(cells[(i-4u)>>1u]>>((i&1u)*16u))&65535u;
      if(id==65535u){break;}
      if(any(ids==vec4u(id))){continue;}
    }
    if(id>=arrayLength(&gaussians)){continue;}
    let g=gaussians[id];
    if(g.emissiveId.w<0.){continue;}let w=opticalWeight(g,h.pos,h.geomNormal);
    if(!full){
      let loose=curveSupport(g,h);
      support+=loose*vec4f(g.indirectSu.xyz,1.);
    }
    if(w<=0.){continue;}
    var sample=g.indirectSu.xyz;
    if(full){
      let albedo=g.albedoMet.xyz*(1.-g.albedoMet.w);
      if(max(max(albedo.r,albedo.g),albedo.b)<.06){continue;}
      sample=clamp((g.radCount.xyz-g.emissiveId.xyz)/max(albedo,vec3f(.035)),vec3f(0.),vec3f(36.));
    }
    sum+=w*vec4f(sample,1.);
  }
  // Only residual uncertainty is left for the four secondary rays.
  // In areas with both estimates retain 40% of the narrow kernel.
  let exact=smoothstep(.015,.25,sum.w);
  let value=sum.rgb/max(sum.w,1.e-6);
  let soft=smoothstep(.001,.20,support.w);
  let contribution=(1.-.4*exact)*soft;
  let totalCoverage=exact+(1.-exact)*soft;
  return vec4f(mix(value,support.rgb/max(support.w,1.e-6),contribution/max(totalCoverage,1.e-6)),totalCoverage);
}
fn secondaryBounce(point:vec3f,n:vec3f,full:bool)->vec4f{
  let cell=max(params.cameraPos.w,1.e-4);
  let b=normalBucket6(n);
  let u=select(vec3i(1,0,0),vec3i(0,1,0),b<2u);
  let v=select(vec3i(0,0,1),vec3i(0,1,0),b>=4u);
  let center=vec3i(floor(point/cell-.5));
  var occupied=0.;
  var sum=vec4f(0.);
  for(var z=0;z<2;z++){for(var m=0;m<4;m++){
      let key=hashCell4(center+vec3i(m&1,m>>1,z),b,params.counts.y);
      let span=hashMeta[key];
      for(var i=0u;i<min(span.y,24u);i++){
        let g=gaussians[hashIndices[span.x+i]];if(g.emissiveId.w==-1.){continue;}
        let a=dot(n,g.normalRgh.xyz);
        if(a<.83){continue;}
        let d=(g.posArea.xyz-point)/cell;
        let dz=dot(n,d);
        let distance2=dot(d,d);
        if(abs(dz)>.14||distance2>2.5){continue;}
        let w=exp2(-2.75*distance2-170.*dz*dz)*smoothstep(.83,.99,a)*mix(.30,1.,smoothstep(0.,.48,g.emissiveId.w));
        if(g.emissiveId.w<0.){
          let r=clamp(1.-distance2*cell*cell/max(4.*g.posArea.w,1.e-7),0.,1.);
          if(!full){occupied+=w*r*r;}
          continue;
        }
        var sample=g.indirectSu.xyz;
        if(full){
          let albedo=g.albedoMet.xyz*(1.-g.albedoMet.w);
          if(max(max(albedo.r,albedo.g),albedo.b)<.06){continue;}
          sample=clamp((g.radCount.xyz-g.emissiveId.xyz)/max(albedo,vec3f(.035)),vec3f(0.),vec3f(36.));
        }
        sum+=w*vec4f(sample,1.);
      }
    }
  }
  // Bound the diffuse contact term to a quarter of the estimate.
  let amount=.25*occupied/max(sum.w+occupied,1.e-6);
  return vec4f(sum.rgb*((1.-amount)/max(sum.w,1.e-6)),smoothstep(.025,.32,sum.w));
}

// All unresolved secondary connections use the same binary occlusion
// test. Finite local lights can refine it with two staggered hexagons.
// Together with the centre they have mean squared radius 1/2, matching
// a uniform disk. Fixed sites avoid a new noise sequence in glass.
fn lensVisibility(p:vec3f,light:GlassLightSample,radius:f32,sphere:bool,peak:f32)->f32{
  // peak bounds how much this connection can contribute before tone
  // mapping. Fade from the centre ray to avoid popping on small edits.
  let strength=smoothstep(1./128.,3./128.,peak);
  let dist=light.maxT+.001;
  // Rotate the horizontal plane onto the emitter axis without switching
  // tangent axes as a moving light approaches vertical.
  let d=light.dir;
  let a=select((1.-d.y)/max(1.e-18,dot(d.xz,d.xz)),1./max(1.,1.+d.y),d.y>=0.);
  let u=vec3f(1.-d.x*d.x*a,-d.x,-d.x*d.z*a);
  let v=cross(d,u);
  let sites=array<vec2f,13>(
    vec2f(0.),
    vec2f(.75,.4330127),vec2f(0.,.8660254),vec2f(-.75,.4330127),
    vec2f(-.75,-.4330127),vec2f(0.,-.8660254),vec2f(.75,-.4330127),
    vec2f(.5773503,0.),vec2f(.2886751,.5),vec2f(-.2886751,.5),
    vec2f(-.5773503,0.),vec2f(-.2886751,-.5),vec2f(.2886751,-.5)
  );
  let scale=select(radius/dist,min(1.,radius/dist),sphere);
  // Every unresolved connection needs one centre ray, even when its
  // contribution is too dim to justify the outer two rings. Preserve
  // the endpoint arithmetic of both estimators at the sphere boundary.
  var centre=0.;
  var visible=0.;
  for(var i=0u;i<13u;i++){
    var direction=d;
    var end=light.maxT-select(0.,radius,sphere);
    if(i>0u){
      let xy=sites[i];
      let q=xy*scale;
      // A sphere subtends a disk in sine space. Stop at the near surface.
      let axial=select(1.,sqrt(max(0.,1.-dot(q,q))),sphere);
      direction=d*axial+q.x*u+q.y*v;
      end=dist*axial-select(0.,radius*sqrt(1.-dot(xy,xy)),sphere)-.001;
    }else if(strength>0.){
      end=dist-select(0.,radius,sphere)-.001;
    }
    visible+=binaryVisibility(p,direction,.0001,end);
    if(i==0u){
      if(strength==0.){return visible;}
      centre=visible;
    }
    // Refine only a partially occluded disk.
    if(i==6u && (visible==0. || visible==7.)){return centre;}
  }
  return mix(centre,visible/13.,strength);
}

// Both ray grids shade the same optical endpoints. Only the native grid
// owns reusable per-pixel sun visibility. Local emitters always use their
// current position and power, even when the underlying glass path is reused.
var<private> opticalSun:vec4u;
fn lensRadiance(path:GlassPath,sun:vec3f,branch:u32,throughput:vec3f,nativeGrid:bool)->vec3f{
  let h=path.surface;
  if(!h.hit){return glassEndpoint(path,sun);}
  let p=h.pos+h.geomNormal*.0002;
  let n=h.normal;
  let r=clamp(h.roughness,.04,1.);
  let v=-path.dir;
  let color=sampleHitAlbedo(h);
  let f0=mix(surfaceDielectricF0(h),color,h.metalness);
  let diffuse=(1.-envBRDFApprox(f0,r,max(.001,dot(n,v))))*color*(1.-h.metalness);
  if(branch==2u && r>.24 && h.metalness<.06){
    let total=lensBounce(h,true);
    if(total.w>.95){
      return path.weight*(h.emissive+total.rgb*(diffuse+envBRDFApprox(f0,r,max(.001,dot(n,v)))));
    }
  }
  var outgoing=h.emissive;
  for(var i=0u;i<min(params.counts.x,8u);i++){
    let area=params.lights[i].posType.w< -0.5;
    let light=glassLightAt(i,h.pos,select(vec2f(0.),vec2f(.5),area));
    let nl=dot(n,light.dir);
    if(nl<=0. || dot(h.geomNormal,light.dir)<=0.){continue;}
    let lamp=params.lights[i];
    let energy=light.flux*nl*(diffuse*INV_PI+evalDirectGGX(n,v,light.dir,f0,r));
    let radius=lamp.colorInt.w;
    let sunRay=nativeGrid && lamp.posType.w>=.5;
    var visibility=-1.;
    if(sunRay && i==0u && opticalSun[branch]!=0xffffffffu){
      visibility=bitcast<f32>(opticalSun[branch]);
    }else{
      if(sunRay && radius>0. && radius<.3 && nl>radius+.002 &&
          dot(h.geomNormal,light.dir)>radius+.002 && params.aperturePadding[0].w<.5){
        visibility=diskVisibility(p,light.dir,radius,.0001,light.maxT,true,i==0u);
      }
      let local=lamp.posType.w==0. && radius>0.;
      let sphere=local && params.rects[i].v.w>0.;
      if(visibility<0.){
        let available=throughput*path.weight*energy;
        let peak=max(max(available.x,available.y),available.z);
        visibility=lensVisibility(p,light,radius,sphere,select(0.,peak,local));
      }
      if(sunRay && i==0u){opticalSun[branch]=bitcast<u32>(visibility);}
    }
    if(visibility>0.){outgoing+=visibility*energy;}
  }
  let bounce=lensBounce(h,false);
  var indirect=vec3f(0.);
  if(bounce.w<.999){
  for(var j=0u;j<4u;j++){
    let u=vec2f((f32(j)+.5)*.25,fract(.137+.381966*f32(j)));
    let dir=sampleCosineHemisphere(u,n);
    let other=traceClosestHit(p,dir,.0001,120.);
    if(!other.hit){
      indirect+=evalEnvRadiance(dir,sun);
    }else{
      let cached=queryGaussianCacheIrrad(other.pos,other.normal);
      indirect+=other.emissive+sampleHitAlbedo(other)*cached.rgb*(1.-other.metalness);
    }
  }
  }

    let gloss=envBRDFApprox(f0,r,max(.001,dot(n,v)))*evalMultiScatterGGX(f0,r,max(.001,dot(n,v)));
    return path.weight*(outgoing+(diffuse+gloss)*mix(indirect*.25,bounce.rgb,bounce.w));
}

fn glassEmitter(path:GlassPath, width:f32)->vec4f{
  let bound = select(120.,path.surface.t,path.surface.hit);
  var nearest = bound;
  var value = vec4f(0.);
  for(var i=0u;i<params.counts.x;i++){
    if(params.rects[i].v.w<=0.){continue;}
    let l=params.lights[i];
    let to=l.posType.xyz-path.segment;
    let axial=dot(path.dir,to);
    let d=to-path.dir*axial;
    let r=l.colorInt.w;
    let h2=r*r-dot(d,d);
    let flux = l.colorInt.rgb/max(.00001,PI*r*r);
    if(width == 0.){
      if(h2<=0.){continue;}
      let t=axial-sqrt(h2);
      if(t<=0. || t>=nearest){continue;}
      value=vec4f(flux,1.);
      nearest=t;
      continue;
    }
    if(axial<=0. || axial-r>=bound || dot(to,to)<=r*r || r<=0.){continue;}
    // Integral of the normalized, circular GGX slope density over the
    // projected emitter disk. Clip the disk to the first opaque hit.
    let depth = max(0.,axial-bound);
    let radius2 = max(0.,r*r-depth*depth);
    let a2 = (width*axial)*(width*axial);
    let x = radius2-dot(d,d)-a2;
    let area = saturate(.5+.5*x*inverseSqrt(max(1.e-30,x*x+4.*radius2*a2)));
    let source = vec4f(flux,1.)*area;
    if(axial<nearest){
      value=source+(1.-area)*value;
      nearest=axial;
    }else{
      value+=(1.-value.w)*source;
    }
  }
  return value;
}

// Slots 0..2 share a texture with AO. Slots 3..5 have independent
// half-floats. The last two visibilities share ten bits of a half.
fn unpackFinite(a:vec4f,b:vec4f,base:u32)->vec4f{
  if(base==0u){return vec4f(a.xyz,b.x);}
  let v=u32(b.w);
  return vec4f(b.yz,vec2f(vec2u(v&31u,(v>>5u)&31u))*(1./31.));
}
fn storeFinite(a:ptr<function,vec4f>,b:ptr<function,vec4f>,base:u32,v:vec4f){
  if(base==0u){
    *a=vec4f(v.xyz,(*a).w);
    (*b).x=v.w;
  }else{
    var packed=(*b).w;
    if(params.counts.x>6u){
      let pair=vec2u(round(saturate(v.zw)*31.));
      packed=f32(pair.x+32u*pair.y);
    }
    *b=vec4f((*b).x,v.xy,packed);
  }
}
fn finiteMask(base:u32)->vec4<bool>{
  var activeLanes=vec4<bool>(false);
  for(var i=0u;i<min(4u,params.counts.x-base);i++){
    let l=params.lights[base+i];
    activeLanes[i]=l.posType.w==0. && l.colorInt.w>0. && any(l.colorInt.xyz>vec3f(0.));
  }
  return activeLanes;
}
// Test each glass root against the entire cone of finite-light connections.
// A single enclosing sphere would put unrelated opaque receivers on the
// sampled path when a distant object moved. The largest weight covers
// overlapping objects without depending on the order of the rigid roots.
// Classification stops at the first intersection with the outer band.
// Compute the exact weight only for jobs that actually sample glass.
fn transmissionWeight(o:vec3f,axis:vec3f,radius:f32,classify:bool)->f32{
  let distance2=max(1.e-8,dot(axis,axis));
  let reach=1./sqrt(distance2);
  let band=max(.02,.18*radius);
  var weight=0.;
  for(var j=0u;j<16u;j++){
    let sphere=params.transmissionSpheres[j];
    if(sphere.w<=0.){break;}
    let arm=sphere.xyz-o;
    let fraction=clamp(dot(arm,axis)/distance2,0.,1.);
    let delta=arm-axis*fraction;
    let extent=sphere.w+radius*min(1.,fraction+(sphere.w+radius)*reach)+.012;
    if(dot(delta,delta)>(extent+band)*(extent+band)){continue;}
    if(classify || dot(delta,delta)<=extent*extent){return 1.;}
    weight=max(weight,1.-smoothstep(extent,extent+band,length(delta)));
  }
  return weight;
}
fn finiteAt(q:vec2i,base:u32)->vec4f{
  return unpackFinite(textureLoad(rawDirectIn,q,0),textureLoad(rawSpecIn,q,0),base);
}
// Three paired diameters stratify the emitter disk. A seven-cell cycle
// rotates the frame and changes radius without a time-dependent seed.
fn sampleDiskJob(p:vec3f,o:vec3f,n:vec3f,gn:vec3f,k:u32,id:vec2u,piece:u32)->f32{
  let i=piece;
  let phase=(f32((3u*id.x+6u*id.y)%7u)+.5)/7.;
  let step=(f32((3u*(id.x+id.y))%7u)+.5)/21.;
  let radial=fract(phase+f32(i)/3.);
  let theta=(step+f32(i)/3.)*.5;
  let a=glassLightAt(k,p,vec2f(radial,theta));
  let b=glassLightAt(k,p,vec2f(radial,theta+.5));
  // Form the two directions above before sharing the traversal. Computing
  // theta + .5 * side in the loop can change a shadow-edge hit by rounding.
  var sum=vec3f(0.);
  for(var side=0u;side<2u;side++){
    var light=a;
    if(side==1u){light=b;}
    sum+=segmentVisibility(o,light,n,gn,false).xyz;
  }
  return dot(sum,vec3f(.2126,.7152,.0722));
}

// Pass 3 has consumed the previous ReSTIR reservoir. Its 12 words per
// cell can hold both counters, up to 8 jobs and 3 lookup words per cell
// even at the minimum 2 x 2 grid. A receiver/light pair is enqueued at
// most once. The two lists grow from opposite ends of the same range.
// Each job turns into its own f32 result before the final gather.
struct DiskQueue {
  samples:atomic<u32>,
  disks:atomic<u32>,
  data:array<u32>,
};
@group(0) @binding(26) var<storage,read_write> jobs:DiskQueue;

@compute @workgroup_size(8,8)
fn finiteGuide(@builtin(global_invocation_id) id:vec3u){
  if(any(id.xy>=params.dims.xy)){return;}
  let count=min(8u,params.counts.x);
  let size=params.dims.x*params.dims.y*count;
  let at=id.x+id.y*params.dims.x;
  let head=size+3u*at;
  jobs.data[head]=0u;
  let p=vec2i(min(id.xy*params.counts.w,params.dims.zw-1u));
  let wp=textureLoad(worldPosTex,p,0);
  let n=textureLoad(worldNormTex,p,0).xyz;
  let gn=textureLoad(geomNormTex,p,0).xyz;
  if(wp.w<=.5 || abs(textureLoad(matExtraTex,p,0).x)>=.05 || dot(n,n)<=.1 || dot(gn,gn)<=.1){return;}
  let q=vec2i(id.xy);
  let edge=vec2i(params.dims.xy)-1;
  let norm=normalize(n);
  let o=shadowOrigin(wp.xyz,norm,gn,params.cameraPos.xyz-wp.xyz);
  var samples=0u;
  var disks=0u;
  for(var base=0u;base<count;base+=4u){
    let v=finiteAt(q,base);
    var lo=v;
    var hi=v;
    for(var j=0;j<8;j++){
      let delta=select(vec2i(2*(j&1)-1,2*((j>>1)&1)-1),vec2i(1-(j&1),j&1)*(1-(j&2)),j>=4);
      let neighbor=finiteAt(clamp(q+delta,vec2i(0),edge),base);
      hi=max(hi,neighbor);
      lo=min(lo,neighbor);
    }
    let refine=finiteMask(base) & (hi>vec4f(.002)) & (lo<vec4f(.998));
    for(var k=0u;k<4u;k++){
      if(!refine[k]){continue;}
      let l=params.lights[k+base];
      let to=l.posType.xyz-wp.xyz;
      let d2=max(.08,dot(to,to));
      let inc=dot(norm,to)*inverseSqrt(d2);
      if(inc<=0. || inc*max(l.colorInt.x,max(l.colorInt.y,l.colorInt.z))<.018*d2){continue;}
      let glass=transmissionWeight(o,l.posType.xyz-o,l.colorInt.w,true)>0.;
      let bit=1u<<(base+k);
      // Disk projection only covers a complete source above the horizon.
      if(!glass){
        let slope=l.colorInt.w/max(.00001,length(to));
        if(slope<.3 && inc>slope+.002 && dot(norm,gn)>.999){
          disks|=bit;
        }
      }else{
        samples|=bit;
      }
    }
  }
  let mask=samples|(disks<<8u);
  if(mask==0u){return;}
  jobs.data[head]=mask;
  if(samples!=0u){
    var slot=atomicAdd(&jobs.samples,countOneBits(samples));
    jobs.data[head+1u]=slot;
    while(samples!=0u){
      jobs.data[slot]=8u*at+firstTrailingBit(samples);
      samples&=samples-1u;
      slot++;
    }
  }
  if(disks!=0u){
    var slot=size-1u-atomicAdd(&jobs.disks,countOneBits(disks));
    jobs.data[head+2u]=slot;
    while(disks!=0u){
      jobs.data[slot]=8u*at+firstTrailingBit(disks);
      disks&=disks-1u;
      slot--;
    }
  }
}

struct DiskReceiver {
  pos:vec2u,
  point:vec3f,
  n:vec3f,
  gn:vec3f,
  origin:vec3f,
}
fn diskReceiver(index:u32)->DiskReceiver{
  let cell=index>>3u;
  let pos=vec2u(cell%params.dims.x,cell/params.dims.x);
  let px=vec2i(min(pos*params.counts.w,params.dims.zw-1u));
  let point=textureLoad(worldPosTex,px,0).xyz;
  let norm=normalize(textureLoad(worldNormTex,px,0).xyz);
  let gn=textureLoad(geomNormTex,px,0).xyz;
  let o=shadowOrigin(point,norm,gn,params.cameraPos.xyz-point);
  return DiskReceiver(pos,point,norm,gn,o);
}

@compute @workgroup_size(64)
fn finiteProject(@builtin(global_invocation_id) id:vec3u,@builtin(num_workgroups) groups:vec3u,
                 @builtin(local_invocation_index) lane:u32){
  traversalLane=lane;
  let size=params.dims.x*params.dims.y*min(8u,params.counts.x);
  let total=atomicLoad(&jobs.disks);
  for(var j=id.x;j<total;j+=groups.x*64u){
    let slot=size-1u-j;
    let index=jobs.data[slot];
    let r=diskReceiver(index);
    let l=params.lights[index&7u];
    let to=l.posType.xyz-r.point;
    let axisDistance=length(to);
    let slope=l.colorInt.w/max(.00001,axisDistance);
    let direction=to/axisDistance;
    let lift=dot(r.n-r.gn,direction);
    let origin=r.origin+r.n*clamp(lift*.005,0.,.003);
    let tMin=.0003+clamp(lift*.004,0.,.003);
    let estimate=diskVisibility(origin,direction,slope,tMin,axisDistance-.001,false,false);
    jobs.data[slot]=bitcast<u32>(estimate);
  }
}

// Each group processes 21 receivers in parallel. Lanes i, i+21 and i+42
// evaluate their three paired diameters, then lane i sums in fixed order.
// The queue order has no effect on the sample positions or reduction.
var<workgroup> diskPairs:array<f32,63>;
var<workgroup> jobCount:u32;
@compute @workgroup_size(64)
fn finiteSample(@builtin(workgroup_id) wg:vec3u,@builtin(num_workgroups) groups:vec3u,
                @builtin(local_invocation_index) lane:u32){
  traversalLane=lane;
  if(lane==0u){jobCount=atomicLoad(&jobs.samples);}
  let total=workgroupUniformLoad(&jobCount);
  for(var base=wg.x*21u;base<total;base+=groups.x*21u){
    let j=base+lane%21u;
    let index=jobs.data[min(j,total-1u)];
    let k=index&7u;
    let r=diskReceiver(index);
    if(j<total && lane<63u){
      diskPairs[lane]=sampleDiskJob(r.point,r.origin,r.n,r.gn,k,r.pos,lane/21u);
    }
    // All reads of the in-place job must finish before its first lane writes.
    storageBarrier();
    workgroupBarrier();
    if(j<total && lane<21u){
      let l=params.lights[k];
      let blend=transmissionWeight(r.origin,l.posType.xyz-r.origin,l.colorInt.w,false);
      let before=finiteAt(vec2i(r.pos),k&4u)[k&3u];
      let sum=diskPairs[lane]+diskPairs[lane+21u]+diskPairs[lane+42u];
      jobs.data[j]=bitcast<u32>(mix(before,saturate(sum*(1./6.)),blend));
    }
    workgroupBarrier();
  }
}

@compute @workgroup_size(8,8)
fn finiteGather(@builtin(global_invocation_id) id:vec3u){
  if(any(id.xy>=params.dims.xy)){return;}
  let count=min(8u,params.counts.x);
  let size=params.dims.x*params.dims.y*count;
  let q=vec2i(id.xy);
  let head=size+3u*(id.x+id.y*params.dims.x);
  let mask=jobs.data[head];
  var a=textureLoad(rawDirectIn,q,0);
  var b=textureLoad(rawSpecIn,q,0);
  if(mask!=0u){
    var i=jobs.data[head+1u];
    var j=jobs.data[head+2u];
    for(var base=0u;base<count;base+=4u){
      var value=unpackFinite(a,b,base);
      for(var k=0u;k<4u;k++){
        let bit=1u<<(base+k);
        if((mask&bit)!=0u){
          value[k]=bitcast<f32>(jobs.data[i]);
          i++;
        }else if((mask&(bit<<8u))!=0u){
          let estimate=bitcast<f32>(jobs.data[j]);
          if(estimate>=0.){value[k]=estimate;}
          j--;
        }
      }
      storeFinite(&a,&b,base,value);
    }
  }
  textureStore(rawDirectOut,q,a);
  textureStore(rawSpecOut,q,b);
}

// Reconstruct incident visibility before applying BRDFs, albedo or textures.
// Reject missing samples, different surface IDs and incompatible planes.
@compute @workgroup_size(8,8)
fn finiteReceiver(@builtin(global_invocation_id) id:vec3u){
  if(any(id.xy>=params.dims.xy)){return;}
  let q=vec2i(id.xy);
  let c=vec2i(min(id.xy*params.counts.w,params.dims.zw-1u));
  var a=textureLoad(rawDirectIn,q,0);
  var b=textureLoad(rawSpecIn,q,0);
  let wp=textureLoad(worldPosTex,c,0);
  let gn=textureLoad(geomNormTex,c,0);
  for(var base=0u;base<min(params.counts.x,8u);base+=4u){
    let center=unpackFinite(a,b,base);
    var lo=center;
    var hi=center;
    let edge=vec2i(params.dims.xy)-1;
    for(var j=0;j<8;j++){
      let delta=select(vec2i(2*(j&1)-1,2*((j>>1)&1)-1),vec2i(1-(j&1),j&1)*(1-(j&2)),j>=4);
      let v=finiteAt(clamp(q+delta,vec2i(0),edge),base);
      lo=min(lo,v);hi=max(hi,v);
    }
    let valid=finiteMask(base) & (hi>vec4f(.001)) & (lo<vec4f(.999));
    if(wp.w>.5 && any(valid)){
      var sum=center;
      var w=1.;
      let sigma=max(.0004,.22*distance(wp.xyz,params.cameraPos.xyz)/f32(params.dims.y));
      for(var y=-2;y<=2;y++){
        for(var x=-2;x<=2;x++){
          if((x|y)==0){continue;}
          let t=q+vec2i(x,y);
          if(any(t<vec2i(0))||any(t>edge)){continue;}
          let p=min(t*i32(params.counts.w),vec2i(params.dims.zw)-1);
          let n=textureLoad(geomNormTex,p,0);
          let hit=textureLoad(worldPosTex,p,0);
          if(hit.w<.5 || n.w!=gn.w || dot(n.xyz,gn.xyz)<.985 || abs(dot(hit.xyz-wp.xyz,gn.xyz))>sigma){continue;}
          let weight=exp2(-.39*f32(x*x+y*y));
          sum+=weight*finiteAt(t,base);
          w+=weight;
        }
      }
      let result=select(center,sum/w,valid);
      storeFinite(&a,&b,base,result);
    }
  }
  textureStore(rawDirectOut,q,a);
  textureStore(rawSpecOut,q,b);
}
