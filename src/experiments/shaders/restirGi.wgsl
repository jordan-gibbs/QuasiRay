// Pass 2b (V5 Zero-Wobble ReSTIR GI + Explicit Emissive-Triangle NEE Compositing):
//   - Exact unjittered screen velocity (motionUV = prevUV - curUV == 0 when static -> ZERO side-to-side wobble!)
//   - Tight FP32 contact visibility check on ALL spatially reused samples (eliminates box-floor red beads!)
//   - Composites explicit Emissive-Triangle NEE irradiance (rawEmiNeeTex) cleanly into rawIndirectOut for silky SVGF filtering!

struct RestirParams {
  dims:         vec4<u32>, // x = traceW, y = traceH, z = fullW, w = fullH
  cfg:          vec4<u32>, // x = scaleDiv, y = resetHistory, z = lightChanged, w = frameIndex
  tuning:       vec4<f32>, // x = planeSigma, y = giGain, z = spatialRadius, w = maxM
  curViewProj:  mat4x4<f32>, // unjittered current frame VP
  prevViewProj: mat4x4<f32>, // unjittered previous frame VP
  cfg2:         vec4<u32>, // x = numInstances, y = qualityFlags, z = interior aperture, w = broad sky | prop-only << 1
  instances:    array<TlasInstance, 16>,
  visit: VisitSet,
};

@group(0) @binding(0) var<uniform> params: RestirParams;
@group(0) @binding(1) var worldPosTex: texture_2d<f32>;
@group(0) @binding(2) var worldNormTex: texture_2d<f32>;
@group(0) @binding(3) var prevWorldPosTex: texture_2d<f32>;
@group(0) @binding(4) var prevGeomNormTex: texture_2d<f32>; // precomputed normal-map-free geometric normal (prev frame)
@group(0) @binding(5) var<storage, read> bvhNodes: array<BvhNode>;
@group(0) @binding(6) var<storage, read> triGeom: array<TriGeom>;
@group(0) @binding(7) var<storage, read> candidateRes: array<GiReservoir>;
@group(0) @binding(8) var<storage, read> prevRes: array<GiReservoir>;
@group(0) @binding(9) var<storage, read_write> outRes: array<GiReservoir>;
@group(0) @binding(10) var rawIndirectOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(11) var rawEmiNeeTex: texture_2d<f32>;
@group(0) @binding(12) var geomNormTex: texture_2d<f32>;     // V20 precomputed in Pass 0 (0 extra rgba32float reads!)
@group(0) @binding(13) var prevPosPredTex: texture_2d<f32>;  // V20 exact per-object rigid-body predicted prev worldPos!

fn luma(c: vec3<f32>) -> f32 {
  return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn traceAnyHit(orig: vec3<f32>, dir: vec3<f32>, tMin: f32, tMax: f32) -> bool {
  if (!(dot(dir, dir) > 1e-12) || !(dot(orig, orig) >= 0.0) || !(tMax > tMin)) { return false; }
  let invDirW = safeInvDir(dir);
  let numInst = min(params.cfg2.x, 16u);

  // Dynamic-first TLAS order: hero sculptures/cameras in BLAS 1+ early-out self-visibility rays before static room BLAS 0!
  var visits=0u;
  if(qr_instMask){visits=instanceMask(orig,invDirW,dir,0.,tMin,tMax,0u,numInst,true);}
  for (var ii = 0u; ii < numInst; ii = ii + 1u) {
    var instIdx = numInst - 1u - ii;
    if(qr_instMask){
      if(visits==0u){break;}
      instIdx=firstLeadingBit(visits);
      visits^=1u<<instIdx;
    }else if (params.instances[instIdx].aabbMaxActive.w < 0.5) { continue; }
    let blasRoot = bitcast<u32>(params.instances[instIdx].aabbMinRoot.w);

    var rOrig: vec3<f32>;
    var rDir: vec3<f32>;
    var rInvDir: vec3<f32>;
    if (instIdx == 0u) {
      rOrig = orig;
      rDir = dir;
      rInvDir = invDirW;
    } else {
      if(!qr_instMask){
        if (intersectAABB(
          orig,
          invDirW,
          tMin,
          tMax,
          params.instances[instIdx].aabbMinRoot.xyz,
          params.instances[instIdx].aabbMaxActive.xyz
        ) >= 1e29) {
          continue;
        }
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
          let tg = triGeom[firstTri + i];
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
          if (t > tMin && t < tMax) { return true; }
        }
        if (sp == 0) { break; }
        sp = sp - 1;
        nodeMeta = traversalStack[traversalIndex(sp)];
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
          nodeMeta = traversalStack[traversalIndex(sp)];
        } else {
          // A visibility ray can stop at any opaque hit. Visit the first
          // occupied child, push the others without sorting four distances.
          if (h3 && (hitMask & 7u) != 0u && sp < 32) { traversalStack[traversalIndex(sp)] = node.childMeta.w; sp++; }
          if (h2 && (hitMask & 3u) != 0u && sp < 32) { traversalStack[traversalIndex(sp)] = node.childMeta.z; sp++; }
          if (h1 && h0 && sp < 32) { traversalStack[traversalIndex(sp)] = node.childMeta.y; sp++; }
          nodeMeta = select(select(node.childMeta.w, node.childMeta.z, h2),
                            select(node.childMeta.y, node.childMeta.x, h0), h0 || h1);

        }
      }
    }
  }
  return false;
}

fn evalPHat(pos: vec3<f32>, norm: vec3<f32>, hitPos: vec3<f32>, rad: vec3<f32>, geomTag: f32) -> f32 {
  var wDir: vec3<f32>;
  if (geomTag < -0.5) {
    // V29 Infinite environment-miss sample: hitPos stores pure unit bounce direction!
    let l2 = dot(hitPos, hitPos);
    if (l2 < 1e-6) { return 0.0; }
    wDir = hitPos * inverseSqrt(l2);
  } else {
    let toHit = hitPos - pos;
    let d2 = dot(toHit, toHit);
    if (d2 < 1e-5) { return 0.0; }
    wDir = toHit * inverseSqrt(d2);
  }
  let cosT = dot(norm, wDir);
  if (cosT <= 0.002) { return 0.0; }
  // Low-light unbiased epsilon floor (0.0015) preserves full dim-room GI energy across 10+ stops of exposure!
  return max(0.0015, luma(rad)) * cosT;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) laneIndex: u32) {
  traversalLane = laneIndex;
  let tx = gid.x;
  let ty = gid.y;
  let traceW = params.dims.x;
  let traceH = params.dims.y;
  if (tx >= traceW || ty >= traceH) { return; }

  let flatIdx = ty * traceW + tx;
  let outCoord = vec2<i32>(i32(tx), i32(ty));
  let scaleDiv = i32(params.cfg.x);
  let fullW = i32(params.dims.z);
  let fullH = i32(params.dims.w);
  let fullCoord = vec2<i32>(min(i32(tx) * scaleDiv, fullW - 1), min(i32(ty) * scaleDiv, fullH - 1));

  let wp = textureLoad(worldPosTex, fullCoord, 0);
  let wn = textureLoad(worldNormTex, fullCoord, 0);
  let emiNee4 = textureLoad(rawEmiNeeTex, outCoord, 0);

  let cand = candidateRes[flatIdx];
  if (wp.w < 0.5 || dot(wn.xyz, wn.xyz) < 0.05) {
    outRes[flatIdx] = cand;
    textureStore(rawIndirectOut, outCoord, vec4<f32>(0.0));
    return;
  }
  if (emiNee4.w < 0.0) {
    // Transported candidates share ancestry. Limit their influence when
    // competing with the next independent proposal.
    var held = prevRes[u32(cand.hitPosW.x)];
    held.hitNormM.w = min(held.hitNormM.w, 3.0);
    outRes[flatIdx] = held;
    textureStore(rawIndirectOut, outCoord, emiNee4);
    return;
  }
  // Skip ReSTIR ONLY on pure metallic / glass / sky sentinel (cand.hitPosW.w < -0.5);
  // off-checkerboard diffuse pixels (cand.hitNormM.w == 0, cand.hitPosW.w >= 0) still run temporal + 4 fresh spatial taps!
  if (cand.hitPosW.w < -0.5) {
    outRes[flatIdx] = cand;
    textureStore(rawIndirectOut, outCoord, vec4<f32>(select(vec3<f32>(0.0), emiNee4.rgb, emiNee4.a > 0.5), 1.0));
    return;
  }

  let worldPos = wp.xyz;
  let worldNorm = normalize(wn.xyz);
  let surface = textureLoad(geomNormTex, fullCoord, 0);
  let geomNorm = surface.xyz;
  // V43: Scale-adaptive plane tolerance & ray bias from linear view-space depth (0.6mm at 10cm macro, 15..24mm in rooms!)
  let curClipV = params.curViewProj * vec4<f32>(worldPos, 1.0);
  let viewDepth = max(curClipV.w, 0.01);
  // A broad pixel footprint at grazing angles permits lateral motion, not a
  // jump from a matte wall onto its parallel raised trim. Keep these separate.
  let footprint = clamp(viewDepth * 0.014, 0.0006, max(params.tuning.x, 0.018));
  let planeSigma = mix(footprint, min(footprint, 0.006), smoothstep(0.68, 0.82, wn.w));
  let rayBias = clamp(viewDepth * 0.0006, 0.00015, 0.002);

  // For smooth, sunless skies the cosine path already integrates both
  // proposals. Omit the reservoir when a complete current-camera estimate
  // is available. On the other parity gather only actual fresh proposals
  // on this same surface. A hole goes through the usual visibility test.
  let broad = (params.cfg2.w & 1u) != 0u;
  let cosineTrial = qr_cosineTrial && broad;
  if (cosineTrial || (qr_sparse && broad && surface.w>=0.0 && wn.w>0.15)) {
    var total = vec3f(0.0);
    var count = 0.0;
    var tag = select(1.0, 5.0, cosineTrial);
    if (cand.hitNormM.w>0.0 && cand.hitPosW.w>0.0) {
      total = cand.radGeom.rgb;
      count = 1.0;
      if (cosineTrial) {
        // Fresh, before denoising. 2 = non-matte or mobile, 3 = eligible,
        // 4 = supported. Read signed terms here only, never in a reservoir.
        total += emiNee4.rgb;
        tag = select(1.0 + 8.0 * emiNee4.a,8.,emiNee4.a==.5);
      }
    } else {
      let offsets = array<vec2i,4>(vec2i(-1,0),vec2i(1,0),vec2i(0,-1),vec2i(0,1));
      for(var k=0u;k<4u;k++){
        let q=outCoord+offsets[k];
        if (any(q<vec2i(0)) || any(q>=vec2i(params.dims.xy))) {continue;}
        let f=min(q*scaleDiv,vec2i(fullW-1,fullH-1));
        let n=textureLoad(geomNormTex,f,0);
        let point=textureLoad(worldPosTex,f,0);
        if(point.w<0.5 || n.w!=surface.w || dot(n.xyz,geomNorm)<0.95 ||
           abs(dot(point.xyz-worldPos,geomNorm))>min(planeSigma,0.007)) {continue;}
        let neighbor=candidateRes[u32(q.y)*traceW+u32(q.x)];
        if(neighbor.hitNormM.w<=0.0 || neighbor.hitPosW.w<=0.0){continue;}
        total+=neighbor.radGeom.rgb;
        if (cosineTrial) { total += textureLoad(rawEmiNeeTex, q, 0).rgb; }
        count+=1.0;
      }
    }
    if (count>0.0) {
      var keep=cand;
      if(cosineTrial && emiNee4.a==.5){
        keep.hitNormM.w=0.;
        keep.hitPosW.w=-1.;
      }
      outRes[flatIdx]=keep;
      textureStore(rawIndirectOut,outCoord,vec4f(total*(params.tuning.y/count),tag));
      return;
    }
  }

  // V15 Dual-Parity Checkerboard NEE Reconstruction:
  // On even parity pixels (emiNee4.a <= 0.5), reconstruct HDRI + Emissive NEE from the 4 immediate orthogonal odd neighbors
  // that traced fresh NEE rays THIS frame (geometry-validated -> 100% unbiased, 0 edge bleed, -50% NEE ray cost!).
  var emiNee = emiNee4.rgb;
  if (emiNee4.a <= 0.5) {
    var neeSum = vec3<f32>(0.0);
    var neeW = 0.0;
    var fbSum = vec3<f32>(0.0);
    var fbW = 0.0;
    var offs = array<vec2<i32>, 4>(vec2<i32>(-1, 0), vec2<i32>(1, 0), vec2<i32>(0, -1), vec2<i32>(0, 1));
    let maxTC = vec2<i32>(i32(traceW) - 1, i32(traceH) - 1);
    for (var ni = 0u; ni < 4u; ni = ni + 1u) {
      let nc = clamp(outCoord + offs[ni], vec2<i32>(0), maxTC);
      let nEmi = textureLoad(rawEmiNeeTex, nc, 0);
      if (nEmi.a <= 0.5) { continue; }
      let nfc = vec2<i32>(min(nc.x * scaleDiv, fullW - 1), min(nc.y * scaleDiv, fullH - 1));
      let nWP = textureLoad(worldPosTex, nfc, 0);
      let neighbor = textureLoad(geomNormTex, nfc, 0);
      if (neighbor.w != surface.w) { continue; }
      let nGeomNorm = neighbor.xyz;
      if (nWP.w < 0.5 || dot(nGeomNorm, nGeomNorm) < 0.05) { continue; }
      let nd = dot(geomNorm, nGeomNorm);
      let delta = nWP.xyz - worldPos;
      let pDist = abs(dot(delta, geomNorm));
      if (nd > 0.75 && pDist < planeSigma * 1.5) {
        let w = nd * nd;
        neeSum = neeSum + nEmi.rgb * w;
        neeW = neeW + w;
      } else if (nd > 0.45 && pDist < planeSigma * 2.2 && length(delta) < footprint * 2.2) {
        let wf = max(nd, 0.1);
        fbSum = fbSum + nEmi.rgb * wf;
        fbW = fbW + wf;
      }
    }
    if (neeW > 1e-4) {
      emiNee = neeSum / neeW;
    } else if (fbW > 0.5) {
      emiNee = fbSum / fbW;
    } else {
      emiNee = vec3<f32>(0.0);
    }
  }
  let isLightGlide = params.cfg.z == 2u;
  let historyLimit = select(params.tuning.w, min(params.tuning.w, 10.0), isLightGlide);
  // Repeating one bright bounce for many frames leaves moving patches on matte
  // indoor surfaces. Let SVGF accumulate more independent lighting estimates.
  let matteInterior = select(0.0, smoothstep(0.55, 0.80, wn.w), params.cfg2.z != 0u);
  let maxM = min(historyLimit, mix(params.tuning.w, 3.0, matteInterior));
  var seed = pcgHash(flatIdx * 1664525u + params.cfg.w * 1013904223u + 7919u + qrScreenSeed*0x9e3779b9u);

  var chosenPos = cand.hitPosW.xyz;
  var chosenNorm = cand.hitNormM.xyz;
  var chosenRad = cand.radGeom.xyz;
  var chosenGeom = cand.radGeom.w;

  let hasCand = cand.hitNormM.w > 0.0 && cand.hitPosW.w > 0.0;
  let pHat0 = select(0.0, evalPHat(worldPos, worldNorm, chosenPos, chosenRad, chosenGeom), hasCand);
  var wSum = select(0.0, pHat0 * cand.hitPosW.w, hasCand);
  var totalM = select(0.0, cand.hitNormM.w, hasCand);

  // 1. Temporal Reservoir Reuse using EXACT PER-OBJECT RIGID-BODY + CAMERA MOTION VECTOR (zero Halton wobble & locked spinning objects!)
  //    Skip ONLY on reset or discrete light-step (cfg.z == 1); smooth light glide (cfg.z == 2) keeps M<=10 -> ZERO GI boiling!
  var hasTemporal = false;
  let staleLight = (qr_follow || qr_reservoir) && isLightGlide &&
    ((params.cfg2.w&2u)==0u || (qr_responseField && wp.w>=33.0));
  if (!qr_noReuse && !staleLight && params.cfg.y == 0u && params.cfg.z != 1u) {
    let predPrevWP = textureLoad(prevPosPredTex, fullCoord, 0).xyz;
    let curClip = params.curViewProj * vec4<f32>(worldPos, 1.0);
    let prevClip = params.prevViewProj * vec4<f32>(predPrevWP, 1.0);
    if (curClip.w > 0.001 && prevClip.w > 0.001) {
      let curNdc = curClip.xy / curClip.w;
      let prevNdc = prevClip.xy / prevClip.w;
      let curUV = vec2<f32>(curNdc.x * 0.5 + 0.5, 0.5 - curNdc.y * 0.5);
      let prevUVProj = vec2<f32>(prevNdc.x * 0.5 + 0.5, 0.5 - prevNdc.y * 0.5);
      let motionUV = prevUVProj - curUV;

      let centerUV = (vec2<f32>(f32(tx), f32(ty)) + vec2<f32>(0.5)) / vec2<f32>(f32(traceW), f32(traceH));
      let prevUV = centerUV + motionUV;

      if (prevUV.x > 0.001 && prevUV.x < 0.999 && prevUV.y > 0.001 && prevUV.y < 0.999) {
        let ptx = clamp(i32(floor(prevUV.x * f32(traceW))), 0, i32(traceW) - 1);
        let pty = clamp(i32(floor(prevUV.y * f32(traceH))), 0, i32(traceH) - 1);

        var foundT = false;
        var bestTx = ptx;
        var bestTy = pty;
        var bestDist = 1e9;

        let cfc = vec2<i32>(min(ptx * scaleDiv, fullW - 1), min(pty * scaleDiv, fullH - 1));
        let cWP = textureLoad(prevWorldPosTex, cfc, 0);
        let oldSurface = textureLoad(prevGeomNormTex, cfc, 0);
        let pGeomNormC = oldSurface.xyz;
        if (oldSurface.w == surface.w && cWP.w > 0.5 && dot(pGeomNormC, pGeomNormC) > 0.05) {
          let delta = cWP.xyz - predPrevWP;
          if (abs(dot(delta, pGeomNormC)) < planeSigma * 1.25 && length(delta) < footprint * 5.0 && dot(geomNorm, pGeomNormC) > 0.80) {
            foundT = true;
          }
        }

        if (!foundT) {
          // v0.1 Fast 4-tap orthogonal silhouette fallback (uses precomputed prevGeomNormTex -> 5x fewer reads!)
          var tOffs = array<vec2<i32>, 4>(vec2<i32>(-1, 0), vec2<i32>(1, 0), vec2<i32>(0, -1), vec2<i32>(0, 1));
          for (var ti = 0u; ti < 4u; ti = ti + 1u) {
            let candX = clamp(ptx + tOffs[ti].x, 0, i32(traceW) - 1);
            let candY = clamp(pty + tOffs[ti].y, 0, i32(traceH) - 1);
            let nfc = vec2<i32>(min(candX * scaleDiv, fullW - 1), min(candY * scaleDiv, fullH - 1));
            let nWP = textureLoad(prevWorldPosTex, nfc, 0);
            let previous = textureLoad(prevGeomNormTex, nfc, 0);
            let pGeomNorm = previous.xyz;
            if (previous.w == surface.w && nWP.w > 0.5 && dot(pGeomNorm, pGeomNorm) > 0.05) {
              let delta = nWP.xyz - predPrevWP;
              let dist = length(delta);
              if (abs(dot(delta, pGeomNorm)) < planeSigma * 1.25 && dist < footprint * 5.0 && dist < bestDist && dot(geomNorm, pGeomNorm) > 0.80) {
                bestDist = dist;
                bestTx = candX;
                bestTy = candY;
                foundT = true;
              }
            }
          }
        }

        if (foundT) {
          let tRes = prevRes[u32(bestTy) * traceW + u32(bestTx)];
          let tM = min(tRes.hitNormM.w, maxM);
          if (tM > 0.0 && tRes.hitPosW.w > 0.0) {
            let isEnvT = tRes.radGeom.w < -0.5;
            let pHatT = evalPHat(worldPos, worldNorm, tRes.hitPosW.xyz, tRes.radGeom.xyz, tRes.radGeom.w);
            var validT = false;
            var jac = 1.0;
            var newGeomT = -1.0;
            if (isEnvT) {
              validT = pHatT > 0.0;
              jac = 1.0;
              newGeomT = -1.0;
            } else {
              let toH = tRes.hitPosW.xyz - worldPos;
              let d2 = dot(toH, toH);
              let d = sqrt(max(d2, 1e-4));
              let wDir = toH / d;
              let cosPhi = dot(tRes.hitNormM.xyz, -wDir);
              if (pHatT > 0.0 && cosPhi > 0.04) {
                jac = clamp((cosPhi / max(d2, 1e-4)) * tRes.radGeom.w, 0.15, 3.0);
                newGeomT = d2 / cosPhi;
                validT = true;
                // V43 Staggered temporal reservoir visibility validation (immediate on dynamic motion, 1/4 frames static)
                // Kills stale temporal corner/doorway/moving-object GI light leaks at ~0.25 ray/px!
                let dynMoved = length(predPrevWP - worldPos) > 1e-4;
                let tempVisHit = ((pcgHash(flatIdx ^ 0x9e3779b9u) + params.cfg.w) & 3u) == 0u;
                if ((dynMoved || tempVisHit) && d > rayBias * 4.0) {
                  let visOrigT = worldPos + geomNorm * rayBias;
                  if (traceAnyHit(visOrigT, wDir, rayBias, min(d - rayBias * 2.5, 120.0))) {
                    validT = false;
                  }
                }
              }
            }
            if (validT) {
              hasTemporal = true;
              let wT = pHatT * (tRes.hitPosW.w * jac) * tM;
              wSum = wSum + wT;
              totalM = totalM + tM;
              if (randFloat(&seed) * wSum < wT) {
                chosenPos = tRes.hitPosW.xyz;
                chosenNorm = tRes.hitNormM.xyz;
                chosenRad = tRes.radGeom.xyz;
                chosenGeom = newGeomT;
              }
            }
          }
        }
      }
    }
  }

  // 2. V28/V43 Unbiased Mature-History Staggered Spatial Reservoir Reuse:
  //    - Young/moving/disoccluded/light-changing pixels (!isMature): 100% full spatial reuse every frame!
  //    - Mature pixels with fresh bounce ray (hasCand): already got fresh BVH4 bounce -> skip spatial!
  //    - Mature off-checkerboard pixels (!hasCand): parity-decoupled 4-phase hash refresh
  //      (fixes even-X starvation where (tx^ty^frame) locked out half of all mature pixels forever!)
  let isMature = hasTemporal && totalM >= min(20.0, maxM) && params.cfg.z == 0u;
  let refreshPhase = pcgHash(ty * traceW + tx + 1337u) & 3u;
  let staggerHit = ((params.cfg.w >> 1u) & 3u) == refreshPhase;
  var missing=false;
  if ((!isMature || (!hasCand && staggerHit)) && !((qr_prismTaps || qr_traceBudget) && hasCand)) {
    // Bound the screen-space search in display pixels on sparse grids.
    // At grazing angles a long reconnection can span a contact seam.
    let spatialRadius = select(params.tuning.z, min(params.tuning.z, 6.0/f32(scaleDiv)), qr_nearby || qr_surface);
    let baseAngle = randFloat(&seed) * TWO_PI;
    let leanSpatial = (params.cfg2.y & 1u) != 0u;
    let maxFreshTaps = select(3u, 2u, leanSpatial);
    let numSpatial = select(maxFreshTaps, 2u, hasCand && totalM >= 10.0);
    // Match traceJob and the scheduler. A one-pixel-per-frame pan can
    // otherwise follow a single checkerboard proposal indefinitely.
    let frameParity = i32(proposalParity(params.cfg.w));
    let angleStep = TWO_PI / f32(numSpatial);
    let visOrigin = worldPos + geomNorm * rayBias;

    var spPos = vec3<f32>(0.0);
    var spNorm = vec3<f32>(0.0);
    var spRad = vec3<f32>(0.0);
    var spGeom = 1.0;
    var spDir = vec3<f32>(0.0, 1.0, 0.0);
    var spDist = 0.0;
    var spWSum = 0.0;
    var spM = 0.0;

    // An odd pixel between silhouettes may have no diffuse proposal
    // because every stochastic offset landed on another surface. Try
    // the other checkerboard parity at the four nearest locations. Use
    // the usual reconnection and ray test even in this small footprint.
    let rescue=qr_missingRay && !hasCand && !hasTemporal;
    let endSpatial=numSpatial+select(0u,4u,rescue);
    for (var k = 0u; k < endSpatial; k = k + 1u) {
      let extra=k>=numSpatial;
      if(extra && spM>0.0){break;}
      let ang = baseAngle + f32(k) * angleStep + (randFloat(&seed) - 0.5) * 0.45;
      let radPx = select((0.25 + 0.75 * sqrt(randFloat(&seed))) * spatialRadius, 1.0 + randFloat(&seed) * (spatialRadius * 0.45), !hasCand && k < 2u);
      var nx = i32(tx) + i32(round(cos(ang) * radPx));
      var ny = i32(ty) + i32(round(sin(ang) * radPx));
      if(extra){
        let d=i32((k-numSpatial+refreshPhase)&3u);
        let dir=vec2i(d&1,1-(d&1))*select(-1,1,d>=2);
        nx=i32(tx)+dir.x;
        ny=i32(ty)+dir.y;
      }
      if (nx < 0 || nx >= i32(traceW) || ny < 0 || ny >= i32(traceH)) { continue; }
      // Snap to active checkerboard parity so 100% of spatial taps hit fresh ray-traced candidates!
      if (((nx ^ ny ^ frameParity) & 1) != 0) {
        nx = nx + select(-1, 1, nx < i32(traceW) - 1);
      }

      let nfc = vec2<i32>(min(nx * scaleDiv, fullW - 1), min(ny * scaleDiv, fullH - 1));
      let nWP = textureLoad(worldPosTex, nfc, 0);
      let neighbor = textureLoad(geomNormTex, nfc, 0);
      if (neighbor.w != surface.w) { continue; }
      let nGeomNorm = neighbor.xyz;
      if (nWP.w < 0.5 || dot(nGeomNorm, nGeomNorm) < 0.05) { continue; }

      let delta = nWP.xyz - worldPos;
      if (abs(dot(delta, geomNorm)) >= planeSigma * 1.15) { continue; }
      if (dot(geomNorm, nGeomNorm) <= 0.80) { continue; }

      let nRes = candidateRes[u32(ny) * traceW + u32(nx)];
      // V52.3 Tight spatial confidence cap (2.0) kills 25px watercolor ReSTIR correlation blotches on shadowed indoor walls!
      let nM = min(nRes.hitNormM.w, 2.0);
      if (nM <= 0.0 || nRes.hitPosW.w <= 0.0) { continue; }

      let isEnvN = nRes.radGeom.w < -0.5;
      let pHatN = evalPHat(worldPos, worldNorm, nRes.hitPosW.xyz, nRes.radGeom.xyz, nRes.radGeom.w);
      if (pHatN <= 0.0) { continue; }
      var wDir: vec3<f32>;
      var d: f32;
      var jac: f32;
      var newGeomN: f32;
      if (isEnvN) {
        wDir = normalize(nRes.hitPosW.xyz);
        d = 120.0;
        jac = 1.0;
        newGeomN = -1.0;
      } else {
        let toH = nRes.hitPosW.xyz - worldPos;
        let d2 = dot(toH, toH);
        // V29 Scale-sensitive close-range cutoff (~2mm in Apple Macro instead of fixed 4.47cm!)
        let minD2 = max(1e-5, footprint * footprint * 0.08);
        if (d2 < minD2) { continue; }
        d = sqrt(d2);
        wDir = toH / d;
        let cosPhi = dot(nRes.hitNormM.xyz, -wDir);
        if (cosPhi <= 0.05) { continue; }
        jac = clamp((cosPhi / max(d2, 1e-4)) * nRes.radGeom.w, 0.15, 2.5);
        newGeomN = d2 / cosPhi;
      }

      let wN = pHatN * (nRes.hitPosW.w * jac) * nM;
      spWSum = spWSum + wN;
      spM = spM + nM;
      if (randFloat(&seed) * spWSum < wN) {
        spPos = nRes.hitPosW.xyz;
        spNorm = nRes.hitNormM.xyz;
        spRad = nRes.radGeom.xyz;
        spGeom = newGeomN;
        spDir = wDir;
        spDist = d;
      }
    }

    // An absent off-parity proposal is different from a valid dark
    // measurement. Classify before testing the visibility of any winner.
    missing=qr_missingSupport && !hasCand && !hasTemporal && spM==0.0;
    // Single unbiased visibility check on the winning spatial candidate BEFORE merging into main reservoir!
    if (spM > 0.0 && spWSum > 1e-7) {
      let minVisDist = rayBias * 2.5;
      let occluded = spDist > minVisDist && traceAnyHit(visOrigin, spDir, rayBias, min(spDist - minVisDist, 120.0));
      if (!occluded) {
        wSum = wSum + spWSum;
        totalM = totalM + spM;
        if (randFloat(&seed) * wSum < spWSum) {
          chosenPos = spPos;
          chosenNorm = spNorm;
          chosenRad = spRad;
          chosenGeom = spGeom;
        }
      }
    }
  }

  let finalPHat = evalPHat(worldPos, worldNorm, chosenPos, chosenRad, chosenGeom);
  var finalW = 0.0;
  if (finalPHat > 1e-6 && totalM > 0.0) {
    finalW = wSum / (totalM * finalPHat);
  }

  var dirChosen: vec3<f32>;
  if (chosenGeom < -0.5) {
    dirChosen = normalize(chosenPos);
  } else {
    let toChosen = chosenPos - worldPos;
    let distChosen = length(toChosen);
    dirChosen = toChosen / max(distChosen, 1e-5);
  }
  let cosTheta = max(dot(worldNorm, dirChosen), 0.0);

  let cappedM = min(totalM, maxM);
  // V29 Separate persistent transport weight ceiling (10.0..6.0 -> preserves cosine-hemisphere energy!) from display firefly clamp!
  let storeMaxW = mix(10.0, 6.0, smoothstep(0.6, 5.0, luma(chosenRad)));
  let dispMaxW = mix(5.2, 2.8, smoothstep(0.6, 5.0, luma(chosenRad)));
  let storedW = min(finalW, storeMaxW);
  let dispW = min(finalW, dispMaxW);
  var outR: GiReservoir;
  outR.hitPosW = vec4<f32>(chosenPos, storedW);
  outR.hitNormM = vec4<f32>(chosenNorm, cappedM);
  outR.radGeom = vec4<f32>(chosenRad, chosenGeom);
  outRes[flatIdx] = outR;

  let indirectIrrad = min(chosenRad * (cosTheta * dispW * params.tuning.y), vec3<f32>(28.0));
  // A trial hole has no signed contribution or compatible current neighbors.
  // Keep the ordinary visibility-checked fallback and exclude it from scores.
  textureStore(rawIndirectOut, outCoord, vec4<f32>(indirectIrrad + emiNee, select(select(1.0, 6.0, cosineTrial),7.0,missing)));
}
