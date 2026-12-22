// Only reuse visibility. Radiance in radCount.xyz also contains emission,
// particles and the proxy material, so reading it here would change exposure.
// Exact evaluation stays available to specular paths and all cache misses.
fn evalDirectIrradAtHit(hitPos: vec3<f32>, hitNorm: vec3<f32>, offsetNormal: vec3<f32>, numLights: u32) -> SecondaryLighting {
  return evalDirectWithVisibility(hitPos, hitNorm, offsetNormal, numLights, 0u, 0u);
}

struct DiffuseSupport {
  indirect:vec3f,
  lit:u32,
  shadow:u32,
};

// Gather indirect lighting with the same taps and weights as cachedBounce.
// Only reuse shadow masks when the closer samples agree.
fn adaptiveSupport(hit:HitInfo)->DiffuseSupport {
  let cellSize = params.cameraPos.w;
  let cell = vec3<i32>(floor(hit.pos / cellSize));
  let bucket = hashCell4(cell, normalBucket6(hit.normal), params.counts.y);
  let info = hashMeta[bucket];
  var indirect = vec3<f32>(0.0);
  var mass = 0.0;

  // Per-light unanimity over stable observations is a zero-variance test.
  // Unknown visibility (including a penumbra sample) vetoes both masks.
  var lit = 255u;
  var shadow = 255u;
  var support = 0.0;
  var centroid = vec3<f32>(0.0);
  var covered = false;
  let planeLimit = min(0.045, 0.012 / cellSize);
  for (var i = 0u; i < min(24u, info.y); i++) {
    let g = gaussians[hashIndices[info.x + i]];
    let n = dot(hit.normal, g.normalRgh.xyz);
    let delta = (g.posArea.xyz - hit.pos) / cellSize;
    let depth = abs(dot(delta, hit.normal));
    if (n < 0.65 || depth > 0.4 || dot(g.emissiveId.xyz, g.emissiveId.xyz) > 0.02) { continue; }
    let d2 = dot(delta, delta);
    let weight = n * n * exp(-d2 - 8.0 * depth * depth);
    indirect += g.indirectSu.xyz * weight;
    mass += weight;

    // Reject spatial hash collisions, corners and samples on parallel layers.
    if (d2 > 0.81 || n < 0.9 || dot(hit.geomNormal, g.normalRgh.xyz) < 0.96 ||
        max(abs(dot(delta, hit.geomNormal)), abs(dot(delta, g.normalRgh.xyz))) > planeLimit) { continue; }
    let bits = u32(g.radCount.w);
    let stable = bits >> 16u;
    lit &= stable & bits;
    shadow &= stable & ~bits;
    support += weight;
    centroid += delta * weight;
    covered = covered || (d2 <= 0.20 && d2 * cellSize * cellSize <= g.posArea.w);
  }
  // At least two samples, one within a splat spacing, and a balanced
  // neighborhood. Avoid extrapolating beyond the last surfel at a boundary.
  let trusted = covered && support >= 1.35 && dot(centroid, centroid) <= 0.1225 * support * support &&
                hit.instanceId == 0u && abs(hit.transmission) < 0.05;
  return DiffuseSupport(indirect/max(.18,mass),select(0u,lit,trusted),select(0u,shadow,trusted));
}

// At a moving hit, the samples supply only indirect light. Evaluate the
// current material and direct visibility at the actual intersection.
fn movingIndirect(hit:HitInfo)->vec3f {
  let ids=mobileCandidates(hit.triIdx,hit.pos,hit.instanceId,params.counts2.w);
  var mass=0.;
  var bounce=vec3f(0.);
  for(var i=0u;i<4u;i++){
    if(ids[i]==0xffffffffu){continue;}
    let g=gaussians[ids[i]];
    let w=mobileWeight(g,hit.pos,hit.geomNormal);
    bounce+=w*g.indirectSu.xyz;
    mass+=w;
  }
  return bounce/max(mass,1e-4);
}

// These cases differ in their cache support and tint. Keep the full
// visibility traversal in one place. A reliable cached result exits early.
fn diffuseAtHit(hit:HitInfo,numLights:u32,punctual:bool,receiver:vec3f,ray:vec3f,sun:vec3f)->vec3f{
  let moving=qr_mobileField && (params.counts2.z&0x4000u)!=0u && hit.instanceId>0u &&
             abs(hit.transmission)<.05 && hit.metalness<.94;
  var samples:DiffuseSupport;
  var fallback=false;
  if(moving){
    samples.indirect=movingIndirect(hit);
  }else if((hit.instanceId==0u && punctual) || isInsideApertureRoom(hit.pos)){
    if((params.counts2.z&0x30000u)!=0u){
      samples=adaptiveSupport(hit);
    }else{
      samples.indirect=cachedBounce(hit.pos,hit.normal);
    }
  }else{
    let cached=queryGaussianCache(hit.pos,hit.normal);
    if(cached.w>.02){return cached.rgb*mix(1.,cacheVisibility(hit,receiver,ray),.65);}
    fallback=true;
  }

  // A cache miss uses the mapped normal for its offset, as in
  // evalDirectAtHitTextured. Other cases use the geometric normal.
  let offset=select(hit.geomNormal,hit.normal,fallback);
  let light=evalDirectWithVisibility(hit.pos,hit.normal,offset,numLights,samples.lit,samples.shadow);
  let albedo=sampleHitAlbedo(hit);
  if(fallback){
    let diff=albedo*(1.-hit.metalness);
    var result=light.diffuse*diff;
    if(params.tuning.w>.5 && hit.metalness<.98 &&
       ((params.counts2.z&0x8000u)==0u || !traceAnyHit(hit.pos+hit.geomNormal*.0004,hit.normal,.0003,120.))){
      let env=evalEnvRadianceRough(hit.normal,sun,.95)*.55;
      result+=env*diff;
    }
    return result;
  }
  let tint=mix(albedo,vec3f(1.),.04*smoothstep(.38,.75,hit.roughness));
  let value=light.diffuse+samples.indirect;
  // Preserve the separate multiplication order for moving materials.
  if(moving){return value*tint*(1.-hit.metalness);}
  return value*(tint*(1.-hit.metalness));
}
