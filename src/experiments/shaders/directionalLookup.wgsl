var<private> cedarLess:bool;
var<private> driftPair:bool; var<private> driftQuad:bool; fn driftCross(q:vec2f)->vec2f{return fract(q+vec2f(.5,.25));}  fn driftOther(q:vec2f)->vec2f{return vec2f(1.-q.x,fract(q.y+.5));} var<private> qrPrior: vec4f;
// Pure cosine, unit-gain diagnostic. Pass the ORIGINAL cosine random pair,
// independent of any grazing-ray adjustment. This is a signed additive
// correction for the fresh, linear diffuse estimate only. Never assign it
// to a reservoir weight. The field and receiver gates belong at the call site.

fn directionalRing(base: u32, ring: u32, angle: f32) -> f32 {
  // The phase puts the average offset of the eight sorted Fibonacci
  // directions at the centers of equal-probability angular cells.
  let a = 8.0 * fract(angle - f32(8u * ring) * 0.618033989) - 0.5;
  let i = u32(i32(floor(a)) & 7i);
  let j = (i + 1u) & 7u;
  let row = base + 2u * ring;
  let words = vec4u(hashMeta[row], hashMeta[row + 1u]);
  let x = unpack2x16float(words[i >> 1u])[i & 1u];
  let y = unpack2x16float(words[j >> 1u])[j & 1u];
  return mix(x, y, fract(a));
}

// Shared equal-area coordinates in each receiver's local normal frame.
// Periodic angular and clamped radial tent weights give all 64 samples the
// same integral. The stored mean includes the exact half-float quantization.
fn directionalCentered(id: u32, uDiff: vec2f) -> f32 {
  let base = params.counts.y + 1u + id * 53u;
  let info = bitcast<vec2f>(hashMeta[base + 16u]);
  let salt=id^0x93a74661u^(qrGraphSeed*0x9e3779b9u);
  let spin=f32(pcgHash(salt)>>8u)/16777216.;
  let angle = uDiff.y - spin + 0.0868810385;
  let t = clamp(8.0 * uDiff.x - 0.5, 0.0, 7.0);
  let r = u32(t);
  let a = directionalRing(base, r, angle);
  let b = directionalRing(base, min(r + 1u, 7u), angle);
  return mix(a, b, fract(t)) - info.x;
}

// The motion G-buffer provides a slot while moving. At rest a zero key can
// mean either static or movable geometry. AABB overlap alone is ambiguous.
fn directionalSlot(p: vec3f, key: f32) -> u32 {
  if (key > 0.0) { return u32(key); }
  if (qr_keepId && key==0.0) {return 0u;}
  var slot = 0u;
  for (var i = 1u; i < min(16u, params.counts2.w); i++) {
    let hi = params.instances[i].aabbMaxActive;
    if (hi.w > 0.5 && all(p <= hi.xyz + 0.0025) &&
        all(p >= params.instances[i].aabbMinRoot.xyz - 0.0025)) {
      if (slot != 0u) { return 0xffffffffu; }
      slot = i;
    }
  }
  return slot;
}

// buildMobileGrid stores eight nearby IDs per cell in the rigid frame. Only
// the inverse transform changes. Receiver positions, area, normals and links
// are refitted by the existing mobile world solve before the trace dispatch.
struct DirectionalCell {
  ids: vec4u,
  toBoundary: vec3f,
}

fn directionalCell(p: vec3f, slot: u32) -> DirectionalCell {
  // As in reflectedMobileCell, address from the tail. An optional field
  // may live between the angular table and this rigid grid.
  let base = arrayLength(&hashMeta) - 132u * (params.counts2.w - slot);
  let lo = bitcast<vec3f>(vec3u(hashMeta[base], hashMeta[base + 1u].x));
  let inv = bitcast<vec3f>(vec3u(hashMeta[base + 2u], hashMeta[base + 3u].x));
  let rest = (params.instances[slot].invMatrix * vec4f(p, 1.0)).xyz;
  let uvw = (rest - lo) * inv;
  if (any(uvw < -0.003 * inv) || any(uvw > vec3f(1.0) + 0.003 * inv)) {
    return DirectionalCell(vec4u(0xffffffffu), vec3f(0.0));
  }
  let ijk = vec3u(clamp(4.0 * uvw, vec3f(0.0), vec3f(3.0)));
  let row = base + 4u + 2u * (ijk.x + 4u * ijk.y + 16u * ijk.z);
  let edge = min(uvw, vec3f(1.0) - uvw) / inv;
  return DirectionalCell(vec4u(hashMeta[row], hashMeta[row + 1u]), edge);
}

// Near a support edge the receiving patch can see a different blocker from
// its anchors. Test distance to each tangent extent in receiver spacings.
// Transform plane normals by inverse transpose to handle rotation and scale.
// No sampled hit or ray direction enters this confidence.
fn directionalConfidence(slot: u32, edge: vec3f, n: vec3f, area: f32) -> f32 {
  let m = params.instances[slot].invMatrix;
  let axes = transpose(mat3x3f(m[0].xyz, m[1].xyz, m[2].xyz));
  var nearest = 1e20;
  for (var i = 0u; i < 3u; i++) {
    let scale = inverseSqrt(max(1e-12, dot(axes[i], axes[i])));
    if (abs(dot(n, axes[i])) * scale < 0.25) {
      nearest = min(nearest, edge[i] * scale);
    }
  }
  return smoothstep(0.0, 0.85 * sqrt(max(area, 1e-7)), nearest);
}

// Parallel-transport the query tangent by the shortest normal rotation.
// The result is a pure azimuth shift, even across the buildTBN pole switch.
// Radius and angular measure are preserved, so the decoded mean still holds.
fn directionalRotate(uv: vec2f, n: vec3f, anchor: vec3f) -> vec2f {
  let cosine = dot(n, anchor);
  if (cosine > 0.99999 && (abs(n.y) < 0.9) == (abs(anchor.y) < 0.9)) { return uv; }
  let tangent = buildTBN(n)[0];
  let destination = buildTBN(anchor);
  let t = tangent - (n + anchor) * (dot(tangent, anchor) / max(0.001, 1.0 + cosine));
  let turn = atan2(dot(t, destination[1]), dot(t, destination[0])) / TWO_PI;
  return uv + vec2f(0.0, turn);
}

fn directionalCorrection(worldPos: vec3f, geomNorm: vec3f, uDiff: vec2f, key: f32, shading: vec3f) -> vec4f {
  // Retain the four largest weights. Neither the weights nor eligibility may
  // depend on the sampled direction or on what the fresh ray hit.
  var slot = 0u;
  if (qr_mobileField && (params.counts2.z & 0x4000u) != 0u) {
    slot = directionalSlot(worldPos, key);
    if (slot >= params.counts2.w || slot >= 16u) { return vec4f(0.0); }
  }
  let moving = slot > 0u;
  let size = params.cameraPos.w;
  var mobileCell: DirectionalCell;
  var bucket = vec2u(0u, 8u);
  if (moving) {
    mobileCell = directionalCell(worldPos, slot);
  } else {
    let cell = vec3i(floor(worldPos / size));
    bucket = hashMeta[hashCell4(cell, normalBucket6(geomNorm), params.counts.y)];
  }
  var ids = vec4u(0u);
  var weights = vec4f(0.0);
  var mass = 0.0;
  for (var k = 0u; k < min(bucket.y, 24u); k++) {
    var id = 0u;
    if (moving) {
      id = (mobileCell.ids[k >> 1u] >> (16u * (k & 1u))) & 65535u;
      if (id == 65535u) { break; }
    } else {
      id = hashIndices[bucket.x + k];
    }
    let g = gaussians[id];if(g.emissiveId.w<0.){continue;}
    let n = g.normalRgh.xyz;
    let delta = g.posArea.xyz - worldPos;
    let d2 = dot(delta, delta);
    let cosine = dot(geomNorm, n);
    let depth = max(abs(dot(geomNorm, delta)), abs(dot(n, delta)));
    var w = 0.0;
    if (moving) {
      // Follow curvature while rejecting a nearly parallel adjacent surface.
      let area = max(1e-7, g.posArea.w);
      if (cosine <= 0.8 || d2 >= 4.0 * area ||
          depth > min(0.003, 0.015 * sqrt(area)) + sqrt(max(0.0, 0.72 * (1.0 - cosine) * d2))) { continue; }
      w = mobileWeight(g, worldPos, geomNorm);
    } else {
      if (d2 >= size * size || cosine < 0.81 ||
          (depth > min(0.035 * size, 0.012) && (cosine>.9999 ||
            abs(dot(geomNorm+n,delta)) > min(.005,.027*size) ||
            depth*depth > .70*(1.-cosine)*d2)) ||
          dot(g.emissiveId.xyz, g.emissiveId.xyz) > 0.02) { continue; }
      let radius2 = max(0.0001, min(size * size, 4.0 * g.posArea.w));
      let taper = max(0.0, 1.0 - d2 / radius2);
      w = taper * taper;
    }
    mass += w;
    if (w <= weights.w) { continue; }
    if (w > weights.x) {
      weights = vec4f(w, weights.xyz);
      ids = vec4u(id, ids.xyz);
    } else if (w > weights.y) {
      weights = vec4f(weights.x, w, weights.yz);
      ids = vec4u(ids.x, id, ids.yz);
    } else if (w > weights.z) {
      weights = vec4f(weights.xy, w, weights.z);
      ids = vec4u(ids.xy, id, ids.z);
    } else {
      weights.w = w;
      ids.w = id;
    }
  }

  if(mass<.02){return vec4f(0.);}
  let mixed=(params.counts2.z&1u)!=0u && params.transBounds.y>1.5;
  if(params.transBounds.w==0. && (mixed || abs(params.transBounds.x-1.)<.001) && abs(params.tuning.x-1.)<.001){
    var mean=vec3f(0.);
    var second=0.;
    var centroid=vec3f(0.);
    for(var k=0u;k<4u;k++){
      if(weights[k]<=0.){break;}
      let g=gaussians[ids[k]];
      let energy=g.indirectSu.xyz;
      let y=dot(energy,vec3f(.2126,.7152,.0722));
      mean+=energy*weights[k];
      second+=y*y*weights[k];
      centroid+=(g.posArea.xyz-worldPos)*weights[k];
    }
    let total=dot(weights,vec4f(1.));
    let rgb=mean/total;
    let y=dot(rgb,vec3f(.2126,.7152,.0722));
    let spread=sqrt(max(second/total-y*y,0.))/max(.02,y);
    let shift=length(centroid)/(total*sqrt(max(gaussians[ids.x].posArea.w,.0001)));
    let confidence=smoothstep(.02,.45,mass)*(1.-smoothstep(.65,1.7,shift));
    let evidenceVec=vec4f(min(mass,4.),min(shift,2.),min(spread,1.),select(-1.,1.,moving));
    let features=max(vec4f(0.),evidenceVec*mat4x4f(vec4f(4.67338502e-1,7.67020226e-1,5.99445438e+0,-1.28179288e+0),vec4f(-5.49145699e-1,-1.63743520e+0,4.37159568e-1,-1.04922926e+0),vec4f(1.29065827e-1,-3.12383115e-1,-1.74919534e+0,7.30161905e-1),vec4f(-3.65755171e-1,-1.14257848e+0,2.45176005e+0,4.12419558e-1))+vec4f(-2.54690266e+0,1.65392983e+0,1.46041453e-1,1.03307080e+0));
    let neural=saturate(dot(features,vec4f(-2.10390955e-1,-4.34823155e-1,8.25494975e-2,9.34048891e-2))+8.25321138e-1);
    let trust=select(neural,neural*.5*(1.-smoothstep(.08,.30,spread)),mixed);
    qrPrior=vec4f(rgb,trust);
    cedarLess=driftQuad && !cedarBonus && trust>=0.72;
    if(trust>=.96){return vec4f(0.,0.,0.,.125);}
  }
  if(mass<select(.25,.05,moving)){return vec4f(0.);}

  var diff = 0.0;
  var meanNormal = vec3f(0.0);
  for (var k = 0u; k < 4u; k++) {
    if (weights[k] <= 0.0) { break; }
    var uv = uDiff;
    if (moving) {
      let anchor = gaussians[ids[k]].normalRgh.xyz;
      uv = directionalRotate(uv, shading, anchor);
      if (qr_guardContact) { meanNormal += anchor * weights[k]; }
    }

  var cv=directionalCentered(ids[k],uv);
  if(driftPair){cv=.5*(cv+directionalCentered(ids[k],driftOther(uv)));}
  if(driftQuad && !cedarLess){
    let rotated=driftCross(uv);
    cv=.5*cv+.25*(directionalCentered(ids[k],rotated)+directionalCentered(ids[k],driftOther(rotated)));
  }

    if(cedarBonus && driftQuad){
      let last=fract(uv+vec2f(.25,.125));
      let pair=directionalCentered(ids[k],last)+directionalCentered(ids[k],driftOther(last));
      cv=(4.*cv+pair)*(1./6.);
    }
    diff+=weights[k]*cv;
  }
  if (qr_guardContact && moving) {
    let n = meanNormal / dot(weights, vec4f(1.0));
    diff *= directionalConfidence(slot, mobileCell.toBoundary, n, gaussians[ids.x].posArea.w);
  }
  // Frozen on independent training rays in tools/gpu/directionalStudy.mjs.
  let beta = vec3f(1.284334, 1.080941, 0.901309);
  // An exactly representable alpha increment distinguishes supported sites
  // even when the sampled correction itself happens to be zero.
  return vec4f(-beta * (diff / dot(weights, vec4f(1.0))), 0.125);
}

// Each rigid grid is indexed in object space. Geometry events refit the
// actual world links before this dispatch. A missing guide never rejects a ray.
fn mobileSkyMoment(p:vec3f,n:vec3f,slot:u32)->vec4f{
  if((params.counts2.z&0x4000u)==0u || slot>=params.counts2.w || slot>=16u){return vec4f(0.);}
  let cell=directionalCell(p,slot);
  var sum=vec4f(0.);
  var mass=0.;
  for(var k=0u;k<8u;k++){
    let id=(cell.ids[k>>1u]>>(16u*(k&1u)))&65535u;
    if(id==65535u){break;}
    let g=gaussians[id];
    let w=mobileWeight(g,p,n);
    if(w<=0.){continue;}
    sum+=w*loadSkyMoment(id);
    mass+=w;
  }
  if(mass<.01){return vec4f(0.);}
  return sum/mass;
}
