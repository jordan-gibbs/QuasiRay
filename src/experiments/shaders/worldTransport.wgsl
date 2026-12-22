// Shared with updateSurfelCache. One 64-lane group represents a receiver.
// Geometry is baked once on this device. All lighting, including sky colour,
// remains live. A swept prop can reveal the exact static link underneath it.
struct WorldLink {
  fixed: u32,
  reach: f32,
  activeId: u32,
  distance: f32,

};
struct EdgePage {
  path:array<WorldLink,64>,
  relay:array<u32,64>,
};
@group(0) @binding(12) var<storage, read_write> pages:array<EdgePage>;
// Light which enters a receiver through the sky and endpoints without a
// stationary receiver. It stays constant over the inner bounce iterations.
@group(0) @binding(13) var<storage, read_write> boundary: array<vec4f>;
const OPEN_SKY = 0xffffffffu;
const UNMAPPED = 0x80000000u;
const LIGHT_HIT = 0xfffffffeu;
const METAL_ENDPOINT=0xc0000000u;
fn hasRelay(id:u32)->bool{return (id&0xf0000000u)==METAL_ENDPOINT;}

fn linkDirection(receiver: u32, lane: u32, n: vec3f) -> vec3f {
  // Cosine-weighted spherical Fibonacci points. Hashed azimuth prevents
  // adjacent samples lining up on every other window mullion.
  let turn = f32(pcgHash(receiver ^ 0x93a74661u ^ (qrGraphSeed * 0x9e3779b9u)) >> 8u) / 16777216.0;
  return sampleCosineHemisphere(vec2f((f32(lane)+0.5)/64.0, fract(f32(lane)*0.618033989+turn)), n);
}


fn relayNormal(id:u32,d:vec3f)->vec3f{
  let inst=(id>>24u)&15u;
  var n=triShade[id&0xffffffu].normalRgh.xyz;
  if(inst!=0u){n=(transpose(params.instances[inst].invMatrix)*vec4f(n,0.)).xyz;}
  n=normalize(n);
  return select(n,-n,dot(d,n)>0.);
}
fn relayRay(id:u32,d:vec3f,key:u32)->vec3f{
  let n=relayNormal(id,d);
  return reflect(d,n);
}
fn relayEncode(id:u32,origin:vec3f,d:vec3f,lengthToHit:f32,key:u32)->u32{
  if(!hasRelay(id)){return 0u;}
  let n=relayNormal(id,d);
  let dir=relayRay(id,d,key);
  let at=origin+d*lengthToHit+n*.002;
  let hit=traceSegment(at,dir,.0005,120.,0u,params.tlasCfg.x);
  var recipient=65535u;
  if(hit.hit){
    if(abs(hit.transmission)>.05 || dot(hit.emissive,hit.emissive)>.02){return 0u;}
    if(hit.instanceId==0u){
      recipient=receiverAt(hit);
    }else if(qr_mobileField && (params.transport.x>>8u)>0u){
      let ids=mobileCandidates(hit.triIdx,hit.pos,hit.instanceId,params.tlasCfg.x);
      var best=0.;
      for(var i=0u;i<4u;i++){
        if(ids[i]>=params.counts.x){continue;}
        let w=mobileWeight(gaussiansIn[ids[i]],hit.pos,hit.normal);
        if(w>best){best=w;recipient=ids[i];}
      }
    }
    if(recipient>=params.counts.x){return 0u;}
  }
  let surf=triShade[id&0xffffffu];
  let c=clamp(1.+dot(n,d),0.,1.);
  let f=mix(surf.albedoMet.rgb,vec3f(1.),c*c*c*c*c)*surf.albedoMet.w;
  let tint=vec3u(round(31.*clamp(f,vec3f(0.),vec3f(1.))));
  return (tint.z<<26u)|(tint.y<<21u)|(tint.x<<16u)|recipient;
}
fn relayTint(code:u32)->vec3f{
  return vec3f((vec3u(code)>>vec3u(16u,21u,26u))&vec3u(31u))*(1./31.);
}
fn relayValue(key:u32)->vec3f{
  let code=pages[key>>6u].relay[key&63u];
  let id=code&65535u;
  if(code==0u || id>=params.counts.x){return vec3f(0.);}
  return relayTint(code)*min(gaussiansIn[id].radCount.xyz,vec3f(36.));
}
fn receiverAt(hit: HitInfo) -> u32 {
  if(hit.transmission>.05){return UNMAPPED|hit.triIdx;}
  if(hit.metalness>.5 && abs(hit.transmission)<.05 && hit.atlasIdx<0.){return METAL_ENDPOINT | hit.triIdx;}
  let cellSize = params.tuning.x;
  let cell = vec3i(floor(hit.pos / cellSize));
  let bucket = hashMeta[hashCell4(cell, normalBucket6(hit.normal), params.counts.z)];
  var best = cellSize * cellSize;
  var found = UNMAPPED | hit.triIdx;
  for (var j = 0u; j < min(bucket.y, 64u); j++) {
    let id = hashIndices[bucket.x + j];
    let g = gaussiansIn[id];
    let n = g.normalRgh.xyz;
    let d = g.posArea.xyz - hit.pos;
    let d2 = dot(d, d);
    if (d2 >= best || dot(hit.normal,n) < 0.80 ||
        max(abs(dot(d,n)), abs(dot(d,hit.normal))) > min(cellSize * 0.045, 0.018)+sqrt(d2)*sqrt(max(0.,.5*(1.-dot(n,hit.normal)))) ||
        dot(g.emissiveId.xyz,g.emissiveId.xyz) > 0.02) { continue; }
    found = id;
    best = d2;
  }

  if(found>=params.counts.x){
    let offset=fract(hit.pos/cellSize);
    for(var i=0u;i<6u;i++){
       let axis=i/2u;
       let side=(i&1u)!=0u;
       let dist=select(offset[axis],1.-offset[axis],side)*cellSize;
       if(dist*dist>=best){continue;}
       var other=cell;
       other[axis]+=select(-1,1,side);
         let neighbor = hashMeta[hashCell4(other, normalBucket6(hit.normal), params.counts.z)];
  for (var j = 0u; j < min(neighbor.y, 64u); j++) {
    let id = hashIndices[neighbor.x + j];
    let g = gaussiansIn[id];
    let n = g.normalRgh.xyz;
    let d = g.posArea.xyz - hit.pos;
    let d2 = dot(d, d);
    if (d2 >= best || dot(hit.normal,n) < 0.80 ||
        max(abs(dot(d,n)), abs(dot(d,hit.normal))) > min(cellSize * 0.045, 0.018)+sqrt(d2)*sqrt(max(0.,.5*(1.-dot(n,hit.normal)))) ||
        dot(g.emissiveId.xyz,g.emissiveId.xyz) > 0.02) { continue; }
    found = id;
    best = d2;
  }

    }
  }
  return found;
}

@compute @workgroup_size(64)
fn bakeWorld(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
  let idx = group.x;
  let g = gaussiansIn[idx];
  let dir = linkDirection(idx, lane, g.normalRgh.xyz);
  let origin = g.posArea.xyz + 0.002 * g.normalRgh.xyz;
  let hit = traceSegment(origin, dir, 0.0005, 120.0, 0u, 1u);
  var id = OPEN_SKY;
  if (hit.hit) {
    id = LIGHT_HIT;
    if (dot(hit.emissive,hit.emissive) < 0.02) { id = receiverAt(hit); }
  }

   let stationary=idx<params.counts.x-(params.transport.x>>8u);
   let blocked=stationary && hit.hit && !hit.isFrontFace && abs(hit.transmission)<.05;
   pages[idx].path[lane]=WorldLink(id,select(hit.t,-hit.t,blocked),id,hit.t);
  if(hasRelay(id)){pages[idx].relay[lane]=relayEncode(id,origin,dir,hit.t,idx*64u+lane);}
}

// A single nearby ray is insufficient. A receiver is excluded from
// interpolation only if the existing 52-of-64 vote confirms coverage.
fn activeDistance(t:f32,hit:bool,front:bool,transmission:f32,area:f32)->f32{
  let covered=hit && abs(transmission)<.05 && (!front || t*t<=.01*area);
  return select(t,-t,covered);
}

@compute @workgroup_size(64)
fn refitWorld(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
  let idx = group.x;
  let key = idx*64u+lane;
  let g = gaussiansIn[idx];
  let dir = linkDirection(idx, lane, g.normalRgh.xyz);
  let origin = g.posArea.xyz + 0.002 * g.normalRgh.xyz;
  var link = pages[key>>6u].path[key&63u];link.distance=abs(link.distance);link.reach=abs(link.reach);
  let overlay = (params.transport.y & 1u) == 0u;
  // The rest-pose trailer records which rigid instance owns this receiver.
  // An unchanged owner still needs the same blocker test as a static one.
  var movingOrigin = false;
  if (overlay && qr_mobileField && idx >= params.counts.x - (params.transport.x>>8u)) {
    let row = arrayLength(&hashIndices)-4u-8u*(params.counts.x-idx);
    let slot = hashIndices[row+3u];
    movingOrigin = ((params.transport.y>>1u) & (1u<<slot)) != 0u;
  }
  if (movingOrigin) {
    // The receiver itself moved, so its old static segment is no longer
    // valid. Only the tail needs a new static query. The static prefix
    // continues to use the swept-bounds test below.
    let ray=traceSegment(origin,dir,0.0005,120.0,0u,1u);
    var fixed=OPEN_SKY;
    if (ray.hit) {
      fixed=LIGHT_HIT;
      if(dot(ray.emissive,ray.emissive)<0.02){fixed=receiverAt(ray);}
    }
    link.fixed=fixed;
    link.reach=ray.t;
    pages[key>>6u].path[key&63u].fixed=fixed;
    pages[key>>6u].path[key&63u].reach=ray.t;
  }
  if (!movingOrigin && overlay &&
      intersectAABB(origin, safeInvDir(dir), 0.0005, link.reach,
                    params.dirtyMin.xyz, params.dirtyMax.xyz) >= link.reach) {
    if(!hasRelay(link.activeId)){return;}
    let at=origin+dir*link.distance+relayNormal(link.activeId,dir)*.002;
    let d=relayRay(link.activeId,dir,key);
    if(intersectAABB(at,safeInvDir(d),.0005,120.,params.dirtyMin.xyz,params.dirtyMax.xyz)>=120.){return;}
    // Only a reflected segment can have changed.
    pages[idx].relay[lane]=relayEncode(link.activeId,origin,dir,link.distance,key);
    return;
  }
  // A moved blocker can reveal a second moving instance. Intersect all
  // active props on affected segments, never the static triangle tree.
  let hit = traceSegment(origin, dir, 0.0005, link.reach, 1u, params.tlasCfg.x);
  var id = link.fixed;
  if (hit.hit) {
    id = UNMAPPED | (hit.instanceId << 24u) | hit.triIdx;
    if(hit.metalness>.5 && abs(hit.transmission)<.05 && hit.atlasIdx<0.){id|=METAL_ENDPOINT;}
    if(qr_mobileField && (params.transport.x>>8u)>0u && abs(hit.transmission)<0.05 && !(hit.metalness>.5 && abs(hit.transmission)<.05 && hit.atlasIdx<0.)) {
      let ids=mobileCandidates(hit.triIdx,hit.pos,hit.instanceId,params.tlasCfg.x);
      var best=0.0;
      for(var i=0u;i<4u;i++){
        if(ids[i]==OPEN_SKY || ids[i]==idx){continue;}
        let w=mobileWeight(gaussiansIn[ids[i]],hit.pos,hit.normal);
        if(w>best){best=w;id=ids[i];}
      }
    }
    if (dot(hit.emissive,hit.emissive) >= 0.02) { id = LIGHT_HIT; }
  }
  pages[key>>6u].path[key&63u].activeId = id;
  pages[key>>6u].path[key&63u].distance = activeDistance(hit.t,hit.hit,hit.isFrontFace,hit.transmission,g.posArea.w);
  if(hasRelay(id)){pages[key>>6u].relay[key&63u]=relayEncode(id,origin,dir,hit.t,key);}
}

// One hard-test bit per source and world segment. Since the existing
// boundary buffer stores vec4f, pair lanes i / i+32 into exact 16-bit
// integers. Eight owners per receiver load and store whole vectors.
// Distinct lanes must never write components of the same storage vector.
var<workgroup> previousMasks: array<vec4u,8>;
var<workgroup> computedMasks: array<u32,64>;

fn loadEndpointMask(idx:u32,lane:u32,keep:u32)->u32 {
  if (lane < 8u && keep != 0u) {
    previousMasks[lane] = vec4u(boundary[params.counts.x+8u*idx+lane]);
  }
  workgroupBarrier();
  if (keep == 0u) { return 0u; }
  let pair = previousMasks[lane & 7u][(lane>>3u) & 3u];
  return keep & (pair >> ((lane>>5u)*8u));
}

// The existing reduction's first barrier makes all 64 new masks visible
// before the owners store them. Only these same owners read storage above.
fn saveEndpointMask(idx:u32,lane:u32) {
  let lo = vec4u(computedMasks[lane],computedMasks[lane+8u],
                 computedMasks[lane+16u],computedMasks[lane+24u]);
  let hi = vec4u(computedMasks[lane+32u],computedMasks[lane+40u],
                 computedMasks[lane+48u],computedMasks[lane+56u]);
  boundary[params.counts.x+8u*idx+lane] = vec4f(lo | (hi << vec4u(8u)));
}

// A dynamic or unsupported hit has no stationary receiver. Resolve its
// actual triangle's light instead of returning sky or a historical texel.

fn returnBeam(v:vec3f,n:vec3f,l:vec3f,nl:f32,r:f32,disk:f32,tint:vec3f)->vec3f{
  // GGX D times the correlated Smith visibility term. Convolve with
  // the emitter radius and the angular footprint of a transport sample.
  let nv=max(.001,dot(n,v));
  let h=normalize(v+l);
  let nh=clamp(dot(n,h),0.,1.);
  let vh=clamp(dot(v,h),0.,1.);
  let ht=1.-vh;
  let fresnel=mix(tint,vec3f(1.),ht*ht*ht*ht*ht);
  let a2=min(1.,r*r*r*r+.25*disk*disk+.05);
  let e=1.-nh*nh*(1.-a2);
  let g=nl*sqrt(a2+(1.-a2)*nv*nv)+nv*sqrt(a2+(1.-a2)*nl*nl);
  return fresnel*(INV_PI*a2*.5/max(1.e-8,e*e*g));
}
fn liveEnd(id: u32, p: vec3f, ray: vec3f, keep:u32, blocked:ptr<function,u32>) -> vec3f {
  let surface = triShade[id & 0x00ffffffu];
  let inst = (id >> 24u) & 15u;
  var n = surface.normalRgh.xyz;
  if (inst > 0u) {
    n = normalize((transpose(params.instances[inst].invMatrix) * vec4f(n,0.0)).xyz);
  }
  if (dot(n,ray)>0.0) { n = -n; }
  var direct = vec3f(0.0);
  var beam=vec3f(0.);
  for (var i = 0u; i < min(params.counts.y, 8u); i++) {
    let light = params.lights[i];
    let directional = light.posType.w > 0.5;
    let toLight = select(light.posType.xyz - p, light.posType.xyz, directional);
    let r2 = max(1e-5,dot(toLight,toLight));
    let l = toLight * inverseSqrt(r2);
    var cosine = dot(l,n);
    if (light.posType.w < -0.5) { cosine *= rectCosine(params.rects[i],l); }
    if (cosine <= 0.0) { continue; }
    // This endpoint uses the exact center of a rectangle, unlike the
    // stochastic rectangular source in Pass 1. Keep the original cosine,
    // transmission and radiance arithmetic, caching only the binary test.
    let bit=1u<<i;
    // Validate the second segment independently. A prop can cast a new
    // shadow even when it missed the receiver-to-endpoint segment.
    var reuse = qr_fastGather && (keep&bit)!=0u;
    if (reuse && params.transport.y>1u) {
      let end=select(sqrt(r2)-0.01,140.0,directional);
      if (intersectAABB(p+0.002*n,safeInvDir(l),0.0005,end,params.dirtyMin.xyz,params.dirtyMax.xyz)<end) {
        reuse=false;
        *blocked &= ~bit;
      }
    }
    if (reuse) {
      if (((*blocked)&bit)!=0u) { continue; }
    } else if (surfelShadow(p + 0.002*n, l, 0.0005, select(sqrt(r2)-0.01,140.0,directional)) == 1u) {
      if (qr_fastGather) { *blocked |= bit; }
      continue;
    }
    let incoming=light.colorInt.xyz * (cosine / select(max(r2,0.08),1.0,directional));
    direct+=incoming;
    if(surface.albedoMet.w>.5 && abs(surface.emissiveTrans.w)<.05 && surface.uv2Meta.z<0.){
      let disk=light.colorInt.w*select(inverseSqrt(r2),1.,directional);
      beam+=incoming*returnBeam(-ray,n,l,dot(n,l),surface.normalRgh.w,disk,surface.albedoMet.xyz)*surface.albedoMet.w;
    }
  }
  return beam + direct * INV_PI * mix(surface.albedoMet.xyz,vec3f(1.),.04*smoothstep(.38,.75,surface.normalRgh.w)) * (1.0-surface.albedoMet.w) *
    (1.0-clamp(surface.emissiveTrans.w,0.0,1.0));
}


fn passBoundary(hitId:u32,at:vec3f,direction:vec3f)->vec3f {
  var p=at;
  var ray=direction;
  var id=hitId;
  var throughput=vec3f(1.);
  var medium=1.;
  var sigma=vec3f(0.);
  for(var i=0u;i<4u;i++){
    let idx=id&0x00ffffffu;
    let inst=(id>>24u)&15u;
    let tri=triGeom[idx];
    let shade=triShade[idx];
    var n=shade.normalRgh.xyz;
    if(inst>0u){ n=normalize((transpose(params.instances[inst].invMatrix)*vec4f(n,0.)).xyz); }
    let entry=dot(n,ray)<0.;
    n=select(-n,n,entry);
    let next=select(1.,max(tri.v0.w,1.),entry);
    let eta=medium/next;
    let turn=refract(ray,n,eta);
    let tir=dot(turn,turn)<.5;
    let f=(next-medium)/(next+medium);
    if(tir){
      ray=reflect(ray,n);
    }else{
      let c=select(dot(-n,ray),dot(-n,turn),eta>1.);
      throughput*=(1.-f*f)*(1.-pow(max(0.,1.-c),5.))*clamp(shade.emissiveTrans.w,0.,1.);
      sigma=vec3f(0.);
      if(entry && tri.e1.w>0. && tri.e1.w<1000.){
        sigma=-log(clamp(shade.albedoMet.xyz,vec3f(.0001),vec3f(1.)))/tri.e1.w;
      }else if(entry){ throughput*=clamp(shade.albedoMet.xyz,vec3f(0.),vec3f(1.)); }
      ray=turn;
      medium=next;
    }
    let h=traceSegment(p+n*select(-.0002,.0002,tir),ray,.0001,120.,0u,params.tlasCfg.x);
    if(!h.hit){return throughput*linkSky(ray);}
    throughput*=exp(-sigma*h.t);
    p=h.pos;
    id=UNMAPPED|(h.instanceId<<24u)|h.triIdx;
    if(h.transmission<=.05){
      var block=0u;
      return throughput*(h.emissive+liveEnd(id,p,ray,0u,&block));
    }
  }
  return vec3f(0.);
}

fn linkSky(dir: vec3f) -> vec3f {
  if (params.tuning.w > 0.5) {
    return min(textureSampleLevel(envTex, envSampler, dirToEquirectUV(dir), 2.0).rgb *
               max(params.skyColor.w,0.002), vec3f(36.0));
  }
  if (params.tuning.z <= 0.001) { return vec3f(0.0); }
  var sun = normalize(vec3f(0.3,0.9,0.3));
  if (params.counts.y > 0u && params.lights[0].posType.w > 0.5) { sun = normalize(params.lights[0].posType.xyz); }
  return evalPhysicalSky(dir,sun,params.skyColor.xyz,params.tuning.z);
}

var<workgroup> incident: array<vec4f,64>;

var<workgroup> lostLight:array<vec3f,64>;
var<workgroup> reliability: array<vec2f,64>;
fn missingSlot(i:u32)->u32{return arrayLength(&boundary)-params.counts.x+i;}
var<workgroup> fixedTerms: array<vec4f,64>;
// A fixed number of directions represents a wider footprint at range.
// Normalize by local sample spacing and stop tracing outside support.
fn siteSunWeight(distanceToSite:f32,area:f32)->f32{
  let reach=distanceToSite*inverseSqrt(max(1.e-7,area));
  // Limit the direct correction to 30% at contact. A nearby link
  // may resolve a missed blocker. Longer rays represent a much wider
  // patch of the scene, so let the shared solve dominate there.
  return .25*(1.-smoothstep(.15,1.75,reach))+.05*(1.-smoothstep(1.,3.,reach));
}
fn siteSunDelta(receiver:Gaussian,endpoint:vec3f)->vec3f{
  if(params.counts.y==0u){return vec3f(0.);}
  let sun=params.lights[0];
  if(sun.posType.w<.5){return vec3f(0.);}
  let n=receiver.normalRgh.xyz;
  let lightDir=normalize(sun.posType.xyz);
  let cosine=dot(n,lightDir);
  if(cosine<=.001 || receiver.albedoMet.w>=1.){return vec3f(0.);}
  let rho=mix(receiver.albedoMet.rgb,vec3f(1.),.04*smoothstep(.38,.75,receiver.normalRgh.w))*(1.-receiver.albedoMet.w);
  let direct=max(vec3f(0.),receiver.radCount.rgb-receiver.indirectSu.rgb*rho-receiver.emissiveId.rgb);
  let available=min(vec3f(36.),rho*sun.colorInt.rgb*(cosine*INV_PI));
  // The stable source pass records 1 for a blocker, 2 for clear and
  // 4 for a traversed transmission. It treats 2 and 4 as visible.
  let live=surfelShadow(endpoint+.002*n,lightDir,.0005,140.)!=1u;
  var stored=min(available,direct);
  if(params.counts.y>1u || params.counts2.x>0u || params.counts2.w>0u){
    // Isolate the sun when the site also carries other light. Reuse
    // the source pass's origin and minimum distance for the comparison.
    let state=surfelShadow(receiver.posArea.xyz+.008*n,lightDir,.004,140.);
    if(state==1u){stored=vec3f(0.);}
  }
  // Only the visibility difference is fixed through propagation. The rest
  // of the incoming energy is still read from the graph on every bounce.
  return select(vec3f(0.),available,live)-stored;
}
@compute @workgroup_size(64)
fn gatherWorld(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
  let idx = group.x;

   var link=pages[idx].path[lane];
   let back=link.reach<0.;let covered=link.distance<0.;
   link.distance=abs(link.distance);
   link.reach=abs(link.reach);
  let flags=bitcast<u32>(params.visit.hi.w);
  let keep=(flags>>16u)&255u;
  let publish=qr_fastGather && (flags & (1u<<24u))!=0u;
  var blocked=0u;
  if (qr_fastGather) { blocked=loadEndpointMask(idx,lane,keep); }
  let id = link.activeId;
  let g = gaussiansIn[idx];
  var rgb = vec3f(0.0);
  var unresolved = 0.0;
  let firstMobile=params.counts.x-(params.transport.x>>8u);
  var d=vec3f(0.);
  if(id>=params.counts.x || idx>=firstMobile){d=linkDirection(idx,lane,g.normalRgh.xyz);}
  var correction=vec3f(0.);
  lostLight[lane]=vec3f(0.);
  if (id < params.counts.x) {
    rgb = gaussiansIn[id].radCount.xyz;
    if(idx>=firstMobile){
      let trust=siteSunWeight(link.distance,g.posArea.w);
      if(trust>0.){
        let endpoint=g.posArea.xyz+.002*g.normalRgh.xyz+link.distance*d;
        correction=trust*siteSunDelta(gaussiansIn[id],endpoint);
        rgb+=correction;
      }
    }
  } else if (id != LIGHT_HIT) {

    if (id == OPEN_SKY) {
      rgb = linkSky(d);
    } else {
      unresolved = 1.0;
      let surface = triShade[id & 0x00ffffffu];
      let tint=mix(surface.albedoMet.xyz,vec3f(1.),.04*smoothstep(.38,.75,surface.normalRgh.w));
      if(surface.uv2Meta.z<0.){lostLight[lane]=clamp(tint*(1.-surface.albedoMet.w)*(1.-abs(surface.emissiveTrans.w)),vec3f(0.),vec3f(1.));}
      let origin=g.posArea.xyz + 0.002*g.normalRgh.xyz;
      var reusable=keep;
      if (qr_fastGather && keep!=0u && params.transport.y>1u) {
        // A newly uncovered endpoint has no valid visibility, even if
        // the segment from it to the emitter misses the moving object.
        if (idx>=params.counts.x-(params.transport.x>>8u) || id!=link.fixed ||
            intersectAABB(origin,safeInvDir(d),0.0005,link.reach,
                          params.dirtyMin.xyz,params.dirtyMax.xyz)<link.reach) {
          reusable=0u;
          blocked=0u;
        }
      }

      if(triShade[id&0x00ffffffu].emissiveTrans.w>.05){
        rgb=passBoundary(id,origin+d*link.distance,d);
        blocked=0u;
      }else{
        rgb = liveEnd(id,origin + d*link.distance,d,reusable,&blocked);
      }
      if(hasRelay(id) && (pages[idx].relay[lane]&65535u)==65535u){
        rgb+=relayTint(pages[idx].relay[lane])*linkSky(relayRay(id,d,idx*64u+lane));
      }
    }
  }
  rgb = clamp(rgb,vec3f(0.0),vec3f(36.0));
  let constantTerm=rgb;
  if(hasRelay(id)){rgb+=relayValue(idx*64u+lane);}
  if (qr_dirTable) { storeDirectionalGather(idx, lane, rgb); }
  let y = luma(rgb);
  // Match the renderer's unscaled environment-NEE share. A flat half
  // weight would over-brighten surfaces that see most of the sky.
  var envNee = 0.0;
  let integral = bitcast<f32>(params.transport.z);
  if (id == OPEN_SKY && integral > 0.00001) {
    let pEnv = y / (max(0.002,params.skyColor.w) * integral);
    let pCos = sqrt(1.0 - (f32(lane)+0.5)/64.0) * INV_PI;
    envNee = y * pEnv / max(pEnv+pCos,0.00001);
  }
  incident[lane] = vec4f(rgb,envNee);
  let closeHit=id!=OPEN_SKY && id!=LIGHT_HIT && link.distance*link.distance<=g.posArea.w;
   reliability[lane] = vec2f(unresolved+select(0.,128.,closeHit)+select(0.,16384.,back), y*y);
  fixedTerms[lane] = vec4f(select(correction,constantTerm,id >= params.counts.x),select(0.,1.,covered));
  if (publish) { computedMasks[lane]=blocked; }
  for (var offset = 32u; offset > 0u; offset >>= 1u) {
    workgroupBarrier();
    if (lane < offset) {
      incident[lane] += incident[lane+offset];
      if (publish && offset==8u) { saveEndpointMask(idx,lane); }
      reliability[lane] += reliability[lane+offset];
      lostLight[lane]+=lostLight[lane+offset];
      fixedTerms[lane] += fixedTerms[lane+offset];
    }
  }
  if (lane == 0u) {
    let mean = incident[0] / 64.0;
    boundary[idx] = vec4f(fixedTerms[0].xyz / 64.0,mean.w);
    let tally=u32(reliability[0].x);
     let quality = vec2f(f32(tally&127u),reliability[0].y) / 64.;
     let enclosure=smoothstep(.50,.94,f32((tally>>7u)&127u)/64.);
    boundary[missingSlot(idx)]=vec4f(lostLight[0]/64.,quality.x);
    let energy = max(0.0001,luma(mean.xyz));
    // Reduce confidence for uncertain geometry and rare, bright sky hits.
    let relativeError = sqrt(max(0.0,quality.y-energy*energy)/64.0) / energy;
    let confidence = max(0.0,1.0 - 2.0*quality.x) * (1.0-smoothstep(0.20,0.75,relativeError*energy/(.018*enclosure+energy)));
    let albedo = mix(g.albedoMet.rgb,vec3f(1.),.04*smoothstep(.38,.75,g.normalRgh.w)) * (1.0 - g.albedoMet.w);
    let source = max(vec3f(0.0),g.radCount.xyz - g.indirectSu.xyz * albedo);
    let bounce = mean.xyz * params.tuning.y;
    var o = g;
    o.radCount = vec4f(min(source + bounce * albedo, vec3f(60.0)),g.radCount.w);
    // L0 only. The two spare channels give the primary estimator a sky
    // fraction and confidence without another screen-sized render target.
    o.indirectSu = vec4f(bounce,clamp(mean.w/energy,0.0,1.0));

    // A patch with an overwhelming fraction of back hits is likely
    // embedded in another solid. Keep its graph links for propagation,
    // but do not use it to interpolate the visible receiver's radiance.
    o.emissiveId.w=select(select(confidence,-2.-confidence,fixedTerms[0].w>=52.),-1.,(tally>>14u)>=52u);
    gaussiansOut[idx] = o;
  }
}

// The shadowed sky and unmatched-hit terms were integrated once. Additional
// bounces only need indexed reads, with no traversal or texture sampling.
fn linkedRadiance(id: u32,key:u32) -> vec3f {
  if(hasRelay(id)){return relayValue(key);}
  var rgb = vec3f(0.0);
  if (id < params.counts.x) { rgb = min(gaussiansIn[id].radCount.xyz,vec3f(36.0)); }
  return rgb;
}

fn reduceEarly(idx: u32, lane: u32, rgb: vec3f) {
  incident[lane] = vec4f(rgb,0.0);
  for (var offset = 32u; offset > 0u; offset >>= 1u) {
    workgroupBarrier();
    if (lane < offset) { incident[lane] += incident[lane+offset]; }
  }
  if (lane == 0u) {
    let g = gaussiansIn[idx];
    let term = boundary[idx];
    let mean = incident[0].xyz / 64.0 + term.xyz + boundary[missingSlot(idx)].xyz * g.indirectSu.xyz;
    let albedo = mix(g.albedoMet.rgb,vec3f(1.),.04*smoothstep(.38,.75,g.normalRgh.w)) * (1.0 - g.albedoMet.w);
    let source = max(vec3f(0.0),g.radCount.xyz - g.indirectSu.xyz * albedo);
    let bounce = mean * params.tuning.y;
    var o = g;
    o.radCount = vec4f(min(source + bounce * albedo, vec3f(60.0)),g.radCount.w);
    o.indirectSu = vec4f(bounce, clamp(term.w/max(0.0001,luma(mean)),0.0,1.0));
    gaussiansOut[idx] = o;
  }
}

@compute @workgroup_size(64)
fn propagateWorld(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
  let id = pages[group.x].path[lane].activeId;
  reduceWorld(group.x, lane, linkedRadiance(id,group.x*64u+lane));
}

fn estimateLight(current:vec3f,previous:vec3f,second:vec3f,albedo:vec3f,neighbor:f32,gain:f32,reused:bool)->vec3f{
    if(abs(1.-gain)<.00001 && !reused){
      let d=max(vec3f(0.),current-second);
      let ratio=(clamp((current-previous)/max(d,vec3f(1.e-6)),vec3f(0.),vec3f(1.))-vec3f(.36))*4.;
      let rel=min(vec3f(1.),5.*d/(vec3f(.0002)+current));
      let scale=clamp(vec3f(6.8415221758e-3)+(4.6279093623e-1)*max(vec3f(0.),vec3f(-7.4911043048e-2)+(albedo)*(2.3834873736e-1)+(vec3f(neighbor))*(2.0678548515e-1)+(albedo*neighbor)*(9.1191798449e-2)+(ratio)*(-5.7917886972e-1)+(rel)*(6.0787850618e-1)+(sqrt(rel))*(5.0988763571e-1))+(-1.5878412127e-1)*max(vec3f(0.),vec3f(-2.9966530204e-1)+(albedo)*(-5.3176883608e-2)+(vec3f(neighbor))*(-1.0763225704e-1)+(albedo*neighbor)*(-3.7006813288e-1)+(ratio)*(1.5993511677e-1)+(rel)*(-3.5645328462e-2)+(sqrt(rel))*(-2.0381124318e-1))+(3.7062940001e-1)*max(vec3f(0.),vec3f(1.3783603907e-1)+(albedo)*(1.5926843509e-2)+(vec3f(neighbor))*(6.8466186523e-2)+(albedo*neighbor)*(-1.2598232925e-1)+(ratio)*(-3.2598915696e-1)+(rel)*(6.3917130232e-1)+(sqrt(rel))*(3.2795318961e-1))+(1.8802365065e+0)*max(vec3f(0.),vec3f(2.2348004580e-1)+(albedo)*(9.1094374657e-2)+(vec3f(neighbor))*(2.0924539864e-1)+(albedo*neighbor)*(-2.8887715936e-1)+(ratio)*(2.1021237373e+0)+(rel)*(-3.6500179768e-1)+(sqrt(rel))*(-6.4355140924e-1))+(9.0169608593e-1)*max(vec3f(0.),vec3f(-6.0679799318e-1)+(albedo)*(2.3874844611e-1)+(vec3f(neighbor))*(-6.7063838243e-2)+(albedo*neighbor)*(4.5926496387e-1)+(ratio)*(-7.2864699364e-1)+(rel)*(1.2573367357e+0)+(sqrt(rel))*(-3.3040639013e-2))+(-1.5082846880e+0)*max(vec3f(0.),vec3f(-1.1141198687e-2)+(albedo)*(2.2314565256e-2)+(vec3f(neighbor))*(3.2957428694e-1)+(albedo*neighbor)*(-2.6660010219e-1)+(ratio)*(1.3536266088e+0)+(rel)*(-8.0664861202e-1)+(sqrt(rel))*(-5.3872996569e-1))+(-3.1481548212e-3)*max(vec3f(0.),vec3f(-6.5825380385e-2)+(albedo)*(8.7266847491e-2)+(vec3f(neighbor))*(-5.2750760317e-1)+(albedo*neighbor)*(-2.4036447704e-1)+(ratio)*(-1.1405580491e-1)+(rel)*(-3.1818854809e-1)+(sqrt(rel))*(-2.7945321798e-1))+(1.0880905204e-2)*max(vec3f(0.),vec3f(-3.1426337361e-1)+(albedo)*(-1.1088003218e-1)+(vec3f(neighbor))*(7.7455922961e-2)+(albedo*neighbor)*(-1.3766020536e-1)+(ratio)*(6.7906774580e-2)+(rel)*(5.7614006102e-2)+(sqrt(rel))*(-1.3852971792e-1))+(-7.3304280639e-2)*max(vec3f(0.),vec3f(-2.2040139884e-2)+(albedo)*(-1.7711310089e-1)+(vec3f(neighbor))*(8.4997922182e-2)+(albedo*neighbor)*(4.7655183822e-2)+(ratio)*(-3.1766004860e-2)+(rel)*(-2.9934331775e-1)+(sqrt(rel))*(-4.3746173382e-1))+(-1.5236516297e-1)*max(vec3f(0.),vec3f(-2.4691970646e-1)+(albedo)*(-8.0132015049e-2)+(vec3f(neighbor))*(4.3516162783e-2)+(albedo*neighbor)*(-3.0298912525e-1)+(ratio)*(1.0797860473e-1)+(rel)*(-1.6525724530e-1)+(sqrt(rel))*(-4.2708560824e-1)),vec3f(0.),vec3f(3.5));
      return current+scale*d;
    }
    let d3=previous-second;
    let d4=current-previous;

    let h0=max(vec3f(0.),albedo*(-0.606400192)+vec3f((0.470290124)*neighbor+(0.239116430)*gain+(0.00913304370)*neighbor*gain+(-0.0891537145)));
let h1=max(vec3f(0.),albedo*(0.731649578)+vec3f((-0.252824783)*neighbor+(-0.0908075124)*gain+(0.321380198)*neighbor*gain+(-0.344572663)));
let h2=max(vec3f(0.),albedo*(-0.0748202279)+vec3f((0.348175615)*neighbor+(-0.0107585024)*gain+(-0.425735444)*neighbor*gain+(-0.0590160862)));
let h3=max(vec3f(0.),albedo*(0.164731234)+vec3f((0.0981138274)*neighbor+(0.360742033)*gain+(0.751455665)*neighbor*gain+(-0.633595526)));
let h4=max(vec3f(0.),albedo*(-0.481350511)+vec3f((-0.545762479)*neighbor+(0.263793409)*gain+(0.262872845)*neighbor*gain+(0.0549566336)));
let h5=max(vec3f(0.),albedo*(0.0176724121)+vec3f((0.428825349)*neighbor+(-0.579438388)*gain+(0.420797527)*neighbor*gain+(0.181075022)));
let h6=max(vec3f(0.),albedo*(0.351821899)+vec3f((0.0713336468)*neighbor+(-0.335328370)*gain+(-0.507986844)*neighbor*gain+(-0.165338263)));
let h7=max(vec3f(0.),albedo*(-0.142866731)+vec3f((0.265781403)*neighbor+(0.124846756)*gain+(0.767773092)*neighbor*gain+(0.0214480255)));
let h8=max(vec3f(0.),albedo*(-0.423592120)+vec3f((0.0869040266)*neighbor+(-0.475743651)*gain+(-0.339566886)*neighbor*gain+(0.208542034)));
let h9=max(vec3f(0.),albedo*(-0.100008555)+vec3f((-0.246451035)*neighbor+(0.189206496)*gain+(-0.187035784)*neighbor*gain+(-0.228367642)));
let h10=max(vec3f(0.),albedo*(-0.234892800)+vec3f((0.338666677)*neighbor+(-0.370277643)*gain+(-0.192225277)*neighbor*gain+(0.0437956154)));
let h11=max(vec3f(0.),albedo*(-0.261482030)+vec3f((0.203046799)*neighbor+(0.230769008)*gain+(-0.333847106)*neighbor*gain+(0.262939245)));
    return max(vec3f(0.),current + d3*(clamp(vec3f(0.0441764928)+(-0.242706627)*h0+(-0.0642437190)*h1+(0.202093765)*h2+(0.456463039)*h3+(0.0756636783)*h4+(-0.474335462)*h5+(0.126595840)*h6+(0.127358735)*h7+(0.0878815949)*h8+(0.161634743)*h9+(-0.0574736223)*h10+(-0.172440469)*h11,vec3f(0.),vec3f(2.)))+d4*(clamp(vec3f(0.234437674)+(-0.277905464)*h0+(1.19661665)*h1+(0.203501955)*h2+(0.637378037)*h3+(1.28787494)*h4+(-0.162143916)*h5+(-0.250460863)*h6+(0.0895112455)*h7+(-0.160821244)*h8+(-0.235161737)*h9+(-0.0461893827)*h10+(-0.195184380)*h11,vec3f(0.),vec3f(2.))));
}
fn finishLight(current:vec3f,previous:vec3f,second:vec3f,albedo:vec3f,neighbor:f32,gain:f32,reused:bool)->vec3f{
  let predicted=estimateLight(current,previous,second,albedo,neighbor,gain,reused);
  if(!reused){return predicted;}
  // A warm start feeds the last prediction back into the solve. Facing
  // surfaces can exchange a residual of alternating sign for many steps.
  // Average those two iterates instead of amplifying their difference.
  // On monotone channels extrapolate by at most the last measured step.
  let step=current-previous;
  let forward=clamp(predicted,current-abs(step),current+abs(step));
  return select(forward,mix(previous,current,.5),(previous-second)*step<vec3f(0.));
}
fn reduceWorld(idx:u32,lane:u32,rgb:vec3f){
  let id=pages[idx].path[lane].activeId;
  var rho=0.;
  if(id<params.counts.x){
    let a=gaussiansIn[id].albedoMet;
    rho=dot(mix(a.rgb,vec3f(1.),.04*smoothstep(.38,.75,gaussiansIn[id].normalRgh.w)),vec3f(1./3.))*(1.-a.w);
  }
  incident[lane]=vec4f(rgb,rho);
  for(var offset=32u;offset>0u;offset>>=1u){
    workgroupBarrier();
    if(lane<offset){incident[lane]+=incident[lane+offset];}
  }
  if(lane==0u){
    let g=gaussiansIn[idx];
    let term=boundary[idx];
    let extra=boundary[missingSlot(idx)].xyz;
    let mean=incident[0].xyz/64.0+term.xyz+extra*g.indirectSu.xyz;
    let albedo=mix(g.albedoMet.rgb,vec3f(1.),.04*smoothstep(.38,.75,g.normalRgh.w))*(1.-g.albedoMet.w);
    let source=max(vec3f(0.),g.radCount.xyz-g.indirectSu.xyz*albedo);
    let base=mean*params.tuning.y;
    var bounce=base;
    if(params.tuning.y>0. && params.tuning.y<=1.){
      let reused=(bitcast<u32>(params.visit.hi.w)&0x2000000u)!=0u;
      bounce=finishLight(base,g.indirectSu.xyz,gaussiansOut[idx].indirectSu.xyz,albedo,
                         incident[0].w/64.+dot(extra,vec3f(1./3.)),params.tuning.y,reused);
    }
    var outG=g;
    outG.radCount=vec4f(min(source+bounce*albedo,vec3f(60.)),g.radCount.w);
    outG.indirectSu=vec4f(bounce,clamp(term.w/max(.0001,luma(mean)),0.,1.));
    gaussiansOut[idx]=outG;
  }
}
@compute @workgroup_size(64)
fn propagateEarly(@builtin(workgroup_id) group:vec3u, @builtin(local_invocation_index) lane:u32){
  let id=pages[group.x].path[lane].activeId;
  reduceEarly(group.x,lane,linkedRadiance(id,group.x*64u+lane));
}
