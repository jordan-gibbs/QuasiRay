var<private> cedarSupport:u32=9u;
// Identify thin surfaces missed by both the alternating sample grid
// and its axial interpolation footprint, before any rays are dispatched.
fn sedgeIsolated(p:vec2u)->bool{
  let fc=vec2i(min(p*params.counts.w,params.dims.zw-1u));
  let u=textureLoad(world,fc,0);
  if(u.w<.5){return false;}
  let face=textureLoad(geom,fc,0);
  if(dot(face.xyz,face.xyz)<.1){return false;}
  let bound=clamp(.012*length(params.cameraPos.xyz-u.xyz),.0006,.006);
  var support=0u;
  for(var k=0;k<4;k++){
    let at=vec2i(p)+vec2i(k&1,1-(k&1))*select(-1,1,k>=2);
    if(any(at<vec2i(0)) || any(at>=vec2i(params.dims.xy))){continue;}
    let q=vec2i(min(vec2u(at)*params.counts.w,params.dims.zw-1u));
    let n=textureLoad(geom,q,0);
    let r=textureLoad(world,q,0);
    if(r.w>.5 && n.w==face.w && dot(face.xyz,n.xyz)>=.95 && abs(dot(face.xyz,r.xyz-u.xyz))<=bound
       && textureLoad(albedo,q,0).w<.94 && textureLoad(extra,q,0).x<=.05){
        support++;
        if(support>=4u){cedarSupport=4u;return false;}
    }
  }
  cedarSupport=support;return textureLoad(albedo,fc,0).w<.94 && abs(textureLoad(extra,fc,0).x)<.05;
}


 fn loomPriority(q:vec2i)->bool{
   let p=textureLoad(world,q,0);
   if(p.w<.5){return false;}
   let g=textureLoad(geom,q,0);
   let scale=f32(params.counts.w)*max(.001,length(params.cameraPos.xyz-p.xyz))/f32(params.dims.w);
   let reach=1*i32(params.counts.w);
   for(var i=0;i<4;i++){
     let d=vec2i(i&1,1-(i&1))*select(-reach,reach,i>1);
     let f=clamp(q+d,vec2i(0),vec2i(params.dims.zw)-1);
     let r=textureLoad(world,f,0);
     let gn=textureLoad(geom,f,0);
     if(r.w<.5 || g.w!=gn.w || dot(gn.xyz,g.xyz)<.994 ||
         abs(dot(r.xyz-p.xyz,g.xyz))>.41*scale){return true;}
   }
   return false;
 }
// Classify each checkerboard parity separately in 32x8 tiles. Each tile
// reserves ranges in a frame-wide queue with one atomic add per category.
// New and direct-only rays grow from the front, carried and padding slots
// from the back. Every lane owns one slot, including partial border tiles.
struct ScheduleParams {
  dims: vec4<u32>,
  counts: vec4<u32>,
  counts2: vec4<u32>,
  cameraPos: vec4<f32>,
  tuning: vec4f, skyColor: vec4f, transBounds: vec4f,
  lights: array<Light,8>,
};
// Byte offsets shared with the surfel source pass. Includes each rectangle's
// half-axes and the union of both positions of every moving instance.
struct SweptBounds {
  prefix: array<vec4f,181>,
  rects: array<RectFrame,8>,
  flags: vec4u,
  lo: vec4f,
  hi: vec4f,
};
@group(0) @binding(13) var<uniform> swept: SweptBounds;

fn needsPropUpdate(p: vec3f, roughness: f32, metalness: f32) -> bool {
  if (roughness < 0.42 || metalness > 0.12) { return true; }
  let center = 0.5 * (swept.hi.xyz + swept.lo.xyz);
  let radius = length(0.5 * (swept.hi.xyz - swept.lo.xyz));
  let toProp = center - p;
  // Keep all receivers in and around the swept volume fresh. A diffuse
  // receiver beyond this neighborhood still checks every light below.
  if(qr_tempoTight){
    let gap=max(max(swept.lo.xyz-p,p-swept.hi.xyz),vec3f(0.0));
    if(length(gap)<radius+params.cameraPos.w){return true;}
  }else if (length(toProp) < radius * 2.2 + params.cameraPos.w) { return true; }
  for (var i=0u; i<min(params.counts.x,8u); i++) {
    if (mayCrossShadow(toProp,radius,p,params.lights[i],swept.rects[i])) { return true; }
  }
  return false;
}
@group(0) @binding(0) var<uniform> params: ScheduleParams;
@group(0) @binding(1) var world: texture_2d<f32>;
@group(0) @binding(2) var normal: texture_2d<f32>;
@group(0) @binding(3) var albedo: texture_2d<f32>;
@group(0) @binding(4) var extra: texture_2d<f32>;
@group(0) @binding(5) var geom: texture_2d<f32>;
@group(0) @binding(6) var velocity: texture_2d<f32>;
@group(0) @binding(7) var oldWorld: texture_2d<f32>;
@group(0) @binding(8) var oldGeom: texture_2d<f32>;
@group(0) @binding(9) var moments: texture_2d<f32>;
@group(0) @binding(10) var direct: texture_2d<f32>;
@group(0) @binding(11) var jobs: texture_storage_2d<rg32uint, write>;

@group(0) @binding(12) var<storage,read_write> counters: array<atomic<u32>,4>;
var<workgroup> baseNew: u32;
var<workgroup> baseOld: u32;
var<workgroup> fresh: atomic<u32>;
var<workgroup> directOnly: atomic<u32>;
var<workgroup> baseDirect: u32;
var<workgroup> carry: atomic<u32>;

// Zero = trace. The low 30 bits hold a validated, one-based history
// index. Bit 30 also permits reusing direct and rough specular results.
// Bit 31 marks padding outside the image.
fn history(p: vec2<u32>) -> u32 {
  let size = params.dims.xy;
  if (any(p >= size)) { return 0x80000000u; }
  let frame = params.counts.z;
  let rate = (params.counts2.z >> 16u) & 3u;
  let phase = refreshOffset(p);
  let stride = max(1u, (params.counts2.z >> 19u) & 15u);
  if ((frame + phase) % stride == 0u) { return 0u; }

  let fc = vec2<i32>(p * params.counts.w);
  let w = textureLoad(world, fc, 0);
  if(qr_responseField && w.w>=33.0 && (!qr_fieldCarry || w.w<65.0)){return 0u;}
  let drifting=qr_driftCorrection && w.w>=65.0;
  if(drifting && !qr_fluxTrial && (!qr_driftHalf || ((frame+phase)&1u)==0u)){return 0u;}
  let n = textureLoad(normal, fc, 0);
  // The camera must be stationary for at least 40 frames before a
  // dielectric can share history. Refresh scattering and refraction at
  // least once every three frames, on top of the regular tile cycle.
  let transmission = textureLoad(extra, fc, 0).x;
  let glass = transmission > 0.05;
  let scattering = transmission < -0.05;
  if (w.w < 0.5 || (!glass && textureLoad(albedo, fc, 0).w > 0.65 && n.w < 0.12)) { return 0u; }
  if (glass && (rate != 3u || (frame + phase) % 3u == 0u)) { return 0u; }
  if (scattering && (frame + phase) % 3u == 0u) { return 0u; }

  let flow = textureLoad(velocity, fc, 0);
  let motion = flow.xy * vec2<f32>(size) * vec2<f32>(-0.5, 0.5);
  let q = vec2<i32>(p) + vec2<i32>(round(motion));
  if (any(q < vec2<i32>(0)) || any(q >= vec2<i32>(size))) { return 0u; }
  let oldFc = q * i32(params.counts.w);
  let prev = textureLoad(oldWorld, oldFc, 0);
  let a = textureLoad(geom, fc, 0);
  let b = textureLoad(oldGeom, oldFc, 0);
  let delta = prev.xyz - w.xyz;
  let depth = distance(params.cameraPos.xyz, w.xyz);
  let tol = clamp(depth * 0.0015, 0.0003, 0.005);
  let radius = max(depth * 0.012, 0.001);
  if (prev.w < 0.5 || a.w != b.w || dot(a.xyz,b.xyz) < 0.76 ||
      abs(dot(delta, a.xyz)) > tol || abs(dot(delta, b.xyz)) > tol ||
      dot(delta,delta) > radius * radius) { return 0u; }
  let prop=(params.counts2.z & 0x80000000u) != 0u;
  if (qr_streaming && prop && a.w==0.0 && !glass && !scattering && n.w>=0.42 &&
      textureLoad(albedo,fc,0).w<=0.12 && dot(motion,motion)<0.0001 && flow.z<0.0001 &&
      dot(a.xyz,b.xyz)>0.98 && dot(a.xyz,n.xyz)>0.95) {
    // Only the smooth bounce can be shared across a moving shadow.
    // Always relight the immediate contact region. The full trace at the
    // head of history() bounds the lifetime of the stochastic proposal.
    let gap=max(max(swept.lo.xyz-w.xyz,w.xyz-swept.hi.xyz),vec3f(0.0));
    let halfSize=length(swept.hi.xyz-swept.lo.xyz)*0.5;
    if(length(gap)>halfSize*select(0.5,0.30,qr_receiverRate)+params.cameraPos.w){
      let seen=textureLoad(moments,q,0);
      let stable=seen.y-seen.x*seen.x<=seen.x*seen.x*8.0+0.04;
      if(stable && seen.z>=select(2.4,1.75,drifting || qr_receiverRate)){
        let prior=u32(q.y)*size.x+u32(q.x)+1u;
        // On the affected rays keep tracing direct every frame. On other
        // surfaces reuse only if the original history is well established.
        if((u32(w.w-1.0)&7u)!=0u){return prior;}
        if(drifting || seen.z>=select(4.0,1.5,qr_receiverRate)*f32(params.counts.w)){return prior|0x40000000u;}
      }
    }
  }
  if (prop &&
      (a.w != 0.0 || glass || scattering || needsPropUpdate(w.xyz,n.w,textureLoad(albedo,fc,0).w))) { return 0u; }
  let m = textureLoad(moments, q, 0);
  // Half-resolution rays represent a wider footprint. Acquire both
  // checkerboard proposals for longer before allowing their reuse.
  let pressure = (params.counts2.z >> 28u) & 7u;
  let minObservations = select(4.0,3.0,pressure >= 5u && n.w >= 0.48 &&
    !glass && !scattering && a.w == 0.0 && textureLoad(albedo,fc,0).w <= 0.12) * f32(params.counts.w);
  if (m.z < minObservations) { return 0u; }
  let variance = max(m.y - m.x * m.x, 0.0);
  let index = u32(q.y) * size.x + u32(q.x) + 1u;
  // Only after the complete surface, motion, age, gloss and swept-ray
  // checks. Even a partially visible stationary disk is unchanged here.
  // Leave the staggered full refresh at the top of history() in force.
  if(qr_paced && (params.counts2.z&0x80000000u)!=0u && dot(motion,motion)<0.0001 &&
     flow.z<0.0001 && variance<=m.x*m.x*8.0+0.04){return index|0x40000000u;}
  let moving = (params.counts2.z & 0x40000u) == 0u;
  if (glass || scattering) {
    if (a.w >= 0.0 || m.z < 10.0 || dot(a.xyz,b.xyz) < 0.97) { return 0u; }
    if (glass) {
      if (any(q != vec2<i32>(p))) { return 0u; }
      return index | 0x40000000u;
    }
    if (dot(motion,motion) > 2.25) { return 0u; }
    // Keep the moving glossy lobe on wax, skin and polished stone.
    if (moving && n.w < 0.55) { return index; }
  }
  let slow = moving && dot(motion, motion) < 2.25;
  let gloss = textureLoad(albedo, fc, 0).w > 0.35 || n.w < 0.24;
  // Only carry broad dielectric lobes on the same plane, away from
  // grazing angles. Bound the view change by the GGX lobe width and
  // stagger fresh visibility checks. Shadow boundaries still trace below.
  if (moving && n.w < 0.21) { return index; }
  if (moving && !slow) {
    if (n.w < 0.42 || textureLoad(albedo, fc, 0).w > 0.12 || abs(transmission) > 0.05 ||
        dot(a.xyz,b.xyz) < 0.985 || dot(a.xyz,n.xyz) < 0.985 ||
        dot(params.cameraPos.xyz - w.xyz, n.xyz) < depth * 0.23 ||
        flow.z > 0.25 * n.w * n.w || (phase + frame) % (3u + pressure/3u) == 0u) { return index; }
  }
  if (variance > m.x*m.x * 8.0 + 0.04 && ((frame + phase) % 5u) == 2u) { return 0u; }
  if (gloss && (frame + phase) % 3u == 1u) { return index; }
  // Stagger one low-variance update in three on static, non-glossy surfaces.
  let vis = textureLoad(direct, q, 0);
  if (!gloss && !moving && vis.a < 0.02 && (frame + phase) % 3u == 2u) {
    return index | 0x40000000u;
  }
  if (vis.a > 0.008) { return index; }
  if (any(abs(vis.rgb - round(vis.rgb)) > vec3<f32>(0.055)) ||
      any(q < vec2<i32>(1)) || any(q + vec2<i32>(1) >= vec2<i32>(size))) { return index; }
  // Fully lit and fully shadowed pixels may stagger their neighborhood
  // check under subpixel motion. Fractional visibility always updates in motion.
  if ((!moving || slow) && (frame + phase) % 3u != 0u) { return index | 0x40000000u; }
  let x = vec2<i32>(1, 0);
  let y = vec2<i32>(0, 1);
  let v = max(abs(vis.rgb - textureLoad(direct, q+x, 0).rgb), abs(vis.rgb - textureLoad(direct, q-x, 0).rgb));
  let h = max(abs(vis.rgb - textureLoad(direct, q+y, 0).rgb), abs(vis.rgb - textureLoad(direct, q-y, 0).rgb));
  if (any(max(v, h) > vec3<f32>(0.04))) { return index; }
  return index | 0x40000000u;
}

@compute @workgroup_size(16,8)
fn main(@builtin(global_invocation_id) id: vec3<u32>,
        @builtin(local_invocation_index) lane: u32) {
  let p = vec2<u32>(id.x * 2u + ((id.y ^ proposalParity(params.counts.z) ^ id.z) & 1u), id.y);
  var reuse = 0u;
  var front = false;
  if ((params.counts2.z & 0x30000u) == 0u) {
    // Same lobe threshold as evalIndirectSpecular. Only change ordering.
    // The back of the queue still traces every valid matte pixel.
    let q = vec2i(min(p * params.counts.w, params.dims.zw - 1u));
    let roughness = textureLoad(normal, q, 0).w;
    let metalness = textureLoad(albedo, q, 0).w;
    front = all(p < params.dims.xy) && (metalness > 0.12 || roughness < 0.70);
  } else {
    reuse = history(p);
    front = reuse == 0u;
  }
  var i: u32;

   if(id.z==0u && reuse==0u && all(p<params.dims.xy) && (params.counts2.z&0x2000u)!=0u && params.transBounds.w==0.){
     let coord=vec2i(min(p*params.counts.w,params.dims.zw-1u));
     let pair=loomPriority(coord);
     front=pair;
     // Bit 31 with a nonzero low word is unused. Border padding uses
     // bit 31 alone. Decode before any temporal or visibility test.
     if(!pair){reuse=0x80000001u;}
   }

 // The upper flag already identifies a fresh ray in the even queue.
 // In the odd queue it identifies a promoted fresh, full transport job.
 if(id.z==1u && reuse==0u && all(p<params.dims.xy) && qr_cosineTrial && qr_visibilityPass &&
      params.counts2.x==0u && (params.counts2.z&0x2000u)!=0u && params.transBounds.w==0.){
    let promote=sedgeIsolated(p);
    front=promote;
    if(promote){reuse=0x80000001u;}
 }

   var boost=false;
   let full=select(reuse==0u,reuse==0x80000001u,id.z!=0u);
   if(full && all(p<params.dims.xy) && qr_cosineTrial && qr_visibilityPass &&
       params.counts2.x==0u && (params.counts2.z&0x2000u)!=0u && params.transBounds.w==0.){
      let q=vec2i(min(p*params.counts.w,params.dims.zw-1u));
      if(textureLoad(albedo,q,0).w<=.12 && abs(textureLoad(extra,q,0).x)<.05 &&
         textureLoad(normal,q,0).w>.14){
         if(id.z==0u){_ = sedgeIsolated(p);}
         if(cedarSupport>=5u && cedarSupport<5u){
           // Restore the normal, interpolated checkerboard path.
           front=false;
           reuse=select(0x80000001u,0u,id.z!=0u);
         }else if(cedarSupport<=1u){
           boost=true;
           reuse=0x80000002u+id.z;
         }
      }
   }
   let primary=boost || (reuse!=0u && (reuse>>30u)==0u);
  if (primary) {
    i = atomicAdd(&directOnly, 1u);
  } else if (front) {
    i = atomicAdd(&fresh, 1u);
  } else {
    i = 127u - atomicAdd(&carry, 1u);
  }
  workgroupBarrier();
  let across = (params.dims.x + 31u) / 32u;
  if (lane == 0u) {
    baseNew = atomicAdd(&counters[id.z], atomicLoad(&fresh));
    baseDirect = atomicAdd(&counters[id.z], atomicLoad(&directOnly));
    baseOld = atomicAdd(&counters[id.z + 2u], atomicLoad(&carry));
  }
  workgroupBarrier();
  let count = across * ((params.dims.y + 7u) / 8u) * 128u;
  let k = select(select(count - 128u + i - baseOld, baseNew + i, front), baseDirect + i, primary);
  let group = k >> 6u;
  let slot = vec2<u32>((group % (across * 2u)) * 16u + (k & 7u) * 2u + id.z, (group / (across * 2u)) * 8u + ((k >> 3u) & 7u));
  textureStore(jobs, vec2<i32>(slot), vec4<u32>(p.x | (p.y << 16u), reuse, 0u, 0u));
}
