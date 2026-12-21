// Gather and final propagation bind the hash metadata as
// writable at 14. Only the 17 vec2u per receiver after the prefix are written.
// All 64 invocations must call together before reducing this pass's incident.
// The first gather supplies boundary lanes. Only the LAST propagation needs
// to replace the linked lanes. Each packed block has exactly one writer.
@group(0) @binding(14) var<storage, read_write> directionalMeta: array<vec2u>;
var<workgroup> directionalLanes: array<f32, 64>;
var<workgroup> directionalSums: array<f32, 16>;

// Integrate jumps across edges of the equal-area disk. In receiver
// coordinates the displacement of a ray intersection on that disk is
// (I - uu^T) dp / t. Shared cell boundaries contribute opposite signs.
var<workgroup> reciprocal:array<f32,64>;
var<workgroup> transportSlope:array<vec2f,64>;
fn edgeJump(a:u32,b:u32)->f32{
  return (directionalLanes[b]-directionalLanes[a])*max(reciprocal[a],reciprocal[b]);
}
fn binGradient(cell:u32,turn:f32)->vec2f{
  let ring=cell>>3u;
  let next=(cell&56u)|((cell+1u)&7u);
  let neighbors=min(8u,56u-(cell&56u));
  let angle=6.283185307*(turn-.0868810385+f32(8u*ring)*.618033989+(f32(cell&7u)+.5)*.125);
  let az=vec2f(cos(angle),sin(angle));
  let up=vec2f(-az.y,az.x);
  let r2=f32(ring+1u)*.125;
  let dr=sqrt(r2)-sqrt(r2-.125);
  let spoke=edgeJump(cell,next)*(dr*.318309886);
  // Neighboring rings overlap on two arcs. Integrals of the radial
  // normal over the arcs, expressed in the sector's local frame.
  let arc=sqrt(r2)*(1.-r2);
  let a=arc*edgeJump(cell,cell+neighbors);
  let b=arc*edgeJump(cell,next+neighbors);
  return az*(-.382683432*spoke+0.135351653*a+0.108272186*b)
       + up*(.923879533*spoke+(-0.023941802)*a+(0.023941802)*b);
}

// First and second angular changes of the irradiance seen at a Gaussian.
// The first moment is integrated on the tangent disk. A local patch at
// distance t is approximated as facing the Gaussian. Its projected solid
// angle after tangent-plane translation b = offset/t has relative weight
// (1-dot(u,b))/(1-2*dot(u,b)+dot(b,b))^2. Use only the difference between
// a ray and the mean to preserve constant light. These are *features*, not
// substitutes for visibility or the true emitter orientation.
var<workgroup> incidentLinear:array<vec4f,64>;
var<workgroup> incidentCurve:array<vec4f,64>;
fn integrateChange(lane:u32, ordered:u32, spin:f32, radius:f32){
  // Exactly the rank, radius and azimuth from linkDirection(), including
  // the per-receiver scrambling. Use the same decoded table values as the gradient.
  let phi=6.283185307*fract(spin+f32(lane)*.618033989);
  let r2=(f32(lane)+.5)/64.;
  let xy=sqrt(r2)*vec2f(cos(phi),sin(phi));
  var mean=0.;
  for(var j=0u;j<16u;j++){mean+=directionalSums[j];}
  let y=(directionalLanes[ordered]-mean)/max(.002,mean);
  let inv=radius*reciprocal[ordered];
  let rot=xy*inverseSqrt(max(1.-r2,.0625))*y;
  let step=xy*(3.*inv*y);
  incidentLinear[lane]=vec4f(rot,step)/64.;
  let xx=8.*xy*xy-2.;
  let xy2=16.*xy.x*xy.y;
  incidentCurve[lane]=vec4f(vec3f(xx,xy2)*(inv*inv*y),min(1.,inv))/64.;
}

fn writeDirectionalTable(idx: u32, lane: u32, value: f32, solved:bool) {
  // In each group of eight Fibonacci samples, sorted azimuth order is
  // [0,5,2,7,4,1,6,3]. Its inverse also swaps the odd lanes' bit 2.
  let ordered = lane ^ ((lane & 1u) << 2u);
  directionalLanes[ordered] = value;
  workgroupBarrier();

  let base = params.counts.z + 1u + idx * 53u;
  // One invocation owns the same four samples for both chroma and
  // luminance. No other worker can overwrite its boundary sentinels.
  if(lane<16u){
    for(var pair=0u;pair<2u;pair++){
      let a=lane*4u+pair*2u;
      let slot=base+19u+lane*2u+pair;
      var hue=vec2u(incidentHue[a],incidentHue[a+1u]);
      if(solved){
        let retained=vec2f(directionalLanes[a],directionalLanes[a+1u])<vec2f(0.);
        hue=select(hue,directionalMeta[slot],retained);
      }
      directionalMeta[slot]=hue;
    }
  }
  if (lane < 16u) {
    let a = lane * 4u;
    var x = vec4f(directionalLanes[a], directionalLanes[a + 1u],
                  directionalLanes[a + 2u], directionalLanes[a + 3u]);
    if (any(x < vec4f(0.0))) {
      // Negative is a sentinel only in workgroup memory. Boundary light
      // already stored by gather is constant over the propagation passes.
      let before = directionalMeta[base + lane];
      let fixed = vec4f(unpack2x16float(before.x), unpack2x16float(before.y));
      x = select(x, fixed, x < vec4f(0.0));
    }
    let packed = vec2u(pack2x16float(x.xy), pack2x16float(x.zw));
    directionalMeta[base + lane] = packed;
    // Integrate the same rounded radiances read by the live predictor.
    let decoded = vec4f(unpack2x16float(packed.x), unpack2x16float(packed.y));
    if(solved){
      directionalLanes[a]=decoded.x;
      directionalLanes[a+1u]=decoded.y;
      directionalLanes[a+2u]=decoded.z;
      directionalLanes[a+3u]=decoded.w;
    }
    directionalSums[lane] = dot(decoded, vec4f(1.0 / 64.0));
  }
  workgroupBarrier();

  if(solved){
    let dist=abs(pages[idx].path[lane].distance);
    let radius=sqrt(max(gaussiansIn[idx].posArea.w,1.e-6));
    reciprocal[ordered]=1./max(max(.004,.38*radius),dist);
    workgroupBarrier();
    let salt=idx^0x93a74661u^(qrGraphSeed*0x9e3779b9u);
    let spin=f32(pcgHash(salt)>>8u)/16777216.;
    transportSlope[lane]=binGradient(lane,spin);
    integrateChange(lane,ordered,spin,radius);
    workgroupBarrier();
    if(lane<8u){
      var block=transportSlope[lane];
      var first=incidentLinear[lane];
      var second=incidentCurve[lane];
      for(var j=8u;j<64u;j+=8u){first+=incidentLinear[lane+j];second+=incidentCurve[lane+j];}
      incidentLinear[lane]=first;
      incidentCurve[lane]=second;
      for(var i=8u;i<64u;i+=8u){block+=transportSlope[lane+i];}
      transportSlope[lane]=block;
    }
    workgroupBarrier();
  }
  if (lane == 0u) {
    var mean = 0.0;
    for (var j = 0u; j < 16u; j++) { mean += directionalSums[j]; }
    // Keep this rotation identical to linkDirection() in worldTransport.
    let key = idx ^ 0x93a74661u ^ (qrGraphSeed * 0x9e3779b9u);
    let turn = f32(pcgHash(key) >> 8u) / 16777216.0;
    var grad=vec2f(0.);
    if(solved){
      var first=vec4f(0.);
      var second=vec4f(0.);
      for(var i=0u;i<8u;i++){ grad+=transportSlope[i];first+=incidentLinear[i];second+=incidentCurve[i]; }
      directionalMeta[base+17u]=vec2u(pack2x16float(first.xy),pack2x16float(first.zw));
      directionalMeta[base+18u]=vec2u(pack2x16float(second.xy),pack2x16float(second.zw));
    }
    directionalMeta[base+16u]=vec2u(bitcast<u32>(mean),pack2x16float(clamp(grad,vec2f(-60000.),vec2f(60000.))));
  }
}

fn storeDirectionalGather(idx: u32, lane: u32, rgb: vec3f) {
  if(qr_guidedSky && (params.transport.x & 128u)!=0u){return;}
  recordIncident(idx,lane,rgb);
  writeDirectionalTable(idx, lane, max(0.0, luma(rgb)),false);
}

// Eligible receivers use the otherwise idle directional table for a
// first angular moment of links escaping to sky. No radiance is baked.
var<workgroup> openSky:array<vec4f,64>;
fn gatherSky(idx:u32,lane:u32,open:bool){
  var moment=vec4f(0.);
  if(open){
    moment=vec4f(linkDirection(idx,lane,gaussiansIn[idx].normalRgh.xyz),1.);
  }
  openSky[lane]=moment;
  for(var stride=32u;stride>0u;stride>>=1u){
    workgroupBarrier();
    if(lane<stride){openSky[lane]+=openSky[lane+stride];}
  }
  if(lane==0u){
    let m=openSky[0]/64.;
    let base=params.counts.z+1u+idx*53u;
    directionalMeta[base]=vec2u(pack2x16float(m.xy),pack2x16float(m.zw));
  }
}

@compute @workgroup_size(64)
fn propagateDirectional(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
  let idx = group.x;
  let id = pages[idx].path[lane].activeId;
  let rgb = linkedRadiance(id,idx*64u+lane);
  let linked = id < params.counts.x;
  if(qr_guidedSky && (params.transport.x & 128u)!=0u){
    gatherSky(idx,lane,id==OPEN_SKY);
  }else{
    if(linked){recordIncident(idx,lane,rgb);}
    writeDirectionalTable(idx, lane, select(-1.0, max(0.0, luma(rgb)), linked),true);
  }
  reduceWorld(idx, lane, rgb);
}

// Persistent incoming radiance for each geometric link. The first pass
// updates boundaries, the last pass replaces linked directions with the
// actual outgoing radiance of the source after diffuse propagation.
var<workgroup> incidentHue:array<u32,64>;
fn recordIncident(idx:u32,lane:u32,rgb:vec3f){
 let edge=pages[idx].path[lane];
 let dist=select(clamp(abs(edge.distance),.02,40.),40.,edge.activeId==OPEN_SKY);
 let scale=max(max(rgb.r,rgb.g),max(rgb.b,1.e-8));
 let t=log2(dist*50.)/log2(2000.);
 let order=lane^((lane&1u)<<2u);
 // One normalized channel is exactly one. Its index uses two bits.
 // Keep 11 bits for each ratio and eight for log distance.
 let axis=select(select(2u,1u,rgb.g>=rgb.b),0u,rgb.r>=max(rgb.g,rgb.b));
 let pair=select(select(rgb.rg,rgb.rb,axis==1u),rgb.gb,axis==0u);
 let chroma=vec2u(round(clamp(pair/scale,vec2f(0.),vec2f(1.))*2047.));
 incidentHue[order]=axis|(chroma.x<<2u)|(chroma.y<<13u)|(u32(round(t*255.))<<24u);
}

fn readIncident(base:u32,lane:u32)->vec4f{
 let order=lane^((lane&1u)<<2u);
 let word=directionalMeta[base+19u+(order>>1u)][order&1u];
 let axis=word&3u;
 let p=vec2f(vec2u(word>>2u,word>>13u)&vec2u(2047u))/2047.;
 let ratios=select(select(vec3f(p,1.),vec3f(p.x,1.,p.y),axis==1u),vec3f(1.,p),axis==0u);
 let y=unpack2x16float(directionalMeta[base+(order>>2u)][(order>>1u)&1u])[order&1u];
 let c=ratios*(y/max(1.e-7,luma(ratios)));
 return vec4f(c,.02*exp2(f32(word>>24u)*log2(2000.)/255.));
}

// Same prefix as TraceParams. This pass reads the current camera every
// frame, independently of the cadence of the lighting cache updates.
struct RoughView { dims:vec4u, counts:vec4u, flags:vec4u, eye:vec4f }
@group(0) @binding(15) var<uniform> roughView:RoughView;
var<workgroup> roughFlux:array<vec4f,64>;
var<workgroup> roughShape:array<vec2f,64>;

@compute @workgroup_size(64)
fn filterReflection(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
 let idx=group.x;
 let base=roughView.counts.y+1u+idx*53u;
 let g=gaussiansIn[idx];
 let n=g.normalRgh.xyz;
 let rough=g.normalRgh.w;
 let v=roughView.eye.xyz-g.posArea.xyz;
 let view=v*inverseSqrt(max(1e-9,dot(v,v)));
 let nv=dot(n,view);
 // Workgroup barriers below are unconditional, including backfaces.
 var flux=vec4f(0.);
 var shape=vec2f(0.);
 if(nv>.06 && rough>.24 && rough<.83 && g.albedoMet.w<.25 && g.emissiveId.w>=0.){
   let li=linkDirection(idx,lane,n);
   let value=readIncident(base,lane);
   let h=normalize(view+li);
   let nh=clamp(dot(n,h),0.,1.);
   let vh=clamp(dot(view,h),0.,1.);
   let nl=max(.001,dot(n,li));
   let a2=rough*rough*rough*rough;
   let denominator=1.+nh*nh*(a2-1.);
   let vTerm=nl*sqrt(a2+(1.-a2)*nv*nv);
   let lTerm=nv*sqrt(a2+(1.-a2)*nl*nl);
   // Cosine sampling density cancels the cosine of the incidence angle.
   let q=1.-vh;
   let f=.04+.96*q*q*q*q*q;
   let weight=f*.5*a2/(denominator*denominator*(vTerm+lTerm));
   flux=vec4f(value.rgb,1.)*weight;
   shape=vec2f(weight*weight,value.w*weight);
 }
 roughFlux[lane]=flux;
 roughShape[lane]=shape;
 for(var size=32u;size>0u;size>>=1u){
   workgroupBarrier();
   if(lane<size){
     roughFlux[lane]+=roughFlux[lane+size];
     roughShape[lane]+=roughShape[lane+size];
   }
 }
 if(lane==0u){
   let rgb=roughFlux[0].xyz;
   let mass=roughFlux[0].w;
   let count=mass*mass/max(1e-12,roughShape[0].x);
   // Normalize in the same units as the ray tracer before the split-sum
   // BRDF is reapplied. Avoid rotating quadrature error on uniform light.
   let result=vec4f(rgb,roughShape[0].y)/max(mass,1.e-8);
   directionalMeta[base+51u]=vec2u(pack2x16float(result.xy),pack2x16float(result.zw));
   directionalMeta[base+52u]=bitcast<vec2u>(vec2f(count,nv));
 }
}
