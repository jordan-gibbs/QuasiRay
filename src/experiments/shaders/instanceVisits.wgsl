struct SlabPacket {
  loX:vec4f,loY:vec4f,loZ:vec4f,
  hiX:vec4f,hiY:vec4f,hiZ:vec4f,
};
struct VisitSet {
  lo:vec4f,hi:vec4f,
  groups:array<SlabPacket,4>,
};

// Reject distant clusters before testing individual bounds. Keep the
// (bound - origin) * inverse order of the reference scalar slab tests.
// Each cone needs its own farthest projected extent, even within a packet.
fn visitPackets(o:vec3f,inv:vec3f,d:vec3f,r:f32,near:f32,far:f32,
                first:u32,end:u32,inclusive:bool)->u32{
  let lo=params.visit.lo;
  let hi=params.visit.hi.xyz;
  let allowed=u32(lo.w)&((1u<<end)-(1u<<first));
  let root=allowed&1u;
  if(allowed==root){return root;}
  var expand=0.;
  if(r>0.){
    let reach=dot(select(lo.xyz,hi,d>=vec3f(0.))-o,d);
    expand=r*clamp(reach,0.,far);
  }
  let limit=select(far,1.e29,inclusive);
  if(intersectAABB(o,inv,near,far,lo.xyz-vec3f(expand),hi+vec3f(expand))>=limit){return root;}
  var candidates=root;
  for(var i=0u;i<(end+3u)/4u;i++){
    let a=params.visit.groups[i];
    var pad=vec4f(0.);
    var hit=vec4<bool>(true);
    if(r>0.){
      let extent=(select(a.loX,a.hiX,d.x>=0.)-o.x)*d.x+
                 (select(a.loY,a.hiY,d.y>=0.)-o.y)*d.y+
                 (select(a.loZ,a.hiZ,d.z>=0.)-o.z)*d.z;
      hit=extent>=vec4f(near);
      pad=r*clamp(extent,vec4f(0.),vec4f(far));
    }
    let x0=(a.loX-pad-o.x)*inv.x;
    let y0=(a.loY-pad-o.y)*inv.y;
    let z0=(a.loZ-pad-o.z)*inv.z;
    let x1=(a.hiX+pad-o.x)*inv.x;
    let y1=(a.hiY+pad-o.y)*inv.y;
    let z1=(a.hiZ+pad-o.z)*inv.z;
    let t0=max(max(min(x0,x1),min(y0,y1)),max(min(z0,z1),vec4f(near)));
    let t1=min(min(max(x0,x1),max(y0,y1)),min(max(z0,z1),vec4f(far)));
    hit=hit & (t0<=t1) & (t0<vec4f(limit));
    let b=select(vec4u(0u),vec4u(1u,2u,4u,8u),hit);
    candidates|=(b.x|b.y|b.z|b.w)<<(i*4u);
  }
  return candidates&allowed;
}

// Compact a ray's candidate list before divergent BLAS traversals. Each
// invocation consumes the highest remaining slot, preserving dynamic-first
// hit and tie order. Root zero has no broadphase test in the scalar path.
// The bounds come from the very same refit uniform used for intersection.
fn instanceMask(o:vec3f,invDir:vec3f,d:vec3f,radius:f32,
                near:f32,far:f32,first:u32,end:u32,inclusive:bool)->u32{
  if(first>=end){return 0u;}
  if(qr_visitPacket){return visitPackets(o,invDir,d,radius,near,far,first,end,inclusive);}
  var result=select(0u,1u,first==0u && params.instances[0].aabbMaxActive.w>=.5);
  for(var i=max(first,1u);i<end;i++){
    let lo=params.instances[i].aabbMinRoot.xyz;
    let hi=params.instances[i].aabbMaxActive;
    var spread=0.;
    var live=hi.w>=.5;
    if(radius>0.){
      let reach=dot(select(lo,hi.xyz,d>=vec3f(0.))-o,d);
      spread=radius*clamp(reach,0.,far);
      live=live && reach>=near;
    }
    let entry=intersectAABB(o,invDir,near,far,lo-vec3f(spread),hi.xyz+vec3f(spread));
    result|=select(0u,1u<<i,live && entry<select(far,1.e29,inclusive));
  }
  return result;
}
