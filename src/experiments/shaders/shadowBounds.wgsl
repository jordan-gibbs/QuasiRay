// -1 is undecided. Only an entire miss or a crossing from outside the
// enclosing volume into the inscribed volume can skip the triangle walk.
// Parameterize the finite segment on [0,1] after the instance transform.
fn boundVisibility(id:u32,origin:vec3f,dir:vec3f,lo:f32,hi:f32)->f32{
  let c=params.shadowBounds[id*2u];
  if(c.w==0.){return -1.;}
  let r=params.shadowBounds[id*2u+1u];
  let delta=dir*r.xyz;
  let o=(origin-c.xyz)*r.xyz+lo*delta;
  let d=delta*(hi-lo);
  let end=o+d;
  // At large local offsets rounding can exceed the fit margin.
  if(dot(o,o)>1048576.){return -1.;}
  if(c.w>0.){
    let outer2=abs(r.w);
    let t=clamp(-dot(o,d)/max(1.e-24,dot(d,d)),0.,1.);
    let v=o+d*t;
    let nearest=dot(v,v);
    if(nearest>outer2){return 1.;}
    if(nearest<c.w*c.w && max(dot(o,o),dot(end,end))>outer2){return 0.;}
  }else{
    let inv=safeInvDir(d);
    if(intersectAABB(o,inv,0.,1.,vec3f(-1.001),vec3f(1.001))>1.){return 1.;}
    let outside=max(abs(o),abs(end));
    if(max(max(outside.x,outside.y),outside.z)>1.001 &&
        intersectAABB(o,inv,0.,1.,vec3f(c.w),vec3f(-c.w))<=1.){return 0.;}
  }
  return -1.;
}
