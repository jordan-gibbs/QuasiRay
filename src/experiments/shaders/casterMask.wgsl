// Reuse the same swept AABB, lights and rect frames as the adaptive ray
// scheduler and the world-lighting pass. Both ends of a move matter.
struct CasterUniform {
  counts: vec4u, prefix: array<vec4f,3>, lights: array<Light,8>,
  instances: array<vec4f,161>, rects: array<RectFrame,8>,
  flags: vec4u, lo: vec4f, hi: vec4f
};
@group(0) @binding(30) var<uniform> caster: CasterUniform;

// A ray to a disk emitter stays within a cone around the center
// direction. Expand the swept box by the largest cross section the
// object could occupy, then intersect the center segment against it.
fn casterAt(p:vec3f,i:u32)->bool {
  if((caster.flags.w==0u && caster.lo.w==0.0) || i>=min(caster.counts.y,8u)){return false;}
  let l=caster.lights[i];
  let center=0.5*(caster.hi.xyz+caster.lo.xyz);
  let extent=0.5*(caster.hi.xyz-caster.lo.xyz);
  if(!qr_slabCast || l.posType.w< -0.5){
    return mayCrossShadow(center-p,length(extent),p,l,caster.rects[i]);
  }
  let sun=l.posType.w>=0.5;
  let axis=select(l.posType.xyz-p,l.posType.xyz,sun);
  let len=max(length(axis),1e-6);
  let dir=axis/len;
  let farthest=clamp(dot(center-p,dir)+dot(extent,abs(dir))+0.03,0.0,140.0);
  let range=select(len,farthest,sun);
  let r=0.03+l.colorInt.w*select(1.0,range,sun);
  let inv=1.0/select(dir,vec3f(1e-7),abs(dir)<vec3f(1e-7));
  let a=(caster.lo.xyz-r-p)*inv;
  let b=(caster.hi.xyz+r-p)*inv;
  let nearT=min(a,b);
  let farT=max(a,b);
  return max(max(nearT.x,nearT.y),max(0.0,nearT.z))<=min(min(farT.x,farT.y),min(range,farT.z));
}

// Bit 3 marks a prop edit. Low bits indicate which independently stored
// channels can change. One emitter may occupy RGB for glass transmission.
fn casterMask(position: vec3f) -> u32 {
  if(caster.flags.w==0u && caster.lo.w==0.0){return 0u;}
  let count=min(caster.counts.y,8u);
  var result=select(8u,16u,caster.lo.w!=0.0);
  for(var i=0u;i<count;i++){
    if(casterAt(position,i)){
      result |= select(1u<<min(i,2u),7u,count==1u);
    }
  }
  return result;
}
