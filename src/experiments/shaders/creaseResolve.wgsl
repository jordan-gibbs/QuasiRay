// A tread and riser can meet with no depth jump. Screen-space hardware
// depth is affine within each triangle, even under perspective. Extend
// the two planes independently at each MSAA sample phase. No assumption
// about sample order or subpixel locations is needed.
fn crease(p:vec2i, size:vec2i, original:vec3f, z:vec4f, ring:vec4f, nearZ:f32)->vec3f {
  let skip=vec3f(-1.0);
  let signedBend=ring.xz+ring.yw-2.0*z.x;
  let curvature=abs(signedBend);
  let epsilon=max(6.0/16777215.0,nearZ*0.001);
  // Leave smooth planes, sky and separated silhouettes to the regular path.
  if(max(curvature.x,curvature.y)<=epsilon || any(min(z,ring)<vec4f(0.90*nearZ))){
    return skip;
  }
  let horizontal=curvature.x>curvature.y;
  let axis=select(vec2i(0,1),vec2i(1,0),horizontal);
  if(any(p-2*axis<vec2i(0)) || any(p+2*axis>=size)){return skip;}

  let map=coverage.rawFromDisplay;
  let u=(vec2f(p)+0.5)*map.xy+map.zw-0.5;
  let q=vec2i(floor(u+0.5));
  let limit=vec2i(textureDimensions(color))-1;
  if(any(q<vec2i(1)) || any(q>=limit)){return skip;}
  let l=q-axis;
  let r=q+axis;
  let nL=textureLoad(normals,l,0);
  let nR=textureLoad(normals,r,0);
  if(nL.w!=nR.w || nL.w<0.0 || dot(nL.xyz,nR.xyz)>=0.80 ||
     min(dot(nL.xyz,nL.xyz),dot(nR.xyz,nR.xyz))<0.8){return skip;}

  let left=abs(z-2.0*depth4(p-axis)+depth4(p-2*axis));
  let right=abs(z-2.0*depth4(p+axis)+depth4(p+2*axis));
  let err=min(left,right);
  // All samples must fit one side, and clearly favor it over the other.
  // Allow for depth24plus quantization before comparing residuals.
  let planeTolerance=max(6.0/16777215.0,nearZ*0.00004);
  if(any(err>=vec4f(planeTolerance)) || any(max(left,right)<=err*1.8+8.0/16777215.0)){
    return skip;
  }
  let f=dot(select(vec4f(0.0),vec4f(0.25),left<right),vec4f(1.0));
  if(f==0.0 || f==1.0){return skip;}

  // Interpolate only along the edge. Never pair samples from different
  // owners, transmissive surfaces, or another crease further along it.
  let offset=select(u.x-f32(q.x),u.y-f32(q.y),horizontal);
  let side=axis.yx*select(-1,1,offset>=0.0);
  let a=textureLoad(normals,l+side,0);
  let b=textureLoad(normals,r+side,0);
  if(a.w!=nL.w || b.w!=nR.w || min(dot(a.xyz,nL.xyz),dot(b.xyz,nR.xyz))<0.85){return skip;}
  if(abs(textureLoad(materials,q,0).r)>0.05 ||
     abs(textureLoad(materials,l,0).r)>0.05 || abs(textureLoad(materials,r,0).r)>0.05 ||
     abs(textureLoad(materials,l+side,0).r)>0.05 || abs(textureLoad(materials,r+side,0).r)>0.05){
    return skip;
  }
  let v=max(abs(textureLoad(motion,l,0).xy),abs(textureLoad(motion,r,0).xy))*vec2f(size)*0.5;
  let moving=max(smoothstep(0.0001,0.50,dot(v,v)),select(0.,.64*coverage.relight.x,useLightLayer));
  if(moving==0.0){return original;}
  let cL=mix(textureLoad(color,l,0).rgb,textureLoad(color,l+side,0).rgb,abs(offset));
  let cR=mix(textureLoad(color,r,0).rgb,textureLoad(color,r+side,0).rgb,abs(offset));
  let k=vec3f(0.2126,0.7152,0.0722);
  let yL=max(0.001,dot(cL,k));
  let yR=max(0.001,dot(cR,k));
  let endpoint=f*yR/mix(yL,yR,f);
  // Extrapolating the open faces into a concave join omits the
  // darkening at contact. Prefer the dimmer contribution only where
  // depth and radiance support the same, locally continuous crease.
  let d=min(z,ring);
  let farZ=min(min(d.x,d.y),min(d.z,d.w));
  let contrast=1.0-smoothstep(0.5,2.0/3.0,abs(yL-yR)/(yL+yR));
  let proximity=1.0-smoothstep(0.014,0.028,1.0-farZ/nearZ);
  let concave=select(signedBend.y,signedBend.x,horizontal)>0.0;
  let weight=mix(f,endpoint,select(0.0,contrast*proximity,concave));
  return mix(original,mix(cR,cL,weight),0.82*moving);
}
