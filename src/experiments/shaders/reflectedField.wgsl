// Normal derivatives in the hit's tangent frame. Project the beam through
// the local triangle instead of pretending the reflected metal is flat.
fn beamVariance(chain:bool,h:HitInfo,V:vec3f,spread:f32,B:mat3x3f)->vec3f{
  let ts=triShade[h.triIdx];
  let pack=ts.vNormPack;
  if(pack.w<=.5){return vec3f(0.);}
  let tri=triGeom[h.triIdx];
  var e1=tri.e1.xyz;
  var e2=tri.e2.xyz;
  var a=decodeOctNormal(pack.x);
  var b=decodeOctNormal(pack.y);
  var c=decodeOctNormal(pack.z);
  if(h.instanceId>0u){
    let m=params.instances[h.instanceId].worldMatrix;
    let im=transpose(params.instances[h.instanceId].invMatrix);
    e1=(m*vec4f(e1,0.)).xyz;
    e2=(m*vec4f(e2,0.)).xyz;
    a=normalize((im*vec4f(a,0.)).xyz);
    b=normalize((im*vec4f(b,0.)).xyz);
    c=normalize((im*vec4f(c,0.)).xyz);
  }
  let R=transpose(B);
  let E=(R*e1).xy;
  let F=(R*e2).xy;
  let dn=(R*(b-a)).xy;
  let dm=(R*(c-a)).xy;
  let det=E.x*F.y-E.y*F.x;
  if(abs(det)<1.e-12){return vec3f(0.);}
  let radius=.65*h.t*spread*spread;
  let du=(dn*F.y-dm*E.y)*(radius/det);
  let dv=(dm*E.x-dn*F.x)*(radius/det);
  let local=R*V;
  let dvp=(du*local.x+dv*local.y)/max(.30,local.z);

  var d0=vec3f(du.x,dv.x,dvp.x);
  var d1=vec3f(du.y,dv.y,dvp.y);
  if(chain){
  // For incident differential q perpendicular to v, the local hit
  // differential is t*(q.xy-q.z*v.xy/v.z). dH.xy = -q.xy / (2*N.V)
  // about a mirror hit. Accumulate their difference before squaring.
  let hemi=max(0.310000,local.z);
  let width2=spread*spread;
  let strength=dot(du,du)+dot(dv,dv);
  let k=0.640000*width2/hemi*strength/(strength+0.210000*width2*width2+1.e-12);
  let q0=vec3f(du.x+k,dv.x,-dvp.x);
  let q1=vec3f(du.y,dv.y+k,-dvp.y);
  d0=q0-local*dot(q0,local);
  d1=q1-local*dot(q1,local);

  }
  let cov=vec3f(dot(d0,d0),dot(d1,d1),dot(d0,d1));
  // The tangent plane only represents the neighborhood of a hit. Limit
  // the radius smoothly where the footprint overflows this neighborhood.
  return cov/(1.+(cov.x+cov.y)*12.);
}
fn beamGGX(B:mat3x3f,v:vec3f,l:vec3f,f0:vec3f,variance:f32,shape:vec3f)->vec3f{
  let R=transpose(B);
  let h=R*normalize(v+l);
  let a=R*v;
  let b=R*l;
  if(h.z<=0. || b.z<=0. || a.z<=0.){return vec3f(0.);}
  let C=shape+vec3f(max(variance,.00000625),max(variance,.00000625),0.);
  let J=max(1.e-12,C.x*C.y-C.z*C.z);
  let term=h.z*h.z+dot(C.yxz,vec3f(h.x*h.x,h.y*h.y,-2.*h.x*h.y))/J;
  let D=INV_PI/(sqrt(J)*max(1.e-6,term*term));
  let gV=sqrt(max(0.,a.z*a.z+dot(C,vec3f(a.x*a.x,a.y*a.y,2.*a.x*a.y))));
  let gL=sqrt(max(0.,b.z*b.z+dot(C,vec3f(b.x*b.x,b.y*b.y,2.*b.x*b.y))));
  return fresnelSchlick(clamp(dot(a,h),0.,1.),f0)*D*.5/max(1.e-5,b.z*gV+a.z*gL);
}

// buildMobileGrid appends 132 vec2u per rigid slot at the end of hashMeta.
// The grid is in rest space and stores absolute Gaussian IDs. Only the
// inverse instance transform and the Gaussians themselves change per pose.
fn reflectedMobileCell(h:HitInfo)->vec4u {
  let slot=h.instanceId;
  let count=params.counts2.w;
  let rows=arrayLength(&hashMeta);
  if((!qr_liveReflection && params.transBounds.w<.5 && (params.counts2.z&0x2000u)==0u) || !qr_mobileField || (params.counts2.z&0x4000u)==0u ||
      slot==0u || slot>=count || count>16u ||
      rows<params.counts.y+1u+132u*(count-1u)){return vec4u(0xffffffffu);}
  let base=rows-132u*(count-slot);
  let lo=bitcast<vec3f>(vec3u(hashMeta[base],hashMeta[base+1u].x));
  let inv=bitcast<vec3f>(vec3u(hashMeta[base+2u],hashMeta[base+3u].x));
  let rest=(params.instances[slot].invMatrix*vec4f(h.pos,1.0)).xyz;
  let ijk=vec3u(clamp((rest-lo)*inv*4.0,vec3f(0.0),vec3f(3.0)));
  let row=base+4u+2u*(ijk.x+4u*ijk.y+16u*ijk.z);
  return vec4u(hashMeta[row],hashMeta[row+1u]);
}

// A chord within a convex or concave patch lies on opposite sides of
// its two tangent planes. This remains true across a bevel where one end
// is almost flat. A detached parallel layer has the same sign at both ends.
fn reflectedMobileWeight(g:Gaussian,p:vec3f,n:vec3f)->f32 {
  let delta=g.posArea.xyz-p;
  let d2=dot(delta,delta);
  let r2=max(4.0*g.posArea.w,1e-7);
  let cosine=dot(n,g.normalRgh.xyz);
  if(d2>=r2 || cosine<=0.25){return 0.0;}
  let a=dot(delta,n);
  let b=dot(delta,g.normalRgh.xyz);
  // Allow up to 3 mm of tangent-plane error from triangulation.
  if(a*b>0.0 && min(abs(a),abs(b))>0.003){return 0.0;}
  let t=1.0-d2/r2;
  return t*t*smoothstep(0.25,0.95,cosine);
}

// Secondary opaque hits need incident diffuse energy, independent of
// the surrogate albedo and direct light stored on each Gaussian.
fn reflectedIrradiance(h:HitInfo)->vec3f {
  if((!qr_liveReflection && params.transBounds.w<.5 && (params.counts2.z&0x2000u)==0u) || params.transBounds.x<=0.0){return vec3f(0.0);}
  let size=params.cameraPos.w;
  let moving=h.instanceId>0u;
  var slots=vec4u(0xffffffffu);
  var info=vec2u(0u,8u);
  if(moving){
    slots=reflectedMobileCell(h);
  }else{
    info=hashMeta[hashCell4(vec3i(floor(h.pos/size)),normalBucket6(h.geomNormal),params.counts.y)];
  }
  var mass=0.0;
  var sum=vec3f(0.0);
  for(var i=0u;i<min(24u,info.y);i++){
    var idx=0u;
    if(moving){
      idx=(slots[i>>1u]>>((i&1u)*16u))&65535u;
      if(idx==65535u){break;}
    }else{idx=hashIndices[info.x+i];}
    let g=gaussians[idx];
    var w=0.0;
    if(moving){
      w=reflectedMobileWeight(g,h.pos,h.normal);
    }else{
      let n=g.normalRgh.xyz;
      let delta=g.posArea.xyz-h.pos;
      let plane=max(abs(dot(n,delta)),abs(dot(h.geomNormal,delta)));
      if(dot(n,h.geomNormal)<0.88 || plane>min(0.04*size,0.016) ||
         dot(g.emissiveId.xyz,g.emissiveId.xyz)>0.02){continue;}
      let r2=min(size*size,4.0*g.posArea.w);
      let t=max(0.0,1.0-dot(delta,delta)/max(0.0001,r2));
      w=t*t;
    }
    let gain=mix(params.tuning.x,1.0,g.indirectSu.w)*params.transBounds.x;
    sum+=g.indirectSu.xyz*(w*gain);
    mass+=w;
  }
  return sum/max(0.001,mass);
}

fn reflectMoment(h:HitInfo,count:u32,incident:vec3f,spread:f32,extra:f32)->vec4f {
  let v=-incident;
  let ndv=max(dot(h.normal,v),0.0001);
  let paint=sampleHitAlbedo(h);
  let albedo=paint*(1.-h.metalness);
  let metal=select(0.,h.metalness,(params.transBounds.w>.5 || ((params.counts2.z&0x2000u)!=0u && params.tuning.w>.5 && params.transBounds.w<.5)) && h.metalness>.45);
  let f0=mix(surfaceDielectricF0(h),paint,metal);
  let f=envBRDFApprox(f0,h.roughness,ndv);
  let base=albedo*(1.0-f);

    let skyHit=((params.counts2.z&0x2000u)!=0u && params.tuning.w>.5 && params.transBounds.w<.5);
    // The reflected field stores irradiance divided by pi. For the broad
    // indirect dielectric lobe, use its constant-radiance BRDF integral.
    // Direct lighting is still integrated and shadowed independently below.
    let remainder=select(vec3f(0.),f*(1.-h.metalness),skyHit && h.metalness<.45);

    let residual=base+remainder;
    var sum=vec3f(0.);
    if(metal==0. || max(residual.x,max(residual.y,residual.z))>.017){
       sum=reflectedIrradiance(h)*residual;
    }
  let origin=h.pos+h.geomNormal*0.00035;
  let B=buildTBN(h.normal);
  var variance=vec3f(0.);
  if(metal>.0){variance=beamVariance(true,h,v,spread,B);}
  for(var i=0u;i<count;i++){
    let light=params.lights[i];
    if(!any(light.colorInt.xyz>vec3f(0.0))){continue;}
    let sun=light.posType.w>=0.5;
    let l=select(light.posType.xyz-h.pos,light.posType.xyz,sun);
    let len=max(length(l),1e-5);
    let d=l/len;
    let ndl=dot(d,h.normal);
    if(ndl<=0.001 || dot(d,h.geomNormal)<=0.0){continue;}

    let flux=light.colorInt.xyz/select(max(len*len,0.08),1.0,sun);
    // Broaden the secondary glint to the angular extent of the light.
    let radius=light.colorInt.w/select(len,1.0,sun);
    let alpha=h.roughness*h.roughness;
    let w4=extra+alpha*alpha+0.25*radius*radius+mix(.0625,1.,smoothstep(.225,.335,spread))*pow(spread,4.0);
    var glint=vec3f(0.);
    if(metal>.0){glint=beamGGX(B,v,d,f0,min(w4,1.),variance);}
    else{glint=evalDirectGGX(h.normal,v,d,f0,sqrt(sqrt(min(w4,1.))));}

    let unshadowed=flux*ndl*(base*INV_PI+glint*select(1.-h.metalness,1.,metal>.0));
    if(max(unshadowed.r,max(unshadowed.g,unshadowed.b))>.0025){
       if(traceAnyHit(origin,d,0.0003,select(max(len-0.001,0.0004),140.0,sun))){continue;}
       sum+=unshadowed;
    }
  }
  return vec4f(sum,variance.x+variance.y);
}
fn shadeReflectedField(h:HitInfo,count:u32,incident:vec3f,spread:f32)->vec3f {
  return reflectMoment(h,count,incident,spread,0.).rgb;
}
