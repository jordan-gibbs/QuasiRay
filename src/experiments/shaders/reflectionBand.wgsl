const INV_PI=0.3183098861837907;
fn fresnelSchlick(cosTheta: f32, f0: vec3<f32>) -> vec3<f32> {
  // V51 Frostbite/glTF KHR_materials_specular F90 micro-occlusion:
  // Exact 1.0 for all standard dielectrics (F0 >= 0.02) & metals; scales F90 -> 0 for low-specular matte materials!
  let f90 = clamp(dot(f0, vec3<f32>(50.0 / 3.0)), 0.0, 1.0);
  return f0 + (vec3<f32>(f90) - f0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}
fn ggxDStable(n: vec3<f32>, h: vec3<f32>, alpha: f32) -> f32 {
  let noh = clamp(dot(n, h), 0.0, 1.0);
  let nxh = cross(n, h);
  let sin2 = dot(nxh, nxh);
  let a2 = alpha * alpha;
  let d = max(sin2 + a2 * noh * noh, a2);
  let k = alpha / d;
  return k * k * INV_PI;
}
fn evalDirectGGX(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, f0: vec3<f32>, roughness: f32) -> vec3<f32> {
  let ndl = max(dot(n, l), 0.0);
  let ndv = max(dot(n, v), 1e-4);
  if (ndl <= 0.0) { return vec3<f32>(0.0); }
  let h = normalize(v + l);
  let ndh = max(dot(n, h), 0.0);
  let vdh = max(dot(v, h), 0.0);
  let alpha = max(roughness * roughness, 0.0025);
  let a2 = alpha * alpha;
  let D = ggxDStable(n, h, alpha);
  let ggxV = ndl * sqrt(ndv * ndv * (1.0 - a2) + a2);
  let ggxL = ndv * sqrt(ndl * ndl * (1.0 - a2) + a2);
  let Vis = 0.5 / max(ggxV + ggxL, 1e-5);
  // Exact Cycles single-light microfacet Fresnel (fresnelSchlickRoughness is for IBL only!)
  let F = fresnelSchlick(vdh, f0);
  return D * Vis * F;
}
// Optional finite emitter for the isotropic punctual path. diskSlope is
// tan(angular radius) = radius/distance, or the directional disk slope.
// Keep the caller's original flux, visibility, N.L and multiscatter gain.
// The disk broadens one GGX lobe. It does not add a second reflection.
fn evalFiniteGGX(n: vec3f, v: vec3f, l: vec3f, f0: vec3f, roughness: f32, diskSlope: f32) -> vec3f {
  if (diskSlope <= 0.0) { return evalDirectGGX(n, v, l, f0, roughness); }
  let nl = dot(n, l);
  if (nl <= 0.0) { return vec3f(0.0); }
  let nv = clamp(dot(n, v), 1e-4, 1.0);
  let nv2 = nv * nv;
  let alpha = max(roughness * roughness, 0.0025);
  let a2 = alpha * alpha;
  // Even the narrower angular axis barely changes in this limit.
  if (diskSlope * diskSlope < 0.08 * a2 * nv2) {
    return evalDirectGGX(n, v, l, f0, roughness);
  }
  let h = (v + l) * inverseSqrt(max(dot(v + l, v + l), 1e-12));
  let vh = clamp(dot(v, h), 0.0, 1.0);
  var d = ggxDStable(n, h, alpha);

  // A local tangent model is for small sources. Bound its near-field
  // extrapolation to a 14 degree half angle. p = sin(halfAngle / 2)^2
  // in a form that stays precise for a small solar disk.
  let slope = min(diskSlope, 0.25);
  let secant = sqrt(1.0 + slope * slope);
  let p = 0.5 * slope * slope / (secant * (secant + 1.0));
  let a = a2 * nv2 + p;
  let b = a2 + p;
  let invArea = inverseSqrt(a * b);
  let diskShare = p * invArea;
  let narrowShare = p / a;
  if (narrowShare > 0.02) {
    // Angular GGX is elliptical away from normal incidence. Its two
    // principal widths in half-chord coordinates are alpha*nv and alpha.
    // Evaluate the normalized elliptical radius without constructing a
    // tangent basis, including at normal incidence.
    let nhCross = cross(n, h);
    let s2 = dot(nhCross, nhCross);
    let tangent = dot(cross(n, v), nhCross);
    let u = (1.0 - a2) * (nv2 * s2 * b + p * tangent * tangent) * invArea * invArea;

    // Centered disk integral gives peak nv/(pi*sqrt(a*b)). Match the
    // original anisotropic angular tails outside the center by varying
    // the remaining kernel width at fixed peak. No random light samples.
    let ratio = u * a2 / max((1.0 - a2) * s2, 1e-12);
    let tail = clamp(ratio * ratio / (invArea * a2 * nv), 0.0, 1.0);
    let q = min(0.999999, mix(diskShare, 1.0 - tail, u / (0.25 + u)));
    let s = 1.0 - q;
    let z = u + 1.0 - 2.0 * q;
    let root = sqrt(z * z + 4.0 * q * s);
    // Disk average of the normalized circular GGX kernel. Rationalize
    // the difference when z is positive to preserve weak reflection tails.
    var shape: f32;
    if (z >= 0.0) { shape = 2.0 * s / (root * (root + z)); }
    else { shape = (1.0 - z / root) / (2.0 * q); }
    let finiteD = INV_PI * nv * invArea * shape;
    // For lobes wider than the disk, restore the point-light far field.
    // The emitter's angular extent matters mostly near the peak.
    let wing = min(1.0, (1.0 + u * diskShare) / (1.0 + u * u * max(0.0, 1.0 - 2.0 * diskShare)));
    d = mix(d, finiteD, wing * smoothstep(0.02, 0.10, narrowShare));
  }
  let ggxV = nl * sqrt(nv2 * (1.0 - a2) + a2);
  let ggxL = nv * sqrt(nl * nl * (1.0 - a2) + a2);
  return fresnelSchlick(vh, f0) * (d * 0.5 / max(ggxV + ggxL, 1e-5));
}

// Reintegrate the dominant local highlight at actual coverage locations.
// Keep the original lit color for the remainder of the pixel. No depth
// derivatives from a different layer, no history or visibility queries.
@group(0) @binding(13) var dominant:texture_2d<f32>;
@group(0) @binding(14) var shadeNormals:texture_2d<f32>;
// Fraction of a GGX reflection captured by an apparent disk. A circular
// cap projected stereographically around R has a circular boundary. Integrate
// a normalized slope distribution over that circle, including the case where
// the antipode lies inside it. The squared width at oblique angles is the
// reflected slope covariance projected along the local cap boundary normal.
fn capArea(n:vec3f,v:vec3f,l:vec3f,r:f32,slope:f32)->f32{
  let nv=clamp(dot(n,v),.0001,1.);
  let d=2.*nv*n-v;
  let mu=clamp(dot(d,l),-1.,1.);
  let cosRadius=inverseSqrt(1.+slope*slope);
  let sin2=slope*slope*cosRadius*cosRadius;
  let x=dot(n,l)-nv*mu;
  let radial=clamp(nv*nv+x*x/max(1.e-6,1.-mu*mu),0.,1.);
  let alpha=max(.0025,r*r);
  let a2=alpha*alpha*mix(nv,radial,smoothstep(0.,.5*sin2,1.-mu*mu));
  let z=(cosRadius-mu)+a2*(cosRadius+mu);
  let q=4.*a2*sin2;
  let root=sqrt(max(1.e-14,z*z+q));
  if(z>0.){return .5*q/(root*(root+z));}
  return .5*(1.-z/root);
}
// Unit radiant intensity. Keep the existing narrow-source solution and
// interpolate only when the emitter subtends a significant solid angle.
fn capLobe(n:vec3f,v:vec3f,l:vec3f,r:f32,f:vec3f,radius:f32,slope:f32,base:vec3f)->vec3f{
  let blend=smoothstep(.145,.25,slope)*(1.-smoothstep(.27,.49,r));
  if(blend<=0. || radius<=0.){return base;}
  let nv=clamp(dot(n,v),0.,1.);
  let incoming=capArea(n,v,l,r,slope)*INV_PI/max(1.e-9,radius*radius);
  let response=fresnelSchlick(nv,f)*incoming;
  return mix(base,response,blend);
}
struct TriShade {
  normalRgh:     vec4<f32>, // xyz = geometric face normal, w = roughness
  albedoMet:     vec4<f32>, // xyz = albedo (or attenuationColor if transmissive), w = metalness
  emissiveTrans: vec4<f32>, // xyz = emissive, w = transmission (>0.05 glass, <-0.05 SSS)
  uv01:          vec4<f32>, // xy = uv0, zw = uv1
  uv2Meta:       vec4<f32>, // xy = uv2, z = atlasIdx (-1 if none, 0..63), w = signed tangent code (positive if albedo flipY)
  vNormPack:     vec4<f32>, // xyz = octahedral-packed smooth vertex normals (n0, n1, n2), w = signed object/material IDs (positive for smooth)
}
fn decodeOctNormal(packedF: f32) -> vec3<f32> {
  let u = bitcast<u32>(packedF);
  let ix = f32(u & 0xffffu) * (2.0 / 65535.0) - 1.0;
  let iy = f32((u >> 16u) & 0xffffu) * (2.0 / 65535.0) - 1.0;
  var n = vec3<f32>(ix, iy, 1.0 - abs(ix) - abs(iy));
  if (n.z < 0.0) {
    let ox = (1.0 - abs(n.y)) * select(-1.0, 1.0, n.x >= 0.0);
    let oy = (1.0 - abs(n.x)) * select(-1.0, 1.0, n.y >= 0.0);
    n.x = ox;
    n.y = oy;
  }
  return normalize(n);
}
// Extra multisampled surface normals, for comparison against the differential fit.
// Decode the BLAS normal at each vertex. Interpolation happens at the
// actual four MSAA positions in the same pass that rasterizes depth.
struct CapVertex {
 @builtin(position) position:vec4f,
 @location(0) @interpolate(perspective,sample) normal:vec3f,
 @location(1) @interpolate(flat) roughness:f32,
}
@group(0) @binding(16) var<storage,read> capAttributes:array<TriShade>;
@group(0) @binding(15) var capNormalMap:texture_multisampled_2d<f32>;

@vertex fn projectCap(@builtin(vertex_index) i:u32,@builtin(instance_index) slot:u32)->CapVertex{
 let tri=triangles[i/3u];
 let pos=tri.origin.xyz+select(vec3f(0.),tri.u.xyz,i%3u==1u)+select(vec3f(0.),tri.v.xyz,i%3u==2u);
 let shade=capAttributes[i/3u];
 var vertex=shade.normalRgh.xyz;
 if(shade.vNormPack.w>.5){vertex=decodeOctNormal(shade.vNormPack[i%3u]);}
 if(slot!=0u){vertex=coverage.capTransforms[slot]*vertex;}
 return CapVertex(coverage.transforms[slot]*vec4f(pos,1.),vertex,select(select(0.,(129.+126.*sqrt(clamp(dot(shade.albedoMet.xyz,vec3f(.2126,.7152,.0722)),0.,1.)))/255.,shade.uv2Meta.z<0. && shade.albedoMet.a<.09 && shade.normalRgh.w>.20 && abs(shade.emissiveTrans.w)<.001 && dot(abs(shade.emissiveTrans.xyz),vec3f(1.))<.00001),shade.normalRgh.a,shade.albedoMet.a>.35 && shade.normalRgh.a>.055 && shade.normalRgh.a<.45 && shade.uv2Meta.z<0.));
}
@fragment fn storeCap(inputData:CapVertex)->@location(0) vec4f{
 let n=inputData.normal;
 var oct=n.xy/max(1.e-8,dot(abs(n),vec3f(1.)));
 if(n.z<0.){oct=(1.-abs(oct.yx))*select(vec2f(-1.),vec2f(1.),oct>=vec2f(0.));}
 let packed=vec2u(clamp(round((oct*.5+.5)*4095.),vec2f(0.),vec2f(4095.)));
 let bytes=vec3u(packed.x&255u,packed.y&255u,(packed.x>>8u)|((packed.y>>8u)<<4u));
 return vec4f(vec3f(bytes)/255.,inputData.roughness);
}
fn capRead(p:vec2i,sample:i32)->vec4f{
 let v=textureLoad(capNormalMap,p,sample);
 let b=vec3u(round(v.rgb*255.));
 let u=b.xy+vec2u(b.z&15u,b.z>>4u)*256u;
 let s=vec2f(u)*(2./4095.)-1.;
 var n=vec3f(s,1.-abs(s.x)-abs(s.y));
 if(n.z<0.){let t=(1.-abs(s.yx))*select(vec2f(-1.),vec2f(1.),s>=vec2f(0.));n=vec3f(t,n.z);}
 return vec4f(normalize(n),select(v.w,0.,v.w>.49));
}
fn brightness(x:vec3f)->f32{return max(x.r,max(x.g,x.b));}
fn lobe(pos:vec3f,n:vec3f,r:f32,light:u32)->f32{
  let axis=coverage.emitters[2u*light];
  let d=axis.xyz-select(pos,vec3f(0.),axis.w>.5);
  let dist2=max(dot(d,d),1.e-6);
  let inv=inverseSqrt(dist2);
  let L=d*inv;
  let V=normalize(coverage.eye.xyz-pos);
  let radius=coverage.emitters[2u*light+1u].w*select(inv,1.,axis.w>.5);
  let irradiance=max(dot(n,L),0.)/select(max(.08,dist2),1.,axis.w>.5);

  let base=evalFiniteGGX(n,V,L,vec3f(1.),r,radius).x*irradiance;
  if(axis.w==0. && radius>.145){
    return capLobe(n,V,L,r,vec3f(1.),coverage.emitters[2u*light+1u].w,radius,vec3f(base)).x;
  }
  return base;
}
// Reconstruct small metal surfaces in the current frame, including those
// for which the center sample falls on the wall. The four projected normals
// and a neighboring sample of the material travel separately from color.
@group(0) @binding(17) var capPaint:texture_2d<f32>;

fn bandRadiance(X:vec3f,N:vec3f,V:vec3f,r:f32,F:vec3f,vis:vec2f,spread:vec3f)->vec3f{
  var rgb=vec3f(0.);
  for(var i=0u;i<2u;i++){
    let src=coverage.emitters[2u*i];
    let flux=coverage.emitters[2u*i+1u];
    let a=src.xyz-select(X,vec3f(0.),src.w>.5);
    let d2=max(.0001,dot(a,a));
    let L=a*inverseSqrt(d2);
    let slope=flux.w*select(inverseSqrt(d2),1.,src.w>.5);
    let nl=dot(N,L);
    if(nl<= -slope || vis[i]<=.0001){continue;}
    let H=normalize(V+L);
    let nv=max(dot(N,V),.001);
    var value=evalFiniteGGX(N,V,L,F,r,slope)*max(0.,nl)/select(max(.08,d2),1.,src.w>.5);
    if(src.w==0. && slope>.145){value=capLobe(N,V,L,r,F,flux.w,slope,value);}
    // Integrate the angular width of axisR small unresolved bevel along its
    // rapidly varying axis. Keep the orthogonal axis sharp and normalize by
    // the area of the broadened distribution to keep total energy bounded.
    let dn=spread-N*dot(N,spread);
    let v2=dot(dn,dn);
    let axisR=r*r;
    if(v2>.020 && v2>axisR*axisR && nl>.0001 && slope<.30){
      let T=dn*inverseSqrt(v2);
      let B=cross(N,T);
      let y=dot(H,B);
      let x=dot(H,T);
      let alpha2=axisR*axisR;
      let px=.25*slope*slope;
      let c=dot(T,V);
      let d=dot(B,V);
      let ax=alpha2+px*(1.+d*d/max(nv*nv,.03))+min(.126,.092*v2);
      let ay=alpha2+px*(1.+c*c/max(nv*nv,.03));
      let z=dot(N,H);
      let u=x*x/ax+y*y/ay+z*z;
      let D=INV_PI*inverseSqrt(ax*ay)/max(.000001,u*u);
      let gl=nl*sqrt(nv*nv*(1.-alpha2)+alpha2);
      let gv=nv*sqrt(nl*nl*(1.-alpha2)+alpha2);
      let approx=fresnelSchlick(clamp(dot(H,V),.0,1.),F)*(nl*D*.5/max(gl+gv,1.e-5));
      let fit=(1.-smoothstep(.12,.38,dot(spread,spread)))*smoothstep(.020,.085,v2)*smoothstep(1.,6.,v2/alpha2)*(1.-smoothstep(.14,.28,slope));
      value=mix(value,approx/select(max(.08,d2),1.,src.w>.5),fit);
    }

    rgb+=value*flux.rgb*vis[i];
  }
  return rgb;
}

fn bandResolve(p:vec2i,size:vec2i,base:vec3f)->vec3f {
  if(coverage.eye.w<.5 || coverage.relight.w<.5){return base;}
  let u=(vec2f(p)+.5)*coverage.rawFromDisplay.xy+coverage.rawFromDisplay.zw-.5;
  let q=vec2i(floor(u+.5));
  if(any(q<vec2i(2)) || any(q+2>=size)){return base;}
  var tap=array<vec4f,4>();
  var refIndex=0;
  var reference=0.;
  for(var i=0;i<4;i++){
    tap[i]=capRead(p,i);
    if(tap[i].w>0. && (reference==0. || tap[i].w<reference)){
      refIndex=i;
      reference=tap[i].w;
    }
  }
  if(reference==0.){
    return glintResolve(p,size,base);
  }
  let z=depth4(p);
  let sx=vec4f(-.125,.375,-.375,.125);
  let sy=vec4f(-.375,-.125,.125,.375);
  var X=array<vec3f,4>();
  for(var i=0;i<4;i++){
    let st=(vec2f(p)+.5+vec2f(sx[i],sy[i]))/vec2f(size);
    let h=coverage.inverseVP*vec4f(st*vec2f(2.,-2.)+vec2f(-1.,1.),1.-z[i],1.);
    X[i]=h.xyz/max(.000001,h.w);
  }
  let P=X[refIndex];
  let E=coverage.eye.xyz;
  let pitch=distance(E,P)/f32(size.y);
  var N=tap[refIndex].xyz;
  if(dot(E-P,N)<0.){N=-N;}
  var support=vec4f(0.);
  var behind=vec4f(0.);
  var visible=vec2f(0.);
  var tint=vec3f(0.);
  var delta=vec3f(0.);
  var contrast=0.;
  for(var j=-1;j<=1;j++){
    for(var i=-1;i<=1;i++){
      let coord=q+vec2i(i,j);
      let hit=textureLoad(points,coord,0);
      let lum=textureLoad(color,coord,0).rgb;
      let spec=textureLoad(dominant,coord,0);
      let normal=textureLoad(shadeNormals,coord,0);
      let d=(hit.xyz-P)/pitch;
      let xy=vec2f(coord)-u;
      let fall=exp2(-1.85*dot(xy,xy));
      if(hit.w<.5 || normal.w-reference>.155 || normal.w<reference-.036 || dot(d,d)>124. || spec.w>=0.){
        behind+=vec4f(lum,1.)*fall;
        continue;
      }
      let albedo=textureLoad(capPaint,coord,0);
      let C=mix(vec3f(.04),albedo.rgb,albedo.a);
      let w=fall/(1.+.03*dot(d,d));
      let code=u32(-spec.w)-1u;
      let v=vec2f(f32(code&31u),f32(code>>5u))/31.;
      support+=vec4f(max(lum-spec.rgb,vec3f(0.)),1.)*w;
      tint+=C*w;
      visible+=v*w;
      contrast=max(contrast,brightness(spec.rgb));
      let step=.72*(normal.xyz-N)*inverseSqrt(max(.52,dot(d,d)));
      if(dot(step,step)>dot(delta,delta)){delta=step;}
    }
  }
  if(support.w<.0001){return base;}
  let other=support.rgb/support.w;
  let background=behind.rgb/max(.00001,behind.w);
  let F=tint/support.w;
  let vis=visible/support.w;
  var count=0;
  var sum=vec3f(0.);
  for(var i=0;i<4;i++){
    let pos=X[i];
    if(abs(tap[i].w-reference)>.012 || distance(pos,P)>11.*pitch){
      if(behind.w<.0001){return base;}
      sum+=background;
      continue;
    }
    let V=normalize(E-pos);
    let nn=select(-tap[i].xyz,tap[i].xyz,dot(V,tap[i].xyz)>0.);
    let step=(nn-N)/max(.65,distance(pos,P)/pitch);
    if(dot(step,step)>dot(delta,delta)){delta=step;}
    count++;
  }
  let strength=smoothstep(.12,.27,length(delta));
  if(strength<.001 && count==4 && contrast<.12){return base;}
  for(var i=0;i<4;i++){
    let pos=X[i];
    if(abs(tap[i].w-reference)>.012 || distance(pos,P)>11.*pitch){continue;}
    let V=normalize(E-pos);
    let nn=select(-tap[i].xyz,tap[i].xyz,dot(V,tap[i].xyz)>0.);
    let lit=bandRadiance(pos,nn,V,reference,F,vis,delta);
    sum+=other+lit;
  }
  let result=.25*sum;
  let influence=max(strength,smoothstep(.045,.2,contrast));
  return mix(base,result,select(1.,influence,count==4));
}
fn glintResolve(p:vec2i,size:vec2i,base:vec3f)->vec3f{
  if(coverage.eye.w<.5 || coverage.relight.w<.5){return base;}
  let map=coverage.rawFromDisplay;
  let uv=(vec2f(p)+.5)*map.xy+map.zw-.5;
  let middle=vec2i(floor(uv+.5));
  let limit=vec2i(textureDimensions(color));
  if(any(middle<vec2i(2)) || any(middle+2>=limit)){return base;}
  // Choose a well-conditioned, nearby sample from the visible lobe.
  var center=middle;
  var peak=0.;
  var reference=vec4f(0.);
  let anchor=vec2i(floor(uv));
  for(var i=0;i<4;i++){
    let q=anchor+vec2i(i&1,i>>1);
    let h=textureLoad(dominant,q,0);
    let t=vec2f(q)-uv;
    let e=select(brightness(h.xyz)/(1.+2.*dot(t,t)),0.,h.a>0. && h.a<1.);
    if(e>peak){peak=e;center=q;reference=h;}
  }
  if(peak<.04 || reference.w<1.){return base;}
  let rough=fract(reference.w);
  let light=u32(reference.w)-1u;
  let hit=textureLoad(points,center,0);
  let wn=textureLoad(shadeNormals,center,0);
  if(light>=8u || hit.w<.5 || dot(wn.xyz,wn.xyz)<.25){return base;}
  let P=hit.xyz;
  let N=normalize(wn.xyz);
  let eye=coverage.eye.xyz-P;
  let pitch=length(eye)/f32(size.y);
  let test=dot(normalize(eye),N);
  if(test<.04){return base;}
  let radiance=textureLoad(color,center,0).rgb;
  let fraction=brightness(reference.rgb)/max(.001,brightness(radiance));
  let weight=smoothstep(.04,.25,peak)*smoothstep(.35,.8,fraction);
  if(weight<.01){return base;}
  // Share the already computed visibility and material response. Only the
  // direct lobe is integrated at sample frequency. Treat a different layer
  // as a different source even if it is also shiny.
  let pitch2=pitch*pitch;
  var details=vec4f(0.);
  var behind=vec4f(0.);
  var change=0.;
  for(var j=-1;j<=1;j++){
    for(var i=-1;i<=1;i++){
      let q=center+vec2i(i,j);
      let W=textureLoad(points,q,0);
      let delta=W.xyz-P;
      let dn=textureLoad(shadeNormals,q,0);
      let k=vec2f(q)-uv;
      let falloff=exp2(-dot(k,k)*1.7);
      let C=textureLoad(color,q,0).rgb;
      if(W.w<.5 || dot(delta,delta)>144.*pitch2 || dot(dn.xyz,N)<.94 ||
         abs(dot(delta,N+dn.xyz))>.15*pitch || abs(wn.w-dn.w)>.03){
        behind+=vec4f(C,1.)*falloff;
        continue;
      }
      let h=textureLoad(dominant,q,0);
      let other=select(C,max(C-h.xyz,vec3f(0.)),u32(h.a)==light+1u);
      details+=vec4f(other,1.)*falloff;
      change=max(change,length(dn.xyz-N));
    }
  }
  if(details.w<.00001){return base;}
  let z=depth4(p);
  let h0=lobe(P,N,rough,light);
  if(h0<.0001){return base;}
  let residual=details.rgb/details.w;
  let bg=behind.rgb/max(.0001,behind.w);
  let sx=vec4f(-.125,.375,-.375,.125);
  let sy=vec4f(-.375,-.125,.125,.375);
  var sum=vec3f(0.);
  for(var i=0;i<4;i++){
    let st=(vec2f(p)+.5+vec2f(sx[i],sy[i]))/vec2f(size);
    let r=coverage.inverseVP*vec4f(st*vec2f(2.,-2.)+vec2f(-1.,1.),1.-z[i],1.);
    let X=r.xyz/max(.000001,r.w);
    let step=(X-P)/pitch;
    let cap=capRead(p,i);
    let nn=select(-cap.xyz,cap.xyz,dot(eye,cap.xyz)>0.);
    if(z[i]<1.e-7 || dot(step,step)>144. || abs(dot(step,N))>.9 ||
       abs(cap.w-rough)>.05 || dot(nn,N)<.90){
      if(behind.w<.0001){return base;}
      change=1.;
      sum+=bg;
    }else{
      change=max(change,length(nn-N));
      let f=lobe(X,nn,rough,light)/h0;
      sum+=residual+reference.rgb*min(f,8.);
    }
  }
  let tight=smoothstep(.04,.32,change/max(.0025,rough*rough));
  return mix(base,.25*sum,weight*tight);
}
