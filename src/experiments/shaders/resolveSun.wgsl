// Integrate a compact, surface-checked footprint in native visibility,
// before applying albedo and specular. All taps come from this frame.
fn resolveSun(c:vec2i,tap:vec4f,v:vec3f)->vec3f {
  let activeBits=u32(tap.a*0.5);
  let bits=vec3u(1u,2u,4u);
  let gn=textureLoad(geomNormTex,c,0);
  let p=textureLoad(worldPosTex,c,0).xyz;
  let span=distance(p,params.cameraPos.xyz)/f32(params.dims.y);
  let missing=(tap.rgb<vec3f(-1.5))&vec3<bool>(qr_halfDisk);
  var sum=select(tap.rgb,vec3f(0.0),missing);
  var weight=select(vec3f(1.0),vec3f(0.0),missing);
  let optical=qr_velocityPath && tap.a>=16.0;
  var totalStep=vec3f(0.0);
  var cone=(activeBits&16u)!=0u;
  let projections=(bits & vec3u(activeBits>>5u))!=vec3u(0u);
  let radii=vec3f(params.lights[0].colorInt.w,params.lights[1].colorInt.w,params.lights[2].colorInt.w);
  let disks=(radii>vec3f(0.)) & (radii<vec3f(.3)) & vec3<bool>(
    params.lights[0].posType.w>=.5,params.lights[1].posType.w>=.5,params.lights[2].posType.w>=.5);
  let single=params.cfg2.x==1u;
  let activeSun=select(disks,vec3<bool>(disks.x),single) &
    ((bits&vec3u(activeBits))!=vec3u(0u)) & vec3<bool>(optical);
  let resolvedDisk=select(projections,vec3<bool>(projections.x),single);
  let sampledDisk=activeSun & !resolvedDisk;
  var sunNeighbors=0u;
  var across2=0.;
  let primary=params.lights[0].posType.xyz;
  let direction=primary*inverseSqrt(max(1.e-8,dot(primary,primary)));
  var sunGradient=vec2f(0.);
  var sunAxial=vec2f(0.);
  var sunDiag=vec2f(0.);
  let solar=vec3<bool>(params.lights[0].posType.w>=0.5,params.lights[1].posType.w>=0.5,params.lights[2].posType.w>=0.5);
  for(var i=0;i<select(4,8,qr_velocityPath);i++) {
    var d=vec2i(select(1,0,(i&1)==1),i&1)*select(1,-1,i<2);
    if(i>=4){d=vec2i(2*(i&1)-1,(i&2)-1);}
    let other=clamp(c+d,vec2i(0),vec2i(params.dims.xy)-1);
    let value=textureLoad(taaHistTex,other,0);
    if (value.a<2.0) {continue;}
    let n=textureLoad(geomNormTex,other,0);
    let offset=textureLoad(worldPosTex,other,0).xyz-p;
    if(n.w!=gn.w || dot(n.xyz,gn.xyz)<0.97 || abs(dot(offset,gn.xyz))>0.20*span) {continue;}
    let valid=(bits & vec3u(u32(value.a*0.5)))!=vec3u(0u);
    // Only integrate shadow visibility. Texture, specular and radiance
    // stay at the center pixel. The glass pass uses a wider angular set.
    let opaque=select(0.23,select(0.32,0.10,i>=4),qr_velocityPath);
    let weights=select(vec3f(opaque),vec3f(select(1.0,0.21,i>=4)),solar & vec3<bool>(qr_arcPath));
    var coeff=select(weights,vec3f(select(0.65,0.42,i>=4)),optical);
    if(qr_halfDisk && !optical && params.cfg2.x==2u && solar.x && params.lights[1].posType.w==0. && params.lights[1].colorInt.w>0. && tap.y>=0.){
      coeff.y=mix(select(.54,.46,i>=4),opaque,smoothstep(.4,.91,abs(tap.y-value.y)));
    }
    if(qr_prismWeave && qr_arcPath && !optical && params.cfg2.x==3u){
      let localPoints=vec3<bool>(
        params.lights[0].posType.w==0. && params.lights[0].colorInt.w>0.,
        params.lights[1].posType.w==0. && params.lights[1].colorInt.w>0.,
        params.lights[2].posType.w==0. && params.lights[2].colorInt.w>0.);
      coeff=select(coeff,mix(vec3f(.9),vec3f(opaque),smoothstep(vec3f(.45),vec3f(.95),abs(value.rgb-tap.rgb))),localPoints);
    }
    // Trust the projection when the surrounding stencil is mixed.
    coeff=select(coeff,vec3f(.014),activeSun & resolvedDisk);
    let w=select(vec3f(0.0),coeff,valid & (value.rgb>=vec3f(0.0)));
    if(qr_arcPath && i<4){totalStep+=select(vec3f(0.0),abs(value.rgb-tap.rgb),w>vec3f(0.0));}
    // Primary visibility only. Use paired second differences and a Sobel
    // gradient on the same plane. Incomplete neighborhoods use the old path.
    sunNeighbors+=select(0u,1u,w.x>0. && all(other==c+d));
    cone=cone && (u32(value.a)&32u)!=0u;
    if(i<4 && dot(n.xyz,gn.xyz)>.998 && abs(dot(offset,gn.xyz))<=.04*span &&
       dot(offset,offset)<=324.*span*span){
      let across=offset-direction*dot(offset,direction);
      across2=max(across2,dot(across,across));
    }
    let change=value.r-tap.r;
    let f=vec2f(d);
    sunGradient+=f*(change*select(2.,1.,i>=4));
    if(i<4){sunAxial+=abs(f)*change;}
    else{sunDiag+=vec2f(1.,f.x*f.y)*change;}
    sum+=value.rgb*w;
    weight+=w;
  }
  if(any(sampledDisk)){
    // Only the current visibility signal is shared. An opaque point
    // can be below the shading horizon on a normal-mapped triangle
    // even when its neighbor on the same triangle sees the full disk.
    let channels=select(vec3u(0u,1u,2u),vec3u(0u),single);
    let rays=mat3x3f(params.lights[0].posType.xyz,params.lights[channels.y].posType.xyz,params.lights[channels.z].posType.xyz);
    let invLen=inverseSqrt(max(vec3f(1e-10),vec3f(dot(rays[0],rays[0]),dot(rays[1],rays[1]),dot(rays[2],rays[2]))));
    let radius=max(vec3f(.001),select(radii,vec3f(radii.x),single));
    let nf=textureLoad(worldNormTex,c,0).xyz;
    let angle=(nf*rays)*invLen*inverseSqrt(max(.0001,dot(nf,nf)));
    let edge=(angle-.001)*inverseSqrt(max(vec3f(.0001),1.-angle*angle))/radius;
    let here=clamp(edge,vec3f(-1.),vec3f(1.));
    var total=vec3f(0.);
    var weights=vec3f(0.);
    for(var j=-2;j<=2;j++){
      for(var k=-2;k<=2;k++){
        let q=c+vec2i(k,j);
        if(any(q<vec2i(0)) || any(q>=vec2i(params.dims.xy))){continue;}
        let a=textureLoad(taaHistTex,q,0);
        if(a.a<2.){continue;}
        let n=textureLoad(geomNormTex,q,0);
        let d=textureLoad(worldPosTex,q,0).xyz-p;
        if(n.w!=gn.w || dot(n.xyz,gn.xyz)<.97 || abs(dot(d,gn.xyz))>.2*span){continue;}
        let valid=(bits&vec3u(u32(a.a*.5)))!=vec3u(0u);
        // The tent gives equal weight to the nine phases on a flat
        // receiver. Reject missing lanes, material boundaries and
        // incompatible tangent planes before normalizing each channel.
        let kernel=f32((3-abs(k))*(3-abs(j)));
        let normal=textureLoad(worldNormTex,q,0).xyz;
        let tilt=(normal*rays)*invLen*inverseSqrt(max(.0001,dot(normal,normal)));
        let cut=(tilt-.001)*inverseSqrt(max(vec3f(.0001),1.-tilt*tilt))/radius;
        let gap=abs(here-clamp(cut,vec3f(-1.),vec3f(1.)));
        let trust=1.-smoothstep(vec3f(.075),vec3f(.60),gap);
        // Four samples can disagree on two rays in an ordinary
        // half-shadow. Above that, taper toward zero support at a
        // fully opposed silhouette. A single source shares a gate
        // across its spectrum so a tinted edge keeps its hue.
        let jump=a.rgb-tap.rgb;
        let delta=abs(select(jump,vec3f(dot(jump,vec3f(.2126,.7152,.0722))),single));
        let coverage=1.-smoothstep(vec3f(.5),vec3f(1.),delta);
        let w=select(vec3f(0.),kernel*trust*coverage,valid & (a.rgb>=vec3f(0.)));
        total+=a.rgb*w;
        weights+=w;
      }
    }
    sum=select(sum,total,sampledDisk);
    weight=select(weight,weights,sampledDisk);
  }
  // A wide penumbra needs virtually no pixel filter. Integrate more
  // where axial steps indicate an edge narrower than a pixel. Change
  // only solar visibility and leave material and emission unchanged.
  var area=0.;
  if(qr_prismWeave && solar.x && (!optical || (activeBits&16u)!=0u) && tap.x>=0. &&
     (activeBits&1u)!=0u && dot(gn.xyz,direction)>.05 && params.lights[0].colorInt.w>0.){
    let cosine=dot(params.cameraPos.xyz-p,gn.xyz)/max(1.e-5,span*f32(params.dims.y));
    let range=smoothstep(.04,.065,cosine)*(1.-smoothstep(.27,.34,cosine));
    area=range*smoothstep(1.7,2.8,sqrt(across2)/max(span,1.e-6));
  }
  if(qr_arcPath && (!optical || (cone && sunNeighbors==8u))){
    let completeSun=qr_prismWeave && solar.x && (activeBits&1u)!=0u && tap.x>=0. &&
      params.lights[0].colorInt.w>0. && sunNeighbors==8u;
    let scale=0.05+0.10*clamp((totalStep-1.4)/0.6,vec3f(0.0),vec3f(1.0));
    // Keep the cardinal reconstruction on deliberately unsampled lanes.
    let centered=solar & !missing & vec3<bool>(!optical);
    sum=select(sum,tap.rgb+(sum-tap.rgb)*scale,centered);
    weight=select(weight,1.0+(weight-1.0)*scale,centered);
    if(completeSun){
      // Model a locally straight shadow. Match a unit square pixel's
      // normal variance 1/12. Extra support is parallel to the contour.
      // At the center of a narrow shadow the gradient can vanish.
      // Second derivatives keep its direction visible there too.
      let g=sunGradient;
      let h=sunAxial;
      let crossTerm=.25*sunDiag.y;
      let tensor=g*g+8.*(h*h+crossTerm*crossTerm);
      let xy=g.x*g.y+8.*crossTerm*(h.x+h.y);
      let k=.195/(.0064+tensor.x+tensor.y);
      let axialWeight=vec2f(1./24.)+k*(tensor.yx-abs(xy));
      let diagTerm=.5*k*(abs(xy)*sunDiag.x-xy*sunDiag.y);
      let estimate=mix(clamp(tap.x+dot(axialWeight,sunAxial)+diagTerm,0.,1.),tap.x,area*.76);
      if(cone && params.cfg2.x==1u){return vec3f(estimate);}
      sum.x=estimate;weight.x=1.;
    }
  }
  let amount=tap.a-2.0*f32(activeBits);
  let fallback=select(v,mix(v,tap.rgb,amount),tap.rgb>=vec3f(0.0));
  let ok=(tap.rgb>=vec3f(0.0)) | (missing & (weight>vec3f(0.5)));
  var resolved=select(fallback,sum/max(weight,vec3f(0.001)),((bits&vec3u(activeBits))!=vec3u(0u)) & ok);
  if(area>0. && !((cone || !optical) && sunNeighbors==8u)){
    if(optical && params.cfg2.x==1u){return mix(resolved,tap.rgb,.76*area);}
    resolved.x=mix(resolved.x,tap.x,.76*area);
    if(params.cfg2.x==1u){return vec3f(resolved.x);}
  }
  // A lone opaque light owns one scalar visibility, copied to RGB by
  // mainContact. Only its first lane receives the high-resolution filter.
  // Using the other two unfiltered lanes as color creates false fringes.
  // windowVisibility marks all three bits for a single transmissive light,
  // so independent Beer-Lambert channels remain intact.
  if(params.cfg2.x==1u && activeBits==1u){return vec3f(resolved.x);}
  return resolved;
}
