// The first three sources have their own filtered channels. For slots 3–7,
// shade separate, short connections at the secondary grid rate. Store in
// the former emissive scratch after ReSTIR has consumed it. A screen tile
// cannot transfer a shadow between two sources just because they overlap.
fn additionalSample(i:u32,j:u32,cell:vec2u,position:vec3f,n:vec3f,gn:vec3f,origin:vec3f)->vec4f {
  let l=params.lights[i];
  let angle=select(.03125,.15625,((cell.x^cell.y)&1u)!=0u);
  // Each cell traces two opposing pairs centered on the rectangle.
  // The four phases cover all 16 strata in a 4 x 4 grid, with each
  // marginal sampled once per sixteenth. No frame-dependent rotation.
  let phase=(cell.x&1u)+2u*(cell.y&1u);
  let pairs=array<vec4f,4>(
    vec4f(1.,5.,11.,-15.),vec4f(9.,3.,-7.,13.),
    vec4f(-3.,9.,-13.,-7.),vec4f(-5.,1.,15.,11.));
  let axes=pairs[phase];
  let offset=select(axes.xy,axes.zw,(j&1u)!=0u)*select(1./32.,-1./32.,j>=2u);
  let u=select(vec2f(.45,angle+.25*f32(j)),.5+offset,l.posType.w< -.5);
  let ray=glassLightAt(i,position,u);
  let cosine=max(0.,dot(n,ray.dir));
  // The LTC shading pass already integrates the unoccluded rectangle.
  // Estimate the fraction of incident energy that reaches this surface.
  let weight=select(1.,cosine*dot(ray.flux,vec3f(.2126,.7152,.0722)),l.posType.w< -.5);
  if(cosine<=.0001){return vec4f(0.,0.,0.,weight);}
  if((qr_earlyShadow || qr_receiverPair) && (params.counts2.z & 1u)==0u){
    // Opaque scenes need no sorting or material lookup. Match the
    // ordered traversal's origin and terminator adjustments exactly.
    let lift=max(0.,dot(n,ray.dir)-dot(gn,ray.dir));
    let start=origin+n*min(lift*.005,.003);
    let near=.0003+min(lift*.004,.003);
    let blocked=traceSurface(start,ray.dir,near,ray.maxT,true).hit;
    return vec4f(select(vec3f(weight),vec3f(0.),blocked),weight);
  }
  return vec4f(glassVisibility(origin,ray,n,gn).rgb*weight,weight);
}
fn reducedLight(sum:vec4f)->f32 {
  return select(1.,clamp(dot(sum.xyz,vec3f(.2126,.7152,.0722))/max(1.e-18,sum.w),0.,1.),sum.w>1.e-18);
}

@compute @workgroup_size(8,8)
fn additionalVisibility(@builtin(global_invocation_id) gid:vec3u,@builtin(local_invocation_index) local:u32){
  traversalLane=local;
  if(any(gid.xy>=params.dims.xy)){return;}
  let c=vec2i(min(gid.xy*params.counts.w,params.dims.zw-1u));
  let wp=textureLoad(worldPosTex,c,0);
  var result=vec4f(1.,1.,1.,1023.);
  let wn=textureLoad(worldNormTex,c,0).xyz;
  if(wp.w>.5 && dot(wn,wn)>.1){
    let n=normalize(wn);
    let raw=textureLoad(geomNormTex,c,0).xyz;
    let gn=select(n,raw,dot(raw,raw)>.1);
    let origin=shadowOrigin(wp.xyz,n,gn,params.cameraPos.xyz-wp.xyz);
    // Two 5-bit visibilities fit in the exact integer range of binary16.
    var last=vec2u(31u);
    for(var i=3u;i<min(params.counts.x,8u);i++){
      let l=params.lights[i];
      let dir=select(l.posType.xyz-wp.xyz,l.posType.xyz,l.posType.w>=.5);
      if(all(l.colorInt.rgb<=vec3f(0.)) || dot(dir,dir)<1.e-10){continue;}
      let taps=select(1u,4u,l.colorInt.w>0. || l.posType.w< -.5);
      var vis=vec4f(0.);
      for(var j=0u;j<taps;j++){
        vis+=additionalSample(i,j,gid.xy,wp.xyz,n,gn,origin);
      }
      let v=reducedLight(vis);
      if(i<6u){result[i-3u]=v;}else{last[i-6u]=u32(round(v*31.));}
    }
    result.w=f32(last.x+32u*last.y);
  }
  textureStore(rawDirectOut,vec2i(gid.xy),result);
}

// Each 2x2 lane group traces the four fixed samples of one source at
// the same receiver. Keep original addition order for colored glass.
// Clamped padding lanes at the bottom/right also reach both barriers.
var<workgroup> lightSamples:array<vec4f,64>;
@compute @workgroup_size(8,8)
fn additionalQuad(@builtin(global_invocation_id) gid:vec3u,@builtin(local_invocation_index) local:u32){
  traversalLane=local;
  let xy=gid.xy>>vec2u(1u);
  let j=(gid.x&1u)+2u*(gid.y&1u);
  let c=vec2i(min(xy*params.counts.w,params.dims.zw-1u));
  let wp=textureLoad(worldPosTex,c,0);
  let wn=textureLoad(worldNormTex,c,0).xyz;
  let activeReceiver=wp.w>.5 && dot(wn,wn)>.1 && all(xy<params.dims.xy);
  let n=normalize(wn);
  let raw=textureLoad(geomNormTex,c,0).xyz;
  let gn=select(n,raw,dot(raw,raw)>.1);
  let origin=shadowOrigin(wp.xyz,n,gn,params.cameraPos.xyz-wp.xyz);
  var last=vec2u(31u);
  var result=vec4f(1.,1.,1.,1023.);
  for(var i=3u;i<min(params.counts.x,8u);i++){
    let l=params.lights[i];
    let dir=select(l.posType.xyz-wp.xyz,l.posType.xyz,l.posType.w>=.5);
    let taps=select(1u,4u,l.colorInt.w>0. || l.posType.w< -.5);
    let used=activeReceiver && any(l.colorInt.rgb>vec3f(0.)) && dot(dir,dir)>=1.e-10;
    var vis=vec4f(0.);
    if(used && j<taps){vis=additionalSample(i,j,xy,wp.xyz,n,gn,origin);}
    lightSamples[local]=vis;
    workgroupBarrier();
    if(used && j==0u){
      let sum=vis+lightSamples[local+1u]+lightSamples[local+8u]+lightSamples[local+9u];
      let v=reducedLight(sum);
      if(i<6u){result[i-3u]=v;}else{last[i-6u]=u32(round(v*31.));}
    }
    workgroupBarrier();
  }
  if(j==0u && all(xy<params.dims.xy)){
    result.w=f32(last.x+32u*last.y);
    textureStore(rawDirectOut,vec2i(xy),result);
  }
}

// The last two lights share one binary16 channel. Unpack before
// interpolation so a shadow in one lane cannot darken the other.
fn unpackPair(value:f32)->vec2f {
  let bits=u32(value);
  return vec2f(vec2u(bits&31u,bits>>5u))*(1./31.);
}
@compute @workgroup_size(8,8)
fn additionalReceiver(@builtin(global_invocation_id) id:vec3u) {
  if(any(id.xy>=params.dims.xy)){return;}
  let q=vec2i(id.xy);
  let c=vec2i(min(id.xy*params.counts.w,params.dims.zw-1u));
  let center=textureLoad(rawDirectIn,q,0);
  let wp=textureLoad(worldPosTex,c,0);
  let gn=textureLoad(geomNormTex,c,0);
  if(wp.w<.5){textureStore(rawDirectOut,q,center);return;}
  let mask=(params.lightMotion.x>>16u)&31u;
  let soft=(vec4u(mask)&vec4u(1u,2u,4u,8u))!=vec4u(0u);
  let extra=(mask&16u)!=0u;
  let sigma=max(.0004,.22*distance(wp.xyz,params.cameraPos.xyz)/f32(params.dims.y));
  let pair=unpackPair(center.w);
  // A separable [1 2 1] tent gives each of the four phases the same
  // total weight on a complete footprint. Only share coplanar hits.
  var sum=center.xyz*4.;
  var last=pair*4.;
  var mass=4.;
  var interior=min(center.xyz,1.-center.xyz);
  var more=min(pair,1.-pair);
  for(var y=-1;y<=1;y++){
    for(var x=-1;x<=1;x++){
      if((x|y)==0){continue;}
      let t=q+vec2i(x,y);
      if(any(t<vec2i(0))||any(t>=vec2i(params.dims.xy))){continue;}
      let p=min(t*i32(params.counts.w),vec2i(params.dims.zw)-1);
      let n=textureLoad(geomNormTex,p,0);
      let hit=textureLoad(worldPosTex,p,0);
      if(hit.w<.5 || n.w!=gn.w || dot(n.xyz,gn.xyz)<.985 || abs(dot(hit.xyz-wp.xyz,gn.xyz))>sigma){continue;}
      let weight=select(1.,2.,x*y==0);
      let tap=textureLoad(rawDirectIn,t,0);
      sum+=weight*tap.xyz;
      interior=max(interior,min(tap.xyz,1.-tap.xyz));
      if(params.counts.x>6u){
        let v=unpackPair(tap.w);
        last+=weight*v;
        more=max(more,min(v,1.-v));
      }
      mass+=weight;
    }
  }
  // Fall back to the local quadrature at silhouettes and leave a
  // binary visibility step alone when no sample sees a penumbra.
  let cover=smoothstep(11.,16.,mass);
  let v=select(center.xyz,mix(center.xyz,sum/mass,cover),soft.xyz & (interior>vec3f(.001)));
  var packed=center.w;
  if(params.counts.x>6u){
    let tails=select(pair,mix(pair,last/mass,cover),vec2<bool>(soft.w,extra) & (more>vec2f(.001)));
    let bits=vec2u(round(saturate(tails)*31.));
    packed=f32(bits.x+32u*bits.y);
  }
  textureStore(rawDirectOut,q,vec4f(v,packed));
}
