// The first three sources have their own filtered channels. For slots 3–7,
// shade separate, short connections at the secondary grid rate. Store in
// the former emissive scratch after ReSTIR has consumed it. A screen tile
// cannot transfer a shadow between two sources just because they overlap.
fn additionalSample(i:u32,j:u32,taps:u32,angle:f32,position:vec3f,n:vec3f,gn:vec3f,origin:vec3f)->vec3f {
  let l=params.lights[i];
  let p=(f32(j)+.5)/f32(taps);
  let u=select(vec2f(.45,angle+.25*f32(j)),vec2f(p,fract(3.*p+angle)),l.posType.w< -.5);
  let ray=glassLightAt(i,position,u);
  if(dot(n,ray.dir)<=.0001){return vec3f(0.);}
  if((qr_earlyShadow || qr_receiverPair) && (params.counts2.z & 1u)==0u){
    // Opaque scenes need no sorting or material lookup. Match the
    // ordered traversal's origin and terminator adjustments exactly.
    let lift=max(0.,dot(n,ray.dir)-dot(gn,ray.dir));
    let start=origin+n*min(lift*.005,.003);
    let near=.0003+min(lift*.004,.003);
    let blocked=traceSurface(start,ray.dir,near,ray.maxT,true).hit;
    return select(vec3f(1.),vec3f(0.),blocked);
  }
  return glassVisibility(origin,ray,n,gn).rgb;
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
      var vis=vec3f(0.);
      // Interleaved quadrature, no random rotation on a stationary view.
      let angle=select(.03125,.15625,((gid.x^gid.y)&1u)!=0u);
      for(var j=0u;j<taps;j++){
        vis+=additionalSample(i,j,taps,angle,wp.xyz,n,gn,origin);
      }
      let v=clamp(dot(vis,vec3f(.2126,.7152,.0722))/f32(taps),0.,1.);
      if(i<6u){result[i-3u]=v;}else{last[i-6u]=u32(round(v*31.));}
    }
    result.w=f32(last.x+32u*last.y);
  }
  textureStore(rawDirectOut,vec2i(gid.xy),result);
}

// Each 2x2 lane group traces the four fixed samples of one source at
// the same receiver. Keep original addition order for colored glass.
// Clamped padding lanes at the bottom/right also reach both barriers.
var<workgroup> lightSamples:array<vec3f,64>;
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
    let angle=select(.03125,.15625,((xy.x^xy.y)&1u)!=0u);
    var vis=vec3f(0.);
    if(used && j<taps){vis=additionalSample(i,j,taps,angle,wp.xyz,n,gn,origin);}
    lightSamples[local]=vis;
    workgroupBarrier();
    if(used && j==0u){
      let sum=vis+lightSamples[local+1u]+lightSamples[local+8u]+lightSamples[local+9u];
      let v=clamp(dot(sum,vec3f(.2126,.7152,.0722))/f32(taps),0.,1.);
      if(i<6u){result[i-3u]=v;}else{last[i-6u]=u32(round(v*31.));}
    }
    workgroupBarrier();
  }
  if(j==0u && all(xy<params.dims.xy)){
    result.w=f32(last.x+32u*last.y);
    textureStore(rawDirectOut,vec2i(xy),result);
  }
}
