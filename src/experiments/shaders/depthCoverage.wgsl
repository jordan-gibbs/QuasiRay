// Four unjittered depth samples identify real geometry edges even when
// both sides are opaque, share a material and lie on different objects.
// No shadow, GI, albedo or reflection samples are shaded at MSAA rate.
@group(0) @binding(2) var samples:texture_depth_multisampled_2d;
@group(0) @binding(3) var points:texture_2d<f32>;
@group(0) @binding(4) var color:texture_2d<f32>;
@group(0) @binding(5) var temporal:texture_2d<f32>;
@group(0) @binding(6) var result:texture_storage_2d<rgba16float,write>;
@group(0) @binding(7) var surfaces:texture_2d<f32>;

fn inverseDepth(q:vec2i)->f32 {
  let t=textureLoad(points,q,0);
  if(t.w<0.5){return 0.0;}
  let clip=coverage.transforms[0]*vec4f(t.xyz,1.0);
  return max(0.0,1.0-clip.z/max(0.00001,clip.w));
}
fn z4(p:vec2i)->vec4f {
  return 1.0-vec4f(textureLoad(samples,p,0),textureLoad(samples,p,1),
                      textureLoad(samples,p,2),textureLoad(samples,p,3));
}
fn cover(d:vec4f,mid:f32)->f32 {
  return dot(select(vec4f(0.0),vec4f(0.25),d>vec4f(mid)),vec4f(1.0));
}
fn fraction(p:vec2i)->f32 {
  return round(255.0*cover(z4(p),0.0))/255.0;
}
fn layerColor(p:vec2i,original:vec3f,size:vec2i)->vec3f {
  let depth=z4(p);
  if(onlyMoving && any(depth<=vec4f(0.0))){return resolvePixel(p,original,size);}
  var nearD=max(max(depth.x,depth.y),max(depth.z,depth.w));
  var farD=min(min(depth.x,depth.y),min(depth.z,depth.w));
  let x=vec2i(1,0);
  let y=vec2i(0,1);
  if(spread && all(p>vec2i(0)) && all(p<size-1)){
    let probe=1.0-vec4f(textureLoad(samples,p-x,0),textureLoad(samples,p+x,0),
                       textureLoad(samples,p-y,0),textureLoad(samples,p+y,0));
    nearD=max(nearD,max(max(probe.x,probe.y),max(probe.z,probe.w)));
    farD=min(farD,min(min(probe.x,probe.y),min(probe.z,probe.w)));
  }
  let limit=max(0.000002,nearD*0.014);
  let center=inverseDepth(p);
  let gap=nearD-farD;
  // Nearly all pixels have full coverage on a single layer.
  if(gap<limit && abs(center-nearD)<limit*2.0){return original;}
  if(onlyMoving){
    // An unrelated stationary edge must not switch reconstruction when
    // a different object starts moving on the other side of the frame.
    var activeEdge=false;
    for(var j=-1;j<=1;j++){
      for(var i=-1;i<=1;i++){
        let q=clamp(p+vec2i(i,j),vec2i(0),size-1);
        if(textureLoad(surfaces,q,0).w>0.5){activeEdge=true;}
      }
    }
    if(!activeEdge){return original;}
  }
  let mid=0.5*(nearD+farD);
  var mixNear=cover(depth,mid);
  if(spread && gap>limit && all(p>vec2i(0)) && all(p<size-1)){
    let l=cover(z4(p-x),mid);
    let r=cover(z4(p+x),mid);
    let t=cover(z4(p-y),mid);
    let b=cover(z4(p+y),mid);
    let tangent=vec2f(abs(t-b),abs(l-r));
    let w=vec2f(0.12)+tangent*0.24;
    mixNear=(mixNear+dot(w,vec2f(l+r,t+b)))/(1.0+2.0*(w.x+w.y));
  }
  var front=vec4f(0.0);
  var back=vec4f(0.0);
  for (var j=-1;j<=1;j++){
    for(var i=-1;i<=1;i++){
      let q=clamp(p+vec2i(i,j),vec2i(0),size-1);
      // Full-scene coverage uses binding 7 for optical material tags.
      // Never reconstruct either layer from a refracted shading sample.
      if(protectGlass && abs(textureLoad(surfaces,q,0).r)>0.05){return original;}
      let d=inverseDepth(q);
      let isNear=d>mid;
      let delta=abs(d-select(farD,nearD,isNear));
      if(delta>max(2.0*limit,0.24*gap)){continue;}
      let weight=1.0/(select(0.50,0.25,spread)+f32(i*i+j*j));
      let s=vec4f(textureLoad(color,q,0).rgb,1.0)*weight;
      if(isNear){front+=s;}else{back+=s;}
    }
  }
  // A jittered center may miss the layer seen by all four depth samples.
  if(gap<limit){
    let both=front+back;
    if(both.w<=0.0){return original;}
    return both.rgb/both.w;
  }
  if(front.w<=0.0 || back.w<=0.0){return original;}
  let shade=mix(back.rgb/back.w,front.rgb/front.w,mixNear);
  return mix(original,shade,select(1.0,0.68,integrate || onlyMoving)*smoothstep(limit,limit*2.5,gap));
}

@compute @workgroup_size(8,8)
fn resolve(@builtin(global_invocation_id) id:vec3u){
  let size=vec2i(textureDimensions(temporal));
  let p=vec2i(id.xy);
  if(any(p>=size)){return;}
  let c=textureLoad(temporal,p,0);
  textureStore(result,p,vec4f(layerColor(p,c.rgb,size),c.a));
}
