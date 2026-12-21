// Integrate radiance on a curved metal footprint before temporal upscaling.
// Sample only visible nearby points with compatible material and geometry.
// Prefix of the existing trace uniform, including world-space camera position.
struct Frame {
  dims:vec4u,
  counts:vec4u,
  counts2:vec4u,
  camera:vec4f,
}
@group(0) @binding(0) var<uniform> frame:Frame;
@group(0) @binding(1) var raw:texture_2d<f32>;
@group(0) @binding(2) var normal:texture_2d<f32>;
@group(0) @binding(3) var albedo:texture_2d<f32>;
@group(0) @binding(4) var point:texture_2d<f32>;
@group(0) @binding(5) var result:texture_storage_2d<rgba16float,write>;

@group(0) @binding(6) var geometry:texture_2d<f32>;
@group(0) @binding(7) var extra:texture_2d<f32>;

@compute @workgroup_size(8,8)
fn metalResolve(@builtin(global_invocation_id) id:vec3u){
  let size=vec2i(textureDimensions(raw));
  let p=vec2i(id.xy);
  if(any(p>=size)){return;}
  let c=textureLoad(raw,p,0);
  let m=textureLoad(albedo,p,0);
  let n=textureLoad(normal,p,0);
  if(m.w<.9 || n.w<=.055 || n.w>=.30 || any(p<vec2i(2)) || any(p+2>=size)){
    textureStore(result,p,c);
    return;
  }
  let key=textureLoad(geometry,p,0).w;
  let surface=textureLoad(extra,p,0);
  let wp=textureLoad(point,p,0);
  if(key<0. || abs(surface.r)>.05 || surface.g>.05 || wp.w<.5){
    textureStore(result,p,c);
    return;
  }
  let v=wp.xyz;
  let span=distance(frame.camera.xyz,v)*5.0/f32(size.y);
  var total=vec4f(0.);
  var bend=0.;
  for(var j=-2;j<=2;j++){
    for(var i=-2;i<=2;i++){
      let q=p+vec2i(i,j);
      let a=textureLoad(albedo,q,0);
      if(a.w<.90 || dot(a.rgb-m.rgb,a.rgb-m.rgb)>.025){continue;}
      let xyzw=textureLoad(point,q,0);
      if(xyzw.w<.5 || textureLoad(geometry,q,0).w!=key){continue;}
      let x=textureLoad(extra,q,0);
      if(abs(x.r)>.05 || x.g>.05){continue;}
      let delta=xyzw.xyz-v;
      if(dot(delta,delta)>span*span){continue;}
      let nn=textureLoad(normal,q,0);
      if(abs(nn.w-n.w)>.045){continue;}
      // On a thin cylinder the normal changes rapidly across its width
      // and slowly along its axis. Derive the footprint from that change.
      let g=dot(n.xyz,nn.xyz);
      bend=max(bend,1.-g);
      let radiance=textureLoad(raw,q,0).rgb;
      let tone=max(0.,dot(radiance,vec3f(.2126,.7152,.0722)));
      let w=exp2(-.32*f32(i*i+j*j)-14.*max(0.,1.-g))/(1.+1.1*tone);
      total+=vec4f(radiance,1.)*w;
    }
  }
  let a=smoothstep(.004,.09,bend)*.63;
  textureStore(result,p,vec4f(mix(c.rgb,total.rgb/max(total.a,.00001),a),c.a));
}
