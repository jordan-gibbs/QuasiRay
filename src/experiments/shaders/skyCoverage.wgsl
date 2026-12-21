// Multisample geometry only. No material, lighting, depth write or history.
// Drawing an opaque sample twice leaves the union of the projected triangles.
@fragment fn opaque()->@location(0) f32 { return 1.0; }

@group(0) @binding(2) var coverage:texture_2d<f32>;
@group(0) @binding(3) var points:texture_2d<f32>;
@group(0) @binding(4) var color:texture_2d<f32>;
@group(0) @binding(5) var temporal:texture_2d<f32>;
@group(0) @binding(6) var result:texture_storage_2d<rgba16float,write>;

fn fraction(p:vec2i)->f32 {
  if(dense){
    let q=2*p;
    let c=textureLoad(coverage,q,0).x+textureLoad(coverage,q+vec2i(1,0),0).x
      +textureLoad(coverage,q+vec2i(0,1),0).x+textureLoad(coverage,q+vec2i(1),0).x;
    return round(c*4.0)/16.0;
  }
  return textureLoad(coverage,p,0).x;
}

@compute @workgroup_size(8,8)
fn resolve(@builtin(global_invocation_id) id:vec3u){
  let size=vec2i(textureDimensions(temporal));
  let p=vec2i(id.xy);
  if(any(p>=size)){return;}
  let c=textureLoad(temporal,p,0);
  textureStore(result,p,vec4f(resolvePixel(p,c.rgb,size),c.a));
}
