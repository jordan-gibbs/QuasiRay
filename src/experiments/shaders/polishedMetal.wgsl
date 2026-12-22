// Both the reflection dispatch and the lighting resolve sample native pixels.
const nativeMetalLimit=.58;

// Angular change per pixel, in units of microfacet slope. Take the smaller
// one-sided difference on each axis to avoid measuring across a silhouette.
fn glossSlope(p:vec2i,n:vec3f,alpha:f32)->f32{
  let x=vec2i(1,0);
  let dx=min(distance(n,textureLoad(worldNormTex,p+x,0).xyz),
             distance(n,textureLoad(worldNormTex,p-x,0).xyz));
  let dy=min(distance(n,textureLoad(worldNormTex,p+x.yx,0).xyz),
             distance(n,textureLoad(worldNormTex,p-x.yx,0).xyz));
  return max(dx,dy)/max(.003,alpha);
}

fn glossTraceWeight(p:vec2i,roughness:f32)->f32{
  if(roughness<=.35){return 0.;}
  let slope=glossSlope(p,textureLoad(worldNormTex,p,0).xyz,roughness*roughness);
  let curved=smoothstep(.08,.18,slope);
  return mix(smoothstep(.35,.41,roughness),smoothstep(.48,nativeMetalLimit,roughness),curved);
}
