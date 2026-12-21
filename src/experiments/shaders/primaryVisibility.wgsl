// Keep the primary blocker traversal independent of the indirect BRDF
// branches. The output uses the same quantization as rawDirectOut.
@compute @workgroup_size(8,8)
fn visibilityPass(@builtin(global_invocation_id) id:vec3u, @builtin(local_invocation_index) laneIndex:u32){
  traversalLane = laneIndex;
  let job=traceJob(id.xy,id.z);
  if(any(job.xy>=params.dims.xy)){return;}
  let t=vec2i(job.xy);
  if((job.z&0x40000000u)!=0u){
    let i=(job.z&0x3fffffffu)-1u;
    let prev=vec2i(vec2u(i%params.dims.x,i/params.dims.x));
    textureStore(rawDirectOut,t,textureLoad(previousDirect,prev,0));
    return;
  }
  let c=vec2i(min(job.xy*params.counts.w,params.dims.zw-1u));
  let p=textureLoad(worldPosTex,c,0);
  let wn=textureLoad(worldNormTex,c,0).xyz;
  if(!(p.w>=0.5 && dot(wn,wn)>=0.05 && dot(p.xyz,p.xyz)>=0.0)){
    textureStore(rawDirectOut,t,vec4f(1.0));
    return;
  }
  let n=normalize(wn);
  let raw=textureLoad(geomNormTex,c,0).xyz;
  let gn=select(n,raw,dot(raw,raw)>0.1);
  let view=params.cameraPos.xyz-p.xyz;
  let origin=shadowOrigin(p.xyz,n,gn,view);
  let visibility=evalAnalyticalShadowVisParity(u32(max(p.w-1.0,0.0)),p.xyz,n,gn,origin,job.xy,
    shadowFrame(params.counts.z),min(params.counts.x,select(8u,3u,(params.lightMotion.x&256u)!=0u)),
    id.z==0u || spreadDiskPair(2u),textureLoad(matExtraTex,c,0).r< -0.05);
  textureStore(rawDirectOut,t,vec4f(visibility,0.0));
}
