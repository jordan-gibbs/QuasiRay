struct DirectionalCell {
  ids: vec4u,
  toBoundary: vec3f,
}

// Rigid motions preserve the local grid. Its metadata is shared by primary,
// secondary, optical and world-link queries, with no extra storage binding.
fn mobileCellLocal(rest:vec3f,slot:u32,instances:u32)->DirectionalCell{
  let rows=arrayLength(&hashMeta);
  let missing=DirectionalCell(vec4u(0xffffffffu),vec3f(0.));
  if(slot==0u || slot>=instances || instances>16u || rows<4u*(instances-1u)){return missing;}
  let h=rows-4u*(instances-slot);
  let lo=bitcast<vec3f>(vec3u(hashMeta[h],hashMeta[h+1u].x));
  let inv=bitcast<vec3f>(vec3u(hashMeta[h+2u],hashMeta[h+3u].x));
  let uvw=(rest-lo)*inv;
  if(any(uvw < -.003*inv) || any(uvw > vec3f(1.)+.003*inv)){return missing;}
  let n=hashMeta[h+3u].y;
  let dims=vec3u(n&255u,(n>>8u)&255u,n>>16u);
  let ijk=vec3u(clamp(vec3f(dims)*uvw,vec3f(0.),vec3f(dims)-1.));
  let row=rows-hashMeta[h+1u].y+2u*(ijk.x+dims.x*(ijk.y+dims.y*ijk.z));
  return DirectionalCell(vec4u(hashMeta[row],hashMeta[row+1u]),min(uvw,vec3f(1.)-uvw)/inv);
}
