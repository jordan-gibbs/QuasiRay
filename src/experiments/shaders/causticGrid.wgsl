// Shared by photon deposition and full-resolution reconstruction. Keep the
// receiving mesh in the high bits of the layer and the signed axis (0..5)
// or its broad counterpart (6..11) in the low four bits.
const photonMask=262143u;
const probes=48u;
const photonBinWidth=14.;
const photonAxisMin=.56;
// A valid query cannot reach beyond half a bin from a marked cell.
const_assert photonBinWidth*.5 > 3./photonAxisMin+1.;
const photonLayerMask=15u;

fn photonAxes(v:vec3f, layer:u32)->vec3f {
  let axis=layer&photonLayerMask;
  if(axis<2u){return v.yzx;}
  if(axis<4u){return v.zxy;}
  return v;
}

// A 32-bit hash served as both table address and identity. Millions of
// lookups can then accept a completely unrelated cell. Generate a separate
// signature with different multipliers without growing the table.
fn photonKey(cell:vec3i,layer:u32)->vec2u {
  let folded=(cell<<vec3u(1))^(cell>>vec3u(31));
  let home=hashCell4(folded,layer,0xffffffffu);
  let u=bitcast<vec3u>(cell);
  let fingerprint=u.x*0x8da6b343u+u.y*0xd8163841u+u.z*0xcb1ab31fu+layer*0x9e3779b9u;
  return vec2u(home,max(fingerprint,1u));
}
fn photonSlot(home:u32,j:u32)->u32{
  return (home+j*((home>>16u)|1u))&photonMask;
}
fn photonHint(key:u32)->u32{
  return 1u<<((key>>18u)&31u);
}
