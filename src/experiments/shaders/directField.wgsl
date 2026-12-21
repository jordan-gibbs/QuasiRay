// Storage starts after the fixed hash buckets. One invocation owns every
// row it writes, including the visibility word for all eight source slots.
// The optional rectangular source stores E and its *unnormalized* first
// directional moment separately. Averaging normalized directions would
// over-weight dim samples. Never store a total that includes another light.
struct WindowIntegral {
  energy: vec3f,
  count: f32,
  moment: vec4f,
}

fn loadWindow(row:u32) -> WindowIntegral {
  let a = bitcast<vec4f>(vec4u(hashMeta[row],hashMeta[row+1u]));
  let b = bitcast<vec4f>(vec4u(hashMeta[row+2u],hashMeta[row+3u]));
  return WindowIntegral(a.xyz,a.w,b);
}

fn extendWindow(row:u32, old:WindowIntegral, energy:vec3f, moment:vec4f) {
  // A bounded running mean keeps refining on normal static passes.
  let count = min(old.count+1.0,256.0);
  let inv = 1.0/count;
  let rgb = old.energy + inv * (energy-old.energy);
  let m = old.moment + inv * (moment-old.moment);
  putField(row,bitcast<vec2u>(rgb.xy));
  putField(row+1u,bitcast<vec2u>(vec2f(rgb.z,count)));
  putField(row+2u,bitcast<vec2u>(m.xy));
  putField(row+3u,bitcast<vec2u>(m.zw));
}
