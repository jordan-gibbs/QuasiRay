// A shadow connection can start in the opaque pass and finish in the
// dielectric pass. Both stages must sample the same point on the source.
fn shadowFrame(frame:u32)->u32 {return frame+qrScreenSeed*197u;}

// Both stages must also start at the same point. A millimeter of parallax
// at the receiver can move the continuation onto a neighboring light path.
fn shadowOrigin(p:vec3f,n:vec3f,gn:vec3f,view:vec3f)->vec3f {
  let d=max(length(view),1e-5);
  let divergence=1.0-max(dot(n,gn),0.0);
  let offset=clamp(d*0.0005,0.00015,0.002)+divergence*clamp(d*0.0012,0.0003,0.004);
  return p+gn*offset+view/d*clamp(d*0.00045,0.0001,0.0018);
}

// When the finite light pass refines partial shadows, rotating its input
// can switch which receivers qualify even at the same two light poses.
// During a glide use the same sample coordinates on the moving disk.
// Ordinary accumulation and paths without refinement keep the timed map.
fn guidedDisk(li:u32)->bool {
  return (params.lightMotion.x & 2048u)!=0u && params.lightMotion.z!=0u &&
         params.lights[li].posType.w==0. && params.lights[li].colorInt.w>0.;
}

// The third direct channel normally traces two rays on alternate cells.
// While this source moves, spend one on every cell so the refinement
// pass sees the same receivers on successive frames. Other channels
// already cover the full grid. A stationary third light keeps its history.
fn spreadDiskPair(li:u32)->bool {
  return qr_visibilityPass && qr_disk && qr_mapDisk && li==2u && params.counts.x>=3u &&
         (params.lightMotion.x & 4u)==0u && guidedDisk(li);
}

// Uniform disk area and azimuth. Caller adds half a turn to the second ray.
// The low 16-bit spatial map has odd determinant, so it permutes the whole
// phase grid bijectively. Optimize the projected pair axis, modulo pi.
fn pairedDisk(px: vec2u, frame: u32, li: u32, seed: u32) -> vec2f {
  let tick = select(frame, 0u, guidedDisk(li));
  let spin = pcgHash((li * 151u) ^ seed);
  let q = vec2u(spin, spin >> 16u)
        + px.x * vec2u(36353u, 6144u)
        + px.y * vec2u(52992u, 47809u)
        + tick * vec2u(3329u, 43585u);
  return (vec2f(q & vec2u(65535u)) + 0.5) * (1.0 / 65536.0);
}
