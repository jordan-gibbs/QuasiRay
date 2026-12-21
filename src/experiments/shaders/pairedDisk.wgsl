// A shadow connection can start in the opaque pass and finish in the
// dielectric pass. Both stages must sample the same point on the source.
fn shadowFrame(frame:u32)->u32 {return frame+qrScreenSeed*197u;}

fn panelPair(li:u32)->bool {
  return qr_prismWeave && params.lights[li].posType.w< -0.5;
}

// Spread nearby trace cells across the two axes of a rectangular emitter.
// Keep the same strata during motion, on release and on the first draw.
// Both the opaque and the glass passes must reconstruct this exact point.
fn shadowSequence(px:vec2u,frame:u32,li:u32)->vec2f {
  let panel=qr_areaGuide && params.lights[li].posType.w< -0.5;
  let tick=select(frame,0u,panel && qr_prismWeave);
  let phase=pixelR2Sample(select(px,vec2u(qrScreenSeed,li),panel),tick,li*2u+1u);
  let uv=px.x*vec2u(1359u,1663u)+px.y*vec2u(362u,857u);
  return select(phase,fract(vec2f(uv&vec2u(2047u))*(1./2048.)+phase),panel);
}

// Invert the CDF of a linear density given its two endpoint values.
fn panelQuantile(x:f32,ab:vec2f)->f32 {
  let den=ab.x+sqrt(mix(ab.x*ab.x,ab.y*ab.y,x));
  return select(x,saturate(x*(ab.x+ab.y)/max(den,1.e-20)),den>1.e-20);
}

// The shading pass integrates the unoccluded rectangle analytically.
// Estimate the visible fraction under a bilinear approximation to its
// projected irradiance. For a planar source the light-side cosine adds
// one more inverse distance, giving max(0, n . L) / |L|^4 up to scale.
fn panelDensity(li:u32,p:vec3f,n:vec3f)->vec4f {
  let k=params.lights[li].posType.xyz-p;
  let u=params.rects[li].u.xyz;
  let v=params.rects[li].v.xyz;
  let d=dot(k,k)+dot(u,u)+dot(v,v);
  let x=vec4f(-1.,1.,-1.,1.);
  let y=vec4f(-1.,-1.,1.,1.);
  let d2=max(vec4f(1.e-8),d+2.*(x*dot(k,u)+y*dot(k,v)));
  return max(vec4f(0.),dot(k,n)+x*dot(n,u)+y*dot(n,v))/(d2*d2);
}

fn panelPoint(density:vec4f,first:vec2f,second:bool)->vec2f {
  // Reflect in the unit square before warping. A receiver under an
  // oblique panel generally needs both rays biased toward its near side.
  let s=select(first,vec2f(1.)-first,second);
  let x=panelQuantile(s.x,density.xy+density.zw);
  let y=panelQuantile(s.y,mix(density.xz,density.yw,x));
  return vec2f(x,y);
}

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
