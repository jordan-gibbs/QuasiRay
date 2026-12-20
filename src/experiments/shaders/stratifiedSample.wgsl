// Each proposal occupies half the trace grid. Both checkerboard phases visit
// the same eight ranks in an aligned 4x4, even after adaptive job compaction.
// 2*x + y is a permutation modulo 8 on either half. A horizontal neighbor
// two pixels away gets the antipodal azimuth in the (1,3) rank-1 lattice.
//
// One PCG rotation per tile randomizes the origin. A second, pixel-local PCG
// jitters within the cell so ranks do not quantize directions into 8 rays.
// The frame-pair clock progresses once per opportunity for THIS proposal.
// Sampling phase is independent of checkerboard scheduling and queues.
fn stratifiedSample(px: vec2u, frame: u32, dim: u32, seed: u32) -> vec2f {
  let tile = px >> vec2u(2u);
  let key = pcgHash((tile.x * 1664525u) ^ (tile.y * 1013904223u) ^
                    (dim * 2246822519u) ^ (seed * 3266489917u) ^ 0x9e3779b9u);
  let jitter = pcgHash(key ^ (px.x * 374761393u) ^ (px.y * 668265263u));
  let rank = px.x * 2u + px.y;
  let lattice = vec2f((vec2u(rank) * vec2u(1u,3u)) & vec2u(7u));
  let origin = vec2f(vec2u(key & 65535u, key >> 16u)) * (1.0 / 65536.0);
  let within = vec2f(vec2u(jitter & 65535u, jitter >> 16u)) * (1.0 / 65536.0);
  let t = f32((frame >> 1u) & 1023u);
  let shift = fract(origin + t * vec2f(0.7548776662, 0.5698402910));
  return fract(shift + (lattice + within) * 0.125);
}

// The alias table consumes one flattened texel and one threshold. Split
// the latitude sample into the row and a uniform conditional fraction.
// This preserves azimuthal coverage when the width is a power of two.
fn stratifiedSkySample(px: vec2u, frame: u32, dim: u32, seed: u32, height: u32) -> vec2f {
  let u = stratifiedSample(px, frame, dim, seed);
  let h = f32(height);
  let row = u.x * h;
  return vec2f(min((floor(row) + u.y) / h, 0.99999994), fract(row));
}

// Progressive 32-stratum rank-1 lattice on either half of the 8x8 tile.
// Every 4x4 sub-tile still spans all eight coarse radial strata.
fn checkerLattice(px:vec2u,frame:u32,seed:u32)->vec2f {
  let tile=px>>vec2u(3u);
  let scramble=pcgHash((tile.x * 73856093u) ^ (tile.y * 19349663u) ^ (seed * 83492791u));
  let phase=vec2f(vec2u(scramble&65535u,scramble>>16u))*(1.0/65536.0);
  let h=pcgHash(scramble ^ (px.x*0x85157af5u) ^ (px.y*0xc2b2ae3du));
  let jitter=vec2f(vec2u(h&65535u,h>>16u))*(1.0/65536.0);
  let r=((px.x*2u+px.y)&7u)*4u+((px.x>>2u)&1u)+((px.y>>1u)&2u);
  let uv=vec2f(vec2u(r,(13u*r)&31u));
  let delta=f32((frame>>1u)&1023u)*vec2f(0.754877666,0.569840291);
  return fract(phase+delta+(uv+jitter)/32.0);
}
