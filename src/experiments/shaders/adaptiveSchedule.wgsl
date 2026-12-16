// Classify each checkerboard parity separately in 32x8 tiles. Each tile
// reserves ranges in a frame-wide queue with one atomic add per category.
// New and direct-only rays grow from the front, carried and padding slots
// from the back. Every lane owns one slot, including partial border tiles.
struct ScheduleParams {
  dims: vec4<u32>,
  counts: vec4<u32>,
  counts2: vec4<u32>,
  cameraPos: vec4<f32>,
};
@group(0) @binding(0) var<uniform> params: ScheduleParams;
@group(0) @binding(1) var world: texture_2d<f32>;
@group(0) @binding(2) var normal: texture_2d<f32>;
@group(0) @binding(3) var albedo: texture_2d<f32>;
@group(0) @binding(4) var extra: texture_2d<f32>;
@group(0) @binding(5) var geom: texture_2d<f32>;
@group(0) @binding(6) var velocity: texture_2d<f32>;
@group(0) @binding(7) var oldWorld: texture_2d<f32>;
@group(0) @binding(8) var oldGeom: texture_2d<f32>;
@group(0) @binding(9) var moments: texture_2d<f32>;
@group(0) @binding(10) var direct: texture_2d<f32>;
@group(0) @binding(11) var jobs: texture_storage_2d<rg32uint, write>;

@group(0) @binding(12) var<storage,read_write> counters: array<atomic<u32>,4>;
var<workgroup> baseNew: u32;
var<workgroup> baseOld: u32;
var<workgroup> fresh: atomic<u32>;
var<workgroup> directOnly: atomic<u32>;
var<workgroup> baseDirect: u32;
var<workgroup> carry: atomic<u32>;

// Zero = trace. The low 30 bits hold a validated, one-based history
// index. Bit 30 also permits reusing direct and rough specular results.
// Bit 31 marks padding outside the image.
fn history(p: vec2<u32>) -> u32 {
  let size = params.dims.xy;
  if (any(p >= size)) { return 0x80000000u; }
  let frame = params.counts.z;
  let rate = (params.counts2.z >> 16u) & 3u;
  // Refresh contiguous 8x8 blocks. Odd lengths alternate the two proposals
  // and visit every jitter phase even on completely static surfaces.
  let phase = (p.x >> 3u) ^ ((p.y >> 3u) * 3u);
  let stride = max(1u, (params.counts2.z >> 19u) & 15u);
  if ((frame + phase) % stride == 0u) { return 0u; }

  let fc = vec2<i32>(p * params.counts.w);
  let w = textureLoad(world, fc, 0);
  let n = textureLoad(normal, fc, 0);
  // The camera must be stationary for at least 40 frames before a
  // dielectric can share history. Refresh scattering and refraction at
  // least once every three frames, on top of the regular tile cycle.
  let transmission = textureLoad(extra, fc, 0).x;
  let glass = transmission > 0.05;
  let scattering = transmission < -0.05;
  if (w.w < 0.5 || (!glass && textureLoad(albedo, fc, 0).w > 0.65 && n.w < 0.12)) { return 0u; }
  if (glass && (rate != 3u || (frame + phase) % 3u == 0u)) { return 0u; }
  if (scattering && (frame + phase) % 3u == 0u) { return 0u; }

  let motion = textureLoad(velocity, fc, 0).xy * vec2<f32>(size) * vec2<f32>(-0.5, 0.5);
  let q = vec2<i32>(p) + vec2<i32>(round(motion));
  if (any(q < vec2<i32>(0)) || any(q >= vec2<i32>(size))) { return 0u; }
  let oldFc = q * i32(params.counts.w);
  let prev = textureLoad(oldWorld, oldFc, 0);
  let a = textureLoad(geom, fc, 0);
  let b = textureLoad(oldGeom, oldFc, 0);
  let delta = prev.xyz - w.xyz;
  let depth = distance(params.cameraPos.xyz, w.xyz);
  let tol = clamp(depth * 0.0015, 0.0003, 0.005);
  let radius = max(depth * 0.012, 0.001);
  if (prev.w < 0.5 || a.w != b.w || dot(a.xyz,b.xyz) < 0.76 ||
      abs(dot(delta, a.xyz)) > tol || abs(dot(delta, b.xyz)) > tol ||
      dot(delta,delta) > radius * radius) { return 0u; }
  let m = textureLoad(moments, q, 0);
  if (m.z < 4.0) { return 0u; }
  let variance = max(m.y - m.x * m.x, 0.0);
  let index = u32(q.y) * size.x + u32(q.x) + 1u;
  let moving = (params.counts2.z & 0x40000u) == 0u;
  if (glass || scattering) {
    if (a.w >= 0.0 || m.z < 10.0 || dot(a.xyz,b.xyz) < 0.97) { return 0u; }
    if (glass) {
      if (any(q != vec2<i32>(p))) { return 0u; }
      return index | 0x40000000u;
    }
    if (dot(motion,motion) > 2.25) { return 0u; }
    // Keep the moving glossy lobe on wax, skin and polished stone.
    if (moving && n.w < 0.55) { return index; }
  }
  let slow = moving && dot(motion, motion) < 2.25;
  let gloss = textureLoad(albedo, fc, 0).w > 0.35 || n.w < 0.24;
  if (moving && ((gloss && !slow) || n.w < 0.21 || dot(motion,motion) > 49.0)) { return index; }
  if (variance > m.x*m.x * 8.0 + 0.04 && ((frame + phase) % 5u) == 2u) { return 0u; }
  if (gloss && (frame + phase) % 3u == 1u) { return index; }
  // Stagger one low-variance update in three on static, non-glossy surfaces.
  let vis = textureLoad(direct, q, 0);
  if (!gloss && !moving && vis.a < 0.02 && (frame + phase) % 3u == 2u) {
    return index | 0x40000000u;
  }
  if (vis.a > 0.008) { return index; }
  if (any(abs(vis.rgb - round(vis.rgb)) > vec3<f32>(0.055)) ||
      any(q < vec2<i32>(1)) || any(q + vec2<i32>(1) >= vec2<i32>(size))) { return index; }
  // Fully lit and fully shadowed pixels may stagger their neighborhood
  // check under subpixel motion. Fractional visibility always updates in motion.
  if ((!moving || slow) && (frame + phase) % 3u != 0u) { return index | 0x40000000u; }
  let x = vec2<i32>(1, 0);
  let y = vec2<i32>(0, 1);
  let v = max(abs(vis.rgb - textureLoad(direct, q+x, 0).rgb), abs(vis.rgb - textureLoad(direct, q-x, 0).rgb));
  let h = max(abs(vis.rgb - textureLoad(direct, q+y, 0).rgb), abs(vis.rgb - textureLoad(direct, q-y, 0).rgb));
  if (any(max(v, h) > vec3<f32>(0.04))) { return index; }
  return index | 0x40000000u;
}

@compute @workgroup_size(16,8)
fn main(@builtin(global_invocation_id) id: vec3<u32>,
        @builtin(local_invocation_index) lane: u32) {
  let p = vec2<u32>(id.x * 2u + ((id.y ^ params.counts.z ^ id.z) & 1u), id.y);
  let reuse = history(p);
  var i: u32;
  let primary = reuse != 0u && (reuse >> 30u) == 0u;
  if (primary) {
    i = atomicAdd(&directOnly, 1u);
  } else if (reuse == 0u) {
    i = atomicAdd(&fresh, 1u);
  } else {
    i = 127u - atomicAdd(&carry, 1u);
  }
  workgroupBarrier();
  let across = (params.dims.x + 31u) / 32u;
  if (lane == 0u) {
    baseNew = atomicAdd(&counters[id.z], atomicLoad(&fresh));
    baseDirect = atomicAdd(&counters[id.z], atomicLoad(&directOnly));
    baseOld = atomicAdd(&counters[id.z + 2u], atomicLoad(&carry));
  }
  workgroupBarrier();
  let count = across * ((params.dims.y + 7u) / 8u) * 128u;
  let k = select(select(count - 128u + i - baseOld, baseNew + i, reuse == 0u), baseDirect + i, primary);
  let group = k >> 6u;
  let slot = vec2<u32>((group % (across * 2u)) * 16u + (k & 7u) * 2u + id.z, (group / (across * 2u)) * 8u + ((k >> 3u) & 7u));
  textureStore(jobs, vec2<i32>(slot), vec4<u32>(p.x | (p.y << 16u), reuse, 0u, 0u));
}
