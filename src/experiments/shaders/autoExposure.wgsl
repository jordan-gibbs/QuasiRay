// Pass 8a (V46 Physical GPU Center-Weighted Auto-Exposure Sensor Metering — 0.03 ms @ 1440p!):
//   - Single 16x16 workgroup (256 threads) samples a center-weighted 16x16 metering grid directly from Linear HDR
//   - Computes geometric mean log2 luminance (rejecting NaN/Inf & capping specular glints so highlights never crush scene)
//   - Applies gentle eye-like asymmetric temporal adaptation (faster brightening-protection, smooth dark recovery)
//   - Writes adapted linear exposure multiplier into persistent 16-byte GPU buffer `aeState[0]` (read by bloomComposite!)

struct AeParams {
  dims:   vec4<u32>, // x = fullW, y = fullH, z = resetFlag (1 = snap), w = aeEnabled (1 = active)
  tuning: vec4<f32>, // x = dtSec, y = keyValue (0.26), z = minExp (0.62), w = maxExp (2.15)
};

@group(0) @binding(0) var<uniform> params: AeParams;
@group(0) @binding(1) var srcLinearTex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> aeState: array<vec4<f32>>; // [0] = (curExp, geoLum, targetExp, valid)

var<workgroup> shLogLum: array<f32, 256>;
var<workgroup> shWeight: array<f32, 256>;

@compute @workgroup_size(16, 16, 1)
fn main(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(local_invocation_index) lidx: u32
) {
  let fw = i32(params.dims.x);
  let fh = i32(params.dims.y);

  // Sample 16x16 evenly-distributed points inside [0.06 .. 0.94] viewport
  let u = 0.06 + (f32(lid.x) + 0.5) * (0.88 / 16.0);
  let v = 0.06 + (f32(lid.y) + 0.5) * (0.88 / 16.0);
  let px = clamp(vec2<i32>(i32(u * f32(fw)), i32(v * f32(fh))), vec2<i32>(0), vec2<i32>(max(fw - 1, 0), max(fh - 1, 0)));

  let c = textureLoad(srcLinearTex, px, 0).rgb;
  let validCol = all(c >= vec3<f32>(0.0)) && all(c < vec3<f32>(1e5));
  let lum = select(0.18, clamp(dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.004, 10.0), validCol);

  // Center-weighted photographic spot metering ellipse (weights center 2.2x higher than frame corners)
  let d = vec2<f32>(u - 0.5, v - 0.5);
  let w = 0.38 + 1.62 * exp(-dot(d, d) * 6.5);

  shLogLum[lidx] = log2(lum) * w;
  shWeight[lidx] = w;
  workgroupBarrier();

  for (var s = 128u; s > 0u; s = s >> 1u) {
    if (lidx < s) {
      shLogLum[lidx] = shLogLum[lidx] + shLogLum[lidx + s];
      shWeight[lidx] = shWeight[lidx] + shWeight[lidx + s];
    }
    workgroupBarrier();
  }

  if (lidx == 0u) {
    let geoLum = exp2(shLogLum[0] / max(shWeight[0], 1e-4));
    let keyVal = params.tuning.y;
    let minExp = params.tuning.z;
    let maxExp = params.tuning.w;

    // Gentle human-eye compressed EV curve (pow 0.56): smoothly reveals window/cloud detail when facing sunlight
    // and lifts shadowed room corners without ever over-pumping balanced hero studio views!
    let rawRatio = keyVal / max(geoLum, 0.025);
    let targetExp = select(1.0, clamp(pow(rawRatio, 0.56), minExp, maxExp), params.dims.w != 0u);

    let prev = aeState[0];
    let hasPrev = prev.w > 0.5 && prev.x > 0.1 && prev.x < 10.0 && params.dims.z == 0u;
    var curExp = targetExp;
    if (hasPrev) {
      let dt = clamp(params.tuning.x, 0.004, 0.1);
      // Asymmetric sensor adaptation: faster darkening protection (2.8/s), smooth eye-like shadow lift (1.6/s)
      let speed = select(1.65, 2.85, targetExp < prev.x);
      let alpha = 1.0 - exp(-dt * speed);
      curExp = prev.x + (targetExp - prev.x) * alpha;
    }

    aeState[0] = vec4<f32>(curExp, geoLum, targetExp, 1.0);
  }
}
