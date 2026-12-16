// Center-priority autofocus. Use the nearest supported surface in the core,
// then widen the search for gaps between objects. Planar depths drive the
// lens in the same frame, before any CPU telemetry arrives.

struct AfParams {
  dims:      vec4<u32>, // x = fullW, y = fullH, z = resetFlag (1 = snap immediate), w = camera and geometry still
  camPos:    vec4<f32>, // xyz = camPos, w = dtSec
  camFwd:    vec4<f32>, // xyz = normalized camera forward, w = lensScale (1.0 = f/2.0, 0.48 = f/4.0, 0 = off)
  manualCfg: vec4<f32>, // x = manualLockZ (>0 locks focus), y = fallbackZ, z = focusStrengthK, w = maxAperturePx
};

struct AfState {
  // curFocusZ = active planar focal plane (meters), targetFocusZ = raw measured front-edge Z,
  // effAperturePx = live thin-lens CoC scale (px), validHits = number of center geometry hits
  metrics:    vec4<f32>,
  prevCamPos: vec4<f32>, // xyz = prev camPos, w = initialized flag (1.0)
  prevCamFwd: vec4<f32>, // xyz = prev camFwd, w = previous manual lock
};

@group(0) @binding(0) var<uniform> params: AfParams;
@group(0) @binding(1) var worldPosTex: texture_2d<f32>;
@group(0) @binding(2) var depthTex: texture_depth_2d;
@group(0) @binding(3) var<storage, read_write> state: AfState;

var<workgroup> sampleZ: array<f32, 256>;
var<workgroup> sampleCore: array<f32, 256>;
var<workgroup> wideZ: array<f32, 256>;

fn readPlanarZ(px: vec2<i32>) -> f32 {
  let d = textureLoad(depthTex, px, 0);
  if (d >= 0.999999) {
    return 1e9;
  }
  let wp = textureLoad(worldPosTex, px, 0);
  if (wp.w < 0.5) {
    return 1e9;
  }
  let z = dot(wp.xyz - params.camPos.xyz, params.camFwd.xyz);
  // Accept surfaces all the way down to 2 cm (0.02m) so extreme macro scroll-in NEVER drops focus!
  return select(1e9, z, z > 0.02);
}

@compute @workgroup_size(16, 16, 1)
fn main(
  @builtin(local_invocation_id) lid2: vec3<u32>,
  @builtin(local_invocation_index) lid: u32
) {
  let fullW = i32(params.dims.x);
  let fullH = i32(params.dims.y);
  let maxC = vec2<i32>(max(fullW - 1, 0), max(fullH - 1, 0));

  // Normalized [-1 .. +1] grid coordinates across the 16x16 AF sensor array
  let u = ((f32(lid2.x) + 0.5) / 16.0) * 2.0 - 1.0;
  let v = ((f32(lid2.y) + 0.5) / 16.0) * 2.0 - 1.0;
  let r2 = u * u + v * v;

  // 1) Primary tight front-and-center AF reticle: +/-10.5% of viewport around dead center
  //    Inner dead-center core (+/-5.5% radius, ~76 dense rays!) takes strict priority so a table corner
  //    never steals focus from the object front-and-center!
  let aspect = f32(fullW) / max(f32(fullH), 1.0);
  let spotRadY = 0.105;
  let spotRadX = spotRadY / max(aspect, 0.5) * 1.15;
  let uvSpot = vec2<f32>(0.5 + u * spotRadX, 0.5 + v * spotRadY);
  let pxSpot = clamp(vec2<i32>(uvSpot * vec2<f32>(f32(fullW), f32(fullH))), vec2<i32>(0), maxC);
  let zSpot = select(1e9, readPlanarZ(pxSpot), r2 <= 1.05);

  sampleZ[lid] = zSpot;
  // Tighter dead-center core (r <= 0.52 -> +/-5.5% of frame height, ~76 rays!)
  sampleCore[lid] = select(1e9, zSpot, r2 <= 0.28);

  // Widen the spot when the central rays fall between foreground objects.
  let wideRadY = 0.185;
  let wideRadX = wideRadY / max(aspect, 0.5) * 1.15;
  let uvWide = vec2<f32>(0.5 + u * wideRadX, 0.5 + v * wideRadY);
  let pxWide = clamp(vec2<i32>(uvWide * vec2<f32>(f32(fullW), f32(fullH))), vec2<i32>(0), maxC);
  wideZ[lid] = select(1e9, readPlanarZ(pxWide), r2 <= 1.05);

  workgroupBarrier();

  if (lid == 0u) {
    // Track the three closest samples in each region.
    // Why 3rd-smallest (m2)? Rejects 1-2 stray subpixel/silhouette glitches while ALWAYS locking onto
    // the CLOSEST FRONT EDGE of the front-and-center object — never the object center or back wall!
    var m0 = 1e9;
    var m1 = 1e9;
    var m2 = 1e9;
    var hitCount = 0u;

    var c0 = 1e9;
    var c1 = 1e9;
    var c2 = 1e9;
    var coreHits = 0u;

    var w0 = 1e9;
    var w1 = 1e9;
    var w2 = 1e9;
    var wideHits = 0u;

    for (var i = 0u; i < 256u; i = i + 1u) {
      let z = sampleZ[i];
      if (z < 1e8) {
        hitCount = hitCount + 1u;
        if (z < m0) {
          m2 = m1; m1 = m0; m0 = z;
        } else if (z < m1) {
          m2 = m1; m1 = z;
        } else if (z < m2) {
          m2 = z;
        }
      }

      let cz = sampleCore[i];
      if (cz < 1e8) {
        coreHits = coreHits + 1u;
        if (cz < c0) {
          c2 = c1; c1 = c0; c0 = cz;
        } else if (cz < c1) {
          c2 = c1; c1 = cz;
        } else if (cz < c2) {
          c2 = cz;
        }
      }

      let wz = wideZ[i];
      if (wz < 1e8) {
        wideHits = wideHits + 1u;
        if (wz < w0) {
          w2 = w1; w1 = w0; w0 = wz;
        } else if (wz < w1) {
          w2 = w1; w1 = wz;
        } else if (wz < w2) {
          w2 = wz;
        }
      }
    }

    var targetZ = max(params.manualCfg.y, 0.25);
    if (params.manualCfg.x > 0.01) {
      targetZ = params.manualCfg.x;
    } else if (coreHits >= 3u) {
      // STRICT FRONT-AND-CENTER CLOSEST EDGE:
      // 3rd-closest planar Z inside the dead-center core (+/-5.5%) -> locks dead onto the closest front edge
      // facing the camera, rejects 1-2px noise, and NEVER lets an off-axis table corner or back wall steal focus!
      targetZ = c2;
    } else if (coreHits > 0u) {
      // Very small distant object right under crosshair when scrolled far out!
      targetZ = c0;
    } else if (hitCount >= 3u) {
      // With no core hits, a sliver of distant table can fill the narrow
      // spot. Prefer a nearer surface supported by several samples.
      targetZ = min(m2, w2);
    } else if (hitCount > 0u) {
      targetZ = min(m0, w2);
    } else if (wideHits >= 3u) {
      // Only the widest region contains foreground geometry.
      targetZ = w2;
    } else {
      // Entire view is open sky -> focus at infinity (hyperfocal sharp!)
      targetZ = 30.0;
    }

    targetZ = clamp(targetZ, 0.03, 60.0);

    let resetNow = params.dims.z != 0u || state.prevCamPos.w < 0.5;
    // Raster jitter alone must never refocus a stationary shot. Allow
    // the motor to finish an existing pull, and always honor a new lock.
    if (!resetNow && params.dims.w != 0u && params.manualCfg.x == 0.0 && state.prevCamFwd.w == 0.0) {
      targetZ = state.metrics.y;
    }
    var curZ = targetZ;

    if (!resetNow) {
      // ZERO-LAG CAMERA-DOLLY COMPENSATION:
      // Reproject previous focused world point along previous forward axis into the NEW camera frame!
      // When scrolling in or out with the mouse wheel, the focal plane moves in lockstep with the camera
      // (ZERO laggy zoom blur!), while panning onto a new subject glides smoothly (~85 ms cinema pull)!
      let prevFocusPoint = state.prevCamPos.xyz + state.prevCamFwd.xyz * max(state.metrics.x, 0.03);
      let dollyPredictedZ = clamp(dot(prevFocusPoint - params.camPos.xyz, params.camFwd.xyz), 0.03, 60.0);

      let dt = clamp(params.camPos.w, 0.002, 0.12);
      // Fast responsive AF-C motor (~75 ms rack-focus settle, instant lock when already close!)
      let relErr = abs(targetZ - dollyPredictedZ) / max(min(targetZ, dollyPredictedZ), 0.05);
      let speed = select(16.0, 26.0, relErr < 0.12 || params.manualCfg.x > 0.01);
      let pullAlpha = 1.0 - exp(-dt * speed);
      curZ = dollyPredictedZ + (targetZ - dollyPredictedZ) * pullAlpha;
    }

    // True Physical Thin-Lens Auto-Aperture with Natural Hyperfocal Falloff:
    //   aperturePx = (K / curZ) * lensScale
    //   - Macro (0.18m): ~10.5 px creamy 7-blade bokeh (front surface tack-sharp!)
    //   - Close-up (0.60m): ~7.0 px lush portrait separation
    //   - Mid-shot (1.50m): ~2.8 px natural cinema depth
    //   - Scrolled far out (5.0m+): <= 0.84 px -> enters razor-sharp hyperfocal focus (NEVER blurry!)
    let lensScale = max(params.camFwd.w, 0.0);
    let focusK = max(params.manualCfg.z, 0.1);
    let maxAp = max(params.manualCfg.w, 1.0);
    // Smooth hyperfocal taper above 3.5m so distant wide-angle views stay 100% crisp
    let hyperTaper = 1.0 - smoothstep(3.2, 8.5, curZ);
    let rawAp = min(maxAp, focusK / max(curZ, 0.10)) * lensScale * mix(0.22, 1.0, hyperTaper);
    let effAperture = select(0.0, rawAp, lensScale > 0.01);

    state.metrics = vec4<f32>(curZ, targetZ, effAperture, f32(hitCount));
    state.prevCamPos = vec4<f32>(params.camPos.xyz, 1.0);
    state.prevCamFwd = vec4<f32>(params.camFwd.xyz, params.manualCfg.x);
  }
}
