// Preset lenses use a coverage-weighted far field and a full-resolution
// near field. With temporal SR both are resolved on the jittered render grid.
// Center autofocus can drive the same optics as a fixed focus preset.

struct DofParams {
  dims:   vec4<u32>, // x = fullW, y = fullH, z = frameIndex, w = useGpuAf (1 = read live afState!)
  cam:    vec4<f32>, // xyz = camPos, w = fallbackFocusZ (meters)
  camFwd: vec4<f32>, // xyz = normalized camera forward axis, w = maxRadiusScale (1.45)
  optics: vec4<f32>, // x = fallbackAperturePx, y = maxRadiusCapPx, z = highlightBoost or preset history weight, w = preset lens
  samples: vec4f,     // xy = render jitter in pixels, z = settled sample number, w = opaque HDR lens
};

struct AfState {
  metrics:    vec4<f32>, // x = curFocusZ, y = targetFocusZ, z = effAperturePx, w = validHits
  prevCamPos: vec4<f32>,
  prevCamFwd: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: DofParams;
@group(0) @binding(1) var srcLinearTex: texture_2d<f32>;
@group(0) @binding(2) var worldPosTex: texture_2d<f32>;
@group(0) @binding(3) var depthTex: texture_depth_2d;
@group(0) @binding(4) var dstLinearTex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var<storage, read> afState: AfState;

// Return planar focus (metres) and the aperture projected onto the lens
// pass grid (pixels). Preserve the preset pupil radius as focus moves.
fn currentLens() -> vec2f {
  if (params.dims.w == 0u) { return vec2f(params.cam.w, params.optics.x); }
  let focus = max(afState.metrics.x, 0.03);
  let projected = params.optics.x * params.cam.w / focus;
  return vec2f(focus, select(afState.metrics.z, projected, params.optics.w > 0.0));
}

// Spatial interleaved gradient noise. No frame-dependent rotation.
fn staticIgn(p: vec2<i32>) -> f32 {
  return fract(52.9829189 * fract(dot(vec2<f32>(f32(p.x), f32(p.y)), vec2<f32>(0.06711056, 0.00583715))));
}

// Smoothly rounded 7-blade Leica Summilux aperture radius multiplier in [~0.92 .. 1.07]
fn iris7BladeScale(ang: f32) -> f32 {
  let N = 7.0;
  let sector = 6.2831853 / N;
  let halfSec = 3.14159265 / N;
  let a = ang + 0.24;
  let m = a - floor(a / sector) * sector - halfSec;
  let polyR = cos(halfSec) / max(cos(m), 0.72);
  // 70% curved heptagonal blades + 30% circular rounding -> authentic curved-blade cinema iris!
  return mix(1.0, polyR, 0.70) * 1.03;
}

fn evalSampleDist(coord: vec2<i32>) -> f32 {
  let rDims = textureDimensions(depthTex);
  let dispW = f32(max(params.dims.x, 1u));
  let dispH = f32(max(params.dims.y, 1u));
  let rCoord = select(
    coord,
    clamp(
      vec2<i32>(
        i32(((f32(coord.x) + 0.5) / dispW) * f32(rDims.x)),
        i32(((f32(coord.y) + 0.5) / dispH) * f32(rDims.y))
      ),
      vec2<i32>(0),
      vec2<i32>(max(i32(rDims.x) - 1, 0), max(i32(rDims.y) - 1, 0))
    ),
    rDims.x != params.dims.x || rDims.y != params.dims.y
  );
  let d = textureLoad(depthTex, rCoord, 0);
  if (d >= 0.999999) {
    return 120.0;
  }
  let wp = textureLoad(worldPosTex, rCoord, 0);
  if (wp.w < 0.5) {
    return 120.0;
  }
  // True planar camera Z-depth (matches real flat camera sensor focal plane instead of spherical shell!)
  return max(dot(wp.xyz - params.cam.xyz, params.camFwd.xyz), 0.02);
}

fn evalCoC(dist: f32, focusDist: f32, aperturePx: f32, maxR: f32) -> f32 {
  // Real optical asymmetric depth-of-field around front-edge focus plane:
  //   - Front deadband (6% of focusDist): protects micro-protrusions in front of the locked front edge
  //   - Rear deadband (11% of focusDist): keeps the entire front hemisphere/body of the focused subject razor-sharp!
  let signedDiff = dist - focusDist;
  let deadband = select(focusDist * 0.060, focusDist * 0.110, signedDiff >= 0.0);
  let absDiff = max(abs(signedDiff) - deadband, 0.0);
  if (absDiff <= 0.0) { return 0.0; }
  // Physical thin-lens Circle of Confusion (proportional to |d - S| / d * aperturePx)
  let coc = (absDiff / max(dist, 0.04)) * aperturePx;
  return clamp(coc, 0.0, maxR);
}

// Optional preset lens. Resolve all rear layers as a single background.
// Layering the near edge of every blurred object over a separately blurred
// background leaves sharp outlines at leaves, window frames and chair edges.
@group(0) @binding(6) var opticsMaterial: texture_2d<f32>;

fn renderCoord(p: vec2i) -> vec2i {
  let size = textureDimensions(worldPosTex);
  return vec2i(min((vec2f(p) + 0.5) * vec2f(size) / vec2f(params.dims.xy), vec2f(size - 1u)));
}

fn opticsDepth(q: vec2i) -> f32 {
  let wp = textureLoad(worldPosTex, q, 0);
  return select(120.0, max(dot(wp.xyz - params.cam.xyz, params.camFwd.xyz), 0.02), wp.w > 0.5);
}

// The large aperture can cover over a thousand pixels. Each disk tap
// integrates a filtered 4x4 footprint instead of picking one bright texel.
// Premultiplied coverage excludes focused objects even between tiles.
@group(0) @binding(7) var lensTiles: texture_2d<f32>;
@group(0) @binding(8) var lensSampler: sampler;

@compute @workgroup_size(8, 8)
fn prefilterLens(@builtin(global_invocation_id) id: vec3u) {
  let origin = vec2i(id.xy * 4u);
  let size = vec2i(params.dims.xy);
  if (any(origin >= size)) { return; }
  let lens = currentLens();
  var block = vec4f(0.0);
  for (var y = 0; y < 4; y++) {
    for (var x = 0; x < 4; x++) {
      let p = min(origin + vec2i(x,y), size - 1);
      let z = opticsDepth(renderCoord(p));
      let coc = (1.0 - lens.x / z) * lens.y;
      let coverage = smoothstep(2.0, 5.0, coc);
      block += vec4f(textureLoad(srcLinearTex, p, 0).rgb, 1.0) * coverage;
    }
  }
  block *= 1.0 / 16.0;
  // Integrate tiny highlights across the jitter sequence. The host
  // reduces the history weight during motion and resets it on cuts.
  if (params.optics.z > 0.0) {
    let previous = textureLoad(lensTiles, vec2i(id.xy), 0);
    block = mix(block, previous, params.optics.z);
  }
  textureStore(dstLinearTex, vec2i(id.xy), block);
}

fn wideAperture(p: vec2i, radius: f32, center: vec3f) -> vec3f {
  let tileCenter = (vec2f(p) + 0.5) * 0.25;
  let tileMax = vec2f((params.dims.xy + 3u) / 4u) - 0.5;
  let uvScale = 1.0 / vec2f(textureDimensions(lensTiles));
  var dir = vec2f(1.0, 0.0);
  var sum = vec4f(0.0);
  // Every bilinear tap covers multiple 4x4 tiles. At these modest radii
  // the near-field and coverage filters have already done most of the work.
  let count = select(84u, 12u, params.samples.w > 0.5 && radius <= 8.0);
  for (var i = 0u; i < count; i++) {
    let r = sqrt((f32(i) + 0.5) / f32(count)) * (radius * 0.25);
    let coord = clamp(tileCenter + dir * r, vec2f(0.5), tileMax);
    sum += textureSampleLevel(lensTiles, lensSampler, coord * uvScale, 0.0);
    dir = vec2f(-0.7373689 * dir.x - 0.6754903 * dir.y, 0.6754903 * dir.x - 0.7373689 * dir.y);
  }
  return select(center, sum.rgb / max(sum.a, 1e-5), sum.a > 1e-5);
}

fn presetLens(p: vec2i, limit: vec2i, center: vec3f, focus: f32, aperture: f32) -> vec3f {
  let q = renderCoord(p);
  let z = opticsDepth(q);
  let maxR = params.optics.y;
  // Ease into defocus below a two-pixel radius. The raster sample and
  // temporal resolve already integrate the central pixel footprint.
  let thin = (1.0 - focus / z) * aperture;
  let coc = clamp(thin * smoothstep(0.20, 2.2, abs(thin)), -maxR, maxR);
  // The sky pass already integrates the aperture. Reuse coverage tiles
  // instead of another forty full-resolution depth tests on the panorama.
  if (coc >= 6.0 || (params.samples.w > 0.5 && z >= 120.0 && coc > 3.0)) { return wideAperture(p, coc, center); }
  let mat = textureLoad(opticsMaterial, q, 0);
  let glass = mat.r > 0.05;
  // The trace-grid filter already reduces noise before temporal upsampling.
  // Resolve in-focus glass on a compact, symmetric footprint. A disk of
  // rounded offsets repeatedly hits the same pixels at these small radii.
  let radius = abs(coc);
  var compact = center;
  let diskWeight = select(1.0, smoothstep(1.3, 1.9, radius), glass);
  if (diskWeight < 1.0) {
    let side = mix(0.45, 0.73, smoothstep(0.6, 1.6, radius));
    var sum = center;
    var mass = 1.0;
    for (var y = -1; y <= 1; y++) {
      for (var x = -1; x <= 1; x++) {
        if (x == 0 && y == 0) { continue; }
        let s = clamp(p + vec2i(x, y), vec2i(0), limit);
        let sq = renderCoord(s);
        let m = textureLoad(opticsMaterial, sq, 0);
        if (m.r <= 0.05 || abs(m.g - mat.g) > 0.01 || abs(opticsDepth(sq) - z) > 0.016 * z) { continue; }
        let w = select(side * side, side, x == 0 || y == 0);
        sum += textureLoad(srcLinearTex, s, 0).rgb * w;
        mass += w;
      }
    }
    compact = sum / mass;
    if (diskWeight <= 0.0) { return compact; }
  }
  if (radius < 0.70) { return center; }
  let glassMix = select(0.0, 1.0 - smoothstep(1.6, 2.6, radius), glass);
  let count = select(40u, 20u, radius < 2.5);
  let theta = select(staticIgn(p) * 6.2831853, 0.35, glassMix > 0.0);
  var dir = vec2f(cos(theta), sin(theta));
  var sum = center * select(0.12, 1.0, radius < 3.0);
  var mass = select(0.12, 1.0, radius < 3.0);
  for (var i = 0u; i < count; i++) {
    let r = sqrt((f32(i) + 0.5) / f32(count)) * radius;
    let s = clamp(p + vec2i(round(dir * r)), vec2i(0), limit);
    dir = vec2f(-0.7373689 * dir.x - 0.6754903 * dir.y, 0.6754903 * dir.x - 0.7373689 * dir.y);
    let sq = renderCoord(s);
    let zs = opticsDepth(sq);
    let sampleRadius = (1.0 - focus / zs) * aperture;
    var w = smoothstep(r - 0.75, r + 0.75, select(-sampleRadius, sampleRadius, coc >= 0.0));
    let color = textureLoad(srcLinearTex, s, 0).rgb;
    if (zs > z * 1.06) {
      // Allow the silhouette of a slightly defocused surface to blend
      // with what is behind it. A focused surface keeps its sharp edges.
      w = max(w, smoothstep(0.7, 2.5, abs(coc)) * smoothstep(r - 0.7, r + 0.7, abs(coc)));
    }
    if (glassMix > 0.0) {
      let m = textureLoad(opticsMaterial, sq, 0);
      let compatible = m.r > 0.05 && abs(m.g - mat.g) <= 0.01 && abs(zs - z) <= 0.016 * z;
      let delta = abs(color - center) / (vec3f(0.11) + color + center);
      let range = 1.0 - smoothstep(0.16, 0.66, max(delta.x, max(delta.y, delta.z)));
      // A narrow reconstruction lobe crosses subpixel changes inside a
      // dielectric, while the wider denoising lobe stays range limited.
      let nearWeight = 0.78 * exp2(-0.68 * r * r);
      let opticalWeight = mix(nearWeight, 1.0 - 0.5 * (r / radius) * (r / radius), range);
      w = mix(w, select(0.0, opticalWeight, compatible), glassMix);
    }
    sum += color * w;
    mass += w;
  }
  let local = mix(center, sum / mass, smoothstep(0.70, 1.55, radius));
  if (coc > 4.0) {
    return mix(local, wideAperture(p, coc, center), smoothstep(4.0, 6.0, coc));
  }
  return mix(compact, local, diskWeight);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let fullW = i32(params.dims.x);
  let fullH = i32(params.dims.y);
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= fullW || y >= fullH) { return; }

  let px = vec2<i32>(x, y);
  let maxC = vec2<i32>(fullW - 1, fullH - 1);
  let centerCol = textureLoad(srcLinearTex, px, 0).rgb;
  let lens = currentLens();
  let focusDist = lens.x;
  let aperturePx = lens.y;
  let maxR = clamp(aperturePx * max(params.camFwd.w, 1.0), 1.0, max(params.optics.y, 1.0));

  // Instant 0-cost hyperfocal passthrough when scrolled far out or aperture is off!
  if (aperturePx < 0.45) {
    textureStore(dstLinearTex, px, vec4<f32>(centerCol, 1.0));
    return;
  }

  if (params.optics.w > 0.0) {
    textureStore(dstLinearTex, px, vec4f(presetLens(px, maxC, centerCol, focusDist, aperturePx), 1.0));
    return;
  }
  let centerDist = evalSampleDist(px);
  let centerCoc = evalCoC(centerDist, focusDist, aperturePx, maxR);

  // Fast bypass for razor-sharp in-focus pixels unless a near foreground bokeh can overlap them
  let fgProbeR = min(maxR * 0.42, aperturePx * 0.36);
  let searchR = max(centerCoc, fgProbeR);
  if (searchR < 0.55) {
    textureStore(dstLinearTex, px, vec4<f32>(centerCol, 1.0));
    return;
  }

  // Quick 4-cardinal early-out when center pixel is completely in focus AND no foreground object is blurred nearby!
  if (centerCoc < 0.15) {
    let rChk = max(i32(round(fgProbeR * 0.72)), 1);
    let dL = evalSampleDist(clamp(px + vec2<i32>(-rChk, 0), vec2<i32>(0), maxC));
    let dR = evalSampleDist(clamp(px + vec2<i32>( rChk, 0), vec2<i32>(0), maxC));
    let dU = evalSampleDist(clamp(px + vec2<i32>(0, -rChk), vec2<i32>(0), maxC));
    let dD = evalSampleDist(clamp(px + vec2<i32>(0,  rChk), vec2<i32>(0), maxC));
    let minNear = min(min(dL, dR), min(dU, dD));
    if (minNear >= centerDist - focusDist * 0.06 || evalCoC(minNear, focusDist, aperturePx, maxR) < 0.65) {
      textureStore(dstLinearTex, px, vec4<f32>(centerCol, 1.0));
      return;
    }
  }

  // Off-axis mechanical lens barrel shift for authentic Cat's-Eye bokeh toward frame corners!
  let uv = (vec2<f32>(f32(x), f32(y)) + vec2<f32>(0.5)) / vec2<f32>(f32(fullW), f32(fullH));
  let aspect = f32(fullW) / max(f32(fullH), 1.0);
  let fromCenter = (uv - vec2<f32>(0.5)) * vec2<f32>(aspect, 1.0);
  let cornerDist = length(fromCenter);
  let cornerDir = select(vec2<f32>(1.0, 0.0), fromCenter / max(cornerDist, 1e-4), cornerDist > 1e-4);
  let catEyeShift = cornerDir * (smoothstep(0.18, 0.92, cornerDist) * 0.56);

  let rotAngle = staticIgn(px) * 6.2831853;
  let GOLDEN_ANGLE = 2.39996323;
  let SAMPLES = 64u;
  let invSamples = 1.0 / f32(SAMPLES);
  let fgMargin = max(0.015, focusDist * 0.035);

  // Proportional center weight prevents sharp ghost outlines inside heavily blurred backgrounds!
  let centerW = mix(1.0, 0.05, smoothstep(0.5, 4.5, centerCoc));
  var bgCol = centerCol * centerW;
  var bgW = centerW;
  var fgCol = vec3<f32>(0.0);
  var fgW = 0.0;

  for (var i = 0u; i < SAMPLES; i = i + 1u) {
    let rFrac = sqrt((f32(i) + 0.5) * invSamples);
    let ang = rotAngle + f32(i) * GOLDEN_ANGLE;
    let dir2 = vec2<f32>(cos(ang), sin(ang));

    // Mechanical Cat's-Eye lens barrel clip in normalized exit-pupil space
    let pupilPos = dir2 * rFrac;
    let catClip = 1.0 - smoothstep(0.88, 1.04, length(pupilPos - catEyeShift));
    if (catClip < 0.02) { continue; }

    // 7-blade Leica Summilux iris contour
    let bladeR = iris7BladeScale(ang);
    let rad = rFrac * bladeR * searchR;
    let offs = vec2<i32>(i32(round(dir2.x * rad)), i32(round(dir2.y * rad)));
    let sc = clamp(px + offs, vec2<i32>(0), maxC);

    let sDist = evalSampleDist(sc);
    let sCoc = evalCoC(sDist, focusDist, aperturePx, maxR);
    let isForeground = sDist < centerDist - fgMargin;

    // Gentle optical outer-rim ring profile (subtle bright cinema aperture rim + whisper LoCA fringing!)
    let rimMask = smoothstep(0.70, 0.96, rFrac);

    if (isForeground) {
      let shapedCoc = sCoc * bladeR;
      if (shapedCoc < rad - 0.65) { continue; }
      let edgeSoft = smoothstep(rad - 0.85, rad + 0.85, shapedCoc) * catClip;
      let sCol = textureLoad(srcLinearTex, sc, 0).rgb;
      let sLum = dot(sCol, vec3<f32>(0.2126, 0.7152, 0.0722));
      let orbBoost = 1.0 + min(max(sLum - 0.80, 0.0), 5.5) * (params.optics.z * (1.0 + 0.25 * rimMask)) * smoothstep(2.0, 7.5, sCoc);
      // Whisper-subtle warm-magenta front-bokeh LoCA rim tint
      let locaAmt = rimMask * smoothstep(3.5, 11.0, sCoc);
      let locaTint = mix(vec3<f32>(1.0), vec3<f32>(1.028, 0.982, 1.014), locaAmt);
      let w = edgeSoft * orbBoost;
      fgCol = fgCol + (sCol * locaTint) * w;
      fgW = fgW + w;
    } else {
      if (centerCoc < 0.45) { continue; }
      let effCoc = min(centerCoc, max(sCoc, centerCoc * 0.35)) * bladeR;
      if (effCoc < rad - 0.65) { continue; }
      let edgeSoft = smoothstep(rad - 0.85, rad + 0.85, effCoc) * catClip;
      let sCol = textureLoad(srcLinearTex, sc, 0).rgb;
      let sLum = dot(sCol, vec3<f32>(0.2126, 0.7152, 0.0722));
      let orbBoost = 1.0 + min(max(sLum - 0.80, 0.0), 5.5) * (params.optics.z * (1.0 + 0.28 * rimMask)) * smoothstep(2.0, 7.5, effCoc);
      // Whisper-subtle cool-cyan/green back-bokeh LoCA rim tint (classic Summilux/APO optical signature!)
      let locaAmt = rimMask * smoothstep(3.5, 11.0, effCoc);
      let locaTint = mix(vec3<f32>(1.0), vec3<f32>(0.968, 1.022, 1.016), locaAmt);
      let w = edgeSoft * orbBoost;
      bgCol = bgCol + (sCol * locaTint) * w;
      bgW = bgW + w;
    }
  }

  let bgRes = bgCol / max(bgW, 1e-4);
  let fgAlpha = clamp(fgW / (f32(SAMPLES) * 0.36), 0.0, 0.92);
  let fgRes = select(bgRes, fgCol / max(fgW, 1e-4), fgW > 1e-4);
  let outCol = max(mix(bgRes, fgRes, fgAlpha), vec3<f32>(0.0));
  textureStore(dstLinearTex, px, vec4<f32>(outCol, 1.0));
}

// For a stationary camera, integrate real samples at their projected
// positions. Favour samples near the output pixel centre over interpolated
// ones. Glass and defocused areas stay on the denoised temporal result.
@group(0) @binding(9) var lensBase: texture_2d<f32>;
@group(0) @binding(10) var lensHistory: texture_2d<f32>;

@compute @workgroup_size(8, 8)
fn resolveLensSamples(@builtin(global_invocation_id) id: vec3u) {
  let outSize = textureDimensions(dstLinearTex);
  if (any(id.xy >= outSize)) { return; }
  let p = vec2i(id.xy);
  let scale = vec2f(params.dims.xy) / vec2f(outSize);
  let src = (vec2f(p) + 0.5) * scale - 0.5 - params.samples.xy;
  let k = clamp(round(src), vec2f(0.0), vec2f(params.dims.xy - 1u));
  let delta = (k - src) / scale;
  let w = exp2(-6.0 * dot(delta, delta));
  let base = textureLoad(lensBase, p, 0).rgb;
  let previous = select(base, textureLoad(lensHistory, p, 0).rgb, params.samples.z > 1.0);
  let lens = currentLens();
  let coc = abs(1.0 - lens.x / opticsDepth(vec2i(k))) * lens.y;
  let solid = textureLoad(opticsMaterial, vec2i(k), 0).r <= 0.05;
  let detail = select(0.0, 1.0 - smoothstep(0.75, 2.0, coc), solid);
  let current = textureLoad(srcLinearTex, vec2i(k), 0).rgb;
  // Approximate the accumulated mass of the Gaussian footprint. A
  // small contribution from TSR keeps the estimate responsive to GI.
  let a = 1.0 / (2.5 + 0.26 * params.samples.z);
  let rgb = mix(mix(previous, current, a * w * detail), base, mix(0.25, a * 0.036, detail));
  textureStore(dstLinearTex, p, vec4f(rgb, 1.0));
}
