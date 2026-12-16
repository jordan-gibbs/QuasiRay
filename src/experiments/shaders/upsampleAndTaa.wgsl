// Pass 5 (V9 Full-Res Principled BSDF & Volumetric Compositor — Dual-Lobe Clearcoat + Anisotropic Brushed Metal
//         + Directional L1-SH Surfel Normal-Map Indirect Contrast + Volumetric Sunbeam God Rays + HDRI Sky Dome
//         + Shadow-Demodulated Direct Shading + Physical Area-Light Direct GGX + 4-Step Contact Micro-Shadows
//         + aoMap Crevice Occlusion + Glass Composition + O(1) Gaussian Caustic Splat Field
//         + Velocity-Adaptive Ray-to-AABB Halton TAA + Depth-Only RCAS Mask):
//   NOTE: Concatenated after bvhCommon.wgsl (shares Light, Gaussian, fresnelSchlick, evalDirectGGX, evalAnisoGGX,
//         dirToEquirectUV, normalBucket6, hashCell4, INV_PI).
//   1. Exact FP32 Geometry-Aware 2x2 Joint Bilateral Upsample (pow(ndot, 16) + strict planeSigma; layer-aware glass interpolation for preset lenses)
//   2. HDRI Equirectangular Sky Dome (via invCurViewProj) + Volumetric Sunbeam God Rays (volFogTex) on Sky & Geometry
//   3. 4-Step Screen-Space Contact Micro-Shadow toward key light L0 (microVis in [0.35, 1.0])
//   4. Full-Res Analytical Direct Diffuse + Anisotropic GGX / Isotropic GGX + Secondary Clearcoat Lobe (emissiveTex.a)
//   5. Shared O(1) Gaussian Surfel Lookup: Caustic Splat Field + Directional L1-SH Normal-Map Indirect Contrast (bitangSv)
//   6. aoMap Crevice Occlusion + Clearcoat Indirect Fresnel Sheen + Crisp Glass Composition
//   7. Velocity-Adaptive Zero-Fade Ray-to-AABB TAA (static 1-tap silky AA, rotating zero-fade/zero-ghost/zero-pearlescence!)
//   8. Depth-Only Silhouette Mask for RCAS (crisp normal-map & fine texture micro-contrast static & mid-orbit, zero halos!)

struct TaaParams {
  dims:           vec4<u32>,       // 0..15:   fullW, fullH, traceW, traceH
  cfg:            vec4<u32>,       // 16..31:  scaleDiv, resetTaa, AA mode (0 off, 1 standard, 2 preset lens before SR), frameIndex
  cfg2:           vec4<u32>,       // 32..47:  numLights, tableMask, hasCaustics, enableMicroShadows
  tuning:         vec4<f32>,       // 48..63:  planeSigma, taaAlpha/globalReactive, sharpenAmt/glassReactive, cellSize
  bgColor:        vec4<f32>,       // 64..79:  xyz = linear bg color, w = enableGodRays (>0.5)
  cameraPos:      vec4<f32>,       // 80..95:  xyz = camPos, w = hasHdriEnv (>0.5)
  envTuning:      vec4<f32>,       // 96..111: x = hdriExposure, y = volW, z = volH, w = bgBlurRad (optical bokeh rad)
  curViewProj:    mat4x4<f32>,     // 112..175
  prevViewProj:   mat4x4<f32>,     // 176..239
  invCurViewProj: mat4x4<f32>,     // 240..303 (for exact background HDRI ray dir!)
  lights:         array<Light, 8>, // 304..559 (256 bytes)
  postTuning:     vec4<f32>,       // 560..575: micro, grain, debug, particle count
  rects:          array<RectFrame, 8>,
  reflections:    vec4<f32>,       // 832..847: camera motion, recent motion, filter glossy reflections, reserved
};

// LTC integration of a one-sided rectangular source. Table layout and
// winding match Three.js RectAreaLightTexturesLib (Heitz et al.). Only the
// rectangle branch accesses this buffer; there is no additional texture slot.
@group(0) @binding(27) var<storage, read> ltcData: array<vec4<f32>>;
fn ltcSample(offset: u32, uv: vec2<f32>) -> vec4<f32> {
  let p = clamp(uv, vec2<f32>(0), vec2<f32>(1)) * 63.0;
  let i = min(vec2<u32>(p), vec2<u32>(62));
  let t = p - vec2<f32>(i);
  let at = offset + i.x + 64u * i.y;
  return mix(mix(ltcData[at], ltcData[at+1u], t.x), mix(ltcData[at+64u], ltcData[at+65u], t.x), t.y);
}
fn ltcArc(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
  let x = clamp(dot(a, b), -1.0, 1.0);
  let y = abs(x);
  let v = (0.8543985 + y * (0.4965155 + 0.0145206 * y)) / (3.417594 + y * (4.1616724 + y));
  return cross(a,b) * select(0.5 * inverseSqrt(max(1.0 - x*x, 1e-7)) - v, v, x > 0.0);
}
fn ltcIntegral(center: vec3<f32>, axes: RectFrame, mat: mat3x3<f32>) -> f32 {
  let p = mat * center;
  let u = mat * axes.u.xyz;
  let v = mat * axes.v.xyz;
  let a = normalize(p + u - v);
  let b = normalize(p - u - v);
  let c = normalize(p - u + v);
  let d = normalize(p + u + v);
  let sum = ltcArc(a,b) + ltcArc(b,c) + ltcArc(c,d) + ltcArc(d,a);
  let len = length(sum);
  return saturate((len * len + sum.z) / (1.0 + len));
}
fn ltcBasis(n: vec3<f32>, v: vec3<f32>) -> mat3x3<f32> {
  let tangent = v - n * dot(n,v);
  let t = normalize(select(buildTBN(n)[0], tangent, dot(tangent,tangent) > 1e-9));
  return transpose(mat3x3<f32>(t, -cross(n,t), n));
}
fn ltcSpec(center: vec3<f32>, axes: RectFrame, basis: mat3x3<f32>, f0: vec3<f32>, r: f32, ndv: f32) -> vec3<f32> {
  let coord = vec2<f32>(r, sqrt(1.0 - saturate(ndv)));
  let t = ltcSample(0u, coord);
  let f = ltcSample(4096u, coord);
  let inv = mat3x3<f32>(vec3<f32>(t.x, 0, t.y), vec3<f32>(0, 1, 0), vec3<f32>(t.z, 0, t.w));
  return (f0 * f.x + (vec3<f32>(1.0) - f0) * f.y) * ltcIntegral(center, axes, inv * basis);
}

fn decodeFinishWeight(a: f32) -> f32 {
  if (a <= -4.0) { return (f32(u32(-a - 4.0) % 31u)) / 30.0; }
  return saturate(select(a, -1.0 - a, a < 0.0));
}
fn finishNormal(oct: vec2<f32>) -> vec3<f32> {
  let z = 1.0 - abs(oct.x) - abs(oct.y);
  let signXY = select(vec2<f32>(-1.0), vec2<f32>(1.0), oct >= vec2<f32>(0));
  let xy = select(oct, (vec2<f32>(1.0) - abs(oct.yx)) * signXY, z < 0.0);
  return normalize(vec3<f32>(xy, z));
}

struct ParticleLightBlock {
  entries: array<vec4<f32>, 32>, // 16 dynamic GI particle lights x [posRange, rgbActive]
};

@group(0) @binding(0) var<uniform> params: TaaParams;
@group(0) @binding(1) var emissiveTex: texture_2d<f32>;     // negative alpha: packed finish, otherwise emission + coat
@group(0) @binding(2) var worldPosTex: texture_2d<f32>;     // rgba32float exact FP32!
@group(0) @binding(3) var worldNormTex: texture_2d<f32>;    // full-res normal-mapped normal + full-res roughness!
@group(0) @binding(4) var albedoMetTex: texture_2d<f32>;
@group(0) @binding(5) var matExtraTex: texture_2d<f32>;     // r=transmission (>0.05 glass) or negative SSS (<-0.05), g=ior/aniso, b=aoMap, a=invAttenDist
@group(0) @binding(6) var<uniform> particleLights: ParticleLightBlock; // V21 dynamic radiant particle lights (0 sampled textures!)
@group(0) @binding(7) var directTex: texture_2d<f32>;       // denoised pure RGB shadow transmittance vis [0..1]
@group(0) @binding(8) var indirectTex: texture_2d<f32>;     // denoised ReSTIR GI + Emissive NEE
@group(0) @binding(9) var specTex: texture_2d<f32>;         // denoised Fresnel-demod indirect spec OR sharp glass refraction
@group(0) @binding(10) var momentsTex: texture_2d<f32>;
@group(0) @binding(11) var taaHistTex: texture_2d<f32>;
@group(0) @binding(12) var prevWorldPosTex: texture_2d<f32>;
@group(0) @binding(13) var prevGeomNormTex: texture_2d<f32>; // V20 precomputed prev geomNorm!
@group(0) @binding(14) var taaOutTex: texture_storage_2d<rgba16float, write>;   // clean TAA linear HDR history
@group(0) @binding(15) var finalOutTex: texture_storage_2d<rgba16float, write>; // depth-masked RCAS linear HDR -> Display
@group(0) @binding(16) var rawGiOutTex: texture_storage_2d<rgba16float, write>; // isolated indirect + caustics + AO debug
@group(0) @binding(17) var<storage, read> gaussians: array<Gaussian>;
@group(0) @binding(18) var<storage, read> hashMeta: array<vec2<u32>>;
@group(0) @binding(19) var<storage, read> hashIndices: array<u32>;
@group(0) @binding(20) var<storage, read> causticSmooth: array<vec4<f32>>;
@group(0) @binding(21) var volFogTex: texture_2d<f32>;      // smooth temporal volumetric sunbeam god rays
@group(0) @binding(22) var envTex: texture_2d<f32>;         // rgba16float HDRI equirectangular environment map
@group(0) @binding(23) var envSampler: sampler;
@group(0) @binding(24) var geomNormTex: texture_2d<f32>;     // V20 precomputed in Pass 0!
@group(0) @binding(25) var prevPosPredTex: texture_2d<f32>;  // V20 exact per-object rigid-body predicted prev worldPos!
@group(0) @binding(26) var reactiveOutTex: texture_storage_2d<rgba8unorm, write>; // V52 Per-pixel local reactive mask for DLAA/TSR!

// Shared 18x18 tile cache for 16x16 workgroup + 1px halo -> slashes halo shading waste from +56% down to +26%!
// V27 tileDepth (1.3 KB SRAM) eliminates 5 full-res rgba32float VRAM reads/px (-104 MB/frame at 1440x900!) in RCAS & sky early-out!
var<workgroup> tileCol: array<vec4<f32>, 324>;
var<workgroup> tileSpec: array<vec3<f32>, 324>;
var<workgroup> tileDepth: array<f32, 324>;

fn luma(c: vec3<f32>) -> f32 {
  return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn rgbToYCoCg(c: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(
    0.25 * c.r + 0.5 * c.g + 0.25 * c.b,
    0.5 * c.r - 0.5 * c.b,
    -0.25 * c.r + 0.5 * c.g - 0.25 * c.b
  );
}

fn yCoCgToRgb(c: vec3<f32>) -> vec3<f32> {
  let t = c.x - c.z;
  return max(vec3<f32>(0.0), vec3<f32>(t + c.y, c.x + c.z, t - c.y));
}

fn karisCompress(c: vec3<f32>) -> vec3<f32> {
  let l = max(c.r, max(c.g, c.b));
  return c / (1.0 + l);
}

fn karisExpand(c: vec3<f32>) -> vec3<f32> {
  let l = min(0.995, max(c.r, max(c.g, c.b)));
  return c / max(1.0 - l, 0.005);
}

// Playdead/Unreal Ray-to-AABB clip: projects hist along exact straight ray toward local AABB center ->
// 100% preserves true color linearity (ZERO pearlescence!) AND immediately rejects stale chroma during orbit!
fn clipToAABB(aabbMin: vec3<f32>, aabbMax: vec3<f32>, hist: vec3<f32>, cur: vec3<f32>) -> vec3<f32> {
  let center = 0.5 * (aabbMax + aabbMin);
  let extents = max(0.5 * (aabbMax - aabbMin), vec3<f32>(1e-4));
  let offset = hist - center;
  let vUnit = offset / extents;
  let absUnit = abs(vUnit);
  let maxUnit = max(absUnit.x, max(absUnit.y, absUnit.z));
  if (maxUnit > 1.0) {
    return center + offset / maxUnit;
  }
  return hist;
}

// Fast 3D world-space hash value noise + exact analytical gradient (world-locked -> ZERO camera swim!)
fn hash31(p: vec3<f32>) -> f32 {
  var q = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973));
  q = q + dot(q, q.yxz + 33.33);
  return fract((q.x + q.y) * q.z);
}

fn valueNoise3DGrad(x: vec3<f32>) -> vec4<f32> {
  let i = floor(x);
  let f = fract(x);
  let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  let du = 30.0 * f * f * (f * (f - 2.0) + 1.0);

  let a = hash31(i + vec3<f32>(0.0, 0.0, 0.0));
  let b = hash31(i + vec3<f32>(1.0, 0.0, 0.0));
  let c = hash31(i + vec3<f32>(0.0, 1.0, 0.0));
  let d = hash31(i + vec3<f32>(1.0, 1.0, 0.0));
  let e = hash31(i + vec3<f32>(0.0, 0.0, 1.0));
  let f1 = hash31(i + vec3<f32>(1.0, 0.0, 1.0));
  let g = hash31(i + vec3<f32>(0.0, 1.0, 1.0));
  let h = hash31(i + vec3<f32>(1.0, 1.0, 1.0));

  let k0 = a;
  let k1 = b - a;
  let k2 = c - a;
  let k3 = e - a;
  let k4 = a - b - c + d;
  let k5 = a - c - e + g;
  let k6 = a - b - e + f1;
  let k7 = -a + b + c - d + e - f1 - g + h;

  let val = k0 + k1 * u.x + k2 * u.y + k3 * u.z + k4 * u.x * u.y + k5 * u.y * u.z + k6 * u.z * u.x + k7 * u.x * u.y * u.z;
  let grad = du * vec3<f32>(
    k1 + k4 * u.y + k6 * u.z + k7 * u.y * u.z,
    k2 + k5 * u.z + k4 * u.x + k7 * u.z * u.x,
    k3 + k6 * u.x + k5 * u.y + k7 * u.x * u.y
  );
  return vec4<f32>(val * 2.0 - 1.0, grad);
}

// V23 Real-Time Material-Aware AI Detail & Texture Super-Resolution:
//   1. Depth- & geometric-normal-gated Edge-Directed Albedo Super-Resolution (sharpens faint veins, wood grain,
//      carved stone & lenticels BEFORE lighting -> zero halos, zero lighting noise amplification, 100% UV-locked!).
//   2. Material-Classified World-Space Mineral / Organic / Metal Micro-Structure (calcite micro-pitting &
//      domain-warped crystalline relief on marble/stone; tactile grain on organic; machined patina on metal).
fn evalAlbedoSuperRes(
  c: vec2<i32>,
  posF: vec3<f32>,
  geomN: vec3<f32>,
  baseAlbedo: vec3<f32>,
  fullW: i32,
  fullH: i32,
  planeSigma: f32,
  strength: f32,
  camDistF: f32
) -> vec4<f32> {
  let maxC = vec2<i32>(max(fullW - 1, 0), max(fullH - 1, 0));
  // V52.1 Strict 10mm plane cap & 0.94 normal gate: never crosses 2cm architectural trim/boiserie or 90-deg wall corners!
  let maxPlane = clamp(camDistF * 0.0025, 0.0015, min(planeSigma * 0.65, 0.010));
  // V35 Dual-Scale Macro-Aware Super-Res: ±1px fine taps + adaptive ±3px macro stride when zoomed in (< 0.70m)
  // so stretched 10px photogrammetry texels STILL sharpen crisply instead of seeing zero 1px gradient!
  let macroStride = select(1, 3, camDistF < 0.55);
  var offs = array<vec2<i32>, 4>(
    vec2<i32>(-1, 0), vec2<i32>(1, 0), vec2<i32>(0, -1), vec2<i32>(0, 1)
  );

  var albSum = baseAlbedo;
  var albMin = baseAlbedo;
  var albMax = baseAlbedo;
  var wSum = 1.0;

  for (var i = 0u; i < 4u; i = i + 1u) {
    let sc = clamp(c + offs[i], vec2<i32>(0), maxC);
    let sWP = textureLoad(worldPosTex, sc, 0);
    if (sWP.w < 0.5) { continue; }
    let sGN = textureLoad(geomNormTex, sc, 0).xyz;
    if (dot(geomN, sGN) < 0.94 || abs(dot(sWP.xyz - posF, geomN)) > maxPlane) { continue; }
    let sAlb = textureLoad(albedoMetTex, sc, 0).rgb;
    albSum = albSum + sAlb;
    albMin = min(albMin, sAlb);
    albMax = max(albMax, sAlb);
    wSum = wSum + 1.0;
  }

  if (macroStride > 1) {
    for (var i = 0u; i < 4u; i = i + 1u) {
      let sc = clamp(c + offs[i] * macroStride, vec2<i32>(0), maxC);
      let sWP = textureLoad(worldPosTex, sc, 0);
      if (sWP.w < 0.5) { continue; }
      let sGN = textureLoad(geomNormTex, sc, 0).xyz;
      if (dot(geomN, sGN) < 0.88 || abs(dot(sWP.xyz - posF, geomN)) > maxPlane * 1.35) { continue; }
      let sAlb = textureLoad(albedoMetTex, sc, 0).rgb;
      albSum = albSum + sAlb * 0.65;
      albMin = min(albMin, sAlb);
      albMax = max(albMax, sAlb);
      wSum = wSum + 0.65;
    }
  }

  let avgAlb = albSum / wSum;
  let detail = baseAlbedo - avgAlb;
  let gradMag = length(detail);
  // Soft noise gate ignores sensor/compression flatness while crisping real marble veins, pores & wood grain!
  let edgeGate = smoothstep(0.003, 0.022, gradMag);
  let boost = clamp(strength * 0.68, 0.0, 1.05) * edgeGate;
  let rawSharp = baseAlbedo + detail * boost;
  // Strictly clamp within slightly expanded local neighborhood -> ZERO silhouette or edge ringing halos!
  let lo = max(albMin * 0.90, vec3<f32>(0.0));
  let hi = min(albMax * 1.10, vec3<f32>(1.0));
  let enhAlb = clamp(rawSharp, lo, hi);
  return vec4<f32>(enhAlb, gradMag);
}

// Irrational 3D orthonormal rotation (breaks up axis-aligned cubic value-noise grid worms into organic isotropic grain!)
fn rotNoise3D(p: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(
    0.80 * p.x - 0.60 * p.z,
    0.48 * p.x + 0.60 * p.y + 0.64 * p.z,
    0.36 * p.x - 0.80 * p.y + 0.48 * p.z
  );
}

// V51 Pure Material-Agnostic Infinite-Zoom Rotated 3D Micro-Grain (ZERO RGB color-guessing branches!):
// Locks 3 rotated log2-blended ultra-fine photographic micro-grain octaves strictly at macro distances (< 0.42m).
fn evalPostGaussMicroSurface(
  posW: vec3<f32>,
  normW: vec3<f32>,
  camDist: f32
) -> vec4<f32> {
  let distFade = 1.0 - smoothstep(0.06, 0.42, camDist);
  if (distFade < 0.005) {
    return vec4<f32>(0.0);
  }
  let pxWorld = max(camDist * 0.00095, 1e-5);
  let targetFreq = clamp(0.48 / pxWorld, 360.0, 24000.0);
  let logF = log2(targetFreq);
  let octBase = floor(logF);
  let octFrac = fract(logF);

  let f1 = exp2(octBase);
  let f2 = exp2(octBase + 1.0);
  let f3 = exp2(octBase + 2.0);

  let pRot1 = rotNoise3D(posW);
  let pRot2 = rotNoise3D(pRot1);

  let w1 = 0.56 * (1.0 - 0.25 * octFrac) * distFade;
  let w2 = (0.52 + 0.36 * octFrac) * distFade;
  let w3 = (0.38 * octFrac) * distFade;

  let n1 = valueNoise3DGrad(pRot1 * f1 + vec3<f32>(17.3, -9.1, 23.7));
  let n2 = valueNoise3DGrad(pRot2 * f2 + vec3<f32>(-5.3, 21.7, -13.1));
  var hVal = (n1.x * 0.36 * w1) + (n2.x * 0.34 * w2);
  var gSum = (n1.yzw * 0.55 * w1) + (n2.yzw * 0.64 * w2);
  if (w3 > 0.02) {
    let n3 = valueNoise3DGrad(posW * f3 + vec3<f32>(7.9, -15.3, 4.1));
    hVal = hVal + n3.x * (0.26 * w3);
    gSum = gSum + n3.yzw * (0.56 * w3);
  }
  let tangGrad = gSum - normW * dot(gSum, normW);
  return vec4<f32>(hVal, tangGrad);
}

// Manual 2x2 texel-center bilinear lookup for volumetric sunbeam god rays (rgb = in-scatter, a = optical transmittance!)
fn sampleVolFogBilinear(uv: vec2<f32>) -> vec4<f32> {
  let texDim = vec2<i32>(textureDimensions(volFogTex, 0));
  let volW = select(texDim.x, clamp(i32(params.envTuning.y + 0.5), 1, texDim.x), params.envTuning.y > 0.5);
  let volH = select(texDim.y, clamp(i32(params.envTuning.z + 0.5), 1, texDim.y), params.envTuning.z > 0.5);
  let fDims = vec2<f32>(f32(volW), f32(volH));
  let p = uv * fDims - vec2<f32>(0.5);
  let p0 = vec2<i32>(floor(p));
  let f = clamp(p - vec2<f32>(p0), vec2<f32>(0.0), vec2<f32>(1.0));
  let maxC = vec2<i32>(max(volW - 1, 0), max(volH - 1, 0));

  let c00 = textureLoad(volFogTex, clamp(p0, vec2<i32>(0), maxC), 0);
  let c10 = textureLoad(volFogTex, clamp(p0 + vec2<i32>(1, 0), vec2<i32>(0), maxC), 0);
  let c01 = textureLoad(volFogTex, clamp(p0 + vec2<i32>(0, 1), vec2<i32>(0), maxC), 0);
  let c11 = textureLoad(volFogTex, clamp(p0 + vec2<i32>(1, 1), vec2<i32>(0), maxC), 0);
  let v = mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
  return vec4<f32>(max(v.rgb, vec3<f32>(0.0)), clamp(v.a, 0.0, 1.0));
}

// V45 Crisp 4-Tap Catmull-Rom Bicubic Equirectangular Mip-0 Sampler (kills bilinear texel diamonds on 1K-4K HDRIs!)
fn sampleEnvBicubic(uv: vec2<f32>) -> vec3<f32> {
  let dims = vec2<f32>(textureDimensions(envTex, 0));
  let invDims = vec2<f32>(1.0) / max(dims, vec2<f32>(1.0));
  let samplePos = uv * dims;
  let tc1 = floor(samplePos - vec2<f32>(0.5)) + vec2<f32>(0.5);
  let f = samplePos - tc1;
  let f2 = f * f;
  let f3 = f2 * f;

  let w0 = f2 - 0.5 * (f3 + f);
  let w1 = 1.5 * f3 - 2.5 * f2 + vec2<f32>(1.0);
  let w3 = 0.5 * (f3 - f2);
  let w2 = vec2<f32>(1.0) - w0 - w1 - w3;

  let w12 = w1 + w2;
  let o12 = w2 / max(w12, vec2<f32>(1e-5));

  let tc0 = (tc1 - vec2<f32>(1.0)) * invDims;
  let tc3 = (tc1 + vec2<f32>(2.0)) * invDims;
  let tc12 = (tc1 + o12) * invDims;

  let s0 = textureSampleLevel(envTex, envSampler, vec2<f32>(tc12.x, tc0.y), 0.0).rgb * (w12.x * w0.y);
  let s1 = textureSampleLevel(envTex, envSampler, vec2<f32>(tc0.x, tc12.y), 0.0).rgb * (w0.x * w12.y);
  let s2 = textureSampleLevel(envTex, envSampler, vec2<f32>(tc12.x, tc12.y), 0.0).rgb * (w12.x * w12.y);
  let s3 = textureSampleLevel(envTex, envSampler, vec2<f32>(tc3.x, tc12.y), 0.0).rgb * (w3.x * w12.y);
  let s4 = textureSampleLevel(envTex, envSampler, vec2<f32>(tc12.x, tc3.y), 0.0).rgb * (w12.x * w3.y);
  let wTot = (w12.x * w0.y) + (w0.x * w12.y) + (w12.x * w12.y) + (w3.x * w12.y) + (w12.x * w3.y);
  return max((s0 + s1 + s2 + s3 + s4) / max(wTot, 1e-4), vec3<f32>(0.0));
}

// V45 4K Cinema HDRI Background Sky Dome + Temporally-Rotated 24-Tap Optical Bokeh Disk (384+ TAA samples/px!)
//   - Sharp sky (blurRad <= 0.0025): crisp 4-tap Catmull-Rom bicubic mip-0 sampling (ZERO pixel blocks!)
//   - Optical bokeh (blurRad > 0.0025): IGN + golden-ratio frame-rotated 24-tap Vogel circular aperture on crisp mip 0..0.55
//     with luminous specular bokeh orb preservation -> silky cinema-lens bokeh, ZERO mip-1.86 stepping or rings!
fn evalSkyBackground(uv: vec2<f32>, px: vec2<i32>) -> vec3<f32> {
  var bg = params.bgColor.rgb;
  if (params.cameraPos.w > 0.5) {
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0);
    let world4 = params.invCurViewProj * vec4<f32>(ndc, 0.99, 1.0);
    let invW = 1.0 / select(world4.w, 1e-6, abs(world4.w) < 1e-6);
    let toFar = world4.xyz * invW - params.cameraPos.xyz;
    let rayDir = normalize(select(vec3<f32>(0.0, 1.0, 0.0), toFar, dot(toFar, toFar) > 1e-12));
    let blurRad = params.envTuning.w;
    if (blurRad > 0.0025) {
      let tbn = buildTBN(rayDir);
      // Stay on crisp mip 0.0..0.65 (NEVER blocky mip 1.86..2.35!) and let TAA integrate 24x16 = 384 samples/px!
      let bgLod = clamp(blurRad * 6.5, 0.0, 0.65);
      let ign = fract(52.9829189 * fract(dot(vec2<f32>(f32(px.x), f32(px.y)), vec2<f32>(0.06711056, 0.00583715))));
      let framePhase = fract(f32(params.cfg.w & 63u) * 0.61803398875);
      let rotAng = (ign + framePhase) * 6.2831853;
      // When the lens also filters the sky, split integration between the
      // two passes. Keep the full pattern for large or unfiltered disks.
      let taps = select(24u, 12u, params.cfg.z == 2u && params.reflections.z > 0.5 && blurRad <= 0.015);
      let rJit = fract(ign * 7.13 + framePhase * 0.75487766);

      var colSum = vec3<f32>(0.0);
      var wSum = 0.0;
      for (var i = 0u; i < taps; i = i + 1u) {
        let fi = clamp((f32(i) + rJit) / f32(taps), 0.001, 0.999);
        let r = sqrt(fi) * blurRad;
        let ang = rotAng + f32(i) * 2.39996323;
        let dOff = tbn[0] * (cos(ang) * r) + tbn[1] * (sin(ang) * r);
        let sDir = normalize(rayDir + dOff);
        // True flat-top optical circular aperture disk (gentle rim feather -> real cinema bokeh orbs!)
        let sCol = min(textureSampleLevel(envTex, envSampler, dirToEquirectUV(sDir), bgLod).rgb, vec3<f32>(20.0));
        let w = 1.0 - 0.14 * smoothstep(0.75, 1.0, fi);
        colSum = colSum + sCol * w;
        wSum = wSum + w;
      }
      bg = (colSum / max(wSum, 1e-4)) * params.envTuning.x;
    } else {
      bg = sampleEnvBicubic(dirToEquirectUV(rayDir)) * params.envTuning.x;
    }
  }
  if (params.bgColor.w > 0.5) {
    let vol = sampleVolFogBilinear(uv);
    bg = bg * vol.a + vol.rgb;
  }
  return max(bg, vec3<f32>(0.0));
}

// O(1) Gaussian Caustic Splat Field Lookup (invoked ONLY when caustics are active -> zero cost & zero voxel seams on opaque scenes!)
fn queryCausticField(pos: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
  let cellSize = max(params.tuning.w, 1e-3);
  let invCell = 1.0 / cellSize;
  let cell = vec3<i32>(floor(pos * invCell));
  let nb = normalBucket6(normal);
  let bucket = hashCell4(cell, nb, params.cfg2.y);
  let bucketInfo = hashMeta[bucket];
  let offset = bucketInfo.x;
  let count = min(bucketInfo.y, 12u);

  var causSum = vec3<f32>(0.0);
  var causWSum = 0.0;
  let inv2Sig2 = 1.0 / max(2.0 * cellSize * cellSize * 0.28, 1e-4);

  for (var i = 0u; i < count; i = i + 1u) {
    let gIdx = hashIndices[offset + i];
    let g = gaussians[gIdx];
    let gNorm = g.normalRgh.xyz;
    let ndot = dot(normal, gNorm);
    if (ndot < 0.55) { continue; }
    let delta = g.posArea.xyz - pos;
    let planeDist = abs(dot(delta, normal));
    if (planeDist > cellSize * 0.35) { continue; }
    let d2 = dot(delta, delta);
    let w = exp(-d2 * inv2Sig2) * (ndot * ndot);
    causSum = causSum + causticSmooth[gIdx].rgb * w;
    causWSum = causWSum + w;
  }

  if (causWSum > 1e-5) {
    return min(causSum / causWSum, vec3<f32>(32.0));
  }
  return vec3<f32>(0.0);
}

// V18 O(1) Surfel L1-SH Dominant Incoming Light Direction Lookup (restores full-res 4K normal-map diffuse contrast indoors!)
fn querySurfelDomDir(pos: vec3<f32>, geomNorm: vec3<f32>) -> vec4<f32> {
  let cellSize = max(params.tuning.w, 1e-3);
  let invCell = 1.0 / cellSize;
  let cell = vec3<i32>(floor(pos * invCell));
  let nb = normalBucket6(geomNorm);
  let bucket = hashCell4(cell, nb, params.cfg2.y);
  let bucketInfo = hashMeta[bucket];
  let offset = bucketInfo.x;
  let count = min(bucketInfo.y, 12u);

  var dirSum = vec3<f32>(0.0);
  var wSum = 0.0;
  let inv2Sig2 = 1.0 / max(2.0 * cellSize * cellSize * 0.45, 1e-4);

  for (var i = 0u; i < count; i = i + 1u) {
    let g = gaussians[hashIndices[offset + i]];
    let ndot = dot(geomNorm, g.normalRgh.xyz);
    if (ndot < 0.55) { continue; }
    let delta = g.posArea.xyz - pos;
    let planeDist = abs(dot(delta, geomNorm));
    if (planeDist > cellSize * 0.35) { continue; }
    let d2 = dot(delta, delta);
    let w = exp(-d2 * inv2Sig2) * (ndot * ndot);
    let svW = clamp(g.bitangSv.w, 0.0, 1.0);
    dirSum = dirSum + g.bitangSv.xyz * (svW * w);
    wSum = wSum + w;
  }

  if (wSum > 1e-5) {
    let avgVec = dirSum / wSum;
    let dLen = length(avgVec);
    if (dLen > 1e-4) {
      return vec4<f32>(avgVec / dLen, clamp(dLen, 0.0, 1.0));
    }
  }
  return vec4<f32>(geomNorm, 0.0);
}

// 4-Step Screen-Space Contact Micro-Shadow toward primary key light L0 (crisp crevices/bolts/mortar, zero banding!)
fn evalContactMicroShadow(c: vec2<i32>, posF: vec3<f32>, normF: vec3<f32>, fullW: i32, fullH: i32) -> f32 {
  let L0 = params.lights[0];
  var lDir = vec3<f32>(0.0, 1.0, 0.0);
  var maxDist = 1e6;

  if (L0.posType.w < 0.5) {
    let toL = L0.posType.xyz - posF;
    let dL = length(toL);
    if (dL < 1e-4) { return 1.0; }
    lDir = toL / dL;
    maxDist = dL - 0.02;
  } else {
    let lenL = length(L0.posType.xyz);
    if (lenL < 1e-5) { return 1.0; }
    lDir = L0.posType.xyz / lenL;
  }

  let ndl0 = dot(normF, lDir);
  if (ndl0 <= 0.02) { return 1.0; }

  let camPos = params.cameraPos.xyz;
  let camDist = length(posF - camPos);
  let camScale = clamp(camDist * 0.15, 0.25, 2.5);
  let thicknessThresh = 0.08 * camScale;
  let startPos = posF + normF * (0.0015 * camScale);
  let maxC = vec2<i32>(fullW - 1, fullH - 1);
  let fDims = vec2<f32>(f32(fullW), f32(fullH));

  var steps = array<f32, 4>(0.008, 0.018, 0.035, 0.06);
  var occ = 0.0;

  for (var i = 0u; i < 4u; i = i + 1u) {
    let stepWorld = steps[i] * camScale;
    if (stepWorld >= maxDist) { break; }

    let sampleWorldPos = startPos + lDir * stepWorld;
    let clip = params.curViewProj * vec4<f32>(sampleWorldPos, 1.0);
    if (clip.w <= 0.001) { continue; }
    let ndc = clip.xy / clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv.x < 0.0 || uv.x >= 1.0 || uv.y < 0.0 || uv.y >= 1.0) { continue; }

    let spx = clamp(vec2<i32>(floor(uv * fDims)), vec2<i32>(0), maxC);
    if (spx.x == c.x && spx.y == c.y) { continue; }

    let sWP = textureLoad(worldPosTex, spx, 0);
    if (sWP.w > 0.5) {
      let sDist = length(sWP.xyz - camPos);
      let rayDist = length(sampleWorldPos - camPos);
      let deltaD = rayDist - sDist;
      let planeHeight = dot(sWP.xyz - posF, normF);
      if (deltaD > 0.003 * camScale && deltaD < thicknessThresh && planeHeight > 0.003 * camScale) {
        let fade = 1.0 - smoothstep(thicknessThresh * 0.5, thicknessThresh, deltaD);
        let heightFade = smoothstep(0.003 * camScale, 0.012 * camScale, planeHeight);
        let stepFade = 1.0 - f32(i) * 0.15;
        occ = occ + 0.34 * fade * heightFade * stepFade;
      }
    }
  }

  // Soften contact micro-shadows automatically for giant studio softboxes (radius > 0.3m) so carved faces never smudge!
  let minVis = mix(0.35, 0.85, smoothstep(0.30, 1.15, L0.colorInt.w));
  let rawVis = clamp(1.0 - occ, minVis, 1.0);
  return mix(1.0, rawVis, smoothstep(0.02, 0.18, ndl0));
}

// V52.3 Zero-Flicker Static 8-Tap Dual-Ring Horizon Contact Crevice AO (ZERO temporal frame rotation!):
// Eliminates 4-frame AO shimmer bands along boiserie moldings, wall corners & furniture seams under TSR/DLAA
// while grounding objects physically at exact millimeter contact points with strict world-radius thickness rejection!
fn evalContactCreviceAO(c: vec2<i32>, posF: vec3<f32>, geomN: vec3<f32>, camDist: f32, fullW: i32, fullH: i32) -> f32 {
  let maxC = vec2<i32>(max(fullW - 1, 0), max(fullH - 1, 0));
  let maxWorldR = clamp(camDist * 0.055, 0.016, 0.20);
  let invMaxR = 1.0 / maxWorldR;
  let ign = fract(52.9829189 * fract(dot(vec2<f32>(f32(c.x), f32(c.y)), vec2<f32>(0.06711056, 0.00583715))));
  let angBase = ign * 0.78539816;

  var occSum = 0.0;
  for (var d = 0u; d < 8u; d = d + 1u) {
    let ang = angBase + f32(d) * 0.78539816;
    let radPx = select(6.4, 2.6, (d & 1u) == 0u);
    let sc = clamp(c + vec2<i32>(round(vec2<f32>(cos(ang), sin(ang)) * radPx)), vec2<i32>(0), maxC);
    let sWP = textureLoad(worldPosTex, sc, 0);
    if (sWP.w < 0.5) { continue; }
    let delta = sWP.xyz - posF;
    let d2 = dot(delta, delta);
    if (d2 < 1e-7 || d2 >= maxWorldR * maxWorldR) { continue; }
    let dist = sqrt(d2);
    let sinH = dot(delta / dist, geomN) - 0.22;
    if (sinH > 0.0) {
      let falloff = 1.0 - dist * invMaxR;
      occSum = occSum + sinH * falloff * falloff;
    }
  }
  return clamp(1.0 - occSum * 0.22, 0.46, 1.0);
}

// V18.1/V24 Fast 4-Tap Cardinal Smooth Macro Base Normal (2x fewer full-res G-Buffer loads, 0 flat-triangle faceting!)
fn evalSmoothBaseNormal(
  c: vec2<i32>,
  fullW: i32,
  fullH: i32,
  posF: vec3<f32>,
  normF: vec3<f32>,
  planeSigma: f32
) -> vec3<f32> {
  let maxC = vec2<i32>(max(fullW - 1, 0), max(fullH - 1, 0));
  let maxPlane = max(planeSigma * 2.5, 0.035);
  var nSum = normF;
  var offs = array<vec2<i32>, 4>(
    vec2<i32>(-2, 0), vec2<i32>(2, 0), vec2<i32>(0, -2), vec2<i32>(0, 2)
  );
  for (var i = 0u; i < 4u; i = i + 1u) {
    let tc = clamp(c + offs[i], vec2<i32>(0), maxC);
    let tWP = textureLoad(worldPosTex, tc, 0);
    if (tWP.w < 0.5) { continue; }
    let tWN = textureLoad(worldNormTex, tc, 0);
    if (dot(tWN.xyz, tWN.xyz) < 0.05) { continue; }
    let tN = normalize(tWN.xyz);
    let nd = dot(normF, tN);
    if (nd > 0.48 && abs(dot(tWP.xyz - posF, normF)) < maxPlane) {
      nSum = nSum + tN * nd;
    }
  }
  let l2 = dot(nSum, nSum);
  return select(normF, nSum * inverseSqrt(l2), l2 > 1e-6);
}

// Reconstructs razor-sharp full-res linear HDR color:
//   - HDRI sky dome + volumetric sunbeam god rays on sky pixels
//   - Joint bilateral upsampled shadow transmittance vis + ReSTIR GI + Fresnel-demod indirect spec (or nearest glass)
//   - Full-res analytical direct diffuse + Anisotropic/Isotropic GGX + dual-lobe clearcoat * shadowVis * microVis
//   - Directional L1-SH surfel normal-map indirect contrast + aoMap crevice occlusion + Gaussian caustics
//   - Glass composition + volumetric sunbeam god ray additive compositing!
fn materialAO(extra: vec4<f32>) -> f32 {
  if (extra.r < -0.05) { return 1.0; } // scattering object ID
  let ao = select(extra.b, -1.0 - extra.b, extra.b < 0.0);
  return clamp(ao, 0.05, 1.0);
}

struct FullResEval {
  litAO: vec4<f32>,
  spec:  vec3<f32>,
};

fn evalFullResLinear(fc: vec2<i32>) -> FullResEval {
  let fullW = i32(params.dims.x);
  let fullH = i32(params.dims.y);
  let traceW = i32(params.dims.z);
  let traceH = i32(params.dims.w);
  let c = clamp(fc, vec2<i32>(0), vec2<i32>(fullW - 1, fullH - 1));
  let pixelUV = (vec2<f32>(f32(c.x), f32(c.y)) + vec2<f32>(0.5)) / vec2<f32>(f32(fullW), f32(fullH));

  let wp = textureLoad(worldPosTex, c, 0);
  if (wp.w < 0.5) {
    return FullResEval(vec4<f32>(evalSkyBackground(pixelUV, c), 1.0), vec3<f32>(0.0));
  }
  let wn = textureLoad(worldNormTex, c, 0);
  if (dot(wn.xyz, wn.xyz) < 0.05) {
    return FullResEval(vec4<f32>(evalSkyBackground(pixelUV, c), 1.0), vec3<f32>(0.0));
  }

  let posF = wp.xyz;
  let rawNormF = normalize(wn.xyz);
  let camDistF = length(posF - params.cameraPos.xyz);
  let viewDir = normalize(params.cameraPos.xyz - posF);
  let rawNdv = dot(rawNormF, viewDir);
  // PBRT/Cycles grazing normal lift: prevents inverted back-facing smooth normals on coarse low-poly silhouettes from turning black!
  let normF = select(rawNormF, normalize(rawNormF + viewDir * (0.08 - rawNdv)), rawNdv < 0.08);
  let ndv = max(dot(normF, viewDir), 1e-4);
  let roughness = clamp(wn.w, 0.04, 1.0);
  let emi4 = textureLoad(emissiveTex, c, 0);
  let emi = select(emi4.rgb, vec3<f32>(0.0), emi4.a < 0.0);
  let clearcoat = decodeFinishWeight(emi4.a);
  let am = textureLoad(albedoMetTex, c, 0);
  let albedo = am.rgb;
  let matExtra = textureLoad(matExtraTex, c, 0);
  let met = select(clamp(am.w, 0.0, 1.0), 0.0, matExtra.r > 0.05);
  let isGlass = matExtra.r > 0.05;
  let isSSS = matExtra.r < -0.05;
  let sssWeight = select(0.0, clamp(-matExtra.r, 0.0, 1.0), isSSS);
  let isOrganicSSS = isSSS && !thinScatter(scatterId(matExtra.a));
  let transmission = select(0.0, clamp(matExtra.r, 0.0, 1.0), isGlass);
  // Decode exact physical dielectric F0 = ((ior-1)/(ior+1))^2 * specularIntensity from negative matExtra.g on non-metals
  let dielecF0 = select(0.04, clamp(-matExtra.g - 0.001, 0.0, 0.16), !isGlass && matExtra.g < -0.0005);
  let aniso = select(clamp(matExtra.g, 0.0, 0.9), 0.0, isGlass || isSSS || matExtra.g < 0.0);
  let ior = select(1.5, clamp(matExtra.g, 1.01, 4.0), isGlass && matExtra.g > 1.001);
  let aoMap = materialAO(matExtra);
  // v1.0 KHR_materials_sheen (>0.02) & KHR_materials_iridescence (<-0.02) decoded from free matExtra.a lane on opaque non-SSS surfaces!
  let sheenWeight = select(0.0, clamp(matExtra.a, 0.0, 1.0), !isGlass && !isSSS && matExtra.a > 0.02);
  let iridStrength = select(0.0, clamp(-matExtra.a, 0.0, 1.0), !isGlass && !isSSS && matExtra.a < -0.02);
  let scaleDiv = i32(params.cfg.x);

  // Exact full-res base F0 + Thin-Film Iridescence (envBRDF/multi-scatter evaluated after V32 effRoughness!)
  let baseF0 = mix(vec3<f32>(dielecF0), albedo, met);
  let f0 = select(baseF0, mix(baseF0, evalIridescenceThinFilm(ndv, iridStrength, 390.0), iridStrength * 0.85), iridStrength > 0.02);
  let etaRatio = (1.0 - ior) / (1.0 + ior);
  let f0Glass = vec3<f32>(etaRatio * etaRatio);

  // 1. Joint Bilateral Upsample of shadowVis, indirectIrrad, indirect specDemod (and nearest glass fetch!)
  var shadowVis = vec3<f32>(1.0);
  var indirectIrrad = vec3<f32>(0.0);
  var specSample = vec3<f32>(0.0);
  var aoVal = 1.0;

  let maxTC = vec2<i32>(traceW - 1, traceH - 1);
  if (scaleDiv == 1) {
    let tc = clamp(c, vec2<i32>(0), maxTC);
    shadowVis = textureLoad(directTex, tc, 0).rgb;
    indirectIrrad = textureLoad(indirectTex, tc, 0).rgb;
    specSample = textureLoad(specTex, tc, 0).rgb;
    aoVal = textureLoad(momentsTex, tc, 0).a;
  } else {
    let geomNormF = textureLoad(geomNormTex, c, 0).xyz;
    let planeSigma = max(params.tuning.x, 0.018);
    // V28 Exact trace-grid alignment matching Pass 2's tfc = tc * scaleDiv (eliminates -0.5px half-res shadow/GI drift!)
    let tf = vec2<f32>(f32(c.x), f32(c.y)) / f32(scaleDiv);
    let t0 = vec2<i32>(floor(tf));
    let frac = clamp(tf - vec2<f32>(t0), vec2<f32>(0.0), vec2<f32>(1.0));

    var diffWSum = 0.0;
    var specWSum = 0.0;
    var visAcc = vec3<f32>(0.0);
    var indAcc = vec3<f32>(0.0);
    var specAcc = vec3<f32>(0.0);
    var aoAcc = 0.0;

    var fbDir = vec3<f32>(0.0);
    var fbInd = vec3<f32>(0.0);
    var fbSpec = vec3<f32>(0.0);
    var fbAO = 0.0;
    var fbW = 0.0;
    var fbSpecW = 0.0;

    var glassSum = vec3f(0.0);
    var glassWeight = 0.0;
    var bestGlassDist = 1e9;
    var bestGlassSpec = vec3<f32>(0.0);
    var foundGlass = false;

    for (var dy = 0; dy <= 1; dy = dy + 1) {
      for (var dx = 0; dx <= 1; dx = dx + 1) {
        let tc = clamp(t0 + vec2<i32>(dx, dy), vec2<i32>(0), maxTC);
        let tfc = vec2<i32>(min(tc.x * scaleDiv, fullW - 1), min(tc.y * scaleDiv, fullH - 1));
        let tWP = textureLoad(worldPosTex, tfc, 0);
        let tWN = textureLoad(worldNormTex, tfc, 0);
        let tExtra = textureLoad(matExtraTex, tfc, 0);
        let tIsGlass = tExtra.r > 0.05;

        let wx = select(1.0 - frac.x, frac.x, dx == 1);
        let wy = select(1.0 - frac.y, frac.y, dy == 1);
        let wBilin = max(wx * wy, 0.01);

        let dTap = textureLoad(directTex, tc, 0).rgb;
        let iTap = textureLoad(indirectTex, tc, 0).rgb;
        let sTap = textureLoad(specTex, tc, 0).rgb;
        let aTap = textureLoad(momentsTex, tc, 0).a;

        if (tWP.w > 0.5) {
          fbDir = fbDir + dTap * wBilin;
          fbInd = fbInd + iTap * wBilin;
          fbAO = fbAO + aTap * wBilin;
          fbW = fbW + wBilin;
          if (!tIsGlass) {
            fbSpec = fbSpec + sTap * wBilin;
            fbSpecW = fbSpecW + wBilin;
          }
        }

        if (isGlass && tWP.w > 0.5 && tIsGlass) {
          let dPix = length(vec2<f32>(f32(tfc.x - c.x), f32(tfc.y - c.y)));
          let dGlass = dPix + length(tWP.xyz - posF) * 0.1;
          // At half trace resolution a nearest sample leaves a 2x2
          // staircase inside a bottle. Reject other interfaces and layers.
          if (params.cfg.z == 2u && abs(tExtra.g - matExtra.g) < 0.01 &&
              abs(dot(tWP.xyz - posF, geomNormF)) < 0.002 * camDistF) {
            let w = wx * wy * smoothstep(0.86, 0.995, dot(normF, tWN.xyz));
            glassSum += sTap * w;
            glassWeight += w;
          }
          if (dGlass < bestGlassDist) {
            bestGlassDist = dGlass;
            bestGlassSpec = sTap;
            foundGlass = true;
          }
        }

        if (tWP.w > 0.5 && dot(tWN.xyz, tWN.xyz) > 0.05) {
          let tNorm = normalize(tWN.xyz);
          let tGeomNorm = textureLoad(geomNormTex, tfc, 0).xyz;
          let gNdot = max(0.0, dot(geomNormF, tGeomNorm));
          let planeDist = abs(dot(tWP.xyz - posF, geomNormF));
          // A normal alone can't distinguish the faces of raised trim from
          // nearby flat plaster. Reject separated, nearly parallel planes.
          let samePlane = gNdot < 0.975 || planeDist < 0.007;
          let wPlane = select(0.0, exp(-planeDist / planeSigma), samePlane);
          if (gNdot > 0.05) {
            // Geometric normal + FP32 geometric planeDist keeps bumpy walls silky on Balanced/Eco tiers and corners crisp!
            let w = wBilin * pow(gNdot, 16.0) * wPlane;
            if (w > 1e-5) {
              visAcc = visAcc + dTap * w;
              indAcc = indAcc + iTap * w;
              aoAcc = aoAcc + aTap * w;
              diffWSum = diffWSum + w;
            }
          }
          if (!tIsGlass) {
            // V19 Swim-Free Rough Specular Upsampling: mirrors/glossy keep bumped normF; rough metals blend to geomNormF
            // so Halton-jittered 4K normal maps NEVER cause 2x2 coarse specular blotches to swim across fine carved detail!
            let roughSpecUp = smoothstep(0.26, 0.48, roughness);
            let sNdot = mix(max(0.0, dot(normF, tNorm)), gNdot, roughSpecUp);
            let sNormPow = mix(16.0, 8.0, roughSpecUp);
            if (sNdot > 0.05) {
              let wSpec = wBilin * pow(sNdot, sNormPow) * wPlane;
              if (wSpec > 1e-5) {
                specAcc = specAcc + sTap * wSpec;
                specWSum = specWSum + wSpec;
              }
            }
          }
        }
      }
    }

    if (diffWSum > 1e-4) {
      let inv = 1.0 / diffWSum;
      shadowVis = visAcc * inv;
      indirectIrrad = indAcc * inv;
      aoVal = aoAcc * inv;
    } else if (fbW > 1e-4) {
      let inv = 1.0 / fbW;
      shadowVis = fbDir * inv;
      indirectIrrad = fbInd * inv;
      aoVal = fbAO * inv;
    }

    if (isGlass) {
      // Fallback 3x3 search ONLY on sub-trace-pixel glass rim slivers -> NEVER blend glass with background!
      if (!foundGlass) {
        let tcBase = clamp(c / scaleDiv, vec2<i32>(0), maxTC);
        for (var oy = -1; oy <= 1; oy = oy + 1) {
          for (var ox = -1; ox <= 1; ox = ox + 1) {
            let tc = clamp(tcBase + vec2<i32>(ox, oy), vec2<i32>(0), maxTC);
            let tfc = vec2<i32>(min(tc.x * scaleDiv, fullW - 1), min(tc.y * scaleDiv, fullH - 1));
            let tWP = textureLoad(worldPosTex, tfc, 0);
            let tExtra = textureLoad(matExtraTex, tfc, 0);
            if (tWP.w > 0.5 && tExtra.r > 0.05) {
              let dPix = length(vec2<f32>(f32(tfc.x - c.x), f32(tfc.y - c.y)));
              if (dPix < bestGlassDist) {
                bestGlassDist = dPix;
                bestGlassSpec = textureLoad(specTex, tc, 0).rgb;
                foundGlass = true;
              }
            }
          }
        }
      }
      if (glassWeight > 0.05) {
        specSample = glassSum / glassWeight;
      } else if (foundGlass) {
        specSample = bestGlassSpec;
      } else {
        let tcNearest = clamp(c / scaleDiv, vec2<i32>(0), maxTC);
        specSample = textureLoad(specTex, tcNearest, 0).rgb;
      }
    } else {
      if (specWSum > 1e-4) {
        specSample = specAcc / specWSum;
      } else if (fbSpecW > 1e-4) {
        specSample = fbSpec / fbSpecW;
      }
    }
  }

  // 2. 4-Step Screen-Space Contact Micro-Shadow toward key light L0 (skip in deep shadow or on flat white backdrop!)
  let numLights = min(params.cfg2.x, 8u);
  let directVis = clamp(shadowVis, vec3<f32>(0.0), vec3<f32>(1.0));
  let minAlb = min(albedo.r, min(albedo.g, albedo.b));
  let maxAlb = max(albedo.r, max(albedo.g, albedo.b));
  // Neutral untextured photography cyclorama sweep (strictly flat zero-normal-map paper: roughness >= 0.88,
  // zero chroma < 0.022, exact geometric normal == shading normal -> keeps Leica/Lion/Studio paper 100% spotless while
  // NEVER touching textured stoneware pots, plaster walls, or marble sculptures!)
  let gnCheckBackdrop = textureLoad(geomNormTex, c, 0).xyz;
  let isUntexturedFlat = dot(gnCheckBackdrop, normF) > 0.99995;
  let isWhiteBackdrop = isUntexturedFlat && roughness >= 0.88 && met < 0.02 && minAlb > 0.58 && (maxAlb - minAlb) < 0.022;
  var microVis = 1.0;
  let l0VisCheck = select(directVis.r, max(directVis.r, max(directVis.g, directVis.b)), numLights <= 1u);
  if (params.cfg2.w != 0u && numLights > 0u && !isGlass && !isWhiteBackdrop && camDistF < 5.8 && l0VisCheck > 0.04) {
    microVis = evalContactMicroShadow(c, posF, normF, fullW, fullH);
  }

  // V18.1 Smooth Macro Base Normal (100% smooth across curved vertex-interpolated triangles -> ZERO flat triangle faceting!)
  // Shared by Step 2b (detect real 4K scan relief), skyEnclosureVis, 4K diffuse/metal contrast & pore micro-cavity AO!
  let smoothNormF = evalSmoothBaseNormal(c, fullW, fullH, posF, normF, max(params.tuning.x, 0.018));

  // 2b. V26 Material-Aware Optical Super-Resolution + Sub-Millimeter Macro Micro-Optics (STRICTLY AFTER SVGF A-Trous!):
  //     - Layer 1: Depth/normal-gated Edge-Directed Albedo Super-Resolution (gated to camDist < 4.6m for speed!)
  //     - Layer 2: Zoom-adaptive 16K-32K sub-mm cuticle / bark / calcite / wood micro-optics (gated to camDist < 3.6m!)
  var shadeNorm = normF;
  var enhAlbedo = albedo;
  var microReflectance = 1.0;
  var microRoughDelta = 0.0;
  let effClearcoat = clearcoat;
  let postMicroGain = params.postTuning.x;
  let geomNorm4 = textureLoad(geomNormTex, c, 0);
  let gnSafeMicro = select(normF, geomNorm4.xyz, dot(geomNorm4.xyz, geomNorm4.xyz) > 0.1);
  let isDynamicObj = geomNorm4.w > 0.5;
  let effCoatRough = select(0.16, clamp(emi4.b, 0.04, 1.0), emi4.a < 0.0);
  if (postMicroGain > 0.005 && matExtra.b >= 0.0 && !isGlass && !isWhiteBackdrop && camDistF < 9.5) {
    // Layer 1: Pure material-agnostic edge-directed albedo super-resolution on EVERY surface up to 9.5m!
    let sr4 = evalAlbedoSuperRes(c, posF, gnSafeMicro, albedo, fullW, fullH, max(params.tuning.x, 0.018), postMicroGain, camDistF);
    enhAlbedo = sr4.rgb;
    let veinMag = sr4.a;

    // Layer 2: Strictly macro-only (< 0.35m) zero-mean micro-grain (ZERO color-guessing bark/stem/mineral branches!)
    let objMoving = isDynamicObj && length(textureLoad(prevPosPredTex, c, 0).xyz - posF) > 0.0004;
    if (!objMoving && camDistF < 0.42) {
      let macroZoomW = 1.0 - smoothstep(0.06, 0.38, camDistF);
      let realRelief = smoothstep(0.9992, 0.985, clamp(dot(smoothNormF, normF), 0.0, 1.0));
      let scanPreservation = 1.0 - realRelief * 0.55;
      let effPostMicro = postMicroGain * macroZoomW * scanPreservation * smoothstep(0.18, 0.45, ndv);
      if (effPostMicro > 0.01) {
        let ms = evalPostGaussMicroSurface(posF, normF, camDistF);
        shadeNorm = normalize(normF + ms.yzw * (effPostMicro * 0.012));
        microReflectance = clamp(1.0 + ms.x * (effPostMicro * 0.008), 0.96, 1.04);
        microRoughDelta = -ms.x * (effPostMicro * 0.012);
      }
    }
  }
  let effRoughness = clamp(roughness + microRoughDelta, 0.04, 1.0);
  // V51 Physical Rough-Dielectric Grazing Fresnel:
  //   - Satin/waxy dielectrics (r <= 0.68: apples, limes, grapes, varnished wood, skin): 100% full Cycles/GGX sheen!
  //   - Dry matte dielectrics (r = 0.72..0.98: bread, flour, plaster, dry clay, paper): physical rough-surface grazing damping
  //     (eliminates Karis polynomial wet-plastic rim sheen on ALL matte materials in ANY dropped .GLB!)
  let rawSpecBrdf = envBRDFApprox(f0, effRoughness, ndv);
  let roughDielecMask = (1.0 - smoothstep(0.05, 0.25, met)) * smoothstep(0.70, 0.92, effRoughness);
  let grazingSuppress = mix(1.0, 0.22 + 0.78 * pow(ndv, 0.75), roughDielecMask);
  let specBrdf = rawSpecBrdf * grazingSuppress;
  let msGain = evalMultiScatterGGX(f0, effRoughness, ndv);
  let specBrdfMs = min(specBrdf * msGain, vec3<f32>(1.0));
  let fresnel = specBrdf;
  var coatNorm = smoothNormF;
  if (effClearcoat > 0.0 && emi4.a < 0.0) { coatNorm = finishNormal(emi4.rg); }
  var tangent = vec3<f32>(0.0);
  if (emi4.a <= -4.0 && aniso > 0.001) {
    tangent = brushBasis(normF, emi4.a)[0];
  }

  // 3. EXACT FULL-RES ANALYTICAL DIRECT DIFFUSE + ANISOTROPIC/ISOTROPIC GGX + DUAL-LOBE CLEARCOAT
  //    Independent Per-Light RGB Shadow Channels:
  //      - 1 light: full RGB glass Beer-Lambert tint preserved (directVis * microVis)
  //      - 2+ lights: R = L0 (* microVis), G = L1, B = L2+ (each light shadowed independently!)
  var directDiffLit = vec3<f32>(0.0);
  var directSpecFull = vec3<f32>(0.0);
  var directGlassSpec = vec3<f32>(0.0);

  for (var li = 0u; li < numLights; li = li + 1u) {
    let L = params.lights[li];
    var lDir = vec3<f32>(0.0, 1.0, 0.0);
    var lightFlux = vec3<f32>(0.0);

    if (L.posType.w < 0.5) {
      let toL = L.posType.xyz - posF;
      let d2 = dot(toL, toL);
      let d = sqrt(max(d2, 1e-4));
      lDir = toL / d;
      lightFlux = L.colorInt.xyz / max(d2, 0.08);
    } else {
      let lenL = length(L.posType.xyz);
      if (lenL < 1e-5) { continue; }
      lDir = L.posType.xyz / lenL;
      lightFlux = L.colorInt.xyz;
    }

    var lightVis = vec3<f32>(1.0);
    if (numLights <= 1u) {
      lightVis = directVis * microVis;
    } else if (li == 0u) {
      lightVis = vec3<f32>(directVis.r * microVis);
    } else if (li == 1u) {
      lightVis = vec3<f32>(directVis.g);
    } else {
      lightVis = vec3<f32>(directVis.b);
    }
    if (L.posType.w < -0.5) {
      let axes = params.rects[li];
      let center = L.posType.xyz - posF;
      if (rectCosine(axes, lDir) <= 0.0) { continue; }
      let radiance = lightVis * L.colorInt.xyz * axes.u.w;
      let basis = ltcBasis(shadeNorm, viewDir);
      if (isGlass) {
        directGlassSpec += radiance * ltcSpec(center, axes, basis, f0Glass, effRoughness, ndv);
      }
      if (!isGlass || transmission < 0.99) {
        directDiffLit += radiance * ltcIntegral(center, axes, basis);
        directSpecFull += radiance * ltcSpec(center, axes, basis, f0, effRoughness, ndv) * msGain;
        if (effClearcoat > 0.02) {
          let cnv = dot(coatNorm, viewDir);
          directSpecFull += radiance * effClearcoat * ltcSpec(center, axes, ltcBasis(coatNorm, viewDir), vec3<f32>(0.04), effCoatRough, cnv);
        }
      }
      continue;
    }
    let visFlux = lightFlux * lightVis;

    // V30 Grazing-Incidence Matte Bump Stabilizer: prevents close wall-skimming lights from turning
    // subtle plaster/stucco normal maps into vertical black/bright jank streaks while keeping 100% crisp relief at normal incidence!
    let gNdl = dot(gnSafeMicro, lDir);
    let grazFade = smoothstep(0.02, 0.34, gNdl);
    let matteGrazMix = smoothstep(0.42, 0.84, roughness);
    let litNorm = normalize(mix(gnSafeMicro, shadeNorm, mix(1.0, grazFade, matteGrazMix)));
    let rawNdl = dot(litNorm, lDir);
    let ndl = max(rawNdl, 0.0);
    if (isOrganicSSS && rawNdl > -0.22 && (!isGlass || transmission < 0.99)) {
      // V18/V22 Generalized Albedo-Adaptive Organic Terminator SSS (skin, fruit/apple wax, marble, jade):
      // Preserves 100% crisp 4K pore/lenticel shading on lit faces while adding rich translucent subsurface wrap
      // across the grazing shadow terminator!
      let response = scatterRadius(scatterId(matExtra.a)).rgb;
      let rgbWrap = response * (0.24 * sssWeight);
      let wrapRgb = max((vec3<f32>(rawNdl) + rgbWrap) / (vec3<f32>(1.0) + rgbWrap), vec3<f32>(0.0));
      let onFactor = evalOrenNayarFactor(litNorm, viewDir, lDir, effRoughness);
      // V28 Preserve translucent wrap across rawNdl <= 0 where evalOrenNayarFactor returns 0!
      let wrapOn = mix(1.0, onFactor, smoothstep(-0.02, 0.12, rawNdl));
      let termMask = (1.0 - smoothstep(-0.04, 0.32, rawNdl)) * 0.48;
      let orgDiff = mix(vec3<f32>(ndl * onFactor), wrapRgb * wrapOn, termMask);
      directDiffLit = directDiffLit + visFlux * (orgDiff * INV_PI);
    }
    if (ndl > 0.0005) {
      if (!isGlass || transmission < 0.99) {
        if (!isOrganicSSS) {
          // Cycles multi-scatter Oren-Nayar rough diffuse preserves full warm diffuse luminosity!
          let onFactor = evalOrenNayarFactor(litNorm, viewDir, lDir, effRoughness);
          directDiffLit = directDiffLit + visFlux * (ndl * onFactor * INV_PI);
        }
        // Gate anisotropic GGX strictly to metallic surfaces (never stretch specular into glossy streaks on dielectric rubber/leather!)
        if (aniso > 0.05 && met > 0.25) {
          directSpecFull = directSpecFull + evalAnisoGGX(litNorm, viewDir, lDir, f0, effRoughness, aniso, tangent) * msGain * visFlux * ndl;
        } else {
          directSpecFull = directSpecFull + evalDirectGGX(litNorm, viewDir, lDir, f0, effRoughness) * msGain * visFlux * ndl;
        }
        if (effClearcoat > 0.02) {
          let coatNdl = max(dot(coatNorm, lDir), 0.0);
          directSpecFull += evalDirectGGX(coatNorm, viewDir, lDir, vec3<f32>(0.04), effCoatRough) * effClearcoat * visFlux * coatNdl;
        }
        let effSheen = select(sheenWeight, max(sheenWeight, 0.06 * sssWeight), isOrganicSSS);
        if (effSheen > 0.02) {
          let sheenTerm = evalCharlieSheen(ndv, ndl, max(effRoughness, 0.42));
          let sheenTint = mix(vec3<f32>(0.94, 0.90, 0.86), sqrt(max(albedo, vec3<f32>(0.04))), 0.50);
          directSpecFull = directSpecFull + sheenTint * (effSheen * sheenTerm * 0.22 * INV_PI) * visFlux * ndl;
        }
      }
      if (isGlass) {
        directGlassSpec = directGlassSpec + evalDirectGGX(normF, viewDir, lDir, f0Glass, effRoughness) * visFlux * ndl;
      }
    }
  }

  // 3b. V21 Full-Res Direct Diffuse + GGX Specular from Radiant GI Particles (embers/sparks glinting on metal & leather!)
  let numPL = min(u32(params.postTuning.w + 0.5), 16u);
  if (numPL > 0u) {
    for (var pi = 0u; pi < numPL; pi = pi + 1u) {
      let pPosR = particleLights.entries[pi * 2u];
      let pColA = particleLights.entries[pi * 2u + 1u];
      if (pColA.w < 0.5 || pPosR.w <= 0.01) { continue; }
      let toP = pPosR.xyz - posF;
      let d2 = dot(toP, toP);
      let maxR = pPosR.w;
      if (d2 >= maxR * maxR || d2 < 1e-5) { continue; }
      let d = sqrt(d2);
      let pDir = toP / d;
      let pNdl = dot(shadeNorm, pDir);
      if (pNdl > 0.002) {
        let win = clamp(1.0 - d / maxR, 0.0, 1.0);
        let pFlux = min(pColA.xyz * ((win * win) / max(d2, 0.018)), vec3<f32>(24.0));
        if (!isGlass || transmission < 0.99) {
          directDiffLit = directDiffLit + pFlux * (pNdl * INV_PI);
          directSpecFull = directSpecFull + evalDirectGGX(shadeNorm, viewDir, pDir, f0, max(roughness, 0.14)) * msGain * pFlux * pNdl;
          if (clearcoat > 0.02) {
            directSpecFull = directSpecFull + evalDirectGGX(normF, viewDir, pDir, vec3<f32>(0.04), 0.12) * (clearcoat * 0.7) * pFlux * pNdl;
          }
        }
        if (isGlass) {
          directGlassSpec = directGlassSpec + evalDirectGGX(normF, viewDir, pDir, f0Glass, 0.08) * pFlux * pNdl;
        }
      }
    }
  }

  // 4 & 5. v0.1 Generalized Cycles Multi-Scatter Energy-Conserving Shading (kD = 1 - specBrdfMs) + Clearcoat IBL!
  //        Gives rough metals full Cycles luminosity, keeps matte rubber/marble dry, and lights clearcoat on ANY base roughness!
  let diffAlbedo = enhAlbedo * (vec3<f32>(1.0) - specBrdfMs) * (1.0 - met) * microReflectance;
  var causticIrrad = vec3<f32>(0.0);
  if (params.cfg2.z != 0u && !isGlass) {
    causticIrrad = queryCausticField(posF, normF);
  }

  let directSpecLit = min(directSpecFull, vec3<f32>(160.0));
  var contactAO = 1.0;
  if (!isGlass) {
    let geomNContact = textureLoad(geomNormTex, c, 0).xyz;
    let gnSafe = select(normF, geomNContact, dot(geomNContact, geomNContact) > 0.1);
    let aoN = normalize(mix(gnSafe, smoothNormF, 0.48));
    let rawContactAO = evalContactCreviceAO(c, posF, aoN, camDistF, fullW, fullH);
    // Fade screen-space contact AO at extreme grazing silhouettes so coarse low-poly outlines never get a 1px dark rim
    contactAO = mix(1.0, rawContactAO, smoothstep(0.06, 0.26, ndv));
  }
  aoVal = aoVal * contactAO;
  // V49.1 Balanced Contact Grounding + Full Specular/Bounce Luminosity:
  // Keeps crisp dark contact seams directly under resting fruit while preserving warm tabletop & belly specular!
  let aoDiffScalar = mix(1.0, aoMap, 0.28) * mix(0.66, 1.0, contactAO);
  let aoDiffRgb = select(
    vec3<f32>(aoDiffScalar),
    mix(vec3<f32>(aoDiffScalar), pow(vec3<f32>(max(aoDiffScalar, 0.04)), vec3<f32>(0.86, 1.03, 1.14)), 0.42),
    isOrganicSSS
  );
  let aoSpec = mix(1.0, aoMap, 0.22) * mix(0.68, 1.0, contactAO);
  var indirectDiffLit = indirectIrrad * aoDiffRgb;

  let smoothDotN = clamp(dot(smoothNormF, shadeNorm), 0.0, 1.0);
  let hasMicroRelief = !isGlass && smoothDotN < 0.9997;

  // Physical Enclosure & Crevice Sky Visibility (shared by 4K diffuse restoration, rough IBL, clearcoat & sheen):
  //   - Open studios: localGiLum ~ envHemiLum -> skyEnclosureVis = 1.0 (zero change to studio softbox reflections!)
  //   - Enclosed rooms & dark leather cushion seams: localGiLum << envHemiLum -> skyEnclosureVis -> 0.0
  //     (eliminates blazing outdoor sky leaks & white flickering pixels inside shadowed interior crevices!)
  var skyEnclosureVis = 1.0;
  if (params.cameraPos.w > 0.5 && !isGlass && ((met <= 0.12 && roughness > 0.26) || clearcoat > 0.02 || sheenWeight > 0.02 || hasMicroRelief)) {
    // Low-light floor (0.008) keeps dim twilight/candlelit HDRI reflections physically vivid instead of crushing to grey!
    let envHemiLum = max(luma(textureSampleLevel(envTex, envSampler, dirToEquirectUV(smoothNormF), 7.0).rgb) * params.envTuning.x, 0.008);
    skyEnclosureVis = clamp((luma(indirectDiffLit) / envHemiLum) * 1.18, 0.0, 1.0);
  }

  // V18.1 Full-Res 4K Normal-Map Diffuse Micro-Shading Restoration (0 extra rays, 0 noise, 0 wall swimming, 0 triangle facets!):
  // Restores high-frequency 4K normal-map diffuse contrast (shadeNorm vs smoothNormF) that SVGF blurred away!
  // Smooth untextured meshes & flat walls have shadeNorm == smoothNormF -> exact 1.000, zero seams & zero faceting!
  if (hasMicroRelief && met < 0.95) {
    var bumpDiffRatio = vec3<f32>(1.0);
    if (params.cameraPos.w > 0.5 && skyEnclosureVis > 0.08) {
      let envN = textureSampleLevel(envTex, envSampler, dirToEquirectUV(shadeNorm), 6.2).rgb;
      let envS = textureSampleLevel(envTex, envSampler, dirToEquirectUV(smoothNormF), 6.2).rgb;
      let envRatio = clamp(envN / max(envS, vec3<f32>(0.015)), vec3<f32>(0.60), vec3<f32>(1.40));
      if (skyEnclosureVis < 0.72) {
        let dom4 = querySurfelDomDir(posF, smoothNormF);
        let cN = max(dot(shadeNorm, dom4.xyz), 0.0);
        let cS = max(dot(smoothNormF, dom4.xyz), 0.0);
        let shS = clamp((0.35 + 0.65 * cN) / max(0.35 + 0.65 * cS, 0.25), 0.65, 1.35);
        let shRatio = vec3<f32>(mix(1.0, shS, dom4.w * 0.75));
        bumpDiffRatio = mix(shRatio, envRatio, smoothstep(0.08, 0.72, skyEnclosureVis));
      } else {
        bumpDiffRatio = envRatio;
      }
    } else {
      let dom4 = querySurfelDomDir(posF, smoothNormF);
      let cN = max(dot(shadeNorm, dom4.xyz), 0.0);
      let cS = max(dot(smoothNormF, dom4.xyz), 0.0);
      let shS = clamp((0.35 + 0.65 * cN) / max(0.35 + 0.65 * cS, 0.25), 0.65, 1.35);
      bumpDiffRatio = vec3<f32>(mix(1.0, shS, dom4.w * 0.75));
    }
    // Physical micro-cavity self-shadowing (gentle 0.91 floor keeps lime oil-gland dimples silky & waxy instead of dark/chalky!)
    let microCavityDiffAO = mix(0.91, 1.0, pow(smoothDotN, 0.50));
    indirectDiffLit = indirectDiffLit * bumpDiffRatio * microCavityDiffAO;
  }

  let roomBounceFallback = indirectDiffLit * (0.72 + 0.28 * aoVal);

  // V18 Exact Partition-of-Unity Specular (Ray-Traced VNDF <-> Cycles-Calibrated PMREM + Lagarde Specular Occlusion):
  //   - Metals (met > 0.12): 100% real ray-traced GGX specular!
  //   - Dielectrics (met <= 0.12): exact (1 - roughIblW) * raySpec + roughIblW * pmremSpec at FULL-RES
  //     -> ZERO A-Trous roughness-boundary double-counting across [0.26..0.44] AND zero glowing softboxes in dark pores/creases!
  var indirectSpecLit = (specSample * fresnel * msGain) * aoSpec;
  if (!isGlass && met <= 0.12) {
    // V43 Use REAL Pass 2 BVH4 ray-traced specular reflections up to roughness 0.70 (satin/semi-rough wood tables, apples, stoneware!)
    // Matches hybridTrace.wgsl (< 0.70) so wooden tabletops keep 100% of their real local ray-traced reflections!
    let roughIblW = smoothstep(0.56, 0.70, effRoughness);
    // V48.1 Full-Res 4K Normal-Map Dielectric Specular Micro-Facet Restoration (0 extra rays, 0 noise, 0 sky leaks!):
    // Restores crisp 4K specular sheen on lime oil-gland dimples, apple cuticle ridges, leather & wood grain that SVGF blurred away!
    var dielecSpecRay = specSample;
    if (hasMicroRelief && params.cameraPos.w > 0.5 && roughIblW < 0.99) {
      let domFactorD = (1.0 - effRoughness) * (sqrt(max(1.0 - effRoughness, 0.0)) + effRoughness);
      let rDirD4K = normalize(mix(shadeNorm, reflect(-viewDir, shadeNorm), domFactorD));
      let rDirDSm = normalize(mix(smoothNormF, reflect(-viewDir, smoothNormF), domFactorD));
      let dielecLod = roughnessToPmremLod(effRoughness);
      let pmremD4K = textureSampleLevel(envTex, envSampler, dirToEquirectUV(rDirD4K), dielecLod).rgb * params.envTuning.x;
      let pmremDSm = textureSampleLevel(envTex, envSampler, dirToEquirectUV(rDirDSm), dielecLod).rgb * params.envTuning.x;
      let skyDielecVis = clamp((luma(specSample) / max(luma(pmremDSm), 0.08)) * 1.15, 0.0, 1.0);
      let rawDBumpRatio = clamp(pmremD4K / max(pmremDSm, vec3<f32>(0.08)), vec3<f32>(0.42), vec3<f32>(2.40));
      let dielecBumpRatio = mix(vec3<f32>(1.0), rawDBumpRatio, smoothstep(0.08, 0.45, skyDielecVis));
      // At grazing angles small changes in the mapped normal can amplify
      // residual noise. Preserve full relief on front-facing surfaces.
      let grazing = 1.0 - smoothstep(0.32, 0.78, ndv);
      let soften = params.reflections.z * smoothstep(0.10, 0.23, effRoughness) * grazing * 0.4;
      dielecSpecRay = specSample * mix(dielecBumpRatio, vec3<f32>(1.0), soften);
    }
    indirectSpecLit = (dielecSpecRay * fresnel * msGain) * aoSpec * (1.0 - roughIblW);
    if (roughIblW > 0.001) {
      var roughSpecEnv = roomBounceFallback;
      if (params.cameraPos.w > 0.5) {
        let reflMirr = reflect(-viewDir, shadeNorm);
        // Frostbite off-specular GGX dominant direction (prevents steep pores/pebbles from acting like curved mirrors!)
        let domFactor = (1.0 - effRoughness) * (sqrt(max(1.0 - effRoughness, 0.0)) + effRoughness);
        let rDirRough = normalize(mix(shadeNorm, reflMirr, domFactor));
        // Exact piecewise mip-to-roughness map matching hdriEnvMap.ts GGX_MIP_ROUGHNESS [0.0..0.98]
        let roughLod = roughnessToPmremLod(effRoughness);
        // V52.1 Rough-dielectric sky clamp & grazing bevel guard: prevents 1px matte molding/cornice bevels from catching blazing outdoor sky sparkles!
        let roughEnvCap = mix(12.0, 2.2, smoothstep(0.68, 0.92, effRoughness));
        let envSpec = min(textureSampleLevel(envTex, envSampler, dirToEquirectUV(rDirRough), roughLod).rgb * params.envTuning.x, vec3<f32>(roughEnvCap));
        // Lagarde & de Rousiers directional specular occlusion + gentle micro-cavity pore occlusion (preserves citrus dimple sheen!)
        let lagardeSpecOcc = computeSpecularOcclusion(ndv, aoVal * aoSpec, effRoughness);
        let microCavitySpecAO = mix(0.72, 1.0, smoothDotN * smoothDotN);
        let matteBevelGuard = mix(1.0, smoothstep(0.06, 0.34, ndv), smoothstep(0.72, 0.92, effRoughness));
        let specOcc = clamp(lagardeSpecOcc * skyEnclosureVis * microCavitySpecAO * matteBevelGuard, 0.0, 1.0);
        // Downward-pointing reflections & contact crevices must NEVER leak bright HDRI sky through the solid table/board!
        let upVis = smoothstep(-0.32, 0.08, rDirRough.y);
        let contactGroundBounce = roomBounceFallback * mix(0.22 + 0.78 * (aoVal * aoVal), 1.0, upVis);
        // V51 Dry matte horizon damping for r > 0.70 (bread, flour, clay, plaster stay authentically dry; satin fruit/wood keep full sheen!)
        let matteGrazFloor = mix(0.62, 0.16, smoothstep(0.70, 0.92, effRoughness));
        let horizonDamp = mix(1.0, matteGrazFloor + (1.0 - matteGrazFloor) * pow(ndv, 0.80), smoothstep(0.68, 0.92, effRoughness));
        roughSpecEnv = mix(contactGroundBounce, envSpec * horizonDamp, specOcc * upVis);
      }
      indirectSpecLit = indirectSpecLit + roughSpecEnv * (specBrdfMs * roughIblW);
    }
  } else if (!isGlass && met > 0.12 && params.cameraPos.w > 0.5) {
    let roughMetalW = smoothstep(0.28, 0.52, effRoughness);
    if (roughMetalW > 0.001) {
      let domFactorM = (1.0 - effRoughness) * (sqrt(max(1.0 - effRoughness, 0.0)) + effRoughness);
      let rDir4K = normalize(mix(shadeNorm, reflect(-viewDir, shadeNorm), domFactorM));
      let rDirSmooth = normalize(mix(smoothNormF, reflect(-viewDir, smoothNormF), domFactorM));
      let metalLod = roughnessToPmremLod(effRoughness);
      let pmrem4K = textureSampleLevel(envTex, envSampler, dirToEquirectUV(rDir4K), metalLod).rgb * params.envTuning.x;
      let pmremSmooth = textureSampleLevel(envTex, envSampler, dirToEquirectUV(rDirSmooth), metalLod).rgb * params.envTuning.x;

      let skyMetalVis = clamp((luma(specSample) / max(luma(pmremSmooth), 0.08)) * 1.15, 0.0, 1.0);
      let rawBumpRatio = clamp(pmrem4K / max(pmremSmooth, vec3<f32>(0.08)), vec3<f32>(0.48), vec3<f32>(2.15));
      let specBumpRatio = mix(vec3<f32>(1.0), rawBumpRatio, smoothstep(0.10, 0.55, skyMetalVis));
      let microCavityMetalAO = mix(0.50, 1.0, smoothDotN * smoothDotN);
      let raySpec4K = specSample * mix(vec3<f32>(1.0), specBumpRatio * microCavityMetalAO, roughMetalW);

      let lagardeMetalOcc = computeSpecularOcclusion(ndv, aoVal * aoSpec, effRoughness);
      let pmremMetalEst = pmrem4K * (lagardeMetalOcc * microCavityMetalAO);
      let openUpwardW = smoothstep(0.50, 0.90, aoVal) * smoothstep(-0.12, 0.26, rDir4K.y) * smoothstep(0.25, 0.72, skyMetalVis);
      let stabW = smoothstep(0.36, 0.62, effRoughness) * openUpwardW * 0.72;

      let finalMetalSpec = mix(raySpec4K, pmremMetalEst, stabW);
      indirectSpecLit = (finalMetalSpec * fresnel * msGain) * aoSpec;
    }
  }

  // v0.1 / v1.1 / V19.3 / V32 Physical Roughness-Aware, Dryness-Gated Dielectric Clearcoat (modulated by organic wax-bloom roughness!)
  var coatAtten = vec3<f32>(1.0);
  if (effClearcoat > 0.02 && !isGlass) {
    // Roughness-aware clearcoat Fresnel (uses spatially-modulated effCoatRough -> natural waxy breakup, no uniform glass skin!)
    let coatFresnel = envBRDFApprox(vec3<f32>(0.04), effCoatRough, max(dot(coatNorm, viewDir), 0.0001)) * effClearcoat;
    coatAtten = vec3<f32>(1.0) - coatFresnel;
    var coatEnv = specSample;
    if (params.cameraPos.w > 0.5) {
      let rCoat = reflect(-viewDir, coatNorm);
      let coatLod = roughnessToPmremLod(effCoatRough);
      let sharpEnv = textureSampleLevel(envTex, envSampler, dirToEquirectUV(rCoat), coatLod).rgb * params.envTuning.x;
      let coatOcc = clamp(computeSpecularOcclusion(ndv, aoVal * aoSpec, effCoatRough) * skyEnclosureVis, 0.0, 1.0);
      // Zero HDRI sky bleed through solid floors/tables when rCoat points downward; ground crevices stay dark & grounded!
      let upVisC = smoothstep(-0.28, 0.08, rCoat.y);
      let contactGroundC = roomBounceFallback * mix(0.20 + 0.80 * (aoVal * aoVal), 1.0, upVisC);
      let envCoat = mix(contactGroundC, sharpEnv, coatOcc * upVisC);
      // Honor real BVH ray-traced reflections (specSample) in occluded crevices; restore crisp sharper clearcoat lobe
      // on open-sky-visible waxy/lacquered surfaces where effCoatRough < effRoughness (matches Path Tracer clearcoat 1:1!)
      let skyCoatVis = clamp((luma(specSample) / max(luma(sharpEnv), 0.08)) * 1.25, 0.0, 1.0);
      let coatSharperW = smoothstep(0.03, 0.14, effRoughness - effCoatRough) * smoothstep(0.18, 0.65, skyCoatVis);
      let useSharpW = max(smoothstep(0.56, 0.70, effRoughness), coatSharperW * 0.78);
      coatEnv = mix(specSample, envCoat, useSharpW);
    } else if (effRoughness >= 0.70) {
      coatEnv = roomBounceFallback * (0.25 + 0.75 * (aoVal * aoVal));
    }
    indirectSpecLit = indirectSpecLit * coatAtten + (coatFresnel * coatEnv) * aoSpec;
  }

  // v1.0 / v1.1 / V18 Energy-Conserving KHR_materials_sheen (Estevez & Kulla albedo scaling -> zero hazy plastic veil!)
  var sheenAtten = 1.0;
  if (sheenWeight > 0.02 && !isGlass) {
    sheenAtten = evalSheenAlbedoScale(ndv, sheenWeight, max(effRoughness, 0.42));
    let grazSheen = pow(clamp(1.0 - ndv, 0.0, 1.0), 3.0) * sheenWeight;
    let sheenTint = mix(vec3<f32>(0.95), sqrt(max(albedo, vec3<f32>(0.05))), 0.50);
    var sheenEnv = indirectDiffLit;
    if (params.cameraPos.w > 0.5) {
      let envGraz = textureSampleLevel(envTex, envSampler, dirToEquirectUV(normF), 5.8).rgb * params.envTuning.x;
      sheenEnv = mix(indirectDiffLit, envGraz, clamp(computeSpecularOcclusion(ndv, aoVal * aoSpec, 0.65) * skyEnclosureVis, 0.0, 1.0) * 0.40);
    }
    indirectSpecLit = indirectSpecLit * sheenAtten + sheenTint * sheenEnv * (grazSheen * 0.42);
  }
  let opaqueSpec = directSpecLit * sheenAtten + indirectSpecLit;
  let opaqueLit = emi + ((directDiffLit + indirectDiffLit) * diffAlbedo + causticIrrad * diffAlbedo) * (coatAtten * sheenAtten) + opaqueSpec;

  // 6. Glass Composition: crisp full-res key-light Fresnel GGX glint + unblurred multi-bounce refraction/reflection
  var lit = opaqueLit;
  var outSpec = opaqueSpec;
  if (isGlass) {
    let glassLit = emi + specSample + min(directGlassSpec, vec3<f32>(160.0));
    if (transmission >= 0.99) {
      lit = glassLit;
    } else {
      lit = mix(opaqueLit, glassLit, transmission);
    }
    outSpec = vec3<f32>(0.0);
  }

  // 7. V28 Physical Volumetric Sunbeam Compositing: L_out = L_surface * T(d) + L_inscatter
  if (params.bgColor.w > 0.5) {
    let vol = sampleVolFogBilinear(pixelUV);
    lit = lit * vol.a + vol.rgb;
    outSpec = outSpec * vol.a;
  }

  let combinedAO = clamp(aoVal * mix(1.0, aoMap, 0.85), 0.05, 1.0);
  return FullResEval(vec4<f32>(max(lit, vec3<f32>(0.0)), combinedAO), max(outSpec, vec3<f32>(0.0)));
}

// Ring-clamped exact texel-center Catmull-Rom for MOVING camera (zero 0.5-px shift, zero negative-lobe dots!)
fn sampleHistoryCatmullRomClamped(uvPos: vec2<f32>, fullW: i32, fullH: i32) -> vec3<f32> {
  let texSize = vec2<f32>(f32(fullW), f32(fullH));
  let samplePos = uvPos * texSize - vec2<f32>(0.5);
  let p1 = vec2<i32>(floor(samplePos));
  let f = clamp(samplePos - vec2<f32>(p1), vec2<f32>(0.0), vec2<f32>(1.0));

  let maxC = vec2<i32>(fullW - 1, fullH - 1);
  let c00 = textureLoad(taaHistTex, clamp(p1, vec2<i32>(0), maxC), 0).rgb;
  let c10 = textureLoad(taaHistTex, clamp(p1 + vec2<i32>(1, 0), vec2<i32>(0), maxC), 0).rgb;
  let c01 = textureLoad(taaHistTex, clamp(p1 + vec2<i32>(0, 1), vec2<i32>(0), maxC), 0).rgb;
  let c11 = textureLoad(taaHistTex, clamp(p1 + vec2<i32>(1, 1), vec2<i32>(0), maxC), 0).rgb;

  let bilin = mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
  let mn2 = min(min(c00, c10), min(c01, c11));
  let mx2 = max(max(c00, c10), max(c01, c11));

  let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
  let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
  let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
  let w3 = f * f * (-0.5 + 0.5 * f);
  let w12 = w1 + w2;

  let cL = textureLoad(taaHistTex, clamp(p1 + vec2<i32>(-1, 0), vec2<i32>(0), maxC), 0).rgb;
  let cR = textureLoad(taaHistTex, clamp(p1 + vec2<i32>( 2, 0), vec2<i32>(0), maxC), 0).rgb;
  let cU = textureLoad(taaHistTex, clamp(p1 + vec2<i32>( 0,-1), vec2<i32>(0), maxC), 0).rgb;
  let cD = textureLoad(taaHistTex, clamp(p1 + vec2<i32>( 0, 2), vec2<i32>(0), maxC), 0).rgb;

  let cr = bilin * (w12.x * w12.y)
         + cL * (w0.x * w12.y)
         + cR * (w3.x * w12.y)
         + cU * (w12.x * w0.y)
         + cD * (w12.x * w3.y);
  let normW = max(w12.x * w12.y + w0.x * w12.y + w3.x * w12.y + w12.x * w0.y + w12.x * w3.y, 1e-4);
  // Clamp Catmull-Rom strictly within the 2x2 local bilinear hull -> ZERO overshoot dots on silhouettes!
  return clamp(cr / normW, mn2, mx2);
}

@compute @workgroup_size(16, 16, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) localId: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
  @builtin(workgroup_id) wgId: vec3<u32>
) {
  // Populate 18x18 shared tile (16x16 workgroup + 1px border halo) in uniform control flow -> -25% Pass 6 shading cost!
  let tileOrigin = vec2<i32>(i32(wgId.x) * 16 - 1, i32(wgId.y) * 16 - 1);
  let maxFullC = vec2<i32>(max(i32(params.dims.x) - 1, 0), max(i32(params.dims.y) - 1, 0));
  {
    let tx0 = i32(lid % 18u);
    let ty0 = i32(lid / 18u);
    let tc0 = tileOrigin + vec2<i32>(tx0, ty0);
    let eval0 = evalFullResLinear(tc0);
    tileCol[lid] = eval0.litAO;
    tileSpec[lid] = eval0.spec;
    let wpT0 = textureLoad(worldPosTex, clamp(tc0, vec2<i32>(0), maxFullC), 0);
    tileDepth[lid] = select(-1.0, length(wpT0.xyz - params.cameraPos.xyz), wpT0.w >= 0.5);
  }
  if (lid < 68u) {
    let idx2 = lid + 256u;
    let tx1 = i32(idx2 % 18u);
    let ty1 = i32(idx2 / 18u);
    let tc1 = tileOrigin + vec2<i32>(tx1, ty1);
    let eval1 = evalFullResLinear(tc1);
    tileCol[idx2] = eval1.litAO;
    tileSpec[idx2] = eval1.spec;
    let wpT1 = textureLoad(worldPosTex, clamp(tc1, vec2<i32>(0), maxFullC), 0);
    tileDepth[idx2] = select(-1.0, length(wpT1.xyz - params.cameraPos.xyz), wpT1.w >= 0.5);
  }
  workgroupBarrier();

  let x = gid.x;
  let y = gid.y;
  let fullW = i32(params.dims.x);
  let fullH = i32(params.dims.y);
  if (i32(x) >= fullW || i32(y) >= fullH) { return; }

  let px = vec2<i32>(i32(x), i32(y));
  let cx = localId.x + 1u;
  let cy = localId.y + 1u;
  let cur4 = tileCol[cy * 18u + cx];
  let curCol = cur4.rgb;
  let curAO = cur4.a;
  let curSpec = tileSpec[cy * 18u + cx];
  let curDepth = tileDepth[cy * 18u + cx];

  // V27 Sky Early-Out: Sky/background pixels skip ALL 4 G-buffer fetches, TAA motion/clipping, RCAS & film grain!
  if (curDepth < 0.0) {
    textureStore(rawGiOutTex, px, vec4<f32>(0.0, 0.0, 0.0, 1.0));
    textureStore(taaOutTex, px, vec4<f32>(max(curCol, vec3<f32>(0.0)), 1.0));
    textureStore(finalOutTex, px, vec4<f32>(max(curCol, vec3<f32>(0.0)), 1.0));
    return;
  }

  // Full 3x3 neighborhood from on-chip shared SRAM (0 extra VRAM fetches -> true 3x3 TAA AA envelope & FXAA edge smoothing!)
  let cN  = tileCol[(cy - 1u) * 18u + cx].rgb;
  let cS  = tileCol[(cy + 1u) * 18u + cx].rgb;
  let cW  = tileCol[cy * 18u + (cx - 1u)].rgb;
  let cE  = tileCol[cy * 18u + (cx + 1u)].rgb;
  let cNW = tileCol[(cy - 1u) * 18u + (cx - 1u)].rgb;
  let cNE = tileCol[(cy - 1u) * 18u + (cx + 1u)].rgb;
  let cSW = tileCol[(cy + 1u) * 18u + (cx - 1u)].rgb;
  let cSE = tileCol[(cy + 1u) * 18u + (cx + 1u)].rgb;

  // Load lightweight G-buffer fields needed for TAA & RCAS; skip 7-texture Raw GI debug pass during Live/Split/FLIP!
  let wp = textureLoad(worldPosTex, px, 0);
  let wn = textureLoad(worldNormTex, px, 0);
  let am = textureLoad(albedoMetTex, px, 0);
  let matExtra = textureLoad(matExtraTex, px, 0);
  let isGlass = matExtra.r > 0.05;

  if (params.postTuning.z > 0.5) {
    let transmission = select(0.0, clamp(matExtra.r, 0.0, 1.0), isGlass);
    let aoMap = materialAO(matExtra);
    let clearcoat = decodeFinishWeight(textureLoad(emissiveTex, px, 0).a);
    let scaleDiv = i32(params.cfg.x);
    let tc = clamp(px / scaleDiv, vec2<i32>(0), vec2<i32>(i32(params.dims.z) - 1, i32(params.dims.w) - 1));
    var rawInd = vec3<f32>(0.0);
    if (wp.w > 0.5 && dot(wn.xyz, wn.xyz) > 0.05) {
      let normF = normalize(wn.xyz);
      let viewDir = normalize(params.cameraPos.xyz - wp.xyz);
      let ndv = max(dot(normF, viewDir), 1e-4);
      let roughness = clamp(wn.w, 0.04, 1.0);
      let met = select(clamp(am.w, 0.0, 1.0), 0.0, isGlass);
      let dielecF0D = select(0.04, clamp(-matExtra.g - 0.001, 0.0, 0.16), !isGlass && matExtra.g < -0.0005);
      let f0 = mix(vec3<f32>(dielecF0D), am.rgb, met);
      let specBrdf = envBRDFApprox(f0, roughness, ndv);
      let fresnel = specBrdf;
      let diffAlbedo = am.rgb * (vec3<f32>(1.0) - specBrdf) * (1.0 - met);

      let rawSpec = textureLoad(specTex, tc, 0).rgb;
      let indDiff = textureLoad(indirectTex, tc, 0).rgb * mix(1.0, aoMap, 0.35) * diffAlbedo;
      var indSpec = rawSpec * fresnel * mix(1.0, aoMap, 0.25);
      if (clearcoat > 0.02 && !isGlass) {
        indSpec = indSpec + (fresnelSchlick(ndv, vec3<f32>(0.04)) * (clearcoat * 0.35) * rawSpec) * mix(1.0, aoMap, 0.25);
      }
      let opaqueInd = indDiff + indSpec;
      if (isGlass) {
        rawInd = mix(opaqueInd, rawSpec, transmission);
      } else {
        rawInd = opaqueInd;
      }
    }
    textureStore(rawGiOutTex, px, vec4<f32>(max(rawInd, vec3<f32>(0.0)), curAO));
  } else {
    // V46.1 Zero-Extra-Memory Exact Specular Buffer for Pass 6b Separable SSSS (only used when !writeRawGi!)
    textureStore(rawGiOutTex, px, vec4<f32>(curSpec, 1.0));
  }

  var taaResolved = curCol;
  var moveT = 0.0;
  var disoccAlphaOut = 0.0;

  if (params.cfg.z != 0u && params.cfg.y == 0u && wp.w > 0.5 && dot(wn.xyz, wn.xyz) > 0.05) {
    let predPrevWP = textureLoad(prevPosPredTex, px, 0).xyz;
    let curClip = params.curViewProj * vec4<f32>(wp.xyz, 1.0);
    let prevClip = params.prevViewProj * vec4<f32>(predPrevWP, 1.0);
    if (curClip.w > 0.001 && prevClip.w > 0.001) {
      let curNdc = curClip.xy / curClip.w;
      let prevNdc = prevClip.xy / prevClip.w;
      let curUV = vec2<f32>(curNdc.x * 0.5 + 0.5, 0.5 - curNdc.y * 0.5);
      let prevUVProj = vec2<f32>(prevNdc.x * 0.5 + 0.5, 0.5 - prevNdc.y * 0.5);
      let motionUV = prevUVProj - curUV;

      let centerUV = (vec2<f32>(f32(x), f32(y)) + vec2<f32>(0.5)) / vec2<f32>(f32(fullW), f32(fullH));
      let prevUV = centerUV + motionUV;
      let motionPx = length(motionUV * vec2<f32>(f32(fullW), f32(fullH)));
      moveT = smoothstep(0.12, 2.2, motionPx);

      if (prevUV.x > 0.001 && prevUV.x < 0.999 && prevUV.y > 0.001 && prevUV.y < 0.999) {
        // V12/V20 Zero-Pulse Per-Object Rigid-Body TAA History Lookup:
        let tap1Col = textureLoad(taaHistTex, px, 0).rgb;
        let histCol = select(
          mix(tap1Col, sampleHistoryCatmullRomClamped(prevUV, fullW, fullH), smoothstep(0.01, 0.22, motionPx)),
          tap1Col,
          motionPx < 0.01
        );

        let roughness = clamp(wn.w, 0.04, 1.0);
        let met = select(clamp(am.w, 0.0, 1.0), 0.0, isGlass);
        let isGlossyOrMetalOrGlass = isGlass || roughness < 0.52 || met > 0.45;
        let alpha = clamp(params.tuning.y, 0.05, 1.0);

        // V29/V52 Motion- & Dynamic-Occluder-Aware Geometric Disocclusion Guard:
        //   - Checks disocclusion even when motionPx <= 0.25 (catches moving foreground uncovering stationary background!)
        //   - Strict 1.0 disocclusion reset (0% stale ghost leak instead of 8%)
        var disoccAlpha = 0.0;
        let objMovedHere = length(predPrevWP - wp.xyz) > 0.0004;
        {
          let maxC = vec2<i32>(fullW - 1, fullH - 1);
          let ppx = select(
            clamp(vec2<i32>(floor(prevUV * vec2<f32>(f32(fullW), f32(fullH)))), vec2<i32>(0), maxC),
            px,
            motionPx < 0.05
          );
          let prevWP = textureLoad(prevWorldPosTex, ppx, 0);
          let prevGeomNorm = textureLoad(prevGeomNormTex, ppx, 0).xyz;
          let planeThresh = clamp(curDepth * 0.015, 0.0005, max(params.tuning.x, 0.02) * 1.45);
          if (prevWP.w < 0.5 || dot(prevGeomNorm, prevGeomNorm) < 0.05) {
            disoccAlpha = select(0.0, 1.0, motionPx > 0.25 || objMovedHere);
          } else {
            let geomNorm = textureLoad(geomNormTex, px, 0).xyz;
            let planeErr = abs(dot(prevWP.xyz - predPrevWP, prevGeomNorm));
            if (dot(geomNorm, prevGeomNorm) > 0.975 && planeErr > 0.007) {
              disoccAlpha = 1.0;
            } else if (motionPx > 0.25 || objMovedHere) {
              if (dot(geomNorm, prevGeomNorm) < 0.72 || planeErr > planeThresh) {
                disoccAlpha = 1.0;
              }
            } else if (planeErr > planeThresh * 3.0) {
              // Stationary pixel just uncovered by a moving foreground occluder!
              disoccAlpha = 1.0;
            }
          }
        }
        disoccAlphaOut = disoccAlpha;

        // V42 Material-Reactive Static TAA: when a new 16K/32K NVT patch publishes (alpha > 0.18),
        // bypass the 0.0625 static floor so sharp neural detail snaps in within ~80ms instead of 600ms!
        let staticRelax = select(0.0, 1.0 - smoothstep(0.01, 0.16, motionPx), disoccAlpha < 0.05 && alpha < 0.18);
        let staticAlpha = mix(alpha, min(alpha, 0.0625), staticRelax);

        if (isGlossyOrMetalOrGlass) {
          // V30 Full-3x3 Karis-RGB TAA Envelope: preserves 16x Halton MSAA on razor-sharp moldings, struts & silhouettes!
          let kC  = karisCompress(curCol);
          let kN  = karisCompress(cN);
          let kS  = karisCompress(cS);
          let kW  = karisCompress(cW);
          let kE  = karisCompress(cE);
          let kNW = karisCompress(cNW);
          let kNE = karisCompress(cNE);
          let kSW = karisCompress(cSW);
          let kSE = karisCompress(cSE);
          let kH  = karisCompress(histCol);

          let km1 = (kC + kN + kS + kW + kE + kNW + kNE + kSW + kSE) * (1.0 / 9.0);
          let km2 = (kC * kC + kN * kN + kS * kS + kW * kW + kE * kE + kNW * kNW + kNE * kNE + kSW * kSW + kSE * kSE) * (1.0 / 9.0);
          let kSig = sqrt(max(km2 - km1 * km1, vec3<f32>(0.0)));

          let kMin3 = min(min(kC, min(min(kN, kS), min(kW, kE))), min(min(kNW, kNE), min(kSW, kSE)));
          let kMax3 = max(max(kC, max(max(kN, kS), max(kW, kE))), max(max(kNW, kNE), max(kSW, kSE)));

          let isRoughMetTaa = !isGlass && met > 0.45 && roughness >= 0.42;
          let baseKGamma = select(1.45, 1.65, isRoughMetTaa);
          let kGamma = mix(mix(baseKGamma, 1.05, moveT), 2.85, staticRelax);
          let kPad = mix(mix(0.015, 0.008, moveT), 0.045, staticRelax);
          let boxMin = max(vec3<f32>(0.0), mix(max(km1 - kSig * kGamma, kMin3 - vec3<f32>(kPad)), kMin3 - vec3<f32>(kPad), staticRelax));
          let boxMax = mix(min(km1 + kSig * kGamma, kMax3 + vec3<f32>(kPad)), kMax3 + vec3<f32>(kPad), staticRelax);

          let clippedH = clipToAABB(boxMin, boxMax, kH, kC);
          let targetSpecAlpha = select(select(0.32, 0.24, isRoughMetTaa), 0.78, isGlass || roughness < 0.14);
          let specAlpha = max(mix(staticAlpha, max(alpha, targetSpecAlpha), moveT), disoccAlpha);
          taaResolved = karisExpand(mix(clippedH, kC, specAlpha));
        } else {
          // V30 Full-3x3 Karis YCoCg TAA Envelope: full 16x Halton edge AA on static boiserie/walls + tight clamp on motion!
          let yC  = rgbToYCoCg(karisCompress(curCol));
          let yN  = rgbToYCoCg(karisCompress(cN));
          let yS  = rgbToYCoCg(karisCompress(cS));
          let yW  = rgbToYCoCg(karisCompress(cW));
          let yE  = rgbToYCoCg(karisCompress(cE));
          let yNW = rgbToYCoCg(karisCompress(cNW));
          let yNE = rgbToYCoCg(karisCompress(cNE));
          let ySW = rgbToYCoCg(karisCompress(cSW));
          let ySE = rgbToYCoCg(karisCompress(cSE));

          let m1 = (yC + yN + yS + yW + yE + yNW + yNE + ySW + ySE) * (1.0 / 9.0);
          let m2 = (yC * yC + yN * yN + yS * yS + yW * yW + yE * yE + yNW * yNW + yNE * yNE + ySW * ySW + ySE * ySE) * (1.0 / 9.0);
          let sigma = sqrt(max(m2 - m1 * m1, vec3<f32>(0.0)));

          let yMin3 = min(min(yC, min(min(yN, yS), min(yW, yE))), min(min(yNW, yNE), min(ySW, ySE)));
          let yMax3 = max(max(yC, max(max(yN, yS), max(yW, yE))), max(max(yNW, yNE), max(ySW, ySE)));

          let gamma = mix(mix(1.55, 1.25, moveT), 2.85, staticRelax);
          let yPad = mix(mix(0.015, 0.010, moveT), 0.045, staticRelax);
          let boxMin = mix(max(m1 - sigma * gamma, yMin3 - vec3<f32>(yPad)), yMin3 - vec3<f32>(yPad), staticRelax);
          let boxMax = mix(min(m1 + sigma * gamma, yMax3 + vec3<f32>(yPad)), yMax3 + vec3<f32>(yPad), staticRelax);

          let effAlpha = max(mix(staticAlpha, max(alpha, 0.20), moveT), disoccAlpha);

          let yHist = clipToAABB(boxMin, boxMax, rgbToYCoCg(karisCompress(histCol)), yC);
          let blendedY = mix(yHist, yC, effAlpha);
          taaResolved = karisExpand(yCoCgToRgb(blendedY));
        }
      }
    }
  }

  // Save clean unsharpened TAA output into history buffer (never compound sharpening!)
  textureStore(taaOutTex, px, vec4<f32>(max(taaResolved, vec3<f32>(0.0)), 1.0));

  // V27/V30 Shared-SRAM Depth + Geometric-Normal Edge Mask:
  //   - Flat/curved interior pixels (sharpMask = 1.0): crisp RCAS micro-detail sharpening
  //   - Geometric bevels, boiserie edges, lamp struts & silhouettes (sharpMask = 0.0): zero RCAS aliasing + directional FXAA-style subpixel AA!
  var sharpMask = 0.0;
  let sharpAmt = params.tuning.z;
  if (curDepth >= 0.0) {
    let planeThresh = max(params.tuning.x, 0.02) * 1.25;
    let distThresh = max(planeThresh * 2.5, curDepth * 0.025);
    let dN = tileDepth[(cy - 1u) * 18u + cx];
    let dS = tileDepth[(cy + 1u) * 18u + cx];
    let dW = tileDepth[cy * 18u + (cx - 1u)];
    let dE = tileDepth[cy * 18u + (cx + 1u)];
    if (dN >= 0.0 && dS >= 0.0 && dW >= 0.0 && dE >= 0.0 &&
        abs(dN - curDepth) < distThresh && abs(dS - curDepth) < distThresh &&
        abs(dW - curDepth) < distThresh && abs(dE - curDepth) < distThresh) {
      let maxFC = vec2<i32>(fullW - 1, fullH - 1);
      let gnC = textureLoad(geomNormTex, px, 0).xyz;
      let gnN = textureLoad(geomNormTex, clamp(px + vec2<i32>(0, -1), vec2<i32>(0), maxFC), 0).xyz;
      let gnS = textureLoad(geomNormTex, clamp(px + vec2<i32>(0,  1), vec2<i32>(0), maxFC), 0).xyz;
      let gnW = textureLoad(geomNormTex, clamp(px + vec2<i32>(-1, 0), vec2<i32>(0), maxFC), 0).xyz;
      let gnE = textureLoad(geomNormTex, clamp(px + vec2<i32>( 1, 0), vec2<i32>(0), maxFC), 0).xyz;
      if (dot(gnC, gnN) > 0.90 && dot(gnC, gnS) > 0.90 && dot(gnC, gnW) > 0.90 && dot(gnC, gnE) > 0.90) {
        sharpMask = 1.0;
      }
    }
  }

  var finalCol = taaResolved;
  if (sharpMask > 0.5 && sharpAmt > 0.001) {
    let mn = min(taaResolved, min(min(cN, cS), min(cW, cE)));
    let mx = max(taaResolved, max(max(cN, cS), max(cW, cE)));
    let avgCross = (cN + cS + cW + cE) * 0.25;
    let detail = taaResolved - avgCross;
    // Perceptual high-light + temporal-confidence damping (never amplifies 1-frame disoccluded Monte Carlo noise!)
    let hlDamp = 1.0 / (1.0 + max(luma(taaResolved) - 1.5, 0.0) * 0.35);
    let confDamp = mix(1.0, 0.35, max(moveT, disoccAlphaOut));
    let effSharpAmt = min(sharpAmt * confDamp * hlDamp, 0.85);
    finalCol = clamp(taaResolved + detail * effSharpAmt, mn, mx);
  } else if (curDepth >= 0.0 && sharpAmt > 0.001) {
    // V30 Zero-Cost On-Chip Subpixel Morphological Edge Anti-Aliasing (ONLY on depth/normal edges -> kills jagged mullions/boiserie/struts!)
    let lM  = luma(karisCompress(taaResolved));
    let lN  = luma(karisCompress(cN));
    let lS  = luma(karisCompress(cS));
    let lW  = luma(karisCompress(cW));
    let lE  = luma(karisCompress(cE));
    let lNW = luma(karisCompress(cNW));
    let lNE = luma(karisCompress(cNE));
    let lSW = luma(karisCompress(cSW));
    let lSE = luma(karisCompress(cSE));
    let lMin = min(lM, min(min(lN, lS), min(lW, lE)));
    let lMax = max(lM, max(max(lN, lS), max(lW, lE)));
    let lRange = lMax - lMin;
    if (lRange > max(0.045, lMax * 0.12)) {
      let edgeH = abs((lNW + lNE) - 2.0 * lN) + 2.0 * abs((lW + lE) - 2.0 * lM) + abs((lSW + lSE) - 2.0 * lS);
      let edgeV = abs((lNW + lSW) - 2.0 * lW) + 2.0 * abs((lN + lS) - 2.0 * lM) + abs((lNE + lSE) - 2.0 * lE);
      let isHoriz = edgeH >= edgeV;
      let pairAvg = select((cW + cE) * 0.5, (cN + cS) * 0.5, isHoriz);
      let lAvg = (lN + lS + lW + lE) * 0.25;
      let subpix = clamp(abs(lAvg - lM) / max(lRange, 1e-4), 0.0, 1.0);
      let subpixSmooth = subpix * subpix * (3.0 - 2.0 * subpix);
      let aaW = clamp(subpixSmooth * 0.55, 0.0, 0.45);
      finalCol = karisExpand(mix(karisCompress(taaResolved), karisCompress(pairAvg), aaW));
    }
  }

  // V11/V12 Post-Gaussian / Post-TAA Optical Sensor Micro-Grain (zero feedback into taaOutTex!):
  // Breaks "too-smooth denoised CG" look with zero-mean, shadow-safe, motion-damped photographic grain!
  let filmGrainGain = params.postTuning.y;
  if (filmGrainGain > 0.001 && wp.w > 0.5) {
    let fLum = luma(finalCol);
    // Lifted dark floor prevents white static speckles on black leatherette/anodized metal; tapers cleanly on white paper
    let toneWeight = smoothstep(0.025, 0.18, fLum) * (1.0 - smoothstep(0.66, 1.35, fLum) * 0.80);
    let grainFrame = params.cfg.w >> 1u;
    let uG1 = pixelR2Sample(vec2<u32>(x, y), grainFrame, 71u);
    let uG2 = pixelR2Sample(vec2<u32>(x, y), grainFrame, 73u);
    // Triangular zero-mean Gaussian-like distribution in [-1, +1] (organic film/sensor look, zero blocky static!)
    let gMono = (uG1.x + uG1.y) - 1.0;
    let gChroma = vec3<f32>(uG2.x - 0.5, (uG2.x + uG2.y) * 0.5 - 0.5, uG2.y - 0.5) * 0.14;
    let rRough = clamp(wn.w, 0.04, 1.0);
    let surfWeight = mix(0.60, 1.15, smoothstep(0.20, 0.65, rRough));
    let motionDamp = mix(1.0, 0.45, moveT);
    let grainAmp = filmGrainGain * 0.032 * toneWeight * surfWeight * motionDamp;
    let shotScale = max(finalCol, vec3<f32>(0.04));
    finalCol = max(finalCol + shotScale * ((vec3<f32>(gMono) + gChroma) * grainAmp), vec3<f32>(0.0));
  }

  textureStore(finalOutTex, px, vec4<f32>(max(finalCol, vec3<f32>(0.0)), 1.0));
}

// =========================================================================
// V52 ENTRY POINT 6B — ZERO-HALO 1-EVAL-PER-PIXEL LIGHTING RESOLVE + LOCAL REACTIVE MASK
//   Used by DLAA (1.0x), TSR Quality (0.75x), TSR Balanced (0.67x), TSR Perf (0.58x), and Off!
//   Eliminates the 26.56% 18x18 shared-tile halo redundancy completely, outputs pure linear HDR
//   (alpha = 1.0) at render resolution R + per-pixel rgba8unorm reactive mask for @pmndrs/upscaler/core!
// =========================================================================
@compute @workgroup_size(8, 8, 1)
fn main_lighting_only(@builtin(global_invocation_id) gid: vec3<u32>) {
  let x = gid.x;
  let y = gid.y;
  let fullW = i32(params.dims.x);
  let fullH = i32(params.dims.y);
  if (i32(x) >= fullW || i32(y) >= fullH) { return; }

  let px = vec2<i32>(i32(x), i32(y));
  let evalRes = evalFullResLinear(px);
  let curCol = max(evalRes.litAO.rgb, vec3<f32>(0.0));
  let curAO = evalRes.litAO.a;
  let curSpec = max(evalRes.spec, vec3<f32>(0.0));

  let wp = textureLoad(worldPosTex, px, 0);
  if (wp.w < 0.5) {
    textureStore(finalOutTex, px, vec4<f32>(curCol, 1.0));
    textureStore(rawGiOutTex, px, vec4<f32>(0.0, 0.0, 0.0, 1.0));
    // Sky gets 0.0 reactivity so temporal SR integrates the rotating 24-tap sky bokeh cleanly!
    textureStore(reactiveOutTex, px, vec4<f32>(0.0, 0.0, 0.0, 1.0));
    return;
  }

  let wn = textureLoad(worldNormTex, px, 0);
  let matExtra = textureLoad(matExtraTex, px, 0);
  let isGlass = matExtra.r > 0.05;
  let roughness = clamp(wn.w, 0.04, 1.0);

  if (params.postTuning.z > 0.5) {
    let am = textureLoad(albedoMetTex, px, 0);
    let transmission = select(0.0, clamp(matExtra.r, 0.0, 1.0), isGlass);
    let aoMap = materialAO(matExtra);
    let clearcoat = decodeFinishWeight(textureLoad(emissiveTex, px, 0).a);
    let scaleDiv = i32(params.cfg.x);
    let tc = clamp(px / scaleDiv, vec2<i32>(0), vec2<i32>(i32(params.dims.z) - 1, i32(params.dims.w) - 1));
    var rawInd = vec3<f32>(0.0);
    if (dot(wn.xyz, wn.xyz) > 0.05) {
      let normF = normalize(wn.xyz);
      let viewDir = normalize(params.cameraPos.xyz - wp.xyz);
      let ndv = max(dot(normF, viewDir), 1e-4);
      let met = select(clamp(am.w, 0.0, 1.0), 0.0, isGlass);
      let dielecF0D = select(0.04, clamp(-matExtra.g - 0.001, 0.0, 0.16), !isGlass && matExtra.g < -0.0005);
      let f0 = mix(vec3<f32>(dielecF0D), am.rgb, met);
      let specBrdf = envBRDFApprox(f0, roughness, ndv);
      let diffAlbedo = am.rgb * (vec3<f32>(1.0) - specBrdf) * (1.0 - met);

      let rawSpec = textureLoad(specTex, tc, 0).rgb;
      let indDiff = textureLoad(indirectTex, tc, 0).rgb * mix(1.0, aoMap, 0.35) * diffAlbedo;
      var indSpec = rawSpec * specBrdf * mix(1.0, aoMap, 0.25);
      if (clearcoat > 0.02 && !isGlass) {
        indSpec = indSpec + (fresnelSchlick(ndv, vec3<f32>(0.04)) * (clearcoat * 0.35) * rawSpec) * mix(1.0, aoMap, 0.25);
      }
      let opaqueInd = indDiff + indSpec;
      rawInd = select(opaqueInd, mix(opaqueInd, rawSpec, transmission), isGlass);
    }
    textureStore(rawGiOutTex, px, vec4<f32>(max(rawInd, vec3<f32>(0.0)), curAO));
  } else {
    // Exact specular buffer for Pass 6b Separable SSSS (same render resolution R!)
    textureStore(rawGiOutTex, px, vec4<f32>(curSpec, 1.0));
  }

  // Local Reactive Mask (Astra §3.4):
  //   - Use motion-dependent reactivity on prefiltered glass to stabilize static edges.
  //   - Sharp specular mirror/enamel highlights: subtle reactivity keeps reflections responsive without nuking accumulation
  //   - Global event hint (params.tuning.y): NVT publish pulse or discrete light step
  let transReactive = select(0.0, clamp(matExtra.r * params.tuning.z, 0.0, 0.52), isGlass);
  let specFrac = clamp(luma(curSpec) / max(luma(curCol), 0.02), 0.0, 1.0);
  let sharpSpecMask = 1.0 - smoothstep(0.05, 0.24, roughness);
  // Keep the display upscaler from carrying a dim reflection along with
  // the wood. Allow both arriving glints and their trailing edges to update.
  let glint = smoothstep(0.0, 0.62, specFrac);
  let satin = smoothstep(0.08, 0.25, roughness) * (1.0 - smoothstep(0.44, 0.67, roughness));
  let response = glint * (0.23 * params.reflections.x + 0.13 * params.reflections.y)
               + satin * params.reflections.y * 0.06;
  let specReactive = select(max(specFrac * sharpSpecMask * 0.22, response), 0.0, isGlass);
  let globalReactive = clamp(params.tuning.y, 0.0, 0.85);
  let reactive = clamp(max(max(transReactive, specReactive), globalReactive), 0.0, 0.90);

  textureStore(finalOutTex, px, vec4<f32>(curCol, 1.0));
  textureStore(reactiveOutTex, px, vec4<f32>(reactive, specReactive, max(transReactive, globalReactive), 1.0));
}
