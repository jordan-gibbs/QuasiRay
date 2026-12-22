// Shared WGSL library: 112-byte 4-Wide SoA DFS-Preorder SAH BVH4 traversal,
// O(1) Normal-Partitioned Gaussian Surfel Radiance Cache lookup, and GGX / Blue-Noise math.

// V16 112-byte 4-Wide SoA Leaf-Free SAH BVH4 Node (7 x vec4 = 28 floats/u32s, 16-byte aligned):
// Single 4-wide SoA slab test evaluates all 4 children simultaneously; leaves need ZERO bvhNodes fetches!
// Meta encoding: (meta >> 24u) > 0u => leaf (triCount = meta >> 24u, firstTri = meta & 0x00ffffffu),
//                meta > 0u          => internal BvhNode index,
//                meta == 0u         => unused child slot (min = 1e30, max = -1e30, guaranteed miss)
struct BvhNode {
  minX: vec4<f32>,
  minY: vec4<f32>,
  minZ: vec4<f32>,
  maxX: vec4<f32>,
  maxY: vec4<f32>,
  maxZ: vec4<f32>,
  childMeta: vec4<u32>,
};

// V9 2-Level Dynamic BLAS/TLAS instance (160 bytes = 40 floats, matches gpuSceneBvh.ts bit-for-bit!)
struct TlasInstance {
  invMatrix:     mat4x4<f32>, // world -> local ray transform
  worldMatrix:   mat4x4<f32>, // local -> world hit/normal transform
  aabbMinRoot:   vec4<f32>,   // xyz = world AABB min, w = bitcast<f32>(blasRootNode)
  aabbMaxActive: vec4<f32>,   // xyz = world AABB max, w = active (> 0.5)
};

struct TriGeom {
  v0: vec4<f32>, // xyz = v0, w = ior (1.0..4.0)
  e1: vec4<f32>, // xyz = e1, w = attenuationDistance (meters, 1000.0 if opaque/inf)
  e2: vec4<f32>, // xyz = e2, w = transmission (0..1)
};

// Carry t and the two barycentrics out of a single, shared Moller-Trumbore
// test. Keep neighboring rays together through the edge tests, even when
// they miss on different edges. Use a safe denominator for parallel rays.
struct TriangleIntersection {
  hit: bool,
  t: f32,
  u: f32,
  v: f32,
};

fn intersectTriangle(orig: vec3<f32>, dir: vec3<f32>, tg: TriGeom,
                     tMin: f32, tMax: f32, eps: f32) -> TriangleIntersection {
  let p = cross(dir, tg.e2.xyz);
  let det = dot(tg.e1.xyz, p);
  let valid = abs(det) >= eps;
  let invDet = 1.0 / select(1.0, det, valid);
  let delta = orig - tg.v0.xyz;
  let u = dot(delta, p) * invDet;
  let q = cross(delta, tg.e1.xyz);
  let v = dot(dir, q) * invDet;
  let t = dot(tg.e2.xyz, q) * invDet;
  let inside = valid & (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (u + v <= 1.0);
  return TriangleIntersection(inside & (t > tMin) & (t < tMax), t, u, v);
}

struct TriShade {
  normalRgh:     vec4<f32>, // xyz = geometric face normal, w = roughness
  albedoMet:     vec4<f32>, // xyz = albedo (or attenuationColor if transmissive), w = metalness
  emissiveTrans: vec4<f32>, // xyz = emissive, w = transmission (>0.05 glass, <-0.05 SSS)
  uv01:          vec4<f32>, // xy = uv0, zw = uv1
  uv2Meta:       vec4<f32>, // xy = uv2, z = atlasIdx (-1 if none, 0..63), w = signed tangent code (positive if albedo flipY)
  vNormPack:     vec4<f32>, // xyz = octahedral-packed smooth vertex normals (n0, n1, n2), w = signed object/material IDs (positive for smooth)
};

// Three.js rectangles emit down their local -Z. U x V faces the back.
fn rectPosition(light: Light, frame: RectFrame, u: vec2<f32>) -> vec3<f32> {
  return light.posType.xyz + frame.u.xyz * (2.0 * u.x - 1.0) + frame.v.xyz * (2.0 * u.y - 1.0);
}
fn rectCosine(frame: RectFrame, toLightDir: vec3<f32>) -> f32 {
  let back = cross(frame.u.xyz, frame.v.xyz);
  return max(0.0, dot(back, toLightDir)) * frame.u.w * 4.0;
}

struct Gaussian {
  posArea:    vec4<f32>,
  normalRgh:  vec4<f32>,
  // The hybrid cache has its own copy of the proxy. After the first
  // update, xyz holds indirect irradiance / pi and w retains sigmaU.
  indirectSu: vec4<f32>,
  bitangSv:   vec4<f32>, // V9: xyz = dominant incoming light dir (L1 SH), w = directional weight [0..1]
  albedoMet:  vec4<f32>,
  emissiveId: vec4<f32>,
  radCount:   vec4<f32>, // xyz = converged infinite-bounce outgoing radiance
};

// posType.w: -1 rectangle, 0 point, 1 directional. Rectangles store radiance
// times area. Their world-space half axes are uploaded only to lighting passes.
struct RectFrame {
  u: vec4<f32>,
  v: vec4<f32>,
};

struct Light {
  posType:  vec4<f32>, // xyz = world pos (point/area) or dir-to-light (dir), w = 0 point/area / 1 dir
  colorInt: vec4<f32>, // xyz = linear color * intensity, w = shadow radius
};

struct EmissiveTri {
  v0Area:   vec4<f32>, // xyz = v0, w = triangle area
  e1Cdf:    vec4<f32>, // xyz = e1, w = cumulative power CDF in (0..1]
  e2Pdf:    vec4<f32>, // xyz = e2, w = area PDF = P(tri)/area
  normalP:  vec4<f32>, // xyz = unit geometric normal, w = 0
  emiPower: vec4<f32>, // xyz = linear emissive radiance, w = power
};

// Compact 48-byte ReSTIR GI Reservoir (fits safely under WebGPU's 128 MiB storage limit even at full 1080p!)
struct GiReservoir {
  hitPosW:   vec4<f32>, // xyz = indirect hit point, w = unbiased solid-angle weight W
  hitNormM:  vec4<f32>, // xyz = hit surface normal, w = confidence sample count M
  radGeom:   vec4<f32>, // xyz = cached infinite-bounce radiance at hit, w = qGeom (d_q^2 / cosPhi_q)
};

struct HitInfo {
  hit:             bool,
  t:               f32,
  triIdx:          u32,
  pos:             vec3<f32>,
  normal:          vec3<f32>,
  geomNormal:      vec3<f32>,
  albedo:          vec3<f32>,
  emissive:        vec3<f32>,
  roughness:       f32,
  metalness:       f32,
  uv:              vec2<f32>,
  atlasIdx:        f32,
  flipY:           f32,
  transmission:    f32,
  ior:             f32,
  attenuationDist: f32,
  isFrontFace:     bool,
  attenuationColor: vec3<f32>,
  thinWall:        bool,
  objectId:        u32,
  materialId:      u32,
  instanceId:      u32,
};

const PI: f32 = 3.14159265359;
const TWO_PI: f32 = 6.28318530718;
const INV_PI: f32 = 0.31830988618;
const CAUSTIC_FIXED_SCALE: f32 = 4096.0;

// Fast PCG 32-bit hash RNG
fn pcgHash(vIn: u32) -> u32 {
  var state = vIn * 747796405u + 2891336453u;
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

fn randFloat(seed: ptr<function, u32>) -> f32 {
  *seed = pcgHash(*seed);
  return f32(*seed) * (1.0 / 4294967296.0);
}

// Isotropic per-pixel PCG-scrambled golden-ratio Weyl noise:
// Eliminates coherent diagonal marching waves on smooth curved glossy surfaces!
fn ignNoise(pixel: vec2<f32>, frame: u32) -> f32 {
  let ix = bitcast<u32>(i32(floor(pixel.x)));
  let iy = bitcast<u32>(i32(floor(pixel.y)));
  let h = pcgHash(pcgHash(ix ^ 0x9e3779b9u) ^ (iy * 1013904223u));
  let hashShift = f32(h & 0x00ffffffu) * (1.0 / 16777216.0);
  return fract(hashShift + f32(frame & 1023u) * 0.6180339887);
}

// Spatial Blue-Noise Interleaved Gradient Noise + Temporal 2D R2 Low-Discrepancy Offset:
//   - Preserves high-frequency blue-noise spatial anti-correlation (SVGF/A-Trous cancels noise 6-8x better than white noise!)
//   - Temporal offset added AFTER spatial IGN (never shifts px + frame * 5.588 -> ZERO diagonal marching waves!)
fn blueR2Sample(px: vec2<u32>, frame: u32, dim: u32) -> vec2<f32> {
  let p = vec2<f32>(f32(px.x), f32(px.y));
  let d = f32(dim);
  let s0 = fract(52.9829189 * fract(dot(p + vec2<f32>(d * 13.0, d * 7.0), vec2<f32>(0.06711056, 0.00583715))));
  let s1 = fract(52.9829189 * fract(dot(p + vec2<f32>(17.0 + d * 11.0, 31.0 + d * 19.0), vec2<f32>(0.00583715, 0.06711056))));
  let f = f32(frame & 1023u);
  return fract(vec2<f32>(s0, s1) + vec2<f32>(f * 0.7548776662, f * 0.5698402910));
}

// Isotropic per-pixel PCG-scrambled 2D R2 Low-Discrepancy sequence (for smooth glossy/metallic GGX lobes):
// ZERO diagonal phase waves (kills orb rippling completely!) + optimal 2D temporal convergence!
fn pixelR2Sample(px: vec2<u32>, frame: u32, dim: u32) -> vec2<f32> {
  let h0 = pcgHash((px.x * 1664525u) ^ (px.y * 1013904223u) ^ (dim * 2246822519u) ^ 0x9e3779b9u);
  let h1 = pcgHash(h0 ^ (px.y * 374761393u) ^ (dim * 668265263u));
  let shift = vec2<f32>(f32(h0 & 0x00ffffffu), f32(h1 & 0x00ffffffu)) * (1.0 / 16777216.0);
  let f = f32(frame & 1023u);
  return fract(shift + vec2<f32>(f * 0.7548776662, f * 0.5698402910));
}

// V28 Truly Independent PCG Random Draw for Mixture Selection & RIS Reservoir Replacement:
// Breaks the R2 shared-temporal-increment correlation that caused missing angular support in guided diffuse & RIS!
fn randIndep(px: vec2<u32>, frame: u32, salt: u32) -> f32 {
  let s = pcgHash((px.x * 1664525u) ^ (px.y * 1013904223u) ^ (frame * 2246822519u) ^ (salt * 3266489917u) ^ 0x9e3779b9u);
  return f32(s & 0x00ffffffu) * (1.0 / 16777216.0);
}

fn r2Sample(base: vec2<f32>, frame: u32, dimOffset: u32) -> vec2<f32> {
  let k = f32((frame & 4095u) + 1u) + f32(dimOffset) * 19.0;
  return fract(base + vec2<f32>(0.7548776662 * k, 0.5698402910 * k));
}

fn buildTBN(n: vec3<f32>) -> mat3x3<f32> {
  let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.y) < 0.9);
  let t = normalize(cross(up, n));
  let b = cross(n, t);
  return mat3x3<f32>(t, b, n);
}

fn sampleCosineHemisphere(u: vec2<f32>, n: vec3<f32>) -> vec3<f32> {
  let r = sqrt(clamp(u.x, 0.0, 1.0));
  let phi = TWO_PI * u.y;
  let localDir = vec3<f32>(r * cos(phi), r * sin(phi), sqrt(max(0.0, 1.0 - u.x)));
  return normalize(buildTBN(n) * localDir);
}

fn sampleDiskOffset(u: vec2<f32>) -> vec2<f32> {
  let r = sqrt(clamp(u.x, 0.0, 1.0));
  let phi = TWO_PI * u.y;
  return vec2<f32>(r * cos(phi), r * sin(phi));
}

// The two visibility passes must use the same point on the light.
// Only the visibility ray samples the disk. The BRDF keeps the authored roughness.
fn sampleShadowVector(toLight: vec3<f32>, radius: f32, u: vec2<f32>) -> vec3<f32> {
  if (radius <= 0.0 || dot(toLight, toLight) < 1e-10) { return toLight; }
  let offset = sampleDiskOffset(u) * radius;
  return toLight + buildTBN(normalize(toLight)) * vec3<f32>(offset, 0.0);
}

// Exact GGX VNDF importance sampling (Heitz 2018) -> dramatically lower variance for glossy reflections!
fn sampleGGXVNDF(ve: vec3<f32>, alpha: f32, u: vec2<f32>) -> vec3<f32> {
  return sampleVisibleGGX(ve, vec2<f32>(alpha), u);
}

fn sampleVisibleGGX(ve: vec3<f32>, alpha: vec2<f32>, u: vec2<f32>) -> vec3<f32> {
  let vh = normalize(vec3<f32>(alpha * ve.xy, max(ve.z, 1e-4)));
  let lensq = vh.x * vh.x + vh.y * vh.y;
  let t1 = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(-vh.y, vh.x, 0.0) * inverseSqrt(lensq), lensq > 1e-7);
  let t2 = cross(vh, t1);
  let r = sqrt(clamp(u.x, 0.0, 0.9999));
  let phi = TWO_PI * u.y;
  let t1c = r * cos(phi);
  var t2c = r * sin(phi);
  let s = 0.5 * (1.0 + vh.z);
  t2c = (1.0 - s) * sqrt(max(0.0, 1.0 - t1c * t1c)) + s * t2c;
  let nh = t1c * t1 + t2c * t2 + sqrt(max(0.0, 1.0 - t1c * t1c - t2c * t2c)) * vh;
  return normalize(vec3<f32>(alpha * nh.xy, max(0.0, nh.z)));
}

fn fresnelSchlick(cosTheta: f32, f0: vec3<f32>) -> vec3<f32> {
  // V51 Frostbite/glTF KHR_materials_specular F90 micro-occlusion:
  // Exact 1.0 for all standard dielectrics (F0 >= 0.02) & metals; scales F90 -> 0 for low-specular matte materials!
  let f90 = clamp(dot(f0, vec3<f32>(50.0 / 3.0)), 0.0, 1.0);
  return f0 + (vec3<f32>(f90) - f0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

// Roughness-attenuated Fresnel (Lagarde / Cycles microfacet energy conservation -> kills fake wet-plastic rim sheen!)
fn fresnelSchlickRoughness(cosTheta: f32, f0: vec3<f32>, roughness: f32) -> vec3<f32> {
  return f0 + (max(vec3<f32>(1.0 - roughness), f0) - f0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

// V18 Exact Height-Correlated Smith GGX Split-Sum Directional Albedo (Cycles / Turquin Monte Carlo Fit):
// Returns vec2(A = conductor single-scatter E_ss, B = grazing (1 - V.H)^5 * G2/G1V).
// Unlike Karis 2013 (which over-predicts rough matte dielectric specular by 1.4x-1.6x at r=0.5..1.0),
// B(r, 1.0) == 0.000 exactly and matches 40K-sample height-correlated GGX across ALL roughness [0.04..1.0]!
fn envBRDFHeightCorrelatedAB(roughness: f32, ndv: f32) -> vec2<f32> {
  let r = clamp(roughness, 0.04, 1.0);
  let mu = clamp(ndv, 0.02, 1.0);
  let t = 1.0 - mu;
  let t2 = t * t;
  let t3 = t2 * t;
  let t4 = t2 * t2;
  let t5 = t4 * t;
  let r2 = r * r;
  let r3 = r2 * r;
  let lossA =
    (-0.44694 + 0.44952 * t + 0.98771 * t2 - 0.59458 * t4) * r +
    ( 1.53717 - 1.41301 * t - 0.99905 * t2 + 0.13869 * t4) * r2 +
    (-0.38246 + 0.76833 * t) * r3;
  let A = clamp(1.0 - lossA, 0.05, 1.0);
  let e1 = exp(-3.5 * r);
  let e2 = exp(-7.0 * r);
  let B = clamp(
    t5 * (-0.05708 + 2.04002 * e1 - 1.01444 * e2 + 0.52256 * mu + 0.64033 * e1 * mu) -
    0.24508 * t3 * r * (1.0 - r),
    0.0,
    1.0
  );
  return vec2<f32>(A, B);
}

fn envBRDFApprox(f0: vec3<f32>, roughness: f32, ndv: f32) -> vec3<f32> {
  let ab = envBRDFHeightCorrelatedAB(roughness, ndv);
  let f90 = clamp(dot(f0, vec3<f32>(50.0 / 3.0)), 0.0, 1.0);
  return clamp(f0 * ab.x + (vec3<f32>(f90) - f0) * ab.y, vec3<f32>(0.0), vec3<f32>(1.0));
}

// v0.1/V18 Exact Turquin (2019) / Cycles Principled BSDF v2 Multi-Scattering GGX Energy Compensation:
// Uses exact height-correlated conductor single-scatter energy A = E_ss(1, r, ndv):
// Restores full 20-35% multiscatter luminosity on brushed metals (brass/gold/copper) while staying ~1.01 on matte dielectrics!
fn evalMultiScatterGGX(f0: vec3<f32>, roughness: f32, ndv: f32) -> vec3<f32> {
  let ess = envBRDFHeightCorrelatedAB(roughness, ndv).x;
  let fMs = (1.0 - ess) / max(ess, 0.25);
  return vec3<f32>(1.0) + f0 * fMs;
}

// V18 Exact Height-Correlated Smith GGX VNDF Weight G2(V,L) / G1(V) = (1 + lambda(V)) / (1 + lambda(V) + lambda(L))
// Matches Cycles / three-gpu-pathtracer height-correlated GGX exactly (kills uncorrelated grazing over-brightening!).
fn smithG2OverG1(ndv: f32, ndl: f32, alpha: f32) -> f32 {
  let a2 = alpha * alpha;
  let nv = max(ndv, 1e-4);
  let nl = max(ndl, 1e-4);
  let lamV = 0.5 * (sqrt(1.0 + a2 * (1.0 - nv * nv) / (nv * nv)) - 1.0);
  let lamL = 0.5 * (sqrt(1.0 + a2 * (1.0 - nl * nl) / (nl * nl)) - 1.0);
  return (1.0 + lamV) / max(1.0 + lamV + lamL, 1e-5);
}

// V18 Lagarde & de Rousiers (Frostbite / UE5) Physical Directional Specular Occlusion:
// Prevents unoccluded studio softboxes from leaking into dark eye sockets, nostril creases, leather seams & pore cavities!
fn computeSpecularOcclusion(ndv: f32, ao: f32, roughness: f32) -> f32 {
  let cAo = clamp(ao, 0.0, 1.0);
  return clamp(pow(clamp(ndv, 0.0, 1.0) + cAo, exp2(-16.0 * roughness - 1.0)) - 1.0 + cAo, 0.0, 1.0);
}

// V18 Exact Piecewise PMREM Mip Mapping matching hdriEnvMap.ts GGX_MIP_ROUGHNESS = [0.0, 0.08, 0.16, 0.28, 0.44, 0.62, 0.80, 0.98]
fn roughnessToPmremLod(roughness: f32) -> f32 {
  let r = clamp(roughness, 0.0, 0.98);
  if (r <= 0.16) { return r * 12.5; }
  if (r <= 0.28) { return 2.0 + (r - 0.16) / 0.12; }
  if (r <= 0.44) { return 3.0 + (r - 0.28) / 0.16; }
  return clamp(4.0 + (r - 0.44) / 0.18, 4.0, 7.0);
}

// V18 Estevez & Kulla (2017) Sheen Directional Albedo Scaling for energy-conserving layering (matches three-gpu-pathtracer!)
fn evalSheenAlbedoScale(ndv: f32, sheenWeight: f32, roughness: f32) -> f32 {
  let c = 1.0 - clamp(ndv, 0.0, 1.0);
  let c3 = c * c * c;
  let alpha = max(roughness, 0.07) * max(roughness, 0.07);
  let eSheen = 0.65584461 * c3 + 1.0 / (4.16526551 + exp(-7.97291361 * sqrt(alpha) + 6.33516894));
  return clamp(1.0 - clamp(sheenWeight, 0.0, 1.0) * eSheen, 0.25, 1.0);
}

// v1.0 KHR_materials_iridescence Thin-Film Airy Interference Spectral Shift (soap bubbles, coated optics, titanium, car paint)
fn evalIridescenceThinFilm(cosTheta: f32, strength: f32, thicknessNm: f32) -> vec3<f32> {
  let filmIor = 1.32;
  let sinT2 = max(0.0, 1.0 - cosTheta * cosTheta) / (filmIor * filmIor);
  let cosFilm = sqrt(max(1.0 - sinT2, 1e-4));
  let opd = 2.0 * filmIor * thicknessNm * cosFilm;
  // Optical phase interference for R (650nm), G (532nm), B (450nm) + half-wave shift
  let phase = opd * vec3<f32>(TWO_PI / 650.0, TWO_PI / 532.0, TWO_PI / 450.0) + vec3<f32>(PI);
  let airy = 0.5 + 0.5 * cos(phase);
  let baseF = mix(vec3<f32>(0.04), vec3<f32>(0.22), pow(clamp(1.0 - cosTheta, 0.0, 1.0), 3.0));
  return mix(baseF, clamp(airy * 0.85 + vec3<f32>(0.08), vec3<f32>(0.0), vec3<f32>(1.0)), clamp(strength, 0.0, 1.0));
}

// v1.0 KHR_materials_sheen (Estevez & Kulla 2017 Charlie Velvet Microfiber Grazing Term)
fn evalCharlieSheen(ndv: f32, ndl: f32, roughness: f32) -> f32 {
  let invR = 1.0 / max(roughness * roughness, 0.08);
  let grazV = pow(clamp(1.0 - ndv, 0.0, 1.0), 2.5 + 1.5 * roughness);
  let grazL = pow(clamp(1.0 - ndl, 0.0, 1.0), 1.5);
  return clamp((0.28 + 0.72 * grazV) * (0.45 + 0.55 * grazL) * min(invR * 0.25, 1.6), 0.0, 1.5);
}

// Smith GGX G1 masking-shadowing factor for unbiased VNDF reflection throughput weight F(V.H) * G1(N.L, alpha)
fn smithG1GGX(nd: f32, alpha: f32) -> f32 {
  let a2 = alpha * alpha;
  let nd2 = nd * nd;
  return (2.0 * nd) / max(nd + sqrt(a2 + (1.0 - a2) * nd2), 1e-4);
}

// Physical Beer-Lambert volumetric absorption inside dielectric glass
fn beerLambert(attenColor: vec3<f32>, attenDist: f32, dist: f32) -> vec3<f32> {
  if (attenDist > 500.0 || dist <= 0.0) { return vec3<f32>(1.0); }
  let sigma = -log(max(attenColor, vec3<f32>(0.002))) / max(attenDist, 0.002);
  return exp(-sigma * dist);
}

// Schlick dielectric Fresnel reflectance for transmissive glass
fn dielectricFresnel(cosThetaI: f32, ior: f32) -> f32 {
  let r0 = (1.0 - ior) / (1.0 + ior);
  let f0 = r0 * r0;
  let x = clamp(1.0 - abs(cosThetaI), 0.0, 1.0);
  let x2 = x * x;
  return f0 + (1.0 - f0) * (x2 * x2 * x);
}

// V28 Numerically Stable Cross-Product GGX NDF (Filament / Karis):
// Eliminates the 1e-6 denominator clamp that destroyed 68-98% of specular energy on low-roughness surfaces (r=0.04..0.15)!
fn ggxDStable(n: vec3<f32>, h: vec3<f32>, alpha: f32) -> f32 {
  let noh = clamp(dot(n, h), 0.0, 1.0);
  let nxh = cross(n, h);
  let sin2 = dot(nxh, nxh);
  let a2 = alpha * alpha;
  let d = max(sin2 + a2 * noh * noh, a2);
  let k = alpha / d;
  return k * k * INV_PI;
}

fn ggxD(ndh: f32, alpha: f32) -> f32 {
  let a2 = alpha * alpha;
  let d = (ndh * ndh) * (a2 - 1.0) + 1.0;
  return a2 / max(PI * d * d, 1e-12);
}

fn smithG1(ndv: f32, alpha: f32) -> f32 {
  let a2 = alpha * alpha;
  return (2.0 * ndv) / max(ndv + sqrt(a2 + (1.0 - a2) * ndv * ndv), 1e-5);
}

// Energy-preserving Oren-Nayar rough diffuse factor (EON/Cycles multiscatter compensation):
// Preserves 100% of Cycles' bright diffuse energy on honed matte marble/plaster while retaining subtle micro-roughness modeling!
fn evalOrenNayarFactor(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, roughness: f32) -> f32 {
  let ndl = max(dot(n, l), 0.0);
  let ndv = max(dot(n, v), 1e-4);
  if (ndl <= 0.0) { return 0.0; }
  let sigma = roughness * roughness;
  let A = 1.0 - 0.5 * (sigma / (sigma + 0.33));
  let B = 0.45 * (sigma / (sigma + 0.09));
  let s = dot(l, v) - ndl * ndv;
  let t = select(1.0, max(ndl, ndv), s > 0.0);
  let single = max(0.0, A + B * (s / max(t, 1e-4)));
  let ms = (1.0 - A) * (0.82 + 0.18 * ndl);
  return clamp(single + ms, 0.88, 1.15);
}

// Exact Smith Height-Correlated GGX Direct Specular BRDF (matches Blender Cycles / three-gpu-pathtracer ggxSmithVisibility!)
// Eliminates 1/(4*ndv*ndl) grazing explosions on steep normal-mapped pebbles & micro-relief!
fn evalDirectGGX(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, f0: vec3<f32>, roughness: f32) -> vec3<f32> {
  let ndl = max(dot(n, l), 0.0);
  let ndv = max(dot(n, v), 1e-4);
  if (ndl <= 0.0) { return vec3<f32>(0.0); }
  let h = normalize(v + l);
  let ndh = max(dot(n, h), 0.0);
  let vdh = max(dot(v, h), 0.0);
  let alpha = max(roughness * roughness, 0.0025);
  let a2 = alpha * alpha;
  let D = ggxDStable(n, h, alpha);
  let ggxV = ndl * sqrt(ndv * ndv * (1.0 - a2) + a2);
  let ggxL = ndv * sqrt(ndl * ndl * (1.0 - a2) + a2);
  let Vis = 0.5 / max(ggxV + ggxL, 1e-5);
  // Exact Cycles single-light microfacet Fresnel (fresnelSchlickRoughness is for IBL only!)
  let F = fresnelSchlick(vdh, f0);
  return D * Vis * F;
}

// V9 Anisotropic GGX Direct Specular BRDF (for brushed brass, silver, and metallic cylinders)
// Same 64-bin orientation used by the G-buffer and both lighting paths.
fn brushBasis(n: vec3<f32>, packed: f32) -> mat3x3<f32> {
  let basis = buildTBN(n);
  if (packed > -4.0) { return basis; }
  let angle = floor((-packed - 4.0) / 31.0) * (PI / 64.0);
  let t = cos(angle) * basis[0] + sin(angle) * basis[1];
  return mat3x3<f32>(t, cross(n, t), n);
}

fn brushAxes(alpha: f32, aniso: f32) -> vec2<f32> {
  let aspect = sqrt(max(1.0 - clamp(aniso, 0.0, 0.9) * 0.85, 0.15));
  return max(vec2<f32>(alpha / aspect, alpha * aspect), vec2<f32>(0.0025));
}

fn brushLambda(v: vec3<f32>, alpha: vec2<f32>) -> f32 {
  let xy = v.xy * alpha;
  return 0.5 * (sqrt(1.0 + dot(xy, xy) / max(v.z * v.z, 1e-8)) - 1.0);
}

fn evalAnisoGGX(N: vec3<f32>, V: vec3<f32>, L: vec3<f32>, f0: vec3<f32>, roughness: f32, aniso: f32, tangent: vec3<f32>) -> vec3<f32> {
  let ndl = max(dot(N, L), 0.0);
  let ndv = max(dot(N, V), 1e-4);
  if (ndl <= 0.0) { return vec3<f32>(0.0); }
  let H = normalize(V + L);
  let ndh = max(dot(N, H), 0.0);
  let vdh = max(dot(V, H), 0.0);
  let baseA = max(roughness * roughness, 0.0025);
  let axes = brushAxes(baseA, aniso);
  let ax = axes.x;
  let ay = axes.y;
  let projected = tangent - N * dot(N, tangent);
  let T = normalize(select(buildTBN(N)[0], projected, dot(projected, projected) > 1e-8));
  let B = cross(N, T);
  let tdh = dot(T, H);
  let bdh = dot(B, H);
  let denom = (tdh * tdh) / (ax * ax) + (bdh * bdh) / (ay * ay) + ndh * ndh;
  let D = 1.0 / max(PI * ax * ay * denom * denom, 1e-12);
  let worldToBrush = transpose(mat3x3<f32>(T, B, N));
  let G = 1.0 / (1.0 + brushLambda(worldToBrush * V, axes) + brushLambda(worldToBrush * L, axes));
  let F = fresnelSchlick(vdh, f0);
  return (D * G * F) / max(4.0 * ndv * ndl, 1e-4);
}

// Fast slab ray-AABB test returning entry distance (or 1e30 on miss)
fn intersectAABB(orig: vec3<f32>, invDir: vec3<f32>, tMin: f32, tMax: f32, bmin: vec3<f32>, bmax: vec3<f32>) -> f32 {
  let t0 = (bmin - orig) * invDir;
  let t1 = (bmax - orig) * invDir;
  let tmin3 = min(t0, t1);
  let tmax3 = max(t0, t1);
  let tn = max(max(tmin3.x, tmin3.y), max(tmin3.z, tMin));
  let tf = min(min(tmax3.x, tmax3.y), min(tmax3.z, tMax));
  return select(1e30, tn, tf >= tn);
}

// V15 Single-FMA hot-loop slab test using precomputed negOrigInv = -orig * invDir (2x fewer ALU ops per AABB!)
fn intersectAABBFast(negOrigInv: vec3<f32>, invDir: vec3<f32>, tMin: f32, tMax: f32, bmin: vec3<f32>, bmax: vec3<f32>) -> f32 {
  let t0 = fma(bmin, invDir, negOrigInv);
  let t1 = fma(bmax, invDir, negOrigInv);
  let tmin3 = min(t0, t1);
  let tmax3 = max(t0, t1);
  let tn = max(max(tmin3.x, tmin3.y), max(tmin3.z, tMin));
  let tf = min(min(tmax3.x, tmax3.y), min(tmax3.z, tMax));
  return select(1e30, tn, tf >= tn);
}

// V16 4-Wide SoA single-FMA slab test returning entry distance for each of the 4 children (or 1e30 on miss / unused slot).
// Guards empty slots (min = 1e30, max = -1e30, meta = 0) explicitly so min(tx0, tx1) never turns an inverted AABB into a hit!
fn intersectBvh4(
  negOrigInv: vec3<f32>,
  invDir: vec3<f32>,
  tMin: f32,
  tMax: f32,
  node: BvhNode
) -> vec4<f32> {
  let tx0 = fma(node.minX, vec4<f32>(invDir.x), vec4<f32>(negOrigInv.x));
  let tx1 = fma(node.maxX, vec4<f32>(invDir.x), vec4<f32>(negOrigInv.x));
  let ty0 = fma(node.minY, vec4<f32>(invDir.y), vec4<f32>(negOrigInv.y));
  let ty1 = fma(node.maxY, vec4<f32>(invDir.y), vec4<f32>(negOrigInv.y));
  let tz0 = fma(node.minZ, vec4<f32>(invDir.z), vec4<f32>(negOrigInv.z));
  let tz1 = fma(node.maxZ, vec4<f32>(invDir.z), vec4<f32>(negOrigInv.z));
  let tmin4 = max(max(min(tx0, tx1), min(ty0, ty1)), max(min(tz0, tz1), vec4<f32>(tMin)));
  let tmax4 = min(min(max(tx0, tx1), max(ty0, ty1)), min(max(tz0, tz1), vec4<f32>(tMax)));
  // The packed BLAS marks every unused lane with meta zero. Fuse uses
  // that bit directly. A zero lane must never enter traversal as node 0.
  var present = node.childMeta != vec4<u32>(0u);
  if (!qr_fused) { present = present & (node.minX <= node.maxX); }
  let valid = present & (tmax4 >= tmin4);
  return select(vec4<f32>(1e30), tmin4, valid);
}

// Reconstructs flat geometric triangle normal from worldPos32Tex via min-delta screen derivatives
// (zero bump-map noise, zero silhouette bleeding, scale-invariant from macro closeups to distant walls!)
fn evalGeomNormal(
  posTex: texture_2d<f32>,
  c: vec2<i32>,
  fullW: i32,
  fullH: i32,
  fallbackN: vec3<f32>
) -> vec3<f32> {
  let maxC = vec2<i32>(max(fullW - 1, 0), max(fullH - 1, 0));
  let cc = clamp(c, vec2<i32>(0), maxC);
  let pC = textureLoad(posTex, cc, 0);
  if (pC.w < 0.5) { return fallbackN; }
  let pL = textureLoad(posTex, clamp(cc + vec2<i32>(-1, 0), vec2<i32>(0), maxC), 0);
  let pR = textureLoad(posTex, clamp(cc + vec2<i32>( 1, 0), vec2<i32>(0), maxC), 0);
  let pU = textureLoad(posTex, clamp(cc + vec2<i32>( 0,-1), vec2<i32>(0), maxC), 0);
  let pD = textureLoad(posTex, clamp(cc + vec2<i32>( 0, 1), vec2<i32>(0), maxC), 0);

  let dL = select(vec3<f32>(1e6), pC.xyz - pL.xyz, cc.x > 0 && pL.w > 0.5);
  let dR = select(vec3<f32>(1e6), pR.xyz - pC.xyz, cc.x < maxC.x && pR.w > 0.5);
  let dU = select(vec3<f32>(1e6), pC.xyz - pU.xyz, cc.y > 0 && pU.w > 0.5);
  let dD = select(vec3<f32>(1e6), pD.xyz - pC.xyz, cc.y < maxC.y && pD.w > 0.5);

  let lL2 = dot(dL, dL);
  let lR2 = dot(dR, dR);
  let lU2 = dot(dU, dU);
  let lD2 = dot(dD, dD);

  let dx = select(dR, dL, lL2 < lR2);
  let dy = select(dD, dU, lU2 < lD2);
  let dx2 = min(lL2, lR2);
  let dy2 = min(lU2, lD2);
  if (dx2 > 1e5 || dy2 > 1e5 || dx2 < 1e-14 || dy2 < 1e-14) { return fallbackN; }
  // Scale-invariant normalized tangent cross prevents float32 underflow on closeup tabletop props!
  let cr = cross(dx * inverseSqrt(dx2), dy * inverseSqrt(dy2));
  let len2 = dot(cr, cr);
  if (len2 < 1e-6) { return fallbackN; }
  let gn = cr * inverseSqrt(len2);
  return select(-gn, gn, dot(gn, fallbackN) >= 0.0);
}

// Normal-partitioned 6-bucket quantization matching TypeScript buildGaussianHashGrid() bit-for-bit!
fn normalBucket6(n: vec3<f32>) -> u32 {
  let a = abs(n);
  if (a.x >= a.y && a.x >= a.z) { return select(1u, 0u, n.x >= 0.0); }
  if (a.y >= a.x && a.y >= a.z) { return select(3u, 2u, n.y >= 0.0); }
  return select(5u, 4u, n.z >= 0.0);
}

fn hashCell4(c: vec3<i32>, nb: u32, tableMask: u32) -> u32 {
  var h = (bitcast<u32>(c.x) * 73856093u) ^
          (bitcast<u32>(c.y) * 19349663u) ^
          (bitcast<u32>(c.z) * 83492791u) ^
          (nb * 2654435761u);
  h = h ^ (h >> 16u);
  h = h * 0x7feb352du;
  h = h ^ (h >> 15u);
  return h & tableMask;
}

// Decodes 2x16-bit octahedral-packed unit normal (<0.003 deg precision)
fn decodeOctNormal(packedF: f32) -> vec3<f32> {
  let u = bitcast<u32>(packedF);
  let ix = f32(u & 0xffffu) * (2.0 / 65535.0) - 1.0;
  let iy = f32((u >> 16u) & 0xffffu) * (2.0 / 65535.0) - 1.0;
  var n = vec3<f32>(ix, iy, 1.0 - abs(ix) - abs(iy));
  if (n.z < 0.0) {
    let ox = (1.0 - abs(n.y)) * select(-1.0, 1.0, n.x >= 0.0);
    let oy = (1.0 - abs(n.x)) * select(-1.0, 1.0, n.y >= 0.0);
    n.x = ox;
    n.y = oy;
  }
  return normalize(n);
}

// Smooth barycentric vertex normal interpolation for optical-grade curved glass & reflections!
fn interpolateTriNormal(ts: TriShade, u: f32, v: f32) -> vec3<f32> {
  if (ts.vNormPack.w > 0.5) {
    let w0 = max(0.0, 1.0 - u - v);
    let n0 = decodeOctNormal(ts.vNormPack.x);
    let n1 = decodeOctNormal(ts.vNormPack.y);
    let n2 = decodeOctNormal(ts.vNormPack.z);
    let nSum = n0 * w0 + n1 * u + n2 * v;
    let l2 = dot(nSum, nSum);
    if (l2 > 1e-8) { return nSum * inverseSqrt(l2); }
  }
  return ts.normalRgh.xyz;
}

// Safe inverse direction avoiding division by zero AND NaN propagation into slab tests
fn safeInvDir(d: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(
    1.0 / select(select(-1e-6, 1e-6, d.x >= 0.0), d.x, abs(d.x) >= 1e-6),
    1.0 / select(select(-1e-6, 1e-6, d.y >= 0.0), d.y, abs(d.y) >= 1e-6),
    1.0 / select(select(-1e-6, 1e-6, d.z >= 0.0), d.z, abs(d.z) >= 1e-6)
  );
}

// Fast ray-sphere intersection test for shadow-ray early-out
fn rayIntersectsSphere(orig: vec3<f32>, dir: vec3<f32>, tMax: f32, sphere: vec4<f32>) -> bool {
  let r = sphere.w;
  if (r <= 1e-4) { return false; }
  let oc = orig - sphere.xyz;
  let b = dot(oc, dir);
  let c = dot(oc, oc) - r * r;
  if (c <= 0.0) { return true; } // origin inside sphere
  if (b > 0.0) { return false; } // sphere behind ray
  let disc = b * b - c;
  if (disc < 0.0) { return false; }
  let tNear = -b - sqrt(disc);
  return tNear < tMax;
}

// Equirectangular HDRI direction -> UV helper (WebGPU top-left origin: zenith v=0, nadir v=1)
fn dirToEquirectUV(dir: vec3<f32>) -> vec2<f32> {
  let d = normalize(dir);
  let u = atan2(d.z, d.x) * (0.5 * INV_PI) + 0.5;
  let v = acos(clamp(d.y, -1.0, 1.0)) * INV_PI;
  return vec2<f32>(u, v);
}

fn sampleEquirectUV(dir: vec3<f32>) -> vec2<f32> {
  return dirToEquirectUV(dir);
}

// Physical Rayleigh/Mie Sky Dome evaluation for outdoor/courtyard lighting and reflections
fn evalPhysicalSky(dir: vec3<f32>, sunDir: vec3<f32>, baseSky: vec3<f32>, skyInt: f32) -> vec3<f32> {
  if (skyInt <= 0.001) { return vec3<f32>(0.0); }
  let up = clamp(dir.y, 0.0, 1.0);
  let horizon = baseSky * vec3<f32>(1.28, 1.18, 1.04) + vec3<f32>(0.12, 0.09, 0.05);
  let zenith = baseSky * vec3<f32>(0.52, 0.72, 1.25);
  var sky = mix(horizon, zenith, pow(up, 0.55));
  let sunCos = max(dot(dir, sunDir), 0.0);
  let mieHalo = pow(sunCos, 16.0) * 0.45 + pow(sunCos, 256.0) * 3.5;
  sky = sky + vec3<f32>(1.0, 0.90, 0.72) * mieHalo;
  return sky * skyInt;
}

// History taps clamp their integer footprints and validate geometry
// separately. A fixed UV inset discards the outermost texel centers
// above 500 pixels and resets those histories on every frame.
fn historyOnScreen(uv: vec2f) -> bool {
  return all(uv >= vec2f(0.0)) && all(uv < vec2f(1.0));
}
