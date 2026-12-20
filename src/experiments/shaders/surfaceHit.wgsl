// Only included in the opaque and glass tracing modules. 256 x 208 B = 52 KiB,
// using a uniform buffer because the opaque pass already uses eight storage buffers.
struct SurfaceMaterial {
  absorptionThin: vec4<f32>, // rgb Beer tint, w thin-walled
  tintFlags: vec4<f32>,      // rgb glass tint or dielectric F0, w UV transform flags (1,2,4) and solid optics (8)
  tile: vec4<f32>,           // inner atlas rectangle
  factors: vec4<f32>,        // normal scale XY, roughness and metallic factors
  uvU: vec4<f32>,
  uvV: vec4<f32>,
  roughU: vec4<f32>,
  roughV: vec4<f32>,
  metalU: vec4<f32>,
  metalV: vec4<f32>,
  emission: vec4f,
  glowU: vec4f,
  glowV: vec4f,
};
@group(0) @binding(22) var surfaceAtlasTex: texture_2d<f32>;
@group(0) @binding(23) var<uniform> hitMaterials: array<SurfaceMaterial, 256>;

fn surfaceDielectricF0(hit: HitInfo) -> vec3<f32> {
  if (hit.materialId == 0u || hit.transmission > 0.05) { return vec3<f32>(0.04); }
  return hitMaterials[hit.materialId].tintFlags.rgb;
}

fn glassAbsorption(materialId: f32) -> vec3<f32> {
  let id = select(materialId, -1.0 - materialId, materialId < 0.0);
  return hitMaterials[u32(clamp(id + 0.5, 0.0, 255.0))].absorptionThin.rgb;
}

fn surfaceWrap(value: f32, mode: f32) -> f32 {
  var v = fract(value);
  if (abs(mode) == 2.0) {
    v = clamp(value, 0.0, 1.0);
  } else if (abs(mode) == 3.0) {
    v = 1.0 - abs(2.0 * fract(value * 0.5) - 1.0);
  }
  return select(v, 1.0 - v, mode < 0.0);
}

fn surfaceUV(uv: vec2<f32>, tile: vec4<f32>, rowU: vec4<f32>, rowV: vec4<f32>) -> vec2<f32> {
  let src = vec3<f32>(uv, 1.0);
  let uvT = vec2<f32>(surfaceWrap(dot(src, rowU.xyz), rowU.w), surfaceWrap(dot(src, rowV.xyz), rowV.w));
  let halfTexel = vec2<f32>(0.5) / vec2<f32>(textureDimensions(surfaceAtlasTex, 0));
  return clamp(tile.xy + uvT * tile.zw, tile.xy + halfTexel, tile.xy + tile.zw - halfTexel);
}

// Shade a detailed secondary hit only when the arriving lobe is narrow. In
// particular, shadow traversal and the diffuse GI cache do no extra atlas reads.
fn resolveHitSurface(hit: HitInfo, rayDir: vec3<f32>, roughness: f32) -> HitInfo {
  if (!hit.hit || hit.materialId == 0u || roughness >= 0.5) { return hit; }
  let i = hit.materialId;
  let tile = hitMaterials[i].tile;
  if (tile.z <= 0.0) { return hit; }

  let uv = surfaceUV(hit.uv, tile, hitMaterials[i].uvU, hitMaterials[i].uvV);
  let packed = textureSampleLevel(surfaceAtlasTex, atlasSampler, uv, 0.0);
  let flags = u32(hitMaterials[i].tintFlags.w);
  let factors = hitMaterials[i].factors;
  var r = packed.b;
  var m = packed.a;
  // Shared normal / ORM UVs require only one bilinear fetch. Preserve distinct
  // KHR_texture_transform offsets and repeats when a material uses them.
  if ((flags & 1u) != 0u) {
    let ru = surfaceUV(hit.uv, tile, hitMaterials[i].roughU, hitMaterials[i].roughV);
    let rm = textureSampleLevel(surfaceAtlasTex, atlasSampler, ru, 0.0);
    r = rm.b;
    if ((flags & 4u) != 0u) { m = rm.a; }
  }
  if ((flags & 2u) != 0u) {
    let mu = surfaceUV(hit.uv, tile, hitMaterials[i].metalU, hitMaterials[i].metalV);
    m = textureSampleLevel(surfaceAtlasTex, atlasSampler, mu, 0.0).a;
  }

  var result = hit;
  let detail = 1.0 - smoothstep(0.28, 0.5, roughness);
  result.roughness = mix(hit.roughness, clamp(r * factors.z, 0.0, 1.0), detail);
  result.metalness = mix(hit.metalness, clamp(m * factors.w, 0.0, 1.0), detail);
  let code = u32(abs(hit.flipY));
  if (code >= 2u && any(factors.xy != vec2<f32>(0.0))) {
    // 11+11-bit octahedral tangent, one bit for mirrored UVs. The sign of
    // hit.flipY belongs to the albedo texture, independent of tangent handedness.
    let bits = code - 2u;
    let tc = vec2<f32>(f32(bits & 2047u), f32((bits >> 11u) & 2047u)) * (2.0 / 2047.0) - 1.0;
    var tangent = vec3<f32>(tc, 1.0 - abs(tc.x) - abs(tc.y));
    if (tangent.z < 0.0) {
      let hemi = select(vec2<f32>(-1.0), vec2<f32>(1.0), tc >= vec2<f32>(0.0));
      tangent = vec3<f32>((vec2<f32>(1.0) - abs(tc.yx)) * hemi, tangent.z);
    }
    if (hit.instanceId != 0u) {
      tangent = (params.instances[hit.instanceId].worldMatrix * vec4<f32>(tangent, 0.0)).xyz;
    }
    let n = hit.normal;
    let tOrtho = tangent - n * dot(n, tangent);
    let len2 = dot(tOrtho, tOrtho);
    if (len2 > 1e-12) {
      let t = tOrtho * inverseSqrt(len2);
      let handedness = select(1.0, -1.0, (bits & 4194304u) != 0u);
      let b = cross(n, t) * handedness;
      let xy = packed.xy * 2.0 - 1.0;
      let z = sqrt(max(1.0 - dot(xy, xy), 1e-4));
      let tilt = xy * factors.xy * detail;
      let mapped = normalize(n * z + t * tilt.x + b * tilt.y);
      // Fade out perturbations that face away from the incoming ray or the geometry.
      let valid = smoothstep(0.0, 0.08, min(dot(mapped, hit.geomNormal), -dot(mapped, rayDir)));
      result.normal = normalize(mix(n, mapped, valid));
    }
  }
  return result;
}
