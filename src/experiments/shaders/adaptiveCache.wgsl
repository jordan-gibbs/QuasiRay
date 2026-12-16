// Only reuse visibility. Radiance in radCount.xyz also contains emission,
// particles and the proxy material, so reading it here would change exposure.
// Exact evaluation stays available to specular paths and all cache misses.
fn evalDirectIrradAtHit(hitPos: vec3<f32>, hitNorm: vec3<f32>, offsetNormal: vec3<f32>, numLights: u32) -> SecondaryLighting {
  return evalDirectWithVisibility(hitPos, hitNorm, offsetNormal, numLights, 0u, 0u);
}

// Return irradiance / pi for secondary diffuse hits. The caller applies the
// actual textured albedo and diffuse fraction. Use the same taps and weights as
// indoorBounce for indirect lighting, with stricter support for hard shadows.
fn adaptiveIndoorLighting(hit: HitInfo, numLights: u32) -> vec3<f32> {
  let cellSize = params.cameraPos.w;
  let cell = vec3<i32>(floor(hit.pos / cellSize));
  let bucket = hashCell4(cell, normalBucket6(hit.normal), params.counts.y);
  let info = hashMeta[bucket];
  var indirect = vec3<f32>(0.0);
  var mass = 0.0;

  // Per-light unanimity over stable observations is a zero-variance test.
  // Unknown visibility (including a penumbra sample) vetoes both masks.
  var lit = 255u;
  var shadow = 255u;
  var support = 0.0;
  var centroid = vec3<f32>(0.0);
  var covered = false;
  let planeLimit = min(0.045, 0.012 / cellSize);
  for (var i = 0u; i < min(24u, info.y); i++) {
    let g = gaussians[hashIndices[info.x + i]];
    let n = dot(hit.normal, g.normalRgh.xyz);
    let delta = (g.posArea.xyz - hit.pos) / cellSize;
    let depth = abs(dot(delta, hit.normal));
    if (n < 0.65 || depth > 0.4 || dot(g.emissiveId.xyz, g.emissiveId.xyz) > 0.02) { continue; }
    let d2 = dot(delta, delta);
    let weight = n * n * exp(-d2 - 8.0 * depth * depth);
    indirect += g.indirectSu.xyz * weight;
    mass += weight;

    // Reject spatial hash collisions, corners and samples on parallel layers.
    if (d2 > 0.81 || n < 0.9 || dot(hit.geomNormal, g.normalRgh.xyz) < 0.96 ||
        max(abs(dot(delta, hit.geomNormal)), abs(dot(delta, g.normalRgh.xyz))) > planeLimit) { continue; }
    let bits = u32(g.radCount.w);
    let stable = bits >> 16u;
    lit &= stable & bits;
    shadow &= stable & ~bits;
    support += weight;
    centroid += delta * weight;
    covered = covered || (d2 <= 0.20 && d2 * cellSize * cellSize <= g.posArea.w);
  }
  // At least two samples, one within a splat spacing, and a balanced
  // neighborhood. Avoid extrapolating beyond the last surfel at a boundary.
  let trusted = covered && support >= 1.35 && dot(centroid, centroid) <= 0.1225 * support * support &&
                hit.instanceId == 0u && abs(hit.transmission) < 0.05;
  let light = evalDirectWithVisibility(hit.pos, hit.normal, hit.geomNormal, numLights,
                                       select(0u, lit, trusted), select(0u, shadow, trusted));
  return light.diffuse + indirect / max(0.18, mass);
}
