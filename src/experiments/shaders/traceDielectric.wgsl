// Shared by the primary glass pass and opaque specular rays that encounter glass.
// Three nested solid media (e.g. glass, liquid, bubble). Consecutive lens
// elements are pushed and popped independently. Thin sheets leave this unchanged.
// xyz = extinction per scene unit, w = index of refraction.
const VACUUM = vec4<f32>(0.0, 0.0, 0.0, 1.0);
struct GlassMedia {
  inner: vec4<f32>,
  outer: vec4<f32>,
  enclosing: vec4<f32>,
  // Three material IDs, innermost first. Overlapping volume boundaries
  // need not be encountered in last-in, first-out order.
  ids: u32,
};

fn airMedia() -> GlassMedia {
  return GlassMedia(VACUUM, VACUUM, VACUUM, 0u);
}

fn glassLayer(ior: f32, color: vec3<f32>, distance: f32) -> vec4<f32> {
  var sigma = vec3<f32>(0.0);
  if (distance > 0.0 && distance < 1000.0) {
    sigma = -log(clamp(color, vec3<f32>(1e-5), vec3<f32>(1.0))) / distance;
  }
  return vec4<f32>(sigma, clamp(ior, 1.0, 4.0));
}

// Imported liquid volumes often overlap their container by a fraction of a
// millimeter. Leaving a lower layer changes membership, not the active IOR.
fn buriedExit(media: GlassMedia, h: HitInfo) -> bool {
  let id = h.materialId;
  return !h.isFrontFace && !h.thinWall && id != 0u && (media.ids & 255u) != id &&
         (((media.ids >> 8u) & 255u) == id || (media.ids >> 16u) == id);
}

fn crossInterface(media: GlassMedia, h: HitInfo) -> GlassMedia {
  if (h.thinWall) { return media; }
  if (h.isFrontFace) {
    let layer = glassLayer(h.ior, h.attenuationColor, h.attenuationDist);
    return GlassMedia(layer, media.inner, media.outer, ((media.ids & 0xffffu) << 8u) | h.materialId);
  }
  if (h.materialId != 0u && (media.ids & 255u) != h.materialId) {
    if (((media.ids >> 8u) & 255u) == h.materialId) {
      return GlassMedia(media.inner, media.enclosing, VACUUM, (media.ids & 255u) | ((media.ids >> 8u) & 0xff00u));
    }
    if ((media.ids >> 16u) == h.materialId) {
      return GlassMedia(media.inner, media.outer, VACUUM, media.ids & 0xffffu);
    }
  }
  return GlassMedia(media.outer, media.enclosing, VACUUM, media.ids >> 8u);
}

fn glassTint(color: vec3<f32>, thin: bool) -> vec3<f32> {
  let tint = clamp(color, vec3<f32>(0.0), vec3<f32>(1.0));
  return select(sqrt(tint), tint, thin);
}

// eta = incident IOR / transmitted IOR. Use the exact unpolarized
// dielectric reflectance on *both* sides including the critical angle.
fn interfaceFresnel(cosI: f32, eta: f32, thin: bool) -> f32 {
  if (abs(eta - 1.0) < 1e-5) { return 0.0; }
  let c = clamp(cosI, 0.0, 1.0);
  let t2 = 1.0 - eta * eta * (1.0 - c * c);
  if (t2 <= 0.0) { return 1.0; }
  let t = sqrt(t2);
  let rs = (eta * c - t) / (eta * c + t);
  let rp = (c - eta * t) / (c + eta * t);
  let f = 0.5 * (rs * rs + rp * rp);
  // Sum incoherent internal reflections of a thin parallel sheet.
  return select(f, 2.0 * f / (1.0 + f), thin);
}

struct GlassScatter {
  reflected: vec3<f32>,
  transmitted: vec3<f32>,
  F: f32,
  reflectG: f32,
  transmitG: f32,
};

fn scatterGlass(d: vec3<f32>, n: vec3<f32>, face: vec3<f32>, eta: f32,
                r: f32, thin: bool, u: vec2<f32>) -> GlassScatter {
  let rough = r > 0.045;
  let alpha = max(0.0016, r * r);
  var facet = n;
  if (rough) {
    let basis = buildTBN(n);
    facet = normalize(basis * sampleGGXVNDF(transpose(basis) * (-d), alpha, u));
  }
  var reflected = reflect(d, facet);
  var transmitted = refract(d, facet, eta);
  // Keep both rays on their proper side of the geometry under steep mapped normals.
  if (dot(d, facet) >= 0.0 || dot(reflected, face) <= 0.0 ||
      (!thin && dot(transmitted, face) > 0.0)) {
    facet = face;
    reflected = reflect(d, facet);
    transmitted = refract(d, facet, eta);
  }
  if (thin) {
    // A polished pane has parallel entry/exit directions. Frosted sheets
    // scatter around that direction using the flipped reflection lobe.
    transmitted = select(d, reflect(reflected, n), rough);
    if (dot(transmitted, face) >= 0.0) { transmitted = d; }
  }
  var f = interfaceFresnel(-dot(d, facet), eta, thin);
  if (dot(transmitted, transmitted) < 1e-8) { f = 1.0; }
  var gr = 1.0;
  var gt = 1.0;
  if (rough) {
    let nv = max(-dot(d, n), 0.0001);
    gr = smithG2OverG1(nv, max(dot(reflected, n), 0.0001), alpha);
    gt = smithG2OverG1(nv, max(-dot(transmitted, n), 0.0001), alpha);
  }
  return GlassScatter(reflected, transmitted, f, gr, gt);
}

// The first camera intersection uses one bounce. Each selected branch
// inherits the remaining count at its originating interface. Do not restart
// the budget when light returns through the front of a lens.
fn glassBudget() -> u32 {
  let depth = clamp((params.counts2.z >> 8u) & 31u, 4u, 21u);
  return min(depth - 1u, select(12u, 20u, (params.counts2.z & 16u) != 0u));
}

struct GlassPath {
  segment:vec3f,
  remaining: u32,
  surface: HitInfo,
  dir: vec3<f32>,
  weight: vec3<f32>,
};

struct InternalReflection {
  origin: vec3<f32>,
  dir: vec3<f32>,
  media: GlassMedia,
  weight: vec3<f32>,
  total: f32,
  remaining: u32,
};

// Fixed quadrature on the visible GGX disk. A horizontal or vertical
// three-tap kernel cancels the opposing slopes. Exchange axes and rotate
// the rear pattern to avoid repeating the entry facet at every exit.
fn glassSite(px:vec2u, roughness:f32, rear:bool, layer:u32)->vec2f {
  let p = vec2f(select(px, px.yx, rear));
  let phase = select(0., .125 + .25 * f32(layer), rear);
  let radius2 = .43 * smoothstep(.12, .38, roughness);
  return vec2f(radius2, fract(dot(p, vec2f(.25, .5)) + phase));
}

// Only the trace pair selected for a BVH without any dielectric triangles
// overrides this. Glass, sun transmittance and additional emitters stay general.
override opaqueBounceOnly: bool = false;

// A primary camera path can split at the rear of a lens. Secondary
// paths instead keep the front hit for reprojection and the GI reservoir.
struct LayerSampling {
  secondary: bool,
  firstOnly: bool,
  splitReflection: bool,
  optical: bool,
  roughBeam: bool,
  sheetSite: i32,
  detectSheet: bool,
};

fn roughSheet(h: HitInfo) -> bool {
  return h.hit && h.thinWall && h.ior > 1.0001 && h.roughness > .045;
}

// No recursion. A primary ray follows transmission deterministically and
// reservoirs one internal reflection. Secondary rays sample one Fresnel
// branch per interface. Only paths still inside glass spend the extra steps.
fn walkGlassLayers(origin: vec3f, near: f32, incident: vec3f, start: GlassMedia,
                   cone: f32, px: vec2u, frame: u32, salt: u32, remaining: u32,
                   sampling: LayerSampling, first: ptr<function, HitInfo>,
                   branch: ptr<function, InternalReflection>) -> GlassPath {
  var ray = incident;
  var media = start;
  var weight = vec3<f32>(1.0);
  var h: HitInfo;
  var sheetSite = sampling.sheetSite;
  let primary = sampling.splitReflection;
  let optical = sampling.optical;
  let roughBeam = sampling.roughBeam;
  // Only entering a dielectric spends the shorter secondary path budget.
  // A first opaque hit may still reflect off a second metallic surface.
  let budget = min(remaining, select(7u, 17u, cone < 0.27 && (params.counts2.z & 16u) != 0u));
  let limit = select(remaining, budget, sampling.secondary);
  var segment = origin;
  var i = 0u;
  // A buried boundary changes membership only. Bound the extra queries
  // separately so it does not consume a real refraction bounce.
  for (var step = 0u; step < limit + 4u && i < limit; step++) {
    // Trace the first segment through the same BVH loop as the rest of
    // the path. Preserve its unshaded hit for reprojection and GI weights.
    h = traceClosestHit(segment, ray, select(0.00005, near, step == 0u), 120.0);
    if (step == 0u) {
      *first = h;
      if (sampling.firstOnly) { return GlassPath(segment, remaining - 1u, h, ray, weight); }
      if (sampling.detectSheet && roughSheet(h)) { sheetSite = 0; }
    }
    let left = select(limit, remaining, sampling.secondary && step == 0u);
    if (!h.hit) { return GlassPath(segment, left - i - 1u, h, ray, weight); }
    weight *= exp(-media.inner.xyz * h.t);
    if (max(weight.r, max(weight.g, weight.b)) < 0.0005) { break; }
    h = resolveHitSurface(h, ray, cone);
    if (opaqueBounceOnly || h.transmission <= 0.05) {
      return GlassPath(segment, left - i - 1u, h, ray, weight);
    }
    let next = crossInterface(media, h);
    var newOrigin = h.pos + ray * 0.0001;
    if (buriedExit(media, h)) {
      media = next;
    } else {
      let eta = media.inner.w / select(next.inner.w, max(h.ior, 1.0), h.thinWall);
      let paired=sheetSite>=0 && h.thinWall && h.ior>1.0001;
      let u=vec2f(.5,fract(f32(sheetSite)/3.+.25+f32(i)*.381966));
      let cls=select(h.roughness,0.,paired && sheetSite==3);
      let site = select(pixelR2Sample(px, frame, salt + i * 2u), glassSite(px, cone, true, i), roughBeam);
      let facet = scatterGlass(ray, h.normal, h.geomNormal, eta, cls,h.thinWall && !paired,
                               select(site,u,paired));
      let roll = randIndep(px, frame, salt + i * 2u + 1u);
      let tir = facet.F >= 1.0;
      var side = 1.0;
      if (tir || (!primary && !optical && roll < facet.F)) {
        ray = facet.reflected;
        weight *= facet.reflectG;
      } else {
        // A polished lens keeps the first rear-surface reflection. For the
        // rest of its interfaces, follow transmission with Fresnel weighting
        // instead of randomly switching which softbox reflection is visible.
        // A totally reflecting side cannot spawn a transmitted branch.
        // Save the first partial rear reflection even after such sides.
        if (primary && (!optical || (*branch).total==0.)) {
          let w = weight * (facet.F * facet.reflectG);
          let importance = dot(w, vec3<f32>(0.2126, 0.7152, 0.0722));
          (*branch).total += importance;
          if (roll * (*branch).total < importance) {
            (*branch).remaining = limit - i - 1u;
            (*branch).origin = h.pos + h.geomNormal * 0.0002;
            (*branch).dir = facet.reflected;
            (*branch).media = media;
            (*branch).weight = w / max(importance, 1e-8);
          }
        }
        if (primary || optical) { weight *= 1.0 - facet.F; }
        weight *= glassTint(sampleHitAlbedo(h), h.thinWall) * (facet.transmitG * h.transmission);
        media = next;
        ray = facet.transmitted;
        side = -1.0;
      }
      // A final hit query is only useful if there is budget left to shade it.
      i++;
      if (i == limit) { break; }
      newOrigin = h.pos + h.geomNormal * (side * 0.0002);
    }
    segment=newOrigin;
  }
  // Absorbed and genuinely trapped paths contribute no residual radiance.
  // Front-surface and internal reflections are accounted for separately.
  h.hit = false;
  return GlassPath(segment, 0u, h, ray, vec3<f32>(0.0));
}

fn followSpecular(origin: vec3f, near: f32, incident: vec3f, cone: f32,
                  px: vec2u, frame: u32, salt: u32, remaining: u32,
                  follow: bool, first: ptr<function, HitInfo>) -> GlassPath {
  var unused: InternalReflection;
  var sampling: LayerSampling;
  sampling.secondary = true;
  sampling.firstOnly = !follow;
  sampling.sheetSite = -1;
  return walkGlassLayers(origin, near, incident, airMedia(), cone, px, frame, salt, remaining,
                         sampling, first, &unused);
}
