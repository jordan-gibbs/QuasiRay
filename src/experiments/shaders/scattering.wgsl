// matExtra.a = 2 * profile + thickness. Only read when matExtra.r < -0.05.
// Lengths are in scene units. RGB is the relative diffusion radius, w is
// the nominal radius. Thin fabric/foliage has no closed volume to exit.
fn scatterId(packed: f32) -> u32 { return u32(max(packed, 0.0) * 0.5); }
fn scatterDepth(packed: f32) -> f32 { return clamp(packed - 2.0 * f32(scatterId(packed)), 0.02, 1.0); }
fn thinScatter(id: u32) -> bool { return id == 3u || id == 5u; }
fn scatterRadius(id: u32) -> vec4<f32> {
  switch id {
    case 1u: { return vec4<f32>(1.0, 0.30, 0.14, 0.014); } // skin
    case 2u: { return vec4<f32>(1.0, 0.75, 0.39, 0.010); } // fruit
    case 3u: { return vec4<f32>(0.55, 1.0, 0.26, 0.005); } // leaves
    case 4u: { return vec4<f32>(1.0, 0.86, 0.68, 0.021); } // marble
    case 5u: { return vec4<f32>(1.0, 0.96, 0.92, 0.004); } // fabric
    case 6u: { return vec4<f32>(1.0, 0.67, 0.44, 0.006); } // bread
    case 7u: { return vec4<f32>(1.0, 0.80, 0.52, 0.017); } // wax
    default: { return vec4<f32>(1.0, 0.86, 0.75, 0.010); }
  }
}
