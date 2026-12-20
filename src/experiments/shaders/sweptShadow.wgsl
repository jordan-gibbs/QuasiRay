// A sphere enclosing the swept prop, expanded by the apparent emitter
// radius, bounds every shadow ray from this point. A near emitter or
// grazing cone intentionally falls back to the live test.
fn mayCrossShadow(toProp: vec3f, radius: f32, p: vec3f, light: Light, rect: RectFrame) -> bool {
  let sun = light.posType.w > 0.5;
  let axis = select(light.posType.xyz-p,light.posType.xyz,sun);
  let dist = max(length(axis),0.0001);
  let dir = axis / dist;
  var emitter = light.colorInt.w;
  if (light.posType.w < -0.5) {
    emitter += sqrt(dot(rect.u.xyz,rect.u.xyz) + dot(rect.v.xyz,rect.v.xyz));
  }
  if (dist <= emitter) { return true; }
  let t = clamp(dot(toProp,dir),0.0,select(dist,140.0,sun));
  let fraction = min((t+radius)/(dist-emitter),select(140.0,1.0,sun));
  return length(toProp-dir*t) < radius + emitter*fraction + 0.03;
}
