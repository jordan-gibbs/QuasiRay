// Optional finite emitter for the isotropic punctual path. diskSlope is
// tan(angular radius) = radius/distance, or the directional disk slope.
// Keep the caller's original flux, visibility, N.L and multiscatter gain.
// The disk broadens one GGX lobe. It does not add a second reflection.
fn evalFiniteGGX(n: vec3f, v: vec3f, l: vec3f, f0: vec3f, roughness: f32, diskSlope: f32) -> vec3f {
  if (diskSlope <= 0.0) { return evalDirectGGX(n, v, l, f0, roughness); }
  let nl = dot(n, l);
  if (nl <= 0.0) { return vec3f(0.0); }
  let nv = clamp(dot(n, v), 1e-4, 1.0);
  let nv2 = nv * nv;
  let alpha = max(roughness * roughness, 0.0025);
  let a2 = alpha * alpha;
  // Even the narrower angular axis barely changes in this limit.
  if (diskSlope * diskSlope < 0.08 * a2 * nv2) {
    return evalDirectGGX(n, v, l, f0, roughness);
  }
  let h = (v + l) * inverseSqrt(max(dot(v + l, v + l), 1e-12));
  let vh = clamp(dot(v, h), 0.0, 1.0);
  var d = ggxDStable(n, h, alpha);

  // A local tangent model is for small sources. Bound its near-field
  // extrapolation to a 14 degree half angle. p = sin(halfAngle / 2)^2
  // in a form that stays precise for a small solar disk.
  let slope = min(diskSlope, 0.25);
  let secant = sqrt(1.0 + slope * slope);
  let p = 0.5 * slope * slope / (secant * (secant + 1.0));
  let a = a2 * nv2 + p;
  let b = a2 + p;
  let invArea = inverseSqrt(a * b);
  let diskShare = p * invArea;
  let narrowShare = p / a;
  if (narrowShare > 0.02) {
    // Angular GGX is elliptical away from normal incidence. Its two
    // principal widths in half-chord coordinates are alpha*nv and alpha.
    // Evaluate the normalized elliptical radius without constructing a
    // tangent basis, including at normal incidence.
    let nhCross = cross(n, h);
    let s2 = dot(nhCross, nhCross);
    let tangent = dot(cross(n, v), nhCross);
    let u = (1.0 - a2) * (nv2 * s2 * b + p * tangent * tangent) * invArea * invArea;

    // Centered disk integral gives peak nv/(pi*sqrt(a*b)). Match the
    // original anisotropic angular tails outside the center by varying
    // the remaining kernel width at fixed peak. No random light samples.
    let ratio = u * a2 / max((1.0 - a2) * s2, 1e-12);
    let tail = clamp(ratio * ratio / (invArea * a2 * nv), 0.0, 1.0);
    let q = min(0.999999, mix(diskShare, 1.0 - tail, u / (0.25 + u)));
    let s = 1.0 - q;
    let z = u + 1.0 - 2.0 * q;
    let root = sqrt(z * z + 4.0 * q * s);
    // Disk average of the normalized circular GGX kernel. Rationalize
    // the difference when z is positive to preserve weak reflection tails.
    var shape: f32;
    if (z >= 0.0) { shape = 2.0 * s / (root * (root + z)); }
    else { shape = (1.0 - z / root) / (2.0 * q); }
    let finiteD = INV_PI * nv * invArea * shape;
    // For lobes wider than the disk, restore the point-light far field.
    // The emitter's angular extent matters mostly near the peak.
    let wing = min(1.0, (1.0 + u * diskShare) / (1.0 + u * u * max(0.0, 1.0 - 2.0 * diskShare)));
    d = mix(d, finiteD, wing * smoothstep(0.02, 0.10, narrowShare));
  }
  let ggxV = nl * sqrt(nv2 * (1.0 - a2) + a2);
  let ggxL = nv * sqrt(nl * nl * (1.0 - a2) + a2);
  return fresnelSchlick(vh, f0) * (d * 0.5 / max(ggxV + ggxL, 1e-5));
}

// Fraction of a GGX reflection captured by an apparent disk. A circular
// cap projected stereographically around R has a circular boundary. Integrate
// a normalized slope distribution over that circle, including the case where
// the antipode lies inside it. The squared width at oblique angles is the
// reflected slope covariance projected along the local cap boundary normal.
fn capArea(n:vec3f,v:vec3f,l:vec3f,r:f32,slope:f32)->f32{
  let nv=clamp(dot(n,v),.0001,1.);
  let d=2.*nv*n-v;
  let mu=clamp(dot(d,l),-1.,1.);
  let cosRadius=inverseSqrt(1.+slope*slope);
  let sin2=slope*slope*cosRadius*cosRadius;
  let x=dot(n,l)-nv*mu;
  let radial=clamp(nv*nv+x*x/max(1.e-6,1.-mu*mu),0.,1.);
  let alpha=max(.0025,r*r);
  let a2=alpha*alpha*mix(nv,radial,smoothstep(0.,.5*sin2,1.-mu*mu));
  let z=(cosRadius-mu)+a2*(cosRadius+mu);
  let q=4.*a2*sin2;
  let root=sqrt(max(1.e-14,z*z+q));
  if(z>0.){return .5*q/(root*(root+z));}
  return .5*(1.-z/root);
}
// Unit radiant intensity. Keep the existing narrow-source solution and
// interpolate only when the emitter subtends a significant solid angle.
fn capLobe(n:vec3f,v:vec3f,l:vec3f,r:f32,f:vec3f,radius:f32,slope:f32,base:vec3f)->vec3f{
  let blend=smoothstep(.145,.25,slope)*(1.-smoothstep(.27,.49,r));
  if(blend<=0. || radius<=0.){return base;}
  let nv=clamp(dot(n,v),0.,1.);
  let incoming=capArea(n,v,l,r,slope)*INV_PI/max(1.e-9,radius*radius);
  let response=fresnelSchlick(nv,f)*incoming;
  return mix(base,response,blend);
}
