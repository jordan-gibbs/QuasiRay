@group(0) @binding(10) var surfaceFinish:texture_2d<f32>;
// Pass 4. A-trous filtering for shadow visibility, GI, glossy surfaces and glass.
//   - Direct Shadow Transmittance (vis in [0..1], NO N.L bumps baked in!):
//       Filtered on Pass 0 & 1 with gentler normal power (16) + strict dirPlaneSigma (0.72 * planeSigma)
//       -> silky soft shadow penumbras across normal-mapped stone/metal with ZERO leak across geometric creases!
//   - ReSTIR Indirect GI: Filtered smoothly across Passes 0, 1, 2 -> silky Cycles-grade diffuse color bleed!
//   - Fresnel-Demodulated Specular & Glass:
//       * Known glass only gathers similar colors from its own surface.
//       * Mirrors and unidentified sharp interfaces bypass the glass filter.
//       * Curved brushed metals (gold/satin): curvature-adaptive normal weight (specNormPower) so curved
//         spheres denoise silky-smooth instead of speckling or smearing!

struct AtrousParams {
  dims:   vec4<u32>, // x = traceW, y = traceH, z = fullW, w = fullH
  cfg:    vec4<u32>, // x = stepSize, y = scaleDiv, z = passIdx, w = eligible finite shadow channels
  tuning: vec4<f32>, // x = phiIndirect, y = planeSigma, z = filter glossy reflections, w = phiDirect
  areas: array<vec4f,3>, // center and shorter half-width, zero for other channels
};

@group(0) @binding(0) var<uniform> params: AtrousParams;
@group(0) @binding(1) var worldPosTex: texture_2d<f32>;  // rgba32float exact FP32!
@group(0) @binding(2) var worldNormTex: texture_2d<f32>;
@group(0) @binding(3) var dirInTex: texture_2d<f32>;     // rgb = pure RGB shadow transmittance vis [0..1], a = dirVar
@group(0) @binding(4) var indInTex: texture_2d<f32>;     // rgb = indirectDiff, a = indVar
@group(0) @binding(5) var specInTex: texture_2d<f32>;    // rgb = demod specRad, a = hitDist
@group(0) @binding(6) var dirOutTex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var indOutTex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var specOutTex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(9) var geomNormTex: texture_2d<f32>; // V20 precomputed in Pass 0 -> eliminates 135 rgba32float reads/px!

// The same world-space source shrinks with distance. Do not widen a
// tiny projected light, or borrow farther than its shorter half-width.
fn areaSupport(light:vec4f, pos:vec3f, reach:f32)->f32 {
  if(light.w<=0.){return 0.;}
  let offset=light.xyz-pos;
  let slope2=light.w*light.w/max(dot(offset,offset),1.e-10);
  return smoothstep(.0004,.0036,slope2)*(1.-smoothstep(.5,1.,reach/light.w));
}

fn luma(c: vec3<f32>) -> f32 {
  return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// Approximate the local tangent to the projected emitter boundary. Only
// interpolate on the same receiver and require support in both directions.
fn contourTap(sampleAt:vec2f,channel:u32,point:vec3f,plane:vec4f,tol:f32) -> f32 {
  let q=vec2i(floor(sampleAt));
  let f=fract(sampleAt);
  var sum=0.0;
  for(var i=0;i<4;i++){
    let off=vec2i(i&1,i>>1);
    let uv=q+off;
    let fc=uv*i32(params.cfg.y);
    let p=textureLoad(worldPosTex,fc,0);
    let g=textureLoad(geomNormTex,fc,0);
    if(p.w<0.5 || g.w!=plane.w || dot(g.xyz,plane.xyz)<0.97 ||
       abs(dot(p.xyz-point,plane.xyz))>tol){return -1.0;}
    let weights=select(1.0-f,f,off!=vec2i(0));
    sum+=weights.x*weights.y*textureLoad(dirInTex,uv,0)[channel];
  }
  return sum;
}
fn alongContour(c:vec2i,channel:u32,v:f32,point:vec3f,plane:vec4f,tol:f32) -> f32 {
  if(v<0.008||v>0.992||any(c<vec2i(3))||any(c+3>=vec2i(params.dims.xy))){return v;}
  let dx=vec2i(2,0);
  let dy=vec2i(0,2);
  let slope=vec2f(textureLoad(dirInTex,c+dx,0)[channel]-textureLoad(dirInTex,c-dx,0)[channel],
                  textureLoad(dirInTex,c+dy,0)[channel]-textureLoad(dirInTex,c-dy,0)[channel]);
  let magnitude=length(slope);
  if(magnitude>0.63 || magnitude<0.004){return v;}
  let tangent=vec2f(-slope.y,slope.x)*(2.0/max(magnitude,0.025));
  let a=contourTap(vec2f(c)-tangent,channel,point,plane,tol);
  let b=contourTap(vec2f(c)+tangent,channel,point,plane,tol);
  if(min(a,b)<0.0){return v;}
  // Crossings and extremely tight turns need the unfiltered center.
  let agreement=1.0-smoothstep(0.08,0.23,max(abs(v-a),abs(v-b)));
  return mix(v,0.5*(a+b),0.5*agreement*(1.0-smoothstep(0.37,0.63,magnitude)));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let tx = gid.x;
  let ty = gid.y;
  let traceW = params.dims.x;
  let traceH = params.dims.y;
  if (tx >= traceW || ty >= traceH) { return; }

  let tCoord = vec2<i32>(i32(tx), i32(ty));
  let scaleDiv = i32(params.cfg.y);
  let fullW = i32(params.dims.z);
  let fullH = i32(params.dims.w);
  let fcCenter = vec2<i32>(min(tCoord.x * scaleDiv, fullW - 1), min(tCoord.y * scaleDiv, fullH - 1));

  let passIdx = params.cfg.z;
  let wpC = textureLoad(worldPosTex, fcCenter, 0);
  let wnC = textureLoad(worldNormTex, fcCenter, 0);
  let indC = textureLoad(indInTex, tCoord, 0);
  let dirC = textureLoad(dirInTex, tCoord, 0);
  let specC = textureLoad(specInTex, tCoord, 0);

  if (wpC.w < 0.5 || dot(wnC.xyz, wnC.xyz) < 0.05) {
    textureStore(indOutTex, tCoord, indC);
    textureStore(specOutTex, tCoord, specC);
    textureStore(dirOutTex, tCoord, dirC);
    return;
  }

  let posC = wpC.xyz;
  let normC = normalize(wnC.xyz);
  let surfaceC = textureLoad(geomNormTex, fcCenter, 0);
  let geomNormC = surfaceC.xyz;
  let filterGlass = surfaceC.w < 0.0 && surfaceC.w > -1.0 && abs(specC.a) <= 0.001;
  let roughness = clamp(wnC.w, 0.04, 1.0);
  // Static glass has a negative history key. Rigid objects store an
  // instance ID here instead. The material key travels with the radiance.
  let roughGlass = specC.a > 0. && specC.a <= .001;
  let rawHitDistC = specC.a;
  let hitDistC = max(rawHitDistC, 0.05);
  let indLumC = luma(indC.rgb);
  let specLumC = luma(specC.rgb);

  let stepSize = i32(params.cfg.x);
  // V43: Scale-adaptive A-Trous planeSigma from local pixel footprint (preserves 1mm macro creases without blurring!)
  let basePlaneSigma = max(params.tuning.y, 0.015);
  let fcR = vec2<i32>(min(fcCenter.x + 1, fullW - 1), fcCenter.y);
  let fcD = vec2<i32>(fcCenter.x, min(fcCenter.y + 1, fullH - 1));
  let wpR = textureLoad(worldPosTex, fcR, 0);
  let wpD = textureLoad(worldPosTex, fcD, 0);
  let pxStepR = select(1e6, length(wpR.xyz - posC), wpR.w > 0.5);
  let pxStepD = select(1e6, length(wpD.xyz - posC), wpD.w > 0.5);
  let localPxStep = min(pxStepR, pxStepD);
  let planeSigma = select(basePlaneSigma, clamp(localPxStep * 8.0, 0.0006, basePlaneSigma), localPxStep < 1e5);
  // Do not let the widest wavelet pass reconnect adjacent parallel matte
  // surfaces that the temporal and reservoir passes separated. Retain the
  // original curvature tolerance for nonparallel taps.
  let matteSurface = smoothstep(0.68, 0.82, roughness);
  let parallelLimit = mix(basePlaneSigma * 8.0, 0.010, matteSurface);
  let dirPlaneSigma = planeSigma * 0.72;

  // Direct shadow transmittance (vis) runs on Passes 0 & 1 everywhere, plus Pass 2 (step=4) inside soft penumbras (dirC.a > 0.008)!
  let filterDirect = (passIdx < 2u) || (dirC.a > 0.008);
  var area=vec3f(0.);
  if(qr_areaGuide && surfaceC.w>=0. && !filterGlass){
    let reach=localPxStep*f32(stepSize*scaleDiv);
    area=vec3f(areaSupport(params.areas[0],posC,reach),
               areaSupport(params.areas[1],posC,reach),
               areaSupport(params.areas[2],posC,reach));
  }
  let finiteArea=any(area>vec3f(0.));
  var sharedChannels=vec3f(1./3.);
  if(qr_areaGuide){
    let radius=vec3f(params.areas[0].w,params.areas[1].w,params.areas[2].w);
    let sharedMask=select(vec3f(0.),vec3f(1.),radius<=vec3f(0.));
    sharedChannels=sharedMask/max(1.,dot(sharedMask,vec3f(1.)));
  }
  var specPassAllowed = false;
  if (passIdx == 0u) {
    specPassAllowed = true;
  } else if (passIdx == 1u) {
    specPassAllowed = roughness > 0.34;
  } else {
    specPassAllowed = roughness > 0.38;
  }
  // V19 Fix: NEVER cut off specular denoising at roughness >= 0.68 (patinated rough metals need full wavelet denoising up to r=1.0!)
  // Use the same wavelet support during motion and at rest. A rough
  // reflection can alternate between a nearby object and the environment.
  // Keep filtering both dark and bright samples across that transition.
  let support = min(params.tuning.z,1.) * smoothstep(0.12, 0.18, roughness)
              * (0.73 + 0.27 * smoothstep(0.08, 1.5, rawHitDistC));
  var passScale = select(support, 1.0, specPassAllowed);
  // The angular spread of the reflected lobe bounds spatial support.
  // A nearby object can still be sharp on satin. Its distant surroundings
  // benefit from the full wavelet footprint.
  if(qr_radiusFilter && passIdx>0u && roughness<.3 && support>0.0 && localPxStep<1e5){
    let sigma=hitDistC*roughness*roughness/max(.00001,localPxStep*f32(scaleDiv));
    passScale*=mix(.05,1.,smoothstep(.25,1.1,sigma/f32(stepSize)));
  }
  specPassAllowed = specPassAllowed || support > 0.0;

    let lowMetal=textureLoad(surfaceFinish,fcCenter,0).w<=.12;
    let canDenoise=qr_radiusFilter && !filterGlass && surfaceC.w>=0. && scaleDiv>1 && support>0.;
    let reliable=select(0.,smoothstep(.13,.18,roughness)*(1.-smoothstep(.29,.47,roughness)),canDenoise);
    // Filter at constant density for broad, resolved lobes. Avoid turning
    // object proximity into noise in the fully resolved region.
    let glossy=reliable*select(0.,1.,lowMetal);
    let width=select(select(1.000,1.000,passIdx==1u),1.355,passIdx==2u);
    let strength=glossy*mix(.3,1.,smoothstep(.05,.72,passScale));
    let kernel=mix(1.,width,strength);
    if(canDenoise && lowMetal && passIdx>0u){
       passScale=max(passScale,0.064*glossy);
    }

    // A narrow lobe on a curved surface traces a different part of the
    // scene in adjacent cells. Reuse the tap along the isophote instead.
    let meridianStrength=select(0.,1.-smoothstep(.20,.24,roughness),lowMetal && !filterGlass && scaleDiv>1 && surfaceC.w>=0.);
    let meridianInv=meridianStrength/(.001+4.*roughness*roughness*roughness*roughness);
    let filterSpec = rawHitDistC > 0.001 && roughness > 0.10 && (specLumC > 1e-4 || support > 0.0) && specPassAllowed;

  // Smooth glossy metals preserve crisp bumped normals; rough metals blend toward geometric normals so 4K mane/pit bumps don't reject all 8 taps!
  let roughSpecGeomMix = smoothstep(0.28, 0.54, roughness);
  var specNormPower = 18.0;
  var phiSpec = 0.42 + specLumC * 0.24;
  if (roughness <= 0.26) {
    specNormPower = mix(96.0, 48.0, smoothstep(0.10, 0.26, roughness));
    phiSpec = 0.34 + specLumC * 0.22;
  } else if (roughness <= 0.45) {
    specNormPower = mix(48.0, 22.0, smoothstep(0.26, 0.45, roughness));
    phiSpec = 0.52 + specLumC * 0.28;
  } else {
    specNormPower = mix(22.0, 8.0, smoothstep(0.45, 0.78, roughness));
    let lobeScale = smoothstep(0.08, 0.45, roughness) * clamp(hitDistC * 0.8, 0.45, 2.2);
    phiSpec = mix(0.65, 2.2, lobeScale) + specLumC * 0.35;
  }
  phiSpec = mix(phiSpec, 18.0, support);
  // Tighten the widest pass on curved surfaces to preserve small highlights.
  specNormPower = mix(specNormPower, select(32.0, 72.0, passIdx == 2u), support);
  if(params.tuning.z>1.5 && roughness>.055 && roughness<.5 &&
     textureLoad(surfaceFinish,fcCenter,0).w>.35){
    let alpha=roughness*roughness;
    let focus=smoothstep(.055,.15,roughness)*(1.-smoothstep(.42,.5,roughness));
    specNormPower+=focus*min(840.,2.6/(alpha*alpha));
  }
  let specPlaneSigma = planeSigma * mix(0.85, 2.0, smoothstep(0.10, 0.52, roughness));

  // V15/V29 Geometry-Compatible Pass-0 Variance Pre-Filter (prevents bright sunlit silhouettes bleeding variance into dark surfaces!)
  var indVarEff = max(indC.a, 0.0);
  if (passIdx == 0u) {
    var indVarC = indC.a * 0.25;
    var varW = 0.25;
    let maxTC = vec2<i32>(i32(traceW) - 1, i32(traceH) - 1);
    for (var dy = -1; dy <= 1; dy = dy + 1) {
      for (var dx = -1; dx <= 1; dx = dx + 1) {
        if (dx == 0 && dy == 0) { continue; }
        let nc = clamp(tCoord + vec2<i32>(dx, dy), vec2<i32>(0), maxTC);
        let nfc = vec2<i32>(min(nc.x * scaleDiv, fullW - 1), min(nc.y * scaleDiv, fullH - 1));
        let nWP = textureLoad(worldPosTex, nfc, 0);
        if (nWP.w < 0.5) { continue; }
        let nGN = textureLoad(geomNormTex, nfc, 0).xyz;
        let nd = dot(geomNormC, nGN);
        let maxPlane = select(planeSigma * 1.65, min(planeSigma * 1.65, parallelLimit), nd > 0.98);
        if (nd < 0.72 || abs(dot(nWP.xyz - posC, geomNormC)) > maxPlane) { continue; }
        let kw = select(0.0625, 0.125, dx == 0 || dy == 0);
        indVarC = indVarC + textureLoad(indInTex, nc, 0).a * kw;
        varW = varW + kw;
      }
    }
    indVarEff = max(indVarC / varW, 0.0);
  }
  let stdInd = sqrt(indVarEff);
  let stdDir = sqrt(max(dirC.a, 0.0));

  // V27/V52.3 Weber-Fechner Perceptual Wavelet Edge-Stopping:
  // Pre-albedo indirect irradiance has zero texture detail -> generous relative luminance floor (0.16) melts
  // shadowed indoor plaster blotches into glass-smooth bounce light while strict wGeom keeps 90-deg corners razor-sharp!
  // A signed diagnostic estimate may be negative. Use its magnitude only
  // for the filter width, retaining the sign in the signal and differences.
  let widthLum = select(indLumC, abs(indLumC), qr_cosineTrial);
  let consent=qr_cosineTrial && scaleDiv>1 && passIdx<1u && surfaceC.w>=0. && !filterGlass;
   let invPhiInd = select(1.,.28,consent) / (max(params.tuning.x, 0.4) * stdInd + 0.022 + widthLum * 0.16);
  let invPhiDir = 1.0 / (max(params.tuning.w, 0.4) * stdDir + 0.018);
  let invPhiSpec = select(1.,.48,consent && roughness>.35) / max(phiSpec, 1e-4);
  let stepScale = 1.0 + f32(stepSize) * 0.2;
  let invPlaneSigma = 1.0 / (planeSigma * stepScale);
  let invDirPlaneSigma = 1.0 / (dirPlaneSigma * stepScale);
  let invSpecPlaneSigma = 1.0 / (specPlaneSigma * stepScale);
  // Geometric-normal diffuse GI stopping: 100% silky across flat bumpy plaster walls AND razor-sharp at 90-deg wall corners & furniture edges!
  let indNormPower = mix(36.0, 12.0, smoothstep(0.30, 0.85, roughness));

  var dirSum = dirC.rgb;
  var dirVarSum = dirC.a;
  var dirWSum3 = vec3<f32>(1.0);
  var dirVarWSum = 1.0;

  let finalWave=passIdx==2u && scaleDiv>1 && !filterGlass && surfaceC.w>=0.0;
  var levels=vec4f(0.);
  var heights=vec4f(0.);
  var direction=vec2f(0.);
  var indSum = indC.rgb;
  var indVarSum = indC.a;
  var indWSum = 1.0;
  // Linear fit of diffuse irradiance in trace coordinates. A normalized
  // blur moves its center away from a wall when taps on one side are
  // rejected. Estimate the intercept at the actual center of the kernel.
  var first=vec2f(0.0);
  var second=vec3f(0.0);
  var gx=vec3f(0.0);
  var gy=vec3f(0.0);

  var specSum = specC.rgb;
  var specWSum = 1.0;
    // Distance at which the GGX half-width subtends one trace cell.
    let unit=clamp(localPxStep*f32(scaleDiv)/max(.001,roughness*roughness),.0001,10.);
    let bias=unit*0.35;
    var nearby=1./(bias+max(rawHitDistC,.001));
    var depthMass=1.;

  for (var dy = -1; dy <= 1; dy = dy + 1) {
    for (var dx = -1; dx <= 1; dx = dx + 1) {
      if (dx == 0 && dy == 0) { continue; }
      let sx = tCoord.x + dx * stepSize;
      let sy = tCoord.y + dy * stepSize;
      if (sx < 0 || sx >= i32(traceW) || sy < 0 || sy >= i32(traceH)) { continue; }

      let tapCoord = vec2<i32>(sx, sy);
      let fcTap = vec2<i32>(min(sx * scaleDiv, fullW - 1), min(sy * scaleDiv, fullH - 1));
      let wpT = textureLoad(worldPosTex, fcTap, 0);
      if (wpT.w < 0.5) { continue; }
      let surfaceT = textureLoad(geomNormTex, fcTap, 0);
      let geomNormT = surfaceT.xyz;
      if (dot(geomNormT, geomNormT) < 0.05) { continue; }

      let posT = wpT.xyz;
      let k = select(0.25, 0.5, dx == 0 || dy == 0);
      let rawGNdot = max(0.0, dot(geomNormC, geomNormT));
      // V27 Bandwidth Win: Skip full-res worldNormTex fetch on coplanar flat walls/floors/tables when !filterSpec!
      var wnT = vec4<f32>(0.0);
      var normT = geomNormT;
      var gNdot = rawGNdot;
      if (filterSpec || roughGlass || rawGNdot < 0.90) {
        wnT = textureLoad(worldNormTex, fcTap, 0);
        if (dot(wnT.xyz, wnT.xyz) < 0.05) { continue; }
        normT = normalize(wnT.xyz);
        let smoothNdot = max(0.0, dot(normC, normT));
        gNdot = max(rawGNdot, smoothstep(0.88, 0.98, smoothNdot) * 0.96);
      }
      let delta = posT - posC;
      // Geometric plane distance: flat bumpy plaster walls have planeDist == 0.000 instead of ~0.02m!
      let planeDist = abs(dot(delta, geomNormC));
      if(finalWave){
        let r2=max(1.e-8,dot(delta,delta));
        let wi=delta*inverseSqrt(r2);
        let h=dot(wi,geomNormC);
        let front=max(0.,-dot(wi,geomNormT));
        let reach=max(.0001,.7*localPxStep*f32(scaleDiv*stepSize));
        let close=reach*inverseSqrt(reach*reach+r2);
        heights+=k*vec4f(max(0.,h)*front,max(0.,h)*close,min(0.,h)*close,1.-saturate(rawGNdot));
        direction+=k*max(0.,h)*vec2f(f32(dx),f32(dy));
      }
      if (rawGNdot > 0.98 && planeDist > parallelLimit) { continue; }

      let wNorm = select(0.0, pow(max(gNdot, 1e-5), indNormPower), gNdot > 1e-4);
      let wPlane = exp(-planeDist * invPlaneSigma);
      var wGeom = k * wNorm * wPlane;
      var roundWeight=0.0;
      if(qr_curved && scaleDiv>1 && passIdx<2u && surfaceC.w==surfaceT.w &&
         surfaceC.w>=0.0 && rawGNdot>0.48 && rawGNdot<0.998){
        // Paired tangent planes bound a continuous convex surface. The
        // chord is nearly perpendicular to the average normal. Concave
        // contacts, gaps, and sharp edges cannot contribute.
        let lengthSq=max(1e-9,dot(delta,delta));
        let signC=-dot(geomNormC,delta);
        let signT=dot(geomNormT,delta);
        let flatError=abs(signC-signT)*inverseSqrt(lengthSq);
        let reach=localPxStep*f32(stepSize*scaleDiv)*3.5;
        if(min(signC,signT)>=-0.00025 && lengthSq<reach*reach && lengthSq<0.04){
          roundWeight=k*smoothstep(0.48,0.92,rawGNdot)*(1.0-smoothstep(0.07,0.35,flatError));
          wGeom=max(wGeom,roundWeight);
        }
      }

      if (wGeom > 1e-5) {
        // Indirect GI wavelet tap
        let indT = textureLoad(indInTex, tapCoord, 0);
        // These taps can reach the next frame. Do not propagate bounce
        // light across moving roots, optical layers or parallel trim.
        let sameSurface = surfaceC.w == surfaceT.w;
        let acrossGap = rawGNdot > 0.98 && planeDist > min(planeSigma, 0.008);
        let wInd = select(0.0, max(roundWeight*0.80,wGeom * exp(-abs(indLumC - luma(indT.rgb)) * invPhiInd)),
                          sameSurface && !acrossGap);
        if(finalWave){
          let off=luma(indT.rgb)-indLumC;
          let weight=off*wInd;
          levels+=vec4f(weight*off,abs(weight),weight*f32(dx),weight*f32(dy));
        }
        indSum = indSum + indT.rgb * wInd;
        indVarSum = indVarSum + indT.a * wInd * wInd;
        indWSum = indWSum + wInd;
        if(qr_recenter){
          let xy=vec2f(f32(dx),f32(dy));
          first+=xy*wInd;
          second+=xy.xxy*xy.xyy*wInd;
          gx+=indT.rgb*(wInd*xy.x);
          gy+=indT.rgb*(wInd*xy.y);
        }
      }

      // Direct soft-shadow transmittance (vis) per-channel wavelet tap (only Pass 0 & 1!):
      // Uses geomNorm + per-channel edge stopping so independent RGB light shadows stay crisp with zero cross-talk!
      if ((filterDirect || finiteArea) && gNdot > 0.05) {
        let wDirGeom = k * pow(gNdot, 24.0) * exp(-planeDist * invDirPlaneSigma);
        if (wDirGeom > 1e-5) {
          let dirT = textureLoad(dirInTex, tapCoord, 0);
          let deltaVis=abs(dirC.rgb-dirT.rgb);
          let wDir3 = wDirGeom * exp(-deltaVis * invPhiDir);
          var weight=wDir3;
          if(finiteArea){
            // A single binary rectangle sample cannot establish a shadow
            // boundary. As support grows, use the pooled Bernoulli variance
            // to reject differences larger than the sampling uncertainty.
            let same=surfaceC.w==surfaceT.w && rawGNdot>.90 &&
              planeDist<=min(planeSigma,.008);
            var accept=vec3f(1.);
            if(passIdx>0u){
              let p=clamp(.5*(dirC.rgb+dirT.rgb),vec3f(0.),vec3f(1.));
              let variance=max(p*(1.-p),vec3f(.015625));
              let samples=select(6.,32.,passIdx==2u);
              let z2=.5*samples*deltaVis*deltaVis/variance;
              accept=1.-smoothstep(vec3f(.8),vec3f(5.),z2);
            }
            let trusted=select(vec3f(0.),mix(wDir3,vec3f(wDirGeom),area*accept),same);
            weight=select(wDir3,trusted,area>vec3f(0.));
          }
          dirSum = dirSum + dirT.rgb * weight;
          dirWSum3 = dirWSum3 + weight;
          // Preserve shared variance for unaffected sun and point channels.
          let wDirScalar = select((wDir3.r + wDir3.g + wDir3.b) * (1.0 / 3.0),
                                  dot(sharedChannels,wDir3),qr_areaGuide && any(sharedChannels==vec3f(0.)));
          dirVarSum = dirVarSum + dirT.a * wDirScalar * wDirScalar;
          dirVarWSum = dirVarWSum + wDirScalar;
        }
      }

      // Reconstruct noisy optical paths at trace resolution before any
      // upsampling. Keep labeled surfaces and unrelated layers out of the
      // kernel. Direct highlights are evaluated after this pass.
      if (roughGlass) {
        let tap = textureLoad(specInTex, tapCoord, 0);
        if (surfaceT.w == surfaceC.w && tap.a == specC.a && rawGNdot > .90 && planeDist < planeSigma) {
          // Estimate angular separation from curvature plus projected
          // distance on the film. The narrower GGX lobe limits the pair.
          let diff = normC - normT;
          let r = min(roughness, wnT.w);
          let width = max(.003, 1.22 * r * r);
          let film = f32(stepSize * scaleDiv) * .7 / f32(fullH);
          let theta2 = dot(diff, diff) + film * film * f32(dx * dx + dy * dy);
          // Luminance weighting limits the influence of a single direct
          // hit on an emitter. Scale relative to the unit center weight.
          let range = (.025 + specLumC) / (.025 + luma(tap.rgb));
          let w = k * range * exp2(-.5 * theta2 / (width * width)) * smoothstep(.90, .99, rawGNdot);
          specSum += tap.rgb * w;
          specWSum += w;
        }
      } else if (filterGlass && surfaceT.w == surfaceC.w && rawGNdot > 0.90 && planeDist < planeSigma) {
        let tap = textureLoad(specInTex, tapCoord, 0);
        let diff = tap.rgb - specC.rgb;
        let energy = tap.rgb + specC.rgb;
        let rel = dot(diff, diff) / (0.0004 + dot(energy, energy));
        // Tighten the range test at wider strides so reflected detail
        // survives. Downweight the widest pass to avoid flattening gradients.
        let phi = 22.0 + 26.0 * f32(passIdx);
        let w = k * select(1.0, 0.55, passIdx == 2u) * exp2(-phi * rel) * smoothstep(0.90, 0.99, rawGNdot);
        specSum += tap.rgb * w;
        specWSum += w;
      }
      // Curved glossy materials blend the mapped and geometric normals.
      if (filterSpec) {
        let ndot = max(0.0, dot(normC, normT));
        let specNdot = mix(ndot, gNdot, roughSpecGeomMix);
        let minSpecNdot = mix(0.55, 0.25, roughSpecGeomMix);
        let rDiff = abs(roughness - clamp(wnT.w, 0.04, 1.0));
        let maxRDiff = mix(0.25, 0.34, roughSpecGeomMix);
        if (rDiff < maxRDiff && specNdot > minSpecNdot) {
          let wSpecGeom = k * pow(specNdot, specNormPower) * exp(-planeDist * invSpecPlaneSigma);
          if (wSpecGeom > 1e-5) {
            let specT = textureLoad(specInTex, tapCoord, 0);
            // V52 Hit-Distance-Aware Specular Ray Reconstruction:
            // Never pull glass/mirror taps (hitDist <= 0.001) into glossy metallic specular lobes,
            // AND stop near reflected objects from smearing into distant background reflections!
            if (specT.a > 0.001 && (support == 0.0 || surfaceT.w == surfaceC.w)) {
              let wRough = exp(-rDiff * mix(18.0, 10.0, roughSpecGeomMix));
              let hitRelDiff = abs(hitDistC - specT.a) / max(max(hitDistC, specT.a), 0.18);
              let wHit = exp(-hitRelDiff * mix(3.0, 0.9, smoothstep(0.10, 0.55, roughness)));
              let range = exp(-abs(specLumC - luma(specT.rgb)) * invPhiSpec);
              // Individual rough rays hit different depths at the edge of
              // a reflection. Keep the surface geometry tests throughout.
              // Allow slight variation within one textured surface. The
              // normal, plane, surface key and mirror rejection still apply.
              let roughWeight = mix(wRough, 1.0 - smoothstep(0.07, 0.22, rDiff), support);

     var band=select(kernel*kernel,kernel,dx==0 || dy==0);


     let angleWeight=1./(1.+max(0.,1.-ndot)*meridianInv);
     let wSpec=(passScale*band)*wSpecGeom*roughWeight*mix(wHit,1.,support)*range*angleWeight*angleWeight;

    if(passIdx==0u){
       let trust=wSpecGeom*roughWeight;
       nearby+=trust/(bias+specT.a);
       depthMass+=trust;
    }
    specSum = specSum + specT.rgb * wSpec;
              specWSum = specWSum + wSpec;
            }
          }
        }
      }
    }
  }


  if(qr_cosineTrial && scaleDiv>1 && passIdx<2u && surfaceC.w>=0. && !filterGlass){
    // Trust the center and matching neighbors approximately equally where
    // few neighbors pass. Fade to the unchanged kernel on a wide face.

    let quality=smoothstep(.09,.44,indWSum-1.)*(1.-smoothstep(1.42,2.82,indWSum-1.));
    let discount=(1.-.26)*quality;
    indSum-=indC.rgb*discount;
    indWSum-=discount;
    indVarSum-=indC.a*(discount*(2.-discount));

    if(filterSpec){
       let keep=smoothstep(.055,.37,specWSum-1.)*(1.-smoothstep(1.45,2.68,specWSum-1.));
       let drop=(1.-.26)*keep*smoothstep(.135,.28,roughness);
       specSum-=specC.rgb*drop;
       specWSum-=drop;
    }
  }
  var outInd = indSum / max(indWSum, 1e-5);
  if(qr_recenter && dot(first,first)>0.01 && scaleDiv>1){
    // Keep positive support even in a one-sided corner. Limit the length
    // so every tap still has a nonnegative influence on the intercept.
    let xx=second.x+0.075;
    let yy=second.z+0.075;
    let xy=second.y;
    var bias=(vec2f(yy,xx)*first-xy*first.yx)/max(0.0001,xx*yy-xy*xy);
    bias/=max(1.0,abs(bias.x)+abs(bias.y));
    let corrected = indSum - gx*bias.x - gy*bias.y;
    outInd=select(max(vec3f(0.0),corrected),corrected,qr_cosineTrial)/max(.25,indWSum-dot(first,bias));
  }
  if(finalWave){
      let mu=max(.008,luma(outInd));
      let inv=1./(indWSum*mu);
      let meanDelta=(indLumC-luma(outInd))/mu;
      let bend=(luma(indSum)*inv-luma(outInd)/mu);
      let u0=clamp(vec4f(meanDelta*4.,bend*8.,sqrt(max(0.,levels.x*inv/mu))*3.,levels.y*inv*5.),vec4f(-2.),vec4f(2.));
      let u1=clamp(vec4f(length(levels.zw)*inv*6.,dot(direction,levels.zw)*inv*6.,dot(first,levels.zw)*inv*6.,length(first)),vec4f(-2.),vec4f(2.));
      let u2=min(vec4f(indWSum*.25,length(direction),stdInd/ mu,sqrt(mu)),vec4f(2.));
      let u3=clamp(heights*vec4f(1.,2.,2.,.5),vec4f(-2.),vec4f(2.));
      let u4=vec4f(roughness,saturate(dot(normC,geomNormC)),saturate(dirC.x),saturate(dirC.y));
      let confidence=saturate(.5*abs(u0.x)+u0.z+u3.x+u3.y)*smoothstep(.08,.15,mu);
      let adjustment=2.05904804e-2+dot(vec4f(2.34934106e-1,-1.16541304e-1,-1.05740771e-1,7.68381596e-1),max(vec4f(0.),vec4f(1.41936988e-1,-6.13210574e-2,-1.98531657e-1,7.45300762e-3)+u0*mat4x4f(vec4f(-3.97279710e-1,2.16617480e-1,4.94911969e-2,1.25204772e-1),vec4f(-9.25762877e-2,1.17935456e-1,-3.69097888e-2,6.59108758e-2),vec4f(2.00265482e-1,-2.61499763e-1,-1.51919693e-1,3.72086354e-2),vec4f(-4.92618471e-1,6.07713640e-1,-1.13713050e+0,-4.99120206e-1))+u1*mat4x4f(vec4f(1.94392651e-2,2.75803566e-1,-1.02564625e-1,-2.24105328e-1),vec4f(2.80716598e-1,2.68321723e-1,4.22705293e-1,1.86754569e-1),vec4f(7.18154237e-2,-1.21472180e-1,3.83814514e-1,-7.58003369e-2),vec4f(3.97005796e-1,9.99977410e-1,5.20889349e-2,-8.76243934e-2))+u2*mat4x4f(vec4f(-1.96323708e-1,-4.46039528e-1,-1.73777282e-1,-3.57673228e-1),vec4f(2.61080950e-1,-3.65008824e-2,-8.86387099e-3,2.39839017e-1),vec4f(1.81114543e-2,1.87552944e-1,-3.67749065e-1,5.31788707e-1),vec4f(1.39052778e-1,-4.25057895e-2,-1.14664771e-1,-4.49410915e-1))+u3*mat4x4f(vec4f(2.83203036e-1,3.99698824e-1,9.11797047e-1,-5.69531843e-2),vec4f(-5.43313503e-1,1.40323356e-1,3.79289091e-1,2.47452423e-1),vec4f(-3.75514030e-2,-7.84682035e-2,-2.87086397e-1,5.88825308e-2),vec4f(-1.40152156e+0,-1.08358216e+0,-9.58032086e-2,-6.44375682e-2))+u4*mat4x4f(vec4f(2.27526873e-1,-7.38766491e-2,-3.28095406e-1,2.27684900e-1),vec4f(-3.15217882e-1,1.32006931e-3,-3.19751412e-1,-6.07007742e-2),vec4f(1.03007868e-1,-1.08245522e-1,-3.76836434e-2,2.49585897e-1),vec4f(7.49246836e-1,-4.32072729e-2,2.23241579e-2,1.03012048e-1))))+dot(vec4f(1.18376486e-1,-1.88824326e-1,-2.54353464e-1,2.45658949e-1),max(vec4f(0.),vec4f(-2.09301393e-2,-3.49866264e-2,-7.52055421e-2,1.75505549e-1)+u0*mat4x4f(vec4f(-1.85166150e-1,2.66749054e-1,5.52801006e-2,8.05251673e-2),vec4f(7.26391912e-1,-6.87478185e-1,-1.38044059e-1,1.33045884e-2),vec4f(-6.13908291e-1,-6.10363074e-2,-8.65125135e-2,3.65888253e-2),vec4f(-6.16261177e-2,1.46537572e-1,2.33937874e-1,-6.42097443e-2))+u1*mat4x4f(vec4f(3.52975070e-1,-1.97256550e-1,-1.46551371e-1,-2.46146396e-1),vec4f(-6.87408820e-2,-3.96750309e-3,-8.13869461e-2,-1.47320256e-1),vec4f(3.36452246e-1,-1.49067461e-1,2.74125397e-1,-1.34589091e-1),vec4f(1.38737738e-1,5.23768485e-1,-1.00899234e-1,9.41962674e-2))+u2*mat4x4f(vec4f(1.61751471e-2,-3.34297083e-2,3.36255729e-1,8.34433548e-3),vec4f(-2.69205421e-1,4.93860841e-2,1.38638839e-1,7.17837512e-1),vec4f(2.89692342e-1,-2.50864625e-2,-6.11993670e-1,3.73022139e-1),vec4f(8.84871632e-2,-1.46203889e-2,-1.19589791e-1,-6.67308629e-1))+u3*mat4x4f(vec4f(-1.94807753e-1,-1.72011375e-1,2.02904659e-4,3.48928809e-1),vec4f(-7.72848248e-1,-2.12827057e-1,-1.41609892e-1,-2.38675386e-1),vec4f(-5.48904121e-1,-1.44806728e-1,1.21474957e+0,1.53965592e-1),vec4f(-4.29536045e-1,-1.40752077e-1,1.13913111e-1,-1.18986070e-1))+u4*mat4x4f(vec4f(-3.19809139e-1,9.80031937e-2,3.25851887e-1,1.60269171e-1),vec4f(-7.57848397e-2,-1.08873211e-1,-2.13188797e-1,2.34934807e-1),vec4f(-1.25877693e-1,-1.05111517e-1,-8.30818340e-2,-5.63447885e-2),vec4f(1.72697350e-1,2.02638760e-1,-2.20484555e-1,2.72585899e-1))))+dot(vec4f(-3.78521681e-1,2.33597010e-1,-3.39423209e-1,9.15396214e-2),max(vec4f(0.),vec4f(5.95998839e-2,1.09366223e-1,2.15679318e-1,1.12669453e-1)+u0*mat4x4f(vec4f(-3.16440344e-1,2.62275577e-1,1.73784524e-1,-5.97287863e-2),vec4f(-7.42990077e-1,3.95927131e-1,2.02690139e-2,7.55726695e-2),vec4f(1.15765117e-1,1.35312378e-1,1.98200077e-1,9.79229733e-2),vec4f(3.29661578e-1,6.88741729e-2,2.12073430e-1,-2.25320667e-1))+u1*mat4x4f(vec4f(-4.62908149e-2,-6.59091324e-2,-1.78909823e-1,-6.46082014e-2),vec4f(-1.97288468e-1,-1.56228676e-1,2.31017157e-1,-6.05555922e-2),vec4f(-7.57289082e-2,1.79208711e-1,-1.11512303e-1,1.26474544e-1),vec4f(-9.92468446e-2,-1.88149169e-1,1.37709156e-1,-4.87863496e-2))+u2*mat4x4f(vec4f(5.81881166e-1,-1.52994856e-1,-1.35706469e-1,-6.85631335e-1),vec4f(-4.78377461e-1,-1.66224703e-1,1.19812399e-1,2.75519878e-1),vec4f(-4.68941331e-2,-2.34499261e-1,5.61270826e-2,-1.02494788e+0),vec4f(3.19376439e-1,4.48473692e-1,-1.62460610e-1,-3.04244161e-1))+u3*mat4x4f(vec4f(1.80129558e-1,-4.70202602e-2,9.23390627e-1,2.83865064e-1),vec4f(-1.70432508e-1,-1.69428229e-1,-2.19336271e-1,-1.44308344e-1),vec4f(-7.41275787e-1,1.67183071e-1,-6.12529591e-2,3.02927848e-2),vec4f(3.58506851e-2,-1.87076461e-2,-4.63134386e-2,-2.65547484e-1))+u4*mat4x4f(vec4f(-4.74213988e-1,7.25365132e-2,8.85595158e-2,2.13055667e-2),vec4f(-4.53677028e-1,2.88775712e-1,-1.18819304e-1,2.37415973e-2),vec4f(7.69678457e-3,2.48575628e-1,8.10349956e-2,9.54193622e-2),vec4f(1.04749046e-1,-1.66790038e-1,1.99266598e-1,1.43786520e-1))));
      outInd*=1.+1.00000000e+0*clamp(adjustment*confidence,-.32,.32);
   }
   let outIndVar = indVarSum / max(indWSum * indWSum, 1e-5);
  let outSpec = select(specC.rgb, specSum / max(specWSum, 1e-5), filterSpec || filterGlass || roughGlass);
  textureStore(indOutTex, tCoord, vec4<f32>(outInd, outIndVar));

    var span=specC.a;
    if(passIdx==0u && qr_radiusFilter && filterSpec && support>0. && roughness<.34 &&
       textureLoad(surfaceFinish,fcCenter,0).w<=.12 && surfaceC.w>=0.){
       let stable=clamp(depthMass/nearby-bias,.02,120.);
       span=mix(span,stable,smoothstep(1.1,2.65,depthMass)*(1.-smoothstep(.27,.34,roughness)));
    }
    textureStore(specOutTex,tCoord,vec4f(outSpec,span));
  var outDir = select(dirC.rgb, dirSum / max(dirWSum3, vec3<f32>(1e-5)), vec3<bool>(filterDirect) | (area>vec3f(0.)));
  if(qr_contourFilter && params.cfg.w!=0u && passIdx==2u && !filterDirect && !filterGlass){
    for(var k=0u;k<3u;k++){
      if((params.cfg.w&(1u<<k))!=0u){
        outDir[k]=alongContour(tCoord,k,outDir[k],posC,surfaceC,min(planeSigma,0.006));
      }
    }
  }
  let outDirVar = select(dirC.a, dirVarSum / max(dirVarWSum * dirVarWSum, 1e-5), filterDirect);
  textureStore(dirOutTex, tCoord, vec4<f32>(outDir, outDirVar));
}
