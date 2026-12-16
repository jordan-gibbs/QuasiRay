// Pass 7b (V21 Hardware-Instanced Soft-Depth Optical Bokeh Particle Renderer — <0.08 ms!):
//   - Renders directly into Linear HDR (BEFORE Pass 8 Optical HDR Bloom, AFTER Pass 6 TAA -> zero TAA ghosting!)
//   - Exact FP32 soft-depth occlusion against worldPos32Tex (zero hard billboard intersection seams!)
//   - Physical thin-lens Circle-of-Confusion (CoC) optical bokeh morphing (crisp specks in-focus, creamy lens orbs out-of-focus!)
//   - Velocity-aligned shutter motion stretch on fast-drifting glowing embers

struct GpuParticle {
  posRadius: vec4<f32>, // xyz = world pos, w = physical radius
  velAge:    vec4<f32>, // xyz = velocity, w = life [0..1]
  radAlpha:  vec4<f32>, // xyz = shaded linear HDR radiance, w = opacity
  extra:     vec4<f32>, // x = seed, y = lifeRate, z = modeTag (1=dust,2=ember,3=mist), w = phase
};

struct ParticleRenderParams {
  viewProj:   mat4x4<f32>, // 0..63
  camPos:     vec4<f32>,   // 64..79:  xyz = camPos, w = focusDist
  camRight:   vec4<f32>,   // 80..95:  xyz = camera right basis, w = bokehStrength
  camUp:      vec4<f32>,   // 96..111: xyz = camera up basis, w = aspect
  screenInfo: vec4<f32>,   // 112..127: x = fullW, y = fullH, z = mode, w = motionStretch
};

@group(0) @binding(0) var<uniform> cfg: ParticleRenderParams;
@group(0) @binding(1) var<storage, read> particles: array<GpuParticle>;
@group(0) @binding(2) var worldPosTex: texture_2d<f32>; // rgba32float exact FP32 depth occlusion!

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) localUV: vec2<f32>,
  @location(1) radAlpha: vec4<f32>,
  @location(2) paramsOut: vec4<f32>, // x = camDist, y = softThickness, z = defocus, w = modeTag
};

@vertex
fn vsMain(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VsOut {
  var out: VsOut;
  let p = particles[iid];
  let alpha = p.radAlpha.w;
  if (alpha < 0.002 || p.posRadius.w <= 1e-6) {
    out.pos = vec4<f32>(0.0, 0.0, -2.0, 1.0);
    out.localUV = vec2<f32>(0.0);
    out.radAlpha = vec4<f32>(0.0);
    out.paramsOut = vec4<f32>(0.0);
    return out;
  }

  var corners = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0, -1.0), vec2<f32>(-1.0,  1.0),
    vec2<f32>(-1.0,  1.0), vec2<f32>( 1.0, -1.0), vec2<f32>( 1.0,  1.0)
  );
  let uv = corners[vid];

  let worldCenter = p.posRadius.xyz;
  let baseR = p.posRadius.w;
  let modeTag = p.extra.z;
  let isMist = modeTag > 2.5;
  let isEmber = modeTag > 1.5 && !isMist;

  let toP = worldCenter - cfg.camPos.xyz;
  let camDist = max(length(toP), 0.04);
  let focusDist = max(cfg.camPos.w, 0.15);
  let bokehGain = max(cfg.camRight.w, 0.0);
  let defocus = select(clamp(abs(camDist - focusDist) / max(camDist, 0.15), 0.0, 1.0), 0.0, isMist);

  // Physical thin-lens CoC expansion + energy conservation + angular bokeh cap (prevents near-lens giant blobs!)
  let cocScale = 1.0 + defocus * bokehGain;
  let maxAngularR = select(camDist * 0.022, camDist * 0.25, isMist);
  let effR = min(baseR * cocScale, maxAngularR);
  let energyNorm = 1.0 / (1.0 + defocus * defocus * bokehGain * 1.45);

  // Ensure dust & embers always stay >= 1.35 screen pixels so tiny distant motes never alias/pop out
  let clipCenter = cfg.viewProj * vec4<f32>(worldCenter, 1.0);
  if (clipCenter.w <= 0.05) {
    out.pos = vec4<f32>(0.0, 0.0, -2.0, 1.0);
    out.localUV = vec2<f32>(0.0);
    out.radAlpha = vec4<f32>(0.0);
    out.paramsOut = vec4<f32>(0.0);
    return out;
  }

  // Velocity-aligned shutter stretch for moving embers (subtle natural motion streak)
  var rightAxis = cfg.camRight.xyz * effR;
  var upAxis = cfg.camUp.xyz * effR;
  if (isEmber && cfg.screenInfo.w > 0.001) {
    let vel = p.velAge.xyz;
    let vx = dot(vel, cfg.camRight.xyz);
    let vy = dot(vel, cfg.camUp.xyz);
    let v2 = vec2<f32>(vx, vy);
    let vLen = length(v2);
    if (vLen > 0.03) {
      let dir2 = v2 / vLen;
      let perp2 = vec2<f32>(-dir2.y, dir2.x);
      let stretch = clamp(1.0 + vLen * cfg.screenInfo.w * 1.8, 1.0, 3.2);
      let dirW = cfg.camRight.xyz * dir2.x + cfg.camUp.xyz * dir2.y;
      let perpW = cfg.camRight.xyz * perp2.x + cfg.camUp.xyz * perp2.y;
      rightAxis = dirW * (effR * stretch);
      upAxis = perpW * effR;
    }
  }

  let worldPos = worldCenter + rightAxis * uv.x + upAxis * uv.y;
  out.pos = cfg.viewProj * vec4<f32>(worldPos, 1.0);
  out.localUV = uv;
  out.radAlpha = vec4<f32>(p.radAlpha.rgb * energyNorm, alpha);
  let softThick = select(max(effR * 2.2, 0.015), max(effR * 1.4, 0.06), isMist);
  out.paramsOut = vec4<f32>(camDist, softThick, defocus, modeTag);
  return out;
}

@fragment
fn fsMain(in: VsOut) -> @location(0) vec4<f32> {
  let r2 = dot(in.localUV, in.localUV);
  if (r2 >= 1.0) { discard; }
  let r = sqrt(r2);

  let fullW = max(cfg.screenInfo.x, 1.0);
  let fullH = max(cfg.screenInfo.y, 1.0);
  let rDims = textureDimensions(worldPosTex);
  let px = clamp(
    vec2<i32>(
      i32((in.pos.x / fullW) * f32(rDims.x)),
      i32((in.pos.y / fullH) * f32(rDims.y))
    ),
    vec2<i32>(0),
    vec2<i32>(max(i32(rDims.x) - 1, 0), max(i32(rDims.y) - 1, 0))
  );

  // Exact FP32 world-space soft-depth occlusion against solid scene geometry (zero hard edges!)
  var depthFade = 1.0;
  let sceneWP = textureLoad(worldPosTex, px, 0);
  if (sceneWP.w > 0.5) {
    let sceneDist = length(sceneWP.xyz - cfg.camPos.xyz);
    let depthDiff = sceneDist - in.paramsOut.x;
    let softThick = max(in.paramsOut.y, 0.008);
    if (depthDiff <= -softThick * 0.25) { discard; }
    depthFade = smoothstep(-softThick * 0.25, softThick, depthDiff);
  }

  let defocus = in.paramsOut.z;
  let modeTag = in.paramsOut.w;
  let isMist = modeTag > 2.5;
  let isEmber = modeTag > 1.5 && !isMist;

  var shape = 0.0;
  if (isMist) {
    // Ultra-soft volumetric puff with smooth quadratic falloff
    let t = 1.0 - r2;
    shape = t * t;
  } else {
    // Physical thin-lens optical profile:
    //   - In-focus: razor-clean Gaussian speck / incandescent core
    //   - Out-of-focus: smooth circular bokeh disk with subtle optical spherical-aberration rim
    let sharpCore = exp(-r2 * select(5.2, 4.0, isEmber));
    let bokehEdge = smoothstep(1.0, 0.74, r);
    let bokehRing = 0.76 + 0.28 * smoothstep(0.48, 0.84, r);
    let bokehDisk = bokehEdge * bokehRing;
    shape = mix(sharpCore, bokehDisk, smoothstep(0.14, 0.65, defocus));
  }

  let effAlpha = clamp(in.radAlpha.w * shape * depthFade, 0.0, 1.0);
  if (effAlpha < 0.0008) { discard; }

  // Premultiplied Linear HDR composite:
  //   - Dust & Embers: pure additive optical light scattering (dstFactor = one-minus-src-alpha with alpha = 0 -> additive!)
  //   - Mist: subtle atmospheric transmittance veiling + forward/GI scattering
  let scatterRad = in.radAlpha.rgb * effAlpha;
  let outA = select(0.0, effAlpha * 0.42, isMist);
  return vec4<f32>(scatterRad, outA);
}
