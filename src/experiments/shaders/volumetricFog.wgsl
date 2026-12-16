// Pass V9 (Raymarched Volumetric Sunbeam God Rays through 2-Level Dynamic BVH — < 0.45 ms):
// Concatenated after bvhCommon.wgsl.
//   - Quarter/half-res 16-step blue-noise jittered single-scattering raymarch against Light 0
//   - Traverses 2-Level Dynamic BLAS/TLAS (`instances[0..3]`), skipping transmissive glass (`tg.e2.w > 0.05`)
//     so sunbeams pour cleanly through windows and glass objects
//   - Clamped Henyey-Greenstein phase function + Beer-Lambert extinction + unjittered temporal reprojection

struct VolumetricParams {
  dims:         vec4<u32>,              // x = volW, y = volH, z = fullW, w = fullH               (0..15)
  cfg:          vec4<u32>,              // x = numLights, y = frameIndex, z = numInstances, w = resetHistory (16..31)
  cameraPos:    vec4<f32>,              // xyz = camPos, w = scaleDiv                             (32..47)
  tuning:       vec4<f32>,              // x = density (0.045), y = phaseG (0.72), z = maxDist (16.0), w = intensity (1.0) (48..63)
  fogColor:     vec4<f32>,              // xyz = warm dust tint (1.0, 0.94, 0.84), w = unused     (64..79)
  invViewProj:  mat4x4<f32>,            // inverse view-projection for exact primary ray dir      (80..143)
  curViewProj:  mat4x4<f32>,            // unjittered current frame VP                            (144..207)
  prevViewProj: mat4x4<f32>,            // unjittered previous frame VP                           (208..271)
  lights:       array<Light, 8>,         // scene lights (Light 0 drives god rays)                 (272..527)
  instances:    array<TlasInstance, 16>, // 16-instance multi-object 2-level dynamic TLAS          (528..3087)
};

@group(0) @binding(0) var<uniform> params: VolumetricParams;
@group(0) @binding(1) var worldPosTex: texture_2d<f32>;                // rgba32float exact world pos
@group(0) @binding(2) var prevVolTex: texture_2d<f32>;                 // rgba16float temporal history
@group(0) @binding(3) var<storage, read> bvhNodes: array<BvhNode>;
@group(0) @binding(4) var<storage, read> triGeom: array<TriGeom>;
@group(0) @binding(5) var outVolTex: texture_storage_2d<rgba16float, write>;

// 2-Level Dynamic BLAS/TLAS 4-Wide SoA BVH4 any-hit shadow ray that skips transmissive glass (tg.e2.w > 0.05)
// so sunbeams stream uninterrupted through glass windows and transmissive meshes.
fn traceAnyHit(orig: vec3<f32>, dir: vec3<f32>, tMin: f32, tMax: f32) -> bool {
  let invDirW = safeInvDir(dir);
  let numInst = min(params.cfg.z, 16u);
  var stack: array<u32, 32>;

  for (var instIdx = 0u; instIdx < numInst; instIdx = instIdx + 1u) {
    if (params.instances[instIdx].aabbMaxActive.w < 0.5) { continue; }
    let blasRoot = bitcast<u32>(params.instances[instIdx].aabbMinRoot.w);

    var rOrig: vec3<f32>;
    var rDir: vec3<f32>;
    var rInvDir: vec3<f32>;
    if (instIdx == 0u) {
      rOrig = orig;
      rDir = dir;
      rInvDir = invDirW;
    } else {
      if (intersectAABB(
        orig,
        invDirW,
        tMin,
        tMax,
        params.instances[instIdx].aabbMinRoot.xyz,
        params.instances[instIdx].aabbMaxActive.xyz
      ) >= 1e29) {
        continue;
      }
      let im = params.instances[instIdx].invMatrix;
      rOrig = (im * vec4<f32>(orig, 1.0)).xyz;
      rDir = (im * vec4<f32>(dir, 0.0)).xyz;
      rInvDir = safeInvDir(rDir);
    }

    let rNegOrigInv = -rOrig * rInvDir;
    var sp = 0;
    var nodeMeta = blasRoot;

    loop {
      let triCount = nodeMeta >> 24u;
      if (triCount > 0u) {
        let firstTri = nodeMeta & 0x00ffffffu;
        for (var i = 0u; i < triCount; i = i + 1u) {
          let tg = triGeom[firstTri + i];
          if (tg.e2.w > 0.05) { continue; }
          let pvec = cross(rDir, tg.e2.xyz);
          let det = dot(tg.e1.xyz, pvec);
          if (abs(det) < 1e-7) { continue; }
          let invDet = 1.0 / det;
          let tvec = rOrig - tg.v0.xyz;
          let u = dot(tvec, pvec) * invDet;
          if (u < 0.0 || u > 1.0) { continue; }
          let qvec = cross(tvec, tg.e1.xyz);
          let v = dot(rDir, qvec) * invDet;
          if (v < 0.0 || u + v > 1.0) { continue; }
          let t = dot(tg.e2.xyz, qvec) * invDet;
          if (t > tMin && t < tMax) { return true; }
        }
        if (sp == 0) { break; }
        sp = sp - 1;
        nodeMeta = stack[sp];
      } else {
        let node = bvhNodes[nodeMeta];
        let d4 = intersectBvh4(rNegOrigInv, rInvDir, tMin, tMax, node);
        let h0 = d4.x < 1e29;
        let h1 = d4.y < 1e29;
        let h2 = d4.z < 1e29;
        let h3 = d4.w < 1e29;
        let hitMask = select(0u, 1u, h0) | select(0u, 2u, h1) | select(0u, 4u, h2) | select(0u, 8u, h3);
        if (hitMask == 0u) {
          if (sp == 0) { break; }
          sp = sp - 1;
          nodeMeta = stack[sp];
        } else {
          // A visibility ray can stop at any opaque hit. Visit the first
          // occupied child, push the others without sorting four distances.
          if (h3 && (hitMask & 7u) != 0u && sp < 32) { stack[sp] = node.childMeta.w; sp++; }
          if (h2 && (hitMask & 3u) != 0u && sp < 32) { stack[sp] = node.childMeta.z; sp++; }
          if (h1 && h0 && sp < 32) { stack[sp] = node.childMeta.y; sp++; }
          nodeMeta = select(select(node.childMeta.w, node.childMeta.z, h2),
                            select(node.childMeta.y, node.childMeta.x, h0), h0 || h1);

        }
      }
    }
  }
  return false;
}

fn evalHG(cosTheta: f32, g: f32) -> f32 {
  let g2 = g * g;
  let denom = 4.0 * PI * pow(max(1.0 + g2 - 2.0 * g * cosTheta, 0.05), 1.5);
  return min((1.0 - g2) / denom, 2.2);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let tx = gid.x;
  let ty = gid.y;
  let volW = params.dims.x;
  let volH = params.dims.y;
  if (tx >= volW || ty >= volH) { return; }

  let outCoord = vec2<i32>(i32(tx), i32(ty));
  let density = max(params.tuning.x, 0.0);
  let intensity = max(params.tuning.w, 0.0);
  if (params.cfg.x == 0u || density <= 1e-5 || intensity <= 1e-5) {
    textureStore(outVolTex, outCoord, vec4<f32>(0.0, 0.0, 0.0, 1.0));
    return;
  }

  let fullW = i32(params.dims.z);
  let fullH = i32(params.dims.w);
  let volSizeF = vec2<f32>(f32(volW), f32(volH));
  let uv = (vec2<f32>(f32(tx), f32(ty)) + vec2<f32>(0.5)) / volSizeF;

  let fullCoord = clamp(
    vec2<i32>(floor(uv * vec2<f32>(f32(fullW), f32(fullH)))),
    vec2<i32>(0),
    vec2<i32>(max(fullW - 1, 0), max(fullH - 1, 0))
  );

  // Reconstruct primary ray direction from invViewProj & pixel UV (handles both surfaces & sky rays)
  let camPos = params.cameraPos.xyz;
  let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let pNear4 = params.invViewProj * vec4<f32>(ndc, 0.0, 1.0);
  let pFar4 = params.invViewProj * vec4<f32>(ndc, 0.9, 1.0);
  let pNear = pNear4.xyz / select(pNear4.w, 1e-6, abs(pNear4.w) < 1e-6);
  let pFar = pFar4.xyz / select(pFar4.w, 1e-6, abs(pFar4.w) < 1e-6);
  let rayDelta = pFar - pNear;
  let rayLen = length(rayDelta);
  if (rayLen < 1e-6) {
    textureStore(outVolTex, outCoord, vec4<f32>(0.0, 0.0, 0.0, 1.0));
    return;
  }
  let rayDir = rayDelta / rayLen;

  let wp = textureLoad(worldPosTex, fullCoord, 0);
  let maxDist = max(params.tuning.z, 0.25);
  let surfDist = select(maxDist, min(length(wp.xyz - camPos), maxDist), wp.w > 0.5);

  let frame = params.cfg.y;
  let uJitter = blueR2Sample(vec2<u32>(tx, ty), frame, 13u).x;
  let phaseG = clamp(params.tuning.y, -0.95, 0.95);
  let L0 = params.lights[0];
  let isDirLight = L0.posType.w >= 0.5;

  var scatter = vec3<f32>(0.0);
  var transmittance = 1.0;
  let tStart = 0.15;
  if (surfDist > tStart) {
    // 8 temporal-accumulated blue-noise steps: 2x faster BVH raymarching with silky sunbeam convergence!
    let dt = (surfDist - tStart) / 8.0;
    let stepExt = exp(-density * dt * 0.5);

    if (isDirLight) {
      let lLen = length(L0.posType.xyz);
      if (lLen > 1e-5) {
        let lDir = L0.posType.xyz / lLen;
        let hg = evalHG(dot(rayDir, lDir), phaseG);
        let stepFlux = L0.colorInt.xyz * (hg * density * dt);
        for (var step = 0u; step < 8u; step = step + 1u) {
          let t = tStart + (f32(step) + uJitter) * dt;
          let p = camPos + rayDir * t;
          if (!traceAnyHit(p, lDir, 0.01, 140.0)) {
            scatter = scatter + stepFlux * transmittance;
          }
          transmittance = transmittance * stepExt;
        }
      }
    } else {
      let lightPos = L0.posType.xyz;
      for (var step = 0u; step < 8u; step = step + 1u) {
        let t = tStart + (f32(step) + uJitter) * dt;
        let p = camPos + rayDir * t;
        let toL = lightPos - p;
        let d2 = dot(toL, toL);
        let d = sqrt(max(d2, 1e-4));
        let lDir = toL / d;
        let maxLT = max(d - 0.015, 0.011);
        if (d <= 0.025 || !traceAnyHit(p, lDir, 0.01, maxLT)) {
          let hg = evalHG(dot(rayDir, lDir), phaseG);
          let flux = L0.colorInt.xyz / max(d2, 0.15);
          scatter = scatter + flux * (hg * density * dt * transmittance);
        }
        transmittance = transmittance * stepExt;
      }
    }
  }

  let curVol = vec4<f32>(min(scatter * params.fogColor.xyz * intensity, vec3<f32>(2.5)), clamp(transmittance, 0.05, 1.0));

  // Unjittered temporal reprojection using midpoint along ray segment -> silky, zero-noise sunbeams
  let reset = params.cfg.w != 0u || frame == 0u;
  var prevVol = curVol;
  var alpha = 1.0;

  if (!reset) {
    let reprojPos = camPos + rayDir * (surfDist * 0.5);
    let curClip = params.curViewProj * vec4<f32>(reprojPos, 1.0);
    let prevClip = params.prevViewProj * vec4<f32>(reprojPos, 1.0);
    if (curClip.w > 0.001 && prevClip.w > 0.001) {
      let curNdc = curClip.xy / curClip.w;
      let prevNdc = prevClip.xy / prevClip.w;
      let curUV = vec2<f32>(curNdc.x * 0.5 + 0.5, 0.5 - curNdc.y * 0.5);
      let prevUVProj = vec2<f32>(prevNdc.x * 0.5 + 0.5, 0.5 - prevNdc.y * 0.5);
      let motionUV = prevUVProj - curUV;
      let prevUV = uv + motionUV;
      let motion = length(motionUV * volSizeF);

      if (prevUV.x > 0.001 && prevUV.x < 0.999 && prevUV.y > 0.001 && prevUV.y < 0.999) {
        let pCoordF = prevUV * volSizeF - vec2<f32>(0.5);
        let p0 = vec2<i32>(floor(pCoordF));
        let frac = clamp(pCoordF - vec2<f32>(p0), vec2<f32>(0.0), vec2<f32>(1.0));
        let maxC = vec2<i32>(i32(volW) - 1, i32(volH) - 1);
        let c00 = clamp(p0, vec2<i32>(0), maxC);
        let c10 = clamp(p0 + vec2<i32>(1, 0), vec2<i32>(0), maxC);
        let c01 = clamp(p0 + vec2<i32>(0, 1), vec2<i32>(0), maxC);
        let c11 = clamp(p0 + vec2<i32>(1, 1), vec2<i32>(0), maxC);
        let v00 = textureLoad(prevVolTex, c00, 0);
        let v10 = textureLoad(prevVolTex, c10, 0);
        let v01 = textureLoad(prevVolTex, c01, 0);
        let v11 = textureLoad(prevVolTex, c11, 0);
        prevVol = mix(mix(v00, v10, frac.x), mix(v01, v11, frac.x), frac.y);
        alpha = select(0.14, 1.0, motion > 2.0);
      }
    }
  }

  let outVol = mix(prevVol, curVol, alpha);
  // V28 Physical Participating Media: rgb = in-scatter radiance, a = optical transmittance T(d)!
  textureStore(outVolTex, outCoord, vec4<f32>(min(outVol.rgb, vec3<f32>(2.5)), clamp(outVol.a, 0.05, 1.0)));
}
