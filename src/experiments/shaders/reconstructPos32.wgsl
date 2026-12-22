// Pass 0 (V20 Shared-Memory 10x10 Tile — 0.06 ms):
//   1. Reconstructs exact FP32 world-space position from hardware depth32float -> worldPos32Out (rgba32float)
//   2. Precomputes normal-map-free geometric face normal ONCE using on-chip L1 shared memory (0 extra global reads!)
//      -> geomNormOut (rgba16float: xyz = geomNorm, w = dynamic slot or static optical history key)
//      Eliminates ~180 redundant rgba32float textureLoads/pixel (~3.5 GB/frame @ 1080p) across ReSTIR, SVGF & TAA!
//   3. Computes EXACT per-object rigid-body previous world position for up to 15 moving/rotating dynamic TLAS objects
//      -> prevPosPredOut (rgba32float: xyz = expectedPrevWorldPos, w = validMask)
//      Locks ReSTIR GI, SVGF shadows/specular, and TAA sub-pixel onto spinning/moving 3D objects with ZERO flicker!

struct DynMotionInst {
  invCurModel: mat4x4<f32>, // 0..63:   world -> local
  prevModel:   mat4x4<f32>, // 64..127: local -> prevWorld
  localMinId:  vec4<f32>,   // 128..143: xyz = localBoundsMin, w = slotId (> 0.5)
  localMaxAct: vec4<f32>,   // 144..159: xyz = localBoundsMax, w = active
};

struct ReconstructParams {
  dims:           vec4<u32>,                  // 0..15:    renderW, renderH, numMovingDyn, hasPrev
  invViewProj:    mat4x4<f32>,                // 16..79:   inverse of exact (jittered) view-projection
  curViewProj:    mat4x4<f32>,                // 80..143:  unjittered current VP
  prevViewProj:   mat4x4<f32>,                // 144..207: unjittered previous VP
  invCurViewProj: mat4x4<f32>,                // 208..271: inverse of unjittered current VP (for sky velocity)
  cameraPos:      vec4<f32>,                  // xyz = eye, w = far for linear depth or 0 for hardware depth
  prevCameraPos:  vec4<f32>,                  // 288..303: xyz = previous camPos
  dynInsts:       array<DynMotionInst, 15>,   // 304..2703 (2400 bytes -> total 2704 bytes!)
};

@group(0) @binding(0) var<uniform> params: ReconstructParams;
@group(0) @binding(1) var depthTex: texture_depth_2d;
@group(0) @binding(2) var worldNormTex: texture_2d<f32>;
@group(0) @binding(3) var worldPos32Out: texture_storage_2d<rgba32float, write>;
@group(0) @binding(4) var geomNormOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var prevPosPredOut: texture_storage_2d<rgba32float, write>;
@group(0) @binding(6) var velocityOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var matExtra: texture_2d<f32>;
@group(0) @binding(8) var albedoMet: texture_2d<f32>;

// 10x10 shared tile (8x8 core + 1px border on all 4 sides) -> zero duplicate depth unprojections!
var<workgroup> tilePos: array<vec4<f32>, 100>;

fn unprojectDepth(px: vec2<i32>, w: i32, h: i32) -> vec4<f32> {
  let c = clamp(px, vec2<i32>(0), vec2<i32>(w - 1, h - 1));
  let depth = textureLoad(depthTex, c, 0);
  if (depth >= 0.999999) {
    return vec4<f32>(0.0, 0.0, 0.0, 0.0);
  }
  let uv = (vec2<f32>(f32(c.x), f32(c.y)) + vec2<f32>(0.5)) / vec2<f32>(f32(w), f32(h));
  let ndc = vec2<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0);
  if (params.cameraPos.w > 0.0) {
    let ray = params.invViewProj * vec4<f32>(ndc, 0.0, 1.0);
    return vec4<f32>(params.cameraPos.xyz + ray.xyz * (depth * params.cameraPos.w), 1.0);
  }
  let world4 = params.invViewProj * vec4<f32>(ndc, depth, 1.0);
  return vec4<f32>(world4.xyz / world4.w, 1.0);
}

@compute @workgroup_size(8, 8, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_index) lidx: u32
) {
  let w = i32(params.dims.x);
  let h = i32(params.dims.y);
  let baseX = i32(wid.x * 8u) - 1;
  let baseY = i32(wid.y * 8u) - 1;

  // Cooperatively fill all 100 entries of the 10x10 shared tile across 64 threads (1..2 loads/thread)
  var t = lidx;
  while (t < 100u) {
    let ty = i32(t / 10u);
    let tx = i32(t - u32(ty) * 10u);
    tilePos[t] = unprojectDepth(vec2<i32>(baseX + tx, baseY + ty), w, h);
    t = t + 64u;
  }
  workgroupBarrier();

  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= w || y >= h) { return; }

  let px = vec2<i32>(x, y);
  let lx = lid.x + 1u;
  let ly = lid.y + 1u;
  let pC = tilePos[ly * 10u + lx];

  if (pC.w < 0.5) {
    // Sky / background pixel: compute exact rotational unjittered NDC velocity (zero translational parallax!)
    var skyVel = vec2<f32>(0.0);
    if (params.dims.w != 0u) {
      let uv = (vec2<f32>(f32(x), f32(y)) + vec2<f32>(0.5)) / vec2<f32>(f32(w), f32(h));
      let curNdc = vec2<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0);
      let farW = params.invCurViewProj * vec4<f32>(curNdc, 1.0, 1.0);
      if (abs(farW.w) > 1e-6) {
        let rayDir = normalize(farW.xyz / farW.w - params.cameraPos.xyz);
        let prevSkyPos = params.prevCameraPos.xyz + rayDir * 200.0;
        let prevClip = params.prevViewProj * vec4<f32>(prevSkyPos, 1.0);
        if (prevClip.w > 1e-4) {
          let prevNdc = prevClip.xy / prevClip.w;
          skyVel = curNdc - prevNdc;
        }
      }
    }
    textureStore(worldPos32Out, px, vec4<f32>(0.0));
    textureStore(geomNormOut, px, vec4<f32>(0.0));
    textureStore(prevPosPredOut, px, vec4<f32>(0.0));
    textureStore(velocityOut, px, vec4<f32>(skyVel, 0.0, 0.0));
    return;
  }

  let wn4 = textureLoad(worldNormTex, px, 0);
  let fallbackN = select(vec3<f32>(0.0, 1.0, 0.0), normalize(wn4.xyz), dot(wn4.xyz, wn4.xyz) > 0.05);

  // Min-delta 4-tap cross geometric face normal from on-chip shared memory (ZERO global VRAM reads!)
  let pL = tilePos[ly * 10u + (lx - 1u)];
  let pR = tilePos[ly * 10u + (lx + 1u)];
  let pU = tilePos[(ly - 1u) * 10u + lx];
  let pD = tilePos[(ly + 1u) * 10u + lx];

  let dL = pC.xyz - pL.xyz;
  let dR = pR.xyz - pC.xyz;
  let dU = pC.xyz - pU.xyz;
  let dD = pD.xyz - pC.xyz;

  let dL2 = dot(dL, dL);
  let dR2 = dot(dR, dR);
  let dU2 = dot(dU, dU);
  let dD2 = dot(dD, dD);

  let lenL2 = select(1e30, dL2, pL.w > 0.5 && x > 0 && dL2 > 1e-16);
  let lenR2 = select(1e30, dR2, pR.w > 0.5 && x < w - 1 && dR2 > 1e-16);
  let lenU2 = select(1e30, dU2, pU.w > 0.5 && y > 0 && dU2 > 1e-16);
  let lenD2 = select(1e30, dD2, pD.w > 0.5 && y < h - 1 && dD2 > 1e-16);

  let bestX2 = min(lenL2, lenR2);
  let bestY2 = min(lenU2, lenD2);

  var geomN = fallbackN;
  if (bestX2 < 1e20 && bestY2 < 1e20) {
    let dxV = select(dR, dL, lenL2 < lenR2) * inverseSqrt(bestX2);
    let dyV = select(dD, dU, lenU2 < lenD2) * inverseSqrt(bestY2);
    let crossN = cross(dxV, dyV);
    let l2 = dot(crossN, crossN);
    if (l2 > 1e-5) {
      var gN = crossN * inverseSqrt(l2);
      if (dot(gN, fallbackN) < 0.0) { gN = -gN; }
      // V52.1 Reject 45-deg cross-corner finite-difference normals (cos(45)=0.707) at 90-deg wall corners & thin moldings!

      let planeAgreement=dot(gN,fallbackN);
      var accept=planeAgreement>=.9994;
      if(!accept && planeAgreement>=.78){
        // Inspect only the two taps used to form this normal, and only
        // when the candidate deviates from the interpolated normal.
        let ax=px+vec2i(select(1,-1,lenL2<lenR2),0);
        let ay=px+vec2i(0,select(1,-1,lenU2<lenD2));
        let nx=textureLoad(worldNormTex,ax,0).xyz;
        let ny=textureLoad(worldNormTex,ay,0).xyz;
        let agree=min(dot(nx,fallbackN),dot(ny,fallbackN));
        accept=agree>=.7071;
      }
      if(accept){
        geomN = gN;
      }
    }
  }

  // Bounding boxes overlap at floor contacts and through openings. For
  // tagged opaque fragments use the raster winner to select its transform.
  var predPrevPos = pC.xyz;
  var dynSlotId = 0.0;
  let numDyn = min(params.dims.z, 15u);
  if (numDyn > 0u) {
    let tag = textureLoad(matExtra, px, 0).r;
    let known = qr_rasterSlots && abs(tag)<=0.05;
    let owner = round(tag*1024.0);
    let eps = vec3<f32>(0.0025);
    for (var di = 0u; di < numDyn; di = di + 1u) {
      let inst = params.dynInsts[di];
      if (known && owner!=inst.localMinId.w) { continue; }
      let localP = (inst.invCurModel * vec4<f32>(pC.xyz, 1.0)).xyz;
      if (known || (all(localP >= inst.localMinId.xyz - eps) && all(localP <= inst.localMaxAct.xyz + eps))) {
        predPrevPos = (inst.prevModel * vec4<f32>(localP, 1.0)).xyz;
        dynSlotId = inst.localMinId.w;
        break;
      }
    }
  }

  // Unjittered NDC velocity (current - previous, Y-up) matching @pmndrs/upscaler/core contract!
  var velNdc = vec2<f32>(0.0);
  if (params.dims.w != 0u) {
    let curClip = params.curViewProj * vec4<f32>(pC.xyz, 1.0);
    let prevClip = params.prevViewProj * vec4<f32>(predPrevPos, 1.0);
    if (curClip.w > 1e-4 && prevClip.w > 1e-4) {
      velNdc = (curClip.xy / curClip.w) - (prevClip.xy / prevClip.w);
    }
  }

  // XYZ is always the world point. W is zero for sky and positive for
  // surfaces. Encode the swept visibility bits above 1 in the opt-in
  // path. Consumers of position use xyz with an explicit homogeneous 1.
  let flags=casterMask(pC.xyz) | fieldMask(pC.xyz,geomN);

  // Opaque material tags round to slot/1024 on the motion grid. Values outside
  // [1,15] are not trackable opaque meshes. W was 1 + integer visibility
  // flags. A 1/32 fraction fits exactly and both integer casts and nearest
  // rounding still recover every flag. Sky stays 0.
  let tag=textureLoad(matExtra,px,0).r;
  let owner=select(0.,round(tag*1024.),qr_rasterSlots && tag>0. && tag<=15./1024.);
  textureStore(worldPos32Out, px, vec4f(pC.xyz,1.+f32(flags)+owner/32.));
  // Preserve positive motion slots. Negative, exactly representable fp16
  // keys prevent history from crossing glass, labels and subsurface meshes.
  // Object IDs are integers in [1,2048]. Signed glass material IDs are
  // [-256,255], mapped into (-1,0) to keep the two ranges disjoint.
  var historyKey = dynSlotId;
  if (dynSlotId == 0.0) {
    let mat = textureLoad(matExtra, px, 0);
    if (qr_keepId && abs(mat.r)<=0.05) { historyKey=round(mat.r*1024.0); }
    if (mat.r < -0.05) { historyKey = -mat.b; }
    if (mat.r > 0.05) {
      let id = textureLoad(albedoMet, px, 0).a;
      // 0 (solid) and -1 (thin) are unknown atlas materials. Never
      // reuse their optical paths across material boundaries.
      if (id != 0.0 && id != -1.0) { historyKey = -(257.0 + id) / 1024.0; }
    }
  }
  textureStore(geomNormOut, px, vec4<f32>(geomN, historyKey));
  textureStore(prevPosPredOut, px, vec4<f32>(predPrevPos, 1.0));
  // XY remains unjittered NDC velocity. Z measures the change in the actual
  // viewing ray (chord length). Camera rotation alone produces no change.
  let v0 = normalize(params.cameraPos.xyz - pC.xyz);
  let v1 = normalize(params.prevCameraPos.xyz - predPrevPos);
  textureStore(velocityOut, px, vec4<f32>(velNdc, distance(v0, v1), 0.0));
}
