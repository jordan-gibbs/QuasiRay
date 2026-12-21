
 fn birchMap(ve:vec3f,alpha:vec2f,u:vec2f,beta:f32)->vec4f{
    let vh=normalize(vec3f(alpha*ve.xy,max(ve.z,1e-4)));
    let lensq=vh.x*vh.x+vh.y*vh.y;
    let t1=select(vec3f(1.,0.,0.),vec3f(-vh.y,vh.x,0.)*inverseSqrt(lensq),lensq>1.e-7);
    let t2=cross(vh,t1);
    let r=sqrt(clamp(u.x,0.,.9999));
    let phi=TWO_PI*u.y;
    let t1c=r*cos(phi);
    let t2c=r*sin(phi);
    let edge=sqrt(max(.000001,1.-t1c*t1c));
    let y=t2c/edge;
    let s=.5*(1.+vh.z);
    let height=edge*((1.-s)+s*(y+beta*(1.-y*y)));
    let nh=t1c*t1+height*t2+sqrt(max(0.,1.-t1c*t1c-height*height))*vh;
    return vec4f(normalize(vec3f(alpha*nh.xy,max(0.,nh.z))),1.-2.*beta*y);
 }
 var<private> cedarBonus:bool;
var<private> loomSingle:bool;
// Pass 2 (V16 Razor-Lean Zero-Register-Spill Opaque & SSS Trace Kernel + 2-Level Dynamic BLAS/TLAS BVH4
//         + HDRI Environment Sampling + 4-Candidate RIS Emissive NEE + L1-SH Guided GI + Independent RGB Shadows):
//   - Exact FP32 worldPos from hardware depth32float + geometric-normal 2mm ray bias (ZERO crease/bump self-escape!)
//   - Glass gets direct visibility here. Dedicated glassTrace handles reflection and refraction.
//   - 2-Level Dynamic BLAS/TLAS 4-Wide SoA BVH4 traversal (up to 16 instances) with 32-entry BVH stacks
//   - Independent Per-Light RGB shadow channels + checkerboard soft shadows (-50% shadow BVH rays!)
//   - Isotropic PCG-scrambled pixelR2Sample everywhere -> ZERO diagonal orb rippling!
//   - 4-Candidate RIS Emissive-Triangle NEE + Backlit Botanical Subsurface Scattering (SSS, matExtra.r < -0.05)
//   - Surfel L1-SH Guided 1-Bounce Indirect Candidate (50/50 1-Sample MIS) -> feeds ReSTIR GI spatiotemporal resampling
//   - 2-Ray Stratified GGX VNDF on shiny/metallic surfaces with HDRI / Physical Sky environment radiance

struct TraceParams {
  dims:        vec4<u32>, // 0..15:   x = traceW, y = traceH, z = fullW, w = fullH
  counts:      vec4<u32>, // 16..31:  x = numLights, y = tableMask, z = frameIndex, w = scaleDiv
  counts2:     vec4<u32>, // 32..47:  x = numEmissive, y = atlasTexCount, z = trace flags (bit 6 guides glossy HDR reflections), w = numInstances
  cameraPos:   vec4<f32>, // 48..63:  xyz = world cam pos, w = cellSize
  tuning:      vec4<f32>, // 64..79:  x = giGain, y = specGain, z = skyIntensity, w = hasHdriEnv (>0.5)
  skyColor:    vec4<f32>, // 80..95:  xyz = linear sky radiance, w = hdriExposure
  transBounds: vec4<f32>, // 96..111: x = inverse bounce gain, y = shelter available, z = sky moment valid
  lights:      array<Light, 8>,         // 112..367  (256 bytes)
  atlasRects:  array<vec4<f32>, 64>,    // 368..1391 (1024 bytes)
  instances:        array<TlasInstance, 16>, // 1392..3951 (2560 bytes)
  envCdfInfo:       vec4<f32>,               // 3952..3967 (x=envW, y=envH, z=totalLum, w=hasCdf)
  apertureRoomMin:  vec4<f32>,               // 3968..3983 (xyz=roomMin, w=active > 0.5)
  apertureRoomMax:  vec4<f32>,               // 3984..3999 (xyz=roomMax, w=windowPlaneX)
  apertureBoundsYZ: vec4<f32>,               // 4000..4015 (x=minY, y=maxY, z=minZ, w=maxZ)
  rects: array<RectFrame, 8>,
  lightMotion: vec4<u32>, // reusable channels, translated source, glide, recovering disks
  visit: VisitSet,
};

@group(0) @binding(0) var<uniform> params: TraceParams;
@group(0) @binding(1) var worldPosTex: texture_2d<f32>;     // rgba32float exact FP32!
@group(0) @binding(2) var worldNormTex: texture_2d<f32>;
@group(0) @binding(3) var albedoMetTex: texture_2d<f32>;
@group(0) @binding(4) var matExtraTex: texture_2d<f32>;     // r=transmission (>0.05) or -sssWeight (<-0.05), g=ior, b=ao, a=invAttenDist or sssThickness
@group(0) @binding(5) var albedoAtlasTex: texture_2d<f32>;  // rgba8unorm-srgb -> hardware sRGB->linear!
@group(0) @binding(6) var atlasSampler: sampler;
@group(0) @binding(7) var<storage, read> bvhNodes: array<SignedSlabs>;
@group(0) @binding(8) var<storage, read> triGeom: array<TriGeom>;
@group(0) @binding(9) var<storage, read> triShade: array<TriShade>;
@group(0) @binding(10) var<storage, read> gaussians: array<Gaussian>;
@group(0) @binding(11) var<storage, read> hashMeta: array<vec2<u32>>;
@group(0) @binding(12) var<storage, read> hashIndices: array<u32>;
@group(0) @binding(13) var<storage, read> emissiveTris: array<EmissiveTri>;
// Carry two generations of angular data in the unused tail. Job index
// and history parity match the standard trace and lighting resolve uniforms.
@group(0) @binding(14) var<storage,read_write> candidateRes:array<vec4u>;
fn writeCandidate(i:u32,r:GiReservoir){
 candidateRes[3u*i]=bitcast<vec4u>(r.hitPosW);
 candidateRes[3u*i+1u]=bitcast<vec4u>(r.hitNormM);
 candidateRes[3u*i+2u]=bitcast<vec4u>(r.radGeom);
}
fn conicRoom()->bool{
 return params.counts.w>1u && arrayLength(&candidateRes)>=5u*params.dims.x*params.dims.y;
}
fn conicOffset(frame:u32)->u32{
 return (3u+(frame&1u))*params.dims.x*params.dims.y;
}
fn initConic(i:u32,job:u32){
 if(correctionRoom()){candidateRes[correctionStart()+i]=vec4u(0u);}
 if(!conicRoom()){return;}
 let frame=params.counts.z;
 var v=vec4u(0u);
 let priorIndex=job&0x3fffffffu;
 if((job&0x40000000u)!=0u && priorIndex>0u && priorIndex<=params.dims.x*params.dims.y && frame>0u){
    v=candidateRes[conicOffset(frame^1u)+priorIndex-1u];
 }
 candidateRes[conicOffset(frame)+i]=v;
}
var<private> conicVec:vec3u;
var<private> conicAmp:f32;
var<private> conicGain:f32;
var<private> conicShare:f32;
var<private> conicPixel:vec2i;
var<private> conicBase:vec3f;
var<private> conicEnabled:bool;
// Both sides of one display pixel, independent of the trace spacing.
// The derivative includes parallax at the first surface.
struct RayTangent { origin:vec3f, dir:vec3f, confidence:f32 }
fn firstTangent(step:vec2i,Q:vec3f)->RayTangent{
 let hi=vec2i(params.dims.zw)-vec2i(1);
 let plus=clamp(conicPixel+step,vec2i(0),hi);
 let minus=clamp(conicPixel-step,vec2i(0),hi);
 let a=textureLoad(worldPosTex,plus,0);
 let b=textureLoad(worldPosTex,minus,0);
 let na=textureLoad(worldNormTex,plus,0);
 let nb=textureLoad(worldNormTex,minus,0);
 var out:RayTangent;
 let cam=params.cameraPos.xyz;
 let scale=length(cam-conicBase)/f32(params.dims.w);
 let diff=max(distance(a.xyz,conicBase),distance(b.xyz,conicBase));
 if(min(a.w,b.w)<.5 || diff>6.*scale || min(dot(Q,na.xyz),dot(Q,nb.xyz))<.97 || abs(na.w-nb.w)>.05){return out;}
 out.origin=.5*(a.xyz-b.xyz);
 out.dir=.5*(reflect(normalize(a.xyz-cam),normalize(na.xyz))-reflect(normalize(b.xyz-cam),normalize(nb.xyz)));
 out.confidence=1.;
 return out;
}
fn secondTangent(a:RayTangent,J:mat3x3f,V:vec3f,H:vec3f,g:vec3f,hl:f32,t:f32)->vec3f{
 let p=a.origin+t*a.dir;
 let q=p-V*dot(p,g);
 return -((a.dir-H*dot(H,a.dir))/hl+J*q);
}
fn conicNorm(v:vec2f,base:vec3f)->vec2f{
 return vec2f(v.x*base.x,(v.y-base.y*v.x)*base.z);
}

@group(0) @binding(15) var rawDirectOut: texture_storage_2d<rgba16float, write>; // rgb = analytical shadow visibility, a = aoVal
@group(0) @binding(16) var rawSpecOut: texture_storage_2d<rgba16float, write>;   // rgb = Fresnel-demod INDIRECT + emiNEE spec, a = hitDist (0.0 for glass!)
@group(0) @binding(17) var rawEmiNeeOut: texture_storage_2d<rgba16float, write>; // rgb = explicit Emissive-Triangle NEE + backlit SSS diffuse irradiance, a = 1.0
@group(0) @binding(18) var envTex: texture_2d<f32>;
@group(0) @binding(19) var envSampler: sampler;
@group(0) @binding(20) var envCdfTex: texture_2d<f32>; // V15.2 rgba32float [W, H] O(1) Vose Alias Table: R=prob, G=aliasIdx, B=pdfSelf, A=pdfAlias
@group(0) @binding(24) var finishTex: texture_2d<f32>;
@group(0) @binding(21) var geomNormTex: texture_2d<f32>; // V27 precomputed in Pass 0 -> eliminates 5x rgba32float VRAM reads/px!

@group(0) @binding(25) var traceJobs: texture_2d<u32>;
@group(0) @binding(26) var previousIndirect: texture_2d<f32>;
@group(0) @binding(27) var previousDirect: texture_2d<f32>;
@group(0) @binding(28) var previousSpecular: texture_2d<f32>;

fn traceJob(id: vec2<u32>, parity: u32) -> vec3<u32> {
  // Bit 10 queues fresh traces independently of temporal reuse.
  if ((params.counts2.z & 0x30000u) != 0u || (params.lightMotion.x & 1024u) != 0u) {
    let entry = textureLoad(traceJobs, vec2<i32>(i32(id.x * 2u + parity), i32(id.y)), 0).xy;
    cedarBonus=entry.y==0x80000002u || entry.y==0x80000003u;
       loomSingle=entry.y==0x80000001u || entry.y==0x80000003u;return vec3<u32>(entry.x & 65535u, entry.x >> 16u, select(entry.y,0u,loomSingle || cedarBonus));
  }
  return vec3<u32>(id.x * 2u + ((id.y ^ proposalParity(params.counts.z) ^ parity) & 1u), id.y, 0u);
}

// Forward the selected reservoir separately from the already denoised
// irradiance. No historical sample enters the fresh spatial candidate pool.
fn carryDiffuse(job: vec3<u32>) {
  let index = (job.z & 0x3fffffffu) - 1u;
  let prev = vec2<i32>(i32(index % params.dims.x), i32(index / params.dims.x));
  let held = textureLoad(previousIndirect, prev, 0).xyz;
  let tag = select(-1.0, -2.0, (job.z & 0x40000000u) != 0u);
  var res: GiReservoir;
  res.hitPosW = vec4<f32>(f32(index), 0.0, 0.0, -1.0);
  writeCandidate(job.y * params.dims.x + job.x,res);
  textureStore(rawEmiNeeOut, vec2<i32>(job.xy), vec4<f32>(held, tag));
}

fn carryLighting(job: vec3<u32>) {
  let p = vec2<i32>(job.xy);
  let index = (job.z & 0x3fffffffu) - 1u;
  let q = vec2<i32>(i32(index % params.dims.x), i32(index / params.dims.x));
  carryDiffuse(job);
  textureStore(rawDirectOut, p, vec4<f32>(textureLoad(previousDirect, select(q,p,qr_visibilityPass), 0).xyz, -1.0));
  textureStore(rawSpecOut, p, textureLoad(previousSpecular, q, 0));
}

fn calcLuma(c: vec3<f32>) -> f32 {
  return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// V28/V29 Conservative Architectural Single-Window Aperture + Exact Window Portal Importance Sampling:
//   - Rejects interior HDRI & directional sun shadow rays that physically hit solid room walls/ceiling BEFORE BVH4!
//   - Computes exact solid-angle portal PDF for unbiased MIS window importance sampling (cool sky + sunlit courtyard bounce!)
fn isInsideApertureRoom(p: vec3<f32>) -> bool {
  if (params.apertureRoomMin.w < 0.5) { return false; }
  let rMin = params.apertureRoomMin.xyz;
  let rMax = params.apertureRoomMax.xyz;
  return p.x >= rMin.x && p.x <= rMax.x &&
         p.y >= rMin.y && p.y <= rMax.y &&
         p.z >= rMin.z && p.z <= rMax.z;
}

fn evalPortalPdf(origin: vec3<f32>, dir: vec3<f32>) -> f32 {
  if (!isInsideApertureRoom(origin) || dir.x >= -1e-5) { return 0.0; }
  let tPlane = (params.apertureRoomMax.w - origin.x) / dir.x;
  if (tPlane <= 0.0) { return 0.0; }
  let hitY = origin.y + dir.y * tPlane;
  let hitZ = origin.z + dir.z * tPlane;
  let b = params.apertureBoundsYZ;
  if (hitY < b.x || hitY > b.y || hitZ < b.z || hitZ > b.w) { return 0.0; }
  let area = max((b.y - b.x) * (b.w - b.z), 1e-4);
  let cosPortal = -dir.x;
  return (tPlane * tPlane) / max(area * cosPortal, 1e-5);
}

fn canReachExterior(origin: vec3<f32>, dir: vec3<f32>) -> bool {
  if (!isInsideApertureRoom(origin)) { return true; }
  if (dir.x >= -1e-5) { return false; }
  let tPlane = (params.apertureRoomMax.w - origin.x) / dir.x;
  if (tPlane <= 0.0) { return false; }
  let hitY = origin.y + dir.y * tPlane;
  let hitZ = origin.z + dir.z * tPlane;
  let b = params.apertureBoundsYZ;
  return hitY >= b.x && hitY <= b.y && hitZ >= b.z && hitZ <= b.w;
}

fn evalEnvRadiance(dir: vec3<f32>, sunDir: vec3<f32>) -> vec3<f32> {
  if (params.tuning.w > 0.5) {
    let eUV = dirToEquirectUV(dir);
    return min(textureSampleLevel(envTex, envSampler, eUV, 0.0).rgb * max(params.skyColor.w, 0.002), vec3<f32>(48.0));
  }
  return evalPhysicalSky(dir, sunDir, params.skyColor.xyz, params.tuning.z);
}

// V14/V18 Exact GGX PMREM Mip Mapping (for un-sampled single-direction diffuse/rough fallback lookups!)
fn evalEnvRadianceRough(dir: vec3<f32>, sunDir: vec3<f32>, rgh: f32) -> vec3<f32> {
  if (params.tuning.w > 0.5) {
    let eUV = dirToEquirectUV(dir);
    let pmremLod = roughnessToPmremLod(rgh);
    return textureSampleLevel(envTex, envSampler, eUV, pmremLod).rgb * max(params.skyColor.w, 0.002);
  }
  return evalPhysicalSky(dir, sunDir, params.skyColor.xyz, params.tuning.z);
}

// V15.3 / V19 True Krivanek-Colbert Filtered Importance Sampling (FIS) Mip for VNDF-Sampled Specular Rays:
// Smooth/glossy lobes (r <= 0.28) stay in sharp mips [0..2] for crisp reflections; rough metallic lobes (r > 0.28)
// smoothly step up to roughnessToPmremLod(r * 0.65) so 60-deg bronze/iron cones kill 56x softbox fireflies without double-blur!
fn evalEnvRadianceFIS(dir: vec3<f32>, sunDir: vec3<f32>, rgh: f32) -> vec3<f32> {
  if (params.tuning.w > 0.5) {
    let eUV = dirToEquirectUV(dir);
    let baseFisLod = clamp(rgh * 2.4, 0.0, 1.8);
    let roughFisLod = roughnessToPmremLod(rgh * 0.50);
    let fisLod = mix(baseFisLod, max(baseFisLod, roughFisLod), smoothstep(0.36, 0.64, rgh));
    return textureSampleLevel(envTex, envSampler, eUV, fisLod).rgb * max(params.skyColor.w, 0.002);
  }
  return evalPhysicalSky(dir, sunDir, params.skyColor.xyz, params.tuning.z);
}

struct EnvSample {
  dir: vec3<f32>,
  pdf: f32,
  rad: vec3<f32>,
};

// V15.2 O(1) Vose Alias Table 2D Spherical HDRI Sampler:
// ONE single rgba32float textureLoad + ONE textureSampleLevel (replaces 20 binary-search stalls + duplicate envTex fetch + atan2/acos!)
fn sampleHdriAlias(u: vec2<f32>) -> EnvSample {
  let envW = max(u32(params.envCdfInfo.x + 0.5), 1u);
  let envH = max(u32(params.envCdfInfo.y + 0.5), 1u);
  let totalN = envW * envH;
  let idx = min(u32(u.x * f32(totalN)), totalN - 1u);
  let iy = idx / envW;
  let ix = idx - iy * envW;
  let entry = textureLoad(envCdfTex, vec2<i32>(i32(ix), i32(iy)), 0);
  let useSelf = u.y < entry.x;
  let picked = select(min(u32(entry.y + 0.5), totalN - 1u), idx, useSelf);
  let pdfOmega = select(entry.w, entry.z, useSelf);

  let row = picked / envW;
  let col = picked - row * envW;
  let uTex = (f32(col) + 0.5) / f32(envW);
  let vTex = (f32(row) + 0.5) / f32(envH);
  let phi = (uTex - 0.5) * TWO_PI;
  let theta = vTex * PI;
  let sinT = sin(theta);

  var s: EnvSample;
  s.dir = vec3<f32>(sinT * cos(phi), cos(theta), sinT * sin(phi));
  s.pdf = pdfOmega;
  s.rad = textureSampleLevel(envTex, envSampler, vec2<f32>(uTex, vTex), 0.0).rgb;
  return s;
}

fn sampleHitAlbedo(hit: HitInfo) -> vec3<f32> {
  if (hit.atlasIdx >= 0.0 && params.counts2.y > 0u) {
    let idx = min(u32(hit.atlasIdx + 0.5), 63u);
    let rect = params.atlasRects[idx];
    let u = fract(hit.uv.x);
    let vRaw = fract(hit.uv.y);
    let v = select(vRaw, 1.0 - vRaw, hit.flipY > 0.5);
    let atlasUV = rect.xy + vec2<f32>(u, v) * rect.zw;
    let texCol = textureSampleLevel(albedoAtlasTex, atlasSampler, atlasUV, 0.0).rgb;
    return hit.albedo * texCol;
  }
  return hit.albedo;
}

// 1 = visible, 0 = blocked, 2 = a glass blocker that needs transmittance.
// The glass pass consumes 2 before denoising. The first opaque intersection
// anywhere on a straight shadow segment is sufficient to reject the light.

struct SignedSlabs {planes:array<vec4f,6>, slotInfo:vec4u}
fn orderSlabs(inv:vec3f)->vec3u{
  return select(vec3u(0,1,2),vec3u(3,4,5),inv<vec3f(0));
}
fn slabEntry(node:u32,neg:vec3f,inv:vec3f,t0:f32,t1:f32)->vec4f {
   let contact=orderSlabs(inv);
   let away=vec3u(3,5,7)-contact;
   let x=fma(bvhNodes[node].planes[contact.x],vec4f(inv.x),vec4f(neg.x));
   let y=fma(bvhNodes[node].planes[contact.y],vec4f(inv.y),vec4f(neg.y));
   let z=fma(bvhNodes[node].planes[contact.z],vec4f(inv.z),vec4f(neg.z));
   let u=fma(bvhNodes[node].planes[away.x],vec4f(inv.x),vec4f(neg.x));
   let v=fma(bvhNodes[node].planes[away.y],vec4f(inv.y),vec4f(neg.y));
   let w=fma(bvhNodes[node].planes[away.z],vec4f(inv.z),vec4f(neg.z));
   let start=max(max(x,y),max(z,vec4f(t0)));
   let end=min(min(u,v),min(w,vec4f(t1)));
   return select(vec4f(1e30),start,(start<=end)&(bvhNodes[node].slotInfo!=vec4u(0u)));
}
fn shadowProbe(orig: vec3<f32>, dir: vec3<f32>, tMin: f32, tMax: f32) -> f32 {
  if (!(dot(dir, dir) > 1e-12) || !(dot(orig, orig) >= 0.0) || !(tMax > tMin)) { return 1.0; }
  let invDirW = safeInvDir(dir);
  let numInst = min(max(params.counts2.w, 1u), 16u);

  // With opaque geometry, a shell hit can avoid testing movable bounds.
  var visits=0u;
  let startShell=qr_deferVisits && (params.counts2.z&1u)==0u && params.instances[0].aabbMaxActive.w>=.5;
  if(qr_instMask && !startShell){visits=instanceMask(orig,invDirW,dir,0.,tMin,tMax,0u,numInst,false);}
  for (var ii = 0u; ii < numInst; ii = ii + 1u) {
    var instIdx = numInst - 1u - ii;
    if(startShell && ii==0u){
      instIdx=0u;
    }else if(qr_instMask){
      if(startShell && ii==1u){
        visits=instanceMask(orig,invDirW,dir,0.,tMin,tMax,1u,numInst,false);
      }
      if(visits==0u){break;}
      instIdx=select(firstLeadingBit(visits),0u,qr_frontRay && (params.counts2.z&1u)==0u && (visits&1u)!=0u);
      visits^=1u<<instIdx;
    }else if (params.instances[instIdx].aabbMaxActive.w < 0.5) { continue; }

    var rOrig = orig;
    var rDir = dir;
    var rInvDir = invDirW;
    if (instIdx > 0u) {
      if(!qr_instMask){
        let dInst = intersectAABB(
          orig,
          invDirW,
          tMin,
          tMax,
          params.instances[instIdx].aabbMinRoot.xyz,
          params.instances[instIdx].aabbMaxActive.xyz
        );
        if (dInst >= tMax || dInst >= 1e29) { continue; }
      }
      let im = params.instances[instIdx].invMatrix;
      rOrig = (im * vec4<f32>(orig, 1.0)).xyz;
      rDir = (im * vec4<f32>(dir, 0.0)).xyz;
      rInvDir = safeInvDir(rDir);
    }

    let rNegOrigInv = -rOrig * rInvDir;
    var sp = 0;
    var nodeMeta = bitcast<u32>(params.instances[instIdx].aabbMinRoot.w);

    loop {
      if ((nodeMeta >> 24u) == 0u) {
        // V28 4-Wide SoA BVH4 0/1-Child Hit-Mask Fast Path (66-79% of node visits skip 5-swap sort & stack write!)
        let childMeta=bvhNodes[nodeMeta].slotInfo;
        let d4 = slabEntry(nodeMeta,rNegOrigInv,rInvDir,tMin,tMax);
        let h0 = d4.x < 1e29;
        let h1 = d4.y < 1e29;
        let h2 = d4.z < 1e29;
        let h3 = d4.w < 1e29;
        let hitMask = select(0u, 1u, h0) | select(0u, 2u, h1) | select(0u, 4u, h2) | select(0u, 8u, h3);
        if (hitMask == 0u) {
          if (sp == 0) { break; }
          sp = sp - 1;
          nodeMeta = traversalStack[traversalIndex(sp)];
        } else {
          // A visibility ray can stop at any opaque hit. Visit the first
          // occupied child, push the others without sorting four distances.
          if (h3 && (hitMask & 7u) != 0u && sp < 32) { traversalStack[traversalIndex(sp)] = childMeta.w; sp++; }
          if (h2 && (hitMask & 3u) != 0u && sp < 32) { traversalStack[traversalIndex(sp)] = childMeta.z; sp++; }
          if (h1 && h0 && sp < 32) { traversalStack[traversalIndex(sp)] = childMeta.y; sp++; }
          nodeMeta = select(select(childMeta.w, childMeta.z, h2),
                            select(childMeta.y, childMeta.x, h0), h0 || h1);

        }
        // When this lane already selected a leaf, consume it immediately.
        // The first hit in traversal order still decides glass vs opaque.
        if (!qr_fused) { continue; }
      }
      let triCount = nodeMeta >> 24u;
      if (triCount > 0u) {
        let firstTri = nodeMeta & 0x00ffffffu;
        // Prefer the first hit in a pair, even for mixed glass/opaque
        // leaves. Repeat the last index at odd lengths to stay in bounds.
        let a=triGeom[firstTri];
        let b=triGeom[firstTri+triCount-1u];
        let ha=intersectTriangle(rOrig,rDir,a,tMin,tMax,1e-9).hit;
        let hb=intersectTriangle(rOrig,rDir,b,tMin,tMax,1e-9).hit;
        if(ha|hb){return select(0.,2.,select(b.e2.w,a.e2.w,ha)>.05);}
        if (sp == 0) { break; }
        sp = sp - 1;
        nodeMeta = traversalStack[traversalIndex(sp)];
      }
    }
  }
  return 1.0;
}

fn traceAnyHit(orig: vec3<f32>, dir: vec3<f32>, tMin: f32, tMax: f32) -> bool {
  return shadowProbe(orig, dir, tMin, tMax) != 1.0;
}

fn traceClosestHit(orig: vec3<f32>, dir: vec3<f32>, tMin: f32, tMaxIn: f32) -> HitInfo {
  var emptyInfo: HitInfo;
  emptyInfo.hit = false;
  emptyInfo.t = tMaxIn;
  if (!(dot(dir, dir) > 1e-12) || !(dot(orig, orig) >= 0.0) || !(tMaxIn > tMin)) { return emptyInfo; }
  let invDirW = safeInvDir(dir);
  let numInst = min(max(params.counts2.w, 1u), 16u);
  var bestT = tMaxIn;
  var bestTri = 0u;
  var bestInst = 0u;
  var bestU = 0.0;
  var bestV = 0.0;
  var didHit = false;

  // Shell-first walkers test the movable bounds against the updated bestT.
  var visits=0u;
  let startShell=qr_deferVisits && (params.counts2.z&1u)==0u && params.instances[0].aabbMaxActive.w>=.5;
  if(qr_instMask && !startShell){visits=instanceMask(orig,invDirW,dir,0.,tMin,tMaxIn,0u,numInst,false);}
  // Fuse lets each lane advance across the remaining instances as soon
  // as its stack empties. The reference modes finish one instance per
  // outer iteration. Both consume the same mask in the same order.
  var cursor=0u;
  loop {
    let limit=select(cursor+1u,numInst,qr_fused);
    var next=true;
    var sp=0;
    var nodeMeta=0u;
    var instIdx=0u;
    var rOrig=orig;
    var rDir=dir;
    var rInvDir=invDirW;
    var rNegOrigInv= -rOrig*rInvDir;
    loop {
      if(next){
        if(cursor>=limit){break;}
        let ii=cursor;
        cursor++;
        instIdx = numInst - 1u - ii;
        if(startShell && ii==0u){
          instIdx=0u;
        }else if(qr_instMask){
          if(startShell && ii==1u){
            visits=instanceMask(orig,invDirW,dir,0.,tMin,bestT,1u,numInst,false);
          }
          if(visits==0u){cursor=numInst;break;}
          instIdx=select(firstLeadingBit(visits),0u,qr_frontRay && (params.counts2.z&1u)==0u && (visits&1u)!=0u);
          visits^=1u<<instIdx;
        }else if (params.instances[instIdx].aabbMaxActive.w < 0.5) { continue; }

        rOrig = orig;
        rDir = dir;
        rInvDir = invDirW;
        if (instIdx > 0u) {
          if(!qr_instMask || (!startShell && bestT<tMaxIn)){
            let dInst = intersectAABB(
              orig,
              invDirW,
              tMin,
              bestT,
              params.instances[instIdx].aabbMinRoot.xyz,
              params.instances[instIdx].aabbMaxActive.xyz
            );
            if (dInst >= bestT) { continue; }
          }
          let im = params.instances[instIdx].invMatrix;
          rOrig = (im * vec4<f32>(orig, 1.0)).xyz;
          rDir = (im * vec4<f32>(dir, 0.0)).xyz;
          rInvDir = safeInvDir(rDir);
        }

        rNegOrigInv = -rOrig * rInvDir;
        sp = 0;
        nodeMeta = bitcast<u32>(params.instances[instIdx].aabbMinRoot.w);
        next=false;
      }
      // Resolve a leaf in the iteration that selected it.
      if ((nodeMeta >> 24u) == 0u) {
        // V28 4-Wide SoA BVH4 0/1-Child Hit-Mask Fast Path (66-79% of node visits skip 5-swap sort & stack write!)
        let childMeta=bvhNodes[nodeMeta].slotInfo;
        let d4 = slabEntry(nodeMeta,rNegOrigInv,rInvDir,tMin,bestT);
        let thresh = min(bestT, 1e29);
        let h0 = d4.x < thresh;
        let h1 = d4.y < thresh;
        let h2 = d4.z < thresh;
        let h3 = d4.w < thresh;
        let hitMask = select(0u, 1u, h0) | select(0u, 2u, h1) | select(0u, 4u, h2) | select(0u, 8u, h3);
        if (hitMask == 0u) {
          if (sp == 0) { next=true; continue; }
          sp = sp - 1;
          nodeMeta = traversalStack[traversalIndex(sp)];
        } else if ((hitMask & (hitMask - 1u)) == 0u) {
          nodeMeta = select(
            select(childMeta.z, childMeta.w, h3),
            select(childMeta.x, childMeta.y, h1),
            h0 || h1
          );
        } else {
        // begin pace-12 order
          if (qr_fastPath) {
            // Same five comparisons (01,23)(02,13)(12) and tie order.
            let d = select(vec4f(1e30), d4, d4 < vec4f(thresh));
            let m = childMeta;
            let flipPair = d.xz > d.yw;
            let a = min(d.xz, d.yw);
            let b = max(d.xz, d.yw);
            let ma = select(m.xz, m.yw, flipPair);
            let mb = select(m.yw, m.xz, flipPair);
            let swapA = a.x > a.y;
            let swapB = b.x > b.y;
            let second = min(b.x, b.y);
            let third = max(a.x, a.y);
            let mSecond = select(mb.x, mb.y, swapB);
            let mThird = select(ma.y, ma.x, swapA);
            let flipMid = second > third;
            if (max(b.x, b.y) < 1e29 && sp < 32) {
              traversalStack[traversalIndex(sp)] = select(mb.y, mb.x, swapB);
              sp++;
            }
            if (max(second, third) < 1e29 && sp < 32) {
              traversalStack[traversalIndex(sp)] = select(mThird, mSecond, flipMid);
              sp++;
            }
            if (min(second, third) < 1e29 && sp < 32) {
              traversalStack[traversalIndex(sp)] = select(mSecond, mThird, flipMid);
              sp++;
            }
            nodeMeta = select(ma.x, ma.y, swapA);
          } else {
            var d0 = select(1e30, d4.x, h0); var m0 = childMeta.x;
            var d1 = select(1e30, d4.y, h1); var m1 = childMeta.y;
            var d2 = select(1e30, d4.z, h2); var m2 = childMeta.z;
            var d3 = select(1e30, d4.w, h3); var m3 = childMeta.w;
            if (d0 > d1) { let td = d0; d0 = d1; d1 = td; let tm = m0; m0 = m1; m1 = tm; }
            if (d2 > d3) { let td = d2; d2 = d3; d3 = td; let tm = m2; m2 = m3; m3 = tm; }
            if (d0 > d2) { let td = d0; d0 = d2; d2 = td; let tm = m0; m0 = m2; m2 = tm; }
            if (d1 > d3) { let td = d1; d1 = d3; d3 = td; let tm = m1; m1 = m3; m3 = tm; }
            if (d1 > d2) { let td = d1; d1 = d2; d2 = td; let tm = m1; m1 = m2; m2 = tm; }
            if (d3 < 1e29 && sp < 32) { traversalStack[traversalIndex(sp)] = m3; sp = sp + 1; }
            if (d2 < 1e29 && sp < 32) { traversalStack[traversalIndex(sp)] = m2; sp = sp + 1; }
            if (d1 < 1e29 && sp < 32) { traversalStack[traversalIndex(sp)] = m1; sp = sp + 1; }
            nodeMeta = m0;
          }
        // end pace-12 order
        }
        if (!qr_fused) { continue; }
      }
      let triCount = nodeMeta >> 24u;
      if (triCount > 0u) {
        let firstTri = nodeMeta & 0x00ffffffu;
        // begin pace-12 pairs
        if (qr_fastPath) {
          // The two tests see the same upper limit, so neither waits for
          // the other. A short last pair reads the same primitive twice.
          // Strict ordering keeps the first accepted primitive on a tie,
          // including ties across pairs and the end of an odd-sized leaf.
          {let i=0u;
            let left = firstTri + i;
            let right = firstTri + min(i + 1u, triCount - 1u);
            let a = triGeom[left];
            let b = triGeom[right];
            let ta = intersectTriangle(rOrig, rDir, a, tMin, bestT, 1e-9);
            let tb = intersectTriangle(rOrig, rDir, b, tMin, bestT, 1e-9);
            let takeRight = tb.hit & (!ta.hit | (tb.t < ta.t));
            if (ta.hit | tb.hit) {
              bestT = select(ta.t, tb.t, takeRight);
              bestTri = select(left, right, takeRight);
              bestInst = instIdx;
              bestU = select(ta.u, tb.u, takeRight);
              bestV = select(ta.v, tb.v, takeRight);
              didHit = true;
            }
          }
        } else {
          for (var i = 0u; i < triCount; i = i + 1u) {
            let tid = firstTri + i;
            let tg = triGeom[tid];
            let tri = intersectTriangle(rOrig, rDir, tg, tMin, bestT, 1e-9);
            if (tri.hit) {
              bestT = tri.t;
              bestTri = tid;
              bestInst = instIdx;
              bestU = tri.u;
              bestV = tri.v;
              didHit = true;
            }
          }
        }
        // end pace-12 pairs
        if (sp == 0) { next=true; continue; }
        sp = sp - 1;
        nodeMeta = traversalStack[traversalIndex(sp)];
      }
    }
    // The compile-time exit keeps a second loop out of the fused shader.
    if(qr_fused || cursor>=numInst){break;}
  }

  var info: HitInfo;
  info.hit = didHit;
  info.t = bestT;
  info.triIdx = bestTri;
  if (didHit) {
    let ts = triShade[bestTri];
    info.pos = orig + dir * bestT;
    let geomNLocal = ts.normalRgh.xyz;
    let smoothNLocal = interpolateTriNormal(ts, bestU, bestV);
    var geomN: vec3<f32>;
    var smoothN: vec3<f32>;
    if (bestInst > 0u) {
      let im = params.instances[bestInst].invMatrix;
      geomN = normalize(vec3<f32>(
        dot(im[0].xyz, geomNLocal),
        dot(im[1].xyz, geomNLocal),
        dot(im[2].xyz, geomNLocal)
      ));
      smoothN = normalize(vec3<f32>(
        dot(im[0].xyz, smoothNLocal),
        dot(im[1].xyz, smoothNLocal),
        dot(im[2].xyz, smoothNLocal)
      ));
    } else {
      geomN = normalize(geomNLocal);
      smoothN = normalize(smoothNLocal);
    }
    if (dot(smoothN, geomN) < 0.0) { smoothN = -smoothN; }
    let front = dot(geomN, dir) < 0.0;
    info.isFrontFace = front;
    info.normal = select(-smoothN, smoothN, front);
    info.geomNormal = select(-geomN, geomN, front);
    let surfaceId = u32(abs(ts.vNormPack.w));
    info.materialId = surfaceId & 255u;
    info.objectId = surfaceId >> 8u;
    info.instanceId = bestInst;
    info.roughness = ts.normalRgh.w;
    info.albedo = ts.albedoMet.xyz;
    info.metalness = ts.albedoMet.w;
    info.emissive = ts.emissiveTrans.xyz;
    let w0 = max(0.0, 1.0 - bestU - bestV);
    info.uv = ts.uv01.xy * w0 + ts.uv01.zw * bestU + ts.uv2Meta.xy * bestV;
    info.atlasIdx = ts.uv2Meta.z;
    info.flipY = ts.uv2Meta.w;
    info.transmission = ts.emissiveTrans.w;
    if(info.transmission>.05 && (u32(hitMaterials[info.materialId].tintFlags.w)&16u)!=0u){
      let v=hitMaterials[info.materialId].factors;
      var coverage=1.;
      if(info.atlasIdx>=0.){
        let tile=params.atlasRects[min(63u,u32(info.atlasIdx))];
        let xy=vec2f(surfaceWrap(info.uv.x,v.x),surfaceWrap(info.uv.y,select(v.y,-v.y,info.flipY>0.)));
        let halfPixel=.5/vec2f(textureDimensions(albedoAtlasTex,0));
        let coord=clamp(tile.xy+tile.zw*xy,tile.xy+halfPixel,tile.xy+tile.zw-halfPixel);
        coverage=textureSampleLevel(albedoAtlasTex,atlasSampler,coord,0.).a;
      }
      info.transmission=clamp(1.-v.z*coverage,0.,1.);
      // Nearly opaque ray hits retain the original color.
      if(info.transmission>.05){info.atlasIdx=-1.;}
    }
    if (info.transmission > 0.05) {
      let tgBest = triGeom[bestTri];
      info.ior = tgBest.v0.w;
      info.attenuationDist = tgBest.e1.w;
      let medium = hitMaterials[info.materialId].absorptionThin;
      info.attenuationColor = medium.rgb;
      info.thinWall = medium.w > 0.5;
      if (info.materialId != 0u) { info.albedo = hitMaterials[info.materialId].tintFlags.rgb; }
    }
  }
  return info;
}

fn queryGaussianCache(pos: vec3<f32>, normal: vec3<f32>) -> vec4<f32> {
  let cellSize = params.cameraPos.w;
  let invCell = 1.0 / cellSize;
  let cell = vec3<i32>(floor(pos * invCell));
  let nb = normalBucket6(normal);
  let bucket = hashCell4(cell, nb, params.counts.y);
  let bucketInfo = hashMeta[bucket];
  let offset = bucketInfo.x;
  let count = min(bucketInfo.y, 24u);

  var radSum = vec3<f32>(0.0);
  var wSum = 0.0;
  let inv2Sig2 = 1.0 / max(2.0 * cellSize * cellSize * 0.45, 1e-4);

  for (var i = 0u; i < count; i = i + 1u) {
    let g = gaussians[hashIndices[offset + i]];
    if (dot(g.emissiveId.xyz, g.emissiveId.xyz) > 0.02) { continue; }
    let gNorm = g.normalRgh.xyz;
    let ndot = dot(normal, gNorm);
    if (ndot < 0.55) { continue; }
    let delta = g.posArea.xyz - pos;
    let planeDist = abs(dot(delta, normal));
    if (planeDist > cellSize * 0.30) { continue; }
    let d2 = dot(delta, delta);
    let w = exp(-d2 * inv2Sig2) * (ndot * ndot);
    radSum = radSum + g.radCount.xyz * w;
    wSum = wSum + w;
  }

  if (wSum > 1e-5) {
    return vec4<f32>(radSum / wSum, min(wSum, 1.0));
  }
  return vec4<f32>(0.0);
}

// Albedo-demodulated surfel cache irradiance (E_direct/PI + E_indirect) so textured surfaces seen through
// glass refractions & mirror reflections retain 100% razor-sharp texture detail in both lit and shadowed areas!
fn queryGaussianCacheIrrad(pos: vec3<f32>, normal: vec3<f32>) -> vec4<f32> {
  let cellSize = params.cameraPos.w;
  let invCell = 1.0 / cellSize;
  let cell = vec3<i32>(floor(pos * invCell));
  let nb = normalBucket6(normal);
  let bucket = hashCell4(cell, nb, params.counts.y);
  let bucketInfo = hashMeta[bucket];
  let offset = bucketInfo.x;
  let count = min(bucketInfo.y, 24u);

  var irradSum = vec3<f32>(0.0);
  var wSum = 0.0;
  let inv2Sig2 = 1.0 / max(2.0 * cellSize * cellSize * 0.45, 1e-4);

  for (var i = 0u; i < count; i = i + 1u) {
    let g = gaussians[hashIndices[offset + i]];
    if (dot(g.emissiveId.xyz, g.emissiveId.xyz) > 0.02) { continue; }
    let gNorm = g.normalRgh.xyz;
    let ndot = dot(normal, gNorm);
    if (ndot < 0.55) { continue; }
    let delta = g.posArea.xyz - pos;
    let planeDist = abs(dot(delta, normal));
    if (planeDist > cellSize * 0.30) { continue; }
    let gDiffAlb = g.albedoMet.xyz * (1.0 - g.albedoMet.w);
    if (max(gDiffAlb.r, max(gDiffAlb.g, gDiffAlb.b)) < 0.03) { continue; }
    let d2 = dot(delta, delta);
    let w = exp(-d2 * inv2Sig2) * (ndot * ndot);
    let nonEmiRad = max(g.radCount.xyz - g.emissiveId.xyz, vec3<f32>(0.0));
    let gIrrad = min(nonEmiRad / max(gDiffAlb, vec3<f32>(0.04)), vec3<f32>(16.0));
    irradSum = irradSum + gIrrad * w;
    wSum = wSum + w;
  }

  if (wSum > 1e-5) {
    return vec4<f32>(irradSum / wSum, min(wSum, 1.0));
  }
  return vec4<f32>(0.0);
}

// Surfel L1-SH dominant incoming light direction query for unbiased 50/50 MIS GI guiding
struct Guide { lobe:vec4f, sheltered:bool, window:vec4f }
fn loadSkyMoment(id:u32)->vec4f{
  let words=hashMeta[params.counts.y+1u+53u*id];
  return vec4f(unpack2x16float(words.x),unpack2x16float(words.y));
}
fn skyCone(moment:vec4f)->vec4f{
  if(moment.w<.001){return vec4f(0.);}
  let avg=moment.xyz/moment.w;
  let r=length(avg);
  if(r<.68){return vec4f(0.);}
  // 1-cos(theta) gives a cap density per unit solid angle. Include
  // some slack for sparse links, movement and partial occluders.
  let width=clamp(max(3.6*(1.-r),1.7*moment.w),.060,.92);
  return vec4f(avg/r,width);
}
fn windowProbability(cone:vec4f,dir:vec3f)->f32{
  return select(0.,1./(TWO_PI*cone.w),dot(dir,cone.xyz)>=1.-cone.w);
}
fn sampleWindow(cone:vec4f,uv:vec2f)->EnvSample{
  let z=1.-cone.w*uv.x;
  let phi=TWO_PI*uv.y;
  let xy=sqrt(max(0.,1.-z*z))*vec2f(cos(phi),sin(phi));
  let d=normalize(buildTBN(cone.xyz)*vec3f(xy,z));
  var q:EnvSample;
  q.dir=d;
  q.pdf=1./(TWO_PI*cone.w);
  q.rad=textureSampleLevel(envTex,envSampler,dirToEquirectUV(d),1.).rgb;
  return q;
}
fn queryGaussianGuideDir(pos: vec3<f32>, normal: vec3<f32>,slot:u32) -> Guide {
  let cellSize = params.cameraPos.w;
  let invCell = 1.0 / cellSize;
  let cell = vec3<i32>(floor(pos * invCell));
  let nb = normalBucket6(normal);
  let bucket = hashCell4(cell, nb, params.counts.y);
  let bucketInfo = hashMeta[bucket];
  let offset = bucketInfo.x;
  let count = min(bucketInfo.y, 24u);

  var dirSum = vec3<f32>(0.0);
  var sky=false;
  var skySum=vec4f(0.);
  var skyWeight=0.;
  let skyEnabled=qr_guidedSky && params.transBounds.z>0.;
  var support=0u;
  var wSum = 0.0;
  let inv2Sig2 = 1.0 / max(2.0 * cellSize * cellSize * 0.45, 1e-4);

  for (var i = 0u; i < count; i = i + 1u) {
    let g = gaussians[hashIndices[offset + i]];
    if (dot(g.emissiveId.xyz, g.emissiveId.xyz) > 0.02) { continue; }
    let gNorm = g.normalRgh.xyz;
    let ndot = dot(normal, gNorm);
    if (ndot < 0.55) { continue; }
    let delta = g.posArea.xyz - pos;
    let planeDist = abs(dot(delta, normal));
    if (planeDist > cellSize * 0.30) { continue; }
    let d2 = dot(delta, delta);
    let w = exp(-d2 * inv2Sig2) * (ndot * ndot);
    let svW = clamp(g.bitangSv.w, 0.0, 1.0);
    dirSum = dirSum + g.bitangSv.xyz * (svW * w);
    wSum = wSum + w;
    if(skyEnabled && slot==0u && ndot>.90 && d2<cellSize*cellSize && planeDist<cellSize*.085){
      skyWeight+=w;
      skySum+=w*loadSkyMoment(hashIndices[offset+i]);
    }
    if(qr_worldSky && d2<cellSize*cellSize){
      sky=sky || g.indirectSu.w>0.0;
      if(ndot>.90 && planeDist<.085*cellSize){support++;}
    }
  }
  var cone=vec4f(0.);
  if(skyEnabled){
    if(slot>0u){cone=skyCone(mobileSkyMoment(pos,normal,slot));}
    else if(skyWeight>.01){cone=skyCone(skySum/skyWeight);}
  }
  // All nearby Gaussian light paths saw zero sky. This selects a proposal,
  // never a black result. A fresh ray can still discover sky on a new frame.
  let sheltered=qr_worldSky && !sky && support>=2u && params.transBounds.y>0.0;
  if (wSum > 1e-5) {
    let avgVec = dirSum / wSum;
    let dLen = length(avgVec);
    if (dLen > 1e-4) {
      return Guide(vec4<f32>(avgVec / dLen, clamp(dLen, 0.0, 1.0)),sheltered,cone);
    }
  }
  return Guide(vec4<f32>(normal, 0.0),sheltered,cone);
}

fn sampleEmissiveTriIdx(u: f32, numEmi: u32) -> u32 {
  var lo = 0u;
  var hi = numEmi - 1u;
  while (lo < hi) {
    let mid = (lo + hi) >> 1u;
    if (emissiveTris[mid].e1Cdf.w < u) {
      lo = mid + 1u;
    } else {
      hi = mid;
    }
  }
  return lo;
}

// At a secondary hit, only interpolate the diffuse bounce term.
// Direct shadows and albedo are resolved at the actual hit. A cache miss in
// an enclosed room must not introduce unoccluded sky radiance.
fn cachedBounce(pos: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
  let cellSize = params.cameraPos.w;
  let cell = vec3<i32>(floor(pos / cellSize));
  let bucket = hashCell4(cell, normalBucket6(normal), params.counts.y);
  let info = hashMeta[bucket];
  var sum = vec3<f32>(0.0);
  var mass = 0.0;
  for (var i = 0u; i < min(24u, info.y); i++) {
    let g = gaussians[hashIndices[info.x + i]];
    let n = dot(normal, g.normalRgh.xyz);
    let delta = (g.posArea.xyz - pos) / cellSize;
    let depth = abs(dot(delta, normal));
    if (n < 0.65 || depth > 0.4 || dot(g.emissiveId.xyz, g.emissiveId.xyz) > 0.02) { continue; }
    let weight = n * n * exp(-dot(delta, delta) - 8.0 * depth * depth);
    sum += g.indirectSu.xyz * weight;
    mass += weight;
  }
  // Fade out isolated matches near the edge of the cache footprint.
  return sum / max(0.18, mass);
}

// Keep the visible key direction and flux from the existing shadow query.
// Pure diffuse paths only consume the first field.
struct SecondaryLighting {
  diffuse: vec3<f32>,
  keyFlux: vec3<f32>,
  keyDir: vec3<f32>,
  otherFlux:vec3f,
};


fn twoBounce(footprint:bool,h:HitInfo,v:vec3f,tint:vec3f,rough:f32,L:SecondaryLighting,count:u32)->vec3f{
    let basis=buildTBN(h.normal);
    let sig=beamVariance(false,h,v,rough,basis);
    let a=h.roughness*h.roughness;
    let alpha=rough*rough;
    var rad=vec3f(0.);
    for(var i=0u;i<count;i++){
       let key=params.lights[i];
       let flux=select(L.otherFlux,L.keyFlux,i==0u);
       if(key.posType.w<0. || !any(flux>vec3f(0.))){continue;}
       let delta=select(key.posType.xyz-h.pos,key.posType.xyz,key.posType.w>=.5);
       let len=max(.01,length(delta));
       let d=delta/len;
       let radius=key.colorInt.w/select(len,1.,key.posType.w>=.5);
       let glint=beamGGX(basis,v,d,tint,a*a+.25*radius*radius+select(1.,0.25000,footprint)*(.012+alpha*alpha),select(1.75,0.90000,footprint)*sig);
       rad+=flux*glint;
    }
    return rad;
 }
 fn returnBeam(v:vec3f,n:vec3f,l:vec3f,nl:f32,r:f32,disk:f32,tint:vec3f)->vec3f{
  // GGX D times the correlated Smith visibility term. Convolve with
  // the emitter radius and the angular footprint of a transport sample.
  let nv=max(.001,dot(n,v));
  let h=normalize(v+l);
  let nh=clamp(dot(n,h),0.,1.);
  let vh=clamp(dot(v,h),0.,1.);
  let ht=1.-vh;
  let fresnel=mix(tint,vec3f(1.),ht*ht*ht*ht*ht);
  let a2=min(1.,r*r*r*r+.25*disk*disk+.18);
  let e=1.-nh*nh*(1.-a2);
  let g=nl*sqrt(a2+(1.-a2)*nv*nv)+nv*sqrt(a2+(1.-a2)*nl*nl);
  return fresnel*(INV_PI*a2*.5/max(1.e-8,e*e*g));
}
fn seenBeam(diffuseRatio:f32,v:vec3f, r:f32, tint:vec3f,hitPos: vec3<f32>, hitNorm: vec3<f32>, offsetNormal: vec3<f32>,
                            numLights: u32, unoccluded: u32, occluded: u32) -> vec3f {
  let origin = hitPos + offsetNormal * 0.0025;
  var result=vec3f(0.);
  for (var li = 0u; li < numLights; li++) {
    let L = params.lights[li];
    var maxT = 140.0;
    var flux = L.colorInt.xyz;
    var dir = L.posType.xyz;
    if (L.posType.w < 0.5) {
      let toL = L.posType.xyz - hitPos;
      let d2 = dot(toL, toL);
      let d = sqrt(max(d2, 1e-4));
      dir = toL / d;
      maxT = max(d - 0.015, 0.003);
      // Preserve the secondary-light near-field bound for small lamp interiors.
      flux /= max(d2, 0.28);
      if (L.posType.w < -0.5) { flux *= rectCosine(params.rects[li], dir); }
    } else {
      let lenL = length(dir);
      if (lenL < 1e-5) { continue; }
      dir /= lenL;
      if (!canReachExterior(origin, dir)) { continue; }
    }
    let ndl = dot(hitNorm, dir);
    if (ndl <= 0.001 || dot(offsetNormal, dir) <= 0.0 || !any(flux > vec3<f32>(0.0))) { continue; }
    let bit = 1u << li;
    if ((occluded & bit) != 0u || ((unoccluded & bit) == 0u && traceAnyHit(origin, dir, 0.002, maxT))) { continue; }
    let visible = flux * ndl;

    let disk=L.colorInt.w*select(1./(maxT+.015),1.,L.posType.w>.5);
    result+=visible*(returnBeam(v,hitNorm,dir,ndl,r,disk,tint)+tint*diffuseRatio);
  }
  return result;
}
fn evalDirectWithVisibility(hitPos: vec3<f32>, hitNorm: vec3<f32>, offsetNormal: vec3<f32>,
                            numLights: u32, unoccluded: u32, occluded: u32) -> SecondaryLighting {
  let origin = hitPos + offsetNormal * 0.0025;
  var result: SecondaryLighting;
  for (var li = 0u; li < numLights; li++) {
    let L = params.lights[li];
    var maxT = 140.0;
    var flux = L.colorInt.xyz;
    var dir = L.posType.xyz;
    if (L.posType.w < 0.5) {
      let toL = L.posType.xyz - hitPos;
      let d2 = dot(toL, toL);
      let d = sqrt(max(d2, 1e-4));
      dir = toL / d;
      maxT = max(d - 0.015, 0.003);
      // Preserve the secondary-light near-field bound for small lamp interiors.
      flux /= max(d2, 0.28);
      if (L.posType.w < -0.5) { flux *= rectCosine(params.rects[li], dir); }
    } else {
      let lenL = length(dir);
      if (lenL < 1e-5) { continue; }
      dir /= lenL;
      if (!canReachExterior(origin, dir)) { continue; }
    }
    let ndl = dot(hitNorm, dir);
    if (ndl <= 0.001 || dot(offsetNormal, dir) <= 0.0 || !any(flux > vec3<f32>(0.0))) { continue; }
    let bit = 1u << li;
    if ((occluded & bit) != 0u || ((unoccluded & bit) == 0u && traceAnyHit(origin, dir, 0.002, maxT))) { continue; }
    let visible = flux * ndl;
    result.diffuse += visible * INV_PI;
    if (li == 0u) {
      result.keyFlux = visible;
      result.keyDir = dir;
    }else if(li==1u){result.otherFlux=visible;
    }
  }
  return result;
}

fn evalDirectAtHitTextured(hitPos: vec3<f32>, hitNorm: vec3<f32>, hitAlbedo: vec3<f32>, hitMet: f32, numLights: u32) -> vec3<f32> {
  return evalDirectIrradAtHit(hitPos, hitNorm, hitNorm, numLights).diffuse * (hitAlbedo * (1.0 - hitMet));
}

fn shadeMobileDiffuse(sHit:HitInfo,numLights:u32)->vec3f{
  // A reflected rigid surface is absent from the static spatial hash.
  // Reuse its live indirect field through its compact BLAS triangle.
  let ids = mobileCandidates(sHit.triIdx,sHit.pos,sHit.instanceId,params.counts2.w);
  var mass = 0.0;
  var bounce = vec3f(0.0);
  for (var i = 0u; i < 4u; i++) {
    if (ids[i] == 0xffffffffu) { continue; }
    let g = gaussians[ids[i]];
    let w = mobileWeight(g, sHit.pos, sHit.geomNormal);
    bounce += w * g.indirectSu.xyz;
    mass += w;
  }
  // Use real light visibility even if no mobile anchor is compatible.
  // Only a confirmed ray miss can see the unobstructed environment.
  let light = evalDirectIrradAtHit(sHit.pos, sHit.normal, sHit.geomNormal, numLights);
  let diffuse = sampleHitAlbedo(sHit) * (1.0 - sHit.metalness);
  return (light.diffuse + bounce / max(mass, 1e-4)) * diffuse;
}

fn shadeTexturedHit(hit: HitInfo, numLights: u32, sunDir: vec3<f32>, incident: vec3<f32>) -> vec3<f32> {
   let lights=evalDirectIrradAtHit(hit.pos,hit.normal,hit.geomNormal,numLights);
   return blendDiffuse(hit,numLights,sunDir,incident,sampleHitAlbedo(hit),lights);
 }
 const opalMode=7u;
// The light subtends an angle at the reflection hit. Combine the half-angle
// of that source with the first lobe and the second surface slope distribution.
// Alpha is the GGX slope parameter (perceptual roughness squared).
// Linearize normalize(V+L) about the central reflected ray. At grazing
// angles the two axes of the projected footprint have very different widths.
fn meridianKey(n:vec3f,V:vec3f,L:vec3f,F0:vec3f,a:f32,width2:f32)->vec3f{
 let pair=V+L;
 let len2=max(.0025,dot(pair,pair));
 let h=pair*inverseSqrt(len2);
 let ndl=dot(n,L);
 let ndv=dot(n,V);
 let noh=dot(n,h);
 if(ndl<=0. || ndv<=0. || noh<=0.){return vec3f(0.);}
 // The long axis is normal to the plane of incidence. The in-plane axis
 // is shorter by V.H. Use a stable projection as the axes approach equality.
 let axis=cross(V,L);
 let transverse=dot(n,axis);
 let minor=min(1.,a*a+.25*width2);
 let major=min(1.,a*a+width2/len2);
 let p2=transverse*transverse/max(1.e-6,dot(axis,axis));
 let outOfPlane=cross(h,n);
 let sin2=dot(outOfPlane,outOfPlane);
 let slope2=(sin2-min(sin2,p2))/minor+min(sin2,p2)/major;
 let d=max(1.,slope2+noh*noh);
 let D=INV_PI*inverseSqrt(minor*major)/(d*d);
 // Use the original surface roughness for masking and shadowing.
 let ggxV=ndl*sqrt(ndv*ndv*(1.-a*a)+a*a);
 let ggxL=ndv*sqrt(ndl*ndl*(1.-a*a)+a*a);
 return D*fresnelSchlick(dot(V,h),F0)*(.5/max(ggxV+ggxL,1.e-5));
}

// Evaluate the local normal differential in world space at the secondary
// triangle. Transform gradients and normals as covectors for instancing.
fn facetSlope(hit:HitInfo)->mat3x3f{
 let ts=triShade[hit.triIdx];
 if(ts.vNormPack.w<=.5){return mat3x3f();}
 let a=decodeOctNormal(ts.vNormPack.x);
 let b=decodeOctNormal(ts.vNormPack.y)-a;
 let c=decodeOctNormal(ts.vNormPack.z)-a;
 if(dot(b,b)+dot(c,c)<1.e-9){return mat3x3f();}
 let tg=triGeom[hit.triIdx];
 let face=cross(tg.e1.xyz,tg.e2.xyz);
 let den=dot(face,face);
 if(den<1.e-24){return mat3x3f();}
 let du=cross(tg.e2.xyz,face)/den;
 let dv=cross(face,tg.e1.xyz)/den;
 var mt=mat3x3f(vec3f(1.,0.,0.),vec3f(0.,1.,0.),vec3f(0.,0.,1.));
 var p=hit.pos;
 if(hit.instanceId!=0u){
   let im=params.instances[hit.instanceId].invMatrix;
   mt=transpose(mat3x3f(im[0].xyz,im[1].xyz,im[2].xyz));
   p=(im*vec4f(p,1.)).xyz;
 }
 let q=p-tg.v0.xyz;
 let norm0=mt*(a+b*dot(du,q)+c*dot(dv,q));
 let len2=dot(norm0,norm0);
 if(len2<1.e-12){return mat3x3f();}
 let n=hit.normal;
 let inv=select(-1.,1.,dot(n,norm0)>=0.)*inverseSqrt(len2);
 let rawU=mt*b;
 let rawV=mt*c;
 let un=(rawU-n*dot(n,rawU))*inv;
 let vn=(rawV-n*dot(n,rawV))*inv;
 let gu=mt*du;
 let gv=mt*dv;
 return mat3x3f(un*gu.x+vn*gv.x,un*gu.y+vn*gv.y,un*gu.z+vn*gv.z);
}

fn facetTransport(hit:HitInfo,V:vec3f,L:vec3f,F0:vec3f,a:f32,omega:f32,alpha:f32,Q:vec3f,regular:vec3f)->vec3f{
 let J=facetSlope(hit);
 let n=hit.normal;
 let ndv=dot(n,V);
 let ndl=dot(n,L);
 let hl=length(V+L);
 if(ndl<=0. || hl<.14){return regular;}
 let H=(V+L)/hl;
 let plane=buildTBN(n);
 let radial=buildTBN(Q);
 // Two orthogonal perturbations of the first half vector, carried through
 // reflection and the hit plane. V points from hit to the first vertex.
 let inc=max(0.,-dot(V,Q));
 let rx=(2.*alpha)*(inc*radial[0]+dot(V,radial[0])*Q);
 let ry=(2.*alpha)*(inc*radial[1]+dot(V,radial[1])*Q);
 let g=hit.geomNormal/dot(V,hit.geomNormal);
 let dx=hit.t*(rx-V*dot(g,rx));
 let dy=hit.t*(ry-V*dot(g,ry));
 let ex=(rx-H*dot(H,rx))/hl+J*dx;
 let ey=(ry-H*dot(H,ry))/hl+J*dy;
 let p=plane[0];
 let q=plane[1];
 let u=vec2f(dot(p,ex),dot(p,ey));
 let v=vec2f(dot(q,ex),dot(q,ey));
 // The emitter's width is projected separately from both surfaces.
 let c=(p-H*dot(H,p))*(omega/hl);
 let d=(q-H*dot(H,q))*(omega/hl);
 let sx=c-L*dot(L,c);
 let sy=d-L*dot(L,d);
 let xx=a*a+dot(u,u)+dot(sx,sx);
 let yy=a*a+dot(v,v)+dot(sy,sy);
 let xy=dot(u,v)+dot(sx,sy);
 let det=xx*yy-xy*xy;
 if(det<=1.e-16 || max(xx,yy)>.5){return regular;}
 let h=vec2f(dot(p,H),dot(q,H));
 let z=dot(n,H);
 let f=max(1.,z*z+dot(h,vec2f(yy*h.x-xy*h.y,xx*h.y-xy*h.x))/det);
 let D=INV_PI*inverseSqrt(det)/(f*f);
 let gv=ndl*sqrt(ndv*ndv*(1.-a*a)+a*a);
 let gl=ndv*sqrt(ndl*ndl*(1.-a*a)+a*a);
 if(conicEnabled && max(abs(F0.r-F0.g),abs(F0.r-F0.b))<.001){
   let i=firstTangent(vec2i(1,0),Q);
   let j=firstTangent(vec2i(0,1),Q);
   if(i.confidence*j.confidence>0.){
     let u1=secondTangent(i,J,V,H,g,hl,hit.t);
     let v1=secondTangent(j,J,V,H,g,hl,hit.t);
     let x1=vec2f(dot(u1,p),dot(u1,q));
     let y1=vec2f(dot(v1,p),dot(v1,q));
     // Include the finite footprint of a display pixel. The normal slope
     // already accounts for part of this on the first bounce.
     let sxx=xx+(x1.x*x1.x+y1.x*y1.x)/12.;
     let syy=yy+(x1.y*x1.y+y1.y*y1.y)/12.;
     let sxy=xy+(x1.x*x1.y+y1.x*y1.y)/12.;
     let sd=max(1.e-16,sxx*syy-sxy*sxy);
     let U=vec3f(inverseSqrt(sxx),sxy/sxx,sqrt(sxx/sd));
     let z0=conicNorm(h,U);
     let zx=conicNorm(x1,U);
     let zy=conicNorm(y1,U);
     let peak=INV_PI*inverseSqrt(sd)*fresnelSchlick(dot(V,H),F0).r*(.5/max(gv+gl,1.e-5));
     let rate=dot(zx,zx)+dot(zy,zy);
     let support=1.-smoothstep(5.,13.,dot(z0,z0));
     let fraction=support*smoothstep(.003,.08,rate);
     if(fraction>0. && peak>0.){
       conicVec=vec3u(pack2x16float(z0),pack2x16float(zx),pack2x16float(zy));
       conicGain=peak*ndl*(1.-hit.metalness);
       conicShare=fraction;
     }
   }
 }
return D*fresnelSchlick(dot(V,H),F0)*(.5/max(gv+gl,1.e-5));
}

fn opalGGX(h:HitInfo,V:vec3f,L:vec3f,F0:vec3f,cone:vec4f,primary:vec3f)->vec3f {
 let src=params.lights[0];
 if(cone.w<=0. || src.posType.w< -0.5 || h.roughness>.55){
    return evalDirectGGX(h.normal,V,L,F0,h.roughness);
 }
 let reach=select(max(.001,length(src.posType.xyz-h.pos)),1.,src.posType.w>=.5);
 let omega=src.colorInt.w/reach;
 let a=max(.0025,h.roughness*h.roughness);
 // The secondary half vector is normalize(V+L). Its tangent derivative
 // grows in inverse proportion to the length before normalization.
 let central=normalize(cone.xyz);

 let regular=meridianKey(h.normal,central,L,F0,a,omega*omega+4.*cone.w*cone.w);
 if(src.posType.w<.5 || dot(primary,primary)<.5 || h.metalness>.12 || abs(h.transmission)>.01 || h.roughness>=.36){return regular;}
 let complement=dot(h.normal,central+L);
 let align=dot(reflect(-central,h.normal),L);
 if(complement<=.14 || align<.78 || dot(central,h.geomNormal)<.06 || dot(central,h.normal)<.06){return regular;}
 let curved=facetTransport(h,central,L,F0,a,omega,cone.w,primary,regular);
 let confidence=smoothstep(.78,.935,align)*(1.-smoothstep(.26,.36,h.roughness));
 conicShare*=confidence;
 return regular*(1.-confidence)+curved*(confidence-conicShare);
}
fn opalSlope(px:vec2u,N:vec3f,r:f32,alpha:f32)->f32 {
 // Approximate projected slope variance on the primary trace pixel.
 // Reject abrupt discontinuities in roughness and normal.
 let hi=vec2i(params.dims.zw)-1;
 let step=i32(params.counts.w);
 let p=min(hi,vec2i(px)*step);
 let u=textureLoad(worldNormTex,clamp(p+vec2i(step,0),vec2i(0),hi),0);
 let v=textureLoad(worldNormTex,clamp(p+vec2i(0,step),vec2i(0),hi),0);
 let d=vec2f(dot(u.xyz-N,u.xyz-N),dot(v.xyz-N,v.xyz-N));
 let w=(1.-smoothstep(vec2f(.01),vec2f(.09),d))*(1.-smoothstep(vec2f(.05),vec2f(.16),abs(vec2f(u.w,v.w)-r)));
 return sqrt(alpha*alpha+dot(d,w)/(12.*f32(step*step)));
}

fn blendDiffuse(hit:HitInfo,numLights:u32,sunDir:vec3f,incident:vec3f,albedo:vec3f,lights:SecondaryLighting)->vec3f{
  return opalShade(hit,numLights,sunDir,incident,albedo,lights,vec4f(0.),vec3f(0.));
}
fn opalShade(hit:HitInfo,numLights:u32,sunDir:vec3f,incident:vec3f,albedo:vec3f,lights:SecondaryLighting,cone:vec4f,primary:vec3f)->vec3f{
   let diffFactor=albedo*(1.-hit.metalness);
   let directHit = lights.diffuse * diffFactor;
  var diffuse = directHit;
  var hasCache = false;
  if (hit.atlasIdx >= 0.0 && params.counts2.y > 0u) {
    let cached = queryGaussianCacheIrrad(hit.pos, hit.normal);
    hasCache = cached.w > 0.02;
    if (hasCache) {
      let indShare = max(cached.rgb * diffFactor - directHit, vec3<f32>(0.0));
      diffuse += indShare * select(1.0, 0.85, numLights > 0u);
    }
  } else {
    let cached = queryGaussianCache(hit.pos, hit.normal);
    hasCache = cached.w > 0.02;
    if (hasCache) { diffuse = mix(cached.rgb, max(directHit, cached.rgb), 0.72); }
  }
  if (!hasCache && params.tuning.w > 0.5 && hit.metalness < 0.98 && !isInsideApertureRoom(hit.pos)) {
    diffuse += evalEnvRadianceRough(hit.normal, sunDir, 0.95) * (0.62 * diffFactor);
  }

  // Only the dielectric fraction needs this key reflection. The caller already
  // traces the conductor lobe. The cache contains diffuse illumination only.
  let ndv = -dot(hit.normal, incident);
  if (hit.metalness >= 0.95 || ndv <= 0.0 || !any(lights.keyFlux > vec3<f32>(0.0))) { return diffuse; }
  let f0 = surfaceDielectricF0(hit);
  let f = envBRDFApprox(f0, hit.roughness, ndv);
  var glint = opalGGX(hit,-incident,lights.keyDir,f0,cone,primary)*lights.keyFlux;
  if (params.lights[0].posType.w < -0.5) {
    // A center sample cannot reflect more energy than a hemisphere filled
    // with the panel's actual radiance, even for a near-mirror surface.
    let radiance = params.lights[0].colorInt.xyz * params.rects[0].u.w;
    glint = min(glint, f * radiance);
  }
  let keyDiffuse = min(diffuse, lights.keyFlux * INV_PI * diffFactor);
  return diffuse - f * keyDiffuse + glint * (1.0 - hit.metalness);
}

// Helper: trace a single analytical light's soft shadow visibility with Cycles 3.0 Chiang (2019) Shadow Terminator Offset!
// Eliminates blocky triangular self-shadowing artifacts on coarse low-poly curved meshes near the shadow terminator.
// Keep the receiver lift, portal test and shadow interval identical when
// the contact pass assigns the four directional samples to separate lanes.
fn directionalProbe(L: Light, worldNorm: vec3f, geomNorm: vec3f, origin: vec3f,
                    lDir: vec3f, minNdl: f32, isSSS: bool) -> f32 {
  let ndl = dot(worldNorm, lDir);
  if (ndl > minNdl && (qr_visibility || calcLuma(L.colorInt.xyz) * max(ndl, select(0.0, 0.22, isSSS)) > 0.001)) {
    let smoothLift = max(ndl - dot(geomNorm, lDir), 0.0);
    let termOrig = origin + worldNorm * min(smoothLift * 0.005, 0.003);
    if (!canReachExterior(termOrig, lDir)) { return 0.0; }
    let tStart = 0.0003 + min(smoothLift * 0.004, 0.003);
    return shadowProbe(termOrig, lDir, tStart, 140.0);
  }
  return 0.0;
}

fn traceSingleLightShadowSample(
  li: u32,
  worldPos: vec3<f32>,
  worldNorm: vec3<f32>,
  geomNorm: vec3<f32>,
  origin: vec3<f32>,
  uShadow: vec2<f32>,
  isSSS: bool
) -> f32 {
  let L = params.lights[li];
  let minNdl = select(0.001, -0.02, isSSS);

  if (L.posType.w < 0.5) {
    var lPos = L.posType.xyz;
    if (L.posType.w < -0.5) { lPos = rectPosition(L, params.rects[li], uShadow); }
    let toL = sampleShadowVector(lPos - worldPos, L.colorInt.w, uShadow);
    let d2 = dot(toL, toL);
    let d = sqrt(max(d2, 1e-4));
    let lDir = toL / d;
    let ndl = dot(worldNorm, lDir);
    if (ndl > minNdl) {
      let lightFlux = L.colorInt.xyz / max(d2, 0.08);
      if (qr_visibility || calcLuma(lightFlux) * max(ndl, select(0.0, 0.22, isSSS)) > 0.0035) {
        let smoothLift = max(ndl - dot(geomNorm, lDir), 0.0);
        // V29/V52.2 Tight scale-aware terminator offset (3mm max, tStart=0.0003 -> zero concave-corner ray skip!)
        let termOrig = origin + worldNorm * min(smoothLift * 0.005, 0.003);
        let tStart = 0.0003 + min(smoothLift * 0.004, 0.003);
        return shadowProbe(termOrig, lDir, tStart, max(d - 0.001, tStart + 0.0001));
      }
    }
    // V52.1 Back-facing surfaces are physically in self-shadow (0.0), NEVER 1.0 unshadowed (kills bevel/corner shadow leaks!)
    return 0.0;
  } else {
    let lenL = length(L.posType.xyz);
    if (lenL > 1e-5) {
      let lDir = normalize(sampleShadowVector(L.posType.xyz / lenL, L.colorInt.w, uShadow));
      return directionalProbe(L, worldNorm, geomNorm, origin, lDir, minNdl, isSSS);
    }
    return 0.0;
  }
}

fn traceSingleLightShadow(
  casterBits:u32,
  li: u32,
  worldPos: vec3<f32>,
  worldNorm: vec3<f32>,
  geomNorm: vec3<f32>,
  origin: vec3<f32>,
  px: vec2<u32>,
  frame: u32,
  isSSS: bool
) -> f32 {
  // Keep the timed R2 sequence but distribute neighboring samples over
  // the rectangle. An odd determinant makes this mapping invertible
  // modulo 2048. Low spatial modes were minimized for the separable
  // wavelet footprint. No scene values enter the choice of generators.
  let dim=li*2u+1u;
  let stratified=qr_areaGuide && params.lights[li].posType.w< -0.5;
  let phase=pixelR2Sample(select(px,vec2u(qrScreenSeed,li),stratified),frame,dim);
  let uv=px.x*vec2u(1359u,1663u)+px.y*vec2u(362u,857u);
  let point=vec2f(uv&vec2u(2047u))*(1./2048.);
  let uShadow=select(phase,fract(point+phase),stratified);
  // On an edit, decorrelate adjacent visibility samples in angle as well
  // as radius. Unchanged emitters keep their accumulated visibility.
  // Sweep reserves the extra tap for continuous motion. Warm-up and
  // hard cuts already reset lighting and keep the original estimator.
  let translated=!qr_sweep && params.lightMotion.y!=0u;
  let editing=select((params.counts2.z&0x80000020u)==32u,params.lightMotion.z!=0u || translated,qr_continuous);
  let recovering=qr_recover && (params.lightMotion.w & (1u<<li))!=0u;
  var occluderChanged=qr_packed && (casterBits&(1u<<li))!=0u;
  if(!qr_packed && (params.counts2.z&0x80000000u)!=0u){
    if(qr_slabCast){occluderChanged=casterAt(worldPos,li);}
    else{occluderChanged=(casterMask(worldPos)&(1u<<li))!=0u;}
  }
  // The native sun pass already integrates coverage around changing
  // boundaries. A center sample on the half grid locates the transition.
  if((qr_motionFast||qr_streamCenter) && (params.counts2.z&0x800000u)!=0u && occluderChanged && !isSSS &&
     (params.counts2.z&1u)==0u && params.lights[li].posType.w>=0.5 &&
     (li<2u || params.counts.x==3u)){
    return traceSingleLightShadowSample(li,worldPos,worldNorm,geomNorm,origin,vec2f(0.0),false);
  }
  let changing=recovering || occluderChanged || (editing && (params.lightMotion.x & (1u<<li))==0u);
  if (qr_disk && changing && params.lights[li].colorInt.w>0.0 && params.lights[li].posType.w>=-0.5) {
    let spin=pcgHash((li*151u)^qrScreenSeed);
    let rotation=vec2f(vec2u(spin&65535u,spin>>16u))*(1.0/65536.0);
    let phase=fract(rotation+f32(frame&1023u)*vec2f(0.754877666,0.569840291));
    let p=vec2f(px&vec2u(63u));
    var uv=fract(phase+vec2f(dot(p,vec2f(0.3125,0.5625)),dot(p,vec2f(0.625,0.1875)))+(uShadow-0.5)*0.094);
    if(qr_mapDisk){uv=pairedDisk(px,frame,li,qrScreenSeed);}
    let a=traceSingleLightShadowSample(li,worldPos,worldNorm,geomNorm,origin,uv,isSSS);
    if(qr_soft){return a;}
    let b=traceSingleLightShadowSample(li,worldPos,worldNorm,geomNorm,origin,fract(uv+vec2f(0.0,0.5)),isSSS);
    // A probe result of 2 requests ordered transmission. Averaging it
    // with an ordinary hit loses the request (and could yield vis > 1).
    // Store both ternary outcomes as an exact half-float integer.
    if(qr_visibilityPass && (a>1.5 || b>1.5)){return 4.0+3.0*a+b;}
    if(qr_octet){
      var total=a+b;
      for(var k=1u;k<4u;k++){
        let tap=fract(uv+vec2f(f32(k)*0.25,f32(k)*0.375));
        total+=traceSingleLightShadowSample(li,worldPos,worldNorm,geomNorm,origin,tap,isSSS);
        total+=traceSingleLightShadowSample(li,worldPos,worldNorm,geomNorm,origin,fract(tap+vec2f(0.0,0.5)),isSSS);
      }
      return total*0.125;
    }
    if(!qr_quad){return (a+b)*0.5;}
    let c=traceSingleLightShadowSample(li,worldPos,worldNorm,geomNorm,origin,fract(uv+vec2f(0.5,0.25)),isSSS);
    let d=traceSingleLightShadowSample(li,worldPos,worldNorm,geomNorm,origin,fract(uv+vec2f(0.5,0.75)),isSSS);
    return (a+b+c+d)*0.25;
  }
  if (qr_highShadow) {
    var total = 0.0;
    for (var i=0u; i<16u; i++) {
      let u = vec2f((f32(i)+uShadow.x)/16.0,fract(uShadow.y+f32(i)*0.618033989));
      total += traceSingleLightShadowSample(li,worldPos,worldNorm,geomNorm,origin,u,isSSS);
    }
    return total/16.0;
  }
  return traceSingleLightShadowSample(li, worldPos, worldNorm, geomNorm, origin, uShadow, isSSS);
}

// Shared Section 1: Independent Per-Light RGB Shadow Channels + Adaptive Static/Moving Soft Shadows!
//   - numLights == 0: (1, 1, 1)
//   - numLights == 1: 1 crisp R2 blue-noise ray when lighting is static (SVGF averages 48 frames -> -75% shadow rays!);
//                     automatically upgrades to 4-tap Golden-Angle Vogel disk while lights/gobos move (zero penumbra shimmer!)
//   - numLights >= 2: even traces L0 -> R and weighted L2.. -> B (G = -1 sentinel); odd traces L1 -> G (R = -1, B = -1 sentinels)
fn evalAnalyticalShadowVisParity(
  casterBits:u32,
  worldPos: vec3<f32>,
  worldNorm: vec3<f32>,
  geomNorm: vec3<f32>,
  origin: vec3<f32>,
  px: vec2<u32>,
  frame: u32,
  numLights: u32,
  isEven: bool,
  isSSS: bool
) -> vec3<f32> {
  if (numLights == 0u) {
    return vec3<f32>(1.0);
  }

  if (numLights == 1u) {
    let isLightMoving = ((params.counts2.z >> 5u) & 1u) != 0u;
    if (!isLightMoving || params.lights[0].posType.w >= -0.5 || (params.counts2.z & 1u) != 0u) {
      let v1 = traceSingleLightShadow(casterBits,0u, worldPos, worldNorm, geomNorm, origin, px, frame, isSSS);
      return vec3<f32>(v1);
    }
    // Moving light/gobo: 4-tap stratified Golden-Angle Vogel disk -> zero comb/strobe flicker during continuous glide!
    let u0 = pixelR2Sample(px, frame, 1u);
    let ang0 = u0.x * TWO_PI;
    var visAcc = 0.0;
    for (var st = 0u; st < 4u; st = st + 1u) {
      let rV = (f32(st) + u0.y) * 0.25;
      let aV = fract((ang0 + f32(st) * 2.39996323) * (1.0 / TWO_PI));
      visAcc = visAcc + traceSingleLightShadowSample(0u, worldPos, worldNorm, geomNorm, origin, vec2<f32>(rV, aV), isSSS);
    }
    return vec3<f32>(visAcc * 0.25);
  }

  // V52.4 Always trace both primary lights (L0 -> R, L1 -> G) on EVERY pixel (even & odd)!
  // Eliminates 100% of checkerboard shadow reconstruction leaks & 1px bevel/molding dashing in all multi-light scenes!
  let visR = traceSingleLightShadow(casterBits,0u, worldPos, worldNorm, geomNorm, origin, px, frame, isSSS);
  let visG = traceSingleLightShadow(casterBits,1u, worldPos, worldNorm, geomNorm, origin, px, frame, isSSS);
  if (!isEven) {
    return vec3<f32>(visR, visG, select(1.0, -1.0, numLights >= 3u));
  }

  if (numLights == 3u) {
    return vec3<f32>(visR, visG, traceSingleLightShadow(casterBits,2u, worldPos, worldNorm, geomNorm, origin, px, frame, isSSS));
  }
  var visB = 1.0;
  if (numLights >= 3u) {
    var occVisSum = 0.0;
    var visWeightSum = 0.0;
    for (var li = 2u; li < numLights; li = li + 1u) {
      let L = params.lights[li];
      let uShadow = blueR2Sample(px, frame, li * 2u + 1u);
      if (L.posType.w < 0.5) {
        var lPos = L.posType.xyz;
        if (L.posType.w < -0.5) { lPos = rectPosition(L, params.rects[li], uShadow); }
        let toL = lPos - worldPos;
        let d2 = dot(toL, toL);
        let d = sqrt(max(d2, 1e-4));
        let lDir = toL / d;
        let ndl = dot(worldNorm, lDir);
        if (ndl > -0.02) {
          let lightFlux = L.colorInt.xyz / max(d2, 0.08);
          let wL = calcLuma(lightFlux) * max(ndl, 0.22);
          if (wL > 1e-6 && (visWeightSum < 1e-5 || (wL > 0.035 && wL > visWeightSum * 0.04))) {
            let vis = select(1.0, 0.0, traceAnyHit(origin, lDir, 0.001, max(d - 0.015, 0.002)));
            occVisSum = occVisSum + vis * wL;
            visWeightSum = visWeightSum + wL;
          }
        }
      } else {
        let lenL = length(L.posType.xyz);
        if (lenL > 1e-5) {
          let lDir = normalize(sampleShadowVector(L.posType.xyz / lenL, L.colorInt.w, uShadow));
          let ndl = dot(worldNorm, lDir);
          if (ndl > -0.02) {
            let wL = calcLuma(L.colorInt.xyz) * max(ndl, 0.22);
            if (wL > 1e-6) {
              let vis = select(0.0, select(1.0, 0.0, traceAnyHit(origin, lDir, 0.001, 140.0)), canReachExterior(origin, lDir));
              occVisSum = occVisSum + vis * wL;
              visWeightSum = visWeightSum + wL;
            }
          }
        }
      }
    }
    visB = select(1.0, occVisSum / visWeightSum, visWeightSum > 1e-5);
  }
  return vec3<f32>(visR, visG, visB);
}

// Shared Section 4: Zero-Barrier Generalized Cycles VNDF FIS GGX Specular
//   - Glossy dielectrics (< 0.44: enamel, porcelain, lacquered wood) & ALL metals: real ray-traced reflections!
// V43 Unified Guided Diffuse Proposal PDF: shared identically by Pass 2 bounce MIS AND explicit portal/HDRI NEE MIS!
fn evalDiffuseProposalPdf(worldNorm: vec3<f32>, guideDir: vec3<f32>, dir: vec3<f32>, useGuided: bool) -> f32 {
  let cosTheta = max(dot(worldNorm, dir), 1e-4);
  let pCos = cosTheta * INV_PI;
  if (!useGuided) {
    return pCos;
  }
  let cosG = max(dot(dir, guideDir), 0.0);
  let cosG2 = cosG * cosG;
  let pGuide = (6.0 / TWO_PI) * (cosG2 * cosG2 * cosG);
  return 0.5 * pCos + 0.5 * pGuide;
}

//   - Satin-to-semi-rough dielectrics (< 0.70: wood tables, oiled boards, fruit, polished stone): real BVH4 VNDF specular!
//   - Dead-matte dielectrics (>= 0.70: unglazed clay, plaster, matte cotton): 0 rays -> Enclosure-Aware GGX PMREM!
// Reject rare stochastic glints in *reflected* luminance. A fixed limit
// before Fresnel would turn studio lights into flat grey patches on lacquer.
// The last bound is the safe range of the half-float transport buffer.
fn storeSpecular(spec: vec3<f32>, brdf: vec3<f32>, roughness: f32) -> vec3<f32> {
  let lum = max(1e-5, calcLuma(spec * brdf));
  let fireflyLimit = mix(256.0, 12.0, smoothstep(0.09, 0.42, roughness));
  return min(spec * min(1.0, fireflyLimit / lum), vec3<f32>(60000.0));
}

struct GlossProposal {
  halfVector: vec3f,
  scale: f32,
  environment: vec3f,
}

fn sampleGuidedGloss(
  px: vec2<u32>, frame: u32, v: vec3<f32>, basis: mat3x3<f32>, alpha: f32,
  roughness: f32, f0: vec3<f32>, demod: vec3<f32>, sunDir: vec3<f32>
) -> GlossProposal {
  // Interleave a rank-1 lattice across neighboring pixels. Generator 53
  // is coprime with both 320 and 768. Broad, low-contrast illumination
  // needs fewer importance candidates. Keep the same visibility ray, BSDF
  // and energy normalization in both cases.
  let count = select(12u, 5u, (params.counts2.z & 128u) != 0u);
  const phases = 64u;
  let period = count * phases;
  const generator = 53u;
  let index = (px.x * 3u + px.y * 22u + frame * 27u) & (phases - 1u);
  let shift = (pixelR2Sample(px, frame, 73u) - 0.5) * (4.0 / f32(period));
  let base = (vec2f(f32(index), f32((index * generator) % period)) + 0.5) / f32(period) + shift;
  var winner = vec3f(0.0, 0.0, 1.0);
  var selectedWeight = 1.0;
  var sum = 0.0;
  var skySum = vec3f(0.0);
  for (var i = 0u; i < count; i++) {
    let u = fract(base + f32(i) * vec2f(1.0, f32(generator % count)) / f32(count));
    let h = sampleVisibleGGX(v, vec2f(alpha), u);
    let l = reflect(-v, h);
    if (l.z <= 0.002) { continue; }
    let env = evalEnvRadianceFIS(basis * l, sunDir, roughness);
    let f = fresnelSchlick(max(dot(v, h), 0.0), f0) / demod;
    let energy = env * f * smithG2OverG1(v.z, l.z, alpha);
    skySum += energy;
    // Favor bright directions for visibility but keep a nonzero chance
    // of finding a local reflector in front of a dark part of the sky.
    let weight = 0.28 + min(calcLuma(energy), 96.0);
    sum += weight;
    if (randIndep(px, frame, 542u + i) * sum < weight) {
      winner = h;
      selectedWeight = weight;
    }
  }
  return GlossProposal(winner, sum / (f32(count) * selectedWeight), skySum / f32(count));
}

// A surfel may span the entire gap between two facing surfaces. Approximate
// the fraction of its hemisphere still visible past a disk of that size.
// Apply only to coarse diffuse lighting estimates, before temporal filtering.
fn cacheVisibility(h: HitInfo, receiverNormal: vec3f, ray: vec3f) -> f32 {
  if ((params.counts2.z & 64u) == 0u) { return 1.0; }
  let radius = min(0.048, params.cameraPos.w * 0.25);
  let facing = smoothstep(0.04, 0.55, -dot(receiverNormal, h.geomNormal));
  let gap = h.t * max(0.35, -dot(ray, h.geomNormal));
  let disk = radius * radius;
  return 1.0 - 0.975 * facing * disk / (disk + gap * gap);
}

// Diffuse hash cells are stationary. A moving receiver or a material
// seam retains the ray estimator. Each eligible sample has a compact,
// continuous support on a nearby, compatible tangent plane.
fn ggxRow0(y:f32)->vec2f{
  let y9=2.*y*vec2f(0.) - vec2f(0.) + vec2f(-2.5749177e-5,-1.1377547e-5);
  let y8=2.*y*y9 - vec2f(0.) + vec2f(3.1137607e-5,2.9903510e-5);
  let y7=2.*y*y8 - y9 + vec2f(-2.0390958e-4,-4.3857989e-5);
  let y6=2.*y*y7 - y8 + vec2f(4.3953353e-4,-7.0964749e-5);
  let y5=2.*y*y6 - y7 + vec2f(-1.2925530e-3,6.1487154e-4);
  let y4=2.*y*y5 - y6 + vec2f(2.9855301e-3,-7.4280469e-4);
  let y3=2.*y*y4 - y5 + vec2f(-7.1197360e-3,-5.6226283e-3);
  let y2=2.*y*y3 - y4 + vec2f(1.3006408e-2,2.9156507e-2);
  let y1=2.*y*y2 - y3 + vec2f(6.0181068e-3,-6.6527799e-2);
  return y*y1 - y2 + vec2f(8.4924920e-1,4.3244477e-2);
}
fn ggxRow1(y:f32)->vec2f{
  let y9=2.*y*vec2f(0.) - vec2f(0.) + vec2f(3.9159918e-5,1.9801898e-5);
  let y8=2.*y*y9 - vec2f(0.) + vec2f(-3.8711945e-5,-4.7063531e-5);
  let y7=2.*y*y8 - y9 + vec2f(2.8752494e-4,4.6963074e-5);
  let y6=2.*y*y7 - y8 + vec2f(-5.0344923e-4,2.0175503e-4);
  let y5=2.*y*y6 - y7 + vec2f(1.1134821e-3,-1.1152221e-3);
  let y4=2.*y*y5 - y6 + vec2f(-4.9833819e-4,1.5610911e-3);
  let y3=2.*y*y4 - y5 + vec2f(-5.6375341e-3,4.5756252e-3);
  let y2=2.*y*y3 - y4 + vec2f(3.0901203e-2,-2.4419915e-2);
  let y1=2.*y*y2 - y3 + vec2f(-6.5377652e-2,5.1333035e-2);
  return y*y1 - y2 + vec2f(-1.1859412e-1,-3.2130421e-2);
}
fn ggxRow2(y:f32)->vec2f{
  let y9=2.*y*vec2f(0.) - vec2f(0.) + vec2f(-3.5347523e-5,-1.4591922e-5);
  let y8=2.*y*y9 - vec2f(0.) + vec2f(5.4545851e-5,2.6088803e-5);
  let y7=2.*y*y8 - y9 + vec2f(-2.0770342e-4,2.6167378e-6);
  let y6=2.*y*y7 - y8 + vec2f(2.5230151e-4,-1.8400123e-4);
  let y5=2.*y*y6 - y7 + vec2f(-1.2139106e-4,5.5959007e-4);
  let y4=2.*y*y5 - y6 + vec2f(-1.4841712e-3,-4.2267506e-4);
  let y3=2.*y*y4 - y5 + vec2f(5.2232390e-3,-1.8192165e-3);
  let y2=2.*y*y3 - y4 + vec2f(-5.4684086e-3,6.3065202e-3);
  let y1=2.*y*y2 - y3 + vec2f(-1.8717380e-2,-1.0348108e-2);
  return y*y1 - y2 + vec2f(-1.5845886e-2,5.8889410e-3);
}
fn ggxRow3(y:f32)->vec2f{
  let y9=2.*y*vec2f(0.) - vec2f(0.) + vec2f(2.1278918e-5,6.6576964e-6);
  let y8=2.*y*y9 - vec2f(0.) + vec2f(-3.4702011e-5,-4.1125555e-6);
  let y7=2.*y*y8 - y9 + vec2f(6.2912255e-5,-3.0555640e-5);
  let y6=2.*y*y7 - y8 + vec2f(4.7853101e-5,1.1782219e-4);
  let y5=2.*y*y6 - y7 + vec2f(-4.3460361e-4,-1.7353575e-4);
  let y4=2.*y*y5 - y6 + vec2f(1.2585505e-3,-5.8970681e-5);
  let y3=2.*y*y4 - y5 + vec2f(-1.2404925e-3,6.4470737e-4);
  let y2=2.*y*y3 - y4 + vec2f(-2.1118292e-3,-1.0751479e-3);
  let y1=2.*y*y2 - y3 + vec2f(2.5835659e-3,9.8519051e-4);
  return y*y1 - y2 + vec2f(-2.1542624e-4,-4.1154694e-4);
}
fn ggxRow4(y:f32)->vec2f{
  let y9=2.*y*vec2f(0.) - vec2f(0.) + vec2f(-6.8909846e-6,-5.0571674e-7);
  let y8=2.*y*y9 - vec2f(0.) + vec2f(8.3291152e-6,-6.2213335e-6);
  let y7=2.*y*y8 - y9 + vec2f(1.8758485e-5,2.5963386e-5);
  let y6=2.*y*y7 - y8 + vec2f(-1.1071840e-4,-4.5415961e-5);
  let y5=2.*y*y6 - y7 + vec2f(2.6781979e-4,1.3349570e-5);
  let y4=2.*y*y5 - y6 + vec2f(-2.2884935e-4,9.7523744e-5);
  let y3=2.*y*y4 - y5 + vec2f(-4.4960232e-4,-1.7644595e-4);
  let y2=2.*y*y3 - y4 + vec2f(9.9927249e-4,8.8122251e-5);
  let y1=2.*y*y2 - y3 + vec2f(2.4471858e-4,8.7274631e-5);
  return y*y1 - y2 + vec2f(5.4521655e-4,-8.4165767e-5);
}
fn ggxRow5(y:f32)->vec2f{
  let y9=2.*y*vec2f(0.) - vec2f(0.) + vec2f(-7.1318374e-7,-1.7572480e-6);
  let y8=2.*y*y9 - vec2f(0.) + vec2f(3.9802091e-6,6.1073088e-6);
  let y7=2.*y*y8 - y9 + vec2f(-2.7523646e-5,-1.1309077e-5);
  let y6=2.*y*y7 - y8 + vec2f(5.1118685e-5,6.8742374e-6);
  let y5=2.*y*y6 - y7 + vec2f(-4.3406617e-5,1.7230598e-5);
  let y4=2.*y*y5 - y6 + vec2f(-1.0412977e-4,-4.3072545e-5);
  let y3=2.*y*y4 - y5 + vec2f(2.5300551e-4,3.1962384e-5);
  let y2=2.*y*y3 - y4 + vec2f(-5.9816788e-5,1.4367044e-5);
  let y1=2.*y*y2 - y3 + vec2f(7.7491547e-6,-5.2960310e-5);
  return y*y1 - y2 + vec2f(-4.0422122e-7,3.2390756e-5);
}
fn ggxRow6(y:f32)->vec2f{
  let y9=2.*y*vec2f(0.) - vec2f(0.) + vec2f(2.0811987e-6,1.4424140e-6);
  let y8=2.*y*y9 - vec2f(0.) + vec2f(-4.3159957e-6,-2.8165921e-6);
  let y7=2.*y*y8 - y9 + vec2f(1.2158514e-5,2.1894001e-6);
  let y6=2.*y*y7 - y8 + vec2f(-5.2856336e-6,3.0470423e-6);
  let y5=2.*y*y6 - y7 + vec2f(-2.0221533e-5,-1.0375713e-5);
  let y4=2.*y*y5 - y6 + vec2f(6.1007988e-5,1.0794910e-5);
  let y3=2.*y*y4 - y5 + vec2f(-2.6904714e-5,-1.4070602e-6);
  let y2=2.*y*y3 - y4 + vec2f(-2.5245579e-5,-8.2646573e-6);
  let y1=2.*y*y2 - y3 + vec2f(-3.1023068e-6,1.1555437e-5);
  return y*y1 - y2 + vec2f(-1.3564858e-5,-5.8373925e-6);
}
fn ggxRow7(y:f32)->vec2f{
  let y9=2.*y*vec2f(0.) - vec2f(0.) + vec2f(-1.1500791e-6,-5.9156178e-7);
  let y8=2.*y*y9 - vec2f(0.) + vec2f(1.7909013e-6,6.9862861e-7);
  let y7=2.*y*y8 - y9 + vec2f(-2.3919723e-6,3.3551381e-7);
  let y6=2.*y*y7 - y8 + vec2f(-4.5723659e-6,-2.2848655e-6);
  let y5=2.*y*y6 - y7 + vec2f(1.2265602e-5,3.1200315e-6);
  let y4=2.*y*y5 - y6 + vec2f(-1.0598469e-5,-1.3018937e-6);
  let y3=2.*y*y4 - y5 + vec2f(-8.4482739e-6,-1.3426162e-6);
  let y2=2.*y*y3 - y4 + vec2f(4.8168837e-6,2.2877947e-6);
  let y1=2.*y*y2 - y3 + vec2f(-5.9525365e-6,-1.8874845e-6);
  return y*y1 - y2 + vec2f(1.3084435e-6,7.9613823e-7);
}
fn ggxWhite(r:f32,nv:f32)->vec2f{
  let x=clamp((r-.52)*5.,-1.,1.);
  let y=clamp((nv-.56)/.44,-1.,1.);
  let x7=2.*x*vec2f(0.) - vec2f(0.) + ggxRow7(y);
  let x6=2.*x*x7 - vec2f(0.) + ggxRow6(y);
  let x5=2.*x*x6 - x7 + ggxRow5(y);
  let x4=2.*x*x5 - x6 + ggxRow4(y);
  let x3=2.*x*x4 - x5 + ggxRow3(y);
  let x2=2.*x*x3 - x4 + ggxRow2(y);
  let x1=2.*x*x2 - x3 + ggxRow1(y);
  return x*x1 - x2 + ggxRow0(y);
}
fn linkedEnergy(r:f32,nv:f32,f0:vec3f)->vec3f{
  let ab=ggxWhite(r,nv);
  let f90=clamp(dot(f0,vec3f(50./3.)),0.,1.);
  return clamp(f0*ab.x+(vec3f(f90)-f0)*ab.y,vec3f(0.),vec3f(1.));
}
fn queryRough(p:vec3f,n:vec3f,rough:f32,ndv:f32)->vec4f{
 let radius=params.cameraPos.w;
 let cell=vec3i(floor(p/radius));
 let bucket=hashMeta[hashCell4(cell,normalBucket6(n),params.counts.y)];
 var value=vec4f(0.);
 var total=0.;
 var sq=0.;
 var inverseSamples=0.;
 var second=0.;
 for(var k=0u;k<min(bucket.y,24u);k++){
   let idx=hashIndices[bucket.x+k];
   let g=gaussians[idx];
   let cosine=dot(n,g.normalRgh.xyz);
   let delta=g.posArea.xyz-p;
   let d2=dot(delta,delta);
   let area=max(g.posArea.w,.000001);
   let limit=min(radius*radius,4.*area);
   let dr=abs(rough-g.normalRgh.w);
   if(d2>=limit||cosine<.965||dr>.10||g.emissiveId.w<0.||g.albedoMet.w>.15){continue;}
   let plane=max(abs(dot(delta,n)),abs(dot(delta,g.normalRgh.xyz)));
   if(plane>min(.012,.035*radius)){continue;}
   let base=params.counts.y+1u+idx*53u;
   let info=bitcast<vec2f>(hashMeta[base+52u]);
   if(info.x<1.||abs(info.y-ndv)>.21){continue;}
   let packed=hashMeta[base+51u];
   let c=vec4f(unpack2x16float(packed.x),unpack2x16float(packed.y));
   let t=1.-d2/limit;
   let support=t*t*smoothstep(.965,.999,cosine)*(1.-smoothstep(.015,.1,dr));
   let w=support*(1.-smoothstep(.055,.21,abs(info.y-ndv)));
   total+=w;value+=c*w;sq+=w*w;
   inverseSamples+=w*w/info.x;
   let lum=calcLuma(c.xyz);
   second+=lum*lum*w;
 }
 if(total<.015){return vec4f(0.);}
 let average=value/total;
 let lum=calcLuma(average.xyz);
 let variation=sqrt(max(0.,second/total-lum*lum))/max(.025,lum);
 let support=total*total/max(.000001,sq);
 var trust=smoothstep(.025,.5,total)*smoothstep(1.,2.4,support);
 trust*=smoothstep(2.,8.,total*total/max(.00000001,inverseSamples))*(1.-smoothstep(.26,.78,variation));
 trust*=smoothstep(.33,.43,rough)*smoothstep(.14,.32,ndv);
 roughTrust=trust;
 return vec4f(average.xyz*params.tuning.y,average.w);
}

var<private> roughTrust:f32;
var<private> correctionPacket:vec4u;
fn correctionStart()->u32{return 5u*params.dims.x*params.dims.y;}
fn correctionRoom()->bool{return params.counts.w>1u && arrayLength(&candidateRes)>=6u*params.dims.x*params.dims.y;}

fn evalIndirectSpecular(
  origin: vec3<f32>,
  worldNorm: vec3<f32>,
  geomNorm: vec3<f32>,
  viewDir: vec3<f32>,
  ndv: f32,
  roughness: f32,
  metalness: f32,
  f0: vec3<f32>,
  fresnelDemod: vec3<f32>,
  aniso: f32,
  sunDir: vec3<f32>,
  px: vec2<u32>,
  frame: u32,
  numLights: u32,
  numEmi: u32
) -> vec4<f32> {
  // V43 Trace real BVH4 VNDF specular rays cleanly up to roughness 0.70 (satin/semi-rough wood tables, stoneware, apples!)
  // Matches upsampleAndTaa roughIblW = smoothstep(0.56, 0.70, effRoughness) so traced tabletop reflections are never thrown away!
  if (!(metalness > 0.12 || roughness < 0.70)) {
    return vec4<f32>(0.0, 0.0, 0.0, 20.0);
  }

  let guided = (params.counts2.z & 64u) != 0u && metalness <= 0.12 && roughness > 0.12;
  var alderQuality=0.;
   var alderSpread=0.; var keelSpot=false;
   var specNormal = worldNorm;
  var specRoughness = roughness;
  if (guided) {
    // Match the sampling lobe to a trace pixel. A single normal-map texel
    // can otherwise move a bright window across the lobe on each jitter.
    // The full-resolution material and the geometric ray origin stay intact.
    let stride = i32(params.counts.w);
    let edge = vec2i(params.dims.zw) - vec2i(1);
    let center = min(vec2i(px) * stride, edge);
    const offsets = array<vec2i, 4>(vec2i(-1, 0), vec2i(1, 0), vec2i(0, -1), vec2i(0, 1));
    var lobes = vec4f(worldNorm, roughness);
    var mass = 1.0;
    for (var i = 0u; i < 4u; i++) {
      let p = clamp(center + offsets[i] * stride, vec2i(0), edge);
      let tap = textureLoad(worldNormTex, p, 0);
      let aligned = smoothstep(0.982, 0.998, dot(worldNorm, tap.xyz));
      let w = aligned * (1.0 - smoothstep(0.075, 0.16, abs(roughness - tap.w)));
      alderSpread+=w*dot(tap.xyz-worldNorm,tap.xyz-worldNorm);
   lobes += tap * w;
      mass += w;
    }
    specNormal = normalize(lobes.xyz);
    specRoughness = lobes.w / mass;
    keelSpot=qr_prismWeave && (params.counts2.z & 128u)!=0u && params.counts.w>1u &&
       roughness>.14 && roughness<.64 && metalness<=.12 && ndv<.57 &&
       (mass<2.85 || alderSpread>.024*mass);
   // Variance in shading normals over one trace texel, relative to
   // the squared roughness. Neighbor support fades at discontinuities.
   let alpha2=roughness*roughness*roughness*roughness;
   let risk=alderSpread/(mass*max(alpha2,.0001));
   alderQuality=smoothstep(2.,4.8,mass)*(1.-smoothstep(.006,.20,risk))*
      (1.-smoothstep(.27,.46,roughness))*smoothstep(.06,.24,ndv);
  }
  var roughValue=vec4f(0.);var incidentEligible=false;
  if((params.lightMotion.x&0x80000000u)!=0u && metalness<.08 &&
    roughness>.33 && roughness<.70 && ndv>.14 && dot(geomNorm,worldNorm)>.984 &&
    max(f0.r,max(f0.g,f0.b))<.10){
    let fc=vec2i(min(px*params.counts.w,params.dims.zw-1u));
    if(textureLoad(geomNormTex,fc,0).w==0. && abs(textureLoad(matExtraTex,fc,0).r)<=.05){
      incidentEligible=true;
      roughValue=queryRough(textureLoad(worldPosTex,fc,0).xyz,geomNorm,roughness,ndv);
      if(roughTrust>0.){
        let ratio=linkedEnergy(roughness,ndv,f0)/fresnelDemod;
        roughValue=vec4f(roughValue.xyz*ratio,roughValue.w);
      }

    }
  }
  let alpha = max(specRoughness * specRoughness, 0.0025);
  var tbn = buildTBN(specNormal);
  var axes = vec2<f32>(alpha);
  let brushed = aniso > 0.05 && metalness > 0.25;
  if (brushed) {
    let fullCoord = min(px * params.counts.w, params.dims.zw - vec2<u32>(1));
    tbn = brushBasis(worldNorm, textureLoad(finishTex, vec2<i32>(fullCoord), 0).a);
    axes = brushAxes(alpha, aniso);
  }
  let specNdV = select(ndv, max(dot(viewDir, specNormal), 1e-4), guided);
  let vLocal = vec3<f32>(dot(viewDir, tbn[0]), dot(viewDir, tbn[1]), specNdV);
  let isOpticalMirror = roughness <= 0.055 && metalness >= 0.90 && !brushed;
  let pairedLobe=qr_prismPair && metalness>0.35 && roughness>=.14 && roughness<.42 && !brushed;
  let localMetal=params.transBounds.w>.5 && !brushed && metalness>.35 && roughness>.055 && roughness<.5;
  let oldCount = select(select(1u, 2u, (roughness < 0.14 && metalness > 0.35) || pairedLobe), 1u, isOpticalMirror);
  let pairGloss=guided && (params.counts2.z&128u)!=0u && driftQuad;
  let keelOriginal=select(select(oldCount,select(2u,1u,roughness<.41 && params.counts.w>1u),localMetal),2u,pairGloss);

    // A lobe represented by its axis only needs one visibility ray.
    // Preserve the original sampling for HDR importance selection, glass
    // and conductors. The emitter and GGX angular widths remain finite.
    let opalAxis=metalness<=.12 && !brushed && roughness<.24 &&
      (!guided || (params.counts2.z&128u)!=0u);
    let eligible=!brushed && !keelSpot && !opalAxis && alderQuality>.54 && roughness>=.24 &&
       roughness<.4 && metalness<=.12 && (params.counts2.z&128u)!=0u && numLights<=2u;
    let rayCount=select(select(keelOriginal,2u,keelSpot),1u,opalAxis);
  let useCrispReflShade = roughness < 0.24;
  let allowSecondMetalBounce = roughness < 0.38 && (((params.counts2.z >> 3u) & 1u) != 0u);
  var white=vec3f(0.);
  var specAccum = vec3<f32>(0.0);
  var distAccum = 0.0;
  var validDistCnt = 0.0;

  for (var sr = 0u; sr < rayCount; sr = sr + 1u) {
    var hWorld = worldNorm;
    var rDir = reflect(-viewDir, worldNorm);
    var selectionScale = 1.0;
    var openSky = vec3f(0.0);

    if(opalAxis){
       hWorld=specNormal;
       rDir=reflect(-viewDir,specNormal);
    }else if (guided && (params.counts2.z&128u)==0u) {
      let chosen = sampleGuidedGloss(px, frame, vLocal, tbn, alpha, roughness, f0, fresnelDemod, sunDir);
      if (chosen.scale <= 0.0) { continue; }
      selectionScale = chosen.scale;
      openSky = chosen.environment;
      hWorld = normalize(tbn * chosen.halfVector);
      rDir = reflect(-viewDir, hWorld);
    } else if (!isOpticalMirror) {
      var uBase = pixelR2Sample(px, frame, 37u + select(sr,0u,pairGloss)*5u);
      if(metalness<=.12 && (rayCount==1u || pairGloss)){
        let pos=vec2f(px&vec2u(63u));
        let base=vec2f(dot(pos,vec2f(22.,5.)),dot(pos,vec2f(27.,42.)))/64.;
        let seq=vec2f(f32(frame&1023u))*vec2f(.754877666,.569840291);
        uBase=fract(base+seq+(uBase-.5)*.025);
      }
      if(qr_phase && metalness>0.12 && (rayCount==1u || pairedLobe)){
        // Spread lobe directions over neighbors before temporal filtering.
        let seq=vec2f(f32(frame&1023u))*vec2f(0.754877666,0.569840291);
        let pos=vec2f(px&vec2u(63u));
        // An odd determinant permutes the 64x64 phase grid without repeats.
        // Keep all 4096 pairs while stratifying the 3x3 reconstruction.
        var uv=vec2f(dot(pos,vec2f(0.3125,0.5625)),dot(pos,vec2f(0.625,0.1875)));
        if(qr_finePhase){
          uv=vec2f(dot(pos,vec2f(22.,5.)),dot(pos,vec2f(27.,42.)))/64.;
        }else if(qr_prismGrid || qr_prismFlux){
          uv=vec2f(dot(pos,vec2f(21.,6.)),dot(pos,vec2f(58.,43.)))/64.;
        }else if(qr_prismAlt){
          uv=vec2f(dot(pos,vec2f(21.,5.)),dot(pos,vec2f(12.,23.)))/64.;
        }
        let pairOffset=select(vec2f(0.),vec2f(.5,.381966),sr!=0u);
        uBase=fract(seq+uv+pairOffset+(uBase-0.5)*select(0.055,0.025,qr_finePhase));
      }
      if(localMetal){
        // Split projected VNDF area radially. Rotate each stratum to also
        // cover both directions of anisotropy on foreshortened surfaces.
        let pos=vec2f(px&vec2u(63u));
        let base=vec2f(dot(pos,vec2f(22.,5.)),dot(pos,vec2f(27.,42.)))/64.;
        let seq=vec2f(f32(frame&1023u))*vec2f(.754877666,.569840291);
        let q=fract(base+seq+f32(sr)*vec2f(.5,.381966));
        uBase=vec2f(select((f32(sr)+q.x)/f32(rayCount),q.x,rayCount==2u),q.y);
      }
      var uSpec = vec2<f32>(
        select(uBase.x, (f32(sr) + uBase.x) * 0.5, rayCount == 2u),
        uBase.y
      );
      if(pairGloss){uSpec=select(uBase,driftOther(uBase),sr!=0u);}
      if(keelSpot){
        uSpec=vec2f(.50,.125+.5*f32(sr));
      }

 let tilt=min(.27,3.4*alpha)*smoothstep(1.,2.,ndv/max(.001,alpha))*(1.-smoothstep(.36,.58,ndv));
 let beta=select(0.,tilt,metalness<=.12 && roughness>.12 && !brushed);

   if(eligible) {

     let xy=vec2f(px&vec2u(63u));
     let base=fract((vec2f(dot(xy,vec2f(22.,5.)),dot(xy,vec2f(27.,42.)))+.5)/64.);

     uSpec=select(base,driftOther(base),sr!=0u);

   }
   let map=birchMap(vLocal,axes,uSpec,beta);
 let hLocal=map.xyz;
 selectionScale=map.w;
      hWorld = normalize(tbn * hLocal);
      rDir = reflect(-viewDir, hWorld);
    }

    if (dot(rDir, worldNorm) > 0.002) {
      let gDotR = dot(rDir, geomNorm);
      if (gDotR < 0.03) {
        rDir = normalize(rDir + geomNorm * (0.04 - gDotR));
      }
      let firstHit = traceClosestHit(origin, rDir, 0.001, 120.0);
      // One importance-sampled ray tests visibility for the lobe. On a
      // miss, use all the environment samples. Local hits keep their
      // own geometry, transport and selection weight. Visibility is
      // approximate when only part of the environment is occluded.
      if (guided && (params.counts2.z&128u)==0u && !firstHit.hit) {
        specAccum += openSky * params.tuning.y;
        distAccum += 40.0;
        validDistCnt += 1.0;
        continue;
      }
      let path = followSpecular(firstHit, rDir, roughness, px, frame, 71u + sr * 64u, glassBudget());
      let sHit = path.surface;
      // Keep reprojection attached to the first real surface (including a window).
      distAccum += select(40.0, firstHit.t, firstHit.hit);
      validDistCnt += 1.0;
      var specRad = vec3<f32>(0.0);
      if (sHit.hit) {
        let hitEmi = sHit.emissive;
        if (dot(hitEmi, hitEmi) > 0.02) {
          let sampledByNee = numEmi > 0u && roughness >= 0.28 && firstHit.transmission <= 0.05;
          specRad = select(hitEmi, vec3<f32>(0.0), sampledByNee);
        } else if (sHit.metalness > 0.45) {
          let rDir2 = normalize(reflect(path.dir, sHit.normal));
          let hitMetAlbedo = sampleHitAlbedo(sHit);
          let metF = fresnelSchlick(max(dot(sHit.normal, -path.dir), 0.0), hitMetAlbedo);
          if (allowSecondMetalBounce && path.remaining > 0u) {
            let firstMetalHit = traceClosestHit(sHit.pos + sHit.geomNormal * 0.001, rDir2, 0.0004, 120.0);
            let metalPath = followSpecular(firstMetalHit, rDir2, max(sHit.roughness, roughness), px, frame, 211u + sr * 64u, path.remaining);
            let sHit2 = metalPath.surface;
            var metReflRad = vec3<f32>(0.0);
            if (sHit2.hit) {
              if (dot(sHit2.emissive, sHit2.emissive) > 0.02) {
                metReflRad = sHit2.emissive;
              } else {
                metReflRad = shadeTexturedHit(sHit2, numLights, sunDir, metalPath.dir);
              }
            } else if (params.tuning.w > 0.5 || params.tuning.z > 0.001) {
              metReflRad = evalEnvRadianceFIS(metalPath.dir, sunDir, max(roughness, sHit.roughness));
            }
            specRad = metalPath.weight * metReflRad * metF;
          } else {
            var metReflRad = vec3<f32>(0.0);
            if (params.tuning.w > 0.5 || params.tuning.z > 0.001) {
              // Attenuate 1-bounce metal-to-metal env fallback inside tight self-occluded crevices (mane curls/cavities)
              let selfBounceOcc = 0.28 + 0.72 * smoothstep(0.0, 0.35, sHit.t);
              metReflRad = evalEnvRadianceRough(rDir2, sunDir, max(roughness, sHit.roughness)) * selfBounceOcc;
            }
            specRad = metReflRad * metF;
          }
          let partialMetal=sHit.metalness<.95;
    let addLight=alderQuality>0. && numLights<=2u && (params.counts2.z&128u)!=0u && abs(sHit.transmission)<.05 && dot(-path.dir,sHit.normal)>.0001;
    if(partialMetal || addLight){
      let vis=evalDirectIrradAtHit(sHit.pos,sHit.normal,sHit.geomNormal,numLights);
      if(partialMetal){
         specRad=specRad*sHit.metalness+blendDiffuse(sHit,numLights,sunDir,path.dir,hitMetAlbedo,vis);
      }
      if(addLight){
         let reflected=twoBounce((eligible || opalAxis) && sHit.triIdx==firstHit.triIdx && abs(firstHit.transmission)<.05,sHit,-path.dir,hitMetAlbedo,roughness,vis,numLights);
         specRad+=(alderQuality*sHit.metalness)*reflected;
      }
    }
        } else if ((qr_liveReflection || (params.transBounds.w>.5 && metalness>.35 && roughness>.055 && roughness<.5)) && params.transBounds.x>0.0 && abs(sHit.transmission)<0.05) {
          specRad=shadeReflectedField(sHit,numLights,path.dir,roughness);
        } else if (qr_guidedSky && qr_mobileField && params.transBounds.z>0. && !useCrispReflShade &&
                   (params.counts2.z & 0x4000u) != 0u && sHit.instanceId > 0u &&
                   abs(sHit.transmission) < 0.05) {
          specRad = shadeMobileDiffuse(sHit,numLights);
          specRad *= cacheVisibility(sHit, geomNorm, path.dir);
        } else if (useCrispReflShade) {

    let opalLights=evalDirectIrradAtHit(sHit.pos,sHit.normal,sHit.geomNormal,numLights);
    var opalAlpha=0.;
    if(metalness<=.12 && !brushed && firstHit.transmission<=.0){
      opalAlpha=alpha;
      if(opalMode>=6u && sHit.roughness<.55 && any(opalLights.keyFlux>vec3f(0.))){
        opalAlpha=opalSlope(px,worldNorm,roughness,alpha);
      }
    }
    specRad=opalShade(sHit,numLights,sunDir,path.dir,sampleHitAlbedo(sHit),opalLights,vec4f(reflect(viewDir,specNormal),opalAlpha),select(vec3f(0.),specNormal,opalAxis && firstHit.transmission<=0. && dot(rDir,path.dir)>.9999));

        } else {
          if (sHit.atlasIdx >= 0.0 && params.counts2.y > 0u) {
            let hitTexAlbedo = sampleHitAlbedo(sHit);
            let diffF = hitTexAlbedo * (1.0 - sHit.metalness);
            let cachedIrrad = queryGaussianCacheIrrad(sHit.pos, sHit.normal);
            if (cachedIrrad.w > 0.02) {
              specRad = cachedIrrad.rgb * diffF;
            } else {
              specRad = evalDirectAtHitTextured(sHit.pos, sHit.normal, hitTexAlbedo, sHit.metalness, numLights);
              if (params.tuning.w > 0.5 && !isInsideApertureRoom(sHit.pos) &&
                  ((params.counts2.z&0x8000u)==0u || !traceAnyHit(sHit.pos+sHit.geomNormal*.0004,sHit.normal,.0003,120.))) {
                specRad = specRad + evalEnvRadianceRough(sHit.normal, sunDir, 0.95) * (0.62 * diffF);
              }
            }
          } else {
            let cached = queryGaussianCache(sHit.pos, sHit.normal);
            if (cached.w > 0.02) {
              specRad = cached.rgb;
            } else {
              let diffF = sHit.albedo * (1.0 - sHit.metalness);
              specRad = evalDirectAtHitTextured(sHit.pos, sHit.normal, sHit.albedo, sHit.metalness, numLights);
              if (params.tuning.w > 0.5 && !isInsideApertureRoom(sHit.pos) &&
                  ((params.counts2.z&0x8000u)==0u || !traceAnyHit(sHit.pos+sHit.geomNormal*.0004,sHit.normal,.0003,120.))) {
                specRad = specRad + evalEnvRadianceRough(sHit.normal, sunDir, 0.95) * (0.62 * diffF);
              }
            }
          }
          specRad *= cacheVisibility(sHit, geomNorm, path.dir);
        }
      } else {
        if (params.tuning.w > 0.5 || params.tuning.z > 0.001) {
          specRad = evalEnvRadianceFIS(path.dir, sunDir, roughness);
        }
      }

      let vdh = max(dot(viewDir, hWorld), 0.0);
      let ndr = max(dot(worldNorm, rDir), 0.001);
      let F = fresnelSchlick(vdh, f0);
      // V18 Exact height-correlated Smith GGX VNDF weight G2(V,L)/G1(V) (1.0 on exact flat optical mirrors!)
      var g2Ratio = select(smithG2OverG1(ndv, ndr, alpha), 1.0, isOpticalMirror);
      if (brushed) {
        let v = 1.0 + brushLambda(vLocal, axes);
        g2Ratio = v / (v + brushLambda(transpose(tbn) * rDir, axes));
      }
      // Weight the original HDR source before Fresnel demodulation. A small
      // dielectric F0 can make a very bright source a modest pixel value.
      let weighted = specRad * path.weight * F * (g2Ratio * params.tuning.y);
      specAccum += weighted * selectionScale / fresnelDemod;
      white+=F*(g2Ratio*selectionScale)/fresnelDemod;
    if(conicShare>0.){
        let k=calcLuma(path.weight*F*(g2Ratio*params.tuning.y)*selectionScale/fresnelDemod);
        let amp=conicGain*conicShare*k;
        conicAmp=amp;
    }
    }
  }

  let invRays = 1.0 / f32(rayCount);
  // V52 Specular Ray Reconstruction: preserve true physical first-bounce hit distance on optical mirrors
  // as a NEGATIVE value (-physDist) so SVGF Temporal runs NVIDIA NRD virtual hit-point reflection reprojection
  // on mirrors/chrome while A-Trous still sees hitDist <= 0.001 and keeps mirrors 100% razor-sharp!
  let physHitDist = select(20.0, max(distAccum / validDistCnt, 0.02), validDistCnt > 0.5);
  let avgHitDist = select(physHitDist, -physHitDist, isOpticalMirror);
  // V18 Store UN-FADED ray-traced specular (only crevice guard); Pass 6 performs exact full-res partition-of-unity
  // blend (1 - roughIblW) * raySpec + roughIblW * pmremSpec -> ZERO A-Trous roughness-boundary double-counting!
  let creviceGuard = select(1.0, smoothstep(0.015, 0.09, ndv), metalness <= 0.12 && roughness > 0.22);
  if(incidentEligible && !brushed && !keelSpot && numEmi==0u &&
    (!guided || (params.counts2.z&128u)!=0u) && max(f0.r,f0.g)-min(f0.r,f0.g)<.001 && abs(f0.r-f0.b)<.001){
    let e=linkedEnergy(roughness,ndv,f0).r;
    let weight=white.r*invRays*fresnelDemod.r/max(e,1e-5);
    // The prediction includes the local BRDF integral. Save the relative
    // unit throughput to remove view-dependent fluctuations in the rays.
    if(e>.001 && weight<64.){
      correctionPacket=vec4u(pack2x16float(roughValue.xy),
        pack2x16float(vec2f(roughValue.z,roughTrust)),pack2x16float(vec2f(weight,roughness)),params.counts.z+1u);
    }
  }
  return vec4f(specAccum*(invRays*creviceGuard),avgHitDist);
}

// =========================================================================
// ENTRY POINT 2A — V15.2 COHERENT HALF-WIDTH EVEN CHECKERBOARD KERNEL
//   Dispatched at ceil(traceW/2) x traceH: 32/32 threads per warp are EVEN!
//   Runs ONLY: Analytical Shadow + 1-Bounce Diffuse GI + Specular (ZERO NEE/CDF/SSS code -> low registers, 100% warp occupancy!)
// =========================================================================
@compute @workgroup_size(8, 8, 1)
fn mainEven(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) laneIndex: u32) {
  traversalLane=laneIndex;
  let work=traceJob(gid.xy,gid.z);
  if(gid.z==1u){
    if(!loomSingle){return;}
    loomSingle=false;
  }
  sedgeTrace(work);
}
fn sedgeTrace(work:vec3u) {
  let frame=shadowFrame(params.counts.z);
  let tx = work.x;
  let ty = work.y;
  let traceW = params.dims.x;
  let traceH = params.dims.y;
  if (tx >= traceW || ty >= traceH) { return; }
  initConic(ty*traceW+tx,work.z);
  if ((work.z & 0x40000000u) != 0u) {
    carryLighting(work);
    return;
  }

  let flatIdx = ty * traceW + tx;
  let scaleDiv = params.counts.w;
  let sx = min(tx * scaleDiv, params.dims.z - 1u);
  let sy = min(ty * scaleDiv, params.dims.w - 1u);
  let fullCoord = vec2<i32>(i32(sx), i32(sy));
  let outCoord = vec2<i32>(i32(tx), i32(ty));

  let wp = textureLoad(worldPosTex, fullCoord, 0);
  let wn = textureLoad(worldNormTex, fullCoord, 0);
  let am = textureLoad(albedoMetTex, fullCoord, 0);
  let matExtra = textureLoad(matExtraTex, fullCoord, 0);

  var emptyRes: GiReservoir;
  emptyRes.hitPosW = vec4<f32>(0.0, 0.0, 0.0, -1.0);
  emptyRes.hitNormM = vec4<f32>(0.0);
  emptyRes.radGeom = vec4<f32>(0.0);

  if (!(wp.w >= 0.5 && dot(wn.xyz, wn.xyz) >= 0.05 && dot(wp.xyz, wp.xyz) >= 0.0)) {
    textureStore(rawDirectOut, outCoord, vec4<f32>(1.0, 1.0, 1.0, 1.0));
    textureStore(rawSpecOut, outCoord, vec4<f32>(0.0, 0.0, 0.0, 100.0));
    textureStore(rawEmiNeeOut, outCoord, vec4<f32>(0.0, 0.0, 0.0, 1.0));
    writeCandidate(flatIdx,emptyRes);
    return;
  }

  let worldPos = wp.xyz;
  let worldNorm = normalize(wn.xyz);
  let geometric = textureLoad(geomNormTex, fullCoord, 0);
  let gnRaw = geometric.xyz;
  let geomNorm = select(worldNorm, gnRaw, dot(gnRaw, gnRaw) > 0.1);
  let isSSS = matExtra.r < -0.05;
  let roughness = clamp(wn.w, 0.04, 1.0);
  let albedo = am.rgb;
  let metalness = clamp(am.w, 0.0, 1.0);
  // Decode exact physical dielectric F0 = ((ior-1)/(ior+1))^2 * specularIntensity from negative matExtra.g
  let dielecF0 = select(0.04, clamp(-matExtra.g - 0.001, 0.0, 0.16), matExtra.g < -0.0005);
  let f0 = mix(vec3<f32>(dielecF0), albedo, metalness);

  let toCam = params.cameraPos.xyz - worldPos;
  let camDist = length(toCam);
  let viewDir = toCam / max(camDist, 1e-5);
  let ndv = max(dot(worldNorm, viewDir), 1e-4);
  let normDiverge = 1.0 - max(dot(worldNorm, geomNorm), 0.0);
  // V43/V52.2 Scale-adaptive + view-biased concave-corner ray origin (stays strictly in open air in front of BOTH walls at 90-deg corners!)
  let baseOff = clamp(camDist * 0.0005, 0.00015, 0.002);
  let divOff = clamp(camDist * 0.0012, 0.0003, 0.004);
  let viewOff = clamp(camDist * 0.00045, 0.0001, 0.0018);
  let rayTMin = clamp(camDist * 0.00022, 0.00008, 0.0005);
  let origin = worldPos + geomNorm * (baseOff + normDiverge * divOff) + viewDir * viewOff;

  let numLights = min(params.counts.x, 8u);
  let numEmi = params.counts2.x;
  let px = vec2<u32>(tx, ty);

  var sunDir = normalize(vec3<f32>(0.3, 0.9, 0.3));
  if (numLights > 0u && params.lights[0].posType.w >= 0.5 && dot(params.lights[0].posType.xyz, params.lights[0].posType.xyz) > 1e-6) {
    sunDir = normalize(params.lights[0].posType.xyz);
  }

  let fresnelDemod = max(envBRDFApprox(f0, roughness, ndv), vec3<f32>(0.004));
  var shadowVis:vec3f;
  if(qr_visibilityPass){shadowVis=textureLoad(previousDirect,outCoord,0).xyz;}
  else{shadowVis = evalAnalyticalShadowVisParity(u32(max(wp.w-1.0,0.0)),worldPos, worldNorm, geomNorm, origin, px, frame, numLights, true, isSSS);}
  if (matExtra.r > 0.05) {
    textureStore(rawDirectOut, outCoord, vec4<f32>(shadowVis, 1.0));
    textureStore(rawSpecOut, outCoord, vec4<f32>(0.0));
    textureStore(rawEmiNeeOut, outCoord, vec4<f32>(0.0, 0.0, 0.0, 1.0));
    writeCandidate(flatIdx,emptyRes);
    return;
  }

  // 100% Warp-Coherent Surfel L1-SH Guided 1-Bounce Indirect Candidate (50/50 1-Sample MIS) -> Feeds ReSTIR GI!
  var aoVal = 1.0;
  var res = emptyRes;
  var cosineDelta = vec4f(0.0);

  if (work.z != 0u) {
    aoVal = -1.0;
  } else if (metalness < 0.94) {

    var field=vec4f(0.);
    if(qr_cosineTrial && (params.counts2.z & 0x2000u)!=0u && params.transBounds.w>0. && params.transBounds.x>0. &&
       geometric.w==0. && dot(worldNorm,geomNorm)>.965 && roughness>.18 && metalness<.05 && !isSSS){
      field=worldSeed(worldPos,geomNorm);
    }
    if(field.w>.70){
      // Candidate is for same-frame interpolation only. No made-up hit
      // distance or ambient occlusion observation for these samples.
      aoVal=-1.;
      res.hitPosW.w=1.;
      res.hitNormM.w=1.;
      res.radGeom=vec4f(field.xyz,-1.);
      cosineDelta.w=.5;
    }else{
    var uDiff = pixelR2Sample(px, frame, 29u);
    if (qr_control || qr_combined) { uDiff = stratifiedSample(px,params.counts.z,29u,qrScreenSeed); }
    let smoothSky = (qr_hemi || qr_sparse || qr_cosineTrial) && (params.counts2.z & 0x2000u)!=0u;
    let cosineTrial = qr_cosineTrial && smoothSky;
    if (qr_lattice || (qr_guidedSky && params.transBounds.z>0.) || smoothSky) { uDiff = checkerLattice(px,params.counts.z,qrScreenSeed); }


    let budgetDart=true;
    driftPair=(!loomSingle || (false && budgetDart)) && cosineTrial && params.transBounds.w==0. && !isSSS && params.tuning.x>.01;
    driftQuad=budgetDart && driftPair && !loomSingle;
    if(cosineTrial && params.transBounds.w==0.){
      let salt=pcgHash(0x5e291d63u^(qrScreenSeed*83492791u));
      let rotation=vec2f(vec2u(salt&65535u,salt>>16u))*(1./65536.);
      let delta=f32((params.counts.z>>1u)&1023u)*vec2f(.754877666,.569840291);
      let jitter=pixelR2Sample(px,frame,29u)-vec2f(.5);
      uDiff=fract(vec2f(vec2u(94u*px.x+131u*px.y,249u*px.x+164u*px.y)&vec2u(255u))*(1./256.)+rotation+delta+jitter*.033);
    }
    if(cosineTrial){
      let mobilePrimary = qr_mobileField && (params.counts2.z & 0x4000u) != 0u && geometric.w > 0.0;
        let eligible = (geometric.w == 0.0 || mobilePrimary) && dot(worldNorm, geomNorm) > 0.965 &&
                       roughness > 0.18 && metalness < 0.05 && !isSSS;
        cosineDelta.w = select(0.125, 0.25, eligible);
        if (qr_dirTable && eligible && params.transBounds.w==0.) {
          cosineDelta += directionalCorrection(worldPos, geomNorm, uDiff, geometric.w, worldNorm);
      }
    }

    let basePair=uDiff;
    let sharedDelta=cosineDelta;
    let countDiffuse=select(1u,select(2u,select(select(4u,6u,cedarBonus),2u,cedarLess),driftQuad),driftPair && qrPrior.w<.96);
    var firstPath=vec3f(0.);
    var firstAo=0.;
    for(var sampleIdx=0u;sampleIdx<countDiffuse;sampleIdx++){
      if(sampleIdx>0u){

      let second=fract(basePair+vec2f(.25,.125));
      let root=select(basePair,second,sampleIdx>=4u);
      let quad=sampleIdx&3u;
      let uv=select(root,driftCross(root),quad>=2u);
      uDiff=select(uv,driftOther(uv),(quad&1u)!=0u);
        cosineDelta=sharedDelta;
      }
      if(qrPrior.w>=.96){
      aoVal=-1.;
      res.hitPosW.w=1.;
      res.hitNormM.w=1.;
      res.radGeom=vec4f(qrPrior.xyz,-1.);
    }else{
    var guide4=vec4f(worldNorm,0.0);
    var sheltered=false;
    var cone=vec4f(0.);
    if (!smoothSky) {
      let guide=queryGaussianGuideDir(worldPos,geomNorm,u32(clamp(round(matExtra.r*1024.),0.,16.)));
      guide4=guide.lobe;
      sheltered=guide.sheltered;
      cone=guide.window;
    }
    let useGuided = guide4.w > 0.18 && dot(guide4.xyz, worldNorm) > 0.12;
    let guideDir = normalize(mix(guide4.xyz, worldNorm, 0.25));

    var bounceDir: vec3<f32>;
    if (useGuided) {
      // V28 Independent PCG uniform breaks 100% R2 shift correlation with uDiff (eliminates 0-sample angular hole!)
      let uMix = randIndep(px, frame, 31u);
      if (uMix < 0.5) {
        bounceDir = sampleCosineHemisphere(uDiff, worldNorm);
      } else {
        let cosThetaL = pow(clamp(1.0 - uDiff.x, 1e-4, 1.0), 1.0 / 6.0);
        let sinThetaL = sqrt(max(0.0, 1.0 - cosThetaL * cosThetaL));
        let phi = TWO_PI * uDiff.y;
        let localG = vec3<f32>(sinThetaL * cos(phi), sinThetaL * sin(phi), cosThetaL);
        bounceDir = normalize(buildTBN(guideDir) * localG);
      }
    } else {
      bounceDir = sampleCosineHemisphere(uDiff, worldNorm);
    }

    let rawCosTheta = dot(worldNorm, bounceDir);
    if (useGuided && rawCosTheta <= 0.002) {
      // Valid zero-contribution unbiased sample below surface hemisphere
      aoVal = -1.0;
      res.hitPosW = vec4<f32>(origin + worldNorm, 0.0);
      res.hitNormM = vec4<f32>(-worldNorm, 1.0);
      res.radGeom = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    } else {
      let gDotB = dot(bounceDir, geomNorm);
      if (!cosineTrial && gDotB < 0.04) {
        bounceDir = normalize(bounceDir + geomNorm * (0.05 - gDotB));
      }
      let cosTheta = max(dot(worldNorm, bounceDir), 1e-4);
      let pDiffPdf = evalDiffuseProposalPdf(worldNorm, guideDir, bounceDir, useGuided);
      let candW = select(1.0 / cosTheta, min(INV_PI / max(pDiffPdf, 1e-4), 8.0), useGuided);
      let hit = traceClosestHit(origin, bounceDir, rayTMin, 120.0);
      let pPortal = evalPortalPdf(origin, bounceDir);

      // V29 Infinite environment-miss sentinel (d2OverCosPhi = -1.0, hitPos = pure bounceDir) -> exact identity ReSTIR Jacobian!
      var rad = vec3<f32>(0.0);
      var hitPos = bounceDir;
      var hitNorm = -bounceDir;
      var d2OverCosPhi = -1.0;

      if (hit.hit) {
        aoVal = smoothstep(0.0, 0.85, hit.t);
        hitPos = hit.pos;
        // V29 Use geometric triangle normal for ReSTIR area-measure Jacobian (keeps smooth normal for shading!)
        hitNorm = hit.geomNormal;
        let cosPhi = max(dot(hitNorm, -bounceDir), 0.05);
        d2OverCosPhi = (hit.t * hit.t) / cosPhi;

        if (dot(hit.emissive, hit.emissive) < 0.02) {
          // Evaluate point and directional lights at the ray hit. A coarse
          // proxy can straddle a sun-shadow boundary. Area emitters need the
          // surfels' integrated visibility, since a single ray to their
          // centre discards illumination from partially visible emitters.
          let punctual = (params.counts2.z & 0x8000u) == 0u && numLights > 0u;

    let singleLobe=cosineTrial && params.transBounds.w==0. && hit.metalness>=.92 &&
        abs(hit.transmission)<.05 && hit.atlasIdx<0. && punctual;
    if(cosineTrial && hit.transmission>.05 && !opaqueBounceOnly){
        let through=followSpecular(hit,bounceDir,.8,px,frame,127u+16u*sampleIdx,min(glassBudget(),5u));
        var value=vec3f(0.);
        if(any(through.weight>vec3f(.0001))){
          let h=through.surface;
          if(!h.hit){ value=evalEnvRadiance(through.dir,sunDir); }
          else{
            let c=sampleHitAlbedo(h)*(1.-h.metalness);
            let light=evalDirectIrradAtHit(h.pos,h.normal,h.geomNormal,numLights);
            value=h.emissive+c*(light.diffuse+cachedBounce(h.pos,h.normal));
          }
        }
        rad=max(vec3f(0.),through.weight*value);
    }else if(singleLobe){
       let diffuse=(1.-hit.metalness)*hit.albedo;
       rad=reflectedIrradiance(hit)*diffuse;
    }else if (qr_mobileField && (params.counts2.z & 0x4000u)!=0u && hit.instanceId>0u &&
              abs(hit.transmission)<0.05 && hit.metalness<0.94) {
            // Use current material and direct light at the actual ray hit.
            // The surface samples supply only the missing indirect component.
            let ids=mobileCandidates(hit.triIdx,hit.pos,hit.instanceId,params.counts2.w);
            var mass=0.0;
            var bounce=vec3f(0);
            for(var i=0u;i<4u;i++){
              if(ids[i]==0xffffffffu){continue;}
              let g=gaussians[ids[i]];
              let w=mobileWeight(g,hit.pos,hit.geomNormal);
              bounce+=w*g.indirectSu.xyz;
              mass+=w;
            }
            let light=evalDirectIrradAtHit(hit.pos,hit.normal,hit.geomNormal,numLights);
            rad=(light.diffuse+bounce/max(mass,1e-4))*mix(sampleHitAlbedo(hit),vec3f(1.),.04*smoothstep(.38,.75,hit.roughness))*(1.0-hit.metalness);
          } else if ((hit.instanceId == 0u && punctual) || isInsideApertureRoom(hit.pos)) {
            let diff = mix(sampleHitAlbedo(hit),vec3f(1.),.04*smoothstep(.38,.75,hit.roughness)) * (1.0 - hit.metalness);
            if ((params.counts2.z & 0x30000u) != 0u) {
              rad = adaptiveHitLighting(hit, numLights) * diff;
            } else {
              let light = evalDirectIrradAtHit(hit.pos, hit.normal, hit.geomNormal, numLights);
              rad = (light.diffuse + cachedBounce(hit.pos, hit.normal)) * diff;
            }
          } else {
            let cached = queryGaussianCache(hit.pos, hit.normal);
            if (cached.w > 0.02) {
              rad = cached.rgb * mix(1.0, cacheVisibility(hit, geomNorm, bounceDir), 0.65);
            } else {
              let hitTexAlb = sampleHitAlbedo(hit);
              rad = evalDirectAtHitTextured(hit.pos, hit.normal, hitTexAlb, hit.metalness, numLights);
              if (params.tuning.w > 0.5 && hit.metalness < 0.98 &&
                ((params.counts2.z&0x8000u)==0u || !traceAnyHit(hit.pos+hit.geomNormal*.0004,hit.normal,.0003,120.))) {
                let envAmb = evalEnvRadianceRough(hit.normal, sunDir, 0.95) * 0.55;
                rad += envAmb * (hitTexAlb * (1.0 - hit.metalness));
              }
            }
          }
          // Complementary MIS when window portal NEE already samples exterior sunlit courtyard geometry!

        if(cosineTrial && hit.metalness>.5 && abs(hit.transmission)<.05 && hit.atlasIdx<0.){
          let beam=seenBeam(select(0.,INV_PI*(1.-hit.metalness)/max(.5,hit.metalness),singleLobe),-bounceDir,hit.roughness,sampleHitAlbedo(hit),hit.pos,hit.normal,hit.geomNormal,numLights,0u,0u);
          rad+=min(beam*hit.metalness,vec3f(36.));
   if(params.transBounds.w==0. && (true)){
    let next=reflect(bounceDir,hit.normal);
    let viewCos=saturate(dot(-bounceDir,hit.normal));
    if(dot(next,hit.geomNormal)>.001 && viewCos>.001){
     let nextOrigin=hit.pos+.00048*hit.geomNormal;
     var incoming=vec3f(0.);

     if(canReachExterior(nextOrigin,next) && !traceAnyHit(nextOrigin,next,.0004,120.)){
       incoming=evalEnvRadianceRough(next,sunDir,hit.roughness);
     }
     let gain=hit.metalness*envBRDFApprox(sampleHitAlbedo(hit),hit.roughness,viewCos);
     rad+=min(vec3f(12.),max(vec3f(0.),gain*incoming));
    }
   }
        }
        if (pPortal > 0.0 && hit.pos.x < params.apertureRoomMax.w - 0.04) {
            let misExt = pDiffPdf / max(pPortal + pDiffPdf, 1e-6);
            rad = rad * misExt;
          }
        } else if (numEmi == 0u) {
          // V52.6 Clamp unimportance-sampled emissive diffuse-bounce hits (prevents tiny bright bulbs from spraying ReSTIR fireflies!)
          rad = min(hit.emissive, vec3<f32>(2.5));
        }
      } else if (params.tuning.w > 0.5) {
        if (pPortal > 0.0) {
          // V52.2 Prefiltered diffuse sky mip (3.5) eliminates 500x HDRI sun-disc firefly confetti on enclosed walls!
          let rawEnv = min(textureSampleLevel(envTex, envSampler, dirToEquirectUV(bounceDir), 3.5).rgb * max(params.skyColor.w, 0.002), vec3<f32>(12.0));
          let misSky = pDiffPdf / max(pPortal + pDiffPdf, 1e-6);
          rad = min(rawEnv * misSky, vec3<f32>(12.0));
        } else {
          // Sample pre-filtered mip 1.0 on diffuse sky misses -> exact Vose-alias MIS using actual guided pDiffPdf!
          let rawEnv = textureSampleLevel(envTex, envSampler, dirToEquirectUV(bounceDir), 1.0).rgb;
          var pCdf = calcLuma(rawEnv) / max(params.envCdfInfo.z, 1e-6);
          if(qr_guidedSky && cone.w>0.){pCdf=windowProbability(cone,bounceDir);}
          let misCos = select(1.0, pDiffPdf / max(pCdf + pDiffPdf, 1e-6), params.envCdfInfo.w > 0.5);
          // In a broad environment integrate both MIS shares with one
          // cosine sample. The explicit sky term has unit artistic gain.
          let total = select(misCos,misCos + (1.0-misCos)/max(params.tuning.x,0.01),smoothSky || qr_prismSky || sheltered);
          rad = min(rawEnv * max(params.skyColor.w, 0.002) * total, vec3<f32>(44.0));
        }
      } else if (params.tuning.z > 0.001) {
        let skyRad = evalPhysicalSky(bounceDir, sunDir, params.skyColor.xyz, params.tuning.z);
        let misSky = select(1.0, pDiffPdf / max(pPortal + pDiffPdf, 1e-6), pPortal > 0.0);
        rad = skyRad * misSky;
      }

      // V52.7 Cycles-style Clamp Indirect (12.0) on 1-bounce diffuse candidates -> kills rare secondary-bounce fireflies!
      if (!cosineTrial) { rad = min(rad, vec3<f32>(12.0)); }
      res.hitPosW = vec4<f32>(hitPos, candW);
      res.hitNormM = vec4<f32>(hitNorm, 1.0);
      res.radGeom = vec4<f32>(rad, d2OverCosPhi);
      if (cosineTrial) {
        // This lane has no explicit NEE. Keep the live radiance positive in
        // candidateRes. The spare NEE target carries just the signed change.
        // Tag eligibility independently of the sampled ray and its result.
        if(qrPrior.w>0.){
      let corrected=mix(cosineDelta.xyz,qrPrior.xyz-rad,qrPrior.w);
      cosineDelta=vec4f(corrected,cosineDelta.w);
        }
      }
    }
  }


      if(sampleIdx+1u<countDiffuse){
        firstPath+=res.radGeom.xyz+cosineDelta.xyz;
        firstAo+=aoVal;
      }else if(sampleIdx>0u){
        let scale=1./f32(countDiffuse);
        cosineDelta=vec4f(scale*(firstPath+cosineDelta.xyz-f32(sampleIdx)*res.radGeom.xyz),cosineDelta.w);
        aoVal=scale*(firstAo+aoVal);
      }
    }
  }
  }
  if (work.z == 0u) {
    writeCandidate(flatIdx,res);
    textureStore(rawEmiNeeOut, outCoord, cosineDelta);
  } else {
    carryDiffuse(work);
  }

  conicEnabled=conicRoom() && !isSSS && roughness<.24 && metalness<=.12 && matExtra.r<=.05 &&
    numLights>0u && params.lights[0].posType.w>.5 && max(abs(f0.x-f0.y),abs(f0.x-f0.z))<.001;
    conicBase=worldPos;conicPixel=fullCoord;conicShare=0.;
    let spec4 = evalIndirectSpecular(
    origin, worldNorm, geomNorm, viewDir, ndv, roughness, metalness, f0, fresnelDemod,
    matExtra.g, sunDir, px, frame, numLights, numEmi
  );
  // V19 Zero-cost real ray-traced specular occlusion on pure metals (matches diffuse smoothstep(0, 0.85, hit.t)!)
  if (metalness >= 0.94) {
    let absSpecHit = abs(spec4.a);
    aoVal = select(smoothstep(0.0, 0.85, absSpecHit), 1.0, absSpecHit > 25.0 || absSpecHit < 0.001);
  }

  if(correctionPacket.w!=0u && correctionRoom()){
    candidateRes[correctionStart()+flatIdx]=correctionPacket;
  }
  if(conicShare>0.){candidateRes[conicOffset(params.counts.z)+flatIdx]=vec4u(conicVec,bitcast<u32>(conicAmp));}
  textureStore(rawDirectOut, outCoord, vec4<f32>(shadowVis, aoVal));
  textureStore(rawSpecOut, outCoord, vec4<f32>(storeSpecular(spec4.rgb, fresnelDemod, roughness), spec4.a));
}

// =========================================================================
// Thin objects sometimes have a single trace sample across their width.
// A supported pair needs compatible shading and an actual local surface.
fn glossPair(tc:vec2i, p:vec3f, n:vec4f, face:vec4f)->u32{
  var bits=0u;
  for(var i=0;i<4;i++){
    let q=tc+vec2i(i&1,1-(i&1))*select(-1,1,i>=2);
    if(any(q<vec2i(0)) || any(q>=vec2i(params.dims.xy))){continue;}
    let fc=q*i32(params.counts.w);
    let point=textureLoad(worldPosTex,fc,0);
    let surface=textureLoad(geomNormTex,fc,0);
    let lobe=textureLoad(worldNormTex,fc,0);
    if(point.w>.5 && surface.w==face.w && dot(surface.xyz,face.xyz)>.97 &&
       abs(dot(face.xyz,point.xyz-p))<.005 && abs(lobe.w-n.w)<.065 &&
       lobe.w<.7 && dot(lobe.xyz,n.xyz)>.96 &&
       textureLoad(albedoMetTex,fc,0).w<=.12 && abs(textureLoad(matExtraTex,fc,0).r)<.05){
      if(!qr_pairMask){return 15u;}
      bits|=1u<<u32(i);
    }
  }
  return bits;
}
// ENTRY POINT 2B — V15.2 COHERENT HALF-WIDTH ODD CHECKERBOARD KERNEL
//   Dispatched at ceil(traceW/2) x traceH: 32/32 threads per warp are ODD!
//   Runs ONLY: Analytical Shadow + Emissive/O(1)-Alias HDRI NEE + SSS + Specular (ZERO 1-Bounce Diffuse!)
// =========================================================================
@compute @workgroup_size(8, 8, 1)
fn mainOdd(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) laneIndex: u32) {
  traversalLane = laneIndex;
  let frame = shadowFrame(params.counts.z);
  let work = traceJob(gid.xy, 1u);
   if(loomSingle){return;}
  let tx = work.x;
  let ty = work.y;
  let traceW = params.dims.x;
  let traceH = params.dims.y;
  if (tx >= traceW || ty >= traceH) { return; }
  initConic(ty*traceW+tx,work.z);
  if ((work.z & 0x40000000u) != 0u) {
    carryLighting(work);
    return;
  }

  let flatIdx = ty * traceW + tx;
  let scaleDiv = params.counts.w;
  let sx = min(tx * scaleDiv, params.dims.z - 1u);
  let sy = min(ty * scaleDiv, params.dims.w - 1u);
  let fullCoord = vec2<i32>(i32(sx), i32(sy));
  let outCoord = vec2<i32>(i32(tx), i32(ty));

  let wp = textureLoad(worldPosTex, fullCoord, 0);
  let wn = textureLoad(worldNormTex, fullCoord, 0);
  let am = textureLoad(albedoMetTex, fullCoord, 0);
  let matExtra = textureLoad(matExtraTex, fullCoord, 0);

  var emptyRes: GiReservoir;
  emptyRes.hitPosW = vec4<f32>(0.0, 0.0, 0.0, -1.0);
  emptyRes.hitNormM = vec4<f32>(0.0);
  emptyRes.radGeom = vec4<f32>(0.0);

  if (!(wp.w >= 0.5 && dot(wn.xyz, wn.xyz) >= 0.05 && dot(wp.xyz, wp.xyz) >= 0.0)) {
    textureStore(rawDirectOut, outCoord, vec4<f32>(1.0, 1.0, 1.0, 1.0));
    textureStore(rawSpecOut, outCoord, vec4<f32>(0.0, 0.0, 0.0, 100.0));
    textureStore(rawEmiNeeOut, outCoord, vec4<f32>(0.0, 0.0, 0.0, 1.0));
    writeCandidate(flatIdx,emptyRes);
    return;
  }

  let worldPos = wp.xyz;
  let worldNorm = normalize(wn.xyz);
  let gnRaw = textureLoad(geomNormTex, fullCoord, 0).xyz;
  let geomNorm = select(worldNorm, gnRaw, dot(gnRaw, gnRaw) > 0.1);
  let isSSS = matExtra.r < -0.05;
  let roughness = clamp(wn.w, 0.04, 1.0);
  let albedo = am.rgb;
  let metalness = clamp(am.w, 0.0, 1.0);
  // Decode exact physical dielectric F0 = ((ior-1)/(ior+1))^2 * specularIntensity from negative matExtra.g
  let dielecF0 = select(0.04, clamp(-matExtra.g - 0.001, 0.0, 0.16), matExtra.g < -0.0005);
  let f0 = mix(vec3<f32>(dielecF0), albedo, metalness);

  let toCam = params.cameraPos.xyz - worldPos;
  let camDist = length(toCam);
  let viewDir = toCam / max(camDist, 1e-5);
  let ndv = max(dot(worldNorm, viewDir), 1e-4);
  let normDiverge = 1.0 - max(dot(worldNorm, geomNorm), 0.0);
  // V43/V52.2 Scale-adaptive + view-biased concave-corner ray origin (stays strictly in open air in front of BOTH walls at 90-deg corners!)
  let baseOff = clamp(camDist * 0.0005, 0.00015, 0.002);
  let divOff = clamp(camDist * 0.0012, 0.0003, 0.004);
  let viewOff = clamp(camDist * 0.00045, 0.0001, 0.0018);
  let rayTMin = clamp(camDist * 0.00022, 0.00008, 0.0005);
  let origin = worldPos + geomNorm * (baseOff + normDiverge * divOff) + viewDir * viewOff;

  let numLights = min(params.counts.x, 8u);
  let numEmi = params.counts2.x;
  let px = vec2<u32>(tx, ty);

  var sunDir = normalize(vec3<f32>(0.3, 0.9, 0.3));
  if (numLights > 0u && params.lights[0].posType.w >= 0.5 && dot(params.lights[0].posType.xyz, params.lights[0].posType.xyz) > 1e-6) {
    sunDir = normalize(params.lights[0].posType.xyz);
  }

  let fresnelDemod = max(envBRDFApprox(f0, roughness, ndv), vec3<f32>(0.004));
  var shadowVis:vec3f;
  if(qr_visibilityPass){shadowVis=textureLoad(previousDirect,outCoord,0).xyz;}
  else{shadowVis = evalAnalyticalShadowVisParity(u32(max(wp.w-1.0,0.0)),worldPos, worldNorm, geomNorm, origin, px, frame, numLights, false, isSSS);}
  if (matExtra.r > 0.05) {
    textureStore(rawDirectOut, outCoord, vec4<f32>(shadowVis, 1.0));
    textureStore(rawSpecOut, outCoord, vec4<f32>(0.0));
    textureStore(rawEmiNeeOut, outCoord, vec4<f32>(0.0, 0.0, 0.0, 1.0));
    writeCandidate(flatIdx,emptyRes);
    return;
  }

  // 100% Warp-Coherent Emissive RIS + O(1) Vose Alias HDRI NEE + Backlit SSS
  var emiDiffIrrad = vec3<f32>(0.0);
  var emiSpec = vec3<f32>(0.0);

  if (work.z == 0u && numEmi > 0u) {
    let emiCandMode = (params.counts2.z >> 1u) & 3u;
    let maxEmiCand = select(4u, 2u, emiCandMode >= 1u);
    let numCand = select(1u, maxEmiCand, numEmi > 1u);
    var wSum = 0.0;
    var chosenFlux = vec3<f32>(0.0);
    var chosenTargetW = 0.0;
    var chosenLDir = vec3<f32>(0.0, 1.0, 0.0);
    var chosenDist = 0.0;
    var chosenNdl = 0.0;

    for (var c = 0u; c < numCand; c = c + 1u) {
      let uPick = blueR2Sample(px, frame, 17u + c * 2u);
      let uBary = blueR2Sample(px, frame, 18u + c * 2u);
      let uSelEmi = randIndep(px, frame, 61u + c);
      let triIdx = sampleEmissiveTriIdx(uPick.x, numEmi);
      let et = emissiveTris[triIdx];
      let sr1 = sqrt(uBary.x);
      let uB = 1.0 - sr1;
      let vB = sr1 * uBary.y;
      let lPos = et.v0Area.xyz + et.e1Cdf.xyz * uB + et.e2Pdf.xyz * vB;
      let toL = lPos - worldPos;
      let d2 = dot(toL, toL);
      if (d2 > 0.002) {
        let d = sqrt(d2);
        let lDir = toL / d;
        let ndl = dot(worldNorm, lDir);
        let lCos = dot(et.normalP.xyz, -lDir);
        if (ndl > 0.002 && lCos > 0.002) {
          let pdfArea = max(et.e2Pdf.w, 1e-5);
          let fluxC = et.emiPower.xyz * (lCos / (max(d2, 0.04) * pdfArea));
          let wC = calcLuma(fluxC) * ndl;
          if (wC > 1e-7) {
            wSum = wSum + wC;
            if (chosenTargetW <= 0.0 || uSelEmi * wSum < wC) {
              chosenFlux = fluxC;
              chosenTargetW = wC;
              chosenLDir = lDir;
              chosenDist = d;
              chosenNdl = ndl;
            }
          }
        }
      }
    }

    if (wSum > 1e-7 && chosenTargetW > 1e-7) {
      if (!traceAnyHit(origin, chosenLDir, 0.001, max(chosenDist - 0.012, 0.002))) {
        let risScale = wSum / (f32(numCand) * chosenTargetW);
        let flux = min(chosenFlux * risScale, vec3<f32>(32.0));
        emiDiffIrrad = emiDiffIrrad + flux * (chosenNdl * INV_PI);
        if (roughness >= 0.28) {
          emiSpec = emiSpec + evalDirectGGX(worldNorm, viewDir, chosenLDir, f0, roughness) * (flux * 2.0) * chosenNdl;
        }
      }
    }
  }

  // V29 Architectural Window Portal Importance Sampling (enclosed rooms) OR Vose Alias HDRI NEE (open scenes):
  //   - Inside enclosed rooms with a window aperture: aims 100% of rays directly through the window opening,
  //     streaming BOTH cool sky AND warm sunlit exterior facade bounce into the interior with exact MIS!
  //   - Open studios / exteriors: uses O(1) Vose Alias Table HDRI NEE with exact independent RIS replacement.
  let combinedSky = ((qr_hemi || qr_sparse || qr_cosineTrial) && (params.counts2.z & 0x2000u)!=0u) || (qr_prismSky && !isInsideApertureRoom(origin));
  if (!combinedSky && work.z == 0u && metalness < 0.94 && (params.tuning.w > 0.5 || params.tuning.z > 0.001)) {
    // V43 Exact same guided diffuse proposal state as Pass 2 bounce -> symmetric 1.000 MIS balance!
    let guide=queryGaussianGuideDir(worldPos,geomNorm,u32(clamp(round(matExtra.r*1024.),0.,16.)));
    let guide4N = guide.lobe;
    let useGuidedN = guide4N.w > 0.18 && dot(guide4N.xyz, worldNorm) > 0.12;
    let guideDirN = normalize(mix(guide4N.xyz, worldNorm, 0.25));
    if (isInsideApertureRoom(origin)) {
      let b = params.apertureBoundsYZ;
      let area = max((b.y - b.x) * (b.w - b.z), 1e-4);
      let uP = blueR2Sample(px, frame, 23u);
      let winP = vec3<f32>(params.apertureRoomMax.w, mix(b.x, b.y, uP.x), mix(b.z, b.w, uP.y));
      let toW = winP - origin;
      let d2 = dot(toW, toW);
      let d = sqrt(max(d2, 1e-5));
      let pDir = toW / d;
      let ndlP = dot(worldNorm, pDir);
      let cosPortal = -pDir.x;
      if (ndlP > 0.002 && cosPortal > 0.002) {
        let pPortal = d2 / max(area * cosPortal, 1e-5);
        let pHit = traceClosestHit(origin, pDir, rayTMin, 24.0);
        var extRad = vec3<f32>(0.0);
        var hasExt = false;
        if (!pHit.hit) {
          // V52.2 Prefiltered diffuse sky mip (3.5) eliminates blazing 500x HDRI sun-disc fireflies on enclosed walls
          // (direct sunlight is already traced analytically by sunLight -> zero sun double-counting & zero motion speckles!)
          if (params.tuning.w > 0.5) {
            extRad = min(textureSampleLevel(envTex, envSampler, dirToEquirectUV(pDir), 3.5).rgb * max(params.skyColor.w, 0.002), vec3<f32>(12.0));
          } else {
            extRad = evalPhysicalSky(pDir, sunDir, params.skyColor.xyz, params.tuning.z);
          }
          hasExt = true;
        } else if (pHit.pos.x < params.apertureRoomMax.w - 0.04) {
          // Ray passed cleanly through window and hit sunlit exterior courtyard facade / balcony!
          let cachedExt = queryGaussianCache(pHit.pos, pHit.normal);
          if (cachedExt.w > 0.02) {
            extRad = cachedExt.rgb;
          } else {
            let extAlb = sampleHitAlbedo(pHit);
            extRad = evalDirectAtHitTextured(pHit.pos, pHit.normal, extAlb, pHit.metalness, numLights);
            if (params.tuning.w > 0.5 && pHit.metalness < 0.98) {
              extRad = extRad + evalEnvRadianceRough(pHit.normal, sunDir, 0.95) * (0.55 * extAlb * (1.0 - pHit.metalness));
            }
          }
          hasExt = true;
        }
        if (hasExt) {
          let pCos = ndlP * INV_PI;
          let pDiffProp = evalDiffuseProposalPdf(worldNorm, guideDirN, pDir, useGuidedN);
          let misPortal = pPortal / max(pPortal + pDiffProp, 1e-6);
          emiDiffIrrad = emiDiffIrrad + min((extRad / pPortal) * pCos * misPortal, vec3<f32>(24.0));
        }
      }
    } else if (!guide.sheltered && params.tuning.w > 0.5 && params.envCdfInfo.w > 0.5) {
      let envExpGain = max(params.skyColor.w, 0.002);
      let hdriCandMode = (params.counts2.z >> 1u) & 3u;
      let numEnvCand = select(
        select(4u, 2u, hdriCandMode == 1u),
        1u,
        hdriCandMode >= 2u
      );
      var wSumEnv = 0.0;
      var chosenEnvDir = vec3<f32>(0.0, 1.0, 0.0);
      var chosenEnvContrib = vec3<f32>(0.0);
      var chosenEnvW = 0.0;

      for (var ec = 0u; ec < numEnvCand; ec = ec + 1u) {
        var uEnv = pixelR2Sample(px, frame, 23u + ec * 2u);
        if (qr_control || qr_combined) {
          uEnv = stratifiedSkySample(px,params.counts.z,23u + ec * 2u,qrScreenSeed,max(1u,u32(params.envCdfInfo.y+0.5)));
        }
        let uSel = randIndep(px, frame, 79u + ec);
        var envS:EnvSample;
        if(qr_guidedSky && guide.window.w>0.){
          uEnv=checkerLattice(px,params.counts.z,qrScreenSeed ^ (0x84aa9323u + 31u*ec));
          envS=sampleWindow(guide.window,uEnv);
        }else{envS=sampleHdriAlias(uEnv);}
        let ndlE = dot(worldNorm, envS.dir);
        if (ndlE > 0.002 && envS.pdf > 1e-5) {
          let envExp = envS.rad * envExpGain;
          let pCos = ndlE * INV_PI;
          let pDiffProp = evalDiffuseProposalPdf(worldNorm, guideDirN, envS.dir, useGuidedN);
          let misW = envS.pdf / max(envS.pdf + pDiffProp, 1e-6);
          let candContrib = (envExp / envS.pdf) * pCos * misW;
          let wC = calcLuma(candContrib);
          if (wC > 1e-7) {
            wSumEnv = wSumEnv + wC;
            if (chosenEnvW <= 0.0 || uSel * wSumEnv < wC) {
              chosenEnvDir = envS.dir;
              chosenEnvContrib = candContrib;
              chosenEnvW = wC;
            }
          }
        }
      }

      if (wSumEnv > 1e-7 && chosenEnvW > 1e-7) {
        if (!traceAnyHit(origin, chosenEnvDir, rayTMin, 140.0)) {
          let risScale = wSumEnv / (f32(numEnvCand) * chosenEnvW);
          emiDiffIrrad = emiDiffIrrad + min(chosenEnvContrib * risScale, vec3<f32>(18.0));
        }
      }
    }
  }

  // Backlit Botanical / Fruit / Marble / Human Skin Subsurface Scattering (SSS)
  let sssWeight = max(-matExtra.r, 0.0);
  if (work.z == 0u && sssWeight > 0.05 && numLights > 0u) {
    let profile = scatterId(matExtra.a);
    let thickness = scatterDepth(matExtra.a);
    let radius = scatterRadius(profile);
    let thin = thinScatter(profile);
    let objectId = u32(matExtra.b + 0.5);
    let sssLightCount = min(numLights, 3u);

    for (var sLi = 0u; sLi < sssLightCount; sLi = sLi + 1u) {
      let Ls = params.lights[sLi];
      let uSss = blueR2Sample(px, frame, 1u + sLi * 3u);
      var lDirSss = vec3<f32>(0.0, 1.0, 0.0);
      var lightFluxSss = vec3<f32>(0.0);
      var maxLT = 0.0;
      var validSssL = false;

      if (Ls.posType.w < 0.5) {
        var lPos = Ls.posType.xyz;
        if (Ls.posType.w < -0.5) { lPos = rectPosition(Ls, params.rects[sLi], uSss); }
        let toL = lPos - worldPos;
        let d2 = dot(toL, toL);
        let d = sqrt(max(d2, 1e-4));
        lDirSss = toL / d;
        lightFluxSss = Ls.colorInt.xyz / max(d2, 0.08);
        if (Ls.posType.w < -0.5) { lightFluxSss *= rectCosine(params.rects[sLi], lDirSss); }
        maxLT = max(d - 0.015, 0.005);
        validSssL = true;
      } else {
        let lenL = length(Ls.posType.xyz);
        if (lenL > 1e-5) {
          lDirSss = Ls.posType.xyz / lenL;
          lightFluxSss = Ls.colorInt.xyz;
          maxLT = 140.0;
          validSssL = true;
        }
      }

      if (!validSssL) { continue; }
      let back = dot(-geomNorm, lDirSss);
      if (back <= 0.0) { continue; }
      let inside = worldPos - geomNorm * max(0.0002, baseOff);
      var beyond = inside;
      var travel = 0.0;
      var tint = exp(-vec3<f32>(thickness) / max(radius.xyz, vec3<f32>(0.25)));
      if (!thin) {
        // A solid has an exit surface. A nearby object or another front
        // face cannot serve as that exit, even when its profile matches.
        let mfp = radius.w * (1.5 + thickness * 6.0);
        let exitHit = traceClosestHit(inside, lDirSss, 0.0001, min(maxLT, 5.0 * mfp));
        if (!exitHit.hit || exitHit.isFrontFace || objectId == 0u || exitHit.objectId != objectId) { continue; }
        travel = exitHit.t;
        beyond = exitHit.pos + lDirSss * max(0.0004, baseOff);
        tint = exp(-vec3<f32>(travel / mfp) / radius.xyz);
      }
      if (!traceAnyHit(beyond, lDirSss, 0.00035, max(0.0005, maxLT - travel))) {
        let irradiance = lightFluxSss * tint * (back * sssWeight * INV_PI);
        emiDiffIrrad += min(irradiance, vec3<f32>(18.0));
      }
    }
  }

  // Odd parity writes W=0, M=0 for diffuse pixels (ReSTIR gathers temporal + 4 fresh even neighbors), sentinel for pure metal
  var offRes = emptyRes;
  var aoVal = 1.0;
  if (metalness < 0.94) {
    offRes.hitPosW = vec4<f32>(0.0);
    offRes.hitNormM = vec4<f32>(0.0);
    offRes.radGeom = vec4<f32>(0.0);
    aoVal = -1.0;
  }
  if (work.z == 0u) {
    writeCandidate(flatIdx,offRes);
    textureStore(rawEmiNeeOut, outCoord, vec4<f32>(emiDiffIrrad, 1.0));
  } else {
    carryDiffuse(work);
  }

  // Demodulated wide dielectric reflections can share one sample in a
  // trace pair. Narrow or directional lobes always keep their own ray.
  if(qr_shareGloss && numEmi==0u && roughness>=.38 && roughness<.70 &&
     metalness<=.12 && abs(matExtra.r)<.05 && ndv>.18 && work.z==0u){
    var lanes=15u;
    if(qr_checkGloss){lanes=glossPair(outCoord,worldPos,wn,textureLoad(geomNormTex,fullCoord,0));}
    if(lanes!=0u){
      // The ray extent is at most 120. Integers 512..527 are represented
      // exactly by f16. Only the temporal pass consumes this raw tag.
      textureStore(rawDirectOut,outCoord,vec4f(shadowVis,aoVal));
      textureStore(rawSpecOut,outCoord,vec4f(0,0,0,512.+f32(lanes)));
      return;
    }
  }
  conicEnabled=conicRoom() && !isSSS && roughness<.24 && metalness<=.12 && matExtra.r<=.05 &&
    numLights>0u && params.lights[0].posType.w>.5 && max(abs(f0.x-f0.y),abs(f0.x-f0.z))<.001;
    conicBase=worldPos;conicPixel=fullCoord;conicShare=0.;
    let spec4 = evalIndirectSpecular(
    origin, worldNorm, geomNorm, viewDir, ndv, roughness, metalness, f0, fresnelDemod,
    matExtra.g, sunDir, px, frame, numLights, numEmi
  );
  if (metalness >= 0.94) {
    let absSpecHit = abs(spec4.a);
    aoVal = select(smoothstep(0.0, 0.85, absSpecHit), 1.0, absSpecHit > 25.0 || absSpecHit < 0.001);
  }
  let totalSpecDemod = storeSpecular((emiSpec / fresnelDemod) + spec4.rgb, fresnelDemod, roughness);

  if(correctionPacket.w!=0u && correctionRoom()){
    candidateRes[correctionStart()+flatIdx]=correctionPacket;
  }
  if(conicShare>0.){candidateRes[conicOffset(params.counts.z)+flatIdx]=vec4u(conicVec,bitcast<u32>(conicAmp));}
  textureStore(rawDirectOut, outCoord, vec4<f32>(shadowVis, aoVal));
  textureStore(rawSpecOut, outCoord, vec4<f32>(totalSpecDemod, spec4.a));
}

fn worldSeed(p: vec3f, n: vec3f) -> vec4f {
  let size = params.cameraPos.w;
  let slot = hashCell4(vec3i(floor(p/size)),normalBucket6(n),params.counts.y);
  let bucket = hashMeta[slot];
  var sum = vec3f(0.0);
  var center = vec3f(0.0);
  var weight = 0.0;
  var support = 0.0;
  var y2 = 0.0;
  for (var i = 0u; i < min(24u,bucket.y); i++) {
    let g = gaussians[hashIndices[bucket.x+i]];if(g.emissiveId.w<0.){continue;}
    let gn = g.normalRgh.xyz;
    let delta = g.posArea.xyz - p;
    let d2 = dot(delta,delta);
    let plane = abs(dot(n+gn,delta))*.5;
    if (dot(n,gn) < .78 || plane > min(size * .050,.012) ||
        d2 >= size*size || dot(g.emissiveId.xyz,g.emissiveId.xyz) > 0.02) { continue; }
    let r = min(size*size, 6.0*g.posArea.w);
    let w = max(0.0,1.0-d2/max(r,0.0001));
    let w2 = w*w*smoothstep(.78,.975,dot(n,gn));
    // The primary path applies giGain only to the cosine proposal. The
    // complementary environment proposal does not have that multiplier.
    let scale = params.transBounds.x;
    let rgb = g.indirectSu.xyz * scale;
    let y = calcLuma(rgb);
    sum += w2 * rgb;
    center += w2 * delta;
    weight += w2;
    support += w2 * g.emissiveId.w;
    y2 += w2 * y*y;
  }
  if (weight < .05) { return vec4f(0.0); }
  let rgb = sum / weight;
  let y = calcLuma(rgb);
  let variance = max(0.0,y2/weight - y*y);
  let confidence = smoothstep(0.25,1.60,weight) * support / weight *
     (1.0-smoothstep(0.08,0.40,length(center)/(weight*size))) *
     (1.0-smoothstep(0.13,0.55,sqrt(variance)/max(0.015,y)));

    let coverageWeight=smoothstep(.05,.65,weight);
    let shift=length(center)/(weight*size);
    let validity=1.-smoothstep(.42,.85,shift);
    let usable=coverageWeight*validity;
    return vec4f(rgb,usable*(1.-smoothstep(.09,.35,sqrt(variance)/max(.002,y))));
}
