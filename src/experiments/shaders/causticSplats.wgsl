// Pass V6 (Gaussian Surfel Caustic Photon Splatting — < 0.4 ms):
// Concatenated after bvhCommon.wgsl.
//   Entry 1: traceCaustics   — Fires stratified photons from Light 0 into the transmissive bounding sphere,
//                              refracts/TIRs through glass BVH with Beer-Lambert volume absorption, and
//                              splats caustic irradiance into L0 surfels via fixed-point atomicAdd.
//   Entry 2: resolveCaustics — Atomically drains causticAccum and temporally filters into causticSmooth.

struct CausticParams {
  counts:      vec4<u32>, // x = numPhotons (16384), y = numLights, z = tableMask, w = frameIndex
  counts2:     vec4<u32>, // x = numL0, y = lightChanged, z = resetFlag, w = numInstances
  transBounds: vec4<f32>, // xyz = glass bounding sphere center, w = radius
  tuning:      vec4<f32>, // x = cellSize, y = causticGain, z = 0, w = 0
  lights:      array<Light, 8>,
  instances:   array<TlasInstance, 16>,
};

@group(0) @binding(0) var<uniform> params: CausticParams;
@group(0) @binding(1) var<storage, read> bvhNodes: array<BvhNode>;
@group(0) @binding(2) var<storage, read> triGeom: array<TriGeom>;
@group(0) @binding(3) var<storage, read> triShade: array<TriShade>;
@group(0) @binding(4) var<storage, read> hashMeta: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read> hashIndices: array<u32>;
@group(0) @binding(6) var<storage, read_write> causticAccum: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read> gaussians: array<Gaussian>;
@group(0) @binding(8) var<storage, read_write> causticSmooth: array<vec4<u32>>;


// The same cell can contain several surfaces. Match the object tag that
// labPipelines writes to the raster winner. Zero is the untracked fallback.
fn photonOwner(hit:HitInfo)->u32{
  if(!qr_rasterSlots){return 0u;}
  let id=hit.objectId;
  if(hit.transmission < -.05){return 131072u+id;}
  if(hit.instanceId>0u){return (hit.instanceId*128u-(id&63u))*64u;}
  if(id==0u){return 0u;}
  return select(1023u+id,2u*(id-1u),id>1024u);
}

fn photonBasis(sun:vec3f)->mat3x3f{
  let a=select((1.-sun.y)/max(1.e-18,dot(sun.xz,sun.xz)),1./max(1.,1.+sun.y),sun.y>=0.);
  let t=vec3f(1.-sun.x*sun.x*a,-sun.x,-sun.x*sun.z*a);
  return mat3x3f(t,cross(sun,t),sun);
}
fn photonF(cosAir:f32,ior:f32)->f32{
  let c=clamp(abs(cosAir),0.,1.);
  let t=sqrt(max(1.-(1.-c*c)/(ior*ior),0.));
  let a=(c-ior*t)/(c+ior*t);
  let b=(t-ior*c)/(t+ior*c);
  return .5*(a*a+b*b);
}
fn photonScale()->f32{return 8.;}
fn carryIndex(i:u32)->u32{return 8u*(photonMask+1u)+i;}
// Cull empty space at resolve without a separate volume or clear pass.
// Broad cells have pitch 2 * step. A query can reach 1.5 cells in
// either transverse dimension, at most 2 * 1.5 / .56 + 1 in depth
// (including the second slice). Cover both neighbours on every axis.
// Sharing the collision hints can only introduce extra probes.
fn markCell(cell:vec3i,layer:u32){
  let step=params.tuning.x;
  let scale=select(max(.003,step*.75)/(2.*step),1.,(layer&photonLayerMask)>=6u);
  let axis=(layer&photonLayerMask)%6u;
  let v=vec3f(cell);
  let p=select(select(v,v.yzx,axis<4u),v.zxy,axis<2u);
  let base=vec3i(floor(p*(scale/photonBinWidth)-.5));
  for(var i=0u;i<8u;i++){
    let b=base+vec3i((vec3u(i)>>vec3u(0u,1u,2u))&vec3u(1u));
    let tag=hashCell4(b,layer&~photonLayerMask,0xffffffffu);
    atomicOr(&causticAccum[(photonMask+1u+(tag&photonMask))*4u+3u],photonHint(tag));
  }
}
fn depositPhoton(cell:vec3i,power:vec3f,incoming:vec3f,layer:u32){
  let fixed=vec3u(clamp(power,vec3f(0.),vec3f(128.))*(65536.*photonScale())+.5);
  if(all(fixed==vec3u(0u))){return;}
  let key=photonKey(cell,layer);
  for(var j=0u;j<probes;j++){
    let slot=photonSlot(key.x,j)*4u;
    let claim=atomicCompareExchangeWeak(&causticAccum[slot+3u],0u,key.y);
    if(claim.exchanged || claim.old_value==key.y){
      if(claim.exchanged){
        markCell(cell,layer);
        if(j>0u){
          let home=4u*((key.x&photonMask)+photonMask+1u);
          atomicOr(&causticAccum[home+3u],photonHint(key.x));
        }
      }
      let rgb=vec3u(atomicAdd(&causticAccum[slot],fixed.x),
                    atomicAdd(&causticAccum[slot+1u],fixed.y),
                    atomicAdd(&causticAccum[slot+2u],fixed.z));
      let weight=dot(vec3f(fixed),vec3f(.2126,.7152,.0722));
      let d=bitcast<vec3u>(vec3i(round(incoming*weight)));
      let off=slot+4u*(photonMask+1u);
      let prev=vec3u(atomicAdd(&causticAccum[off],d.x),
                     atomicAdd(&causticAccum[off+1u],d.y),
                     atomicAdd(&causticAccum[off+2u],d.z));
      // The atomic returns the exact previous total in each channel. Signed
      // moments cross the boundary if both operands differ from the sum in sign.
      let wrap=(rgb+fixed)<rgb;
      let next=prev+d;
      let flip=bitcast<vec3i>((next^prev)&(next^d))<vec3i(0);
      if(any(wrap)||any(flip)){
        let a=select(vec3u(0u),vec3u(1u,32u,1024u),wrap);
        let unit=vec3u(1u<<15u,1u<<20u,1u<<25u);
        let b=select(vec3u(0u),select(unit,vec3u(0u)-unit,bitcast<vec3i>(d)<vec3i(0)),flip);
        atomicAdd(&causticAccum[carryIndex(slot/4u)],a.x+a.y+a.z+b.x+b.y+b.z);
      }
      return;
    }
  }
}


struct PhotonWave {
  o:mat2x3f,
  d:mat2x3f
};
fn waveHit(f:PhotonWave,d:vec3f,n:vec3f,t:f32)->mat2x3f{
  let a=f.o[0]+t*f.d[0];
  let b=f.o[1]+t*f.d[1];
  let proj=d*sign(dot(d,n))/max(abs(dot(d,n)),.0001);
  return mat2x3f(a-proj*dot(n,a),b-proj*dot(n,b));
}
fn waveNormal(hit:HitInfo,p:mat2x3f)->mat2x3f{
  let s=triShade[hit.triIdx];
  if(s.vNormPack.w<=.5){return mat2x3f();}
  let g=triGeom[hit.triIdx];
  let e=g.e1.xyz;
  let f=g.e2.xyz;
  let normal=cross(e,f);
  let n2=dot(normal,normal);
  if(n2<1.e-18){return mat2x3f();}
  let u=cross(f,normal)/n2;
  let v=cross(normal,e)/n2;
  let n0=decodeOctNormal(s.vNormPack.x);
  let da=decodeOctNormal(s.vNormPack.y)-n0;
  let db=decodeOctNormal(s.vNormPack.z)-n0;
  let I=hit.instanceId;
  var transform=mat3x3f(vec3f(1.,0.,0.),vec3f(0.,1.,0.),vec3f(0.,0.,1.));
  if(I>0u){
    let m=params.instances[I].invMatrix;
    transform=mat3x3f(m[0].xyz,m[1].xyz,m[2].xyz);
  }
  let map=transpose(transform);
  let pre=map*(n0+da*hit.uv.x+db*hit.uv.y);
  let s2=dot(pre,pre);
  if(s2<1.e-12){return mat2x3f();}
  // Derivative of a normalized vector, with the same orientation as
  // traceClosestHit on either side of the dielectric boundary.
  let scale=sign(dot(pre,hit.normal))*inverseSqrt(s2);
  let a=transform*p[0];
  let b=transform*p[1];
  let x=map*(da*dot(a,u)+db*dot(a,v));
  let y=map*(da*dot(b,u)+db*dot(b,v));
  return mat2x3f((x-hit.normal*dot(hit.normal,x))*scale,
                 (y-hit.normal*dot(hit.normal,y))*scale);
}
fn waveBend(w:PhotonWave,h:HitInfo,d:vec3f,outDir:vec3f,eta:f32,reflecting:bool)->PhotonWave{
  if(params.lights[0].posType.w<.5 && params.counts.w==0u){return w;}
  let p=waveHit(w,d,h.geomNormal,h.t);
  let dn=waveNormal(h,p);
  let n=h.normal;
  let c=-dot(n,d);
  let ct=max(-dot(n,outDir),.001);
  let signOffset=select(-.0015,.0015,reflecting);
  let factor=select(eta,1.,reflecting);
  let coeff=select(eta*c-ct,2.*c,reflecting);
  let slope=select(eta-eta*eta*c/ct,2.,reflecting);
  var r:PhotonWave;
  for(var i=0;i<2;i++){
    let dc=-dot(n,w.d[i])-dot(d,dn[i]);
    let deriv=factor*w.d[i]+coeff*dn[i]+slope*dc*n;
    // Near grazing incidence the linearized patch can grow without
    // bound. Limit it far above either supported grid spacing.
    let cap=vec3f(1.e5);
    r.o[i]=clamp(p[i]+dn[i]*signOffset,-cap,cap);
    r.d[i]=clamp(deriv-outDir*dot(outDir,deriv),-cap,cap);
  }
  return r;
}
fn waveDeposit(hit:HitInfo, energy:vec3f, incoming:vec3f, pitch:f32, layer:u32){
  let bucket=normalBucket6(hit.normal);
  let keyLayer=bucket+layer+photonOwner(hit)*16u;
  let p=photonAxes(hit.pos,bucket)/pitch;
  let n=photonAxes(hit.normal,bucket);
  let slope=-n.xy/n.z;
  // Flux per actual receiver area, then Lambertian radiance. The compact
  // quadratic basis partitions unity even when a hit crosses a cell.
  let flux=energy*(abs(n.z)/(PI*pitch*pitch));
  let mid=vec2i(floor(p.xy+.5));
  let t=p.xy-vec2f(mid);
  let w0=.5*(.5-t)*(.5-t);
  let w1=.75-t*t;
  let w2=.5*(.5+t)*(.5+t);
  let u=vec3f(w0.x,w1.x,w2.x);
  let v=vec3f(w0.y,w1.y,w2.y);
  for(var y=0;y<3;y++){
    for(var x=0;x<3;x++){
      let xy=mid+vec2i(x-1,y-1);
      let depth=p.z+dot(vec2f(xy)-p.xy,slope);
      depositPhoton(vec3i(xy,i32(floor(depth+.5))),flux*(u[x]*v[y]),incoming,keyLayer);
    }
  }
}


// Project the ray bundle onto the receiver. Magnification predicts missing
// samples at the weak rim. Widen only that footprint. The normalized tensor
// product below matches the compact quadratic kernel at unit stretch.
fn receiverKernel(u:f32)->f32{
  let a=abs(u);
  let r=max(0.,1.5-a);
  return select(.5*r*r,.75-u*u,a<.5);
}
fn finiteDeposit(h:HitInfo,energy:vec3f,incoming:vec3f,foot:mat2x3f,pitch:f32){
  let bucket=normalBucket6(h.normal);
  let a=photonAxes(foot[0],bucket).xy/pitch;
  let b=photonAxes(foot[1],bucket).xy/pitch;
  let densityArea=abs(a.x*b.y-a.y*b.x);
  let area=densityArea*select(1.,0.38,params.counts.x>=16384u);
  let fine=1.-select(smoothstep(.0002,.002,area),smoothstep(.00054,.0048,area),params.counts.x>=16384u);
  if(fine>0.){
    spreadEnergy(h,energy*fine,incoming,max(.003,params.tuning.x*.75),0u,select(2.25,2.06,params.counts.x>=16384u));
  }
  if(fine<1.){
    spreadEnergy(h,energy*(1.-fine),incoming,pitch,6u,clamp(sqrt(132.*densityArea),1.,3.));
  }
}
fn spreadEnergy(h:HitInfo,energy:vec3f,incoming:vec3f,pitch:f32,layer:u32,stretch:f32){
  if(stretch<=1.){waveDeposit(h,energy,incoming,pitch,layer);return;}
  let bucket=normalBucket6(h.normal);
  let keyLayer=bucket+layer+photonOwner(h)*16u;
  let p=photonAxes(h.pos,bucket)/pitch;
  let n=photonAxes(h.normal,bucket);
  let slope=-n.xy/n.z;
  let mid=vec2i(floor(p.xy+.5));
  let t=p.xy-vec2f(mid);
  let radius=i32(ceil(1.5*stretch-.5));
  let inv=1./stretch;
  var norm=vec2f(0.);
  var taps:array<vec2f,9>;
  for(var x=-radius;x<=radius;x++){
    let delta=(vec2f(f32(x))-t)*inv;
    let pair=vec2f(receiverKernel(delta.x),receiverKernel(delta.y));
    taps[4+x]=pair;
    norm+=pair;
  }
  let flux=energy*(abs(n.z)/(PI*pitch*pitch*norm.x*norm.y));
  for(var y=-radius;y<=radius;y++){
    let wy=taps[4+y].y;
    if(wy<=0.){continue;}
    for(var x=-radius;x<=radius;x++){
      let w=wy*taps[4+x].x;
      if(w<=0.){continue;}
      let xy=mid+vec2i(x,y);
      let depth=p.z+dot(vec2f(xy)-p.xy,slope);
      depositPhoton(vec3i(xy,i32(floor(depth+.5))),flux*w,incoming,keyLayer);
    }
  }
}
fn splatPhoton(hit:HitInfo, energy:vec3f, incoming:vec3f,foot:mat2x3f){
  let step=params.tuning.x;let pitch=max(.003,step*.75);
  let bucket=normalBucket6(hit.normal);
  let a=photonAxes(foot[0],bucket).xy/pitch;
  let b=photonAxes(foot[1],bucket).xy/pitch;
  let area=abs(a.x*b.y-a.y*b.x);
  // Below 0.2 grid cells per photon, at least five photons cover
  // a cell. At one cell per photon switch fully to the wider layer.
  let mixWide=smoothstep(.6,3.,area*3.);
  if(mixWide<1.){waveDeposit(hit,energy*(1.-mixWide),incoming,pitch,0u);}
  if(mixWide>0.){waveDeposit(hit,energy*mixWide,incoming,step*2.0,6u);}
}
fn traceClosestHit(orig: vec3<f32>, dir: vec3<f32>, tMin: f32, tMaxIn: f32) -> HitInfo {
  let invDirW = safeInvDir(dir);
  let numInst = min(params.counts2.w, 16u);
  var stack: array<u32, 32>;
  var bestT = tMaxIn;
  var bestTri = 0u;
  var bestU = 0.0;
  var bestV = 0.0;
  var bestInst = 0u;
  var didHit = false;

  for (var ii = 0u; ii < numInst; ii = ii + 1u) {
    let instIdx = numInst - 1u - ii;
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
        bestT,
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
        // The builder enforces one or two triangles per leaf. Test both
        // against the same interval. Strict comparisons keep the first tie.
        let last=firstTri+triCount-1u;
        let a=intersectTriangle(rOrig,rDir,triGeom[firstTri],tMin,bestT,1e-7);
        let b=intersectTriangle(rOrig,rDir,triGeom[last],tMin,bestT,1e-7);
        if(a.hit | b.hit){
          let second=b.hit & (!a.hit | (b.t<a.t));
          bestT=select(a.t,b.t,second);
          bestTri=select(firstTri,last,second);
          bestU=select(a.u,b.u,second);
          bestV=select(a.v,b.v,second);
          bestInst=instIdx;
          didHit=true;
        }
        if (sp == 0) { break; }
        sp = sp - 1;
        nodeMeta = stack[sp];
      } else {
        let node = bvhNodes[nodeMeta];
        let d4 = intersectBvh4(rNegOrigInv, rInvDir, tMin, bestT, node);
        let thresh = min(bestT, 1e29);
        var d0 = d4.x; var m0 = node.childMeta.x;
        var d1 = d4.y; var m1 = node.childMeta.y;
        var d2 = d4.z; var m2 = node.childMeta.z;
        var d3 = d4.w; var m3 = node.childMeta.w;
        if (min(min(d0, d1), min(d2, d3)) >= thresh) {
          if (sp == 0) { break; }
          sp = sp - 1;
          nodeMeta = stack[sp];
        } else {
          if (d0 > d1) { let td = d0; d0 = d1; d1 = td; let tm = m0; m0 = m1; m1 = tm; }
          if (d2 > d3) { let td = d2; d2 = d3; d3 = td; let tm = m2; m2 = m3; m3 = tm; }
          if (d0 > d2) { let td = d0; d0 = d2; d2 = td; let tm = m0; m0 = m2; m2 = tm; }
          if (d1 > d3) { let td = d1; d1 = d3; d3 = td; let tm = m1; m1 = m3; m3 = tm; }
          if (d1 > d2) { let td = d1; d1 = d2; d2 = td; let tm = m1; m1 = m2; m2 = tm; }
          if (d3 < thresh && sp < 32) { stack[sp] = m3; sp = sp + 1; }
          if (d2 < thresh && sp < 32) { stack[sp] = m2; sp = sp + 1; }
          if (d1 < thresh && sp < 32) { stack[sp] = m1; sp = sp + 1; }
          nodeMeta = m0;
        }
      }
    }
  }

  var info: HitInfo;
  info.hit = didHit;
  info.t = bestT;
  info.triIdx = bestTri;
  if (didHit) {
    let tg = triGeom[bestTri];
    let ts = triShade[bestTri];
    info.pos = orig + dir * bestT;
    let geomNL = ts.normalRgh.xyz;
    let smoothNL = interpolateTriNormal(ts, bestU, bestV);
    var geomN: vec3<f32>;
    var smoothN: vec3<f32>;
    if (bestInst == 0u) {
      geomN = normalize(geomNL);
      smoothN = normalize(smoothNL);
    } else {
      let im = params.instances[bestInst].invMatrix;
      geomN = normalize(vec3<f32>(
        dot(im[0].xyz, geomNL),
        dot(im[1].xyz, geomNL),
        dot(im[2].xyz, geomNL)
      ));
      smoothN = normalize(vec3<f32>(
        dot(im[0].xyz, smoothNL),
        dot(im[1].xyz, smoothNL),
        dot(im[2].xyz, smoothNL)
      ));
    }
    if (dot(smoothN, geomN) < 0.0) { smoothN = -smoothN; }
    let front = dot(geomN, dir) <= 0.0;
    info.isFrontFace = front;
    info.normal = select(-smoothN, smoothN, front);
    info.roughness = ts.normalRgh.w;
    info.albedo = ts.albedoMet.xyz;
    info.metalness = ts.albedoMet.w;
    info.emissive = ts.emissiveTrans.xyz;
    let w0 = 1.0 - bestU - bestV;
    info.uv=vec2f(bestU,bestV);info.instanceId=bestInst;info.geomNormal=geomN;
    info.objectId=u32(abs(ts.vNormPack.w))>>8u;
    info.atlasIdx = ts.uv2Meta.z;
    info.flipY = ts.uv2Meta.w;
    info.transmission = ts.emissiveTrans.w;
    info.ior = max(tg.v0.w, 1.0);
    info.attenuationDist = tg.e1.w;
  }
  return info;
}

@compute @workgroup_size(64, 1, 1)
fn traceCaustics(@builtin(global_invocation_id) gid: vec3<u32>) {
  let sphere=(params.counts.w&(1u<<gid.y))!=0u;
  let solar=(params.counts.w&(256u<<gid.y))!=0u;
  if(!solar && !sphere && (gid.y!=0u || params.counts.w!=0u)){return;}
  var idx = gid.x;
  let budget=params.counts.x;
  let dense=sphere && budget>=16384u && params.lights[gid.y].colorInt.w>2.*params.tuning.x;

  let requested=select(budget,budget+budget/2u,dense);
  let numPhotons=select(budget,budget*5u/2u,requested>budget);

  if (idx >= numPhotons) { return; }
  if(dense && numPhotons==40960u){
    // Residue i contributes an odd multiple of 2^i. Every group
    // reaches each lane residue exactly once. For each lane this
    // translates the group index modulo the number of groups.
    let lane=idx&31u;
    let permuted=select(0u,1419u,(lane&1u)!=0u)+
                 select(0u,898u,(lane&2u)!=0u)+
                 select(0u,212u,(lane&4u)!=0u)+
                 select(0u,2296u,(lane&8u)!=0u)+
                 select(0u,4304u,(lane&16u)!=0u);
    idx=((idx&~31u)+permuted)%40960u;
  }
  if (params.counts.y == 0u || params.counts2.x == 0u) { return; }
  if (params.transBounds.w <= 1e-4 || params.tuning.x <= 1e-5 || params.tuning.y <= 1e-5) { return; }

  let frame = 0u;
  var seed = pcgHash(idx * 1973u + frame * 9277u + 31337u);

  // Cranley-Patterson shifted Hammersley 2D low-discrepancy sample across all photons
  var frameSeed = pcgHash(frame * 9277u + 2654435761u);
  let shift = vec2<f32>(randFloat(&frameSeed), randFloat(&frameSeed));
  let uSample = vec2<f32>(
    fract((f32(idx) + 0.5) / f32(numPhotons) + shift.x),
    fract(f32(reverseBits(idx)) * (1.0 / 4294967296.0) + shift.y)
  );

  let L = params.lights[gid.y];
  let center = params.transBounds.xyz;
  let radius = params.transBounds.w;

  var rayOrig: vec3<f32>;
  var rayDir: vec3<f32>;
  var photonFlux: vec3<f32>;
  var wave:PhotonWave;
  var firstMaxT: f32;

  if(sphere){
    // A diffuse sphere has uniform radiance over its projected disk and
    // equal radiant intensity in every direction. Sample direction first,
    // then a point on the disk facing that direction. The cone encloses
    // all possible source points, including near-grazing rays.
    let delta=center-L.posType.xyz;
    let dist=length(delta);
    let axis=select(vec3f(0.,1.,0.),delta/max(1.e-5,dist),dist>1.e-5);
    let r=L.colorInt.w;
    let uv=vec2f(f32(idx*1458954049u),f32(idx*3242174889u))*(1./4294967296.);
    let xy=sampleDiskOffset(uv.yx)*r;
    let z=sqrt(max(0.,r*r-dot(xy,xy)));
    let halfWidth=sqrt(max(0.,radius*radius-xy.y*xy.y));
    if(halfWidth==0.){return;}
    let bounds=clamp((vec2f(-halfWidth,halfWidth)-xy.x)/max(dist,.00001),vec2f(0.),vec2f(1.));
    let sin2=bounds*bounds;
    let gaps=sin2/(1.+sqrt(1.-sin2));
    let forward=gaps.y-gaps.x;
    var backward=0.;
    if(dist<radius+r){
      // Backward rays can only hit from the overlap cap. Its normals
      // must face the glass axis by at least capCos. Perpendicular
      // emission to that rim is the most backward possible direction.
      let capCos=clamp((dist*dist+r*r-radius*radius)/max(2.*dist*r,1.e-10),0.,1.);
      let limit=sqrt(1.-capCos*capCos);
      backward=max(0.,min(1.-gaps.x,limit)-(1.-gaps.y));
    }
    let extent=forward+backward;
    if(extent<=0.){return;}
    let offset=extent*uSample.x;
    let cosTheta=select(1.-gaps.x-offset,gaps.y-1.-(offset-forward),offset>forward);
    let sinTheta=sqrt(max(0.,1.-cosTheta*cosTheta));
    let phi=TWO_PI*select(uSample.y,fract(f32(idx*1640531527u)*(1./4294967296.)+shift.y),dense && numPhotons==40960u);
    let side=photonBasis(-axis)*vec3f(cos(phi),sin(phi),0.);
    rayDir=normalize(sinTheta*side+cosTheta*axis);
    let radial=cosTheta*side-sinTheta*axis;
    let binormal=cross(axis,side);
    rayOrig=L.posType.xyz+xy.x*radial+xy.y*binormal+z*rayDir;
    let span=mat3x3f(radial,binormal,rayDir);
    let solidAngle=TWO_PI*extent;
    let spacing=sqrt(solidAngle/f32(budget));
    wave.d=mat2x3f(span[0]*spacing,span[1]*spacing);
    photonFlux=L.colorInt.xyz*(solidAngle/f32(numPhotons));
    firstMaxT=dist+radius+r+.002;
  }else if (L.posType.w < 0.5) {
    // Point / area light: sample uniformly inside solid-angle cone subtending transBounds
    let lightPos = L.posType.xyz;
    let toCenter = center - lightPos;
    let distC = length(toCenter);
    let axis = select(vec3<f32>(0.0, -1.0, 0.0), toCenter / max(distC, 1e-4), distC > 1e-4);
    let sinMax = min(0.99, radius / max(distC, 0.05));
    let cosMax = sqrt(max(1.0 - sinMax * sinMax, 0.0));
    let cosTheta = mix(cosMax, 1.0, uSample.x);
    let sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
    let phi = TWO_PI * uSample.y;
    let tbn = buildTBN(axis);
    let localDir = vec3<f32>(sinTheta * cos(phi), sinTheta * sin(phi), cosTheta);

    rayOrig = lightPos;
    rayDir = normalize(tbn * localDir);
    let solidAngle = TWO_PI * (1.0 - cosMax);
    photonFlux = L.colorInt.xyz * (solidAngle / f32(numPhotons));
    firstMaxT = distC + radius + 1.0;
  } else {
    // Directional light: sample disk of radius transBounds.w orthogonal to -lightDir
    let lLen = length(L.posType.xyz);
    if (lLen < 1e-5) { return; }
    let axisToSun = L.posType.xyz / lLen;
    let sampleSun=vec2f(f32(idx*1458954049u),f32(idx*3242174889u))*(1./4294967296.);
    let diskUV=sampleDiskOffset(sampleSun)*max(0.,L.colorInt.w);
    let toLight=normalize(axisToSun+photonBasis(axisToSun)*vec3f(diskUV,0.));
    rayDir = -toLight;
    let frameLight=photonBasis(toLight);
    let tbn=mat3x3f(-frameLight[0],frameLight[1],-toLight);
    let disk=sampleDiskOffset(uSample)*radius;
    let launchDist = radius + 15.0;

    var projected=disk;
    var diskArea=PI*radius*radius;
    if(params.counts.z>0u){
      let M=params.instances[params.counts.z].worldMatrix;
      let toLocal=transpose(mat3x3f(M[0].xyz,M[1].xyz,M[2].xyz));
      let u=(toLocal*tbn[0])*params.tuning.yzw;
      let v=(toLocal*tbn[1])*params.tuning.yzw;
      // A unit disk transformed by the triangular factor of the 2x2
      // projected shape matrix. Its determinant is the sampling Jacobian.
      let area=length(cross(u,v));
      let l=length(u);
      if(l>1.e-6 && area>1.e-10){
        let unit=disk/radius;
        projected=vec2f(l*unit.x,(dot(u,v)*unit.x+area*unit.y)/l);
        diskArea=PI*area;
      }
    }
    rayOrig=center+toLight*launchDist+tbn[0]*projected.x+tbn[1]*projected.y;

    let spacing=sqrt(diskArea/f32(numPhotons));
    wave.o=mat2x3f(tbn[0]*spacing,tbn[1]*spacing);
    photonFlux = L.colorInt.xyz * (diskArea / f32(numPhotons));
    firstMaxT = launchDist + radius + 10.0;
  }

  // First hit: must intersect transmissive glass
  let hit = traceClosestHit(rayOrig, rayDir, 0.001, firstMaxT);
  if (!hit.hit || hit.transmission <= 0.05) { return; }

  // Enter glass surface via Snell refraction with zero-cost Monte Carlo Spectral RGB Cauchy Dispersion
  let specMask=vec3f(1.); let dispShift=0.;
  // The direct-light pass already transports the straight-through term.
  // Keep photons for paths deflected by a lens, prism or internal reflection.
  var bent = false;
  var inGlass = true;
  var attenCol = hit.albedo;
  var attenDist = hit.attenuationDist;

  let ior0 = max(hit.ior + dispShift, 1.02);
  let eta0 = 1.0 / ior0;
  let refractDir0 = refract(rayDir, hit.normal, eta0);
  if (dot(refractDir0, refractDir0) < 1e-4) { return; }

  var throughput = specMask * hit.transmission * (1.0 - photonF(dot(-rayDir, hit.normal), ior0));
  if (max(throughput.x, max(throughput.y, throughput.z)) < 1e-4) { return; }

  var orig = hit.pos - hit.normal * 0.0015;
  var dir = normalize(refractDir0);
  wave=waveBend(wave,hit,rayDir,dir,eta0,false);

  // Trace up to 6 bounces through glass (refraction, Beer-Lambert, TIR) until opaque diffuse receiver
  for (var b = 0u; b < 6u; b = b + 1u) {
    let h = traceClosestHit(orig, dir, 0.001, 40.0);
    if (!h.hit) { return; }

    if (inGlass) {
      throughput = throughput * beerLambert(attenCol, attenDist, h.t);
      if (max(throughput.x, max(throughput.y, throughput.z)) < 1e-4) { return; }
    }

    if (h.transmission > 0.05) {
      let iorStep = max(h.ior + dispShift, 1.02);
      let etaStep = select(1.0 / iorStep, iorStep, inGlass);
      let tDir = refract(dir, h.normal, etaStep);
      if (dot(tDir, tDir) < 1e-4) {
        // Total Internal Reflection — stay inside current medium
        bent = true;
        let bounce=normalize(reflect(dir,h.normal));
        wave=waveBend(wave,h,dir,bounce,etaStep,true);
        dir=bounce;
        orig = h.pos + h.normal * 0.0015;
      } else {
        let nextDir = normalize(tDir);
        let cosAir = select(abs(dot(dir, h.normal)), abs(dot(nextDir, h.normal)), inGlass);
        throughput = throughput * (1.0 - photonF(cosAir, iorStep));
        if (max(throughput.x, max(throughput.y, throughput.z)) < 1e-4) { return; }
        if (!inGlass) {
          attenCol = h.albedo;
          attenDist = h.attenuationDist;
        }
        wave=waveBend(wave,h,dir,nextDir,etaStep,false);
        dir = nextDir;
        orig = h.pos - h.normal * 0.0015;
        inGlass = !inGlass;
        if (!inGlass) {
          let delta = dir - rayDir;
          bent = bent || dot(delta, delta) > 1e-8;
        }
      }
    } else {
      // Parallel panes displace a beam but do not focus it. Adding a second
      // estimate on the coarse surfel grid would duplicate the glass shadow.
      if (!inGlass && !bent) { return; }

      if(!inGlass && h.metalness<.99){
        let foot=waveHit(wave,dir,h.geomNormal,h.t);
        if(sphere && L.colorInt.w>2.*params.tuning.x){
        finiteDeposit(h,photonFlux*throughput,-dir,foot,params.tuning.x*2.0);
      }else{splatPhoton(h,photonFlux*throughput,-dir,foot);}
      }
      return;
    }
  }
}

@compute @workgroup_size(64,1,1)
fn resolveCaustics(@builtin(global_invocation_id) gid:vec3u){
  let i=gid.x;
  if(i>photonMask || params.counts.x==0u){return;}
  let slot=i*4u;
  let low=vec3u(atomicExchange(&causticAccum[slot],0u),
                atomicExchange(&causticAccum[slot+1u],0u),
                atomicExchange(&causticAccum[slot+2u],0u));
  let key=atomicExchange(&causticAccum[slot+3u],0u);
  let off=slot+4u*(photonMask+1u);
  let moment=bitcast<vec3i>(vec3u(atomicExchange(&causticAccum[off],0u),
                atomicExchange(&causticAccum[off+1u],0u),
                atomicExchange(&causticAccum[off+2u],0u)));
  let mask=atomicExchange(&causticAccum[off+3u],0u);
  // RGB uses unsigned lanes, moments are balanced radix 32. Add all
  // biases together to cancel borrows before extracting individual lanes.
  let high=atomicExchange(&causticAccum[carryIndex(i)],0u);
  let top=(vec3u(high)>>vec3u(0u,5u,10u))&vec3u(31u);
  let bias=16u*((1u<<15u)+(1u<<20u)+(1u<<25u));
  let turn=vec3i((vec3u(high+bias)>>vec3u(15u,20u,25u))&vec3u(31u))-vec3i(16);
  let flux=round((vec3f(low)+4294967296.*vec3f(top))/photonScale());
  let axis=round((vec3f(moment)+4294967296.*vec3f(turn))/photonScale());
  causticSmooth[i]=vec4u(vec3u(min(flux,vec3f(4294967040.))),key);
  causticSmooth[i+photonMask+1u]=vec4u(bitcast<vec3u>(vec3i(clamp(axis,vec3f(-2147483648.),vec3f(2147483520.)))),mask);
}
