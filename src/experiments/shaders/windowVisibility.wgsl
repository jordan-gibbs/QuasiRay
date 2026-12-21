fn lensDiskRadiance(transmitted:bool,path:GlassPath,sun:vec3f,internal:bool)->vec3f{
  let h=path.surface;
  if(!h.hit){return glassEndpoint(path,sun);}
  let p=h.pos+h.geomNormal*.0002;
  let n=h.normal;
  let r=clamp(h.roughness,.04,1.);
  let v=-path.dir;
  let color=sampleHitAlbedo(h);
  let f0=mix(surfaceDielectricF0(h),color,h.metalness);
  let diffuse=(1.-envBRDFApprox(f0,r,max(.001,dot(n,v))))*color*(1.-h.metalness);
  if(internal && r>.24 && h.metalness<.06){
    let total=lensBounce(h,true);
    if(total.w>.95){
      return path.weight*(h.emissive+total.rgb*(diffuse+envBRDFApprox(f0,r,max(.001,dot(n,v)))));
    }
  }
  var outgoing=h.emissive;
  for(var i=0u;i<min(params.counts.x,8u);i++){
    let area=params.lights[i].posType.w< -0.5;
    let light=glassLightAt(i,h.pos,select(vec2f(0.),vec2f(.5),area));
    let nl=dot(n,light.dir);
    if(nl<=0. || dot(h.geomNormal,light.dir)<=0.){continue;}
    let lamp=params.lights[i];
    var visibility=-1.;
    if(i==0u && opticalSun[opticalBranch]!=0xffffffffu){
      visibility=bitcast<f32>(opticalSun[opticalBranch]);
    }else{
      let radius=lamp.colorInt.w;
      if(lamp.posType.w>=.5 && radius>0. && radius<.3 && nl>radius+.002 &&
          dot(h.geomNormal,light.dir)>radius+.002 && params.aperturePadding[0].w<.5){
        visibility=diskVisibility(p,light.dir,radius,.0001,light.maxT,true,i==0u);
      }
      if(visibility<0.){
        visibility=binaryVisibility(p,light.dir,.0001,light.maxT);
      }
      if(i==0u && lamp.posType.w>=.5){opticalSun[opticalBranch]=bitcast<u32>(visibility);}
    }
    if(visibility>0.){
      outgoing+=visibility*light.flux*nl*(diffuse*INV_PI+evalDirectGGX(n,v,light.dir,f0,r));
    }
  }
  let bounce=lensBounce(h,false);
  var indirect=vec3f(0.);
  if(bounce.w<.999){
  for(var j=0u;j<4u;j++){
    let u=vec2f((f32(j)+.5)*.25,fract(.137+.381966*f32(j)));
    let dir=sampleCosineHemisphere(u,n);
    let other=traceClosestHit(p,dir,.0001,120.);
    if(!other.hit){
      indirect+=evalEnvRadiance(dir,sun);
    }else{
      let cached=queryGaussianCacheIrrad(other.pos,other.normal);
      indirect+=other.emissive+sampleHitAlbedo(other)*cached.rgb*(1.-other.metalness);
    }
  }
  }

    let gloss=envBRDFApprox(f0,r,max(.001,dot(n,v)))*evalMultiScatterGGX(f0,r,max(.001,dot(n,v)));
    return path.weight*(outgoing+(diffuse+gloss)*mix(indirect*.25,bounce.rgb,bounce.w));
}
// The pixel footprint is estimated only inside one optical surface.
// Keep two independent derivatives. Collapsing to a single diagonal
// causes a line viewed through the bevel to change with pixel parity.
struct LensFootprint {
  dx: vec3f,
  dy: vec3f,
  nx: vec3f,
  ny: vec3f,
  valid: bool,
};
fn lensFootprint(c:vec2i,wp:vec4f,n:vec3f,g:vec3f,mat:vec4f,key:f32,cosV:f32)->LensFootprint{
  var out:LensFootprint;
  if(cosV<=.12 || dot(n,g)<.94){return out;}
  for(var axis=0;axis<2;axis++){
    var slope=vec3f(0.);
    var extent=vec3f(0.);
    var count=0.;
    for(var signBit=0;signBit<2;signBit++){
      let step=2*signBit-1;
      let at=c+select(vec2i(step,0),vec2i(0,step),axis==1);
      if(any(vec2u(at)>=params.dims.zw)){continue;}
      let q=textureLoad(worldPosTex,at,0);
      let normal=textureLoad(worldNormTex,at,0);
      let m=textureLoad(matExtraTex,at,0);
      if(q.w<=.5 || normal.w>.045 || dot(normal.xyz,n)<.94 ||
         m.r<=.05 || m.g!=mat.g || textureLoad(albedoMetTex,at,0).w!=key){continue;}
      let diff=q.xyz-wp.xyz;
      let other=normalize(normal.xyz);
      if(abs(dot(diff,n+other))>max(.0004,.12*length(diff))){continue;}
      slope+=(other-n)*f32(step);
      extent+=diff*f32(step);
      count+=1.;
    }
    if(count==0.){return out;}
    if(axis==0){out.dx=extent/count;out.nx=slope/count;}
    else{out.dy=extent/count;out.ny=slope/count;}
  }
  out.valid=true;
  return out;
}

// A directory entry for every 8x8 tile precedes a compact pool. Only
// glass or sun boundary tiles reserve storage, in blocks of 64 vec4s.
// A glass tile stores four intersections plus three endpoint visibilities.
// A receiver tile needs one block. Exhaustion falls back to live rays.
struct OpticalPool {
  tiles:atomic<u32>,
  visible:atomic<u32>, // uses existing padding before the 16-byte entries
  entries:array<vec4u>,
};
@group(0) @binding(25) var<storage,read_write> opticalPool:OpticalPool;
fn polishedInterface(n:vec4f,p:vec4f,am:vec4f)->bool{
  return p.w>.5 && n.w<=.045 && dot(n.xyz,n.xyz)>.05 && am.w>=0.;
}

// Use exactly the same clipped front samples as the secondary grid, including
// static paths. Finish the count before deciding which grid traces the glass.
@compute @workgroup_size(8,8)
fn countOptical(@builtin(global_invocation_id) id:vec3u){
  if(any(id.xy>=params.dims.xy) || any(id.xy*params.counts.w>=params.dims.zw)){return;}
  let c=vec2i(id.xy*params.counts.w);
  if(textureLoad(matExtraTex,c,0).r<=.05){return;}
  if(polishedInterface(textureLoad(worldNormTex,c,0),textureLoad(worldPosTex,c,0),
                       textureLoad(albedoMetTex,c,0))){
    let size=min(vec2u(params.counts.w),params.dims.zw-vec2u(c));
    atomicAdd(&opticalPool.visible,size.x*size.y);
  }
}

const fullOpticalArea=225000u;
fn shareOptical(n:vec4f,p:vec4f,am:vec4f)->bool{
  return (params.lightMotion.w&2048u)!=0u && polishedInterface(n,p,am) &&
         atomicLoad(&opticalPool.visible)<=fullOpticalArea;
}
var<workgroup> needsTile:atomic<u32>;
var<workgroup> assignedTile:u32;
var<private> receiverSlot:u32;
var<private> opticalSlot:u32;
var<private> opticalNext:u32;
// Spend the shared budget on the first four intersections of more
// pixels. This limits storage only, never the number of traced bounces.
const opticalDepth=4u;
const opticalStride=opticalDepth+1u;
var<private> opticalSun:vec4u;
var<private> opticalBranch:u32;

fn prepareOptics(id:vec2u,lane:u32,glass:bool,request:bool){
  // The mode is uniform. All lanes, including padding, reach both
  // barriers in capture mode. A replay never allocates or synchronizes.
  let mode=(params.lightMotion.x>>12u)&3u;
  if(mode==0u){return;}
  let dims=(params.dims.zw+7u)/8u;
  let tile=id.x/8u+(id.y/8u)*dims.x;
  let channel=select(1u,0u,glass);
  var slot=0u;
  if(mode==1u){
    if(request){atomicStore(&needsTile,1u);}
    workgroupBarrier();
    if(lane==0u){
      if(atomicLoad(&needsTile)!=0u){
        let blocks=select(1u,opticalStride,glass);
        let first=dims.x*dims.y+atomicAdd(&opticalPool.tiles,blocks)*64u;
        if(first+64u*blocks<=arrayLength(&opticalPool.entries)){assignedTile=first;}
      }
      // Allocate glass first. The later sun dispatch owns only the second
      // directory word. A full pool always falls back to fresh traversal.
      opticalPool.entries[tile][channel]=assignedTile;
    }
    workgroupBarrier();
    slot=assignedTile;
  }else{
    slot=opticalPool.entries[tile][channel];
  }
  let pixel=select(0u,slot+lane,slot!=0u);
  if(glass){opticalSlot=pixel;}else{receiverSlot=pixel;}
}

fn traceOpticalHit(p:vec3f,d:vec3f,t:f32,media:GlassMedia)->HitInfo{
  let inverse=media.outer.w/media.inner.w;
  criticalCosine2=1.-inverse*inverse;
  exitId=media.ids&255u;
  let canStore=opticalSlot>0u && opticalNext<opticalDepth;
  let slot=opticalSlot+64u*opticalNext;
  opticalNext++;
  let replay=(params.lightMotion.x&8192u)!=0u;
  opticalRecord=vec4u(0u);
  if(canStore && replay){opticalRecord=opticalPool.entries[slot];}
  let hit=traceOpticalSurface(p,d,t,120.,false);
  if(canStore && !replay){opticalPool.entries[slot]=opticalRecord;}
  criticalCosine2=0.;
  return hit;
}
fn walkOpticalBeam(origin:vec3f, incident: vec3<f32>, start: GlassMedia,
             cone: f32, px: vec2<u32>, frame: u32, salt: u32, limit: u32,
             primary: bool, optical: bool, sheetSite: i32,
             branch: ptr<function, InternalReflection>) -> GlassPath {
  var ray = incident;
  var media = start;
  var weight = vec3<f32>(1.0);
  var h:HitInfo;
  var segment=origin;
  var i = 0u;
  // A buried boundary changes membership only. Bound the extra queries
  // separately so it does not consume a real refraction bounce.
  for (var step = 0u; step < limit + 4u && i < limit; step++) {
    // The initial segment has a different origin bias but uses the same
    // traversal as every subsequent interface. Keep one call site in WGSL.
    h=traceOpticalHit(segment,ray,select(.00005,.0001,step==0u),media);
    if (!h.hit) { return GlassPath(segment, limit - i - 1u, h, ray, weight); }
    weight *= exp(-media.inner.xyz * h.t);
    if (max(weight.r, max(weight.g, weight.b)) < 0.0005) { break; }
    if (h.transmission <= 0.05) {
      return GlassPath(segment, limit - i - 1u, resolveHitSurface(h, ray, cone), ray, weight);
    }
    let next = crossInterface(media, h);
    var newOrigin = h.pos + ray * 0.0001;
    if (buriedExit(media, h)) {
      directBeam.ox+=h.t*directBeam.dx;
      directBeam.oy+=h.t*directBeam.dy;
      media = next;
    } else {
      h = resolveHitSurface(h, ray, cone);
      let eta = media.inner.w / select(next.inner.w, max(h.ior, 1.0), h.thinWall);
      let paired=sheetSite>=0 && h.thinWall && h.ior>1.0001;
      let u=vec2f(.5,fract(f32(sheetSite)/3.+.25+f32(i)*.381966));
      let cls=select(h.roughness,0.,paired && sheetSite==3);
      let facet = scatterGlass(ray, h.normal, h.geomNormal, eta, cls,h.thinWall && !paired,
                               select(pixelR2Sample(px, frame, salt + i * 2u),u,paired));
      let roll = randIndep(px, frame, salt + i * 2u + 1u);
      let tir = facet.F >= 1.0;
      let slope=hitBeam(directBeam,h,ray);
      if(primary && !h.thinWall && eta>1.0001 && slope.valid){
        let change=abs(dot(directBeam.dx,h.normal)+dot(ray,slope.nx))
                  +abs(dot(directBeam.dy,h.normal)+dot(ray,slope.ny));
        let cutoff=sqrt(1.-1./(eta*eta));
        let gap=abs(-dot(ray,h.normal)-cutoff);
        let width=max(.00001,change);
        ambiguity=max(ambiguity,1.-smoothstep(.25*width,width,gap));
      }
      var side = 1.0;
      if (tir || (!primary && !optical && roll < facet.F)) {
        directBeam=nextBeam(directBeam,slope,ray,h.normal,eta,facet.reflected,true);
        ray = facet.reflected;
        weight *= facet.reflectG;
      } else {
        // A polished lens keeps the first rear-surface reflection. For the
        // rest of its interfaces, follow transmission with Fresnel weighting
        // instead of randomly switching which softbox reflection is visible.
        // A totally reflecting side cannot spawn a transmitted branch.
        // Save the first partial rear reflection even after such sides.
        if(primary && !h.thinWall && h.roughness<=.045){
          if(i==0u && !h.isFrontFace && dot(h.normal,nearPlane.xyz)>.985 &&
              nearPlane.w>0. && (media.ids&255u)==h.materialId){
            let beer=weight*weight;
            let scale=1./max(vec3f(.0001),1.-beer*facet.F*nearPlane.w);
            nearMirror=beer*scale*facet.F;
          }else if(i==1u && h.isFrontFace && any(nearMirror>vec3f(0.)) &&
                   (*branch).total>0. && media.inner.w==1.){
            farPlane=vec4f(h.normal,facet.F);
            (*branch).total=0.;
          }else if(i==2u && !h.isFrontFace && farPlane.w>0. &&
                   (media.ids&255u)==h.materialId && (*branch).total>0.){
            let singlePass=glassTint(sampleHitAlbedo(h),false)*exp(-media.inner.xyz*h.t);
            let parallel=saturate(dot(h.normal,farPlane.xyz));
            let back=farPlane.w;
            let loops=singlePass*singlePass*(back*facet.F);
            let scale=1./max(vec3f(.0001),1.-loops);
            let local=parallel*parallel;
            let reflected=weight*singlePass*(facet.F*(1.-back))*scale;
            (*branch).weight+=local*reflected/(*branch).total;
            weight*=mix(vec3f(1.),scale,local);
          }
        }
        if (primary && (!optical || (*branch).total==0.)) {
          let w = weight * (facet.F * facet.reflectG);
          let importance = dot(w, vec3<f32>(0.2126, 0.7152, 0.0722));
          (*branch).total += importance;
          if (roll * (*branch).total < importance) {
            (*branch).remaining = limit - i - 1u;
            (*branch).origin = h.pos + h.geomNormal * 0.0002;
            rearBeam=nextBeam(directBeam,slope,ray,h.normal,eta,facet.reflected,true);
            (*branch).dir = facet.reflected;
            (*branch).media = media;
            (*branch).weight = w / max(importance, 1e-8);
          }
        }
        if (primary || optical) { weight *= 1.0 - facet.F; }
        weight *= glassTint(sampleHitAlbedo(h), h.thinWall) * (facet.transmitG * h.transmission);
        media = next;
        directBeam=nextBeam(directBeam,slope,ray,h.normal,eta,facet.transmitted,false);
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
// Ray differentials in world units per display pixel. Propagate only
// within the same smooth medium. A discontinuity falls back to a ray.
struct OpticalRay {
  ox:vec3f, oy:vec3f, dx:vec3f, dy:vec3f,
}
var<private> spread:f32;
var<private> ambiguity:f32;
var<private> directBeam:OpticalRay;
var<private> rearBeam:OpticalRay;
var<private> nearPlane:vec4f;
var<private> nearMirror:vec3f;
var<private> farPlane:vec4f;

fn changeNormal(n:vec3f,d:vec3f)->vec3f{
  return d-dot(n,d)*n;
}
fn bendRay(ray:vec3f,n:vec3f,d:vec3f,dn:vec3f,eta:f32,targetRay:vec3f,bounce:bool)->vec3f{
  let ci= -dot(n,ray);
  let dc= -dot(d,n)-dot(ray,dn);
  if(bounce){return d+2.*(dc*n+ci*dn);}
  let ct=max(.025,-dot(n,targetRay));
  return eta*d+(eta*ci-ct)*(dn-n*(eta*dc/ct));
}
fn cameraBeam(f:LensFootprint,ray:vec3f,n:vec3f,len:f32,eta:f32,targetRay:vec3f,bounce:bool)->OpticalRay{
  var b:OpticalRay;
  if(f.valid && len>.0001){
    b.ox=f.dx;b.oy=f.dy;
    b.dx=bendRay(ray,n,changeNormal(ray,f.dx)/len,f.nx,eta,targetRay,bounce);
    b.dy=bendRay(ray,n,changeNormal(ray,f.dy)/len,f.ny,eta,targetRay,bounce);
  }
  return b;
}
fn hitBeam(b:OpticalRay,h:HitInfo,ray:vec3f)->LensFootprint{
  var f:LensFootprint;
  let g=h.geomNormal;
  let cosine=dot(g,ray);
  if(cosine>= -.025 || h.roughness>.045 || h.thinWall){return f;}
  let tx=b.ox+b.dx*h.t;
  let ty=b.oy+b.dy*h.t;
  // Intersect both first-order rays with the actual triangle plane.
  f.dx=tx-ray*(dot(g,tx)/cosine);
  f.dy=ty-ray*(dot(g,ty)/cosine);
  f.valid=true;
  let s=triShade[h.triIdx];
  if(s.vNormPack.w<=.5){return f;}
  let n0=decodeOctNormal(s.vNormPack.x);
  let nu=decodeOctNormal(s.vNormPack.y)-n0;
  let nv=decodeOctNormal(s.vNormPack.z)-n0;
  if(dot(nu,nu)+dot(nv,nv)<1e-12){return f;}
  let tg=triGeom[h.triIdx];
  let u=cross(tg.e2.xyz,s.normalRgh.xyz);
  let v=cross(s.normalRgh.xyz,tg.e1.xyz);
  let det=dot(tg.e1.xyz,u);
  if(abs(det)<1e-12){f.valid=false;return f;}
  var local=h.pos;
  var dx=f.dx;
  var dy=f.dy;
  var nt=mat3x3f(vec3f(1,0,0),vec3f(0,1,0),vec3f(0,0,1));
  if(h.instanceId!=0u){
    let m=params.instances[h.instanceId].invMatrix;
    let linear=mat3x3f(m[0].xyz,m[1].xyz,m[2].xyz);
    local=linear*local+m[3].xyz;
    dx=linear*dx;dy=linear*dy;
    nt=transpose(linear);
  }
  let offset=local-tg.v0.xyz;
  let nn=nt*(n0+nu*(dot(u,offset)/det)+nv*(dot(v,offset)/det));
  let scale=select(-1.,1.,dot(nn,h.normal)>0.)/(det*max(.00001,length(nn)));
  f.nx=changeNormal(h.normal,nt*(nu*dot(u,dx)+nv*dot(v,dx))*scale);
  f.ny=changeNormal(h.normal,nt*(nu*dot(u,dy)+nv*dot(v,dy))*scale);
  return f;
}
fn nextBeam(prev:OpticalRay,f:LensFootprint,ray:vec3f,n:vec3f,eta:f32,targetRay:vec3f,bounce:bool)->OpticalRay{
  var result:OpticalRay;
  if(f.valid){
    result.ox=f.dx;result.oy=f.dy;
    result.dx=bendRay(ray,n,prev.dx,f.nx,eta,targetRay,bounce);
    result.dy=bendRay(ray,n,prev.dy,f.ny,eta,targetRay,bounce);
  }
  return result;
}

// Intersect a unit-square pixel, projected along the ray onto the lamp's
// tangent plane, with the source disk. Each transverse quadrature sample
// integrates the complete longitudinal chord. Units are world metres.
fn diskFootprint(to:vec3f,ray:vec3f,axial:f32,r:f32,b:OpticalRay)->f32{
  let center=to-axial*ray;
  let dx=changeNormal(ray,b.ox+axial*b.dx);
  let dy=changeNormal(ray,b.oy+axial*b.dy);
  let x2=dot(dx,dx);
  let y2=dot(dy,dy);
  let dist=length(center);
  let reach=.5*(sqrt(x2)+sqrt(y2));
  if(dist+reach<=r){return 1.;}
  if(dist>=r+reach){return 0.;}
  let w=sqrt(max(x2,y2));
  if(w<1e-7){return select(0.,1.,dist<r);}
  let across=select(dx,dy,x2>=y2);
  let u=select(dy,dx,x2>=y2)/w;
  let v=cross(ray,u);
  let tx=dot(center,u);
  let ty=dot(center,v);
  let skew=dot(across,u);
  let step=dot(across,v);
  // The disk is bounded by two parallel edges of the pixel. Clip the
  // integration interval to the disk *within that strip*. A tiny source
  // near a skewed corner can otherwise fall between every sample.
  let height=abs(step);
  var lo=-.5;
  var hi=.5;
  if(height>1.e-8){
    let signedCenter=ty*sign(step);
    let edge=normalize(vec2f(height,-skew));
    let mid=dot(edge,vec2f(tx,signedCenter));
    let halfWidth=.5*w*edge.x;
    let a=max(-r,-halfWidth-mid);
    let b0=min(r,halfWidth-mid);
    if(b0<=a){return 0.;}
    let cut=clamp(vec2f(-r,r)*edge.y,vec2f(a),vec2f(b0));
    let span=edge.x*sqrt(max(vec2f(0.),vec2f(r*r)-cut*cut));
    let limits=(vec2f(signedCenter)+edge.y*cut+vec2f(-span.x,span.y))/height;
    lo=max(lo,limits.x);
    hi=min(hi,limits.y);
    if(hi<=lo){return 0.;}
  }
  const offsets=array<f32,8>(-.480144928,-.398333239,-.262766205,-.091717321,
                               .091717321,.262766205,.398333239,.480144928);
  const weights=array<f32,8>(.050614268,.111190517,.156853323,.181341892,
                             .181341892,.156853323,.111190517,.050614268);
  var area=0.;
  for(var i=0u;i<8u;i++){
    let at=.5*(lo+hi)+(hi-lo)*offsets[i];
    let x=tx-at*skew;
    let y=ty-at*step;
    let extent=sqrt(max(0.,r*r-y*y));
    let span=min(.5*w,x+extent)-max(-.5*w,x-extent);
    area+=weights[i]*max(0.,span);
  }
  return saturate((hi-lo)*area/w);
}

fn opticalEmitter(path:GlassPath,b:OpticalRay)->vec4f{
  let bound=select(120.,path.surface.t,path.surface.hit);
  var value=vec4f(0.);
  var nearest=bound;
  for(var i=0u;i<params.counts.x;i++){
    if(params.rects[i].v.w<=0.){continue;}
    let l=params.lights[i];
    let r=l.colorInt.w;
    let to=l.posType.xyz-path.segment;
    let axial=dot(path.dir,to);
    if(axial<=0. || axial-r>=bound || dot(to,to)<=r*r || r<=0.){continue;}
    let depth=max(0.,axial-bound);
    let area=diskFootprint(to,path.dir,axial,sqrt(max(0.,r*r-depth*depth)),b);
    if(area<=0.){continue;}
    let flux=l.colorInt.rgb/max(.00001,PI*r*r);
    let source=vec4f(flux,1.)*area;
    if(axial<nearest){
      value=source+(1.-area)*value;
      nearest=axial;
    }else{
      value+=(1.-value.w)*source;
    }
  }
  return value;
}
fn opticalDetail(c:vec2i,material:vec4f,wn:vec4f,wp:vec4f,am:vec4f)->vec3f{
  let ray=normalize(wp.xyz-params.cameraPos.xyz);
  let n=normalize(wn.xyz);
  let face=evalGeomNormal(worldPosTex,c,i32(params.dims.z),i32(params.dims.w),n);
  let g=select(face,n,dot(face,ray)>=0.);
  let ior=clamp(material.g,1.01,4.);
  let px=vec2u(c);
  let f=lensFootprint(c,wp,n,g,material,am.w,-dot(n,ray));
  let front=scatterGlass(ray,n,g,1./ior,wn.w,false,vec2f(.5));
  let len=distance(wp.xyz,params.cameraPos.xyz);
  var result=vec3f(0.);
  let transmit=(1.-front.F)*front.transmitG*glassTint(am.rgb,false);
  nearPlane=vec4f(n,front.F);
  nearMirror=vec3f(0.);
  farPlane=vec4f(0.);
  // Visibility survives intensity, color and local emitter edits. A
  // direction or radius change starts all three sun connections afresh.
  let sunSlot=opticalSlot+64u*opticalDepth;
  opticalSun=vec4u(0xffffffffu);
  if(opticalSlot>0u && (params.lightMotion.x&16384u)!=0u){
    opticalSun=opticalPool.entries[sunSlot];
  }
  var ghost:InternalReflection;
  for(var branch=0u;branch<3u;branch++){
    var media=airMedia();
    var origin=wp.xyz+g*.0002;
    var direction=front.reflected;
    var weight=vec3f(front.F*front.reflectG);
    var budget=glassBudget();
    directBeam=cameraBeam(f,ray,n,len,1./ior,direction,true);
    if(branch==1u){
      if(front.F>=1.){break;}
      media.inner=glassLayer(ior,glassAbsorption(am.w),select(1000.,1./max(material.a,1.e-6),material.a>0.));
      media.ids=u32(am.w);
      origin=wp.xyz-g*.0002;
      direction=front.transmitted;
      directBeam=cameraBeam(f,ray,n,len,1./ior,direction,false);
      weight=transmit;
    }else if(branch==2u){
      if(ghost.remaining==0u || ghost.total<.0001){break;}
      media=ghost.media;
      origin=ghost.origin;
      direction=ghost.dir;
      directBeam=rearBeam;
      weight=transmit*ghost.weight*ghost.total;
      budget=ghost.remaining;
    }
    let path=walkOpticalBeam(origin,direction,media,wn.w,px,0u,100u,budget,branch==1u,true,-1,&ghost);
    if(branch==1u && farPlane.w>0.){
      result*=1.+nearMirror*transmit*transmit/max(.00001,front.F);
    }
    if(branch==1u){
      let width2=dot(directBeam.dx,directBeam.dx)+dot(directBeam.dy,directBeam.dy);
      let unresolved=all(path.weight<=vec3f(0.));
      spread=select(ambiguity*smoothstep(.025,.1,sqrt(width2)),1.,unresolved);
    }
    opticalBranch=branch;
    let emitter=opticalEmitter(path,directBeam);
    result+=weight*path.weight*emitter.rgb;
    if(emitter.a<1.){
      result+=weight*(1.-emitter.a)*lensDiskRadiance(branch==1u,path,params.lights[0].posType.xyz,branch==2u);
    }
  }
  if(opticalSlot>0u){opticalPool.entries[sunSlot]=opticalSun;}
  return clamp(result*params.tuning.y,vec3f(0.),vec3f(65000.));
}

// Retain the native visibility footprint in transmissive scenes. The
// denoised low-resolution guide only locates potential boundaries. Use
// ordered intersections and the material of every interface to find
// the through-glass energy. A second blocker still occludes the light.

fn sunTransitions(c:vec2i)->u32 {
  let q=c/i32(params.counts.w);
  let edge=vec2i(params.dims.xy)-1;
  var lo=textureLoad(rawDirectIn,q,0).xyz;
  var hi=lo;
  for(var j=0;j<4;j++){
    let offset=vec2i(2*(j&1)-1,2*(j>>1)-1);
    let v=textureLoad(rawDirectIn,clamp(q+offset,vec2i(0),edge),0).xyz;
    hi=max(hi,v);
    lo=min(lo,v);
  }
  let range=hi-lo;
  let count=select(min(2u,params.counts.x),3u,params.counts.x==3u);
  var bits=0u;
  for(var li=0u;li<count;li++){
    let l=params.lights[li];
    if(all(l.colorInt.xyz<=vec3f(0.0))){continue;}
    if(l.posType.w<0.5){
      // Finite point sources can cast a moving shadow even when another
      // part of the scene contains glass. Only refine boundaries here.
      if(qr_pointVisibility && (params.lightMotion.x&2048u)==0u && l.posType.w>=-0.5 && params.counts.x<=3u &&
         range[li]>select(.075,.14,qr_pairPoint)){
        bits|=select(1u<<li,7u,params.counts.x==1u);
      }
      continue;
    }
    if(qr_prismWeave && l.colorInt.w>0. && l.posType.w>=.5){
      let diagonal=min(q+1,edge);
      let right=textureLoad(rawDirectIn,vec2i(diagonal.x,q.y),0).rgb;
      let down=textureLoad(rawDirectIn,vec2i(q.x,diagonal.y),0).rgb;
      var upper=max(hi,max(right,down));
      var lower=min(lo,min(right,down));
      for(var k=0;k<4;k++){
        let offset=vec2i(2*(k&1)-1,2*(k>>1)-1);
        let far=textureLoad(rawDirectIn,clamp(q+2*offset,vec2i(0),edge),0).rgb;
        upper=max(upper,far);
        lower=min(lower,far);
      }
      let partial=(upper>vec3f(.001))&(lower<vec3f(.999));
      if(select(partial[li],any(partial),params.counts.x==1u)){
        let reach=i32(params.counts.w);
        let bound=vec2i(params.dims.zw)-1;
        let near=max(c-reach,vec2i(0));
        let farCorner=min(c+reach,bound);
        let keys=abs(vec4f(textureLoad(matExtraTex,near,0).r,
          textureLoad(matExtraTex,vec2i(farCorner.x,near.y),0).r,
          textureLoad(matExtraTex,vec2i(near.x,farCorner.y),0).r,
          textureLoad(matExtraTex,farCorner,0).r));
        if(all(keys<=vec4f(.05))){bits|=select(1u<<li,7u,params.counts.x==1u);}
        else{bits|=8u;}
      }
    }
    if(params.counts.x==1u){
      if(any(range>vec3f(0.045))){bits|=7u;}
    }else if(range[li]>0.045){bits|=1u<<li;}
  }
  return bits;
}

// The full grid also supplies the raw specular input at aligned trace
// locations. Even when it is hidden by the native result, the coarse history
// stays lit for a zoom through the coverage transition.
@compute @workgroup_size(8,8)
fn traceWindows(@builtin(global_invocation_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
  traversalLane=lane;
  let c=vec2i(id.xy);
  let valid=all(id.xy<params.dims.zw);
  var m=vec4f(0.);
  if(valid){m=textureLoad(matExtraTex,c,0);}
  prepareOptics(id.xy,lane,true,m.r>.05);
  if(!valid || m.r<=.05){return;}
  let area=atomicLoad(&opticalPool.visible);
  let detail=1.-smoothstep(f32(fullOpticalArea),PI*335.*335.,f32(area));
  let n=textureLoad(worldNormTex,c,0);
  let p=textureLoad(worldPosTex,c,0);
  let am=textureLoad(albedoMetTex,c,0);
  if(detail>0. && polishedInterface(n,p,am)){
    let optics=opticalDetail(c,m,n,p,am);
    let tag=round(spread*7.);
    textureStore(rawDirectOut,c,vec4f(optics,-(2.*tag+detail)));
    let cell=id.xy/params.counts.w;
    if(area<=fullOpticalArea && all(cell<params.dims.xy) && all(id.xy==cell*params.counts.w)){
      textureStore(rawSpecOut,vec2i(cell),vec4f(optics,0.));
    }
  }else{
    textureStore(rawDirectOut,c,vec4f(-1.,-1.,-1.,0.));
  }
}

@compute @workgroup_size(8,8)
fn windowVisibility(@builtin(global_invocation_id) id:vec3u, @builtin(local_invocation_index) laneIndex:u32){
  traversalLane = laneIndex;
  let c=vec2i(id.xy);
  let valid=all(id.xy<params.dims.zw);
  var guided=0u;
  var m=vec4f(0.);
  if(valid){
    m=textureLoad(matExtraTex,c,0);
    if(abs(m.r)<=.05){guided=sunTransitions(c);}
  }
  let bits=guided&7u;
  let solar=bits==select(1u,7u,params.counts.x==1u) && params.lights[0].posType.w>=.5;
  prepareOptics(id.xy,laneIndex,false,solar);
  if(!valid || (m.r>.05 && (params.lightMotion.w&2048u)!=0u)){return;}
  var result=vec4f(-1.0,-1.0,-1.0,0.0);

  var integrated=false;
  var projected=0u;
  var key=0u;
  if(receiverSlot!=0u && solar){
    // The low-resolution guide can change even with a fixed sun. Include
    // its two decisions (projection and footprint), the channel layout,
    // caustic suppression and grid spacing. Never reuse a local light.
    key=guided | (params.lightMotion.w&256u) | (params.counts.w<<9u);
    if(params.lights[0].colorInt.w>=.016 && steepGuide(c)){key|=16u;}
    if((params.lightMotion.x&16384u)!=0u){
      let cached=opticalPool.entries[receiverSlot];
      if((cached.w>>10u)==key){
        textureStore(rawDirectOut,c,vec4f(bitcast<vec3f>(cached.xyz),f32(cached.w&1023u)));
        return;
      }
    }
  }
  if(bits!=0u){
    let p=textureLoad(worldPosTex,c,0);
    let gn=textureLoad(geomNormTex,c,0).xyz;
    let wn=textureLoad(worldNormTex,c,0).xyz;
    if(p.w>0.5 && dot(wn,wn)>0.05 && dot(gn,gn)>0.1){
      let normal=normalize(wn);
      let view=params.cameraPos.xyz-p.xyz;
      let origin=shadowOrigin(p.xyz,normal,gn,view);
      let count=select(min(2u,params.counts.x),3u,params.counts.x==3u);
      // Four equally spaced samples. Interleave the angular orientation
      // between adjacent native pixels, fixed in time. The footprint in
      // resolveSun clips support to compatible surfaces before shading.
      let parity=f32((c.x+c.y)&1);
      let phase=select(0.0625+0.25*parity,0.03125+0.125*parity,qr_velocityPath);
      let radius2=select(0.5,0.45,qr_velocityPath);
      for(var li=0u;li<count;li++){
        if((bits&(1u<<li))==0u){continue;}
        let lamp=params.lights[li];
        let point=qr_pointVisibility && lamp.posType.w<.5;
        var sampleOrigin=origin;
        var footprint=vec3f(0.);

        if(qr_prismWeave && lamp.posType.w>=.5 && lamp.colorInt.w>0. && lamp.colorInt.w<.3){
          let len=length(lamp.posType.xyz);
          let axis=lamp.posType.xyz/max(len,1.e-6);
          let radius=lamp.colorInt.w;
          let diff=dot(normal-gn,axis);
          if(len>.002 && abs(diff)<.02 && dot(normal,axis)>radius+.002 && params.aperturePadding[0].w<.5){
            let mag=max(abs(p.x),max(abs(p.y),abs(p.z)));
            let base=select(origin,p.xyz+gn*max(.0002,mag*.000001),
              dot(normal,gn)>.999 && dot(gn,axis)>radius+.02);
            var stride=vec3f(0.);
      if(qr_prismWeave && li==0u){stride=receiverSpan(c,p.xyz,normal,gn,axis);}

      // Ask for higher spatial quadrature where the current-frame
      // direct field changes rapidly across an elongated receiver.
      // Keep a failed projection and its ray fallback on the
      // same surface. A larger camera-facing bias would shift the
      // exact silhouette just where it crosses a glass boundary.
      sampleOrigin=base;
      footprint=stride;
      if((guided&8u)==0u){
      let longSpan=dot(stride,stride)>0.;
      let wide=radius>=.016;
      let steep=wide && longSpan && steepGuide(c);
      let steps=select(1,select(4,2,wide),longSpan && (!wide || steep));
      // Smaller angular radii require finer silhouette resolution.
      // The area of the projected disk grows quadratically with radius.
      let effort=(1.+select(0.,1.,steep))*(128.+.06/max(1.e-8,radius*radius));
      let limit=u32(clamp(effort,160.,3072.));
      var v=0.;
      for(var h=0;h<steps;h++){
        // Match the variance of the four midpoint samples when using two.
        let shift=((f32(h)+.5)/f32(steps)-.5)*select(1.,1.11803399,steps==2);
        let ray=budgetDisk(base+normal*clamp(diff*.005,0.,.003)+stride*shift,axis,radius,.0003+max(diff,0.)*.004,140.,true,li==0u,limit);
        // Even one uncertain or transmitting path must go through the
        // existing fallback. Never treat a missing sample as a dark one.
        if(ray<0.){v= -1.;break;}
        v+=ray/f32(steps);
      }
            if(v>=0.){
              integrated=integrated || li==0u;
              projected|=1u<<li;
              if(count==1u){result=vec4f(vec3f(v),0.);}
              else{result[li]=v;}
              continue;
            }
          }
        }
        }
        if(point && qr_pairPoint){
          // Trace opposing directions on alternating receivers. Preserve
          // transmission when either ray crosses a glass interface.
          let toLight=lamp.posType.xyz-p.xyz;
          let dist2=max(.08,dot(toLight,toLight));
          let weight=dot(normal,toLight)*inverseSqrt(dist2);
          let flux=max(lamp.colorInt.r,max(lamp.colorInt.g,lamp.colorInt.b));
          if(weight*flux<.03*dist2){continue;}
          if(parity>0.){
            if(count==1u){result=vec4f(-2.,-2.,-2.,0.);}
            else{result[li]=-2.;}
            continue;
          }
          let step=f32(c.x&1)*.25+.0625;
          let first=glassLightAt(li,p.xyz,vec2f(.45,step));
          let second=glassLightAt(li,p.xyz,vec2f(.45,step+.5));
          let vis=(glassVisibility(origin,first,normal,gn).xyz+glassVisibility(origin,second,normal,gn).xyz)*.5;
          if(count==1u){result=vec4f(vis,0.);}
          else{result[li]=dot(vis,vec3f(.2126,.7152,.0722));}
          continue;
        }
        if(point && lamp.colorInt.w>0.){
          let ray=lamp.posType.xyz-p.xyz;
          let dist=max(length(ray),1e-6);
          let dir=ray/dist;
          let slope=lamp.colorInt.w/dist;
          let diff=dot(normal-gn,dir);
          // A cone reaching a transmissive triangle returns -1. Fall
          // through to ordered interface traversal for those receivers.
          if(slope<.3 && abs(diff)<.02 && dot(normal,dir)>slope+.002 && dist>.002){
            let base=select(origin,p.xyz+gn*.00025,dot(normal,gn)>.999 && dot(gn,dir)>slope+.02);
            let v=diskVisibility(base+normal*clamp(diff*.005,0.,.003),dir,slope,
                        .0003+max(0.,diff)*.004,dist-.001,false,false);
            if(v>=0.){
              if(count==1u){result=vec4f(vec3f(v),0.);}
              else{result[li]=v;}
              continue;
            }
          }
        }
        let taps=select(1u,select(2u,4u,qr_window4 || qr_velocityPath),params.lights[li].colorInt.w>0.0);
        var sum=vec3f(0.0);
        for(var k=0u;k<taps;k++){
          var u=vec2f(radius2,fract(phase+f32(k)/f32(taps)));
          // Interleave nine groups of two opposed pairs. The square
          // radius visits each of 18 area strata once per neighborhood.
          // Local sources and rectangles still use their original rule.
          if(lamp.posType.w>=.5 && lamp.colorInt.w>0. && lamp.colorInt.w<.3 && taps==4u){
            let q=u32(c.x)%3u+3u*(u32(c.y)%3u);
            let rank=9u*(k%2u)+(q*5u)%9u;
            let theta=(f32((rank*7u)%18u)+.5)/36.+select(0.,.5,k>=2u);
            u=vec2f((f32(rank)+.5)/18.,theta);
          }
          let ray=glassLightAt(li,p.xyz,u);
          if(dot(normal,ray.dir)>0.001){
            // Reuse the four directions to integrate the foreshortened
            // receiver. Opposite directions take opposite offsets and
            // each quarter of the pixel is visited once.
            let sub=select(.125,.375,((k+u32(c.y))&1u)==0u);
            let sign=select(-1.,1.,(k>=2u)!=(parity>0.));
            sum+=glassVisibility(sampleOrigin+footprint*(sub*sign),ray,normal,gn).xyz;
          }
        }
        let vis=sum/f32(taps);
        // A single light keeps its spectrum. Multiple lights have one
        // visibility channel each, consistent with the optical pass.
        if(count==1u){result=vec4f(vis,0.0);}
        else{result[li]=dot(vis,vec3f(0.2126,0.7152,0.0722));}
      }
      // High bit distinguishes the through-glass kernel. The low
      // three bits identify valid light lanes as in opaque contacts.
      // Bits 6..8 identify analytical lanes and are exactly representable
      // in the existing half float. Keep the lower six bits unchanged.
      result.w=64.*f32(projected)+select(0.,32.,integrated)+f32(bits)*2.0+select(0.0,16.0,qr_velocityPath);
    }
  }
  if(receiverSlot!=0u){
    // Clear the key even on inactive lanes, including the first frame
    // after a sun edit. Preserve visibility at full float precision.
    opticalPool.entries[receiverSlot]=vec4u(bitcast<vec3u>(result.xyz),u32(result.w)|(key<<10u));
  }
  textureStore(rawDirectOut,c,result);
}

fn steepGuide(c:vec2i)->bool{
  let q=c/i32(params.counts.w);
  let hi=vec2i(params.dims.xy)-1;
  let a=textureLoad(rawDirectIn,clamp(q-vec2i(1,1),vec2i(0),hi),0).r;
  let b=textureLoad(rawDirectIn,clamp(q-vec2i(1,-1),vec2i(0),hi),0).r;
  let d=textureLoad(rawDirectIn,clamp(q+vec2i(1,1),vec2i(0),hi),0).r;
  let e=textureLoad(rawDirectIn,clamp(q+vec2i(1,-1),vec2i(0),hi),0).r;
  return max(abs(d-a),abs(e-b))>.53;
}

fn receiverSpan(c:vec2i,p:vec3f,n:vec3f,gn:vec3f,axis:vec3f)->vec3f {
  let v=params.cameraPos.xyz-p;
  let d=length(v);
  let pitch=d/f32(params.dims.w);
  let cosine=dot(v,gn)/max(d,.00001);
  if(cosine>=.34 || cosine<=.04 || d<.001 || dot(n,gn)<.999 || dot(gn,axis)<.05 ||
     any(c<vec2i(1)) || any(c+1>=vec2i(params.dims.zw))){return vec3f(0.);}
  var longest=vec3f(0.);
  var top=0.;
  for(var i=0;i<2;i++){
    let dir=select(vec2i(1,0),vec2i(0,1),i==1);
    var best=vec3f(0.);
    var weight=0.;
    for(var j=-1;j<=1;j+=2){
      let q=c+j*dir;
      let u=textureLoad(worldPosTex,q,0);
      let normal=textureLoad(geomNormTex,q,0);
      let delta=(u.xyz-p)*f32(j);
      if(u.w<.5 || dot(normal.xyz,gn)<.998 || abs(dot(delta,gn))>.04*pitch ||
         dot(delta,delta)>324.*pitch*pitch){continue;}
      best+=delta;
      weight+=1.;
    }
    if(weight==0.){continue;}
    best=(best-gn*dot(best,gn))/weight;
    let across=best-axis*dot(best,axis);
    let span=dot(across,across);
    if(span>top){longest=best;top=span;}
  }
  let range=smoothstep(.04,.065,cosine)*(1.-smoothstep(.27,.34,cosine));
  return longest*(range*smoothstep(1.7,2.8,sqrt(top)/max(pitch,1.e-6)));
}
