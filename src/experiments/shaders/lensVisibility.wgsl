// Project opaque triangles into the emitter disk at a receiver. Each lane
// holds two opposed 16-sample chords at equal bit weight. Union before
// reducing so shared edges and overlapping blockers count only once.
// The line at sample j is (j - 7.5) * a +/- b + h = 0. A prefix mask
// covers one side of the cut, its complement the other. Parallel, exactly
// coincident boundaries are inclusive to avoid cracks in adjacent faces.
fn chordPair(a:vec4f,inv:vec4f,h:vec4f)->vec4u {
  let cut=vec4f(8.5)-h*inv;
  let prefix=(vec4u(1u)<<vec4u(clamp(cut,vec4f(0.0),vec4f(16.0))))-1u;
  let row=select(prefix,prefix^vec4u(65535u),a>=vec4f(0.0));
  return select(row,vec4u(65535u),(h==vec4f(0.0))&(a==vec4f(0.0)));
}
fn chordAxes(k:vec3f)->mat2x4f {
  let a=k.x*vec4f(-.0404626313,-.028614561,-.0640405583,-.0302558351)
        +k.y*vec4f(.098903845,.1191882245,.1045046931,.0721519773);
  let b=k.x*vec4f(-.4801865354,-.1906041941,-.1674409537,-.7192193899)
        +k.y*vec4f(-.1964494983,-.0457600184,-.1026079484,-.3015937203);
  return mat2x4f(a,b);
}
fn diskSide(k:vec3f)->vec4u {
  if(k.z>=abs(k.x)+abs(k.y)){return vec4u(0xffffffffu);}
  // Fixed chords selected for low area error across straight-edge angles.
  let axes=chordAxes(k);
  let a=axes[0];
  let b=axes[1];
  let inv=select(vec4f(-1.0),vec4f(1.0),a>=vec4f(0.0))/max(vec4f(1e-18),abs(a));
  return chordPair(a,inv,k.z+b)|(chordPair(a,inv,k.z-b)<<vec4u(16u));
}
fn outsideDisk(k:vec3f)->bool {return k.z<0.0 && k.z*k.z>dot(k.xy,k.xy);}

// Each barycentric numerator is a half-plane in emitter coordinates.
// axial depth = abs(dot(face,P))/det. Clipping those depths as two
// additional half-planes handles triangles crossing the receiver or light.
fn diskTriangle(origin:vec3f,basis:mat3x3f,tMin:f32,tMax:f32,tg:TriGeom)->vec4u {
  let p=tg.v0.xyz-origin;
  let a=tg.e1.xyz;
  let b=tg.e2.xyz;
  let face=cross(a,b);
  let height=dot(face,p);
  if(abs(height)<1e-16){return vec4u(0u);}
  let sg=sign(height);
  let det=basis*(face*sg);
  let farSide=det-vec3f(0.0,0.0,abs(height)/tMax);
  let nearSide=vec3f(0.0,0.0,abs(height)/tMin)-det;
  if(outsideDisk(farSide) || outsideDisk(nearSide)){return vec4u(0u);}
  let beta=basis*(cross(b,p)*sg);
  let gamma=basis*(cross(p,a)*sg);
  let alpha=det-beta-gamma;
  if(outsideDisk(alpha) || outsideDisk(beta) || outsideDisk(gamma)){return vec4u(0u);}
  return diskSide(alpha)&diskSide(beta)&diskSide(gamma)&diskSide(nearSide)&diskSide(farSide);
}

// Preserve the bit locations of the 128 samples, computing both opposed
// prefixes together. Intersect only the bits that may still be lit.
fn diskPartial(k:vec3f)->vec4u {
  let axes=chordAxes(k);
  let a=axes[0];
  let b=axes[1];
  let pos=a>=vec4f(0.);
  let inv=select(vec4f(-1.),vec4f(1.),pos)/max(vec4f(1e-18),abs(a));
  let hp=vec4f(k.z)+b;
  let hm=vec4f(k.z)-b;
  let lo=vec4u(clamp(vec4f(8.5)-hp*inv,vec4f(0.),vec4f(16.)));
  let hi=vec4u(clamp(vec4f(8.5)-hm*inv,vec4f(0.),vec4f(16.)));
  // Modulo 2^32, produce two adjacent prefix masks in one expression.
  // Subtract one from each half before flipping both prefixes together.
  let pair=((vec4u(1u)<<lo)+(vec4u(65536u)<<hi)-vec4u(65537u))
           ^select(vec4u(0u),vec4u(0xffffffffu),pos);
  let parallel=a==vec4f(0.);
  if(any(parallel)){
    // With exactly coincident lines the whole chord is inside.
    return pair | select(vec4u(0u),vec4u(0xffffu),parallel & (hp==vec4f(0.)))
                | select(vec4u(0u),vec4u(0xffff0000u),parallel & (hm==vec4f(0.)));
  }
  return pair;
}


// 0 empty, 1 cap, 2 band, -2 union of two caps, 3 joined cap,
// 4 joined band, 5 unsupported. Only 0/1/2 can accept another triangle.
struct SolarWitness {
  edge:vec3f, mode:i32, other:vec3f,
}
fn solarCap(d:f32)->f32 {
  let u=clamp(d,-1.,1.);
  return .5+.318309886184*(asin(u)+u*sqrt(max(0.,1.-u*u)));
}
fn solarCorrection(base:f32,w:SolarWitness)->f32 {
  if(w.mode==0 || w.mode==5 || base<=0. || base>=1.){return base;}
  let a=w.edge*inverseSqrt(max(1e-24,dot(w.edge.xy,w.edge.xy)));
  var cover=solarCap(a.z);
  if(w.mode!=1 && w.mode!=3){
    let b=w.other*inverseSqrt(max(1e-24,dot(w.other.xy,w.other.xy)));
    let diff=a-b;
    if(w.mode== -2 && diff.z*diff.z>=dot(diff.xy,diff.xy)){
      // One cap contains the other on the whole disk, including
      // coincident edges. Their union is the cap with greater offset.
      cover=solarCap(max(a.z,b.z));
    }else{
      let sum=a+b;
      let intersect=w.mode!= -2;
      let sep=select(-sum.z,sum.z,intersect);
      if(sep<=0. || sep*sep<=dot(sum.xy,sum.xy)+1e-7){return base;}
      cover=(cover+solarCap(b.z))-select(0.,1.,intersect);
    }
  }
  // Limit corrections on undersampled geometry. Never change a
  // completely lit or fully occluded receiver, or any fallback.
  let exact=clamp(1.-cover,0.,1.);
  let value=clamp(exact,base-.0625,base+.0625);
  return round(value*128.)*(1./128.);
}

fn solarBand(a:vec3f,b:vec3f)->bool{
  let s=a+b;
  return s.z>0. && s.z*s.z>dot(s.xy,s.xy)+1e-7;
}
fn solarTouch(a:vec3f,b:vec3f)->bool{
  let d=a+b;
  return dot(d,d)<2.5e-7;
}
fn joinSolar(w:ptr<function,SolarWitness>,old:i32,n:i32,p:vec3f,q:vec3f){
  let x=(*w).edge;
  let y=select(x,(*w).other,old==2);
  let a=x*inverseSqrt(max(1e-24,dot(x.xy,x.xy)));
  let b=y*inverseSqrt(max(1e-24,dot(y.xy,y.xy)));
  let c=p*inverseSqrt(max(1e-24,dot(p.xy,p.xy)));
  let second=select(p,q,n==2);
  let d=second*inverseSqrt(max(1e-24,dot(second.xy,second.xy)));
  // Every contributing band must cover the interval between its own
  // limits. Opposite coincident limits cancel as a shared mesh edge.
  if(old==2 && !solarBand(a,b)){return;}
  if(n==2 && !solarBand(c,d)){return;}
  let ac=solarTouch(a,c);
  let ad=n==2 && solarTouch(a,d);
  let bc=old==2 && solarTouch(b,c);
  let bd=old==2 && n==2 && solarTouch(b,d);
  let matching=select(0,1,ac)+select(0,1,ad)+select(0,1,bc)+select(0,1,bd);
  if(matching!=1){return;}
  let left=select(x,y,ac||ad);
  let right=select(p,q,ac||bc);
  (*w).edge=select(left,right,old==1);
  (*w).other=right;
  (*w).mode=select(3,4,n==2 && old==2);
}

fn liveTriangle(origin:vec3f,basis:mat3x3f,tMin:f32,tMax:f32,tg:TriGeom,blockedNow:vec4u,correctDisk:bool,w:ptr<function,SolarWitness>)->vec4u {
  let p=tg.v0.xyz-origin;
  let a=tg.e1.xyz;
  let b=tg.e2.xyz;
  let face=cross(a,b);
  let height=dot(face,p);
  let h=abs(height);
  if(h<1e-16){return vec4u(0u);}
  let sg=sign(height);
  let det=basis*(face*sg);
  let farZ=det.z-h/tMax;
  let nearZ=h/tMin-det.z;
  // Both depth tests have identical horizontal support. The nearer edge
  // in signed-distance space decides whether either clips the unit disk.
  let depth2=dot(det.xy,det.xy);
  let z=min(farZ,nearZ);
  if((z<0.) & (z*z>depth2)){return vec4u(0u);}
  let beta=basis*(cross(b,p)*sg);
  let b2=dot(beta.xy,beta.xy);
  let bz2=beta.z*beta.z;
  if((beta.z<0.) & (bz2>b2)){return vec4u(0u);}
  let gamma=basis*(cross(p,a)*sg);
  let alpha=det-beta-gamma;
  let c2=dot(gamma.xy,gamma.xy);
  let cz2=gamma.z*gamma.z;
  let a2=dot(alpha.xy,alpha.xy);
  let az2=alpha.z*alpha.z;
  if(((gamma.z<0.) & (cz2>c2)) | ((alpha.z<0.) & (az2>a2))){
    return vec4u(0u);
  }
  // A small outward pad only affects acceptance. Preserve the existing
  // rejection threshold and evaluate nearly tangent planes normally.
  let cutsa=(alpha.z<0.) | (az2<=a2*1.000004);
  let cutsb=(beta.z<0.) | (bz2<=b2*1.000004);
  let cutsc=(gamma.z<0.) | (cz2<=c2*1.000004);
  // Classify all geometrically admitted primitives, including those
  // sharing every sampled bit with earlier blockers. More than two
  // potential contributors, depth clips and invalid edges fall back.
  if(correctDisk && (*w).mode!=5){
    let old=(*w).mode;
    (*w).mode=5;
    let count=select(0,1,cutsa)+select(0,1,cutsb)+select(0,1,cutsc);
    let front=select(select(gamma,beta,cutsb),alpha,cutsa);
    let back=select(beta,gamma,cutsc);
    let f2=dot(front.xy,front.xy);
    let s2=dot(back.xy,back.xy);
    let valid=(count==1 || count==2) && z>0. && z*z>depth2*1.000004 &&
      f2>1e-24 && f2<1e32 && (count==1 || (s2>1e-24 && s2<1e32));
    if(valid && old==0){
      (*w).edge=front;
      (*w).other=select(front,back,count==2);
      (*w).mode=count;
    }else if(valid && old==1 && count==1){
      (*w).other=front;
      (*w).mode= -2;
    }else if(valid && (old==1 || old==2)){
      joinSolar(w,old,count,front,back);
    }
  }
  var live=~blockedNow;
  if(cutsa){live&=diskPartial(alpha);}
  if(all(live==vec4u(0u))){return live;}
  if(cutsb){live&=diskPartial(beta);}
  if(all(live==vec4u(0u))){return live;}
  if(cutsc){live&=diskPartial(gamma);}
  if((z<0.) | (z*z<=depth2*1.000004)){
    if(all(live==vec4u(0u))){return live;}
    if((nearZ<0.) | (nearZ*nearZ<=depth2*1.000004)){
      live&=diskPartial(vec3f(-det.xy,nearZ));
      if(all(live==vec4u(0u))){return live;}
    }
    if((farZ<0.) | (farZ*farZ<=depth2*1.000004)){
      live&=diskPartial(vec3f(det.xy,farZ));
    }
  }

  return live;
}

fn diskVisibility(o:vec3f,d:vec3f,r:f32,tMin:f32,tMax:f32,solar:bool,first:bool)->f32 {
  // Only the endpoint wrapper uses zero. Screen-space receivers
  // call budgetDisk with an explicit positive projection limit.
  return budgetDisk(o,d,r,tMin,tMax,solar,first,select(3072u,0u,solar));
}
fn budgetDisk(o:vec3f,d:vec3f,r:f32,tMin:f32,tMax:f32,solar:bool,first:bool,maxVisits:u32)->f32 {
  // Dense overlapping silhouettes can exhaust the small local-light budget.
  // Spend the extra work only on directional receivers in the extended path.
  let secondary=(maxVisits==0u);
  var budget=select(512u,select(maxVisits,u32(mix(3072.,512.,smoothstep(.000625,.002025,r*r))),secondary),qr_longSun && solar);
  let axes=buildTBN(d);
  let u=axes[0]*r;
  let v=axes[1]*r;
  let fitted=false;
  let p=transpose(axes)*o;
  let projection=vec3f(p.xy,p.z*r);
  let invDir=safeInvDir(d);
  let correctDisk=qr_prismWeave && qr_sharedRays && solar && first;
  var witness:SolarWitness;
  var blocked=vec4u(0u);
  // A wide lamp close to detailed geometry can intersect thousands of
  // leaves. Return to ordinary visibility queries on excessive fan-out.
  var work=0u;
  let count=clamp(params.counts2.w,1u,16u);
  var visits=0u;
  if(qr_coneMask){visits=instanceMask(o,invDir,d,r,tMin,tMax,0u,count,false);}
  // For opaque cone masks, union is commutative. Architecture often
  // covers the whole light before any small mobile caster is visited.
  let rootFirst=(qr_frontCone || (qr_longSun && solar)) && (params.counts2.z&1u)==0u;
  // Fuse lets each lane advance across the remaining instances as soon
  // as its stack empties. The reference modes finish one instance per
  // outer iteration. Both consume the same mask in the same order.
  var cursor=0u;
  loop {
    let limit=select(cursor+1u,count,qr_fused);
    var next=true;
    var sp=0;
    var nodeMeta=0u;
    var useHull=false;
    var origin=o;
    var axis=d;
    var basis:mat3x3f;
    var positive:vec3f;
    var negative:vec3f;
    var exiting:vec3<bool>;
    var exitInv:vec3f;
    loop {
      if(next){
        if(cursor>=limit){break;}
        let j=cursor;
        cursor++;
        var id=select(count-1u-j,select(count-j,0u,j==0u),rootFirst);
        if(qr_coneMask){
          if(visits==0u){cursor=count;break;}
          id=select(firstLeadingBit(visits),0u,rootFirst && (visits&1u)!=0u);
          visits^=1u<<id;
        }else if(params.instances[id].aabbMaxActive.w<0.5){continue;}
        useHull=fitted && id>0u;
        origin=o;
        axis=d;
        var x=u;
        var y=v;
        if(id>0u){
          if(!qr_coneMask){
            let lo=params.instances[id].aabbMinRoot.xyz;
            let hi=params.instances[id].aabbMaxActive.xyz;
            let end=dot(select(lo,hi,d>=vec3f(0.0))-o,d);
            let expand=vec3f(r*clamp(end,0.0,tMax));
            if(end<tMin || intersectAABB(o,invDir,tMin,tMax,lo-expand,hi+expand)>=tMax){continue;}
          }
          let inv=params.instances[id].invMatrix;
          origin=(inv*vec4f(o,1.0)).xyz;
          axis=(inv*vec4f(d,0.0)).xyz;
          x=(inv*vec4f(u,0.0)).xyz;
          y=(inv*vec4f(v,0.0)).xyz;
        }
        // Do not renormalize in instance space. Axial t remains in world units.
        basis=transpose(mat3x3f(x,y,axis));
        let spread=sqrt(x*x+y*y);
        positive=1.0/max(axis+spread,vec3f(1e-12));
        negative=1.0/max(spread-axis,vec3f(1e-12));
        exiting=abs(axis)>spread;
        exitInv=sign(axis)/max(abs(axis)-spread,vec3f(1e-12));
        nodeMeta=bitcast<u32>(params.instances[id].aabbMinRoot.w);
        sp=0;
        next=false;
      }
      // Charge both visits, even if the child runs immediately.
      if((nodeMeta>>24u)==0u){
        work+=1u;
        if(work>budget){
          if(secondary){break;}
          if(any(blocked!=vec4u(0u)) && work<=512u){budget=512u;}
          else{return -1.;}
        }
        // The per-axis interval at t is O + t*(D +/- spread). Intersect
        // these conservative bounds with the four child boxes in parallel.
        var children=vec4u(0u);
        if(useHull){children=hullVisits(nodeMeta,projection,p.z+tMin);}
        else{
          let b=bvhNodes[nodeMeta];
          let x0=b.minX-origin.x;
          let y0=b.minY-origin.y;
          let z0=b.minZ-origin.z;
          let x1=b.maxX-origin.x;
          let y1=b.maxY-origin.y;
          let z1=b.maxZ-origin.z;
          let nearX=max(x0*positive.x,-x1*negative.x);
          let nearY=max(y0*positive.y,-y1*negative.y);
          let nearZ=max(z0*positive.z,-z1*negative.z);
          let farX=select(vec4f(tMax),select(x0,x1,axis.x>=0.0)*exitInv.x,exiting.x);
          let farY=select(vec4f(tMax),select(y0,y1,axis.y>=0.0)*exitInv.y,exiting.y);
          let farZ=select(vec4f(tMax),select(z0,z1,axis.z>=0.0)*exitInv.z,exiting.z);
          let enter=max(max(nearX,nearY),max(nearZ,vec4f(tMin)));
          let leave=min(min(farX,farY),min(farZ,vec4f(tMax)));
          children=select(vec4u(0u),b.childMeta,enter<=leave);
        }
        let hit=children!=vec4u(0u);
        if(any(hit)){
          if(sp>29){return -1.0;}
          if(hit.w && any(hit.xyz)){traversalStack[traversalIndex(sp)]=children.w;sp++;}
          if(hit.z && any(hit.xy)){traversalStack[traversalIndex(sp)]=children.z;sp++;}
          if(hit.y && hit.x){traversalStack[traversalIndex(sp)]=children.y;sp++;}
          nodeMeta=select(select(children.w,children.z,hit.z),
                      select(children.y,children.x,hit.x),any(hit.xy));
        }else{
          if(sp==0){next=true;continue;}
          sp--;
          nodeMeta=traversalStack[traversalIndex(sp)];
        }
        if(!qr_fused){continue;}
      }
      let size=nodeMeta>>24u;
      if(size>0u){
        work+=1u+size;
        if(work>budget){
          if(secondary){break;}
          if(any(blocked!=vec4u(0u)) && work<=512u){budget=512u;}
          else{return -1.;}
        }
        let first=nodeMeta&0x00ffffffu;
        for(var i=0u;i<size;i++){
          let tg=triGeom[first+i];
          if(tg.e2.w>0.05){return -1.0;}
          if(qr_sharedRays){blocked|=liveTriangle(origin,basis,tMin,tMax,tg,blocked,correctDisk,&witness);}
          else{blocked|=diskTriangle(origin,basis,tMin,tMax,tg);}
          if(all(blocked==vec4u(0xffffffffu))){return 0.0;}
        }
        if(sp==0){next=true;continue;}
        sp--;
        nodeMeta=traversalStack[traversalIndex(sp)];
      }
    }
    // Only secondary rays can leave the traversal over budget. Share one
    // fallback here so the compiler needn't inline its ray walker twice.
    if(work>budget){return completeLensDisk(o,d,u,v,tMin,tMax,blocked);}
    // The compile-time exit keeps a second loop out of the fused shader.
    if(qr_fused || cursor>=count){break;}
  }
  let measured=clamp(1.0-dot(vec4f(countOneBits(blocked)),vec4f(1.0/128.0)),0.0,1.0);
  if(correctDisk){return solarCorrection(measured,witness);}
  return measured;
}


fn lensRank(mask:u32,pivot:u32)->u32{
  var m=mask;
  var rank=(pivot*countOneBits(m))>>4u;
  var offset=0u;
  for(var shift=8u;shift>0u;shift>>=1u){
    let n=countOneBits(m&((1u<<shift)-1u));
    if(rank>=n){rank-=n;offset+=shift;m>>=shift;}
    else{m&=(1u<<shift)-1u;}
  }
  return offset;
}
fn completeLensDisk(o:vec3f,d:vec3f,u:vec3f,v:vec3f,lo:f32,hi:f32,mask:vec4u)->f32{
  let sx=chordAxes(vec3f(1.,0.,0.));
  let sy=chordAxes(vec3f(0.,1.,0.));
  // Opposite chords receive mirrored ranks. The strata stay fixed
  // as the camera moves. No noise sequence or history is required.
  let ranks=array<u32,8>(13u,13u,3u,11u,13u,5u,5u,7u);
  var visible=0u;
  for(var k=0u;k<16u;k++){
    let line=k>>2u;
    let side=k&1u;
    let start=((k>>1u)&1u)*8u;
    let openLine=((~mask[line])>>(16u*side))&65535u;
    let free=(select(openLine,reverseBits(openLine)>>16u,side!=0u)>>start)&255u;
    if(free==0u){continue;}
    let sign=select(1.,-1.,side!=0u);
    let rank=start+lensRank(free,ranks[k>>1u]);
    let pt=sign*(vec2f(sx[1][line],sy[1][line])+(f32(rank)-7.5)*vec2f(sx[0][line],sy[0][line]));
    let ray=d+u*pt.x+v*pt.y;
    if(binaryVisibility(o,ray,lo,hi)>0.){visible+=countOneBits(free);}
  }
  return f32(visible)/128.;
}
