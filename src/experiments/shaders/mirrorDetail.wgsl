// A metal seen in a curved reflection has its own local highlight, and can
// return the radiance of a second surface. The second segment is bounded.

fn localBounce(hit0:HitInfo,count:u32,incident:vec3f,spread:f32)->vec3f{
 let sky=(params.counts2.z&0x2000u)!=0u && params.tuning.w>.5 && params.transBounds.w<.5;
 var h=hit0;
 var d=incident;
 var width=spread;
 var through=vec3f(1.);
 var sum=vec3f(0.);
 for(var i=0u;i<=4u;i++){
    let a=width*width;
    let w4=a*a;
    let fieldMoment=reflectMoment(h,count,d,width,select(0.,0.1000000*w4,i>0u));
    sum+=through*fieldMoment.rgb;
    if(h.metalness<=.45){break;}
    let ndv=dot(h.normal,-d);

    if(i==4u){
      break;
    }
    let dir=reflect(d,h.normal);
    if(ndv<=0. || dot(dir,h.geomNormal)<=.001){break;}
    let next=traceClosestHit(h.pos+.0004*h.geomNormal,dir,.00035,120.);
    // Bound only the curvature contribution. A rough hit may be wider
    // than this limit already, and must never narrow the beam.
    let alpha=h.roughness*h.roughness;
    let intrinsic=w4+alpha*alpha;
    let curve=0.8200000*fieldMoment.w;
    width=sqrt(sqrt(intrinsic+min(curve,max(0.,0.0374810-intrinsic))));
    let f0=mix(surfaceDielectricF0(h),sampleHitAlbedo(h),h.metalness);
    let metalBRDF=min(vec3f(1.),envBRDFApprox(f0,h.roughness,ndv)*evalMultiScatterGGX(f0,h.roughness,ndv)); if(!next.hit){
       if(sky){
          let env=evalEnvRadianceFIS(dir,vec3f(0.,1.,0.),width);
          sum+=through*env*metalBRDF;
       }
       break;
    }
    if(abs(next.transmission)>.05){break;}
    through*=metalBRDF;
    sum+=through*next.emissive;
    h=next;
    d=dir;
 }
 return sum;
}
// The reflection footprint can be discontinuous inside a perfectly flat
// floor. Detect that in reflected radiance and first-hit distance, then
// retrace missing pixels on the render grid. The ordinary T-grid solution
// remains authoritative in smooth regions. Filament also refines sharp
// changes of the normal on glossy metals in supported opaque rooms.
fn reflectionBreak(a:vec4f,b:vec4f)->bool{
  let v=a.rgb-b.rgb;
  return b.w>=0.0 || abs(a.w-b.w)>max(0.025,-0.045*a.w) ||
    dot(v,v)>0.00055+0.006*dot(a.rgb,a.rgb);
}

@compute @workgroup_size(8,8)
fn mirrorDetail(@builtin(global_invocation_id) gid:vec3u, @builtin(local_invocation_index) laneIndex:u32){
  traversalLane = laneIndex;
  if(any(gid.xy>=params.dims.zw)){return;}
  let c=vec2i(gid.xy);
  // Adjacent pixels can enter the glossy footprint. Invalidate the history
  // slot before any early return so hidden geometry cannot leave a sample.
  let nativeMetal=qr_filament && params.transBounds.z<0.;
  let local=nativeMetal || params.transBounds.w>.5 || ((params.counts2.z&0x2000u)!=0u && params.tuning.w>.5 && params.transBounds.x>0.);
  let refineMetal=qr_filament && (params.transBounds.z>0. || local);
  if(refineMetal){textureStore(rawSpecOut,c,vec4f(0.));}
  let wn=textureLoad(worldNormTex,c,0);
  let gloss=refineMetal && wn.w>.055 && wn.w<select(.30,.41,local);
  if(!gloss && wn.w>0.055){return;}
  let am=textureLoad(albedoMetTex,c,0);
  if(am.a<select(.9,.35,gloss && local)){return;}
  if(gloss && !local){
    // A five-degree bend already redirects reflection by about ten degrees.
    let n=wn;
    let x=vec2i(1,0);
    let y=vec2i(0,1);
    let span=vec4f(dot(n.xyz,textureLoad(worldNormTex,c+x,0).xyz),dot(n.xyz,textureLoad(worldNormTex,c-x,0).xyz),
                   dot(n.xyz,textureLoad(worldNormTex,c+y,0).xyz),dot(n.xyz,textureLoad(worldNormTex,c-y,0).xyz));
    if(!local && all(span>vec4f(.996))){return;}
  }
  let x=textureLoad(matExtraTex,c,0);
  if(abs(x.r)>0.05 || x.g>0.05){return;}
  let wp=textureLoad(worldPosTex,c,0);
  if(wp.w<0.5 || dot(wn.xyz,wn.xyz)<0.05){return;}
  let t=c/i32(params.counts.w);
  if(!gloss){
  let s=textureLoad(previousSpecular,t,0);
  let hi=vec2i(params.dims.xy)-1;
  let d=c-t*i32(params.counts.w);
  var refine=gloss || s.w>=0.0;
  if(d.x!=0){refine=refine || reflectionBreak(s,textureLoad(previousSpecular,min(t+vec2i(1,0),hi),0));}
  if(d.y!=0){refine=refine || reflectionBreak(s,textureLoad(previousSpecular,min(t+vec2i(0,1),hi),0));}
  if(all(d!=vec2i(0))){refine=refine || reflectionBreak(s,textureLoad(previousSpecular,min(t+1,hi),0));}
  if(!refine){
    textureStore(rawSpecOut,c,vec4f(0.0));
    return;
  }
  }
  let n=normalize(wn.xyz);
  let g=textureLoad(geomNormTex,c,0).xyz;
  let gn=select(n,g,dot(g,g)>0.1);
  let toCam=params.cameraPos.xyz-wp.xyz;
  let dist=max(length(toCam),0.00001);
  let v=toCam/dist;
  let ndv=max(dot(n,v),1e-4);
  let offset=clamp(dist*.0005,.00015,.002)+(1.0-max(0.0,dot(n,gn)))*clamp(dist*.0012,.0003,.004);
  let origin=wp.xyz+gn*offset+v*clamp(dist*.00045,.0001,.0018);
  let f0=mix(vec3f(select(.04,clamp(-x.g-.001,0.,.16),x.g < -.0005)),am.rgb,am.w);
  let r=max(.04,wn.w);
  let demod=max(envBRDFApprox(f0,r,ndv),vec3f(.004));
  let count=min(params.counts.x,8u);
  var sun=normalize(vec3f(.3,.9,.3));
  if(count>0u && params.lights[0].posType.w>=.5 && length(params.lights[0].posType.xyz)>.001){
    sun=normalize(params.lights[0].posType.xyz);
  }
  if(gloss && nativeMetal){
    let spec=evalIndirectSpecular(origin,n,gn,v,ndv,r,am.w,f0,demod,x.g,sun,vec2u(c),
      params.counts.z,count,params.counts2.x,true);
    textureStore(rawSpecOut,c,vec4f(storeSpecular(spec.rgb,demod,r),-2.-dist));
    return;
  }
  if(qr_opticalPass){
    // The trace grid already follows glass and nested conductor paths.
    // Reuse its value there rather than tracing recursive paths on every edge.
    var direction=reflect(-v,n);
     var weight=fresnelSchlick(ndv,f0); var sampled=false;
    if(gloss && local){
      let dx=vec2i(1,0);
      let dy=dx.yx;
      let a=min(distance(n,textureLoad(worldNormTex,c+dx,0).xyz),distance(n,textureLoad(worldNormTex,c-dx,0).xyz));
      let b=min(distance(n,textureLoad(worldNormTex,c+dy,0).xyz),distance(n,textureLoad(worldNormTex,c-dy,0).xyz));
      let alpha=r*r;
      let blend=1.-smoothstep(0.085,0.42,max(a,b)/alpha);
      if(blend>.001){
        let u=vec2u(c)&vec2u(15u);
        let id=(u.x*101u+u.y*144u+17u)&255u;

    let coarse=(vec2f(f32(id),f32((id*97u)&255u))+.5)/256.;
    let cell=(gid.x*vec2u(3u,3u)+gid.y*vec2u(5u,0u))%vec2u(11u);
    let j=cell.x*11u+cell.y;
    let fine=(vec2f(f32(j),f32((j*36u)%121u))+.5)/121.;
    let uv=select(coarse,fine,params.transBounds.w<.5);
        let basis=buildTBN(n);
        let h0=normalize(basis*sampleGGXVNDF(transpose(basis)*v,alpha*blend,uv));
        direction=reflect(-v,h0);
         sampled=true;let nl=dot(n,direction);
         if(nl<=0. || dot(gn,direction)<=0.){
            textureStore(rawSpecOut,c,vec4f(0.,0.,0.,-2.-dist));
            return;
         }
         let voh=clamp(dot(v,h0),0.,1.);
         weight=fresnelSchlick(voh,f0)*smithG2OverG1(ndv,nl,alpha);
      }
    }
    let cosG=dot(direction,gn);
    if(!sampled && cosG<.03){direction=normalize(direction+gn*(.04-cosG));}
    let h=traceClosestHit(origin,direction,.001,120.);
    var rgb=vec3f(0.0);
    if(h.hit){
      if(dot(h.emissive,h.emissive)>.02){rgb=h.emissive;}
      else if(gloss && local && abs(h.transmission)<=.05 && h.metalness>.45){
        rgb=localBounce(h,count,direction,r);
      }else if(abs(h.transmission)>.05 || h.metalness>.45){
        textureStore(rawSpecOut,c,vec4f(0.0));
        return;
      }else if(gloss && local){
        rgb=shadeReflectedField(h,count,direction,r);
      }else if(gloss && h.instanceId==0u){
        let cached=queryGaussianCacheIrrad(h.pos,h.normal);
        if(cached.w<.02){
          textureStore(rawSpecOut,c,vec4f(0.));
          return;
        }
        rgb=cached.rgb*sampleHitAlbedo(h)*(1.-h.metalness);
      }else if(gloss){
        if(!qr_mobileField || (params.counts2.z & 0x4000u)==0u){return;}
        rgb=shadeMobileDiffuse(h,count);
      }else if(qr_liveReflection && params.transBounds.x>0.0){
        rgb=shadeReflectedField(h,count,direction,r);
      }else{
        rgb=shadeTexturedHit(h,count,sun,direction);
      }
    }else if(params.tuning.w>.5 || params.tuning.z>.001){
      rgb=evalEnvRadianceFIS(direction,sun,r);
    }
    let value=rgb*weight*params.tuning.y/demod;
    textureStore(rawSpecOut,c,vec4f(storeSpecular(value,demod,r),select(-1.0,-2.-dist,gloss)));
    return;
  }
  let spec=evalIndirectSpecular(origin,n,gn,v,ndv,r,am.w,f0,demod,x.g,sun,vec2u(t),params.counts.z,count,params.counts2.x,false);
  textureStore(rawSpecOut,c,vec4f(storeSpecular(spec.rgb,demod,r),spec.w));
}
