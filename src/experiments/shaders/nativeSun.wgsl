// The contact pass borrows binding 27 for *current* denoised direct light.
// A native receiver can resolve a narrower sun shadow than the GI lattice.
// Arc keeps the transition test active after motion stops. A moving
// caster mask alone disappears before the trace history can recover.
fn contactEstimate(c:vec2i)->vec3f{return textureLoad(previousDirect,c/i32(params.counts.w),0).rgb;}
fn nativeSunMask(c:vec2i,p:vec4f,iris:bool)->u32 {
  let local=receiverMask(p);
  let wide=qr_streamWide || qr_signalWide || qr_pulseWide || qr_carryWide || qr_driftWide || qr_fluxWide ||
      qr_transportWide || ((qr_flux || qr_transportTrial) && (local&16u)!=0u) ||
      (qr_carryHybrid && (local&8u)==0u);
  let moving = select(local & 7u,7u,wide || qr_arcPath);
  if (moving==0u) {return 0u;}
  let limit=vec2i(params.dims.xy)-1;
  let t=c/i32(params.counts.w);
  let mid=textureLoad(previousDirect,t,0).rgb;
  var lo=mid;
  var hi=mid;
  for (var i=0; i<4; i++) {
    let d=vec2i(2*(i&1)-1, 2*(i>>1)-1);
    let value=textureLoad(previousDirect,clamp(t+d,vec2i(0),limit),0).rgb;
    lo=min(lo,value);
    hi=max(hi,value);
  }
  var result=0u;
  let count=select(min(params.counts.x,2u),3u,params.counts.x==3u);
  for (var i=0u; i<count; i++) {
    let bit=1u<<i;
    if ((moving&bit)!=0u && (params.lights[i].posType.w>=0.5 ||
        (qr_arcPath && params.lights[i].posType.w>=-0.5 && params.lights[i].colorInt.w>0.0)) &&
        (hi[i]-lo[i]>0.07 || (mid[i]>0.025 && mid[i]<0.975))) {result |= bit;}
  }
  // The lighting pass interpolates from the four corners t, t+(1,0),
  // t+(0,1), t+(1,1). The diagonal stencil misses two of these taps.
  // Include them and cover the faint tail of the primary sun penumbra.
  // The original contact bits and other lights are left intact.
  if(qr_prismWeave && count>0u && params.lights[0].posType.w>=.5 &&
     params.lights[0].colorInt.w>0. && (result&1u)==0u){
    let q=min(t+1,limit);
    let a=textureLoad(previousDirect,vec2i(q.x,t.y),0).r;
    let b=textureLoad(previousDirect,vec2i(t.x,q.y),0).r;
    let upper=max(hi.x,max(a,b));
    let lower=min(lo.x,min(a,b));
    // Keep weak partial shadows in the native pass through the edge of the disk.
    if(upper>.001 && lower<.999){result|=1u;}
  }

    if(iris && (result&2u)==0u && hi.y>.00001 && lo.y<.99999 &&
         textureLoad(worldNormTex,c,0).w<.49){
       result|=2u;
    }else if(iris && (result&2u)==0u && textureLoad(worldNormTex,c,0).w<.49){
       let corner=min(t+1,limit);
       let r=textureLoad(previousDirect,vec2i(corner.x,t.y),0).y;
       let d=textureLoad(previousDirect,vec2i(t.x,corner.y),0).y;
       if(max(hi.y,max(r,d))>.00001 && min(lo.y,min(r,d))<.99999){result|=2u;}
    }
    return result;
}
