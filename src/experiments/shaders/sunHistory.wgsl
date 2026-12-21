// Each dispatch owns a unique native pixel, even after the half-disk
// permutation. Eight phases fit in two words. A zero byte is a cache miss.
// Exact multiples of 1/128 cover both the analytic disk and fixed rays.
@group(0) @binding(31) var<storage,read_write> solarSamples:array<u32>;

fn contactQuery(i:u32,p:vec3f,n:vec3f,gn:vec3f,o:vec3f,c:vec2i)->f32 {
  let id=u32(params.visit.hi.w);
  let eligible=id!=0u && i==0u;
  var word=0u;
  var shift=0u;
  var row=0u;
  if(eligible){
    let phase=id-1u;
    word=2u*(u32(c.y)*params.dims.z+u32(c.x))+(phase>>2u);
    shift=8u*(phase&3u);
    row=solarSamples[word];
    let stored=(row>>shift)&255u;
    if(stored==255u){return -1.;}
    if(stored!=0u){return f32(stored-1u)*(1./128.);}
  }
  let v=nativeShadow(i,p,n,gn,o,c);
  if(eligible){
    let q=v*128.;
    if(v== -1. || (q>=0. && q<=128. && round(q)==q)){
      let encoded=select(1u+u32(max(q,0.)),255u,v== -1.);
      solarSamples[word]=row|(encoded<<shift);
    }
  }
  return v;
}
