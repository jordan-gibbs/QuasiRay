
@group(0) @binding(18) var<storage,read> haloBits:array<u32>;
fn haloProtected(p:vec2i,size:vec2i)->bool{
  let lo=vec2u(p-3);
  let hi=vec2u(p+3);
  let stride=(u32(size.x)+7u)>>3u;
  let xmask=127u<<(lo.x&7u);
  let cols=(lo.x>>3u);
  var packed=0u;
  for(var r=lo.y;r<=hi.y;r++){
     let first=2u*((r>>3u)*stride+cols)+((r>>2u)&1u);
     let shift=(r&3u)<<3u;
     let a=haloBits[first]>>shift;
     let b=haloBits[min(first+2u,arrayLength(&haloBits)-1u)]>>shift;
     packed|=(a&255u)|((b&255u)<<8u);
  }
  return (packed&xmask)!=0u;
}

fn riftError(c:vec3f,y:f32)->f32{
  let f=facetY(c);
  return (f-y)/(.025+f+y);
}
fn riftResolve(p:vec2i,value:vec3f)->vec3f{
  let y=facetY(value);
  let shift=riftError(facetRaw,y);
  var lo=1.;
  var hi=-1.;
  var ds=0.;
  var ms=0.;
  let a0=textureLoad(color,p+vec2i(1,0),0).rgb;
  let b0=textureLoad(color,p-vec2i(1,0),0).rgb;
  let u0=riftError(a0,y);
  let v0=riftError(b0,y);
  let d0=abs(v0-u0);
  let m0=v0+u0;
  lo=min(lo,min(u0,v0));
  hi=max(hi,max(u0,v0));
  ds+=d0;
  ms+=m0;
  let a1=textureLoad(color,p+vec2i(0,1),0).rgb;
  let b1=textureLoad(color,p-vec2i(0,1),0).rgb;
  let u1=riftError(a1,y);
  let v1=riftError(b1,y);
  let d1=abs(v1-u1);
  let m1=v1+u1;
  lo=min(lo,min(u1,v1));
  hi=max(hi,max(u1,v1));
  ds+=d1;
  ms+=m1;
  let a2=textureLoad(color,p+vec2i(1,1),0).rgb;
  let b2=textureLoad(color,p-vec2i(1,1),0).rgb;
  let u2=riftError(a2,y);
  let v2=riftError(b2,y);
  let d2=abs(v2-u2);
  let m2=v2+u2;
  lo=min(lo,min(u2,v2));
  hi=max(hi,max(u2,v2));
  ds+=d2;
  ms+=m2;
  let a3=textureLoad(color,p+vec2i(-1,1),0).rgb;
  let b3=textureLoad(color,p-vec2i(-1,1),0).rgb;
  let u3=riftError(a3,y);
  let v3=riftError(b3,y);
  let d3=abs(v3-u3);
  let m3=v3+u3;
  lo=min(lo,min(u3,v3));
  hi=max(hi,max(u3,v3));
  ds+=d3;
  ms+=m3;
  let f=array<f32,12>(receiverFit.x,receiverFit.y,receiverFit.z,facetPaint.x,facetPaint.y,y/(y+.2),shift,abs(shift),lo,hi,ms*2.50000000e-1,ds*2.50000000e-1);
  let shared0=vec4f(4.89978611e-1,1.41954804e-2,-3.50595981e-1,8.70356679e-1)+f[0]*vec4f(-2.17558533e-1,-8.74026716e-2,2.05436558e-1,-4.79608744e-1)+f[1]*vec4f(-1.00431249e-1,-3.23156357e-1,2.15926170e-1,2.90244236e-4)+f[2]*vec4f(2.64614238e-3,1.87259093e-1,-8.60202134e-1,-2.05911025e-1)+f[3]*vec4f(-4.43832785e-1,1.97825301e-2,5.33126332e-2,3.68592888e-1)+f[4]*vec4f(-8.82201493e-2,4.41544533e-1,3.88919353e-1,-1.71772406e-1)+f[5]*vec4f(-2.43601725e-1,2.94166505e-1,5.78180850e-1,3.87776166e-1)+f[6]*vec4f(-9.73257244e-1,6.08790576e-1,4.55533057e-1,-3.39733899e-1)+f[7]*vec4f(-1.46429807e-1,-7.68690631e-2,6.95939839e-1,4.37293619e-1)+f[8]*vec4f(3.23455840e-1,-4.93599437e-2,8.42199847e-2,-4.25815701e-1)+f[9]*vec4f(2.80226737e-1,1.78377807e-1,2.59163767e-1,6.21830076e-2)+f[10]*vec4f(3.19735520e-2,-1.42732665e-1,-3.02981108e-1,3.88595074e-1)+f[11]*vec4f(8.75687659e-1,7.39950314e-3,1.38913542e-1,-1.64352655e-1);
  let shared4=vec4f(-6.17753983e-1,-3.24858725e-1,-1.79716453e-1,-6.65855259e-2)+f[0]*vec4f(-3.01422067e-2,-2.43846804e-1,-8.01292434e-2,-1.79492772e-1)+f[1]*vec4f(6.93076432e-1,5.29818475e-1,3.40015031e-2,-8.91360998e-1)+f[2]*vec4f(4.54788543e-2,-6.90156519e-2,-3.90898809e-2,-8.87531787e-2)+f[3]*vec4f(8.23193073e-1,4.82632816e-1,-1.78085700e-1,5.55366755e-1)+f[4]*vec4f(-9.32278037e-1,-1.14136386e+0,5.99261709e-2,-5.85168064e-1)+f[5]*vec4f(6.49700880e-1,4.87731516e-1,-2.30956301e-1,4.39572543e-1)+f[6]*vec4f(1.12145044e-1,7.25048125e-1,9.37455595e-2,7.35306144e-1)+f[7]*vec4f(-9.69485268e-2,-6.03411049e-2,7.39072189e-2,-4.75010633e-1)+f[8]*vec4f(3.63271058e-1,-3.28242145e-2,1.62575081e-1,-2.19675183e-1)+f[9]*vec4f(-3.01434040e-1,-9.27617311e-1,-8.72202814e-2,-5.90764225e-1)+f[10]*vec4f(-3.70095968e-1,4.93184566e-1,-9.25714001e-2,-3.54131043e-1)+f[11]*vec4f(3.24718267e-1,-1.05619252e+0,4.15653251e-2,-8.34030807e-1);
  let shared8=vec4f(3.18196043e-2,-9.88104641e-1,-2.81202178e-2,6.57351762e-2)+f[0]*vec4f(5.22143364e-1,-2.46818006e-1,-8.01183879e-2,-2.24493355e-1)+f[1]*vec4f(-6.62243545e-1,3.22513521e-1,-2.75097817e-1,-2.50097185e-1)+f[2]*vec4f(1.54170403e-2,-1.06002942e-1,-2.27217168e-1,4.31560129e-2)+f[3]*vec4f(-9.75793526e-2,2.73014486e-1,-2.44713962e-1,-1.54076656e-2)+f[4]*vec4f(-4.00344998e-1,8.07733417e-1,-1.20863661e-1,6.42173290e-1)+f[5]*vec4f(-4.63461667e-1,4.61374134e-1,-2.74621308e-1,-8.59868169e-1)+f[6]*vec4f(-9.03760612e-1,1.73580751e-1,-2.71445811e-1,-5.13900578e-1)+f[7]*vec4f(4.41802666e-2,3.93404424e-1,2.17068851e-1,3.46734554e-1)+f[8]*vec4f(-1.24668643e-1,-2.27516554e-2,1.40280575e-1,8.83753896e-1)+f[9]*vec4f(5.97939432e-1,4.37272549e-1,-3.22094828e-1,5.92072845e-1)+f[10]*vec4f(-4.18602914e-1,1.79888949e-1,-2.08036542e-1,-4.55686003e-2)+f[11]*vec4f(9.37024117e-1,3.34792227e-1,-6.71287552e-2,6.30094945e-1);
  let c0=max(0.,6.15185238e-2+dot(max(vec4f(0.),shared0+d0*vec4f(-1.23525359e-1,3.70621562e-1,5.05598724e-1,2.55465895e-1)+m0*vec4f(1.43812883e+0,5.69746017e-1,-7.65361845e-1,-6.90644830e-2)+abs(m0)*vec4f(-9.43644524e-1,-1.07308604e-1,2.37432793e-1,2.40349337e-1)),vec4f(-1.68219078e+0,-6.20220974e-2,-2.60660201e-1,5.84318697e-1))+dot(max(vec4f(0.),shared4+d0*vec4f(3.71874630e-1,1.81583449e-1,-2.95375317e-1,-2.20098928e-1)+m0*vec4f(-3.28719884e-1,-3.76562953e-1,-4.76055369e-2,-5.15212491e-2)+abs(m0)*vec4f(-4.19089615e-1,2.32190982e-1,-3.25976685e-2,-3.40817958e-1)),vec4f(-7.26058006e-1,-2.25129798e-1,2.77208555e-2,-4.86539006e-1))+dot(max(vec4f(0.),shared8+d0*vec4f(-1.60913900e-1,9.84379232e-1,-4.62307751e-1,-3.09729338e-1)+m0*vec4f(4.89037722e-1,-3.82446826e-1,2.55027026e-1,-1.31344050e-2)+abs(m0)*vec4f(1.21020861e-1,3.03009331e-1,-2.67888248e-1,7.82316029e-1)),vec4f(-2.15638235e-1,-4.02153909e-1,-4.29767184e-2,-4.22567725e-1)));
  let c1=max(0.,6.15185238e-2+dot(max(vec4f(0.),shared0+d1*vec4f(-1.23525359e-1,3.70621562e-1,5.05598724e-1,2.55465895e-1)+m1*vec4f(1.43812883e+0,5.69746017e-1,-7.65361845e-1,-6.90644830e-2)+abs(m1)*vec4f(-9.43644524e-1,-1.07308604e-1,2.37432793e-1,2.40349337e-1)),vec4f(-1.68219078e+0,-6.20220974e-2,-2.60660201e-1,5.84318697e-1))+dot(max(vec4f(0.),shared4+d1*vec4f(3.71874630e-1,1.81583449e-1,-2.95375317e-1,-2.20098928e-1)+m1*vec4f(-3.28719884e-1,-3.76562953e-1,-4.76055369e-2,-5.15212491e-2)+abs(m1)*vec4f(-4.19089615e-1,2.32190982e-1,-3.25976685e-2,-3.40817958e-1)),vec4f(-7.26058006e-1,-2.25129798e-1,2.77208555e-2,-4.86539006e-1))+dot(max(vec4f(0.),shared8+d1*vec4f(-1.60913900e-1,9.84379232e-1,-4.62307751e-1,-3.09729338e-1)+m1*vec4f(4.89037722e-1,-3.82446826e-1,2.55027026e-1,-1.31344050e-2)+abs(m1)*vec4f(1.21020861e-1,3.03009331e-1,-2.67888248e-1,7.82316029e-1)),vec4f(-2.15638235e-1,-4.02153909e-1,-4.29767184e-2,-4.22567725e-1)));
  let c2=max(0.,6.15185238e-2+dot(max(vec4f(0.),shared0+d2*vec4f(-1.23525359e-1,3.70621562e-1,5.05598724e-1,2.55465895e-1)+m2*vec4f(1.43812883e+0,5.69746017e-1,-7.65361845e-1,-6.90644830e-2)+abs(m2)*vec4f(-9.43644524e-1,-1.07308604e-1,2.37432793e-1,2.40349337e-1)+vec4f(-1.93386364e+0,2.39023715e-1,1.13029502e-1,-8.99015486e-1)),vec4f(-1.68219078e+0,-6.20220974e-2,-2.60660201e-1,5.84318697e-1))+dot(max(vec4f(0.),shared4+d2*vec4f(3.71874630e-1,1.81583449e-1,-2.95375317e-1,-2.20098928e-1)+m2*vec4f(-3.28719884e-1,-3.76562953e-1,-4.76055369e-2,-5.15212491e-2)+abs(m2)*vec4f(-4.19089615e-1,2.32190982e-1,-3.25976685e-2,-3.40817958e-1)+vec4f(-1.23548830e+0,-1.63424045e-1,-3.77878338e-1,6.20631695e-1)),vec4f(-7.26058006e-1,-2.25129798e-1,2.77208555e-2,-4.86539006e-1))+dot(max(vec4f(0.),shared8+d2*vec4f(-1.60913900e-1,9.84379232e-1,-4.62307751e-1,-3.09729338e-1)+m2*vec4f(4.89037722e-1,-3.82446826e-1,2.55027026e-1,-1.31344050e-2)+abs(m2)*vec4f(1.21020861e-1,3.03009331e-1,-2.67888248e-1,7.82316029e-1)+vec4f(4.74990606e-1,-6.20747149e-1,-4.28010911e-1,-2.30345413e-1)),vec4f(-2.15638235e-1,-4.02153909e-1,-4.29767184e-2,-4.22567725e-1)));
  let c3=max(0.,6.15185238e-2+dot(max(vec4f(0.),shared0+d3*vec4f(-1.23525359e-1,3.70621562e-1,5.05598724e-1,2.55465895e-1)+m3*vec4f(1.43812883e+0,5.69746017e-1,-7.65361845e-1,-6.90644830e-2)+abs(m3)*vec4f(-9.43644524e-1,-1.07308604e-1,2.37432793e-1,2.40349337e-1)+vec4f(-1.93386364e+0,2.39023715e-1,1.13029502e-1,-8.99015486e-1)),vec4f(-1.68219078e+0,-6.20220974e-2,-2.60660201e-1,5.84318697e-1))+dot(max(vec4f(0.),shared4+d3*vec4f(3.71874630e-1,1.81583449e-1,-2.95375317e-1,-2.20098928e-1)+m3*vec4f(-3.28719884e-1,-3.76562953e-1,-4.76055369e-2,-5.15212491e-2)+abs(m3)*vec4f(-4.19089615e-1,2.32190982e-1,-3.25976685e-2,-3.40817958e-1)+vec4f(-1.23548830e+0,-1.63424045e-1,-3.77878338e-1,6.20631695e-1)),vec4f(-7.26058006e-1,-2.25129798e-1,2.77208555e-2,-4.86539006e-1))+dot(max(vec4f(0.),shared8+d3*vec4f(-1.60913900e-1,9.84379232e-1,-4.62307751e-1,-3.09729338e-1)+m3*vec4f(4.89037722e-1,-3.82446826e-1,2.55027026e-1,-1.31344050e-2)+abs(m3)*vec4f(1.21020861e-1,3.03009331e-1,-2.67888248e-1,7.82316029e-1)+vec4f(4.74990606e-1,-6.20747149e-1,-4.28010911e-1,-2.30345413e-1)),vec4f(-2.15638235e-1,-4.02153909e-1,-4.29767184e-2,-4.22567725e-1)));
  let total=c0+c1+c2+c3;
  let diff=c0*(.5*(a0+b0)-value)+c1*(.5*(a1+b1)-value)+c2*(.5*(a2+b2)-value)+c3*(.5*(a3+b3)-value);
  return value+diff*(1.00000000e+0/max(1.,total/.88));
}

fn receiverTrust(f:vec3f,estimate:vec3f,source:vec3f)->f32{
 if(f.y<=.025){return 0.;}
 let y=vec3f(.2126,.7152,.0722);
 let u=dot(y,estimate);
 let v=dot(y,source);
 let den=1./(.025+u+v);
 let frac=(v-u)*den;
 let d=abs(source-estimate);
 let x=array<f32,8>(f.x,f.y,f.z,frac,abs(frac),max(max(d.x,d.y),d.z)*den,u/(.15+u),v/(.15+v));
 return clamp(1.68855071e-1+dot(max(vec4f(0.),vec4f(-2.00827926e-1,3.69441539e-1,-6.56477362e-2,-4.25282959e-3)+x[0]*vec4f(4.99175042e-2,2.71677613e-1,1.05296922e+0,-1.01113237e-1)+x[1]*vec4f(-1.66265532e-1,5.27585261e-2,3.07295203e-1,-3.27108353e-1)+x[2]*vec4f(1.95968784e-2,-2.32989490e-1,9.83936369e-1,-2.53629297e-1)+x[3]*vec4f(-1.08633094e-1,2.16782403e+0,2.59544939e-1,-2.50391364e-2)+x[4]*vec4f(-1.93562463e-1,-1.44618288e-1,-1.07423961e-1,3.17419320e-2)+x[5]*vec4f(2.65815272e-3,-8.45542643e-4,-2.27352753e-1,-1.41286835e-1)+x[6]*vec4f(-6.57274649e-2,-4.94288325e-1,-4.65920627e-1,-2.66617477e-1)+x[7]*vec4f(-1.93275943e-1,-5.25369287e-1,-4.80322868e-1,-1.23321421e-1)),vec4f(-3.08519080e-2,-1.16213024e+0,8.86994064e-1,3.95477451e-2))+dot(max(vec4f(0.),vec4f(2.36898977e-2,-3.18471074e-1,3.75828773e-1,1.64122581e-1)+x[0]*vec4f(-1.96001694e-1,-2.78210968e-1,-3.49271983e-1,7.11452544e-1)+x[1]*vec4f(8.25419724e-1,-2.12212577e-1,9.59885061e-1,-3.23744595e-1)+x[2]*vec4f(4.33867544e-1,-3.04860979e-1,5.21590650e-1,-7.70561934e-1)+x[3]*vec4f(5.71577907e-1,1.91632304e-2,3.83636087e-1,7.15842783e-1)+x[4]*vec4f(-4.62588459e-1,-3.39606225e-1,-2.87309699e-2,-7.91301548e-1)+x[5]*vec4f(-2.15472698e-1,1.20286094e-2,2.41711512e-1,7.73909628e-1)+x[6]*vec4f(-9.85840112e-2,4.95581329e-2,5.48670329e-2,2.49564394e-1)+x[7]*vec4f(4.65766042e-1,2.57527769e-1,-1.72905207e-1,6.54697120e-1)),vec4f(-7.99886465e-1,-9.20053478e-3,-4.80023950e-1,7.11656690e-1)),0.,.78);
}
var<private> receiverFit:vec3f;
// Reconstruct the angular and photometric support of each sample in
// the existing four-position coverage pass. No prior-frame data is read.
var<private> facetLive:f32;
var<private> facetTight:vec3f;
var<private> facetWide:vec3f;
var<private> facetLocal:vec3f;
var<private> facetGeo:vec4f;
var<private> facetStats:vec4f;
var<private> facetPaint:vec4f;
var<private> facetAnchor:vec3f;
var<private> facetRaw:vec3f;

struct FacetSet {
  w:vec4f,
  r:vec4f,
  g:vec4f,
  b:vec4f,
}
fn facetAdd(s:ptr<function,FacetSet>,kernel:vec4f,rgb:vec3f){
 (*s).w+=kernel;
 (*s).r+=kernel*rgb.x;
 (*s).g+=kernel*rgb.y;
 (*s).b+=kernel*rgb.z;
}
fn facetSum(s:FacetSet,backup:vec3f)->vec3f{
 let mass=s.w;
 let confidence=smoothstep(vec4f(.002),vec4f(.046),mass);
 let u=confidence/max(vec4f(.000001),mass);
 let value=vec3f(dot(u,s.r),dot(u,s.g),dot(u,s.b));
 return .25*(value+backup*dot(1.-confidence,vec4f(1.)));
}
fn facetY(c:vec3f)->f32{return dot(c,vec3f(.2126,.7152,.0722));}
fn facetMin(v:vec4f)->f32{return min(min(v.x,v.y),min(v.z,v.w));}
fn facetMax(v:vec4f)->f32{return max(max(v.x,v.y),max(v.z,v.w));}
fn facetIndex(s:FacetSet,i:i32)->vec3f{
  return vec3f(s.r[i],s.g[i],s.b[i]);
}
fn facetSource(P:vec3f,N:vec3f,V:vec3f,r:f32,paint:vec4f,vis:vec2f,onlySpec:bool)->vec3f{
  let f=mix(vec3f(.04),paint.rgb,paint.w);
  var sum=vec3f(0.);
  for(var i=0u;i<2u;i++){
    if(vis[i]<.001){continue;}
    let emitter=coverage.emitters[2u*i];
    let flux=coverage.emitters[2u*i+1u];
    let vector=emitter.xyz-select(P,vec3f(0.),emitter.w>.5);
    let d2=max(.00001,dot(vector,vector));
    let inv=inverseSqrt(d2);
    let L=vector*inv;
    let angle=flux.w*select(inv,1.,emitter.w>.5);
    let nl=dot(N,L);
    if(nl<.0001){continue;}
    let spec=evalFiniteGGX(N,V,L,f,r,angle);
    let diffuse=select(.31830988618*(1.-paint.w)*paint.rgb*(1.-f),vec3f(0.),onlySpec);
    sum+=(spec+diffuse)*flux.rgb*vis[i]*nl/select(max(.08,d2),1.,emitter.w>.5);
  }
  return sum;
}

// Project each visible tangent plane onto the four physical pixel samples.
// This phase pattern is checked against the local D3D12 depth capture.
// Unsupported samples retain the original resolve, including glass and the sky.
fn footprint(p:vec2i,size:vec2i,z:vec4f,base:vec3f)->vec4f{
  let map=coverage.rawFromDisplay;
  let u=(vec2f(p)+.5)*map.xy+map.zw-.5;
  let center=vec2i(floor(u+.5));
  if(any(center<vec2i(1)) || any(center+1>=vec2i(textureDimensions(color)))){return vec4f(0.);}
  let sx=vec4f(-.125,.375,-.375,.125);
  let sy=vec4f(-.375,-.125,.125,.375);
  var sum=vec4f(0.);
  var r=vec4f(0.);
  var g=vec4f(0.);
  var b=vec4f(0.);
  var high=0.;
  var low=1.e6;
  var nearby=vec3f(0.);
  var widest=0.;
var sharp:FacetSet;
  var broad:FacetSet;
  var direct:FacetSet;
  var pigment:FacetSet;
  var light:FacetSet;
  var props:FacetSet;
  var curvature=0.;
  var roughRange=0.;
  let centerRgb=textureLoad(color,center,0).rgb;
  var optical=false;
  let centerN=textureLoad(shadeNormals,center,0);
  let cm=textureLoad(capPaint,center,0);
  let a0=capRead(p,0).xyz;
  let a1=capRead(p,1).xyz;
  let a2=capRead(p,2).xyz;
  let a3=capRead(p,3).xyz;
  let nx=vec4f(a0.x,a1.x,a2.x,a3.x);
  let ny=vec4f(a0.y,a1.y,a2.y,a3.y);
  let nz=vec4f(a0.z,a1.z,a2.z,a3.z);
  let spread=1.-length(a0+a1+a2+a3)*.25;
  var peakSpec=0.;

  let tolerance=max(vec4f(6.e-7),z*.00016);
  for(var j=-1;j<=1;j++){
    for(var i=-1;i<=1;i++){
      let q=center+vec2i(i,j);
      let n=textureLoad(normals,q,0);
      let tag=textureLoad(materials,q,0).x;
      if(tag>.05){
        if(coverage.relight.w<1.5 || textureLoad(shadeNormals,q,0).w>.045 ||
           textureLoad(capPaint,q,0).a<0.){return vec4f(0.);}
        optical=true;
      }else if(tag< -.05 || n.a<0.){return vec4f(0.);}
      let point=textureLoad(points,q,0);
      if(point.w<.5){continue;}
      let clip=coverage.transforms[0]*vec4f(point.xyz,1.);
      let z0=1.-clip.z/max(.00001,clip.w);
      let plane=vec4f(n.xyz,-dot(n.xyz,point.xyz))*coverage.inverseVP;
      if(abs(plane.z)<1.e-6){continue;}
      let slope=plane.xy/plane.z*vec2f(2.,-2.)/vec2f(size);
      let dist=(vec2f(q)-u)/map.xy;
      let dx=sx-dist.x;
      let dy=sy-dist.y;
      let residual=abs((vec4f(z0)-z)+slope.x*dx+slope.y*dy);
      let t=residual/tolerance;
      let k=exp2(-(dx*dx+dy*dy)*3.4)/(1.+t*t);
      let rgb=textureLoad(color,q,0).rgb;
      sum+=k;
let shading=textureLoad(shadeNormals,q,0);
      let surface=textureLoad(capPaint,q,0);
      let agreement=abs(shading.x*nx+shading.y*ny+shading.z*nz);
      let incidence=clamp(agreement,vec4f(0.),vec4f(1.));
      let normalCost=max(vec4f(0.),1.-incidence);
      if(i==0 && j==0){
         let planeFit=1./(1.+.11*t*t);
         let joint=planeFit/(1.+4.*normalCost);
         receiverFit=vec3f(dot(joint,vec4f(.25)),dot(planeFit,vec4f(.25)),clamp(5.*spread,0.,1.));
      }
      let d2=dx*dx+dy*dy;
      let wideWeight=exp2(-1.54*d2)/(1.+.019*t*t+2.8*normalCost);
      let fineWeight=exp2(-3.15*d2)/(1.+.58*t*t+10.*normalCost);
      facetAdd(&sharp,fineWeight,rgb);
      facetAdd(&broad,wideWeight,rgb);
      let gl=textureLoad(dominant,q,0);
      let code=select(round(gl.w*2048.)-1.,-gl.w-1.,gl.w<0.);
      if(code>=0. && code<1024. && gl.w<1.){
        let flags=u32(code);
        let visible=vec2f(f32(flags&31u),f32(flags>>5u))/31.;
        let wk=wideWeight*incidence*incidence;
        facetAdd(&light,wk,vec3f(visible,shading.w));
        facetAdd(&pigment,wk,surface.xyz);
        facetAdd(&direct,wk,gl.rgb);
        facetAdd(&props,wk,vec3f(surface.w,select(0.,1.,gl.w<0.),1.));
        peakSpec=max(peakSpec,facetY(gl.rgb));
      }
      curvature=max(curvature,1.-abs(dot(shading.xyz,centerN.xyz)));
      roughRange=max(roughRange,abs(shading.w-centerN.w));

      r+=k*rgb.r;
      g+=k*rgb.g;
      b+=k*rgb.b;
      let luma=dot(rgb,vec3f(.2126,.7152,.0722));
      high=max(high,luma);
      low=min(low,luma);
    }
  }
  let confidence=smoothstep(vec4f(.0015),vec4f(.08),sum);
  let w=.25*confidence/max(sum,vec4f(.0001));
  let integrated=vec3f(dot(r,w),dot(g,w),dot(b,w));
  let valid=dot(confidence,vec4f(.25));
  let supported=integrated+(1.-valid)*base;
  if(optical){return vec4f(facetSum(broad,centerRgb),1.);}
  let amount=smoothstep(.08,.42,(high-low)/(high+.05));
if(amount<.001 && curvature<.04 && spread<.004){return vec4f(supported,amount);}
  facetLive=1.;
  facetAnchor=supported;
  facetRaw=centerRgb;
  facetTight=facetSum(sharp,supported);
  facetWide=facetSum(broad,supported);
  let conf=smoothstep(vec4f(.002),vec4f(.046),broad.w);
  var local=vec3f(0.);
  for(var i=0;i<4;i++){
    if(light.w[i]<.003 || conf[i]<.05){continue;}
    let norm=1./light.w[i];
    let P=vec2f(p)+.5+vec2f(sx[i],sy[i]);
    let h=coverage.inverseVP*vec4f(P/vec2f(size)*vec2f(2.,-2.)+vec2f(-1.,1.),1.-z[i],1.);
    let xyz=h.xyz/max(h.w,.000001);
    let v=normalize(coverage.eye.xyz-xyz);
    let un=vec3f(nx[i],ny[i],nz[i]);
    let n=select(-un,un,dot(un,v)>0.);
    let donor=facetIndex(direct,i)*norm;
    let surfaceInfo=facetIndex(props,i)*norm;
    let lum=facetIndex(light,i)*norm;
    let mat=vec4f(facetIndex(pigment,i)*norm,surfaceInfo.x);
    let expected=facetSource(xyz,n,v,clamp(lum.z,.085,1.),mat,lum.xy,surfaceInfo.y>.5);
    let certainty=smoothstep(.05,.75,light.w[i]/max(.0001,broad.w[i]))*conf[i];
    let change=clamp(expected-donor,-donor,.012+2.*donor);
    local+=change*certainty;
  }
  facetLocal=max(vec3f(0.),facetWide+.25*local);
  facetGeo=vec4f(valid,facetMin(conf),min(.2,spread)*5.,clamp(curvature,0.,1.));
  facetStats=vec4f(high,low,peakSpec,roughRange);
  facetPaint=vec4f(centerN.w,cm.w,length(u-vec2f(center)),amount);
  return vec4f(supported,amount);

}

// Four coverage samples belong to the output pixel. Source color, world
// positions and motion live on a separate, jittered shading lattice.
@group(0) @binding(2) var samples:texture_depth_multisampled_2d;
@group(0) @binding(3) var points:texture_2d<f32>;
@group(0) @binding(4) var color:texture_2d<f32>;
@group(0) @binding(5) var temporal:texture_2d<f32>;
@group(0) @binding(6) var result:texture_storage_2d<rgba16float,write>;
@group(0) @binding(7) var materials:texture_2d<f32>;
@group(0) @binding(8) var motion:texture_2d<f32>;
@group(0) @binding(9) var normals:texture_2d<f32>;

fn depth4(p:vec2i)->vec4f {
  return 1.0-vec4f(textureLoad(samples,p,0),textureLoad(samples,p,1),
                   textureLoad(samples,p,2),textureLoad(samples,p,3));
}
fn occupancy(z:vec4f,mid:f32)->f32 {
  return dot(select(vec4f(0.0),vec4f(0.25),z>vec4f(mid)),vec4f(1.0));
}
fn projectedZ(q:vec2i)->f32 {
  let t=textureLoad(points,q,0);
  let clip=coverage.transforms[0]*vec4f(t.xyz,1.0);
  return select(0.0,max(0.0,1.0-clip.z/max(0.00001,clip.w)),t.w>0.5);
}
fn reconstruct(p:vec2i,size:vec2i,original:vec3f)->vec3f {
  if(any(p<vec2i(1))||any(p>=size-1)){return original;}
  let x=vec2i(1,0);
  let y=vec2i(0,1);
  let z=depth4(p);
  let ring=1.0-vec4f(textureLoad(samples,p-x,0),textureLoad(samples,p+x,0),
                     textureLoad(samples,p-y,0),textureLoad(samples,p+y,0));
  let a=max(ring,z);
  let b=min(ring,z);
  let nearZ=max(max(a.x,a.y),max(a.z,a.w));
  let farZ=min(min(b.x,b.y),min(b.z,b.w));
  let band=max(0.000002,nearZ*0.014);
  let gap=nearZ-farZ;
  if(guideLayers && coverage.relight.w>0. && (any(abs(ring.xz+ring.yw-2.*z.x)>vec2f(max(2.e-6,nearZ*.001))) || (coverage.relight.w>1.5 && abs((z.x-z.y)+(z.w-z.z))>max(4.e-7,nearZ*.00022))) && farZ>1.e-6){
    useSurfaceHistory=true;
    let fit=footprint(p,size,z,original);
    if(fit.a>.001){return mix(original,fit.rgb,fit.a);}
  }
  if(useCrease){
    let c=crease(p,size,original,z,ring,nearZ);
    if(c.x>=0.0){return c;}
  }
  if(gap<band){return surfaceDetail(p,original);}
  if(fitLayers){return coverageLayers(p,size,z,original,smoothstep(band,band*2.5,gap));}
  let mid=0.5*(nearZ+farZ);
  let rawLimit=vec2i(textureDimensions(color))-1;
  let map=coverage.rawFromDisplay;
  let u=(vec2f(p)+0.5)*map.xy+map.zw-0.5;
  let center=vec2i(floor(u+0.5));
  let depthRange=max(band*1.8,0.235*gap);
  var front=vec4f(0.0);
  var back=vec4f(0.0);
  var maxMotion=0.0;
  // Gather *before* temporal reconstruction so a background pixel that
  // was hidden one frame ago has a valid current-frame reconstruction.
  for(var j=-1;j<=1;j++){
    for(var i=-1;i<=1;i++){
      let q=clamp(center+vec2i(i,j),vec2i(0),rawLimit);
      if(abs(textureLoad(materials,q,0).r)>0.05){return original;}
      if(textureLoad(normals,q,0).w<0.0){return original;}
      let d=projectedZ(q);
      let closer=d>mid;
      if(abs(d-select(farZ,nearZ,closer))>depthRange){continue;}
      let v=textureLoad(motion,q,0).xy*vec2f(size)*0.5;
      maxMotion=max(maxMotion,dot(v,v));
      let t=vec2f(q)-u;
      let weight=exp2(-dot(t,t)*1.65);
      let s=vec4f(textureLoad(color,q,0).rgb,1.0)*weight;
      if(closer){front+=s;}else{back+=s;}
    }
  }
  var f=occupancy(z,mid);
  if((f>0.0 && front.w<0.001)||(f<1.0 && back.w<0.001)){return original;}
  if(front.w>0.001 && back.w>0.001){
    let l=occupancy(depth4(p-x),mid);
    let r=occupancy(depth4(p+x),mid);
    let t=occupancy(depth4(p-y),mid);
    let bottom=occupancy(depth4(p+y),mid);
    let tangent=vec2f(abs(t-bottom),abs(l-r));
    let w=vec2f(0.048)+0.22*tangent;
    f=(f+dot(w,vec2f(l+r,t+bottom)))/(1.0+2.0*(w.x+w.y));
  }
  let curr=mix(back.rgb/max(0.001,back.w),front.rgb/max(0.001,front.w),f);
  let moving=smoothstep(0.0001,0.5,maxMotion);
  let blend=mix(select(.075,select(.66,.12,keepEdge),useLightLayer && coverage.relight.x>0.),0.89,moving);
  return mix(original,curr,blend*smoothstep(band,band*2.5,gap));
}

// During a lamp sweep, use the current footprint's mean to correct
// the lagging energy in the temporally reconstructed detail. Register
// the neighborhoods in display space so jitter cannot change the weight
// of a thin silhouette each frame.
fn relit(p:vec2i, size:vec2i, base:vec3f)->vec3f{
  let map=coverage.rawFromDisplay;
  let u=(vec2f(p)+.5)*map.xy+map.zw-.5;
  let q=vec2i(floor(u));
  if(any(q<vec2i(1)) || any(q+2>=vec2i(textureDimensions(color))) ||
     any(p<vec2i(1)) || any(p+1>=size) || abs(textureLoad(materials,q,0).x)>.05){return base;}
  let v=textureLoad(motion,q,0).xy*vec2f(size)*.5;
  if(dot(v,v)>.1){return base;}
  let k=vec3f(.2126,.7152,.0722);
  var old=vec3f(0);
  for(var y=-1;y<=1;y++){
    for(var x=-1;x<=1;x++){
      old+=textureLoad(temporal,p+vec2i(x,y),0).rgb*f32((2-abs(x))*(2-abs(y)));
    }
  }
  old*=.0625;
  var fresh=vec4f(0);
  for(var y=-1;y<=2;y++){
    for(var x=-1;x<=2;x++){
      let c=q+vec2i(x,y);
      let d=(vec2f(c)-u)/map.xy;
      let w=exp2(-1.36*dot(d,d));
      fresh+=vec4f(textureLoad(color,c,0).rgb,1)*w;
    }
  }
  let delta=fresh.rgb/fresh.w-old;
  let e=dot(old,k)+.015;
  let gain=clamp(dot(delta,k)/e,-.53,.85);
  let strength=smoothstep(.04,.22,abs(gain));
  return base*(1.+.72*strength*gain);
}

fn haloGuide(a:vec3f)->vec3f{
 let b=max(a,vec3f(0.));
 return b*inverseSqrt((b+.004)*(b+.34));
}
fn haloDonor(q:vec2i,pt:vec3f,n:vec4f,paint:vec4f,key:f32,guide:vec3f)->vec4f{
 let donor=textureLoad(shadeNormals,q,0);
 let a=textureLoad(capPaint,q,0);
 let delta=abs(a-paint);
 let neighbor=textureLoad(temporal,q,0).rgb;
 let jump=abs(haloGuide(neighbor)-guide);
 let k=max(max(jump.x,jump.y),jump.z);
 let same=dot(n.xyz,donor.xyz)>.997 && abs(donor.w-n.w)<.015 && max(max(delta.x,delta.y),max(delta.z,delta.w))<.018;
 let step=textureLoad(points,q,0).xyz-pt;
 let plane=dot(n.xyz,step);
 let accept=same && plane*plane<.0009*dot(step,step)+1.e-10;

 let w=max(0.,1.-k*k*190.);
 return vec4f(neighbor,select(0.,w*w,accept));
}
fn haloPair(p:vec2i,size:vec2i,value:vec3f,raw:vec3f)->vec3f{
 if(coverage.relight.w<1.5 || coverage.eye.w<.5 || useSurfaceHistory || any(p<vec2i(5)) || any(p+5>=size)){return value;}
 let n=textureLoad(shadeNormals,p,0);
 let paint=textureLoad(capPaint,p,0);
 if(n.w<.055 || dot(n.xyz,n.xyz)<.9 || paint.w<.35 || n.w>=.41){return value;}
 if(haloProtected(p,size)){return value;}
 let pt=textureLoad(points,p,0).xyz;
 let key=0.;
 let guide=haloGuide(raw);
 let dirs=array<vec2i,4>(vec2i(4,0),vec2i(0,4),vec2i(3,3),vec2i(3,-3));
 var estimate=vec4f(raw,1.);
 var valid=0.;
 for(var i=0;i<4;i++){
   let a=haloDonor(p+dirs[i],pt,n,paint,key,guide);
   let b=haloDonor(p-dirs[i],pt,n,paint,key,guide);
   let w=min(a.w,b.w);
   estimate+=w*vec4f(a.rgb+b.rgb,2.);
   valid+=select(0.,1.,w>0.);
 }
 let dev=abs(haloGuide(value)-guide);
 let trust=1.-smoothstep(.006,.035,max(max(dev.x,dev.y),dev.z));
 return max(vec3f(0.),value+.72*trust*(estimate.rgb/estimate.w-raw));
}

fn keelCove(p:vec2i,size:vec2i,base:vec3f)->vec3f{
 if(facetPaint.y>.10 || facetPaint.x<.16 || facetGeo.w<.32 ||
    any(p<vec2i(5)) || any(p+5>=size)){return base;}
 let n=textureLoad(shadeNormals,p,0).xyz;
 let center=textureLoad(points,p,0).xyz;
 let paint=textureLoad(capPaint,p,0).xyz;
 let eye=coverage.eye.xyz-center;
 let scale=max(.00004,length(eye)/f32(size.y));
 var value=base;
 var best=0.;
 for(var axis=0;axis<2;axis++){
    let d=select(vec2i(5,0),vec2i(0,5),axis==1);
    let l=p-d;
    let r=p+d;
    let a=textureLoad(shadeNormals,l,0);
    let b=textureLoad(shadeNormals,r,0);
    if(dot(a.xyz,b.xyz)<.91 || min(a.w,b.w)<.15){continue;}
    let up=normalize(a.xyz+b.xyz);
    let face=dot(n,up);
    if(abs(face)>.92){continue;}
    let u=textureLoad(points,l,0);
    let v=textureLoad(points,r,0);
    if(min(u.w,v.w)<.5){continue;}
    let height=dot(.5*(u.xyz+v.xyz)-center,up);
    let separation=v.xyz-u.xyz;
    if(height<scale*.025 || height>scale*5. || abs(dot(up,separation))>scale*.52 ||
       dot(separation,separation)>841.*scale*scale){continue;}
    let x=textureLoad(capPaint,l,0);
    let y=textureLoad(capPaint,r,0);
    if(max(x.w,y.w)>.1 || abs(textureLoad(materials,l,0).x)>.05 || abs(textureLoad(materials,r,0).x)>.05){continue;}
    let outer=.5*(x.xyz+y.xyz);
    let shift=abs(outer-paint);
    if(max(max(shift.x,shift.y),shift.z)>.18){continue;}
    let width=.10*abs(dot(separation,n));
    if(width<.12*scale || width>scale*3.){continue;}
    let agree=abs(dot(a.xyz,b.xyz));
    let trust=smoothstep(.91,.987,agree)*(1.-smoothstep(.48,.92,abs(face)))*
          smoothstep(.025,.29,height/scale)*(1.-smoothstep(.12,.52,abs(dot(up,separation))/scale));
    if(trust<=best){continue;}
    let aperture=.5*(1.-height*inverseSqrt(width*width+height*height));
    let flux=.5*(textureLoad(color,l,0).rgb+textureLoad(color,r,0).rgb);
    let escape=aperture/(1.-(1.-aperture)*min(vec3f(.94),paint));
    let wall=flux*escape*clamp(paint/max(vec3f(.035),outer),vec3f(.3),vec3f(1.5));
    let energy=textureLoad(dominant,p,0);
    let direct=select(vec3f(0.),energy.rgb,abs(energy.w)>0.);
    let predicted=max(direct,wall);

    // Reconstruct only a narrow recess bounded by like material on the
    // same plane. Strong illumination differences remain genuine edges.
    let contrast=abs(facetY(textureLoad(color,l,0).rgb)-facetY(textureLoad(color,r,0).rgb))/(.02+facetY(flux));
    let narrow=(1.-smoothstep(1.45,3.9,height/scale))*(1.-smoothstep(.14,.64,contrast));
    let cavity=mix(predicted,flux,.22+.61*narrow);
    value=mix(base,cavity,trust*.96);
    best=trust;
 }
 return value;
}
fn sphereView(p:vec2i,size:vec2i,base:vec3f)->vec3f{
  var mask=u32(coverage.spheres.x);
  if(mask==0u){return base;}
  let eye=coverage.eye.xyz;
  let ndc=(vec2f(p)+.5)/vec2f(size)*vec2f(2.,-2.)+vec2f(-1.,1.);
  let far=coverage.inverseVP*vec4f(ndc,1.,1.);
  let arm=far.xyz-eye*far.w;
  let inv=inverseSqrt(dot(arm,arm));
  let ray=arm*inv;
  let footprint=length(coverage.inverseVP[1].xyz)*inv*2./f32(size.y);
  var color=base;
  var nearest=1.e8;
  while(mask!=0u){
    let i=firstTrailingBit(mask);
    mask=mask&(mask-1u);
    let center=coverage.emitters[i*2u].xyz-eye;
    let flux=coverage.emitters[i*2u+1u];
    let r=flux.w;
    let axial=dot(center,ray);
    let d=center-ray*axial;
    let d2=dot(d,d);
    let w=max(1.e-6,footprint*axial);
    if(axial<.0 || d2>(r+w)*(r+w)){continue;}
    let chord=sqrt(max(0.,r*r-d2));
    let t=axial-chord;
    if(t<=0. || t>=nearest){continue;}
    let clip=coverage.transforms[0]*vec4f(eye+ray*t,1.);
    let z=1.-clip.z/clip.w;
    if(z<=0. || z>1.){continue;}
    let visible=1.-occupancy(depth4(p),z);
    if(visible<=0.){continue;}
    let edge=saturate(.5+(r-sqrt(d2))/w);
    // A diffuse core behind a lightly frosted shell.
    let light=flux.rgb*(.52+.66*chord/r);
    color=mix(base,light,visible*edge);
    nearest=t;
  }
  return color;
}
@compute @workgroup_size(8,8)
fn resolve(@builtin(global_invocation_id) id:vec3u){
  let size=vec2i(textureDimensions(temporal));
  let p=vec2i(id.xy);
  if(any(p>=size)){return;}
  let c=textureLoad(temporal,p,0);
  if(coverage.spheres.y>.5){
    textureStore(result,p,vec4f(sphereView(p,size,c.rgb),c.a));
    return;
  }
  var source=c.rgb;
  if(useTransfer && coverage.relight.x>0.){source=relit(p,size,source);}
  // The guide is private to reconstruction. Restore opaque display alpha.
  let alpha=select(c.a,1.,guideLayers && coverage.relight.w>0.);
  let projected=reconstruct(p,size,source);
  let estimate=bandResolve(p,size,projected);
  var outputColor=estimate;
  if(facetLive>.5){
    let centerY=max(0.,facetY(estimate));
    let detailLog=log(1.+40.*max(vec3f(0.),facetStats.xyz));
    let logCenter=log(1.+40.*centerY);
    let deltaA=clamp((vec4f(facetY(source),facetY(facetAnchor),facetY(facetTight),facetY(facetWide))-centerY)/(.01+centerY),vec4f(-2.),vec4f(2.));
    let deltaB=clamp((vec3f(facetY(facetLocal),facetY(facetRaw),facetY(projected))-centerY)/(.01+centerY),vec3f(-2.),vec3f(2.));
    let h0=max(vec4f(0.),vec4f(5.35301065e+0,2.98239565e+0,-8.73639870e+0,-6.90288591e+0)+facetGeo.x*vec4f(3.54078412e+0,-2.47995424e+0,9.52345848e-1,1.16682577e+0)+facetGeo.y*vec4f(-6.62174988e+0,-9.66877997e-1,4.85474157e+0,7.01910496e+0)+facetGeo.z*vec4f(-1.53267813e+0,-1.08702159e+0,-6.37651384e-1,1.51975170e-1)+facetGeo.w*vec4f(-3.64032805e-1,1.59784150e+0,2.21221179e-1,-5.51996887e-1)+detailLog.x*vec4f(-1.12444592e+0,2.76937932e-1,3.24475408e-1,-9.57740620e-2)+detailLog.y*vec4f(-1.64606643e+0,-5.61445951e-1,-1.39923489e+0,8.76104459e-2)+detailLog.z*vec4f(5.52759588e-1,4.16241735e-1,-2.28407122e-2,2.93496817e-1)+facetStats.w*vec4f(-1.48785853e+0,-4.75690889e+0,-1.14935541e+1,-4.12698317e+0)+facetPaint.x*vec4f(-1.85733104e+0,-3.76254606e+0,8.05073929e+0,-1.57655549e+0)+facetPaint.y*vec4f(-4.39392984e-1,7.62023926e-1,-3.67284656e+0,9.91287380e-2)+facetPaint.z*vec4f(1.04726923e+0,1.19016886e+0,1.75389683e+0,-1.86953866e+0)+facetPaint.w*vec4f(-2.96751320e-1,-3.87135923e-1,1.43014097e+0,1.92919743e+0)+logCenter*vec4f(8.98645580e-1,7.79427946e-1,-7.28572488e-1,-9.30964589e-1)+deltaA.x*vec4f(-6.51548922e-1,-1.48164439e+0,-1.93026757e+0,1.63751876e+0)+deltaA.y*vec4f(-1.45499814e+0,1.65174437e+0,8.84984314e-1,1.27501810e+0)+deltaA.z*vec4f(1.78928626e+0,9.00612473e-1,1.02500403e+0,-1.08144951e+0)+deltaA.w*vec4f(-1.53967535e+0,-3.99228960e-1,2.89277017e-1,6.18163764e-1)+deltaB.x*vec4f(1.10716558e+0,2.80831724e-1,-2.04105973e+0,7.18464494e-1)+deltaB.y*vec4f(-5.53410113e-1,1.03339410e+0,4.10122335e-1,-6.88310802e-1)+deltaB.z*vec4f(-2.74070597e+0,1.85274959e+0,-4.21498299e-1,1.14485681e+0));
    let h4=max(vec4f(0.),vec4f(5.85400248e+0,-6.63225079e+0,-3.49100542e+0,1.62587416e+0)+facetGeo.x*vec4f(-3.71350908e+0,3.68970323e+0,5.54458857e+0,-2.22854090e+0)+facetGeo.y*vec4f(-2.11199045e+0,7.11238533e-2,-2.71236300e+0,6.58469856e-1)+facetGeo.z*vec4f(-1.19002783e+0,-9.51224983e-1,-7.85809159e-1,1.28299618e+0)+facetGeo.w*vec4f(-7.38814414e-1,3.95730436e-1,-1.57082689e+0,-1.31546664e+0)+detailLog.x*vec4f(-1.46140039e-1,-8.05651605e-1,-7.71517456e-2,7.28730321e-1)+detailLog.y*vec4f(-1.89033911e-1,-6.54068351e-1,-7.28446960e-1,1.32721081e-1)+detailLog.z*vec4f(-3.13261271e-1,6.95818663e-1,4.81251553e-2,-5.44530988e-1)+facetStats.w*vec4f(-5.02414179e+0,-1.89332318e+0,-5.38760948e+0,-4.06934023e+0)+facetPaint.x*vec4f(6.16561079e+0,5.12086868e+0,1.02381063e+0,-2.54958153e+0)+facetPaint.y*vec4f(-2.38699841e+0,7.84505606e-1,7.50111222e-1,6.50713325e-1)+facetPaint.z*vec4f(-1.05604362e+0,8.30766082e-1,-5.00191748e-2,3.39560533e+0)+facetPaint.w*vec4f(-8.43056068e-2,2.41576582e-1,1.15398753e+0,7.08165765e-1)+logCenter*vec4f(6.02191985e-1,2.87565589e-1,9.47189748e-1,-2.75576383e-1)+deltaA.x*vec4f(-3.60450000e-1,-1.89059973e+0,7.43148863e-1,-1.72143853e+0)+deltaA.y*vec4f(8.40803444e-1,-2.27957225e+0,-2.13893247e+0,1.85871482e-1)+deltaA.z*vec4f(1.37276053e+0,1.39797401e+0,2.72703362e+0,-2.46332812e+0)+deltaA.w*vec4f(1.22112706e-1,-2.95348144e+0,-1.73135483e+0,7.50246406e-1)+deltaB.x*vec4f(-1.77446544e-1,1.49335325e+0,-3.34615290e-1,3.99800614e-2)+deltaB.y*vec4f(-7.15389609e-1,6.89444602e-1,1.98861945e+0,-8.29039276e-1)+deltaB.z*vec4f(1.42591977e+0,-1.59268498e+0,-2.36624146e+0,-1.63529605e-1));
    let h8=max(vec4f(0.),vec4f(-2.38831329e+0,-1.12943830e+1,-1.87060165e+0,-9.75096416e+0)+facetGeo.x*vec4f(1.16376042e+0,1.37010038e+0,-8.00974905e-1,5.73648155e-1)+facetGeo.y*vec4f(2.57878184e+0,1.28274899e+1,7.23009968e+0,6.86291504e+0)+facetGeo.z*vec4f(6.20114326e-1,1.40555799e+0,2.53872108e+0,2.41470480e+0)+facetGeo.w*vec4f(1.07758629e+0,2.06519818e+0,-6.50416911e-1,2.50413847e+0)+detailLog.x*vec4f(-1.03278077e+0,3.61603163e-2,-2.29082942e-1,-6.69089437e-1)+detailLog.y*vec4f(4.24033642e-1,2.51099539e+0,-2.09361553e+0,-6.76432550e-1)+detailLog.z*vec4f(5.61034262e-1,-9.58213925e-1,3.22542161e-1,-1.67296469e-1)+facetStats.w*vec4f(-3.23215389e+0,2.83626765e-2,-1.28380156e+1,-3.05664515e+0)+facetPaint.x*vec4f(-3.61356926e+0,-3.37769437e+0,-5.87121105e+0,-4.17727202e-1)+facetPaint.y*vec4f(7.22686648e-1,-2.25991988e+0,-2.71675801e+0,2.30905700e+0)+facetPaint.z*vec4f(2.10974172e-1,-1.49441421e+0,5.76272726e+0,2.44383216e+0)+facetPaint.w*vec4f(-1.40676057e+0,-2.05300713e+0,-3.66173774e-1,5.31894565e-1)+logCenter*vec4f(8.10085475e-1,4.11572546e-1,-1.14010322e+0,1.08268189e+0)+deltaA.x*vec4f(-1.40999663e+0,9.57219660e-1,-2.15808773e+0,-4.85133141e-1)+deltaA.y*vec4f(-3.78044575e-1,-3.32942486e-1,-4.89615709e-1,-6.95910633e-1)+deltaA.z*vec4f(2.19751239e+0,4.42701951e-2,1.58702660e+0,6.62627041e-1)+deltaA.w*vec4f(-1.08744442e+0,-6.06696129e-1,6.01853490e-1,-6.70025647e-2)+deltaB.x*vec4f(9.88848031e-1,-3.46862167e-1,-2.26510310e+0,6.34944737e-1)+deltaB.y*vec4f(-1.94717455e+0,-3.18340272e-1,-2.53665400e+0,2.33960009e+0)+deltaB.z*vec4f(-1.63881719e+0,-6.81869239e-2,3.09472084e-1,4.34024483e-1));
    let w0=1.80050984e-1+dot(h0,vec4f(6.99948430e-1,2.32037544e-1,-2.76100576e-1,2.37233281e-1))+dot(h4,vec4f(-9.92554352e-2,4.75923508e-1,4.00615573e-1,-3.01557839e-1))+dot(h8,vec4f(3.26674461e-1,-8.28220546e-1,3.24904025e-1,1.51555583e-1));
    let w1=-3.54181737e-1+dot(h0,vec4f(-7.52138495e-1,2.05764621e-1,-3.48020852e-1,1.72588065e-1))+dot(h4,vec4f(-7.80190304e-2,4.50354844e-1,3.67389798e-1,4.46710855e-1))+dot(h8,vec4f(-4.43759322e-1,2.07689717e-1,-2.61809826e-1,-5.90876974e-2));
    let w2=2.90727586e-1+dot(h0,vec4f(-1.37687773e-1,-8.64648283e-1,-2.97146797e-1,-7.06212938e-1))+dot(h4,vec4f(-9.52208340e-2,-4.67574567e-1,-5.03578126e-1,2.77712762e-1))+dot(h8,vec4f(-9.15583074e-1,1.96418300e-1,-2.02370081e-2,6.14396214e-1));
    let w3=-7.10193217e-2+dot(h0,vec4f(-6.37039959e-1,2.48002678e-1,1.63389906e-1,-8.70819837e-2))+dot(h4,vec4f(-2.19550535e-1,-3.96897823e-1,6.67646229e-1,-5.29319406e-1))+dot(h8,vec4f(3.62836719e-1,2.79792190e-1,-6.22172281e-2,-2.08385721e-1));
    let w4=1.69936985e-1+dot(h0,vec4f(-1.18226461e-1,-3.14103931e-1,1.79919994e+0,-6.50869429e-1))+dot(h4,vec4f(-2.03394860e-1,-1.45590401e+0,-4.85297918e-1,3.64381045e-1))+dot(h8,vec4f(1.42612681e-1,-2.23979115e-1,-7.82595754e-1,-3.92468631e-1));
    let w5=1.26131880e+0+dot(h0,vec4f(3.11317116e-1,-2.26027638e-1,3.14756453e-1,-4.31264266e-2))+dot(h4,vec4f(4.26638186e-1,-5.56259274e-1,-3.17727238e-1,1.07955197e-2))+dot(h8,vec4f(4.35201108e-1,3.50719422e-1,-3.32177669e-1,3.36363584e-1));
    let w6=-3.76718014e-1+dot(h0,vec4f(-9.29037809e-1,2.14335874e-1,-5.54921508e-1,2.81686097e-1))+dot(h4,vec4f(-8.67838934e-2,1.18119025e+0,-4.39575225e-1,1.37082666e-1))+dot(h8,vec4f(-5.11799335e-1,3.81721228e-1,4.45277631e-1,-5.35068214e-1));
    let w7=-4.81047720e-1+dot(h0,vec4f(-5.69635570e-1,-3.11463088e-1,1.72541458e-2,-4.78513658e-1))+dot(h4,vec4f(-9.97447148e-2,-1.06599480e-2,-5.57002379e-3,1.88645616e-1))+dot(h8,vec4f(-3.85613948e-1,1.17915027e-1,8.46572816e-2,-1.77897066e-2));
    let m0=max(vec4f(w0,w1,w2,w3),vec4f(w4,w5,w6,w7));
    let upper=max(max(m0.x,m0.y),max(m0.z,m0.w));
    let a0=exp(w0-upper);
    let a1=exp(w1-upper);
    let a2=exp(w2-upper);
    let a3=exp(w3-upper);
    let a4=exp(w4-upper);
    let a5=exp(w5-upper);
    let a6=exp(w6-upper);
    let a7=exp(w7-upper);
    outputColor=(estimate*a0+source*a1+facetAnchor*a2+facetTight*a3+facetWide*a4+facetLocal*a5+facetRaw*a6+projected*a7)/(a0+a1+a2+a3+a4+a5+a6+a7);
    }
  if(coverage.relight.w>1.5 && facetLive>.5){
       outputColor=mix(outputColor,facetRaw,receiverTrust(receiverFit,outputColor,facetRaw));
     }
     if(facetLive>.5 && coverage.relight.w>1.5){
      outputColor=keelCove(p,size,riftResolve(p,outputColor));
    }
    let lit=stableOutput(p,size,haloPair(p,size,outputColor,c.rgb));
  textureStore(result,p,vec4f(sphereView(p,size,lit),alpha));
}

const laminaOcclusion=true;
const laminaStrength=.78;
// Close relief on a locally continuous backing. Reconstruct only where a
// thin, colored ridgeline and its backing can be identified in this frame.
fn laminaTags(p:vec2i)->vec4f{
 let a=vec4f(textureLoad(capNormalMap,p,0).a,textureLoad(capNormalMap,p,1).a,
              textureLoad(capNormalMap,p,2).a,textureLoad(capNormalMap,p,3).a);
 return (255.*a-129.)/126.;
}
fn laminaVis(p:vec2i)->vec2f{
 let w=textureLoad(dominant,p,0).w;
 let code=select(round(w*2048.)-1.,-w-1.,w<0.);
 if(code<0.||code>=1024.){return vec2f(0.);}
 return vec2f(f32(u32(code)&31u),f32(u32(code)>>5u))/31.;
}
fn laminaFace(p:vec2i,size:vec2i,base:vec3f)->vec3f{
 if(coverage.relight.w<1.5 || coverage.eye.w<.5 ||
       any(p<vec2i(3))||any(p+3>=size)){return base;}
 let m=textureLoad(capPaint,p,0);
 let a=textureLoad(shadeNormals,p,0);
 if(m.a>.09 || a.w<.2 || abs(textureLoad(materials,p,0).x)>.05){return base;}
 let c=textureLoad(points,p,0);
 let eye=coverage.eye.xyz-c.xyz;
 let scale=max(.00001,length(eye)/f32(size.y));
 let ink=sqrt(max(.0,facetY(m.xyz)));
 var best=0.;
 var corrected=base;
 for(var k=0;k<2;k++){
   let step=select(vec2i(1,0),vec2i(0,1),k==1);
   let l=p-step*3;
   let r=p+step*3;
   let an=textureLoad(shadeNormals,l,0);
   let bn=textureLoad(shadeNormals,r,0);
   if(dot(an.xyz,bn.xyz)<.997 || min(an.w,bn.w)<.21){continue;}
   let ls=textureLoad(capPaint,l,0);
   let rs=textureLoad(capPaint,r,0);
   if(max(ls.w,rs.w)>.09 || dot(ls.xyz-rs.xyz,ls.xyz-rs.xyz)>.00015){continue;}
   let n=normalize(an.xyz+bn.xyz);
   let u=textureLoad(points,l,0);
   let v=textureLoad(points,r,0);
   let center=.5*(u.xyz+v.xyz);
   let gap=v.xyz-u.xyz;
   if(min(u.w,v.w)<.5 || abs(dot(n,gap))>.14*scale || length(gap)>18.*scale){continue;}
   if(dot(n,eye)<.28*length(eye)){continue;}
   let surface=.5*(ls.xyz+rs.xyz);
   let mid=sqrt(max(.0,facetY(surface)));
   let centerDepth=dot(n,c.xyz-center);
   let foreground=abs(ink-mid)>.034;
   if(abs(centerDepth)>3.8*scale || (!foreground && (abs(centerDepth)>.11*scale || dot(n,a.xyz)<.996))){continue;}
   var seed=p;
   var height=centerDepth;
   var delta=ink-mid;
   // Find a second face anywhere inside the same three pixel footprint.
   for(var j=-1;j<=1;j+=2){
      let q=p+j*step;
      let h=dot(n,textureLoad(points,q,0).xyz-center);
      if(h<max(height,.13*scale) || h>3.8*scale){continue;}
      let paint=textureLoad(capPaint,q,0);
      let z=sqrt(max(0.,facetY(paint.xyz)))-mid;
      if(abs(z)<.034 || paint.w>.09 || (foreground && abs(z-delta)>.014)){continue;}
      seed=q;
      height=h;
      delta=z;
   }
   if(height<.10*scale || abs(delta)<.034 || abs(textureLoad(materials,seed,0).x)>.05){continue;}
   let tags=laminaTags(p);
   let cost=min(abs(tags-mid-delta),abs(tags-mid));
   if(any(cost>vec4f(.014))){continue;}
   let f=clamp((tags-mid)/delta,vec4f(0.),vec4f(1.));
   let fraction=dot(f,vec4f(.25));
   let trust=smoothstep(.034,.085,abs(delta))*smoothstep(.10,.38,height/scale);
   if(trust<=best){continue;}
   let a0=textureLoad(color,l,0).rgb;
   let b0=textureLoad(color,r,0).rgb;
   let backing=.5*(a0+b0);
   if(length(a0-b0)>.36*(.08+length(backing))){continue;}
   let colorSeed=textureLoad(color,seed,0).rgb;
   let ns=textureLoad(shadeNormals,seed,0);
   let pigment=textureLoad(capPaint,seed,0).xyz;
   let front=backing*clamp(pigment/max(surface,vec3f(.018)),vec3f(.08),vec3f(4.));
   var painted=vec3f(0.);
   if(fraction>.01){
     // Treat the backing and the narrow fin as separate layers. A sampled
     // fin face can supply its own color. A missing parallel face inherits
     // the substrate irradiance multiplied by its own albedo.
     let side=select(colorSeed,textureLoad(color,p,0).rgb,foreground && abs(dot(a.xyz,n))<.7);
     for(var j=0;j<4;j++){
       if(f[j]<.02){continue;}
       let dir=capRead(p,j).xyz;
       let same=smoothstep(.74,.98,abs(dot(dir,n)));
       let proxy=mix(side,front,same);
       let matchFace=smoothstep(.78,.97,abs(dot(dir,ns.xyz)));
       painted+=mix(proxy,colorSeed,matchFace)*f[j]*.25;
     }
   }
   let clear=1.-fraction;
   var shadow=vec3f(0.);
   var supported=0.;
   if(laminaOcclusion && clear>.005){
      let tangent=normalize(gap);
      let spacing=length(gap)/6.;
      let vis=.5*(laminaVis(l)+laminaVis(r));
      let slope=dot(tangent,eye)/dot(n,eye);
      let neg=dot(clamp((laminaTags(p-step)-mid)/delta,vec4f(0.),vec4f(1.)),vec4f(.25));
      let pos=dot(clamp((laminaTags(p+step)-mid)/delta,vec4f(0.),vec4f(1.)),vec4f(.25));
      let centroid=dot(f,select(vec4f(-.125,.375,-.375,.125),vec4f(-.375,-.125,.125,.375),k==1));
      for(var j=0u;j<2u;j++){
         let emitter=coverage.emitters[2u*j];
         let flux=coverage.emitters[2u*j+1u];
         let to=emitter.xyz-select(c.xyz,vec3f(0.),emitter.w>.5);
         let d2=max(1.e-5,dot(to,to));
         let light=to*inverseSqrt(d2);
         let nl=dot(n,light);
         if(nl<.02){continue;}
         let along=dot(tangent,light)/nl;
         let side=select(-1.,1.,along>=0.);
         let next=select(neg,pos,along>=0.);
         let extent=height/spacing*max(0.,abs(along)-max(0.,side*slope));
         let available=clamp(clear*.5+side*centroid/max(.125,fraction),0.,clear);
         let fill=mix(max(0.,extent-(1.-next)),min(extent,available),smoothstep(.01,.24,fraction));
         let blocked=clamp(fill,0.,clear)*smoothstep(.07,.37,max(next,fraction));
         shadow+=.30558*surface*flux.rgb*vis[j]*nl*blocked/select(max(.08,d2),1.,emitter.w>.5);
         supported=max(supported,blocked);
      }
   }
   if(fraction<.02 && supported<.001){continue;}
   let floor=backing*clear;
   let estimate=painted+max(floor*.35,floor-laminaStrength*shadow);
   let response=select(min(base,estimate),estimate,fraction>.02);
   corrected=response;
   best=trust;
 }
 return mix(base,corrected,.89*best);
}

 const filletStrength=0.94;
// Estimate a small relief strip, its base plane and its projected shadow
// from the measured samples. Offset is in display-pixel coordinates.
fn filletSample(p:vec2i)->f32{
 return (textureLoad(capNormalMap,p,0).a*255.-129.)/126.;
}
fn filletHigh(z:vec4f,reference:f32,bump:vec4f,h:vec4f,scale:f32)->f32{
 return facetMax(bump*(z-reference-h))*scale;
}
fn stepCoverage(t:vec4f,back:f32,top:f32)->vec4f{
 return select(vec4f(0.),vec4f(1.),abs(t-top)<abs(t-back));
}
fn filletSupport(t:vec4f,back:f32,top:f32)->bool{
 return all(min(abs(t-back),abs(t-top))<vec4f(.014));
}
fn filletStrip(p:vec2i,size:vec2i,z:vec4f,tag:vec4f,ink:f32,check:vec2<bool>)->vec4f{
 let sx=vec4f(-.125,.375,-.375,.125);
 let sy=vec4f(-.375,-.125,.125,.375);
 var best=vec4f(0.);
 if(facetMin(z)<.000001 || facetMax(z)>facetMin(z)*1.04 || facetMin(tag)<0.){return best;}
 for(var k=0;k<2;k++){
   if(!check[k]){continue;}
   let step=select(vec2i(1,0),vec2i(0,1),k==1);
   let l=p-step*3;
   let r=p+step*3;
   let ls=textureLoad(capPaint,l,0);
   let rs=textureLoad(capPaint,r,0);
   if(max(ls.w,rs.w)>.09 || dot(ls.xyz-rs.xyz,ls.xyz-rs.xyz)>.00015){continue;}
   let surface=.5*(ls.xyz+rs.xyz);
   let mid=sqrt(max(0.,facetY(surface)));
   if(mid<.06){continue;}
   let left=laminaTags(p-step);
   let right=laminaTags(p+step);
   let low=facetMin(min(tag,min(left,right)));
   let high=facetMax(max(tag,max(left,right)));
   let spread=high-low;
   if(low<0.||spread<.035 || min(abs(mid-low),abs(mid-high))>.012){continue;}
   let top=select(low,high,abs(mid-low)<abs(mid-high));
   if(top>2.10*mid || top<.205*mid || mid<.135){continue;}
   if(!filletSupport(tag,mid,top)||!filletSupport(left,mid,top)||!filletSupport(right,mid,top)){continue;}
   let f=stepCoverage(tag,mid,top);
   let lf=stepCoverage(left,mid,top);
   let rf=stepCoverage(right,mid,top);
   let frac=dot(f,vec4f(.25));
   let neg=dot(lf,vec4f(.25));
   let pos=dot(rf,vec4f(.25));
   let width=neg+frac+pos;
   if(frac>.99 || width<.2 || width>2.3 || (min(pos,neg)>0. && frac<.75)){continue;}
   let an=textureLoad(shadeNormals,l,0);
   let bn=textureLoad(shadeNormals,r,0);
   if(dot(an.xyz,bn.xyz)<.997 || min(an.w,bn.w)<.21){continue;}
   let n=normalize(an.xyz+bn.xyz);
   let u=textureLoad(points,l,0);
   let v=textureLoad(points,r,0);
   let center=.5*(u.xyz+v.xyz);
   let eye=coverage.eye.xyz-center;
   let scale=max(.00001,length(eye)/f32(size.y));
   let gap=v.xyz-u.xyz;
   if(min(u.w,v.w)<.5 || abs(dot(n,gap))>.14*scale || length(gap)>18.*scale || dot(eye,n)<.32*length(eye)){continue;}
   let clip=coverage.transforms[0]*vec4f(center,1.);
   let plane=vec4f(n,-dot(n,center))*coverage.inverseVP;
   if(abs(plane.z)<.00001 || clip.w<.001){continue;}
   let slope=plane.xy/plane.z*vec2f(2.,-2.)/vec2f(size);
   let z0=1.-clip.z/clip.w;
   let h=slope.x*sx+slope.y*sy;
   let toHeight=-plane.z*clip.w;
   let heights=(z-z0-h)*toHeight;
   var height=facetMax(heights*f);
   if(neg>0.){height=max(height,filletHigh(depth4(p-step),z0-slope[k],lf,h,toHeight));}
   if(pos>0.){height=max(height,filletHigh(depth4(p+step),z0+slope[k],rf,h,toHeight));}
   if(height<.04*scale || height>3.85*scale || facetMax(abs(heights)*(1.-f))>.125*scale){continue;}
   let trust=smoothstep(.035,.075,spread)*smoothstep(.04,.15,height/scale);
   if(trust<=best.w){continue;}
   let a0=textureLoad(color,l,0).rgb;
   let b0=textureLoad(color,r,0).rgb;
   let backing=max(a0,b0);
   if(length(a0-b0)>.65*(.08+length(backing))){continue;}
   let ratio=top/mid;
   var pigment=surface*(ratio*ratio);
   if(abs(ink-top)<.012){pigment=textureLoad(capPaint,p,0).rgb;}
   else {
     let peer=textureLoad(capPaint,select(p-step,p+step,pos>neg),0);
     if(abs(sqrt(facetY(peer.rgb))-top)<.012){pigment=peer.rgb;}
   }
   let painted=backing*clamp(pigment/max(surface,vec3f(.02)),vec3f(.05),vec3f(5.))*frac;
   let hole=1.-frac;
   let centroid=(pos-neg+.25*dot(f+lf+rf,select(sx,sy,k==1)))/width;
   let tangent=normalize(gap);
   let spacing=length(gap)/6.;
   let vis=max(laminaVis(l),laminaVis(r));
   let viewSlope=dot(tangent,eye)/dot(n,eye);
   var shadow=vec3f(0.);
   for(var j=0u;j<2u;j++){
      let emitter=coverage.emitters[2u*j];
      let flux=coverage.emitters[2u*j+1u];
      let to=emitter.xyz-select(center,vec3f(0.),emitter.w>.5);
      let d2=max(1.e-5,dot(to,to));
      let light=to*inverseSqrt(d2);
      let nl=dot(n,light);
      if(nl<.02){continue;}
      let along=dot(tangent,light)/nl;
      let side=select(-1.,1.,along>=0.);
      let extent=height/spacing*max(0.,abs(along)-max(0.,side*viewSlope));
      let start=.5+side*centroid-.5*width;
      let blocked=min(hole,clamp(start,0.,1.)-clamp(start-extent,0.,1.));
      shadow+=.3183099*surface*flux.rgb*vis[j]*nl*blocked/select(max(.08,d2),1.,emitter.w>.5);
   }
   let floor=backing*hole;
   best=vec4f(painted+max(floor*.27,floor-filletStrength*shadow),.98*trust);
 }
 return best;
}

@group(0) @binding(19) var currentLayer:texture_2d<f32>;
 @compute @workgroup_size(8,8)
 fn reliefResolve(@builtin(global_invocation_id) id:vec3u){
   let p=vec2i(id.xy);
   let size=vec2i(textureDimensions(currentLayer));
   if(any(p<vec2i(3))||any(p+3>=size)){return;}

 let mat=textureLoad(capPaint,p,0);
 let x=vec2i(1,0);
 let y=vec2i(0,1);
 let brightness=facetY(mat.rgb);
 let m=vec4f(facetY(textureLoad(capPaint,p-x,0).rgb),facetY(textureLoad(capPaint,p+x,0).rgb),
             facetY(textureLoad(capPaint,p-y,0).rgb),facetY(textureLoad(capPaint,p+y,0).rgb));

 if(mat.w>.09 || coverage.relight.w<1.5 || coverage.eye.w<.5){return;}
 let pairs=max(abs(m.xz-brightness),abs(m.yw-brightness));
 let same=all(pairs<vec2f(.0001));
 let tags=laminaTags(p);
 let low=facetMin(tags);
 let high=facetMax(tags);
 let mixed=low>=0. && high-low>.035;
 let near=vec4f(filletSample(p-x),filletSample(p+x),filletSample(p-y),filletSample(p+y));
 let ink=sqrt(max(.0,brightness));
 let hits=max(abs(near.xz-ink),abs(near.yw-ink));
 let check=select(pairs>=vec2f(.0001),vec2<bool>(true),(hits>vec2f(.035)) | vec2<bool>(mixed));
 if(same && !any(check)){return;}



 let d=depth4(p);
 let ring=1.0-vec4f(textureLoad(samples,p-x,0),textureLoad(samples,p+x,0),
                     textureLoad(samples,p-y,0),textureLoad(samples,p+y,0));
 let nearZ=facetMax(max(ring,d));
 let farZ=facetMin(min(ring,d));
 let edge=farZ>.000001 && nearZ-farZ<.025*nearZ &&
    (any(abs(ring.xz+ring.yw-2.*d.x)>vec2f(max(1.e-6,nearZ*.0004))) ||
     abs((d.x-d.y)+(d.w-d.z))>max(4.e-7,nearZ*.00018));

 let base=textureLoad(currentLayer,p,0).rgb;
 var value=base;
 let layer=filletStrip(p,size,d,tags,ink,check);
 if(layer.w>0. && true){
    value=mix(base,layer.rgb,layer.a);
 }else if(!same && edge){value=laminaFace(p,size,base);}
   if(any(value!=base)){
      textureStore(result,p,vec4f(sphereView(p,size,value),1.));
   }
 }
