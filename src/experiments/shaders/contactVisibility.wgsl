override larchTwo:bool=false;
// Estimate visibility conditional on the projected part of a spherical
// lamp above the local horizon. Return a ray vector and its multiplier.
// The area integral remains in the light pass. Other receivers retain
// their existing disk rays, including the learned number of samples.
fn projectedLamp(l:vec3f, radius:f32, n:vec3f, v:vec3f) -> vec4f {
  let elevation=dot(n,l);
  let d2=dot(l,l);
  if(abs(elevation)>=radius || radius*radius>=d2*.9998 || radius<1.e-6){
    return vec4f(l+v*radius,1.);
  }
  let inv=inverseSqrt(d2);
  let d=l*inv;
  let c=elevation*inv;
  let r=radius*inv;
  let s=sqrt(max(1.e-8,1.-c*c));
  let co=sqrt(max(0.,1.-r*r));
  // e and b span the receiver's tangent plane, with e toward the lamp.
  let e=(d-c*n)/s;
  let b=cross(n,e);
  let v0=dot(v,b);
  let along=clamp(dot(v,n)/(s*sqrt(max(1.e-6,1.-v0*v0))),-1.,1.);
  // For a lamp centered below the horizon, only part of the transverse
  // range has a chord above the horizon.
  let span=select(1.,sqrt(max(0.,1.-(c/r)*(c/r)))/s,c<0.);
  let z=v0*span;
  let y=z*r;
  let chord=sqrt(max(0.,1.-z*z))*r;
  let h=sqrt(max(0.,1.-y*y));
  // Along a chord the projected solid angle measure is uniform. Project
  // both endpoints onto e, clipping the back endpoint to the horizon.
  // Work in h-x coordinates to retain small radii in float32.
  let nx=max(vec2f(0.),c*co+s*vec2f(-chord,chord));
  let x=s*co+c*vec2f(chord,-chord);
  let gap=nx*nx/max(vec2f(1.e-8),h+x);
  let loss=mix(gap.x,gap.y,.5+.5*along);
  let w=sqrt(max(0.,loss*(2.*h-loss)));
  let ray=e*(h-loss)+n*w+b*y;
  let mu=dot(ray,d);
  let far=sqrt(d2)*(mu-sqrt(max(0.,mu*mu+r*r-1.)));
  // The existing visibility buffer includes the above-horizon fraction
  // of the tangent disk. Preserve this convention for filtering and GGX.
  let u=clamp(elevation/(radius*s),-1.,1.);
  let area=(acos(-u)+u*sqrt(max(0.,1.-u*u)))*.31830988618;
  return vec4f(ray*far,area);
}

fn quillRisk(inputs:array<f32,20>)->vec2f{
let h0=max(vec4f(0.),vec4f(-3.016643524e-1,-1.770247966e-1,-2.303523719e-1,-3.510848284e-1)+inputs[1]*vec4f(1.476098448e-1,4.455386102e-1,-4.957470298e-2,-2.289664447e-1)+inputs[8]*vec4f(-9.700838476e-2,3.735352457e-1,-1.606365480e-2,1.511090994e-1)+inputs[9]*vec4f(1.875280589e-1,3.290406168e-1,-2.430863529e-1,-8.965595812e-2)+inputs[10]*vec4f(-1.659708172e-1,3.235196471e-1,-6.857409328e-2,-1.872610152e-1)+inputs[11]*vec4f(-8.177047968e-2,-1.960248828e+0,1.587864161e-1,-2.244291455e-1)+inputs[12]*vec4f(-1.464598179e-1,-3.235007763e+0,-2.249787301e-1,-1.160886288e-1)+inputs[13]*vec4f(1.493543833e-1,5.707028508e-2,2.293203622e-1,-1.270294785e-1)+inputs[14]*vec4f(-1.090590507e-1,3.128539622e-1,-2.232136726e-1,4.130992293e-2)+inputs[15]*vec4f(-2.742404640e-1,-1.380172670e-1,1.124602333e-1,1.571149193e-2)+inputs[16]*vec4f(-4.841813073e-2,2.375626713e-1,-2.119524032e-1,5.327908695e-2));
let h4=max(vec4f(0.),vec4f(5.689756870e-1,3.903934062e-1,8.903115392e-1,1.026806355e+0)+inputs[1]*vec4f(7.131336331e-1,5.677768588e-1,-2.664383650e-1,-9.421747327e-1)+inputs[8]*vec4f(1.565651000e-1,5.420945957e-2,2.739548385e-1,-5.341394618e-2)+inputs[9]*vec4f(3.918809891e-1,8.755878806e-1,-2.805806696e-1,-4.385836795e-2)+inputs[10]*vec4f(-1.343601108e+0,4.455148429e-2,2.303962559e-1,-1.858477145e-1)+inputs[11]*vec4f(-7.018378377e-1,-6.610168219e-1,-6.934691072e-1,-9.298586249e-1)+inputs[12]*vec4f(-1.313848853e+0,-2.594375610e+0,8.158929944e-1,-3.244473696e+0)+inputs[13]*vec4f(-3.891537786e-1,-5.239295587e-2,-1.373336315e-1,-4.525703937e-2)+inputs[14]*vec4f(-1.048634291e+0,1.909413934e-1,1.868089437e-1,-7.025075704e-2)+inputs[15]*vec4f(9.384323657e-2,6.481621265e-1,-3.448024690e-1,-1.299586594e-1)+inputs[16]*vec4f(-2.298196107e-1,6.955106258e-1,-1.838190407e-1,-5.198344588e-1));
return vec2f(3.527690768e-1+dot(h0,vec4f(3.284021839e-2,-1.571240306e+0,2.705934346e-1,3.131447732e-2))+dot(h4,vec4f(-7.580223083e-1,-8.982950449e-1,7.249356508e-1,-3.271896839e+0)),-2.381071448e-1+dot(h0,vec4f(1.763700694e-1,-1.294006348e+0,3.150443733e-1,1.689762771e-1))+dot(h4,vec4f(-9.745008349e-1,-9.674051404e-1,9.930769913e-3,-2.436489582e+0)));
}


fn dartDecision(inputs:array<f32,20>)->vec2f {
  let h0=max(vec4f(0.),vec4f(-1.112551540e-1,-2.918397188e-1,-1.857477874e-1,4.876737297e-1)+inputs[0]*vec4f(1.155368805e+0,5.307932571e-2,-9.764572605e-3,-4.446611702e-1)+inputs[1]*vec4f(-2.128546953e+0,-2.196916640e-1,-2.123291045e-1,-3.450527787e-1)+inputs[2]*vec4f(-1.980368197e-1,-1.674843729e-1,5.856911466e-2,2.594834864e-1)+inputs[3]*vec4f(2.841710299e-2,-1.849883497e-1,-2.684737444e-1,2.692677379e-1)+inputs[4]*vec4f(-2.504517436e-1,-1.603152007e-1,-3.619344831e-1,-1.811136305e-1)+inputs[5]*vec4f(1.163923182e-2,1.154765114e-1,-1.293131560e-1,7.039334625e-2)+inputs[6]*vec4f(6.363494396e-1,-7.118705660e-2,-5.079696700e-2,6.586820483e-1)+inputs[7]*vec4f(-1.381572336e-1,3.673115000e-2,-1.354039609e-1,-2.336742729e-1)+inputs[8]*vec4f(-2.017918974e-1,-7.653927058e-2,-3.399352431e-1,8.733244240e-2)+inputs[9]*vec4f(-5.807710290e-1,5.698328093e-2,-2.635967731e-1,2.767545283e-1)+inputs[10]*vec4f(1.011689544e+0,-1.805616170e-1,-1.749340445e-1,-2.473447472e-1)+inputs[11]*vec4f(-3.474357128e-1,-2.027776986e-1,3.660558537e-2,7.537450194e-1)+inputs[12]*vec4f(2.951069735e-2,-5.182025023e-3,-2.277343161e-2,-3.300609887e-1)+inputs[13]*vec4f(-1.698180474e-2,-1.759158075e-2,-3.327381909e-1,6.055520102e-2)+inputs[14]*vec4f(-2.052955925e-1,-1.333252937e-1,-2.583389282e-1,4.711101651e-1)+inputs[15]*vec4f(9.954780936e-1,-2.217987739e-2,-3.010340035e-1,-4.171809256e-1)+inputs[16]*vec4f(8.693963289e-1,1.427776963e-1,-8.882646449e-3,-5.233524442e-1)+inputs[17]*vec4f(-4.311169982e-1,-2.106165588e-1,2.559425309e-2,-1.206987649e-1)+inputs[18]*vec4f(3.685159981e-1,3.913139552e-2,-1.557112187e-1,3.152213097e+0)+inputs[19]*vec4f(-1.275086403e+0,-2.210172862e-1,-3.194829822e-1,-3.133080602e-1));
let h4=max(vec4f(0.),vec4f(-1.292986274e-1,-2.399392724e-1,-2.644668706e-2,-7.850844413e-2)+inputs[0]*vec4f(1.277555805e-2,-7.482215762e-2,-2.886866331e-1,-8.456166089e-2)+inputs[1]*vec4f(5.056640133e-2,-1.159281731e-1,-2.064043730e-1,-8.596053720e-2)+inputs[2]*vec4f(-2.245614827e-1,-1.822612286e-1,-8.561190218e-2,-1.028533578e-1)+inputs[3]*vec4f(1.838558912e-2,-2.165666968e-1,-2.407549620e-1,2.074426264e-1)+inputs[4]*vec4f(-1.631213576e-1,9.812626243e-2,8.043385297e-2,1.472842414e-2)+inputs[5]*vec4f(6.710188836e-2,-1.062347144e-1,-2.951765060e-1,-1.837018579e-1)+inputs[6]*vec4f(-3.959568962e-2,-1.990093440e-1,-1.182844043e-1,-1.606152952e-1)+inputs[7]*vec4f(-2.332438380e-1,-1.768436283e-2,-2.473644167e-1,-4.026638716e-2)+inputs[8]*vec4f(-1.942792386e-1,-8.903549612e-2,-9.747196734e-2,-8.685275167e-2)+inputs[9]*vec4f(-2.548313141e-1,-1.399415545e-2,-5.603600666e-2,-3.796250001e-2)+inputs[10]*vec4f(-7.712910324e-2,4.509482533e-2,-1.138440445e-1,-1.545479521e-2)+inputs[11]*vec4f(-1.651025414e-1,-2.129469216e-1,-3.240962625e-1,2.408439480e-2)+inputs[12]*vec4f(-1.364068836e-1,7.404065877e-2,-7.203701884e-3,-1.317156255e-1)+inputs[13]*vec4f(-2.995691895e-1,-3.115430772e-1,-2.972010672e-1,7.371415943e-2)+inputs[14]*vec4f(-2.288852930e-1,-5.793659762e-2,-1.320351511e-1,-3.516879678e-2)+inputs[15]*vec4f(-6.133175269e-2,-6.810276682e-5,-1.343216151e-1,1.767510176e-1)+inputs[16]*vec4f(-8.257284760e-2,-3.021371663e-1,-2.958345115e-1,-1.472863257e-1)+inputs[17]*vec4f(-2.198901027e-1,-9.232189506e-3,-3.088108003e-1,-1.250350028e-1)+inputs[18]*vec4f(-1.736166328e-1,-2.119240612e-1,-2.807264030e-1,-2.188509405e-1)+inputs[19]*vec4f(-1.702933386e-2,-4.852656275e-2,-3.180982769e-1,-1.763497740e-1));
let h8=max(vec4f(0.),vec4f(-2.010144442e-1,3.856616318e-1,-8.757667989e-2,-1.249911115e-1)+inputs[0]*vec4f(-4.258747399e-2,-4.815968573e-1,1.410430372e-1,-2.104568928e-1)+inputs[1]*vec4f(-1.312045753e-1,-7.636452317e-1,-3.569481969e-1,-1.631271280e-2)+inputs[2]*vec4f(-1.890112311e-1,-2.234222554e-2,4.832198322e-1,1.102103665e-1)+inputs[3]*vec4f(-2.024232298e-1,3.667413890e-1,3.838549852e-1,1.025290862e-1)+inputs[4]*vec4f(-1.301700920e-1,-2.460753620e-1,-2.322528511e-1,-1.515495628e-1)+inputs[5]*vec4f(-2.045960575e-1,1.553977132e-1,-1.088993810e-2,-1.063293740e-1)+inputs[6]*vec4f(-1.005028710e-1,8.671327829e-1,7.686856389e-1,-1.046068072e-1)+inputs[7]*vec4f(-1.185203567e-1,3.947263956e-1,4.698157609e-1,-2.623230517e-1)+inputs[8]*vec4f(-1.616934389e-1,-3.527805954e-2,5.824206471e-1,-3.187574148e-1)+inputs[9]*vec4f(-2.304139137e-1,6.653720737e-1,4.813179970e-1,-9.802561998e-2)+inputs[10]*vec4f(-1.046809778e-1,6.618568301e-2,-1.208873913e-1,-2.227642238e-1)+inputs[11]*vec4f(-1.682924330e-1,8.024387956e-1,1.260742843e-1,-1.324392259e-1)+inputs[12]*vec4f(-1.873244718e-2,2.428458445e-2,1.109896675e-1,9.253937751e-2)+inputs[13]*vec4f(-2.325550318e-1,2.213805020e-1,-1.869873703e-1,-2.332569957e-1)+inputs[14]*vec4f(1.347558647e-1,1.887352467e-1,1.747184098e-1,7.994357497e-3)+inputs[15]*vec4f(1.075389087e-1,-6.180917025e-1,2.665211260e-2,-9.174584597e-2)+inputs[16]*vec4f(-2.824449539e-1,-3.152056634e-1,-1.835471988e-1,-3.521148860e-2)+inputs[17]*vec4f(3.104276955e-3,6.289922595e-1,-7.098456472e-2,-1.017956361e-1)+inputs[18]*vec4f(2.185595408e-2,3.938203573e+0,2.208070278e+0,-2.094952017e-1)+inputs[19]*vec4f(1.470474154e-1,8.161906153e-2,2.274658829e-1,-2.392248213e-1));
return vec2f(-2.527549505e+0+dot(h0,vec4f(1.140502691e+0,3.956395015e-2,-8.506905288e-3,7.680220604e-1))+dot(h4,vec4f(-5.113373697e-2,-1.593824327e-1,2.629376017e-2,-1.432738453e-1))+dot(h8,vec4f(-9.433402866e-2,7.434504032e-1,3.321373463e-2,-1.553116292e-1)),-1.193147674e-1+dot(h0,vec4f(2.078622878e-1,1.694884747e-1,3.951501250e-1,5.070365071e-1))+dot(h4,vec4f(3.428527713e-2,-2.099173330e-2,-1.082200482e-1,9.447561204e-2))+dot(h8,vec4f(-8.634425700e-2,-6.003567576e-1,7.966529131e-1,-6.854744256e-2)));
}
fn dartGuide(c:vec2i,limit:f32)->u32{
  if(params.counts.x!=2u || params.counts.w!=3u ||
     params.lights[0].posType.w!=1. || params.lights[1].posType.w!=0. ||
     params.lights[1].colorInt.w<=0. || any(c+vec2i(3)>=vec2i(params.dims.zw))){return 0u;}
  let p=textureLoad(worldPosTex,c,0);
  if(p.w<.5){return 0u;}
  let normal=textureLoad(geomNormTex,c,0).xyz;
  let stage=textureLoad(previousDirect,c/3,0).xy;
  let sun=params.lights[0];
  let lamp=params.lights[1];
  let peak=vec2f(max(sun.colorInt.x,max(sun.colorInt.y,sun.colorInt.z)),max(lamp.colorInt.x,max(lamp.colorInt.y,lamp.colorInt.z)));
  let invSun=inverseSqrt(max(.00001,dot(sun.posType.xyz,sun.posType.xyz)));
  let span=lamp.posType.xyz-p.xyz;
  let radius=min(vec2f(1.),vec2f(sun.colorInt.w*invSun,lamp.colorInt.w*inverseSqrt(max(.00001,dot(span,span))))*10.);
  var av=vec2f(0.);var lo=vec2f(1.);var hi=vec2f(0.);
  var slope=vec2f(0.);var partial=vec2f(0.);
  var dots=vec2f(0.);var low=vec2f(1.);var high=vec2f(0.);
  var power=vec2f(0.);var hot=vec2f(0.);
  var bend=0.;var sharp=0.;
  var reach=vec2f(0.);var longest=vec2f(0.);
  var cosine=vec2f(0.);var entropy=vec2f(0.);var change=vec2f(0.);
  for(var j=-1;j<=1;j++){
    for(var i=-1;i<=1;i++){
      let q=c+3*vec2i(i,j);
      let f=textureLoad(previousDirect,q/3,0).xy;
      let n=textureLoad(geomNormTex,q,0).xyz;
      let pt=textureLoad(worldPosTex,q,0).xyz;
      let v=lamp.posType.xyz-pt;
      let inv=vec2f(invSun,inverseSqrt(max(.00001,dot(v,v))));
      let nd=clamp(vec2f(dot(n,sun.posType.xyz),dot(n,v))*inv,vec2f(0.),vec2f(1.));
      let strength=log(1.+nd*peak*min(vec2f(12.5),inv*inv));
      let curve=1.-clamp(dot(n,normal),0.,1.);
      let delta=abs(f-stage);
      let extent=min(vec2f(1.),length(pt-p.xyz)*inv);
      av+=f;lo=min(lo,f);hi=max(hi,f);
      partial+=f*(1.-f);slope+=delta;
      dots+=nd;high=max(high,nd);low=min(low,nd);
      hot=max(hot,strength);power+=strength;
      bend+=curve;sharp=max(sharp,curve);
      reach+=extent;longest=max(longest,extent);
      cosine+=f*nd;entropy+=sqrt(max(vec2f(0.),f*(1.-f)))*strength;change+=strength*delta;
    }
  }
  var selected=0u;var expected=.02;
  for(var k=0u;k<2u;k++){
    let data=array<f32,20>(1.-f32(k),radius[k],av[k]/9.,hi[k]-lo[k],lo[k],hi[k],
           4.*partial[k]/9.,slope[k]/9.,dots[k]/9.,high[k],low[k],hot[k],power[k]/9.,
           bend/9.,sharp,reach[k]/9.,longest[k],cosine[k]/9.,entropy[k]/9.,change[k]/9.);
    if(k==1u){
       let risk=quillRisk(data);
       tilePreference=select(select(1u,2u,risk.x<-1.966112856e+0),0u,risk.y>=-7.985076962e-1);
    }
    if(params.visit.hi.w!=0.){continue;}
    let prediction=dartDecision(data);
    if(prediction.x<limit && prediction.y>expected){
      selected=1u<<k;
      expected=prediction.y;
    }
  }
  return selected;
}

var<private> tilePreference:u32;
fn chooseRays(c:vec2i)->bool{
  let hi=vec2i(params.dims.zw)-1;
  let s=vec2i(i32(params.counts.w));
  let wp=textureLoad(worldPosTex,c,0).xyz;
  let n=textureLoad(geomNormTex,c,0).xyz;
  let emitter=params.lights[min(1u,params.counts.x-1u)];
  let dir=emitter.posType.xyz-wp;
  let d2=max(.0001,dot(dir,dir));
  let inv=inverseSqrt(d2);
  let inc=clamp(dot(dir,n)*inv,0.,1.);
  let energy=max(emitter.colorInt.x,max(emitter.colorInt.y,emitter.colorInt.z));
  let flux=energy/max(.08,d2);
  let mid=textureLoad(previousDirect,c/s,0).xy;
  var lo=mid.y;
  var high=mid.y;
  var mean=vec2f(0.);
  var slope=0.;
  var partial=mid.y*(1.-mid.y);
  var normalRange=0.;
  var normalMin=1.;
  var reach=0.;
  var nearest=1.e8;
  for(var j=0;j<4;j++){
    let q=clamp(c+vec2i((j&1),1-(j&1))*select(-3,3,j>=2),vec2i(0),hi);
    let v=textureLoad(previousDirect,q/s,0).xy;
    let offset=textureLoad(worldPosTex,q,0).xyz-wp;
    let bend=1.-clamp(dot(n,textureLoad(geomNormTex,q,0).xyz),0.,1.);
    normalMin=min(normalMin,bend);
    normalRange+=bend;
    reach=max(reach,dot(offset,offset));
    nearest=min(nearest,dot(offset,offset));
    lo=min(lo,v.y);
    high=max(high,v.y);
    mean+=v;
    slope+=abs(v.y-mid.y);
    partial+=v.y*(1.-v.y);
  }
  let q0=vec4f(.2*(mean.y+mid.y),high-lo,.8*partial,abs(mid.y-.25*mean.y));
  let q1=vec4f(.25*slope,.25*normalRange,min(1.,sqrt(reach)*inv),inc);
  let q2=vec4f(min(.4,emitter.colorInt.w*inv),log(1.+inc*flux),.2*(mean.x+mid.x),min(8.,flux));
  let q3=vec4f(min(.5,sqrt(nearest)*inv),normalMin,0.,0.);
  return q2.y*(q0.y+q0.z)<0.265416533;
}
// A coarse trace cell can miss an entire thin receiver. Test a fixed
// Latin hypercube over the emitter at the native hit. Only the visible
// fraction is needed here, weighted by projected solid angle. Preserve
// the coarse answer (-1) where there are no front-facing samples.
fn thinAreaVisibility(index:u32,point:vec3f,n:vec3f,gn:vec3f,o:vec3f)->f32 {
  let emitter=params.lights[index];
  let plane=params.rects[index];
  let offsets=array<vec2f,8>(
    vec2f(.0625,.1875),vec2f(.1875,.6875),vec2f(.3125,.9375),vec2f(.4375,.4375),
    vec2f(.5625,.5625),vec2f(.6875,.0625),vec2f(.8125,.3125),vec2f(.9375,.8125));
  var open=0.;
  var allWeights=0.;
  for(var k=0u;k<8u;k++){
    let l=rectPosition(emitter,plane,offsets[k])-point;
    let scale=inverseSqrt(max(dot(l,l),1.e-7));
    let d=l*scale;
    let weight=dot(n,d)*rectCosine(plane,d)*scale*scale;
    if(weight>0.){
      allWeights+=weight;
      let raise=max(dot(n-gn,d),0.);
      let base=o+n*min(.003,.005*raise);
      let lo=.0003+min(raise*.004,.003);
      open+=weight*shadowProbe(base,d,lo,max(lo+.0001,1./scale-.001));
    }
  }
  return select(-1.,saturate(open/max(allWeights,1.e-10)),allWeights>1.e-10);
}
// Evaluate shadow visibility at the actual full-resolution receiver where
// a trace-grid reconstruction could move a shadow across a concave join.
// Only the local plane tests use screen coordinates. The blocker test uses
// the scene TLAS including occluders outside the view.
fn contactWeight(c:vec2i,p:vec3f,gn:vec3f,span:f32,eye:vec3f,thin:ptr<function,bool>) -> f32 {
  let limit=vec2i(params.dims.zw)-1;
  var confidence=0.0;
  var behind=0u; var outside=0u;
  for(var i=0;i<4;i++){
    let step=vec2i(select(1,0,(i&1)==1),i&1)*select(3,-3,i<2);
    let tap=textureLoad(worldPosTex,clamp(c+step,vec2i(0),limit),0);
    let delta=(tap.xyz-p)/span;
    if(qr_prismWeave && (tap.w<.5 || dot(delta,eye)< -12.)){behind|=1u<<u32(i);}
    if(tap.w<.5 || abs(dot(delta,gn))>.36 || dot(delta,delta)>144.){outside|=1u<<u32(i);}
    let close=1.0-smoothstep(100.0,400.0,dot(delta,delta));
    let rising=smoothstep(0.16,0.85,dot(delta,gn));
    confidence=max(confidence,select(0.0,close*rising,tap.w>0.5));
  }
  // Taps are ordered -x, -y, +x, +y. Require background on both
  // sides of at least one axis, at least 12 receiver spans behind.
  *thin=(behind&(behind>>2u))!=0u;
  return select(confidence,1.,(outside&(outside>>2u))!=0u);
}

fn nativeShadow(li:u32,p:vec3f,n:vec3f,gn:vec3f,o:vec3f,c:vec2i) -> f32 {
  let light=params.lights[select(li,0u,larchTwo)];
  // The compositor retains the original solution for grouped lights,
  // broad area-light receivers, transmissive paths and unsupported samples.
  if(light.posType.w< -0.5 || all(light.colorInt.xyz<=vec3f(0.0))){return -1.0;}
  let l=select(light.posType.xyz-p,light.posType.xyz,light.posType.w>=0.5);
  let point=!larchTwo && li==1u && (params.transBounds.w>.5 || (params.transBounds.w<.5 && (params.counts2.z&0x2000u)!=0u && params.tuning.w>.5)) && params.counts.x==2u && params.counts.w==3u &&
    params.lights[0].posType.w==1. && light.posType.w==0. && light.colorInt.w>0.;
  let clipped=qr_arcPath && (point || (params.counts.x==1u && params.counts.w==3u && (params.counts2.z&0x2000u)!=0u && params.tuning.w>.5 && params.lights[0].posType.w==0. && params.lights[0].colorInt.w>0.));
  if(dot(l,n)<=select(0.,-light.colorInt.w,clipped)){return -1.;}
  // Estimate the visible disk in a single traversal. Leave grazing rays,
  // aperture clipping and strongly perturbed normals to the sample path.

  if(!larchTwo){
  if(qr_arcPath && point){return -4.;}
  if(qr_arcPath && (point || (params.counts.x==1u && params.counts.w==3u && (params.counts2.z&0x2000u)!=0u && params.tuning.w>.5 && params.lights[0].posType.w==0. && params.lights[0].colorInt.w>0.))){
    let dense=array<vec2f,40>(vec2f(0.202867329,-0.0257687252),vec2f(-0.343926191,0.224478319),vec2f(0.230728045,-0.724524021),vec2f(0.522787988,0.569129825),vec2f(-0.856756747,-0.0454923995),vec2f(0.733342409,-0.189054638),vec2f(-0.143450543,0.781275034),vec2f(-0.340670764,-0.547581196),vec2f(0.282287329,0.247360796),vec2f(-0.0626726672,-0.274376929),vec2f(0.819224536,-0.0267086923),vec2f(-0.417961985,0.518090665),vec2f(-0.506357849,-0.671034098),vec2f(0.123016387,0.829946220),vec2f(-0.664789081,0.00976996589),vec2f(0.384195119,-0.644393384),vec2f(-0.130160734,0.357443392),vec2f(0.0983034372,-0.299138993),vec2f(0.301558346,0.768608093),vec2f(-0.553232193,-0.220007971),vec2f(0.710966468,-0.420430839),vec2f(-0.754922271,0.401790977),vec2f(-0.199676529,-0.831002712),vec2f(0.568095148,0.224442035),vec2f(-0.252986550,-0.0402076915),vec2f(0.404266417,-0.0327646919),vec2f(-0.588500321,0.578491867),vec2f(-0.113498040,-0.640946567),vec2f(0.697375655,0.475360036),vec2f(-0.750679910,-0.317243576),vec2f(0.581174791,-0.602998734),vec2f(0.0251154806,0.566335917),vec2f(-0.0574922562,0.0192538984),vec2f(0.294901639,0.551016748),vec2f(-0.583980680,-0.495011926),vec2f(0.482668966,-0.360942423),vec2f(-0.307305098,0.737589061),vec2f(0.0578415431,-0.783234656),vec2f(0.796457946,0.181258917),vec2f(-0.701311469,0.182079121));
    let sparse=array<vec2f,15>(vec2f(0.614637792,0.226103976),vec2f(-0.478826165,0.397889316),vec2f(-0.112082295,-0.594136119),vec2f(0.000262532209,0.559236169),vec2f(-0.574191868,-0.371062279),vec2f(0.594997525,-0.292648345),vec2f(-0.662220001,0.178790838),vec2f(0.167793140,-0.596534431),vec2f(0.456057161,0.438282847),vec2f(-0.355789691,-0.558218181),vec2f(0.587625146,-0.0404286496),vec2f(-0.311536878,0.625822783),vec2f(0.423188925,-0.552641690),vec2f(0.220870510,0.653563440),vec2f(-0.564354777,-0.0763970539));
    let small=array<vec2f,30>(vec2f(0.727895379,0.125471696),vec2f(-0.643364251,0.425379455),vec2f(-0.115230076,-0.0665712729),vec2f(0.160638973,0.711043954),vec2f(-0.514778912,-0.600296497),vec2f(0.366488695,-0.583451092),vec2f(0.0170284063,0.119067103),vec2f(-0.777084112,0.0108674159),vec2f(0.528131545,-0.483008593),vec2f(-0.225142449,0.727187693),vec2f(-0.260633945,-0.684907615),vec2f(0.679220676,0.351125270),vec2f(-0.408343464,0.160533920),vec2f(0.0364354327,-0.557669461),vec2f(0.388465136,0.294762194),vec2f(-0.713516653,-0.397395968),vec2f(0.722505808,-0.334352583),vec2f(-0.0808415115,0.823261738),vec2f(-0.389406055,-0.372034162),vec2f(0.419821739,-0.135297567),vec2f(-0.108675636,0.454536706),vec2f(0.249642447,-0.793765783),vec2f(0.593134284,0.575554311),vec2f(-0.732490480,0.240975350),vec2f(0.106376320,-0.145639971),vec2f(0.312517613,0.619931340),vec2f(-0.648579299,-0.177370191),vec2f(0.777803183,-0.0952544138),vec2f(-0.446577489,0.573955238),vec2f(-0.0513784476,-0.797646880));

let phase=u32(c.x+2*c.y)%5u;

    let low=true;
    let fast=(params.transBounds.w<.5 && (params.counts2.z&0x2000u)!=0u && params.tuning.w>.5);
    let taps=select(select(8u,3u,low),select(6u,3u,low),fast);
    let plane=buildTBN(l*inverseSqrt(max(1.e-8,dot(l,l))));
    var visibility=0.;
    for(var j=0u;j<taps;j++){
      let idx=phase*taps+j;
      var z=dense[idx];

      if(taps==3u){z=sparse[min(idx,14u)];}
      if(taps==6u){z=small[min(idx,29u)];}

      let aimed=projectedLamp(l,light.colorInt.w,n,plane[0]*z.x+plane[1]*z.y);
      let v=aimed.xyz;
      let dist=sqrt(max(1.e-4,dot(v,v)));
      let dir=v/dist;
      let ndl=dot(n,dir);
      if(ndl>.001){
        let lift=max(0.,ndl-dot(gn,dir));
        let lo=.0003+min(.003,lift*.004);
        visibility+=aimed.w*shadowProbe(o+n*min(.003,.005*lift),dir,lo,max(lo+.0001,dist-.001));
      }
    }
    return visibility/f32(taps);
  }
  }
  if(qr_arcPath && params.counts.x==3u && light.posType.w==0. && light.colorInt.w>0.){
    // Gaussian quadrature on squared radius (uniform in area). Opposed
    // pairs cancel first-order lighting slopes. The central pixel plus
    // its four axial neighbors cover each orientation exactly once.
    let phase=f32((c.x+2*c.y)%5);
    let offset=.1*phase+.0625;
    let r=.2113248654;
    var a=traceSingleLightShadowSample(li,p,n,gn,o,vec2f(r,offset),false);
    a+=traceSingleLightShadowSample(li,p,n,gn,o,vec2f(r,offset+.5),false);
    a+=traceSingleLightShadowSample(li,p,n,gn,o,vec2f(1.-r,offset+.25),false);
    a+=traceSingleLightShadowSample(li,p,n,gn,o,vec2f(1.-r,offset+.75),false);
    return a*.25;
  }
  if(qr_arcPath && light.colorInt.w>0.0){
    let solar=larchTwo || light.posType.w>=0.5;
    let len=max(length(l),1e-5);
    let d=l/len;
    let r=light.colorInt.w/select(len,1.0,solar);
    let diff=dot(n-gn,d);
    // On flat opaque faces, avoid sliding the shadow with the eye. Keep
    // a float-precision floor for distant meshes and the smooth terminator
    // safeguard for curved or normal-mapped surfaces.
    let mag=max(abs(p.x),max(abs(p.y),abs(p.z)));
    let base=select(o,p+gn*max(0.0002,mag*0.000001),
      dot(n,gn)>0.999 && dot(gn,d)>r+0.02);
    let start=base+n*clamp(diff*0.005,0.0,0.003);
    if(len>0.002 && r<0.30 && dot(n,d)>r+0.002 && abs(diff)<0.02 && !(solar && isInsideApertureRoom(start))){
      var stride=vec3f(0.);
      if(qr_prismWeave && li==0u && solar){stride=receiverSpan(c,p,n,gn,d);}
      let steps=select(1,4,dot(stride,stride)>0.);
      var v=0.;
      for(var h=0;h<steps;h++){
        let shift=(f32(h)+.5)/f32(steps)-.5;
        let ray=diskVisibility(start+stride*shift,d,r,0.0003+max(diff,0.0)*0.004,select(len-0.001,140.0,solar),solar,li==0u);
        // Even one uncertain or transmitting path must go through the
        // existing fallback. Never treat a missing sample as a dark one.
        if(ray<0.){v= -1.;break;}
        v+=ray/f32(steps);
      }
      if(v>=0.0){return v;}
    }
  }
  // Across a sun transition, adjacent native receivers use complementary
  // pairs. The surface-checked footprint only combines compatible hits.
  if(qr_streaming && !qr_fluxTrial && light.posType.w>=0.5 && light.colorInt.w>0.0){
    let phase=0.0625+0.25*f32((c.x+c.y)&1);
    let a=traceSingleLightShadowSample(li,p,n,gn,o,vec2f(0.5,phase),false);
    let b=traceSingleLightShadowSample(li,p,n,gn,o,vec2f(0.5,phase+0.5),false);
    return (a+b)*0.5;
  }
  // Fixed, symmetric coverage near contact. No rotation over time.
  if(qr_pace8 && light.posType.w>=0.5 && light.colorInt.w>0.0){
    var sum=0.0;
    for (var k=0u;k<8u;k++){
      let u=vec2f((f32(k&3u)+0.5)*0.25,(f32((k*3u)&7u)+0.25)*0.125);
      sum+=traceSingleLightShadowSample(li,p,n,gn,o,u,false);
    }
    return sum*0.125;
  }
  // Reserve -3 only inside this dispatch for a moving, finite-width
  // primary sun. The eight-phase static history always uses inline taps.
  if(qr_sharedRays && li==0u && light.posType.w>=.5 && light.colorInt.w>0. &&
     params.visit.hi.w==0. && length(light.posType.xyz)>1e-5){
    return -3.;
  }
  // The directional filter integrates over a wider screen footprint.
  // Inset the disk samples slightly to keep the same penumbra width.
  let radius2=select(0.5,0.448,qr_velocityPath && light.posType.w>=0.5);
  let a=traceSingleLightShadowSample(li,p,n,gn,o,vec2f(radius2,0.0625),false);
  if(light.colorInt.w<=0.0){return a;}
  // A fully lit point-light guide still needs a real contact check.
  if(qr_receiverRate && light.posType.w<0.5 && a==1.0 && contactEstimate(c)[li]>0.998){return a;}
  let b=traceSingleLightShadowSample(li,p,n,gn,o,vec2f(radius2,0.5625),false);
  let d=traceSingleLightShadowSample(li,p,n,gn,o,vec2f(radius2,0.3125),false);
  let e=traceSingleLightShadowSample(li,p,n,gn,o,vec2f(radius2,0.8125),false);
  return 0.25*(a+b+d+e);
}

// A missing sun sample must have four usable cardinal receivers.
// Match resolveSun's identity and plane criteria, with margin to spare.
// Any hard edge, bevel or silhouette keeps its individual rays.
fn interiorReceiver(c:vec2i,p:vec3f,span:f32)->bool{
  if(any(c<=vec2i(0))||any(c+1>=vec2i(params.dims.zw))){return false;}
  let n=textureLoad(geomNormTex,c,0);
  for(var i=0;i<4;i++){
    let d=vec2i(i&1,1-(i&1))*select(-1,1,i>1);
    let o=textureLoad(worldPosTex,c+d,0);
    let r=textureLoad(geomNormTex,c+d,0);
    if(o.w<=.5 || n.w!=r.w || dot(r.xyz,n.xyz)<.995 ||
       abs(dot(o.xyz-p,n.xyz))>.14*span){return false;}
  }
  return true;
}
// Each 8x8 workgroup can enqueue at most one receiver per lane.
// Adjacent lanes trace its four taps. Padded lanes must join both
// barriers so edge groups can also use the entire workgroup.
struct ContactRay { n:vec3f, gn:vec3f, origin:vec3f }
var<workgroup> raysNeeded:atomic<u32>;
var<workgroup> sunRays:array<ContactRay,64>;
struct LampTask { n:vec3f, id:u32, origin:vec3f }
var<workgroup> lampJobs:array<LampTask,64>;
var<workgroup> lampSize:atomic<u32>;
fn lampTest(q:LampTask,j:u32,taps:u32)->f32{
  let c=vec2i(i32(q.id&65535u),i32(q.id>>16u));
  let light=params.lights[1];
  let n=q.n;let gn=textureLoad(geomNormTex,c,0).xyz;let o=q.origin;
  let l=light.posType.xyz-textureLoad(worldPosTex,c,0).xyz;
  let phase=u32(c.x+2*c.y)%5u;
  let plane=buildTBN(l*inverseSqrt(max(1.e-8,dot(l,l))));
    var visibility=0.;
    {

      let base=select(select(0u,5u,taps==3u),20u,taps==6u);
      let off=(base+phase*taps+j)*2u;
      let z=bitcast<vec2f>(vec2u(larchTile[off],larchTile[off+1u]));
      let aimed=projectedLamp(l,light.colorInt.w,n,plane[0]*z.x+plane[1]*z.y);
      let v=aimed.xyz;
      let dist=sqrt(max(1.e-4,dot(v,v)));
      let dir=v/dist;
      let ndl=dot(n,dir);
      if(ndl>.001){
        let lift=max(0.,ndl-dot(gn,dir));
        let lo=.0003+min(.003,lift*.004);
        visibility+=aimed.w*shadowProbe(o+n*min(.003,.005*lift),dir,lo,max(lo+.0001,dist-.001));
      }
    }
  return visibility;
}
var<workgroup> sunAnswers:array<f32,512>;
@compute @workgroup_size(8,8,1)
fn mainContact(@builtin(global_invocation_id) physical:vec3u,@builtin(local_invocation_index) lane:u32){
  traversalLane = lane;
  // Sweep columns of uncached tiles. Keep each 8x8 group together, including
  // its padding, before assigning the two checkerboard phases below.
  // A stationary sun history has different costs. Keep its row order.
  var gid=physical;
  if(qr_prismWeave && params.visit.hi.w==0.){
    let shape=(params.dims.zw+7u)/8u;
    let tile=physical.xy/8u;
    let i=tile.y*shape.x+tile.x;
    let logical=vec2u(i/shape.y,i%shape.y);
    gid=vec3u(logical*8u+physical.xy%8u,0u);
  }

  let budget=larchTile[100u+gid.y/8u*((params.dims.z+7u)/8u)+gid.x/8u];
  let omitLight=budget&7u;

    let iris=(budget&32u)!=0u;
    let preferSamples=(budget>>3u)&3u;
  var lampTicket=64u;var deferred=64u;
  let inside=all(gid.xy<params.dims.zw);
  var c=vec2i(min(params.dims.zw-1u,gid.xy));
  // Keep each complete tile local. Each half of the workgroup covers
  // one checkerboard phase, so adjacent lanes follow similar ray paths.
  // Partial tiles keep their original coordinates and padded lanes still
  // participate in both barriers. No subgroup width is assumed.
  if(qr_prismWeave){
    let corner=(gid.xy/8u)*8u;
    if(all(corner+8u<=params.dims.zw)){
      let y=(lane/4u)%8u;
      let x=2u*(lane%4u)+((lane>>5u)^(y&1u));
      c=vec2i(corner+vec2u(x,y));
    }
  }else if(qr_halfDisk && all((params.dims.zw & vec2u(1u))==vec2u(0u))){
    let halfWidth=i32(params.dims.z)/2;
    let parity=select(0,1,c.x>=halfWidth);
    c.x=2*(c.x-parity*halfWidth)+(parity^(c.y&1));
  }
  let p=textureLoad(worldPosTex,c,0);
  var result=vec4f(-1.0,-1.0,-1.0,0.0);
  if(inside && p.w>0.5 && params.counts.x>0u && (params.counts2.z&1u)==0u){
    let view=params.cameraPos.xyz-p.xyz;
    let dist=max(length(view),1e-5);
    let gn=textureLoad(geomNormTex,c,0).xyz;
    var thin=false;
    let weight=contactWeight(c,p.xyz,gn,dist/f32(params.dims.w),view/dist,&thin);
    // Native corrections require a dedicated channel. Leave the
    // aggregated tail of a many-light set to the original estimator.
    let count=select(min(params.counts.x,2u),3u,params.counts.x==3u);
    var rectBits=0u;
    if(thin && qr_prismWeave){
      for(var i=0u;i<count;i++){
        let light=params.lights[i];
        if(light.posType.w< -0.5 && any(light.colorInt.xyz>vec3f(0.))){rectBits|=1u<<i;}
      }
    }
    var horizon=0u;
    if(qr_arcPath && params.counts.w==3u && (params.counts.x==1u || (params.counts.x==2u && params.lights[0].posType.w==1.))){
       let channel=params.counts.x-1u;
       let light=params.lights[channel];
       if(light.posType.w==0. && light.colorInt.w>0.){
          let angle=dot(normalize(textureLoad(worldNormTex,c,0).xyz),light.posType.xyz-p.xyz);
          if(abs(angle)<light.colorInt.w){horizon=1u<<channel;}
       }
    }


    var reef=0u;
    if(qr_prismWeave && params.lights[0].posType.w>=.5 && params.counts.w>1u){
       let n=textureLoad(worldNormTex,c,0);
       let L=normalize(params.lights[0].posType.xyz);
       let H=view/dist+L;
       let proj=dot(n.xyz,H);
       let sharp=n.w<.46 && proj>0. && proj*proj>.969*dot(H,H) && dot(L,n.xyz)>0.;
       if(sharp || (weight==1. && dot(L,n.xyz)>.002)){reef=1u;}
    }
    let sun=nativeSunMask(c,p,iris)|rectBits|horizon|reef;
    if((weight>0.0 || sun!=0u) && abs(textureLoad(matExtraTex,c,0).r)<=0.05){
      let wn=textureLoad(worldNormTex,c,0).xyz;
      let normal=wn*inverseSqrt(max(1e-8,dot(wn,wn)));
      let divergence=1.0-max(0.0,dot(normal,gn));
      let bias=clamp(dist*0.0005,0.00015,0.002)+divergence*clamp(dist*0.0012,0.0003,0.004);
      let origin=p.xyz+gn*bias+(view/dist)*clamp(dist*0.00045,0.0001,0.0018);
      // When the entire reconstructed signal is already black in this
      // channel, contact correction has no leak left to remove. Sun
      // transitions always retain their full receiver test.
      var v=vec3f(1.0);
      if(qr_fluxTrial){v=contactEstimate(c);}

      if(larchTwo){
        let check=vec2<bool>(weight==1.) | (vec2<bool>(weight>0.) &
             (v.xy>vec2f(.002)) & (vec2<bool>(!qr_transportFast) | (v.xy<vec2f(.998))));
        let odd=qr_halfDisk && weight==0. && ((c.x+c.y)&1)!=0;
        if(check.x || (sun&1u)!=0u){
          if(reef==0u && odd && qr_receiverPair && params.lights[0].colorInt.w>0. &&
             interiorReceiver(c,p.xyz,dist/f32(params.dims.w))){
             result.x=-2.;
          }else if((omitLight&1u)==0u || reef!=0u){
             result.x=contactQuery(0u,p.xyz,normal,gn,origin,c);
          }
        }
        if(check.y || (sun&2u)!=0u){
          let lamp=params.lights[1];
          if(odd){result.y=-2.;}
          else if((omitLight&(~horizon)&2u)==0u && any(lamp.colorInt.xyz>vec3f(0.)) &&
              dot(lamp.posType.xyz-p.xyz,normal)> -lamp.colorInt.w){
             result.y=-4.;
          }
        }
      }else{
      for(var i=0u;i<count;i++){
        if((rectBits&(1u<<i))!=0u){
          result[i]=thinAreaVisibility(i,p.xyz,normal,gn,origin);
          continue;
        }
        let contact=weight==1. || (weight>0.0 && v[i]>0.002 && (!qr_transportFast || v[i]<0.998));
        if(contact || (sun&(1u<<i))!=0u){
          if((i!=0u || reef==0u) && qr_halfDisk && weight==0.0 && ((c.x+c.y)&1)!=0 &&
             (params.lights[i].posType.w<0.5 ||
              (qr_receiverPair && params.lights[i].colorInt.w>0. &&
               interiorReceiver(c,p.xyz,dist/f32(params.dims.w))))){
            // Reserve -2 for holes in wide light coverage. Any invalid
            // surface (-1) still uses the existing low-resolution result.
            result[i]=-2.0;
            continue;
          }
          if((omitLight&(~horizon)&(~reef)&(1u<<i))!=0u){continue;}
        result[i]=contactQuery(i,p.xyz,normal,gn,origin,c);
        }
      }

      }
      if(result.y== -4.){
        lampTicket=atomicAdd(&lampSize,1u);
        lampJobs[lampTicket]=LampTask(normal,u32(c.x)|(u32(c.y)<<16u),origin);
      }
      if(qr_sharedRays && result.x== -3.){
        deferred=atomicAdd(&raysNeeded,1u);
        sunRays[deferred]=ContactRay(normal,gn,origin);
      }
      if(count==1u){result.y=result.x;result.z=result.x;}
      // Two units per bit leave [0,1] for the contact weight.
      result.a=select(select(weight,1.0,sun!=0u),weight+2.0*f32(sun),qr_footprint);
    }
  }
  if(qr_sharedRays){
    workgroupBarrier();
    let end=atomicLoad(&raysNeeded)*4u;
    let sun=params.lights[0];
    let lenL=length(sun.posType.xyz);
    if(end>0u && lenL>1e-5){
      let axis=sun.posType.xyz/lenL;
      let radius=select(.5,.448,qr_velocityPath && sun.posType.w>=.5);
      // Keep literal angles and the same normalization order as the
      // inline pass. Tiny angular differences can flip silhouette hits.
      let rays=array<vec3f,4>(
        normalize(sampleShadowVector(axis,sun.colorInt.w,vec2f(radius,.0625))),
        normalize(sampleShadowVector(axis,sun.colorInt.w,vec2f(radius,.5625))),
        normalize(sampleShadowVector(axis,sun.colorInt.w,vec2f(radius,.3125))),
        normalize(sampleShadowVector(axis,sun.colorInt.w,vec2f(radius,.8125)))
      );
      for(var j=lane;j<end;j+=64u){
        let q=sunRays[j>>2u];
        sunAnswers[j]=directionalProbe(sun,q.n,q.gn,q.origin,rays[j&3u],.001,false);
      }
    }
    workgroupBarrier();
    if(deferred!=64u){
      let k=deferred*4u;
      result.x=(sunAnswers[k]+sunAnswers[k+1u]+sunAnswers[k+2u]+sunAnswers[k+3u])*.25;
      if(params.counts.x==1u){result.y=result.x;result.z=result.x;}
    }
  }
  if(qr_arcPath && params.counts.x==2u && params.lights[0].posType.w==1. &&
     params.lights[1].posType.w==0. && params.lights[1].colorInt.w>0.){
      workgroupBarrier();
      let size=atomicLoad(&lampSize);
      let fast=(params.transBounds.w<.5 && (params.counts2.z&0x2000u)!=0u && params.tuning.w>.5);
      let taps=select(select(6u,3u,preferSamples!=0u),1u,preferSamples==2u);
      for(var j=lane;j<size*taps;j+=64u){
         let ray=j/max(size,1u);
         let slot=j-size*ray;
         let job=lampJobs[slot];
         let phase=((job.id&65535u)+2u*(job.id>>16u))%5u;
         let three=array<u32,5>(66u,17u,17u,136u,136u);
         let six=array<u32,5>(45396u,47748u,21771u,174280u,137026u);
         let order=select(select(0u,three[phase],taps==3u),six[phase],taps==6u);
         let index=(order>>(3u*ray))&7u;
         sunAnswers[slot*taps+index]=lampTest(job,index,taps);
      }
      workgroupBarrier();
      if(lampTicket<64u){
         var visible=0.;
         for(var j=0u;j<taps;j++){visible+=sunAnswers[lampTicket*taps+j];}
         result.y=visible/f32(taps);
      }
   }
   if(inside){textureStore(rawDirectOut,c,result);}
}

@group(0) @binding(34) var<storage,read_write> larchTile:array<u32>;
@compute @workgroup_size(8,8)
fn larchGuide(@builtin(global_invocation_id) id:vec3u){
  let size=(params.dims.zw+7u)/8u;
  if(any(id.xy>=size)){return;}
  var skip=0u;
  if((params.counts.x==1u && params.counts.w==3u && (params.counts2.z&0x2000u)!=0u && params.tuning.w>.5 && params.lights[0].posType.w==0. && params.lights[0].colorInt.w>0.) || ((params.transBounds.w>.5 || (params.transBounds.w<.5 && (params.counts2.z&0x2000u)!=0u && params.tuning.w>.5)) && params.counts.x==2u &&
     params.lights[0].posType.w==1. && params.lights[1].posType.w==0. && params.counts.w==3u)){

    let center=min(id.xy*8u+4u,params.dims.zw-1u);
    tilePreference=1u;

    skip=dartGuide(vec2i(center),-1.514127733e+0);
    if(params.counts.x==2u && params.lights[1].colorInt.w>0.){
       let pos=textureLoad(worldPosTex,vec2i(center),0);
       let N=textureLoad(geomNormTex,vec2i(center),0).xyz;
       let V=normalize(params.cameraPos.xyz-pos.xyz);
       let L=normalize(params.lights[1].posType.xyz-pos.xyz);
       let H=V+L;
       let project=dot(N,H);
       if(pos.w>.5 && project>0. && project*project>.967*dot(H,H)){
           skip=(skip&(~2u))|32u;
           tilePreference=tilePreference;
       }
    }
  }
  larchTile[100u+id.y*size.x+id.x]=skip|(tilePreference<<3u);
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
