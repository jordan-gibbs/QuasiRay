// Native, opaque surfaces only. During a sun sweep or in the swept region
// of a moving object, estimate how much local color follows sun visibility.
// Trust current samples only when this explains the color variation. Clamp
// the interpolant to the central four colors to preserve actual contrast.
@group(0) @binding(12) var sunSamples:texture_2d<f32>;
fn temporalSun(p:vec2i,base:vec3f)->vec3f{
  if(!guideLayers || coverage.relight.z<1.5 || coverage.relight.w<.5 || coverage.rawFromDisplay.x<.999){return base;}
  let uv=(vec2f(p)+.5)*coverage.rawFromDisplay.xy+coverage.rawFromDisplay.zw-.5;
  let q=vec2i(floor(uv+.5));
  if(any(q<vec2i(2))||any(q+2>=vec2i(textureDimensions(color)))){return base;}
  if(coverage.relight.z<2.5 && (u32(max(0.,textureLoad(points,q,0).w-1.))&1u)==0u){return base;}
  let center=textureLoad(sunSamples,q,0);
  if((u32(center.a*.5)&1u)==0u || center.r<0.){return base;}
  let normal=textureLoad(normals,q,0);
  let gate=textureLoad(materials,q,0).r;
  if(abs(gate)>.05 || normal.w<0.){return base;}
  let xw=cubicWeights(fract(uv.x));
  let yw=cubicWeights(fract(uv.y));
  let anchor=vec2i(floor(uv))-1;
  var total=vec3f(0.);
  var mean=vec4f(0.);
  var prod=vec4f(0.);
  var sq=0.;
  var lo=vec3f(1e6);
  var hi=vec3f(0.);
  for(var y=0;y<4;y++){
    for(var x=0;x<4;x++){
      let at=anchor+vec2i(x,y);
      let c=textureLoad(color,at,0).rgb;
      total+=c*(xw[x]*yw[y]);
      let b=textureLoad(normals,at,0);
      if(b.w!=normal.w || dot(normal.xyz,b.xyz)<.98){return base;}
      if(x>0 && y>0 && x<3 && y<3){
        lo=min(lo,c);
        hi=max(hi,c);
      }
      let tap=textureLoad(sunSamples,at,0);
      if((u32(tap.a*.5)&1u)==0u || tap.r<0.){return base;}
      let v=vec4f(c,tap.r);
      mean+=v;
      prod+=v*tap.r;
      sq+=dot(c,c);
    }
  }
  const inv=1./16.;
  mean*=inv;
  let cov=prod*inv-mean*mean.a;
  let variance=max(sq*inv-dot(mean.rgb,mean.rgb),0.);
  let slope=max(cov.rgb,vec3f(0.));
  let fit=dot(slope,slope)/max(.000000001,variance*cov.a);
  let support=smoothstep(.000004,.00009,cov.a);
  let fresh=clamp(total,lo,hi);
  let gain=smoothstep(.90,.992,fit)*support;
  return mix(base,fresh,gain);
}
