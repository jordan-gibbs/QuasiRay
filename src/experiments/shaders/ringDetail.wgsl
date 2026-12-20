// Difference of two opposing rings. Neither average includes the center,
// so a lone bright sample cannot turn itself into a stronger highlight.
fn lightness(v:vec3f)->f32{
  return sqrt(0.004+max(0.0,dot(v,vec3f(0.2126,0.7152,0.0722))));
}
fn cubicWeights(x:f32)->vec4f {
  let x2=x*x;
  let k=.5*x*(1.-x);
  return vec4f(-k*(1.-x),1.-2.5*x2+1.5*x2*x,.5*x+2.*x2-1.5*x2*x,-k*x);
}
// Fetch current color at the exact display sample. Limit it to the four
// central samples so negative cubic weights cannot introduce ringing.
fn currentDetail(u:vec2f, base:vec3f, gate:f32)->vec3f{
  let xy=u-.5;
  let p=vec2i(floor(xy));
  let n=textureLoad(normals,p,0);
  let v=textureLoad(motion,p,0).xy*vec2f(textureDimensions(temporal))*.5;
  let amount=gate*smoothstep(.05,1.,dot(v,v));
  if(amount<.01 || any(p<vec2i(1)) || any(p+2>=vec2i(textureDimensions(color)))){return base;}
  let a=cubicWeights(fract(xy.x));
  let b=cubicWeights(fract(xy.y));
  var sum=vec3f(0);
  var hi=vec3f(0);
  var lo=vec3f(1e6);
  for(var y=0;y<4;y++){
    for(var x=0;x<4;x++){
      let t=p+vec2i(x,y)-1;
      let s=textureLoad(color,t,0).rgb;
      sum+=s*(a[x]*b[y]);
      if(x>0 && y>0 && x<3 && y<3){
        let m=textureLoad(normals,t,0);
        if(dot(n.xyz,m.xyz)<.97 || m.w!=n.w){return base;}
        hi=max(hi,s);
        lo=min(lo,s);
      }
    }
  }
  let fresh=clamp(sum,lo,hi);
  let deviation=abs(lightness(base)-lightness(fresh))/(.05+lightness(base));
  return mix(base,fresh,.55*amount*(1.-smoothstep(.13,.28,deviation)));
}

fn surfaceDetail(p:vec2i, original:vec3f)->vec3f{
  // The native grid has no reconstruction loss to compensate.
  let strength=clamp((1.0-coverage.rawFromDisplay.x)*5.0,0.0,1.0);
  if(strength<=0.001){return temporalSun(p,original);}
  let limit=vec2i(textureDimensions(temporal))-2;
  if(any(p<vec2i(2))||any(p>=limit)){return original;}
  let u=(vec2f(p)+0.5)*coverage.rawFromDisplay.xy+coverage.rawFromDisplay.zw;
  let q=vec2i(u);
  if(abs(textureLoad(materials,q,0).r)>0.05 || textureLoad(normals,q,0).w<0.0){return original;}
  let c=lightness(original);
  var lo=1e5;
  var hi=0.0;
  var farLo=1e5;
  var farHi=0.0;
  var delta=0.0;
  var total=0.0;
  var squares=0.0;
  for(var i=0;i<4;i++){
    let step=vec2i(i&1,1-(i&1))*select(-1,1,i>=2);
    let corner=vec2i((i&1)*2-1,(i&2)-1);
    let a=lightness(textureLoad(temporal,p+corner,0).rgb);
    let b=lightness(textureLoad(temporal,p+2*step,0).rgb);
    farLo=min(farLo,b);
    farHi=max(farHi,b);
    lo=min(lo,a);
    hi=max(hi,a);
    delta+=a-b;
    total+=a+b-2.0*c;
    squares+=(a-c)*(a-c)+(b-c)*(b-c);
  }
  let scale=1.0/(c+0.04);
  let low=min(min(lo,farLo),c);
  let high=max(max(hi,farHi),c);
  let contour=(high-low)*scale;
  let valid=smoothstep(0.012,0.055,min(hi-lo,farHi-farLo)*scale);
  // Sum (high-v)*(v-low) around the center. A two-level step or a single
  // isolated hot sample has no interior values and gets no gain.
  let inside=9.0*(high-c)*(c-low)+(high+low-2.0*c)*total-squares;
  let shape=smoothstep(0.08,0.60,inside/max(1e-6,(high-low)*(high-low)));
  let gain=valid*(1.0-smoothstep(0.24,0.50,contour))*clamp(0.10*delta*scale,-0.06,0.06);
  let y=max(0.0001,c*c-0.004);
  let bounded=clamp(y*gain,low*low-c*c,high*high-c*c);
  let result=original*(1.0+strength*shape*bounded/y);
  if(useCurrent){return currentDetail(u,result,valid*(1.-smoothstep(.27,.55,contour)));}
  return result;
}
