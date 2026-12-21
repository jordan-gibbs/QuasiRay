fn resolvePixel(p:vec2i,original:vec3f,size:vec2i)->vec3f {
  var a=fraction(p);
  // Fully covered interior surfaces keep every bit of the original shading.
  if(integrate){
    let x=vec2i(1,0);
    let y=vec2i(0,1);
    if(any(p<vec2i(2))||any(p>=size-2)){return original;}
    let l=fraction(p-x);
    let r=fraction(p+x);
    let t=fraction(p-y);
    let b=fraction(p+y);
    let lo=min(min(l,r),min(t,b));
    let hi=max(max(l,r),max(t,b));
    if(min(lo,a)>=1.0 || max(hi,a)<=0.0){return original;}
    // Use the direction with less coverage variation, only when a
    // near-axis-aligned feature has a clearly defined tangent.
    let dx=abs(a-l)+abs(a-r);
    let dy=abs(a-t)+abs(a-b);
    let axis=select(y,x,dx<dy);
    let along=select(t+b,l+r,dx<dy);
    let contrast=abs(dx-dy);
    let weight=smoothstep(0.12,0.65,contrast);
    let outside=fraction(p+axis*2)+fraction(p-axis*2);
    a=mix(a,(4.0*a+2.0*along+outside)*0.1,weight);
    if(a<=0.0 && textureLoad(points,p,0).w<0.5){return textureLoad(color,p,0).rgb;}
    if(a>=1.0 && textureLoad(points,p,0).w>0.5){return textureLoad(color,p,0).rgb;}
  }else if(a>=1.0 || a<=0.0){return original;}
  var fg=vec4f(0.0);
  var bg=vec4f(0.0);
  for(var j=-1;j<=1;j++){
    for(var i=-1;i<=1;i++){
      let q=clamp(p+vec2i(i,j),vec2i(0),size-1);
      let c=textureLoad(color,q,0).rgb;
      let weight=1.0/(0.35+f32(i*i+j*j));
      let s=vec4f(c,1.0)*weight;
      if(textureLoad(points,q,0).w<0.5){bg+=s;}else{fg+=s;}
    }
  }
  // A thin feature may pass between EVERY shading sample locally. Search
  // only along its covered footprint, stopping when the line disappears.
  if(fg.w<1e-6 && bg.w>0.0){
    for(var d=0;d<4;d++){
      let axis=vec2i(d&1,1-(d&1))*select(-1,1,d<2);
      let perp=vec2i(axis.y,axis.x);
      var line=p+axis;
      for(var s=2;s<=select(16,40,integrate);s++){
        let center=line+axis;
        if(any(center<vec2i(1))||any(center>=size-1)){break;}
        let left=fraction(center-perp);
        let right=fraction(center+perp);
        let mid=fraction(center);
        let peak=max(max(left,right),mid);
        if(peak<=0.0||peak>=1.0){break;}
        line=center+perp*select(select(-1,1,right>left),0,mid>=peak);
        if(textureLoad(points,line,0).w>0.5){
          fg+=vec4f(textureLoad(color,line,0).rgb,1.0)/f32(s*s);
          break;
        }
      }
    }
  }
  if(fg.w<=0.0 || bg.w<=0.0){return original;}
  let f=fg.rgb/fg.w;
  let b=bg.rgb/bg.w;
  // Only use shades of the two visible layers. Coverage is evaluated in
  // the present, unjittered frame and never enters the color history.
  return mix(b,f,a);
}
