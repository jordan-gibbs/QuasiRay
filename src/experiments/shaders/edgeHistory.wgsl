// Both textures are the existing ping-pong TAA pair. On the TSR path the
// current slot was only needed for mirror hits, consumed before this pass.
@group(0) @binding(10) var oldEdges:texture_2d<f32>;
@group(0) @binding(11) var nextEdges:texture_storage_2d<rgba16float,write>;
fn compressed(c:vec3f)->vec3f {
  return sqrt(max(c,vec3f(0.))+.0025);
}
fn steadyDetail(p:vec2i,size:vec2i,value:vec3f)->vec3f {
  if(coverage.relight.y<.5 || any(p<vec2i(2)) || any(p+2>=size)){return value;}
  let cur=compressed(value);
  if(guideLayers && coverage.relight.y>1.5){
    // Slow glides move thin lines by a fraction of a pixel. End reuse
    // before motion reaches a third of a display pixel. NDC is y-up.
    var persistence=.58;
    var offset=vec2f(0.);
    if(coverage.relight.y>2.5){
      let q=vec2i((vec2f(p)+.5)*coverage.rawFromDisplay.xy+coverage.rawFromDisplay.zw);
      let px=textureLoad(motion,q,0).xy*vec2f(size)*.5;
      let d2=dot(px,px);
      if(d2>=.1024){return value;}
      offset=px*vec2f(-1.,1.);
      persistence=.56*(1.-smoothstep(.0016,.1024,d2));
    }
    // Limit the contribution of old color if lighting is still resolving.
    let old=compressed(textureLoad(oldEdges,p,0).rgb);
    // Use the local slope along the dominant motion axis for a first-order
    // estimate at the previous position. Prevent overshoot on thin lines.
    var history=old;
    if(coverage.relight.y>2.5){
      let axis=select(vec2i(0,1),vec2i(1,0),abs(offset.x)>abs(offset.y));
      let slope=compressed(textureLoad(oldEdges,p+axis,0).rgb)-compressed(textureLoad(oldEdges,p-axis,0).rgb);
      let shift=.5*dot(vec2f(axis),offset)*slope;
      history=clamp(old+shift,min(old,cur),max(old,cur));
    }
    let relative=length(cur-history)/(.24+length(cur));
    let dilate=select(1.,1.5,coverage.relight.y>2.5);
    let w=persistence*(1.-smoothstep(.08*dilate,.38*dilate,relative));
    let settled=mix(cur,history,w);
    return max(vec3f(0.),settled*settled-.0025);
  }
  let k=vec3f(.2126,.7152,.0722);
  let y=dot(cur,k);
  let uv=(vec2f(p)+.5)*coverage.rawFromDisplay.xy+coverage.rawFromDisplay.zw;
  // The history is in unjittered display pixels. Restrict this correction
  // to stationary receivers. A moving light can still change every tap.
  let q=vec2i(uv);
  if(abs(textureLoad(materials,q,0).x)>.05 || textureLoad(normals,q,0).w<0.){return value;}
  var lo=y;
  var hi=y;
  var mean=vec3f(0.);
  var previous=vec3f(0.);
  for(var j=0;j<4;j++){
    let d=vec2i(j&1,1-(j&1))*select(-1,1,j>1);
    let t=compressed(textureLoad(temporal,p+d,0).rgb);
    mean+=t;
    let v=dot(k,t);
    lo=min(lo,v);
    hi=max(hi,v);
    previous+=compressed(textureLoad(oldEdges,p+d,0).rgb);
  }
  let support=smoothstep(.055,.39,(hi-lo)/(y+.12));
  let old=compressed(textureLoad(oldEdges,p,0).rgb);
  // Carry local contrast. The mean difference lets the low frequencies
  // follow the light as soon as the receiver changes illumination.
  let d=mean*.25-previous*.25;
  var weight=.70*support;
  var restore=clamp(old+.62*d,vec3f(0.),vec3f(255.));
  if(guideLayers && coverage.relight.w>0.){
    // A recursive contrast filter can amplify alternating bright and dark
    // pixels. Keep the light change monotone even over a long sweep.
    weight=mix(.48,.64,support);
    restore=clamp(old+.90*d,min(cur,old),max(cur,old));
  }
  let c=mix(cur,restore,weight);
  return max(vec3f(0.),c*c-.0025);
}
// Static, unjittered reconstruction only. Store the length of the
// current signed run in the fractional bits of the existing half float.
// Saturate at 32 so 1/16 remains exactly representable.
fn quietLighting(p:vec2i,prior:vec4f,sample:vec3f)->vec3f{
  let age=min(floor(prior.a)+1.,32.);
  let old=floor(fract(prior.a)*16.+.5);
  let k=vec3f(.2126,.7152,.0722);
  let a=dot(prior.rgb,k);
  let b=dot(sample,k);
  let polarity=select(0.,8.,a>b);
  let last=old-polarity;
  let same=select(0.,last,last>=1. && last<=7.);
  let run=select(0.,min(same+1.,7.),abs(a-b)>.005*(.025+a+b));
  let code=select(0.,polarity+run,run>0.);
  // Start from the spatially resolved frame. When a correction
  // persists, use a shorter time constant than for alternating noise.
  let trend=smoothstep(1.,5.,run);
  let rate=mix(1./(age+2.),min(.28,1.5/min(age,22.)),trend);
  let output=mix(prior.rgb,sample,rate);
  textureStore(nextEdges,p,vec4f(output,age+code/16.));
  return output;
}
var<private> useSurfaceHistory:bool=false;
fn stableOutput(p:vec2i,size:vec2i,base:vec3f)->vec3f {
  if(any(size!=vec2i(textureDimensions(oldEdges)))){return base;}

  if(coverage.relight.y==2. && coverage.relight.w>1.5 && all(size==vec2i(textureDimensions(color)))){
    let previous=textureLoad(oldEdges,p,0);
    if(previous.a>=1.){return quietLighting(p,previous,base);}
  }
  if(useSurfaceHistory && all(size==vec2i(textureDimensions(color)))){
    // No previous radiance on a changed camera, light, object or environment.
    // The spare alpha channel stores effective weight, never display opacity.
    var answer=base;
    var age=select(1.,2.,coverage.relight.w==1.);
    if(coverage.relight.y==2.){
      let old=textureLoad(oldEdges,p,0);
      if(old.a>0.){
        age=min(old.a+1.,select(24.,48.,coverage.relight.w==1.));
        var estimate=base; if(coverage.relight.w<1.5){estimate=mix(base,textureLoad(color,p,0).rgb,.5);}
        answer=mix(old.rgb,estimate,1./age);
      }
    }
    textureStore(nextEdges,p,vec4f(answer,age));
    return answer;
  }

  if(coverage.relight.y==2. && all(size==vec2i(textureDimensions(color)))){
    let old=textureLoad(oldEdges,p,0);
    let age=min(old.a+1.,14.);
    let current=mix(old.rgb,base,1./max(1.,age));
    textureStore(nextEdges,p,vec4f(current,age));
    return current;
  }
  let out=steadyDetail(p,size,base);
  textureStore(nextEdges,p,vec4f(out,1.));
  return out;
}
