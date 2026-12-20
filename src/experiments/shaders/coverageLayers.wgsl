// Bounded coordinates for mixing HDR edges. A single very bright glint
// must not set the color of the entire subpixel footprint.
fn layerEncode(radiance:vec3f)->vec3f{
  let c=max(radiance,vec3f(0.));
  return sqrt(c/(c+vec3f(1.)));
}
fn layerDecode(value:vec3f)->vec3f{
  let x=saturate(value);
  let y=x*x;
  return min(y/max(vec3f(.00001),1.-y),vec3f(65504.));
}

// Analytic strip area for the four-sample depth pattern. Fold cardinal
// counts by rotation and reflection into 120 codes for each possible
// partial center count (1..3). Each byte is a signed correction with a
// bias of 128. Generated from pixel geometry by tools/stripCoverage.mjs.
fn stripFraction(p:vec2i,mid:f32,fractionNear:f32)->f32{
  let dx=vec2i(1,0);
  let dy=vec2i(0,1);
  let lhs=vec2u(4.*vec2f(occupancy(depth4(p-dx),mid),occupancy(depth4(p-dy),mid)));
  let rhs=vec2u(4.*vec2f(occupancy(depth4(p+dx),mid),occupancy(depth4(p+dy),mid)));
  let big=max(lhs,rhs);
  let sides=min(lhs,rhs)+(big*(big+vec2u(1u)))/vec2u(2u);
  let largest=max(sides.x,sides.y);
  let part=min(sides.x,sides.y)+largest*(largest+1u)/2u;
  let index=part+120u*(u32(fractionNear*4.)-1u);
  const stripArea=array<u32,90>(
    0xb135cfffu,0x6dab8080u,0xece5537eu,0xff80d280u,0x80808080u,0x825f8080u,
    0x7f80de6eu,0xff80ffd7u,0x80ff8080u,0x80808080u,0x80808080u,0x80808080u,
    0x80808080u,0x80808080u,0xd95a7f24u,0x80ff7080u,0x80807480u,0x80808080u,
    0x80808080u,0x80808080u,0x80808080u,0x80808080u,0x80808080u,0x80808080u,
    0x80808080u,0x80808080u,0x80808080u,0x80808080u,0x80808080u,0x80808080u,
    0x502c1d00u,0x48378080u,0x344b3b80u,0xaa803380u,0x80938083u,0x807a6880u,
    0x787e2854u,0x888082adu,0x807f8080u,0xdf80dce6u,0x80d58080u,0x8080ff80u,
    0x80808080u,0x80808080u,0x2309807du,0xda7f567du,0xb0957580u,0x8080e980u,
    0x808080beu,0xffff80eeu,0x8080ff80u,0x808080ffu,0x808080ffu,0x80808080u,
    0x80808080u,0x80808080u,0x80808080u,0x80808080u,0x80808080u,0x80808080u,
    0x56501d80u,0x573580a0u,0x7b06a080u,0x2b80d880u,0x80ba8097u,0x80178080u,
    0xa3808072u,0xa0804a20u,0x80038080u,0x34804047u,0x801e8080u,0x80908380u,
    0x7c80807du,0x80808080u,0x80778080u,0x25006780u,0x4d80887au,0x80807f80u,
    0x80808073u,0x9b8e8084u,0x8080a380u,0x808080a1u,0xcc8080a4u,0x80d580d9u,
    0x8080d780u,0x8080db80u,0x80808080u,0x80808080u,0x80808080u,0x80808080u
  );
  let packedCode=(stripArea[index>>2u]>>((index&3u)*8u))&255u;
  return fractionNear+f32(i32(packedCode)-128)/1024.;
}

// Reconstruct each covered layer before combining it with the other
// sample footprints. A rail in front of a chair in front of a wall needs
// three colors. A single front/back split cannot represent that case.
// All distances are from the unjittered depth pass, in device depth units.
fn coverageLayers(p:vec2i,size:vec2i,z:vec4f,base:vec3f,amount:f32)->vec3f{
  let map=coverage.rawFromDisplay;
  let u=(vec2f(p)+.5)*map.xy+map.zw-.5;
  let center=vec2i(floor(u+.5));
  if(any(center<vec2i(2)) || any(center+2>=vec2i(textureDimensions(color)))){return base;}
  let tolerance=max(vec4f(2.e-6),z*.018);
  let guided=guideLayers && coverage.relight.w>0.;
  var guideSums=vec4f(0.);
  var first=vec4f(0.);
  var paired=vec4f(0.);
  var totalWeight=0.;
  var r=vec4f(0.);
  var g=vec4f(0.);
  var b=vec4f(0.);
  var w=vec4f(0.);
  let classify=classifyLayers && coverage.relight.z>0.;
  var travel=0.;
  var instanceTravel=0.;
  var closestTap=0.;
  for(var j=-1;j<=1;j++){
    for(var i=-1;i<=1;i++){
      let q=center+vec2i(i,j);
      let motionKey=textureLoad(normals,q,0).w;
      if(abs(textureLoad(materials,q,0).x)>.05 || motionKey<0.){return base;}
      let v=textureLoad(motion,q,0).xy*vec2f(size)*.5;
      travel=max(travel,dot(v,v));
      let dist=vec2f(q)-u;
      let zTap=projectedZ(q);
      if(classify){
        closestTap=max(closestTap,zTap);
        if(motionKey>.5){instanceTravel=max(instanceTravel,dot(v,v));}
      }
      let d=abs(zTap-z)/tolerance;
      let sample=textureLoad(color,q,0);
      var a=sample.rgb;
      // A bright glint can belong to one angular sample only. Limit its
      // leverage over the other samples of this surface.
      let exposure=1.+.65*dot(a,vec3f(.2126,.7152,.0722));
      var h=exp2(-dot(dist,dist)*1.2)/exposure;
      if(guided){
        a=layerEncode(a);
        h=exp2(-dot(dist,dist)*.85);
        let weighted=vec4f(a,sample.a)*h;
        first+=weighted;
        paired+=weighted*sample.a;
        totalWeight+=h;
      }
      let k=h*max(vec4f(0.),1.-d*d);
      if(guided){guideSums+=sample.a*k;}
      r+=a.r*k;
      g+=a.g*k;
      b+=a.b*k;
      w+=k;
    }
  }
  // Unsupported subpixel samples can borrow stable temporal coverage,
  // never the full contribution of an unrelated layer.
  let confidence=smoothstep(vec4f(.001),vec4f(.052),w);
  let weights=confidence*.25/max(w,vec4f(.001));
  let total=dot(confidence,vec4f(.25));
  let baseColor=select(base,layerEncode(base),guided);
  let source=vec3f(dot(weights,r),dot(weights,g),dot(weights,b))+(1.-total)*baseColor;
  let speed=smoothstep(.001,.65,travel);
  let activeWeight=select(.075,.28,coverage.relight.x>0.);
  if(classify){
    // Distinguish the visible surface from a newly exposed background.
    // Compare only present geometry. The unjittered samples agree on the
    // back layer when a nearby foreground does not cover this pixel.
    let near=max(max(z.x,z.y),max(z.z,z.w));
    let far=min(min(z.x,z.y),min(z.z,z.w));
    let inv=1./max(2.e-6,near);
    let split=smoothstep(.014,.035,(near-far)*inv);
    let reveal=(1.-split)*smoothstep(.014,.035,(closestTap-near)*inv);
    // The temporal resolve already handles camera translation. Trust
    // fresh color more on newly exposed surfaces and movable silhouettes.
    let camera=mix(.125,.25,split);
    let rigid=smoothstep(.04,1.,instanceTravel);
    let fresh=mix(mix(camera,.56,reveal),mix(.64,.82,reveal),rigid);
    let blend=mix(activeWeight,fresh,smoothstep(.001,.44,travel));
    if(guided){
      // Estimate the local slope between color and the coverage signal.
      // DLAA integrates alpha with the same weight as RGB. Compare that
      // value to the four current depth samples to estimate its error.
      // Regularize weak correlations and correct only toward fresh color.
      let previousGuide=textureLoad(temporal,p,0).a;
      let sampledGuide=dot(weights,guideSums)+(1.-total)*previousGuide;
      let cov=(paired-first*(first.a/totalWeight))/totalWeight;
      let step=clamp((sampledGuide-previousGuide)/(max(0.,cov.w)+.001),-35.,35.);
      let delta=clamp(step*cov.xyz,vec3f(-.35),vec3f(.35));
      let corrected=clamp(baseColor+delta,min(source,baseColor),max(source,baseColor));
      let maskNear=select(vec4f(0.),vec4f(1.),z>vec4f(.5*(near+far)));
      let binError=min(abs(z-near),abs(z-far));
      let twoLayers=split>.99 && total>.985 && all(binError<=.75*tolerance);
      // Preserve the measured silhouette against sky when camera motion stops.
      let pairedEdge=twoLayers && far<=2.e-6;
      // Elsewhere, fit color to coverage using the accumulated samples at rest.
      if(total>.975 && travel<.01 && !pairedEdge){
        var mean=vec4f(baseColor,previousGuide)*4.;
        var prod=mean*previousGuide;
        var lo=baseColor;
        var hi=baseColor;
        for(var j=-1;j<=1;j++){
          for(var i=-1;i<=1;i++){
            if(i==0 && j==0){continue;}
            let tap=textureLoad(temporal,p+vec2i(i,j),0);
            let c=layerEncode(tap.rgb);
            let channel=vec4f(c,tap.a)*f32((2-abs(i))*(2-abs(j)));
            mean+=channel;
            prod+=channel*tap.a;
            lo=min(lo,c);
            hi=max(hi,c);
          }
        }
        mean*=.0625;
        let local=prod*.0625-mean*mean.w;
        let trust=smoothstep(.00018,.0025,local.w);
        let direction=local.xyz/(max(local.w,0.)+.00028);
        let shift=clamp(direction*(sampledGuide-previousGuide),vec3f(-.35),vec3f(.35));
        let lifted=clamp(baseColor+shift,min(source,baseColor),max(source,baseColor));
        let lineColor=clamp(mean.rgb+direction*(sampledGuide-mean.w),min(lo,source),max(hi,source));
        let stabilized=mix(lifted,clamp(lineColor,lifted-.084,lifted+.084),.38);
        let filtered=mix(stabilized,source,.76*blend);
        return layerDecode(mix(baseColor,mix(mix(corrected,source,blend),filtered,trust*(1.-smoothstep(.0002,.01,travel))),amount));
      }
      // Hardware depth samples define the layers, independently of the
      // jittered shading grid. Reject third depths and unsupported colors.
      if(twoLayers){
        let fractionNear=.25*dot(maskNear,vec4f(1.));
        let maskFar=1.-maskNear;
        let a=maskNear/max(dot(maskNear,w),.001);
        let b0=maskFar/max(dot(maskFar,w),.001);
        let front=vec4f(dot(a,r),dot(a,g),dot(a,b),dot(a,guideSums));
        let back=vec4f(dot(b0,r),dot(b0,g),dot(b0,b),dot(b0,guideSums));
        let refined=stripFraction(p,.5*(near+far),fractionNear);
        let freshPair=mix(back.xyz,front.xyz,refined);
        // Read back the layer fraction integrated by the temporal
        // upscaler from its alpha. Only a reliable material/depth contrast
        // can transport this estimate to a color. Keep texture residuals
        // by applying the fraction change instead of replacing all RGB.
        let da=front.w-back.w;
        let known=smoothstep(.013,.069,abs(da));
        let prior=clamp((previousGuide-back.w)*da/max(da*da,.00006),0.,1.);
        let pairDelta=(refined-prior)*(front.xyz-back.xyz);
        let prediction=clamp(baseColor+pairDelta,min(freshPair,baseColor),max(freshPair,baseColor));
        let estimate=mix(corrected,prediction,known);
        return layerDecode(mix(baseColor,mix(estimate,freshPair,blend),amount));
      }
      return layerDecode(mix(baseColor,mix(corrected,source,blend),amount));
    }
    return mix(base,source,amount*blend);
  }
  return mix(base,source,amount*mix(activeWeight,.94,speed));
}
