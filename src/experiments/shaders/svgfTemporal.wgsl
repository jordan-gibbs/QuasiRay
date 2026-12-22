
 var<private> transportConfidence: f32;
 var<private> patchMoments:vec4f;
 var<private> patchGradient:vec4f;

// Pass 4. Reproject each history onto matching geometry. A light cut may
// preserve the visibility of unchanged emitters independently of radiance.
// A negative hit distance identifies a mirror and zero identifies transmission.

struct TemporalParams {
  dims:         vec4<u32>,   // 0..15:    x = traceW, y = traceH, z = fullW, w = fullH
  cfg:          vec4<u32>,   // x = scaleDiv, y = reset bit | shadow mask << 1 | linked << 4 | sky guide << 11, z = light mode, w = frame
  tuning:       vec4<f32>,   // 32..47:   x = minAlphaDiff, y = minAlphaSpec, z = planeSigma, w = maxHistory
  curViewProj:  mat4x4<f32>, // 48..111:  unjittered current VP
  prevViewProj: mat4x4<f32>, // 112..175: unjittered previous VP
  cameraPos:    vec4<f32>,   // 176..191: xyz = camPos, w = numLights
  reflections:  vec4<f32>,   // 192..207: camera motion, recent motion, filter glossy reflections, recent orbit weight
  world:        vec4<f32>,   // 208..223: cell size or zero, GI gain, multi-bounce, hash mask
  slotRange:    array<vec4u,4>, // low 16 bits = first mobile receiver, high = count
  boxes:        array<vec4f,32>, // cuts use bounds pairs, motion uses center/slot and displacement/inverse radius
};

// Alias the transport uniform up to the last instance. No additional
// per-frame matrix upload. The instance array begins at byte 336.
struct TemporalInstances {
  header: array<vec4u,20>,
  tlasCfg: vec4u,
  objects: array<TlasInstance,16>,
}
@group(0) @binding(24) var<uniform> rigid: TemporalInstances;

@group(0) @binding(0) var<uniform> params: TemporalParams;
@group(0) @binding(1) var worldPosTex: texture_2d<f32>;     // rgba32float exact FP32!
@group(0) @binding(2) var worldNormTex: texture_2d<f32>;
@group(0) @binding(3) var rawDirectTex: texture_2d<f32>;
@group(0) @binding(4) var rawIndirectTex: texture_2d<f32>;
@group(0) @binding(5) var rawSpecTex: texture_2d<f32>;      // rgb = demod spec, a = hitDist
@group(0) @binding(6) var prevWorldPosTex: texture_2d<f32>; // rgba32float exact FP32!
@group(0) @binding(7) var prevGeomNormTex: texture_2d<f32>; // V20 precomputed prev geomNorm!
@group(0) @binding(8) var histDirectTex: texture_2d<f32>;
@group(0) @binding(9) var histIndirectTex: texture_2d<f32>;
@group(0) @binding(10) var histSpecTex: texture_2d<f32>;
@group(0) @binding(11) var histMomentsTex: texture_2d<f32>; // r=E[L_ind], g=E[L_ind^2], b=histLen, a=ao
@group(0) @binding(12) var outDirectTex: texture_storage_2d<rgba16float, write>;   // rgb=direct, a=dirVar
@group(0) @binding(13) var outIndirectTex: texture_storage_2d<rgba16float, write>; // rgb=indirect, a=indVar
@group(0) @binding(14) var outSpecTex: texture_storage_2d<rgba16float, write>;     // rgb=demod spec, a=hitDist
@group(0) @binding(15) var outMomentsTex: texture_storage_2d<rgba16float, write>;  // r=E[L], g=E[L^2], b=histLen, a=ao
@group(0) @binding(16) var geomNormTex: texture_2d<f32>;     // V20 precomputed in Pass 0!
@group(0) @binding(17) var prevPosPredTex: texture_2d<f32>;  // V20 exact per-object rigid-body predicted prev worldPos!

@group(0) @binding(18) var<storage,read> receivers: array<Gaussian>;
@group(0) @binding(19) var<storage,read> hashMeta: array<vec2u>;
@group(0) @binding(20) var<storage,read> indices: array<u32>;
struct Footprint {
  position: vec4f,
  surface: vec4f,
  light: vec4f,
  center: vec4f,
};
@group(0) @binding(21) var<storage,read> footprints: array<Footprint>;
@group(0) @binding(22) var<storage,read> priorField: array<Gaussian>;

// Indirect shadowing close to a translating blocker travels with the
// blocker even though the receiving floor has no motion vector. Estimate
// this second motion on the receiver's tangent plane. It applies only to
// diffuse lighting. Direct visibility still follows the current rays.
fn contactHistory(p:vec3f, n:vec3f, key:f32, wpw:f32, count:u32, plane:f32, reach:f32)->vec4f {
  var confidence=0.;
  var conflict=0.;
  var shift=vec3f(0.);
  for(var k=1u; k<=count; k++){
    let center=params.boxes[2u*k];
    let drift=params.boxes[2u*k+1u];
    // The surface of the moving object uses its ordinary rigid reprojection.
    if(center.w==fract(wpw)*32.){return vec4f(0.);}
    let box=rigid.objects[u32(center.w)];
    let extent=.5*(box.aabbMaxActive.xyz-box.aabbMinRoot.xyz);
    let outside=max(abs(p-center.xyz)-extent,vec3f(0.))*drift.w;
    let gap2=dot(outside,outside);
    if(gap2>=.325){continue;}
    let height=dot(drift.xyz,n);
    let tangent=drift.xyz-height*n;
    let travel=length(tangent)*drift.w;
    // Lifts change the contact rather than sliding it along the surface.
    let weight=(1.-smoothstep(.08,.57,sqrt(gap2))) *
        (1.-smoothstep(.01,.12,abs(height)*drift.w)) *
        smoothstep(.001,.02,travel)*(1.-smoothstep(.3,.7,travel));
    if(weight<=0.){continue;}
    if(confidence>0.){
      let disagreement=length(shift-tangent)/max(.00001,length(shift)+length(tangent));
      conflict=max(conflict,min(confidence,weight)*smoothstep(.12,.5,disagreement));
    }
    if(weight>confidence){confidence=weight;shift=tangent;}
  }
  confidence*=1.-conflict;
  if(confidence<.01){return vec4f(0.);}

  let q=p+shift;
  let clip=params.prevViewProj*vec4f(q,1.);
  if(clip.w<=.001){return vec4f(0.);}
  let uv=clip.xy/clip.w*vec2f(.5,-.5)+.5;
  if(!historyOnScreen(uv)){return vec4f(0.);}
  // Each GI lattice point samples the first native pixel of its cell.
  // Convert via native coordinates even for partial cells on odd targets.
  let tc=(uv*vec2f(params.dims.zw)-.5)/f32(params.cfg.x);
  let base=vec2i(floor(tc));
  let u=fract(tc);
  var sum=vec3f(0.);
  var total=0.;
  for(var i=0;i<4;i++){
    let o=vec2i(i&1,i>>1);
    let t=base+o;
    if(any(t<vec2i(0)) || any(t>=vec2i(params.dims.xy))){continue;}
    let at=t*i32(params.cfg.x);
    let old=textureLoad(prevWorldPosTex,at,0);
    let g=textureLoad(prevGeomNormTex,at,0);
    if(old.w<.5 || fract(wpw)!=fract(old.w) || !trackedSurface(key,g.w,wpw,old.w) || dot(g.xyz,n)<.975){continue;}
    let delta=old.xyz-q;
    if(abs(dot(delta,n))>plane || dot(delta,delta)>reach*reach){continue;}
    let weights=select(1.-u,u,o==vec2i(1));
    let m=weights.x*weights.y;
    sum+=m*textureLoad(histIndirectTex,t,0).xyz;
    total+=m;
  }
  return vec4f(sum/max(.0001,total),confidence*smoothstep(.05,.85,total));
}

fn luma(c: vec3<f32>) -> f32 {
  return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// Luma-preserving clamp: scales luminance into [lo, hi] WITHOUT distorting RGB hue ratios!
fn clampLumaPreserving(c: vec3<f32>, loLum: f32, hiLum: f32) -> vec3<f32> {
  let l = luma(c);
  if (l < 1e-5) { return c; }
  let targetL = clamp(l, loLum, hiLum);
  return c * (targetL / l);
}

// Playdead/Unreal Ray-to-AABB clip: projects hist along exact straight ray toward AABB center ->
// preserves true RGB color linearity (ZERO pearlescence) while immediately rejecting stale parallax chroma!
fn clipToAABB(aabbMin: vec3<f32>, aabbMax: vec3<f32>, hist: vec3<f32>, cur: vec3<f32>) -> vec3<f32> {
  let center = 0.5 * (aabbMax + aabbMin);
  let extents = max(0.5 * (aabbMax - aabbMin), vec3<f32>(1e-4));
  let offset = hist - center;
  let vUnit = offset / extents;
  let absUnit = abs(vUnit);
  let maxUnit = max(absUnit.x, max(absUnit.y, absUnit.z));
  if (maxUnit > 1.0) {
    return center + offset / maxUnit;
  }
  return hist;
}

// Bootstrap new diffuse history at a camera-independent position. A
// same-plane test prevents crossing a thin wall. A tapered compact kernel
// limits discontinuities where the spatial hash changes buckets.
fn rigidSeedIds(p:vec3f, slot:u32)->vec4u {
  let rest=(rigid.objects[slot].invMatrix*vec4f(p,1.)).xyz;
  return mobileCellLocal(rest,slot,rigid.tlasCfg.x).ids;
}

fn worldSeed(p: vec3f, n: vec3f, contact: f32, owner:u32) -> vec4f {
  var size = params.world.x;
  var bucket=vec2u(0u,8u);
  var sampleIds=vec4u(0xffffffffu);
  if(owner==0u){
    bucket=hashMeta[hashCell4(vec3i(floor(p/size)),normalBucket6(n),u32(params.world.w))];
  }else{
    sampleIds=rigidSeedIds(p,owner);
    let nearest=sampleIds.x&65535u;
    if(nearest==65535u){return vec4f(0.);}
    size=2.0*sqrt(max(receivers[nearest].posArea.w,1e-6));
  }
  var sum = vec3f(0.0);
  var center = vec3f(0.0);
  var weight = 0.0;
  var support = 0.0;
  var y2 = 0.0;
  var pin=vec4f(0.);
      var shifted=vec3f(0.);
      var mixedMoment=vec3f(0.);
  var variation=vec4f(0.);
  var magnitude=vec4f(0.);
  var orientation=vec4f(0.);
  var span=vec4f(0.);
  for (var i = 0u; i < min(24u,bucket.y); i++) {
    var id=0u;
    if(owner>0u){
      id=(sampleIds[i>>1u]>>((i&1u)*16u))&65535u;
      if(id==65535u){break;}
    }else{id=indices[bucket.x+i];}
    let g=receivers[id];
    if(g.emissiveId.w==-1.){continue;}
    let covered=g.emissiveId.w<0.;
    let coverageConfidence=select(g.emissiveId.w,-2.-g.emissiveId.w,covered);
    let gn = g.normalRgh.xyz;
    let delta = g.posArea.xyz - p;
    let d2 = dot(delta,delta);
    let plane = abs(dot(n+gn,delta))*.5;
    // On co-oriented facets, plane separation must be small relative to
    // the surface bending implied by the displacement and normal change.
    let tangentError=dot(n-gn,n-gn);
    let slack=.00035+size*.0006;
    if (dot(n,gn) < .78 || plane > min(size * .050,.012) ||
        plane*plane>slack*slack+1.25*d2*tangentError ||
        d2 >= size*size || dot(g.emissiveId.xyz,g.emissiveId.xyz) > 0.02) { continue; }
    let r = min(size*size, 6.0*g.posArea.w);
    let w = max(0.0,1.0-d2/max(r,0.0001));
    let w2=w*w*smoothstep(.78,.975,dot(n,gn))*mix(.04,1.,smoothstep(.0,.48,coverageConfidence))*select(1.,.5,covered);
    // The primary path applies giGain only to the cosine proposal. The
    // complementary environment proposal does not have that multiplier.
    let scale = mix(params.world.y, 1.0, g.indirectSu.w) / params.world.z;
    let rgb=g.indirectSu.xyz*scale;
        var shiftRgb=vec3f(0.);
    if(qr_dirTable && (params.cfg.y&2064u)==16u){
      let pair=hashMeta[u32(params.world.w)+1u+53u*id+16u];
      let gradient=unpack2x16float(pair.y);
      let up=select(vec3f(1.,0.,0.),vec3f(0.,1.,0.),abs(gn.y)<.9);
      let x=normalize(cross(up,gn));
      let offset=-vec2f(dot(delta,x),dot(delta,cross(gn,x)));
      let relative=dot(gradient,offset)/max(.002,bitcast<f32>(pair.x));
      let word0=hashMeta[u32(params.world.w)+1u+53u*id+17u];
      let word1=hashMeta[u32(params.world.w)+1u+53u*id+18u];
      let angle=unpack2x16float(word0.x);
      let slope=unpack2x16float(word0.y);
      let curve=vec3f(unpack2x16float(word1.x),unpack2x16float(word1.y).x);
      let near=unpack2x16float(word1.y).y;
      let uv=offset*inverseSqrt(max(g.posArea.w,.000001));
      let tilt=vec2f(dot(n,x),dot(n,cross(gn,x)));
      let lin=dot(slope,uv);
      let rot=dot(angle,tilt);
      let bend=dot(curve,vec3f(uv*uv,uv.x*uv.y));
      let z=clamp(vec4f(rot,lin,bend,near),vec4f(-.8),vec4f(.8));
      variation+=w2*z;
      magnitude+=w2*abs(vec4f(z.xyz,dot(angle,uv)));
      orientation+=w2*vec4f(length(angle),dot(angle,uv),dot(angle,slope),dot(tilt,tilt));
      span+=w2*vec4f(dot(uv,uv),dot(uv,uv)*z.w,clamp(relative,-.55,.55)*z.y,near*near);

      shiftRgb=rgb*clamp(1.*relative,-.55,.55);
    }
    let y = luma(rgb);
    sum += w2 * rgb;
        shifted+=w2*shiftRgb;
        let proj=luma(shiftRgb);
        mixedMoment+=w2*vec3f(y*proj,proj*proj,abs(proj));
    center += w2 * delta;
    weight += w2;
    support += w2 * coverageConfidence;
    y2 += w2 * y*y;
    // Evaluate a compact kernel over the same valid hits in this bucket.
    let radius2=max(1.e-6,g.posArea.w);
    let shape=exp2(-11.*d2/radius2);
    let ww=w2*shape*shape;
    pin+=vec4f(rgb,1.)*ww;
  }
  if (weight < .05) { return vec4f(0.0); }
  let rgb = sum / weight;
  let y = luma(rgb);
  let variance = max(0.0,y2/weight - y*y);
  let confidence = smoothstep(0.25,1.60,weight) * support / weight *
     (1.0-smoothstep(0.08,0.40,length(center)/(weight*size))) *
     (1.0-smoothstep(0.13,0.55,sqrt(variance)/max(0.015,y)));

    let coverageWeight=smoothstep(.05,.65,weight);
    let shift=length(center)/(weight*size);
    let validity=1.-smoothstep(.42,.85,shift);
    let usable=coverageWeight*validity;
      transportConfidence=clamp(support/weight,0.,1.);
    let narrow=pin.xyz/max(1.e-10,pin.w);
    let meanStep=shifted/weight;
      let dy=luma(meanStep);
      let moments=mixedMoment/weight;
      let cov=moments.x-y*dy;
      let varStep=max(0.,moments.y-dy*dy);
      // If the gradients are right, transported estimates at p should
      // disagree less than the raw observations at their anchor points.
      let eps=.0004*max(y*y,.0001);
      let matchWeight=smoothstep(.0,.55,-(2.*cov+varStep)/(variance+eps));
      let fitWeight=clamp(-cov/(varStep+eps),0.,1.);
      let sectorAgreement=smoothstep(.18,.86,abs(dy)/max(.00005,moments.z));
      let mu=max(.003,y);
  let feat0=clamp(vec4f(dy*2./mu,moments.z*2./mu,sqrt(variance)/mu,sqrt(varStep)*2./mu),vec4f(-2.),vec4f(2.));
  let feat1=vec4f(clamp(-cov/sqrt((variance+eps)*(varStep+eps)),-1.,1.),fitWeight,matchWeight,sectorAgreement);
  let feat2=vec4f(min(weight*.4,2.),min(2.,shift*2.),support/weight,min(2.,sqrt(y*.74)));
  let feat3=vec4f(contact,clamp((luma(narrow)-y)/mu,-1.,1.),smoothstep(1.e-9,1.e-6,pin.w),usable);
      let reliable=saturate(1.29414927e-2+dot(max(vec4f(0.),vec4f(-2.26671785e-1,1.53531104e-1,-5.28277569e-2,1.41305879e-1)+feat0*mat4x4f(vec4f(8.02702159e-2,-2.01172754e-1,8.98760334e-2,-1.24922477e-1),vec4f(1.43101156e+0,-7.33290970e-1,-5.25337234e-2,7.22653627e-1),vec4f(-5.99686503e-2,-2.85109840e-2,-2.75974534e-2,1.00436024e-1),vec4f(-1.45362854e+0,-1.67784262e+0,2.42332026e-1,8.12915087e-1))+feat1*mat4x4f(vec4f(1.34337276e-1,4.17630486e-2,-1.24174930e-1,-2.89883912e-2),vec4f(1.29436210e-1,-5.31291999e-2,3.12514231e-2,2.32429564e-1),vec4f(7.21040890e-2,-4.85236831e-2,9.10125971e-2,-1.65820986e-1),vec4f(-1.34735107e-1,3.06695908e-1,-4.72773522e-1,-3.26481640e-1))+feat2*mat4x4f(vec4f(-1.52709987e-2,-1.53104186e-1,-3.95281576e-2,-1.65978204e-2),vec4f(-9.86112207e-2,-7.96871930e-2,2.48016566e-1,-1.92874146e+0),vec4f(8.11209679e-2,-1.43070951e-1,-1.93248972e-1,-2.28871807e-1),vec4f(1.28900796e-1,8.73403773e-2,2.44289916e-2,-4.76656884e-1))+feat3*mat4x4f(vec4f(8.24756399e-2,3.04071102e-2,-1.07394613e-1,-2.20695123e-1),vec4f(5.63683867e-1,1.57641396e-1,-3.11075859e-2,9.74522159e-2),vec4f(-6.88858256e-2,1.08733244e-1,-2.39301354e-1,6.51760027e-2),vec4f(-7.59790599e-1,1.07865646e-1,-4.53435816e-2,1.81706578e-1))),vec4f(-2.89608557e-2,-1.12665868e+0,-1.76337302e-1,-1.20761275e+0))+dot(max(vec4f(0.),vec4f(-4.94104117e-1,-3.22797090e-1,6.26133502e-1,2.57888913e-1)+feat0*mat4x4f(vec4f(1.86367464e+0,-1.05963099e+0,-9.30413425e-1,6.00565076e-1),vec4f(-4.26264137e-1,-3.85336459e-1,-2.64242560e-1,5.68548322e-1),vec4f(1.42175674e+0,-5.74965775e-1,2.72205949e-1,3.99890155e-1),vec4f(1.06844485e+0,-2.66729593e-1,1.37102202e-1,-4.53010410e-1))+feat1*mat4x4f(vec4f(-1.21358730e-1,2.96415249e-3,8.69841352e-2,-1.36985615e-1),vec4f(4.79684882e-2,2.26381496e-1,8.32645297e-2,6.69494331e-1),vec4f(5.21091819e-2,-9.80626717e-2,4.22389619e-2,-1.57862648e-1),vec4f(8.15455392e-2,-1.04369015e-1,-1.30632252e-1,-3.05420190e-1))+feat2*mat4x4f(vec4f(5.51504679e-2,-7.96965286e-2,-3.56313400e-2,1.12399173e+0),vec4f(-6.32087365e-2,-5.61614335e-2,5.74660897e-1,-1.05509496e+0),vec4f(-7.91106820e-2,-2.15660241e-2,3.19024205e-1,-1.19301152e+0),vec4f(2.31376246e-1,1.49640232e-1,-5.09130895e-1,1.32715988e+0))+feat3*mat4x4f(vec4f(1.07503705e-1,-9.37222242e-2,-3.11312694e-2,-5.05421124e-3),vec4f(6.00473881e-1,-9.34971496e-2,-8.07535350e-2,4.16722288e-3),vec4f(5.44581749e-2,1.89526841e-1,5.01528308e-2,2.45268107e-3),vec4f(-4.66566950e-1,-1.65500082e-2,1.05074150e-2,-1.29942566e-1))),vec4f(-1.60340440e+0,7.69336581e-1,1.40917742e+0,8.92214596e-1)));
      let feat4=variation/weight;
      let feat5=magnitude/weight;
      let feat6=orientation/weight;
      let feat7=span/weight;
      let adjusted=rgb+meanStep*(max(contact,reliable));
      let old=mix(adjusted,narrow,contact*smoothstep(1.e-9,1.e-7,pin.w)*smoothstep(.14,.59,1.-luma(narrow)/max(.001,y)));
      var revised=old;
      if(qr_dirTable && (params.cfg.y&2064u)==16u){
        let correction=clamp(saturate(.95*feat0.y+3.*feat0.z+.65*feat3.x+1.15*abs(feat3.y))*(-2.719202824e-2+dot(vec4f(1.495193988e-1,-1.497143954e-1,2.626270652e-1,1.995763928e-2),max(vec4f(0.),vec4f(-2.065564841e-1,1.218016967e-1,-1.965875328e-1,-1.190910935e-1)+feat0*mat4x4f(vec4f(3.377263844e-1,-1.555676162e-1,-5.504968166e-1,3.712031245e-1),vec4f(-1.351573944e+0,-3.848977685e-1,2.633374557e-2,-5.735060573e-1),vec4f(7.418019176e-1,-3.623067141e-1,1.509561062e+0,-4.943256974e-1),vec4f(1.724051386e-1,2.639953792e-2,-3.329860792e-2,2.004237324e-1))+feat1*mat4x4f(vec4f(-6.990939379e-2,-2.991031408e-1,-1.860973835e-1,4.315628484e-2),vec4f(-2.761300281e-2,1.001035050e-1,-3.287596628e-2,1.770061068e-2),vec4f(1.662193686e-1,5.792172626e-3,9.296599776e-2,3.362020478e-2),vec4f(-7.314724475e-2,1.715102233e-2,8.233235031e-2,-1.512064785e-1))+feat2*mat4x4f(vec4f(8.835218847e-2,-8.790522069e-2,3.060587943e-1,-4.302229583e-1),vec4f(6.555427331e-3,7.637801766e-2,-1.869512051e-1,3.612167239e-1),vec4f(6.749279052e-2,-2.761818469e-1,-6.560204923e-2,4.046364129e-1),vec4f(-9.299775958e-2,-6.262490898e-2,9.369866922e-3,-7.939025015e-2))+feat3*mat4x4f(vec4f(-1.222302318e-1,6.925808787e-1,2.665814757e-2,-2.243772708e-2),vec4f(-8.502435684e-2,2.409710139e-1,1.697936505e-1,-4.088293016e-2),vec4f(1.436242461e-1,-2.277337760e-1,-5.248289928e-2,-1.002127379e-1),vec4f(5.474079028e-2,-3.080792166e-2,2.420295961e-3,-1.699654460e-1))+feat4*mat4x4f(vec4f(3.847236633e+0,-8.459419608e-1,2.555748634e-2,4.693855941e-1),vec4f(-2.940385342e+0,-9.017549157e-1,-6.938245296e-1,-7.631374598e-1),vec4f(5.803807974e-1,3.383246362e-1,-4.513902068e-1,-5.480148196e-1),vec4f(1.651852429e-1,-3.003872633e-1,-1.872957647e-1,-2.655235529e-1))+feat5*mat4x4f(vec4f(-1.276925683e+0,-2.909888625e-1,1.418892592e-1,-3.506933451e-1),vec4f(5.655916333e-1,2.294792682e-1,5.998237133e-1,-2.927469313e-1),vec4f(-4.769486904e+0,-2.369609773e-1,-7.453930378e-1,-7.412818074e-2),vec4f(-1.521785557e-1,-1.261456162e-1,2.291180491e-1,1.655768720e-3))+feat6*mat4x4f(vec4f(3.290887475e-1,-8.756832778e-2,1.932114735e-2,1.803914309e+0),vec4f(3.963307664e-2,4.339126050e-1,-2.549592257e-1,3.498919010e+0),vec4f(-4.252274632e-1,4.390933514e-1,1.558450758e-1,-1.634728074e+0),vec4f(-1.450896710e-1,-1.496426463e-1,-9.308743477e-2,-1.001814231e-1))+feat7*mat4x4f(vec4f(-2.464478463e-1,4.629455507e-1,-3.956463933e-1,4.144942015e-2),vec4f(-4.641855508e-2,-6.007202864e-1,-4.284813106e-1,-3.547471166e-1),vec4f(-8.442188054e-2,2.170542479e-1,8.688948154e-1,2.068169564e-1),vec4f(-6.201077253e-2,4.078035057e-2,-4.635668993e-1,-6.838393211e-2))))+dot(vec4f(-3.125263155e-1,8.747862279e-2,-1.844835132e-1,2.234277427e-1),max(vec4f(0.),vec4f(-1.321364101e-2,-8.480992913e-2,2.058398128e-1,-2.042056322e-1)+feat0*mat4x4f(vec4f(-4.888747931e-1,-1.004700884e-1,6.605080366e-1,3.085415661e-1),vec4f(-2.021588385e-1,-5.382444263e-1,2.723293304e-1,-3.714761138e-2),vec4f(-1.927284896e-1,2.487132102e-1,-5.580260754e-1,-1.452728361e-1),vec4f(-6.126818247e-3,-3.277965188e-1,-2.934534550e-1,-1.412124336e-1))+feat1*mat4x4f(vec4f(-1.556343138e-1,-1.614959985e-1,-3.180437982e-1,1.183670908e-1),vec4f(2.020806968e-1,6.594770402e-2,1.379273739e-2,1.678561792e-2),vec4f(6.991981715e-2,-8.021461964e-2,1.036649942e-1,-3.005769849e-2),vec4f(-3.109301627e-2,-1.030798443e-2,3.855848312e-2,-3.385070339e-2))+feat2*mat4x4f(vec4f(1.052847207e-1,-3.214984238e-1,-1.396131665e-1,-9.288885593e-1),vec4f(1.030799653e-2,-1.323808879e-1,5.544282794e-1,-1.611628085e-1),vec4f(5.296337977e-2,9.569602460e-2,-2.792591155e-1,-2.853763103e-1),vec4f(7.336592674e-2,4.917553812e-2,5.742132664e-1,-5.470781401e-2))+feat3*mat4x4f(vec4f(-5.568939820e-2,-8.623775840e-2,-6.171172857e-2,-6.341021508e-2),vec4f(1.101095155e-1,-4.235265777e-2,2.824074775e-2,-2.089942060e-2),vec4f(-1.392854899e-1,8.727200329e-2,9.256847948e-2,1.314635873e-1),vec4f(-2.182721198e-1,1.872369796e-1,6.297750026e-2,-1.981689483e-1))+feat4*mat4x4f(vec4f(4.715487063e-1,-5.564330816e-1,-6.212233305e-1,-2.247794271e-1),vec4f(1.877868533e+0,2.678485215e-1,-1.247570198e-2,-3.557930291e-1),vec4f(1.599441648e+0,-2.994771302e-1,-7.496582866e-1,7.438994646e-1),vec4f(1.071235657e+0,-2.389757521e-2,3.986510336e-1,-1.493203342e-1))+feat5*mat4x4f(vec4f(-1.334548146e-1,2.639077008e-1,1.282826811e-1,-2.025449872e-1),vec4f(1.909173250e+0,4.045270085e-1,6.937245280e-2,1.237324625e-1),vec4f(-6.341696739e+0,-4.324406087e-1,-2.077210397e-1,-5.767569542e-1),vec4f(-1.052623749e+0,7.215721011e-1,-5.336307362e-2,-7.057304680e-2))+feat6*mat4x4f(vec4f(2.183425725e-1,-6.262472272e-1,4.451450706e-1,1.724689245e+0),vec4f(-1.993893832e-1,2.494384348e-1,-3.403816819e-1,1.038384199e+0),vec4f(-3.107025325e-1,3.550317585e-1,2.312610447e-1,-4.936158657e+0),vec4f(-1.842232943e-1,8.112137765e-2,2.000467926e-1,1.145632505e+0))+feat7*mat4x4f(vec4f(1.898523718e-1,-6.296795607e-1,-6.389934421e-1,2.414840460e-1),vec4f(-4.078326002e-2,4.721680284e-1,6.461879611e-1,3.593056649e-2),vec4f(4.479599744e-2,1.146980226e-1,2.978504300e-1,1.419808567e-1),vec4f(-9.576548636e-2,3.775469959e-1,-1.140206456e+0,-2.824137360e-2))))+dot(vec4f(1.592276096e-1,3.745378256e-1,1.278205365e-1,3.257409036e-1),max(vec4f(0.),vec4f(-2.143751681e-1,-7.397442311e-2,-1.743850559e-1,2.075200714e-2)+feat0*mat4x4f(vec4f(-1.835357994e-1,2.666996717e-1,4.009725451e-1,-4.416803718e-1),vec4f(2.427176535e-1,-1.071529865e+0,-1.704517126e+0,9.617292881e-2),vec4f(-6.066454649e-1,7.795531154e-1,3.412011862e-1,4.244299978e-2),vec4f(-2.443710566e-1,-8.772293925e-1,-4.327526689e-1,5.099576712e-1))+feat1*mat4x4f(vec4f(-8.067531884e-2,-2.273787260e-1,8.740850538e-2,-1.187962368e-1),vec4f(3.498370945e-2,-3.292459995e-2,6.561931968e-2,2.774788067e-2),vec4f(7.654071599e-2,-2.138184384e-2,-1.705158153e-3,1.297878101e-2),vec4f(-2.921977639e-1,-1.842610836e-1,2.652191222e-1,-4.473150894e-2))+feat2*mat4x4f(vec4f(-2.256698310e-1,-5.465981737e-2,9.321953356e-2,6.524275988e-2),vec4f(-7.864907384e-2,6.789866090e-2,4.618542790e-1,-8.526458144e-1),vec4f(8.226029575e-2,7.225266844e-2,1.070253551e-1,1.497142762e-1),vec4f(-2.422032319e-2,-2.980930507e-1,1.935839951e-1,-7.404666543e-1))+feat3*mat4x4f(vec4f(4.000560194e-2,-4.750019014e-1,2.077890933e-1,-2.027097717e-2),vec4f(-2.053448856e-1,1.001125295e-2,-5.110982060e-2,8.215580881e-2),vec4f(-1.605543345e-1,4.120121598e-1,3.531762213e-2,-1.764461100e-1),vec4f(-5.131247044e-1,-1.378820091e-1,4.421361163e-2,7.368137687e-2))+feat4*mat4x4f(vec4f(-6.962689757e-1,-9.169934988e-1,3.235936761e-1,2.035937458e-1),vec4f(7.950381041e-1,-4.412642717e-1,5.218209028e-1,8.155058324e-2),vec4f(-3.139881134e+0,6.572353840e-2,3.550329208e-1,3.024485707e-1),vec4f(-1.590484858e+0,-9.922295213e-1,-6.966931224e-1,7.133755833e-2))+feat5*mat4x4f(vec4f(-1.462061644e+0,-4.112997651e-1,-6.216080487e-2,-7.875512838e-1),vec4f(-1.330189347e+0,1.297063947e+0,-6.131328940e-1,2.460866123e-1),vec4f(-6.076521277e-1,-4.270401895e-1,-6.346862018e-2,-8.791192770e-1),vec4f(9.907361269e-1,-1.735060960e-1,5.802557468e-1,-2.378560454e-1))+feat6*mat4x4f(vec4f(-1.138258427e-1,1.039787412e+0,9.582469463e-1,-8.044408262e-2),vec4f(2.825475037e-1,-2.886602581e-1,3.067334592e-1,2.111560345e+0),vec4f(-3.998309970e-1,9.401737452e-1,3.816479445e-1,1.527282447e-1),vec4f(-3.221808076e-1,-8.328978419e-1,-1.672238708e-1,-1.137884259e+0))+feat7*mat4x4f(vec4f(-1.358037144e-1,1.726389229e-1,-2.679474652e-1,4.283321202e-1),vec4f(-1.989780515e-1,1.150514483e-1,-1.171850324e+0,-4.703886509e-1),vec4f(-2.430958003e-1,3.819763958e-1,-1.221916199e+0,4.250113666e-1),vec4f(-1.699528284e-2,1.647759788e-2,2.214549541e+0,-1.560197473e-1))))+dot(vec4f(2.332677245e-1,2.375105955e-2,1.778292656e-1,-1.505147517e-1),max(vec4f(0.),vec4f(-1.970487386e-1,-8.966820687e-2,-3.080430329e-1,2.362362593e-1)+feat0*mat4x4f(vec4f(6.085175276e-1,-3.349933624e-1,8.799972534e-1,-3.392658234e-1),vec4f(-2.577683330e-1,-2.699088454e-1,-2.652117610e-1,1.511952281e-1),vec4f(9.282571077e-1,-4.933230877e-1,3.914014399e-1,3.138576634e-3),vec4f(2.063371986e-1,-1.588277221e-1,3.518755138e-1,2.868700027e-1))+feat1*mat4x4f(vec4f(-2.665691078e-2,2.408373356e-2,5.471226759e-3,8.450684696e-2),vec4f(-2.468289062e-2,7.516906410e-2,-5.321865156e-2,-1.527524441e-1),vec4f(1.065855613e-3,-4.688716680e-2,1.330149919e-1,-2.518895082e-2),vec4f(-9.004557133e-2,1.402595546e-2,4.049000517e-2,5.872242898e-2))+feat2*mat4x4f(vec4f(-6.088039279e-2,1.096723750e-1,4.254150987e-1,7.658902556e-2),vec4f(-6.492745131e-2,-1.604642719e-1,-6.378052384e-2,-9.260399267e-3),vec4f(7.938917726e-2,1.310943514e-1,1.102259606e-1,8.862478286e-2),vec4f(1.331769377e-1,-2.190297395e-1,-2.181182057e-1,-3.445397317e-1))+feat3*mat4x4f(vec4f(-6.596457958e-1,-1.161326692e-1,1.055909097e-1,7.980783470e-3),vec4f(-1.446019709e-1,-2.575249970e-1,-1.169684008e-1,-8.115793765e-2),vec4f(-5.419161320e-1,2.207004875e-1,1.693957895e-1,-1.472491920e-1),vec4f(-1.098022163e-1,-9.437424690e-2,8.984591812e-2,1.554361582e-1))+feat4*mat4x4f(vec4f(3.907590389e+0,1.074746609e+0,2.485250682e-1,-3.352226913e-1),vec4f(5.496987700e-1,9.648641944e-2,1.988436431e-1,-9.560510516e-2),vec4f(2.644842148e+0,-1.478720903e+0,-4.633371234e-1,1.501735151e-1),vec4f(-2.430284739e+0,-8.132095933e-1,1.181408048e+0,1.432717443e-1))+feat5*mat4x4f(vec4f(-2.983382463e+0,4.117402732e-1,-4.102485776e-1,-8.089379668e-1),vec4f(5.593883395e-1,-2.158757113e-2,-3.282866478e-1,-1.866075546e-1),vec4f(-2.844622850e+0,-1.244888678e-1,4.812588394e-1,1.642789096e-1),vec4f(-5.829470634e+0,-2.504824102e-1,5.932872742e-2,-4.368848503e-1))+feat6*mat4x4f(vec4f(-8.623814583e-1,3.855590522e-1,4.670886397e-1,5.458115339e-1),vec4f(-2.280210853e-1,-3.461626172e-1,-8.194801211e-2,-2.202234864e-1),vec4f(-2.975865304e-1,-8.598089814e-1,-2.591046989e-1,-1.228585005e+0),vec4f(-4.315913916e-1,3.502004147e-1,-7.117030621e-1,-5.270778656e+0))+feat7*mat4x4f(vec4f(-1.078533828e-1,-3.365719914e-1,-1.312929153e+0,-1.431636095e+0),vec4f(-3.155199066e-2,-2.142822891e-1,-1.039397493e-1,-2.011291534e-1),vec4f(-2.926050425e-1,4.297000468e-1,9.159240127e-1,4.956703782e-1),vec4f(-1.541309711e-2,5.066216365e-2,-5.378969908e-1,1.278512329e-1))))),-.38,.38);
        revised=old*(1.+correction);
      }

    patchMoments=vec4f(min(4.,weight),shift,min(2.,sqrt(variance)/mu),y);
    patchGradient=vec4f(feat3.y,feat3.z,feat0.x,feat0.y);
    return vec4f(revised,usable);
}

// Fixed geometry, fixed environment, changed emitters. Both samples use
// exactly the same visibility paths. Subtract before interpolation so
// shared sky and unrelated light cancel even at irregularly spaced sites.
fn relightingDelta(p:vec3f,n:vec3f,key:f32)->vec4f {
  let s=params.world.x;
  var slot=u32(clamp(key,0.0,15.0));
  if(slot==0u && !qr_fieldCarry){
    for(var j=1u;j<min(16u,u32(params.boxes[0].x));j++){
      if(params.slotRange[j>>2u][j&3u]==0u){continue;}
      if(all(p>=params.boxes[2u*j].xyz-0.002) && all(p<=params.boxes[2u*j+1u].xyz+0.002)){
        // Ambiguous support, e.g. stacked furniture, takes the fresh path.
        if(slot!=0u){return vec4f(0.0);}
        slot=j;
      }
    }
  }
  let motion=slot!=0u;
  let span=params.slotRange[slot>>2u][slot&3u];
  var start=span&65535u;
  var count=span>>16u;
  if(!motion){
    let bucket=hashMeta[hashCell4(vec3i(floor(p/s)),normalBucket6(n),u32(params.world.w))];
    start=bucket.x;
    count=min(24u,bucket.y);
  }
  let useGrid=motion && (params.cfg.y&524288u)!=0u;
  var ids=vec4u(0xffffffffu);
  if(useGrid){
    ids=rigidSeedIds(p,slot);
    count=8u;
  }
  if(count==0u || count>96u){return vec4f(0.0);}
  var delta=vec3f(0.0);
  var weight=0.0;
  var reliability=0.0;
  var energy=0.;
  var mass2=0.;
  let motionEstimate=(params.cfg.y&262144u)!=0u;
  for(var i=0u;i<count;i++){
    var index=start+i;
    if(useGrid){
      index=(ids[i>>1u]>>((i&1u)*16u))&65535u;
      if(index==65535u){break;}
    }else if(!motion){index=indices[index];}
    let cur=receivers[index];
    let dp=cur.posArea.xyz-p;
    let d2=dot(dp,dp);
    let r2=max(1e-5,select(min(s*s,4.0*cur.posArea.w),4.0*cur.posArea.w,motion));
    if(d2>=r2 || dot(n,cur.normalRgh.xyz)<0.975 ||
       max(abs(dot(dp,n)),abs(dot(dp,cur.normalRgh.xyz)))>0.012){continue;}
    let prev=priorField[index];
    let w=1.0-d2/r2;
    let w2=w*w;
    var change=cur.indirectSu.xyz-prev.indirectSu.xyz;
    if(motionEstimate) {
      if(cur.emissiveId.w== -1. || prev.emissiveId.w== -1.){continue;}
      // Bound the influence of a single newly visible path before
      // interpolation. Hard switches keep the unrestricted difference.
      let budget=.0015+.016*(length(cur.indirectSu.xyz)+length(prev.indirectSu.xyz));
      change*=min(1.,budget*inverseSqrt(max(1.e-12,dot(change,change))));
      energy+=w2*dot(change,change);
      mass2+=w2*w2;
    }
    weight+=w2;
    reliability+=w2*max(0.,min(cur.emissiveId.w,prev.emissiveId.w));
    delta+=w2*change;
  }
  if(weight<0.10){return vec4f(0.0);}
  // A difference is better conditioned than an absolute prediction here.
  // The two solves use the exact same anchors, normal and quadrature.
  let confidence=select(smoothstep(0.1,0.9,weight)*smoothstep(0.1,0.65,reliability/weight),
    smoothstep(0.1,0.28,weight)*smoothstep(0.02,0.25,reliability/weight),qr_transportTrial);
  if(motionEstimate) {
    // Compare the squared mean RGB change with its second moment.
    // A single dominant tap cannot establish agreement by itself.
    // mass2 / weight² is the inverse effective sample count.
    let signal=dot(delta,delta);
    let scatter=max(0.,energy*weight-signal);
    let correlated=signal/max(1.e-10,signal+scatter);
    let consensus=smoothstep(.10,.60,correlated)*smoothstep(.0,.55,1.-mass2/(weight*weight));
    return vec4f(delta*(params.world.y/(params.world.z*weight)),confidence*(.25+.75*consensus));
  }
  return vec4f(delta*(params.world.y/(params.world.z*weight)),confidence);
}

// Fit a local linear irradiance field to fresh, same-plane observations.
// Each footprint accounts for the centroid of its actual contributing
// pixels. Correct the displacement of the kernel near missing observations
// instead of flattening a brightness gradient against a contact edge.
fn reconstructPlane(p:vec3f, n:vec4f, uv:vec2f, radius:f32) -> vec4f {
  let size = vec2i((params.dims.xy+7u)/8u);
  let origin = vec2i(floor((uv+0.5)/8.0-0.5))-1;
  var wsum=0.0;
  var first=vec2f(0);
  var second=vec3f(0);
  var rgb=vec3f(0);
  var gradX=vec3f(0);
  var gradY=vec3f(0);
  for (var j=0;j<4;j++) {
    for(var i=0;i<4;i++) {
      let c=origin+vec2i(i,j);
      if(any(c<vec2i(0))||any(c>=size)){continue;}
      let q=footprints[c.y*size.x+c.x];
      if(q.position.w<3.0 || q.surface.w!=n.w || dot(n.xyz,q.surface.xyz)<0.985){continue;}
      let d=q.position.xyz-p;
      let depth=max(abs(dot(d,n.xyz)),abs(dot(d,q.surface.xyz)));
      if(depth>0.006 || dot(d,d)>radius*radius){continue;}
      let u=(q.center.xy-uv)/8.0;
      let k=max(0.0,1.0-dot(u,u)*0.19);
      let w=k*k*q.position.w;
      wsum+=w;
      first+=w*u;
      second+=w*u.xyx*u.xyy;
      let e=w*q.light.xyz;
      rgb+=e;
      gradX+=u.x*e;
      gradY+=u.y*e;
    }
  }
  if(wsum<10.0){return vec4f(0);}
  let inv=1.0/wsum;
  let mean=rgb*inv;
  let center=first*inv;
  let cov=second*inv-center.xyx*center.xyy+vec3f(0.045,0.045,0);
  let crossMean=(cov.yx*center-cov.z*center.yx)/max(0.001,cov.x*cov.y-cov.z*cov.z);
  let correction=crossMean.x*(gradX*inv-center.x*mean)+crossMean.y*(gradY*inv-center.y*mean);
  let leverage=max(0.0,dot(crossMean,center));
  let confidence=smoothstep(32.0,140.0,wsum/(1.0+leverage));
  return vec4f(max(vec3f(0),mean-correction),confidence);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let tx = gid.x;
  let ty = gid.y;
  let traceW = params.dims.x;
  let traceH = params.dims.y;
  if (tx >= traceW || ty >= traceH) { return; }

  let tCoord = vec2<i32>(i32(tx), i32(ty));
  let scaleDiv = i32(params.cfg.x);
  let fullW = i32(params.dims.z);
  let fullH = i32(params.dims.w);
  let fullCoord = vec2<i32>(min(i32(tx) * scaleDiv, fullW - 1), min(i32(ty) * scaleDiv, fullH - 1));

  let wp = textureLoad(worldPosTex, fullCoord, 0);
  let wn = textureLoad(worldNormTex, fullCoord, 0);
  let curDirectAO = textureLoad(rawDirectTex, tCoord, 0);
  let rawIrrad = textureLoad(rawIndirectTex, tCoord, 0);
  let curIndirectRaw = rawIrrad.rgb;
  let noProposal=qr_missingSupport && rawIrrad.w==7.0;
  // Every fresh or same-surface estimate in both trial arms receives exactly
  // the same filtering, independent of direction support or checker phase.
  let knownField=qr_cosineTrial && rawIrrad.w==8.;
  let cosineSample = knownField || (qr_cosineTrial && rawIrrad.w >= 2.0 && rawIrrad.w <= 5.0);
  var curSpec4 = textureLoad(rawSpecTex, tCoord, 0);
  let gatherGloss=qr_shareGloss && curSpec4.a>512.0;
  var gathered=vec4f(0);
  var confidence=0.0;

  if (wp.w < 0.5 || dot(wn.xyz, wn.xyz) < 0.05) {
    textureStore(outDirectTex, tCoord, vec4<f32>(0.0));
    textureStore(outIndirectTex, tCoord, vec4<f32>(0.0));
    textureStore(outSpecTex, tCoord, vec4<f32>(0.0, 0.0, 0.0, 100.0));
    textureStore(outMomentsTex, tCoord, vec4<f32>(0.0, 0.0, 0.0, 1.0));
    return;
  }

  let worldPos = wp.xyz;
  let worldNorm = normalize(wn.xyz);
  let geom = textureLoad(geomNormTex, fullCoord, 0);
  // Positive motion keys disappear at rest. The fractional raster owner
  // stays valid across a light-only edit, including overlapping instances.
  let owner=select(0.,fract(wp.w)*32.,qr_rasterSlots && (params.cfg.y&524288u)!=0u);
  let geomNorm = geom.xyz;
  // reconstructPos32 stores exact negative fractional keys for static glass.
  // Dynamic objects and unknown materials retain the conservative path.
  let trackedGlass = geom.w < 0.0 && geom.w > -1.0 && abs(curSpec4.a) <= 0.001;
  var peakNeighbor = vec3f(0.0);
  var glassNeighbors = 0u;
  let predPrevWP = textureLoad(prevPosPredTex, fullCoord, 0).xyz;
  let roughness = clamp(wn.w, 0.04, 1.0);
  // V43: Scale-adaptive SVGF plane tolerance (0.6mm at 10cm macro -> 18mm+ at room scale)
  let camDist = length(params.cameraPos.xyz - worldPos);
  // Match ReSTIR's separate normal and lateral tolerances. Jitter can move
  // across a large footprint on a wall without crossing onto its molding.
  let footprint = clamp(camDist * 0.014, 0.0006, max(params.tuning.z, 0.018));
  let matteSurface = smoothstep(0.68, 0.82, roughness);
  let planeThresh = mix(footprint, min(footprint, 0.006), matteSurface);

  // Geometry-aware 3x3 Neighborhood Statistics + Checkerboard Per-Light Shadow Sentinel Reconstruction!
  // Uses geomNorm (normal-map-free) so bumpy walls & leather seams stay locked while 90-deg corners stay crisp.
  var indMean = vec3<f32>(0.0);
  var indM2 = vec3<f32>(0.0);
  var indNeighLumMean = 0.0;
  var indNeighLumM2 = 0.0;
  var indNeighCnt = 0.0;
  var dirMean3 = vec3<f32>(0.0);
  var dirM2_3 = vec3<f32>(0.0);
  var dirCnt3 = vec3<f32>(0.0);
  var dirRecSum = vec3<f32>(0.0);
  var dirRecCnt = vec3<f32>(0.0);
  var skyCount = 0.0;
  let glossMean=curSpec4.a>0.001 && usesGlossMean(fullCoord,roughness);

    var peak=vec4f(0.);
    var nextPeak=0.;

   let useArc=curSpec4.w>.001 && !gatherGloss && !glossMean && roughness>.12 && roughness<.24;
   let arcWidth=1./(.001+4.*roughness*roughness*roughness*roughness);
   var arcSamples=vec4f(0.);
   var specMean = vec3<f32>(0.0);
  var specM2 = vec3<f32>(0.0);
  var specLumMean = 0.0;
  var specLumM2 = 0.0;
  var aoNeighSum = 0.0;
  var aoNeighCnt = 0.0;
  var localBend = 0.0;
  var skyline = 0.;
  var supportRise = 0.;
  var reedSum=vec3f(0.);
  var reedW=0.;
  var reedM=vec2f(0.);
  var reedQ=vec3f(0.);
  var reedX=vec3f(0.);
  var reedY=vec3f(0.);
  var nCnt = 0.0;

  let maxTC = vec2<i32>(i32(traceW) - 1, i32(traceH) - 1);
  for (var dy = -1; dy <= 1; dy = dy + 1) {
    for (var dx = -1; dx <= 1; dx = dx + 1) {
      let nx = tCoord.x + dx;
      let ny = tCoord.y + dy;
      if (nx < 0 || nx >= i32(traceW) || ny < 0 || ny >= i32(traceH)) { continue; }
      let nc = vec2<i32>(nx, ny);
      let nfc = vec2<i32>(min(nc.x * scaleDiv, fullW - 1), min(nc.y * scaleDiv, fullH - 1));
      var gNdot = 1.0;
      var gPlaneDist = 0.0;
      let isNeighbor = (dx != 0 || dy != 0);
      if (isNeighbor) {
        let nWP = textureLoad(worldPosTex, nfc, 0);
        let surface = textureLoad(geomNormTex, nfc, 0);
        let nGeom = surface.xyz;
        if (nWP.w < 0.5 || dot(nGeom, nGeom) < 0.05) { continue; }
        supportRise+=localRise(nWP.xyz-worldPos,geomNorm,camDist)*facingGap(geomNorm,nGeom);
        if (surface.w != geom.w) { continue; }
        gNdot = dot(geomNorm, nGeom);
        gPlaneDist = abs(dot(nWP.xyz - worldPos, geomNorm));
        if (gNdot < 0.72 || gPlaneDist > planeThresh * 1.65) {
          continue;
        }
        if(qr_lobe || qr_surface || qr_shape){
          // A rotating tangent plane bounds the footprint of the diffuse
          // estimate. Normal-map relief does not count as real curvature.
          localBend=max(localBend,1.0-gNdot);
        }
      }
      let dTap4 = textureLoad(rawDirectTex, nc, 0);
      let dTap = dTap4.rgb;
      if (dTap4.a >= 0.0) {
        aoNeighSum = aoNeighSum + dTap4.a;
        aoNeighCnt = aoNeighCnt + 1.0;
      }
      // Checkerboard per-light shadow reconstruction from the 4 orthogonal trace neighbors (skipping -1.0 sentinels!)
      let isOrtho = (abs(dx) + abs(dy)) == 1;
      if (isOrtho && gNdot > 0.78 && gPlaneDist < planeThresh * 1.35) {
        if (dTap.r >= -0.5) {
          dirRecSum.r = dirRecSum.r + max(dTap.r, 0.0);
          dirRecCnt.r = dirRecCnt.r + 1.0;
        }
        if (dTap.g >= -0.5) {
          dirRecSum.g = dirRecSum.g + max(dTap.g, 0.0);
          dirRecCnt.g = dirRecCnt.g + 1.0;
        }
        if (dTap.b >= -0.5) {
          dirRecSum.b = dirRecSum.b + max(dTap.b, 0.0);
          dirRecCnt.b = dirRecCnt.b + 1.0;
        }
      }
      // Per-channel shadow stats: skip any -1.0 sentinel channels so sentinels NEVER corrupt shadow variance!
      if (dTap.r >= -0.5) {
        let vr = max(dTap.r, 0.0);
        dirMean3.r = dirMean3.r + vr;
        dirM2_3.r = dirM2_3.r + vr * vr;
        dirCnt3.r = dirCnt3.r + 1.0;
      }
      if (dTap.g >= -0.5) {
        let vg = max(dTap.g, 0.0);
        dirMean3.g = dirMean3.g + vg;
        dirM2_3.g = dirM2_3.g + vg * vg;
        dirCnt3.g = dirCnt3.g + 1.0;
      }
      if (dTap.b >= -0.5) {
        let vb = max(dTap.b, 0.0);
        dirMean3.b = dirMean3.b + vb;
        dirM2_3.b = dirM2_3.b + vb * vb;
        dirCnt3.b = dirCnt3.b + 1.0;
      }
      let rawTap=textureLoad(rawIndirectTex,nc,0);
      let iTap=rawTap.rgb;
      let reflected = textureLoad(rawSpecTex, nc, 0);
      let sTap = reflected.rgb;
      let sl = luma(sTap);
      if (trackedGlass && isNeighbor) {
        peakNeighbor = max(peakNeighbor, sTap);
        glassNeighbors++;
      }
      if (isNeighbor && !(qr_missingSupport && rawTap.w==7.0)) {
        let il = luma(iTap);
        if(rawTap.w>=0. && gNdot>.82 && gPlaneDist<=min(planeThresh,.012)){
          let u=vec2f(f32(dx),f32(dy));
          let w=select(.70,1.,isOrtho)*smoothstep(.82,.999,gNdot);
          reedSum+=iTap*w;
          reedW+=w;
          reedM+=u*w;
          reedQ+=u.xyx*u.xyy*w;
          reedX+=iTap*(w*u.x);
          reedY+=iTap*(w*u.y);
        }
        indMean = indMean + iTap;
        indM2 = indM2 + iTap * iTap;
        indNeighLumMean = indNeighLumMean + il;
        indNeighLumM2 = indNeighLumM2 + il * il;
        indNeighCnt = indNeighCnt + 1.0;
      }
      // The plane test accepts adjacent finishes on the same surface.
      // Only share specular observations across compatible lobes.
      if(qr_shareGloss && reflected.a>512.0){continue;}
      if(gatherGloss){
        // The emitting lane already checked incident material, geometry
        // and specular width. Ignore adjacent metals and thin glass.
        if(qr_pairMask){
          let direction=u32(abs(dx))+select(0u,2u,dx+dy>0);
          if(!isOrtho || (u32(curSpec4.a)&(1u<<direction))==0u){continue;}
        }
        let tap=textureLoad(worldNormTex,nfc,0);
        if(reflected.a<=0.001 || abs(tap.w-roughness)>.07 || tap.w>=.70 || gNdot<.97 ||
           dot(tap.xyz,worldNorm)<.96 || gPlaneDist>min(.006,planeThresh)){continue;}
        let w=1.0-abs(tap.w-roughness)*10.;
        gathered+=reflected*w;
        confidence+=w;
      }
      if((glossMean || (curSpec4.w>.001 && !gatherGloss && roughness>.12 && roughness<.56)) && isNeighbor) {
        let arcWN=textureLoad(worldNormTex,nfc,0);
        if(reflected.a<=0.001 || abs(clamp(arcWN.w,0.04,1.0)-roughness)>0.065){continue;}
        if(useArc){
          let gap=max(0.,1.-dot(worldNorm,arcWN.xyz));
          let q=1./(1.+gap*arcWidth);
          arcSamples+=vec4f(sTap,1.)*(q*q);
        }
      }
      // evalIndirectSpecular encodes a first-ray environment miss as 40.
      if (reflected.a == 40.0) { skyCount += 1.0; }

    // Track the two highest values among already accepted observations.
    nextPeak=max(nextPeak,min(peak.w,sl));
    peak=select(peak,vec4f(sTap,sl),sl>peak.w);
    specMean = specMean + sTap;
      specM2 = specM2 + sTap * sTap;
      specLumMean = specLumMean + sl;
      specLumM2 = specLumM2 + sl * sl;
      nCnt = nCnt + 1.0;
    }
  }
  if(gatherGloss){
    curSpec4=select(vec4f(0,0,0,20),gathered/max(confidence,.0001),confidence>0.);
  }
  let invN = 1.0 / max(nCnt, 1.0);
  let dirMeanR = dirMean3.r / max(dirCnt3.r, 1.0);
  let dirMeanG = dirMean3.g / max(dirCnt3.g, 1.0);
  let dirMeanB = dirMean3.b / max(dirCnt3.b, 1.0);
  let dirVarR = select(0.0, max(0.0, dirM2_3.r / max(dirCnt3.r, 1.0) - dirMeanR * dirMeanR), dirCnt3.r > 1.5);
  let dirVarG = select(0.0, max(0.0, dirM2_3.g / max(dirCnt3.g, 1.0) - dirMeanG * dirMeanG), dirCnt3.g > 1.5);
  let dirVarB = select(0.0, max(0.0, dirM2_3.b / max(dirCnt3.b, 1.0) - dirMeanB * dirMeanB), dirCnt3.b > 1.5);
  // Area lights use their own visibility statistics. A noisy panel must
  // not change the filter width or contact refinement of another light.
  var channels=vec3f(dirVarR,dirVarG,dirVarB);
  if(qr_areaGuide){
    let tagged=(vec3u(params.cfg.y>>12u)&vec3u(1u,2u,4u))!=vec3u(0u);
    channels=select(channels,vec3f(0.),tagged);
  }
  let dirSpatialVar=max(channels.x,max(channels.y,channels.z));
  // V28 Leave-Center-Out 8-Neighbor Indirect GI Statistics (center firefly can no longer inflate its own variance ceiling!)
  if (indNeighCnt >= 1.5 || (noProposal && indNeighCnt>0.0)) {
    let invIndN = 1.0 / indNeighCnt;
    indMean = indMean * invIndN;
    indNeighLumMean = indNeighLumMean * invIndN;
  } else {
    indMean = curIndirectRaw;
    indNeighLumMean = luma(curIndirectRaw);
  }
  let indStd = select(
    vec3<f32>(0.25),
    sqrt(max(indM2 / max(indNeighCnt, 1.0) - indMean * indMean, vec3<f32>(0.0))),
    indNeighCnt >= 1.5
  );
  let indNeighLumStd = select(
    0.25,
    sqrt(max(indNeighLumM2 / max(indNeighCnt, 1.0) - indNeighLumMean * indNeighLumMean, 0.0)),
    indNeighCnt >= 1.5
  );

    // A single bright path should not define its own local variance.
    // Require support and a clear separation from the closest competitor.
    // Preserve hue and leave the first-hit distance in the fourth lane.
    let upper=max(12.,12.*nextPeak);
    if(curSpec4.w>.001 && curSpec4.w<512. && roughness>.12 && roughness<.56 && !gatherGloss && nCnt>=5. && peak.w>upper){
       let strength=smoothstep(upper,upper*2.,peak.w);
       let bounded=mix(peak.w,3.*nextPeak+1.0,strength);
       let clean=peak.xyz*(bounded/peak.w);
       specMean=(specMean-peak.xyz)+clean;
       specM2=max(vec3f(0.),specM2-peak.xyz*peak.xyz)+clean*clean;
       specLumMean=(specLumMean-peak.w)+bounded;
       specLumM2=max(0.,specLumM2-peak.w*peak.w)+bounded*bounded;
       if(luma(curSpec4.rgb)>=peak.w*.999){
         curSpec4=vec4f(clean,curSpec4.w);
       }
    }
    specMean = specMean * invN;
  let specStd = sqrt(max(specM2 * invN - specMean * specMean, vec3<f32>(0.0)));
  specLumMean = specLumMean * invN;
  let specLumStd = sqrt(max(specLumM2 * invN - specLumMean * specLumMean, 0.0));

  let curDirectRaw = curDirectAO.rgb;
  let hasFreshR = curDirectRaw.r >= -0.5;
  let hasFreshG = curDirectRaw.g >= -0.5;
  let hasFreshB = curDirectRaw.b >= -0.5;
  let hasDirR = hasFreshR || dirRecCnt.r > 0.5;
  let hasDirG = hasFreshG || dirRecCnt.g > 0.5;
  let hasDirB = hasFreshB || dirRecCnt.b > 0.5;
  let curDirect = vec3<f32>(
    select(select(0.0, dirRecSum.r / max(dirRecCnt.r, 1.0), dirRecCnt.r > 0.5), max(curDirectRaw.r, 0.0), hasFreshR),
    select(select(0.0, dirRecSum.g / max(dirRecCnt.g, 1.0), dirRecCnt.g > 0.5), max(curDirectRaw.g, 0.0), hasFreshG),
    select(select(0.0, dirRecSum.b / max(dirRecCnt.b, 1.0), dirRecCnt.b > 0.5), max(curDirectRaw.b, 0.0), hasFreshB)
  );
  let hasFreshAO = curDirectAO.a >= 0.0;
  let curAO = select(select(1.0, aoNeighSum / max(aoNeighCnt, 1.0), aoNeighCnt > 0.5), curDirectAO.a, hasFreshAO);
  // Exclude the center sample from its own firefly limit.
  let indLumCeilBase = max(indNeighLumMean * 2.4 + indNeighLumStd * 2.5 + 0.10, 0.26);
  var curIndirect = select(
    min(curIndirectRaw, vec3<f32>(18.0)),
    clampLumaPreserving(curIndirectRaw, 0.0, indLumCeilBase),
    indNeighCnt >= 1.5
  );
  if (cosineSample) { curIndirect = curIndirectRaw; }
  if(noProposal && indNeighCnt>0.){curIndirect=max(curIndirectRaw,indMean);}

   var arcMean=specMean;
   if(useArc && peak.w<=upper){
     let center=(arcSamples.xyz+curSpec4.rgb)/(arcSamples.w+1.);

    let rayCoverage=1.-smoothstep(0.,.35,skyCount*invN);
    let arcConfidence=smoothstep(3.,7.,nCnt)*rayCoverage;

    // A pronounced reflected light source carries more detail than a
    // diffuse field. Use a soft shoulder across one stop of radiance.
    let structure=smoothstep(.65,1.65,peak.w);
  arcMean=mix(specMean,center,arcConfidence*structure*(1.-smoothstep(.2,.24,roughness)));
   }
  if(geom.w==0. && roughness>.33 && roughness<.70 && curSpec4.a>.001 && curSpec4.a<512. && (!gatherGloss || confidence>.001)){
     let correction=linkCorrection(tCoord,worldPos,worldNorm,roughness,planeThresh,gatherGloss);
     if(correction.a>.0){
       curSpec4=vec4f(mix(curSpec4.xyz,correction.xyz,correction.w),curSpec4.w);
       arcMean=mix(arcMean,correction.xyz,correction.w);
     }
   }
   let curHitDist = curSpec4.a;
  // V52 Specular Ray Reconstruction:
  //   - |hit| <= 0.001: transmissive glass. A positive key identifies
  //     a current-frame rough material from glassTrace.
  //   - curHitDist < -0.001: mirror carrying its physical hit distance in abs(curHitDist)
  //   - curHitDist >  0.001: glossy / brushed metal / dielectric specular with physical hit distance
  let isGlass = abs(curHitDist) <= 0.001;
  let isMirror = curHitDist < -0.001;
  let isGlassOrMirror = isGlass || isMirror;
  let curPhysHitDist = abs(curHitDist);

  // Exact Unjittered Screen Motion Vector Reprojection (motionUV == (0,0) when static!)
  var histDir = vec3<f32>(0.0);
  var histInd = vec3<f32>(0.0);
  var histSpec = vec3<f32>(0.0);
  var histHitDist = curHitDist;
  var histMom = vec4<f32>(0.0);
  var histW = 0.0;
  var motionPx = 0.0;
  var areaRatio = 1.0;
  let centerUV = (vec2<f32>(f32(tx), f32(ty)) + vec2<f32>(0.5)) / vec2<f32>(f32(traceW), f32(traceH));

  let resetHistory = (params.cfg.y & 1u) != 0u;
  let castChange=receiverMask(wp);
  let carry=select((params.cfg.y >> 1u) & 7u,7u,(castChange&8u)!=0u && !resetHistory);
  let keepVisibility=carry & ~castChange;
  let linked = (params.cfg.y & 16u) != 0u;
  let useDelta=qr_delta && (params.cfg.y&32u)!=0u;
  if (!resetHistory || keepVisibility != 0u || useDelta) {
    let curClip = params.curViewProj * vec4<f32>(worldPos, 1.0);
    let prevClip = params.prevViewProj * vec4<f32>(predPrevWP, 1.0);
    if (curClip.w > 0.001 && prevClip.w > 0.001) {
      let curNdc = curClip.xy / curClip.w;
      let prevNdc = prevClip.xy / prevClip.w;
      let curUV = vec2<f32>(curNdc.x * 0.5 + 0.5, 0.5 - curNdc.y * 0.5);
      let prevUVProj = vec2<f32>(prevNdc.x * 0.5 + 0.5, 0.5 - prevNdc.y * 0.5);
      let motionUV = prevUVProj - curUV;

      let prevUV = centerUV + motionUV;
      motionPx = length(motionUV * vec2<f32>(f32(traceW), f32(traceH)));
      let scale = min(1.0, curClip.w / prevClip.w);
      areaRatio = scale * scale;

      if (historyOnScreen(prevUV)) {
        var tap1Dir = vec3<f32>(0.0);
        var tap1Ind = vec3<f32>(0.0);
        var tap1Spec = vec3<f32>(0.0);
        var tap1HitDist = curHitDist;
        var tap1Mom = vec4<f32>(0.0);
        var hasTap1 = false;

        if (motionPx < 0.22) {
          let prevWP = textureLoad(prevWorldPosTex, fullCoord, 0);
          let oldSurface = textureLoad(prevGeomNormTex, fullCoord, 0);
          let pGeom = oldSurface.xyz;
          if (trackedSurface(geom.w,oldSurface.w,wp.w,prevWP.w) && prevWP.w > 0.5 && dot(pGeom, pGeom) > 0.05) {
            let delta = prevWP.xyz - predPrevWP;
            if (dot(geomNorm, pGeom) > 0.78 && abs(dot(delta, pGeom)) < planeThresh * 1.25 && length(delta) < footprint * 5.5) {
              tap1Dir = textureLoad(histDirectTex, tCoord, 0).rgb;
              tap1Ind = textureLoad(histIndirectTex, tCoord, 0).rgb;
              let hs4 = textureLoad(histSpecTex, tCoord, 0);
              tap1Spec = hs4.rgb;
              tap1HitDist = hs4.a;
              tap1Mom = textureLoad(histMomentsTex, tCoord, 0);
              hasTap1 = true;
            }
          }
        }

        if (motionPx < 0.01 && hasTap1) {
          histDir = tap1Dir;
          histInd = tap1Ind;
          histSpec = tap1Spec;
          histHitDist = tap1HitDist;
          histMom = tap1Mom;
          histW = 1.0;
        } else {
          // MOVING CAMERA OR ROTATING DYNAMIC OBJECT: Exact rigid-body 2x2 bilinear reprojection
          let pF = prevUV * vec2<f32>(f32(traceW), f32(traceH)) - vec2<f32>(0.5);
          let p0 = vec2<i32>(floor(pF));
          let frac = clamp(pF - vec2<f32>(p0), vec2<f32>(0.0), vec2<f32>(1.0));
          var hitDistAcc = 0.0;

          for (var dy = 0; dy <= 1; dy = dy + 1) {
            for (var dx = 0; dx <= 1; dx = dx + 1) {
              let tc = clamp(p0 + vec2<i32>(dx, dy), vec2<i32>(0), maxTC);
              let fc = vec2<i32>(min(tc.x * scaleDiv, fullW - 1), min(tc.y * scaleDiv, fullH - 1));
              let prevWP = textureLoad(prevWorldPosTex, fc, 0);
              if (prevWP.w < 0.5) { continue; }
              let oldSurface = textureLoad(prevGeomNormTex, fc, 0);
              let pGeom = oldSurface.xyz;
              if (!trackedSurface(geom.w,oldSurface.w,wp.w,prevWP.w) || dot(pGeom, pGeom) < 0.05) { continue; }

              let ndot = dot(geomNorm, pGeom);
              let delta = prevWP.xyz - predPrevWP;
              let planeDist = abs(dot(delta, pGeom));
              let eucDist = length(delta);

              if (ndot > 0.72 && planeDist < planeThresh * 1.35 && eucDist < footprint * 6.5) {
                let wx = select(1.0 - frac.x, frac.x, dx == 1);
                let wy = select(1.0 - frac.y, frac.y, dy == 1);
                let nW = pow(clamp(ndot, 0.0, 1.0), 4.0);
                let w = max(wx * wy, 0.005) * nW;
                histDir = histDir + textureLoad(histDirectTex, tc, 0).rgb * w;
                histInd = histInd + textureLoad(histIndirectTex, tc, 0).rgb * w;
                let hs4 = textureLoad(histSpecTex, tc, 0);
                histSpec = histSpec + hs4.rgb * w;
                hitDistAcc = hitDistAcc + hs4.a * w;
                histMom = histMom + textureLoad(histMomentsTex, tc, 0) * w;
                histW = histW + w;
              }
            }
          }
          if (histW > 0.01) {
            let invBW = 1.0 / histW;
            var bDir = histDir * invBW;
            var bInd = histInd * invBW;
            var bSpec = histSpec * invBW;
            var bHD = hitDistAcc * invBW;
            var bMom = histMom * invBW;
            if (hasTap1) {
              let bMix = smoothstep(0.01, 0.22, motionPx);
              bDir = mix(tap1Dir, bDir, bMix);
              bInd = mix(tap1Ind, bInd, bMix);
              bSpec = mix(tap1Spec, bSpec, bMix);
              bHD = mix(tap1HitDist, bHD, bMix);
              bMom = mix(tap1Mom, bMom, bMix);
            }
            histDir = bDir;
            histInd = bInd;
            histSpec = bSpec;
            histHitDist = bHD;
            histMom = bMom;
            histW = 1.0;
          } else if (hasTap1) {
            histDir = tap1Dir;
            histInd = tap1Ind;
            histSpec = tap1Spec;
            histHitDist = tap1HitDist;
            histMom = tap1Mom;
            histW = 1.0;
          }
        }

        // 3x3 Same-Surface Fallback for Halton-jittered diagonal contact creases & pebbled micro-relief!
        if (histW < 0.01) {
          let baseTC = clamp(vec2<i32>(floor(prevUV * vec2<f32>(f32(traceW), f32(traceH)))), vec2<i32>(0), maxTC);
          var bestDist = 1e9;
          var bestTC = baseTC;
          var found = false;

          for (var oy = -1; oy <= 1; oy = oy + 1) {
            for (var ox = -1; ox <= 1; ox = ox + 1) {
              if (ox == 0 && oy == 0) { continue; }
              let tc = clamp(baseTC + vec2<i32>(ox, oy), vec2<i32>(0), maxTC);
              let fc = vec2<i32>(min(tc.x * scaleDiv, fullW - 1), min(tc.y * scaleDiv, fullH - 1));
              let prevWP = textureLoad(prevWorldPosTex, fc, 0);
              if (prevWP.w < 0.5) { continue; }
              let oldSurface = textureLoad(prevGeomNormTex, fc, 0);
              let pGeom = oldSurface.xyz;
              if (!trackedSurface(geom.w,oldSurface.w,wp.w,prevWP.w) || dot(pGeom, pGeom) < 0.05) { continue; }
              let delta = prevWP.xyz - predPrevWP;
              let dist = length(delta);
              if (dot(geomNorm, pGeom) > 0.72 && abs(dot(delta, pGeom)) < planeThresh * 1.35 && dist < footprint * 6.5 && dist < bestDist) {
                bestDist = dist;
                bestTC = tc;
                found = true;
              }
            }
          }

          if (found) {
            histDir = textureLoad(histDirectTex, bestTC, 0).rgb;
            histInd = textureLoad(histIndirectTex, bestTC, 0).rgb;
            let hs4 = textureLoad(histSpecTex, bestTC, 0);
            histSpec = hs4.rgb;
            histHitDist = hs4.a;
            histMom = textureLoad(histMomentsTex, bestTC, 0);
            histW = 1.0;
          }
        }
      }
    }
  }

  // Only keep shadow visibility after an edit, and only when the emitter,
  // geometry, and surface sample all match. Never carry old irradiance.
  let validVis = keepVisibility != 0u && histW > 0.01;
  let oldVis = histDir / max(histW,0.01);
  let lastBounce=histInd/max(histW,0.01);
  let matched=histW>0.95;
  let priorAge=histMom.z/max(histW,0.01);
  if (resetHistory) {
    histW = 0.0;
    histMom = vec4f(0.0);
  }

  // V15.3 / v1.1 / V52.1 Roughness- & Motion-Adaptive Specular + Indirect Firefly Guard:
  let moveTPre = smoothstep(0.12, 2.2, motionPx);
  // Diffuse irradiance is view-independent. Clipping it a second time
  // merely because the camera moved biases a sunlit bounce toward black.
  // Keep the tighter guard for changes in the actual light transport.
  let reactivating = params.cfg.z != 0u || distance(predPrevWP, worldPos) > 1e-4;
  if (!cosineSample && reactivating && moveTPre > 0.05 && indNeighCnt >= 1.5) {
    let moveIndCeil = max(indNeighLumMean * mix(2.4, 1.65, moveTPre) + indNeighLumStd * mix(2.5, 1.55, moveTPre) + 0.07, 0.20);
    curIndirect = clampLumaPreserving(curIndirect, 0.0, moveIndCeil);
  }
  // Reuse the already loaded, same-surface neighbors to suppress checkerboard
  // GI noise on continuous matte surfaces. Avoid silhouettes and neighborhoods
  // dominated by a single bright sample. The full-resolution albedo, shadow
  // visibility and specular radiance stay out of this irradiance-only filter.
  let matteInterior = matteSurface * smoothstep(4.0, 8.0, indNeighCnt);
  let relativeSpread = indNeighLumStd / max(indNeighLumMean, 0.001);
  // The diffuse light under an HDR reflection has the same low bandwidth
  // as a matte bounce. Reuse only the plane-tested interior of a static
  // surface. Leave glass, scattering materials and lighting changes alone.
  let diffuseBase = params.reflections.z > 0.5 && roughness > 0.12 && geom.w == 0.0 &&
                    !isGlassOrMirror && params.cfg.z == 0u;
  let interior = select(matteInterior, smoothstep(5.0, 8.0, indNeighCnt), diffuseBase);
  let spatialTrust = interior * (1.0 - smoothstep(1.35, 2.35, relativeSpread));
  let strength = select(mix(0.30, 0.48, moveTPre), 0.82, diffuseBase);
  curIndirect = mix(curIndirect, indMean, spatialTrust * strength);

    if(cosineSample && !knownField && !isGlassOrMirror && scaleDiv>1 && reedW>.12 && reedW<5.8){
       let ray=reedQ.xy;
       let cross=abs(reedQ.z);
       // Prefer the diagonal when its variance exceeds either axial variance.
       let slope=select(-1,1,reedQ.z>=0.);
       let axis=select(select(vec2i(0,1),vec2i(1,0),ray.x>=ray.y),
                       vec2i(1,slope),2.*cross>abs(ray.x-ray.y));
       let trust=1.-smoothstep(3.2,5.8,reedW);
       var w0=trust;
       for(var i=2;i<=5;i++){
         let span=axis*i;
         let u=vec2f(span);
         var z=vec2f(0.);
         var value=array<vec3f,2>();
         for(var side=0;side<2;side++){
           let at=tCoord+select(-span,span,side==1);
           if(any(at<vec2i(0))||any(at>maxTC)){continue;}
           let q=min(at*scaleDiv,vec2i(fullW-1,fullH-1));
           let donor=textureLoad(geomNormTex,q,0);
           if(geom.w!=donor.w || dot(geomNorm,donor.xyz)<.937){continue;}
           let p=textureLoad(worldPosTex,q,0);
           let path=p.xyz-worldPos;
           let plane=max(abs(dot(geomNorm,path)),abs(dot(donor.xyz,path)));
           if(p.w<.5 || plane>min(.006,planeThresh) || dot(path,path)>camDist*camDist*.0025){continue;}
           let v=textureLoad(rawIndirectTex,at,0);
           if(v.a<0. || v.a==7.){continue;}
           z[side]=smoothstep(.937,.995,dot(geomNorm,donor.xyz))*w0;
           value[side]=v.rgb;
         }

         let s=value[1]*z.y+value[0]*z.x;
         let d=value[1]*z.y-value[0]*z.x;
         let sumW=z.x+z.y;
         reedSum+=s;
         reedW+=sumW;
         reedM+=u*(z.y-z.x);
         reedQ+=u.xyx*u.xyy*sumW;
         reedX+=d*u.x;
         reedY+=d*u.y;
         w0*=.76;
         if(sumW<=.001){break;}
       }
    }
if(cosineSample && !knownField && !isGlassOrMirror && reedW>.001){
      let inv=1./(1.+reedW);
      var est=(reedSum+curIndirectRaw)*inv;
      // Weighted plane regression. Ridge prevents extrapolating an unsupported
      // slope out of a narrow strip, even if all valid taps are on one side.
      let center=reedM*inv;
      let cov=reedQ*inv-center.xyx*center.xyy+vec3f(.14,.14,0.);
      let beta=(cov.yx*center-cov.z*center.yx)/max(.001,cov.x*cov.y-cov.z*cov.z);
      est-=beta.x*(reedX*inv-center.x*est)+beta.y*(reedY*inv-center.y*est);
      let blend=.96*smoothstep(0.,1.8,reedW);
      curIndirect=mix(curIndirect,est,blend);
    }

  // Bootstrap diffuse irradiance wherever reprojection has little support.
  // This includes cuts, new objects and the leading edge of a turn. Use the
  // projected footprint for lateral reach and a separate thin plane test.
  // The roughness of the specular lobe does not control diffuse bandwidth.
  // A distant sample projected onto a larger area has less support per
  // pixel. Discount its age as it expands, preserving pure lateral pans.
  histMom.z *= areaRatio;
  // A transported hit carries radiance from its original light position.
  // On a glide use the current spatial observation, then keep its age
  // short until the emitter stops. Camera-only motion retains full age.
  // A receiver can stay perfectly still while its blocker moves. Only a
  // ray cone crossing the swept bound needs single-frame visibility.
  let movingSource = qr_follow && linked && params.cfg.z==2u &&
    ((params.cfg.y&64u)==0u || (castChange&7u)!=0u);
  // Keep a short, reprojected estimate only on the moving receiver itself.
  // The newly exposed background and the moving shadow have zero motion
  // slots and keep their existing immediate response.
  let movingSurface=(params.cfg.y&64u)!=0u && !resetHistory && geom.w>.5 &&
      fract(wp.w)*32.==geom.w && !isGlassOrMirror && motionPx>.01;
  var carried=vec4f(0.);
  let contacts=(params.cfg.y>>20u)&15u;
  if(contacts!=0u && matched && !isGlassOrMirror && geom.w>=0. && rawIrrad.w>=0. &&
     distance(predPrevWP,worldPos)<.0001 && dot(geomNorm,worldNorm)>.95){
    carried=contactHistory(worldPos,geomNorm,geom.w,wp.w,contacts,planeThresh,footprint*6.);
  }
  // The field-change fallback compares a stationary world point with
  // itself. Applying it after a supported displacement would account for
  // the same moving blocker twice. Retain it on weak matches and reveals.
  let samePoint=carried.w<=.5;
  let newBounce=samePoint && !movingSurface && qr_responseField && (castChange&96u)!=0u && rawIrrad.w>=0.0 && !isGlassOrMirror;
  let localDrift=samePoint && qr_fieldCarry && (castChange&64u)!=0u;

  // A moving shadow still gets the current visibility sample. Do not
  // treat all of its diffuse receivers as newly exposed on every frame.
  let relaySweep=(params.cfg.y&65536u)!=0u;
  let gentleSweep=((params.cfg.y&32768u)!=0u || relaySweep) && movingSource &&
      !isGlassOrMirror && !resetHistory && !newBounce;
  let oldLength = select(histMom.z / max(histW, 0.01),0.0,(movingSource && !gentleSweep && !movingSurface) ||
                         (newBounce && (!localDrift || qr_driftCorrection)));
  let arc = select(0.0,smoothstep(0.00015,0.0035,localBend),qr_lobe || qr_surface || qr_shape);
  var seam = vec2f(0.0);
  if((qr_support || qr_surface || qr_shape) && oldLength<12.0 && !isGlassOrMirror && rawIrrad.w>=0.0){
    // Detect nearby geometry extending above the receiver plane. The
    // vector points across the seam in screen space. A silhouette with a
    // distant background must not count as a contact.
    let reach=6;
    let near=camDist*f32(reach)/f32(traceH);
    for(var d=0;d<4;d++){
      let step=vec2i(select(0,1,(d&1)==0),d&1)*select(-1,1,d<2);
      let at=clamp(fullCoord+step*reach*scaleDiv,vec2i(0),vec2i(fullW,fullH)-1);
      let p=textureLoad(worldPosTex,at,0);
      let delta=p.xyz-worldPos;
      let height=dot(geomNorm,delta);
      let rising=smoothstep(0.06,0.30,height/near);
      let depthGate=1.0-smoothstep(1.6,3.8,length(delta)/near);
      if(p.w>0.5){seam+=vec2f(step)*(rising*depthGate);}
    }
    seam/=max(1.0,length(seam));
  }
  let opening = select(1.,0.,knownField)*(1.0 - smoothstep(3.0, 12.0, oldLength)) * smoothstep(3.0, 7.0, indNeighCnt);
  var fitWeight = 0.0;
  if ((qr_candidate || qr_combined) && linked && opening>0.0 && rawIrrad.w>=0.0 &&
      geom.w>=0.0 && !isGlassOrMirror && dot(geomNorm,worldNorm)>0.965) {
    let fit=reconstructPlane(worldPos,geom,vec2f(tCoord),camDist*40.0/f32(traceH));
    fitWeight = fit.w * opening;
    curIndirect = mix(curIndirect,fit.xyz,fitWeight*0.975);
  }
  if (!qr_noWide && fitWeight < 0.60 && opening > 0.0 && rawIrrad.w >= 0.0 && !isGlassOrMirror) {
    let radius = max(footprint * 8.0, camDist * 36.0 / f32(traceH));
    var acc = vec3<f32>(0.0);
    var mass = 0.0;
    var bits = (tx * 1664525u + ty * 2654435761u + params.cfg.w * 2246822519u);
    bits = ((bits >> 16u) ^ bits) * 0x7feb352du;
    bits ^= bits >> 16u;
    let angle = f32(bits & 1023u) * 0.006135923;
    var offset = vec2<f32>(cos(angle), sin(angle));
    // Successive points rotate by the golden angle to avoid directional streaks.
    for (var j = 0u; j < 12u; j++) {
      var sampleOffset=offset*(4.0+f32(j)*1.95)*clamp(f32(fullH)/970.,.42,1.);
      // Reduced variance makes a smaller bootstrap disk a plausible trade.
      // Keep the normal and plane tests, tap count and lighting energy fixed.
      if(qr_fieldFocus && cosineSample){sampleOffset*=0.58;}
      if(qr_reach){sampleOffset/=f32(scaleDiv);}
      if(qr_support || qr_surface || qr_shape){
        // Compress support across a corner but retain samples along it.
        sampleOffset-=0.92*seam*dot(seam,sampleOffset);
        if(qr_shape && !qr_trackDetail){
          // Motion reveals a biased one-sided sample set at a seam. Fill
          // along its tangent, keeping the same radial sample count.
          let along=vec2f(-seam.y,seam.x);
          sampleOffset=mix(sampleOffset,along*(2.0+f32(j>>1u)*1.7)*select(1.0,-1.0,(j&1u)==0u),dot(seam,seam));
        }
      }
      if(qr_lobe || qr_surface || qr_shape){
        // Most long offsets on a convex object fail the plane test. Fit
        // the sample disk to the local bend instead of dropping the entire
        // estimate as the visible facets change.
        let onCurve=select(arc,arc*(1.0-length(seam)),qr_trackDetail);
        sampleOffset=mix(sampleOffset,offset*(1.8+f32(j)*0.46),onCurve);
      }
      let tc = tCoord + vec2<i32>(round(sampleOffset));
      offset = vec2<f32>(-0.737369 * offset.x - 0.67549 * offset.y, 0.67549 * offset.x - 0.737369 * offset.y);
      if (any(tc < vec2<i32>(0)) || any(tc >= vec2<i32>(i32(traceW), i32(traceH)))) { continue; }
      let f = tc * scaleDiv;
      let p = textureLoad(worldPosTex, f, 0);
      let n = textureLoad(geomNormTex, f, 0);
      let d = p.xyz - worldPos;
      if (p.w < 0.5 || n.w != geom.w || dot(geomNorm, n.xyz) < 0.96 ||
          max(abs(dot(d, geomNorm)), abs(dot(d, n.xyz))) > planeThresh || dot(d, d) > radius * radius) { continue; }
      let val = textureLoad(rawIndirectTex, tc, 0);
      if(qr_missingSupport && val.w==7.0){continue;}
      acc += select(clampLumaPreserving(val.rgb, 0.0, 8.0), val.rgb, cosineSample);
      mass += 1.0;
    }
    if (mass >= 4.0) {
      let blend = opening * smoothstep(2.0, 7.0, mass) * (1.0-fitWeight);
      curIndirect = mix(curIndirect, acc / mass, blend * 0.84);
    }
  }

  // Only fresh observations increase the sample count. Under broad sky
  // lighting mature pixels can skip the hash and receiver reads altogether.
  let localValid=cosineSample && !knownField && !isGlassOrMirror;
  if(localValid && oldLength<8.){
    let reach=i32(round(max(5.,f32(fullH)*.024)));
    let offsets=array<vec2i,8>(vec2i(1,0),vec2i(0,1),vec2i(-1,0),vec2i(0,-1),
      vec2i(1,1),vec2i(-1,1),vec2i(1,-1),vec2i(-1,-1));
    for(var s=0u;s<8u;s++){
      let at=fullCoord+reach*offsets[s];
      if(any(at<vec2i(0))||any(at>=vec2i(fullW,fullH))){continue;}
      let p=textureLoad(worldPosTex,at,0);
      if(p.w>.5){
        let height=localRise(p.xyz-worldPos,geomNorm,camDist);
        if(height>0.){
          let opp=textureLoad(geomNormTex,at,0).xyz;
          skyline+=height*facingGap(geomNorm,opp);
        }
      }
    }
  }
  let localEvidence=select(0.,smoothstep(.18,2.08,skyline+supportRise*.66),localValid);
  // Use the support and age from geometric reprojection, before
  // oldLength gets reset for a lighting update. Do not reuse the old
  // color here. Current surface rays continue to respond to changes.
  let reprojectedSamples=histMom.z/max(histW,.01);
  let priorMatchSupport=smoothstep(.22,.94,histW);
  let freshSampleSupport=smoothstep(1.,5.,indNeighCnt);
  let canUseAge=!resetHistory && !newBounce && !noProposal;
  let sampleAge=select(0.,min(6.,reprojectedSamples)*priorMatchSupport*freshSampleSupport,canUseAge);
  let broadArea=(params.cfg.y&(1u<<17u))!=0u;
  let concentratedArea=(params.cfg.y&(1u<<24u))!=0u;
  let panelSource=broadArea || concentratedArea;
  if (!knownField && !qr_noSeed && (oldLength < 8.0 || qr_field || panelSource) && params.world.x > 0.0 && params.world.z > 0.001 &&
      (geom.w == 0.0 || ((params.cfg.y&524288u)!=0u && geom.w>=1. && geom.w<16.)) && !isGlassOrMirror && rawIrrad.w >= 0.0 &&
      roughness > 0.18 && dot(geomNorm,worldNorm) > 0.965) {
    let prior = worldSeed(worldPos,geomNorm,localEvidence,u32(max(owner,geom.w)));
    let initialWeight = select(prior.w * 0.75 * (1.0 - smoothstep(0.0,8.0,oldLength)) * (1.0-fitWeight) * (1.0-length(seam)),1.0,qr_field && prior.w>0.0);
    // The local grid is a sparse proposal. Once a rigid surface has
    // accumulated several supported observations, favor those rays even
    // if light motion shortened the diffuse history. A newly visible
    // point still starts with its full receiver estimate.
    let fieldAge=max(oldLength,select(0.,min(8.,sampleAge*2.5),owner>0.));
    // A run of misses can erase a panel's bounce even on a flat receiver.
    // Keep part of the current world estimate as the screen samples mature.
    // Both the estimate and its confidence still update on every relight.
    let sedgeWeight=1.-select(1.,.25,panelSource)*smoothstep(0.,8.,fieldAge);
    let amount=prior.w*sedgeWeight*.92;
    let estimate=max(0.,luma(prior.xyz));
      let observation=max(0.,indNeighLumMean);
      let scaleErr=indNeighLumStd*inverseSqrt(max(1.,indNeighCnt-1.));
      let width=.004+.075*observation+scaleErr;
      let gap=max(0.,observation-estimate);
      let confidence=smoothstep(2.5,5.5,indNeighCnt)*select(1.,0.,noProposal);
      let conflict=smoothstep(2.3,4.5,gap/width)*confidence;
      let collapse=smoothstep(.3,.65,gap/max(.005,observation));
      // Inputs available at the diffuse reconstruction stage. The last four
// depend only on geometry and scene support. All signals are bounded.
let sedgeMix=amount*smoothstep(.015,.40,transportConfidence);
let sedgeRay=luma(curIndirect);
let sedgeLevel=max(.008,abs(sedgeRay)+estimate);
let sa=clamp(vec4f(
    (sedgeRay-estimate)/sedgeLevel,
    (luma(curIndirectRaw)-estimate)/sedgeLevel,
    (observation-estimate)/sedgeLevel,
    indNeighLumStd/sedgeLevel),vec4f(-1.5),vec4f(1.5));
let sb=vec4f(prior.w,transportConfidence,sedgeMix,indNeighCnt*.125);
let sc=clamp(vec4f(
    (luma(reedSum)/max(.01,reedW)-estimate)/sedgeLevel,
    reedW*.15,localEvidence,length(seam)),vec4f(-1.5),vec4f(1.5));
let sd=vec4f(arc,roughness,saturate(dot(geomNorm,worldNorm)),saturate(supportRise));
var sgY0=1.897990145e-2;
var sgY1=-5.299070850e-3;
{var z=vec4f(-2.616268396e-2,-3.049960136e-1,-2.543767393e-1,-8.382107317e-2);
z+=mat4x4f(vec4f(1.059652027e-2,-9.705522656e-2,1.010591462e-1,1.233176962e-1),vec4f(1.750154644e-1,-9.747438878e-2,4.704791903e-1,5.102704763e-1),vec4f(2.894274890e-1,-2.238404155e-1,4.950087667e-1,5.440967679e-1),vec4f(-5.855123401e-1,-2.597178519e-1,-4.678295255e-1,-8.241097331e-1))*sa;
z+=mat4x4f(vec4f(1.227833107e-1,-7.018817961e-2,1.095152199e-1,-4.051245283e-3),vec4f(5.964104086e-2,-3.016679883e-1,1.237094700e-1,4.557561129e-3),vec4f(1.246153042e-1,-2.964971364e-1,1.886392832e-1,4.262065981e-3),vec4f(7.177849114e-2,1.513675321e-3,3.606387600e-2,-6.405466050e-2))*sb;
z+=mat4x4f(vec4f(1.705916822e-1,-2.251347303e-1,2.331428379e-1,7.355376482e-1),vec4f(6.877453416e-4,1.403500326e-2,1.286866516e-1,1.783325225e-1),vec4f(-2.919887304e-1,-2.596341372e-1,4.731793404e-1,-2.130186409e-1),vec4f(8.421823978e-1,1.481600702e-1,4.720743597e-1,6.384374499e-1))*sc;
z+=mat4x4f(vec4f(-1.093926504e-1,4.476177320e-2,-1.461044997e-1,-1.564859599e-1),vec4f(-4.392099380e-1,-7.267613709e-2,-3.199985623e-1,-1.769972146e-1),vec4f(-3.247637302e-2,9.208416194e-2,-4.659964517e-2,3.480163636e-3),vec4f(-8.631613851e-1,-1.898767054e-1,1.049949378e-1,-2.387973666e-1))*sd;
sgY0+=dot(max(z,vec4f(0.)),vec4f(-1.033935547e-1,6.487187347e-4,-7.373701036e-2,-1.017495915e-1));
sgY1+=dot(max(z,vec4f(0.)),vec4f(-3.320288379e-3,-1.210039249e-3,1.027167673e-4,-3.907306120e-3));
}
{var z=vec4f(-3.326283693e-1,1.343426257e-1,-2.099873871e-1,1.024801433e-1);
z+=mat4x4f(vec4f(3.885714710e-2,-7.712026238e-1,2.327597588e-1,8.900927007e-2),vec4f(3.404673189e-2,-9.271439314e-1,1.389548033e-1,-1.118771732e-2),vec4f(3.322498407e-3,-2.629136741e-1,5.204954371e-2,1.454506963e-1),vec4f(7.950614393e-2,3.138109744e-1,1.403944287e-2,-1.604536176e-1))*sa;
z+=mat4x4f(vec4f(-2.737563550e-1,-2.344808728e-1,-1.654238850e-1,-3.117727637e-1),vec4f(-6.351884454e-2,1.142573357e-1,-9.352933266e-4,-1.287305504e-1),vec4f(-5.742507055e-3,-4.889481366e-1,-7.360099256e-2,-1.371569037e-1),vec4f(-1.353036147e-2,8.638615161e-2,-2.621912658e-1,-1.220214460e-2))*sb;
z+=mat4x4f(vec4f(2.217357010e-1,-7.546079755e-1,-9.445881844e-2,-1.012765616e-2),vec4f(1.284852773e-1,2.509371191e-2,-6.417085230e-2,-7.397890836e-2),vec4f(-1.689670235e-1,5.249139071e-1,-6.768583506e-2,-9.513787925e-2),vec4f(-1.670722812e-1,-2.239256948e-1,-3.528222442e-1,-2.548891604e-1))*sc;
z+=mat4x4f(vec4f(-1.482853591e-1,1.280822903e-1,-1.888754219e-1,-2.537535429e-1),vec4f(-2.054402232e-1,-1.160560697e-1,-4.544594884e-2,-1.433297247e-1),vec4f(-2.047788054e-1,-2.548858225e-1,2.117377333e-2,-1.252836436e-1),vec4f(-2.727715969e-1,-1.249697685e+0,-1.987634040e-2,-2.068328671e-2))*sd;
sgY0+=dot(max(z,vec4f(0.)),vec4f(2.451450750e-2,9.202948213e-2,3.311452270e-2,1.958736964e-2));
sgY1+=dot(max(z,vec4f(0.)),vec4f(3.548913402e-3,-2.427238040e-3,-1.761271385e-3,-3.922634292e-3));
}
let sgGate=sedgeWeight*saturate(prior.w*4.);

let extra=max(0.,estimate-sedgeRay);
let support=smoothstep(1.,6.,reedW);
let noise=scaleErr+0.08*(sedgeRay+observation)+.003;
let mismatch=extra/noise;
let limit=1./(1.+mismatch*mismatch);
// A dark observation may just have missed a softbox. Short first-hit
// distances on several same-surface rays also indicate a nearby blocker.
// Use the distances already gathered for AO to reduce the weight of a
// bright cache entry. A single ray or a missing observation cannot do so.
let shortHits=smoothstep(1.,3.,aoNeighCnt)*
    (1.-smoothstep(.12,.61,aoNeighSum/max(1.,aoNeighCnt)));
let contactTrust=.55*shortHits*smoothstep(1.,3.,mismatch);
var evidence=select(contactTrust,1.,broadArea);
// For a concentrated environment, the earlier brightness of a matching
// surface can confirm conflicting receivers. Only reuse confidence here.
if(concentratedArea && matched && !resetHistory){
    let history=luma(histInd)/max(.01,histW);
    let prevGap=(estimate-history)/(.004+.10*estimate+.35*scaleErr);
    let variation=smoothstep(.08,.30,patchMoments.z);
    // Keep current contact evidence when the first history sample arrives.
    // Replacing it here can brighten a contact again on the second draw.
    evidence=max(evidence,variation*priorMatchSupport*smoothstep(1.5,3.5,min(mismatch,prevGap)));
}
let reliability=select(1.,mix(1.,limit,(.4+.6*support)*evidence),!cosineSample && !noProposal);

// On a broad sky, several consistent cosine samples on this surface
// can already localize the bounce better than the sparse world cache.
// Keep the original prior at reveals with poor support, across high
// variance, or where a ray may have missed a concentrated light.
let rayConfidence=select(0.,confidence*(1.-smoothstep(.36,1.1,relativeSpread)),cosineSample);
// Under broad illumination, trust consistent fresh rays more when the
// prior exceeds them by more than the neighborhood's sampling error.
let rayTrust=.52+.35*smoothstep(.4,1.8,mismatch);
// Rectangular lights use the current world estimate through a glide.
// Attenuating it a second time during motion changes the mix on release.
let freshWeight=(1.-rayTrust*rayConfidence)*reliability*(select(1.,1./(1.+.65*sampleAge),movingSource && !panelSource));
curIndirect=mix(curIndirect,prior.xyz,freshWeight*saturate(sedgeMix+sgGate*clamp(sgY0,-.45,.45)));
curIndirect*=1.+freshWeight*sgGate*clamp(sgY1,-.076,.076);

  }
  // Never count a missing proposal as black. Keep only the reprojected
  // same-surface estimate and let the next fresh observation replace it.
  if(noProposal && matched && !resetHistory && !isGlassOrMirror && !newBounce){
    let w=select(.20,.86,indNeighCnt<1.5);
    curIndirect=mix(curIndirect,max(curIndirectRaw,lastBounce),w);
  }

  // New visibility, reflections and reservoirs must still start fresh. Only
  // carry the diffuse residual on a matched, mature, supported matte patch.
  var correctedAge=0.0;
  if(useDelta && rawIrrad.w>=0.0 && matched && priorAge>=4.0 && motionPx<0.01 &&
     geom.w>=0.0 && roughness>0.25 && !isGlassOrMirror && dot(worldNorm,geomNorm)>0.97){
    let diff=relightingDelta(worldPos,geomNorm,max(owner,geom.w));
    let estimate=max(vec3f(0.0),lastBounce+diff.xyz);
    let guard=1.0-smoothstep(0.25,0.85,abs(luma(estimate-curIndirect))/max(0.025,luma(curIndirect)));
    let agreement=guard*diff.w;
    curIndirect=mix(curIndirect,estimate,agreement*0.83);
    correctedAge=agreement*2.0;
  }

  // Estimate variance from the same sample actually fed to temporal history.
  let curIndLum = luma(curIndirect);
  let curMoments = vec2<f32>(curIndLum, curIndLum * curIndLum);

  let glossyStaticLim = max(specLumMean * 4.5 + specLumStd * 5.0 + 3.0, 10.0);
  let satinStaticLim = specLumMean * 2.8 + specLumStd * 3.2 + 0.45;
  let roughStaticLim = specLumMean * 2.2 + specLumStd * 2.4 + 0.35;
  let midSpecLim = mix(glossyStaticLim, satinStaticLim, smoothstep(0.24, 0.44, roughness));
  let staticSpecLimit = mix(midSpecLim, roughStaticLim, smoothstep(0.44, 0.65, roughness));
  let movingSpecLimit = select(
    specLumMean + specLumStd * 2.2 + 0.35,
    specLumMean + specLumStd * 3.5 + 0.65,
    roughness <= 0.14
  );
  let specFireflyLimit = mix(staticSpecLimit, movingSpecLimit, moveTPre);
  var curSpec = select(
    clampLumaPreserving(curSpec4.rgb, 0.0, specFireflyLimit),
    clampLumaPreserving(curSpec4.rgb, 0.0, 48.0),
    isGlassOrMirror
  );

  // A single tinted path can have high channel energy at modest luma.
  // Use the other pixels on the same surface to validate it before history.
  // Ignore modest deviations and scale all channels together to preserve hue.
  if (trackedGlass && glassNeighbors >= 3u) {
    let excess = curSpec / (peakNeighbor * 5.0 + 0.85);
    let reject = smoothstep(1.0, 3.0, max(excess.r, max(excess.g, excess.b)));
    if (reject > 0.0) {
      let ratio = curSpec / (peakNeighbor * 1.6 + 0.06);
      let scale = max(1.0, max(ratio.r, max(ratio.g, ratio.b)));
      curSpec *= mix(1.0, 1.0 / scale, reject);
    }
  }

  var outDir = curDirect;
  var observationWeight=1.0;
  if (linked && histW <= 0.01) {
    // One binary sample cannot guide an edge-stopping visibility filter.
    // Give its first pass the same-surface binomial mean and sample count.
    let mean = vec3f(dirMeanR,dirMeanG,dirMeanB);
    outDir = mix(curDirect, mean, smoothstep(vec3f(1.0), vec3f(5.0), dirCnt3) * 0.88);
    if (validVis) {
      let keep = (vec3u(keepVisibility) & vec3u(1u,2u,4u)) != vec3u(0u);
      outDir = select(outDir, mix(oldVis,outDir,0.06), keep);
    }
  }
  var outInd = curIndirect;
  var outSpec = curSpec;
  var sparseGloss = 0.;
  var outHitDist = curHitDist;
  var outMom = curMoments;
  var outHistLen = 1.0+correctedAge;
  var outAO = curAO;
  var effDirLen = 1.0;

  if (histW > 0.01) {
    let invW = 1.0 / histW;
    let prevD = histDir * invW;
    var prevI = histInd * invW;
    var prevS = histSpec * invW;
    var prevM = histMom * invW;
    if(carried.w>0.){
      // Shift both moments by the predicted change. This adds no sample
      // and preserves the variance used to guide spatial reconstruction.
      let before=luma(prevI);
      prevI=mix(prevI,carried.xyz,carried.w);
      let d=luma(prevI)-before;
      prevM=vec4f(prevM.x+d,prevM.y+d*(2.*prevM.x+d),prevM.zw);
    }
    var follows=0.;
    let steadyReceiver=(params.cfg.y&262144u)!=0u && movingSource && matched && !resetHistory &&
       !newBounce && !isGlassOrMirror && motionPx<.5 && geom.w==0. && roughness>.25;
    if(steadyReceiver && cosineSample && !noProposal && params.world.x>0. && params.world.z>.001 &&
       dot(geomNorm,worldNorm)>.97){
       let transport=relightingDelta(worldPos,geomNorm,owner);
       let scale=.006+.08*(length(prevI)+length(indMean))+.4*length(indStd);
       let pending=max(vec3f(0.),prevI+transport.xyz);
       let error=length(pending-indMean);
       let agreement=1.-smoothstep(1.5,3.5,error/scale);
       follows=agreement*transport.w*(1.-smoothstep(.02,.5,motionPx));
       // Move the color immediately when the local change is coherent.
       // The faster moment recovers persistent shifts beyond the RGB cap.
       let slope=length(transport.xyz);
       let cap=.0011+.018*length(prevI);
       let velocity=clamp(prevM.x-luma(prevI),-cap,cap);
       let trendShare=prevI*(velocity/max(.008,luma(prevI)));
       let next=max(vec3f(0.),prevI+follows*((pending-prevI)*min(1.,cap/max(.00001,slope))+.10*trendShare));
       let d=luma(pending-prevI)*follows;
       // Change only the mean. A deterministic shift adds no variance.
       prevM=vec4f(prevM.x+d,prevM.y+d*(2.*prevM.x+d),prevM.zw);
       prevI=next;
    }

    // V52 NVIDIA NRD Virtual Hit-Point Specular Motion Reprojection (NOW ALSO WORKS ON OPTICAL MIRRORS!):
    // Reprojects virtual reflected hit point behind surface with hit-distance consistency gating so
    // chrome/mirror/enamel reflections glide parallax-free without smearing across depth discontinuities!
    if (!resetHistory && motionPx > 0.15 && !isGlass && roughness < 0.40 && curPhysHitDist > 0.03 && curPhysHitDist < 30.0) {
      let toCam = params.cameraPos.xyz - worldPos;
      let viewDir = normalize(select(vec3<f32>(0.0, 0.0, 1.0), toCam, dot(toCam, toCam) > 1e-10));
      let virtPos = worldPos - viewDir * min(curPhysHitDist, 12.0);
      let curVirtClip = params.curViewProj * vec4<f32>(virtPos, 1.0);
      let prevVirtClip = params.prevViewProj * vec4<f32>(virtPos, 1.0);
      if (curVirtClip.w > 0.001 && prevVirtClip.w > 0.001) {
        let curVirtNdc = curVirtClip.xy / curVirtClip.w;
        let prevVirtNdc = prevVirtClip.xy / prevVirtClip.w;
        let curVirtUV = vec2<f32>(curVirtNdc.x * 0.5 + 0.5, 0.5 - curVirtNdc.y * 0.5);
        let prevVirtUV = vec2<f32>(prevVirtNdc.x * 0.5 + 0.5, 0.5 - prevVirtNdc.y * 0.5);
        let virtMotionUV = prevVirtUV - curVirtUV;
        let prevSpecUV = centerUV + virtMotionUV;
        if (historyOnScreen(prevSpecUV)) {
          let spF = prevSpecUV * vec2<f32>(f32(traceW), f32(traceH)) - vec2<f32>(0.5);
          let sp0 = vec2<i32>(floor(spF));
          let sFrac = clamp(spF - vec2<f32>(sp0), vec2<f32>(0.0), vec2<f32>(1.0));
          var specVirtAcc = vec3<f32>(0.0);
          var specVirtW = 0.0;
          for (var sdy = 0; sdy <= 1; sdy = sdy + 1) {
            for (var sdx = 0; sdx <= 1; sdx = sdx + 1) {
              let stc = clamp(sp0 + vec2<i32>(sdx, sdy), vec2<i32>(0), maxTC);
              let sfc = vec2<i32>(min(stc.x * scaleDiv, fullW - 1), min(stc.y * scaleDiv, fullH - 1));
              let prevWP = textureLoad(prevWorldPosTex, sfc, 0);
              if (prevWP.w < 0.5) { continue; }
              let pGeom = textureLoad(prevGeomNormTex, sfc, 0).xyz;
              if (dot(pGeom, pGeom) < 0.05) { continue; }
              let gNdot = dot(geomNorm, pGeom);
              let planeDist = abs(dot(prevWP.xyz - predPrevWP, pGeom));
              if (gNdot > 0.72 && planeDist < planeThresh * 2.5) {
                let shs4 = textureLoad(histSpecTex, stc, 0);
                let tapPhysHit = abs(shs4.a);
                let hitRelDiff = abs(tapPhysHit - curPhysHitDist) / max(max(tapPhysHit, curPhysHitDist), 0.25);
                if (tapPhysHit > 0.001 && hitRelDiff < 0.75) {
                  let swx = select(1.0 - sFrac.x, sFrac.x, sdx == 1);
                  let swy = select(1.0 - sFrac.y, sFrac.y, sdy == 1);
                  let hitW = exp(-hitRelDiff * 2.0);
                  let sw = max(swx * swy, 0.005) * pow(clamp(gNdot, 0.0, 1.0), 4.0) * hitW;
                  specVirtAcc = specVirtAcc + shs4.rgb * sw;
                  specVirtW = specVirtW + sw;
                }
              }
            }
          }
          if (specVirtW > 0.05) {
            let virtSpec = specVirtAcc / specVirtW;
            let virtBlend = 1.0 - smoothstep(0.10, 0.40, roughness);
            prevS = mix(prevS, virtSpec, virtBlend);
          }
        }
      }
    }

    let maxHist = params.tuning.w;
    let lightStep = params.cfg.z == 1u;
    let lightGlide = params.cfg.z == 2u;
    var ageLimit=select(14.0,1.5,movingSource);
    if((qr_local||qr_retain)&&movingSource){
      // Local light change measured on the same spatially reconstructed
      // irradiance as the temporal input, independent of albedo and exposure.
      let rel=length(curIndirect-prevI)/max(length(prevI)+length(curIndirect),0.045);
      ageLimit=mix(9.0,1.5,smoothstep(0.045,0.24,rel));
    }
    if(gentleSweep){ageLimit=select(5.0,6.0,relaySweep);}
    if(movingSurface){ageLimit=4.;}
    let prevLen = select(select(prevM.b, min(prevM.b, ageLimit), lightGlide), min(prevM.b, 2.0), lightStep);
    outHistLen = min(prevLen + 1.0, maxHist);

    // Smooth camera-motion factor: static = 0.0 (silky 48-frame convergence), orbiting -> 1.0 (zero-lag tracking!)
    let moveT = smoothstep(0.12, 2.2, motionPx);

    // Split direct-shadow vs indirect-GI temporal reactivity:
    //   - Indirect GI stays silky & boil-free during smooth scroll/sun glide (alpha ~0.11, M<=14!)
    //   - Direct soft shadows track moving gobos smoothly & shimmer-free (alpha ~0.28 + 4-tap Vogel disk + 3x3 clamp!)
    let minAlphaInd = select(select(params.tuning.x, max(params.tuning.x, 0.11), lightGlide), max(params.tuning.x, 0.42), lightStep);
    let effMinAlphaInd = mix(minAlphaInd, max(minAlphaInd, 0.15), moveT);
    // Smooth diffuse bounce light for longer on reprojected matte interiors.
    // A lighting change, history mismatch or silhouette restores normal response.
    // Direct visibility and the glossy lobes keep their own, faster response.
    let baseAlpha = max(1.0 / outHistLen, effMinAlphaInd);
    let histDelta = abs(luma(prevI) - indNeighLumMean);
    let stable = 1.0 - smoothstep(0.06, 0.30, histDelta / max(indNeighLumMean + indNeighLumStd, 0.035));
    let trust = select(spatialTrust * stable, 0.0, lightStep || lightGlide);
    let matteAlpha = max(1.0 / outHistLen, mix(0.015625, 0.06, moveT));
    // Limit cascaded history on the diffuse contribution under glossy reflections.
    var alphaInd = max(mix(baseAlpha, min(baseAlpha, matteAlpha), trust), params.reflections.w * 0.043);
    if((qr_lobe || qr_surface || qr_shape) && movingSource && arc>0.0 && !isGlassOrMirror){
      let innovation=length(curIndirect-prevI)/max(0.01,length(indStd)+0.1*length(indMean));
      let supported=smoothstep(4.0,8.0,indNeighCnt)*(1.0-smoothstep(0.47,1.25,innovation));
      let floorAlpha=select(0.125,mix(0.12,0.24,moveT),qr_shape && !qr_trackDetail);
      alphaInd=mix(alphaInd,min(alphaInd,floorAlpha),arc*supported);
    }
    let alphaDir = select(select(baseAlpha, max(baseAlpha, 0.28), lightGlide), max(baseAlpha, 0.48), lightStep);
    observationWeight=alphaDir;
    effDirLen = min(outHistLen, 1.0 / max(alphaDir, 0.01));

    // Velocity-adaptive specular & glass:
    let baseSpecMaxLen = mix(24.0, 56.0, smoothstep(0.08, 0.52, roughness));
    let specMaxLen = select(baseSpecMaxLen, 24.0, isGlassOrMirror);
    let specMinFloor = mix(params.tuning.y * 0.88, params.tuning.y * 0.50, smoothstep(0.30, 0.55, roughness));
    let minAlphaSpec = select(select(max(1.0 / specMaxLen, specMinFloor), 0.16, lightGlide), 0.5, lightStep);
    var baseAlphaSpec = max(1.0 / min(outHistLen, specMaxLen), minAlphaSpec);
    if((qr_separate||qr_adaptive) && movingSource){
      // A short diffuse response does not imply a noisy highlight moved.
      let similarity=abs(luma(curSpec)-luma(prevS))/max(0.03,specLumMean+specLumStd);
      baseAlphaSpec=mix(max(0.16,1.0/min(prevM.b+1.0,specMaxLen)),baseAlphaSpec,smoothstep(0.2,0.9,similarity));
    }
    // Keep the full history for steady glass only. Motion and lighting
    // changes use the existing short-response reprojection path.
    if (trackedGlass && !lightGlide && !lightStep) {
      let steadyAlpha = max(1.0 / outHistLen, params.tuning.y * 0.4);
      baseAlphaSpec = mix(steadyAlpha, baseAlphaSpec, smoothstep(0.01, 0.35, motionPx));
    }

    var targetMoveSpecAlpha = 0.16;
    if (isGlassOrMirror || roughness < 0.12) {
      targetMoveSpecAlpha = 0.78;
    } else if (roughness < 0.42) {
      targetMoveSpecAlpha = 0.28;
    }
    let alphaSpec = mix(baseAlphaSpec, max(baseAlphaSpec, targetMoveSpecAlpha), moveT);

    // Smooth specular history clamp during motion: prevents ghosting without discarding converged brushed-metal history!
    let specGamma = mix(2.5, 1.9, moveT);
    let specLo = max(0.0, specLumMean - specLumStd * specGamma);
    let specHi = specLumMean + specLumStd * specGamma + mix(0.2, 0.14, moveT);
    var clampedPrevS = prevS;
    if (moveT > 0.15) {
      let sBoxMin = max(vec3<f32>(0.0), min(specMean - specStd * specGamma, curSpec));
      let sBoxMax = max(specMean + specStd * specGamma + vec3<f32>(0.08), curSpec);
      clampedPrevS = clampLumaPreserving(clipToAABB(sBoxMin, sBoxMax, prevS, curSpec), specLo, specHi);
    } else if (lightStep || outHistLen < 5.0) {
      clampedPrevS = clampLumaPreserving(prevS, specLo, specHi);
    }

    // Clamp stale shadow history smoothly to fresh 3x3 neighborhood when lights glide/step -> ZERO trailing gobo ghosts or shimmer!
    var clampedPrevD = prevD;
    if (lightStep || lightGlide) {
      let dirStd3 = sqrt(vec3<f32>(dirVarR, dirVarG, dirVarB));
      let dirMeanVec = vec3<f32>(dirMeanR, dirMeanG, dirMeanB);
      let dPad = select(0.11, 0.06, lightStep);
      let dLo = max(vec3<f32>(0.0), dirMeanVec - dirStd3 * 1.75 - vec3<f32>(dPad));
      let dHi = min(vec3<f32>(1.0), dirMeanVec + dirStd3 * 1.75 + vec3<f32>(dPad));
      clampedPrevD = clamp(prevD, dLo, dHi);
    }

    // V27 Motion & Light-Change Indirect GI History Clamp: eliminates stale GI trailing/flashes while orbiting or sweeping lights!
    var clampedPrevI = prevI;
    if (reactivating) {
      let indGamma = select(mix(2.6, 1.85, moveT), 1.65, lightStep);
      let indPad = vec3<f32>(select(0.06, 0.03, lightStep)) + indMean * 0.12;
      let lo = min(indMean - indStd * indGamma - indPad, curIndirect);
      let iBoxMin = select(max(vec3f(0.0), lo), lo, cosineSample);
      let iBoxMax = max(indMean + indStd * indGamma + indPad, curIndirect);
      clampedPrevI = clipToAABB(iBoxMin, iBoxMax, prevI, curIndirect);
    }

    let curDirResolved = vec3<f32>(
      select(clampedPrevD.r, curDirect.r, hasDirR),
      select(clampedPrevD.g, curDirect.g, hasDirG),
      select(clampedPrevD.b, curDirect.b, hasDirB)
    );
    outDir = mix(clampedPrevD, curDirResolved, alphaDir);
    if (movingSource) {
      let now=vec3f(dirMeanR,dirMeanG,dirMeanB);
      let support=smoothstep(vec3f(1.0),vec3f(6.0),dirCnt3);
      let change=smoothstep(vec3f(0.07),vec3f(0.36),abs(prevD-now));
      outDir=mix(outDir,now,change*support*0.92);
      if(qr_disk){
        // Never integrate stale visibility on channels that moved. Preserve
        // temporal stability for a stationary sun during a lamp drag.
        let same=(vec3u(keepVisibility)&vec3u(1u,2u,4u))!=vec3u(0u);
        let singleFrame=mix(curDirResolved,now,support*0.94);
        var stationary=mix(prevD,curDirResolved,max(0.035,1.0/outHistLen));
        if(qr_separate||qr_adaptive){
          stationary=mix(clampedPrevD,curDirResolved,max(0.08,1.0/(prevM.b+1.0)));
        }
        if(qr_retain){
          stationary=mix(prevD,curDirResolved,mix(0.035,0.42,moveT));
        }
        if(qr_stableVis){
          // The short diffuse history clock follows the moving lamp. It
          // does not describe the confidence of an unchanged sun shadow.
          // Reuse only valid same-surface visibility. A camera turn, a
          // newly visible point or contradictory local samples release it.
          let reliable=smoothstep(0.3,0.96,histW)*(1.0-0.84*moveT);
          let inconsistent=smoothstep(vec3f(0.28),vec3f(0.72),abs(now-prevD))*support;
          let keep=reliable*(vec3f(1.0)-inconsistent);
          stationary=mix(stationary,mix(prevD,curDirResolved,0.045),keep);
        }
        outDir=select(singleFrame,stationary,same);
        if(movingSurface){
          // Release each emitter independently if its visibility changes.
          let different=smoothstep(vec3f(.08),vec3f(.42),abs(singleFrame-prevD));
          let reliable=smoothstep(.18,.76,histW);
          outDir=mix(outDir,clampedPrevD,(1.-different)*.58*reliable);
        }
      }
    }
    if(qr_fieldCarry && (castChange&8u)!=0u && motionPx<0.05 && histW>0.95){
      // Retain lit and shadowed samples of the sun when only another
      // emitter's cone intersects the edit. Receiver motion releases them.
      let same=(vec3u(keepVisibility)&vec3u(1u,2u,4u))!=vec3u(0u);
      outDir=select(outDir,mix(prevD,curDirResolved,0.035),same);
    }

    // Filter only the stochastic observation of bounced light. Visibility,
    // moving boundaries and all direct lighting retain their own clocks.
    let canFilter=movingSource && !newBounce && !movingSurface && !isGlassOrMirror &&
      !resetHistory && matched && !noProposal && rawIrrad.w>=0.;
    var persistence=0.;
    if(canFilter){
      let delta=curIndirect-prevI;
      let level=max(.016,length(curIndirect)+length(prevI));
      let deviation=min(.16*level,.35*length(indStd));
      let change=length(delta)/(.014+.16*level+deviation);
      // An isolated bright path is a noisy estimator of a changing light.
      // The faster moment follows real changes before the longer RGB history.
      // Only release that history immediately if the current neighborhood
      // also disagrees with it. Keep sudden changes and disocclusions fast.
      let trend=prevM.x-luma(prevI);
      let rateChange=abs(trend)/(.002+.009*level);
      let deviationFromMean=abs(indNeighLumMean-luma(prevI))/(.005+.04*level+indNeighLumStd*.41);
      let agreement=smoothstep(.9,2.35,deviationFromMean);
      let trusted=smoothstep(.55,.96,histW)*(1.-smoothstep(.025,.95,motionPx));
      let local=smoothstep(1.,5.,indNeighCnt);
      persistence=trusted*local*(1.-smoothstep(1.45,3.8,change)*agreement);
      let rateGoal=mix(.14,.38,smoothstep(1.1,3.9,rateChange));
      alphaInd=mix(alphaInd,min(alphaInd,rateGoal),persistence);
    }

    var localI=curIndirect;
    if(canFilter){
      // Use the current plane-compatible taps before the temporal update.
      // Strengthen the correction when the plane estimate stays closer
      // to the tracked surface than this individual estimate does.
      let mean=(curIndirectRaw+reedSum)/(1.+reedW);
      let matte=smoothstep(.20,.58,roughness);
      let patchTrust=smoothstep(1.,4.,reedW)*persistence*matte;
      let level=max(.016,length(curIndirect)+length(prevI));
      let neighborhood=length(mean-prevI)/level;
      let individual=length(curIndirect-prevI)/level;
      let rare=smoothstep(.04,.20,individual-neighborhood)*patchTrust;
      localI=mix(curIndirect,mean,.75*rare+.13*patchTrust);
    }
    if(canFilter && follows>0.){
       let rate=mix(.06,.19,smoothstep(.38,1.25,length(localI-prevI)/(.009+.055*(length(prevI)+length(localI))+.40*length(indStd))));
       alphaInd=mix(alphaInd,min(alphaInd,rate),follows*persistence);
    }
    // When a matte patch stays in view, speed up only if the current
    // observation corroborates the trend in the faster moments. Release
    // the history clamp on isolated excursions. Direct visibility and
    // specular motion have their own update paths.
    if(canFilter && steadyReceiver) {
      let level=length(prevI)+length(localI);
      let trend=prevM.x-luma(prevI);
      let speed=abs(trend)/(.001+.012*level);
      let signal=luma(localI-prevI);
      let persistent=smoothstep(.0,.8,signal*trend/max(1.e-9,trend*trend));
      let activity=persistent*smoothstep(.9,3.,speed);
      let supportRatio=length(indMean-prevI)/(.004+.03*level+.42*length(indStd));
      let release=max(smoothstep(2.,5.,supportRatio)*activity,smoothstep(.035,.5,motionPx));
      let rate=mix(.033+.16*activity,.38,release);
      alphaInd=min(alphaInd,rate);
      clampedPrevI=mix(prevI,clampedPrevI,release);
    }
    // A thin surface can have only one or two compatible neighbors.
    // Their range is a poor bound on a noisy bounce. For small glides
    // on a matched surface, trust the reprojected color and keep taking
    // fresh samples. Restore full response with support or displacement.
    if(qr_prismWeave && lightGlide && matched && !resetHistory && !isGlassOrMirror && motionPx<.4){
      let tracking=1.-smoothstep(.015,.4,motionPx);
      if(canUseAge && rawIrrad.w>=0. && indNeighCnt<7.){
        let sparse=(1.-smoothstep(3.,7.,indNeighCnt))*tracking;
        clampedPrevI=mix(clampedPrevI,prevI,sparse);
        alphaInd=mix(alphaInd,min(alphaInd,minAlphaInd),sparse);
      }
      // A reflection uses a separate set of lobe-compatible samples.
      sparseGloss=(1.-smoothstep(3.,7.,nCnt))*tracking*smoothstep(.22,.36,roughness);
    }
    outInd = mix(clampedPrevI,localI,alphaInd);
    // Combine samples from the existing geometry-tested neighborhood before
    // updating history. Use continuous sky coverage so a single new miss
    // cannot toggle between a sharp and a filtered reflection.
    var specObservation = curSpec;
    var specResponse = alphaSpec;
    if (params.reflections.z > 0.5 && !isGlassOrMirror && roughness > 0.12) {
      let coverage = smoothstep(0.0, 0.56, skyCount * invN);
      let motion = max(params.reflections.x, params.reflections.y * 0.50);
      let support = smoothstep(0.12, 0.18, roughness);
      // The neighboring pixels cover different directions in the same
      // frame. Keep that coverage as motion decays after a drag.
      specObservation = mix(curSpec, arcMean, support);
      let response = max(0.10 * params.reflections.w, mix(0.29, 0.78, coverage) * motion);
      specResponse = max(alphaSpec, response * support);
    }

    if(canFilter && roughness>.26){
      let delta=length(specObservation-prevS)/max(.05,length(specObservation)+length(prevS));
      let reliable=smoothstep(.28,.54,roughness)*persistence*(1.-smoothstep(.13,.48,delta));
      specResponse=mix(specResponse,min(specResponse,.11),reliable);
    }
    if(sparseGloss>0.){
      clampedPrevS=mix(clampedPrevS,prevS,sparseGloss);
      specResponse=mix(specResponse,min(specResponse,minAlphaSpec),sparseGloss);
    }
    outSpec = mix(clampedPrevS, specObservation, specResponse);

    // V52 Preserve sign: negative physHitDist for mirrors, 0.0 for glass, positive smoothed physHitDist for glossy!
    let prevPhysHit = abs(histHitDist);
    let smoothPhysHit = select(curPhysHitDist, mix(prevPhysHit, curPhysHitDist, max(alphaSpec, 0.25)), prevPhysHit > 0.001);
    outHitDist = select(select(smoothPhysHit, -smoothPhysHit, isMirror), 0.0, isGlass);
    outMom = mix(prevM.rg, curMoments, max(alphaInd, mix(.08,select(.46,.16,steadyReceiver),persistence)));
    // On off-checkerboard pixels, hold converged prevM.a smoothly so AO has zero checkerboard flicker!
    outAO = select(prevM.a, mix(prevM.a, curAO, baseAlpha), hasFreshAO);
    // A reused sample is not a new Monte Carlo observation. Preserve
    // the moments and avoid recursively filtering an already stable signal.
    if (rawIrrad.w < 0.0) {
      // Preserve some unfiltered temporal history so that carrying a
      // sample repeatedly does not keep diffusing energy across the plane.
      outInd = mix(curIndirectRaw, prevI, 0.65);
      outHistLen = prevM.b;
      outMom = prevM.rg;
      outAO = prevM.a;
      if (rawIrrad.w < -1.5) {
        outSpec = select(curSpec4.rgb, prevS, moveT > 0.1 && roughness >= 0.42 && !isGlassOrMirror);
        outDir = mix(curDirectAO.rgb, prevD, moveT * 0.45);
        outHitDist = curSpec4.a;
      }
    }
  }

  if(qr_missingSupport && gatherGloss && confidence<.001 && matched && !resetHistory && histHitDist>.001){
    outSpec=histSpec/max(histW,.01);
    outHitDist=histHitDist;
  }
  if(localDrift && matched && !resetHistory && geom.w==0.0 && !isGlassOrMirror &&
     params.world.x>0.0 && params.world.z>0.001 && dot(geomNorm,worldNorm)>0.96){
    // Update the old screen estimate with the *change* at the same
    // diffuse surface in both Gaussian solves. A shared proposal is
    // usable even if the moving shutter was outside the camera frustum.
    let change=relightingDelta(worldPos,geomNorm,owner);
    let fresh=rawIrrad.w>=0.0;
    let shifted=max(lastBounce+change.xyz,vec3f(0.0));
    let observation=select(select(0.18,0.30,qr_driftCorrection),0.24,qr_transportTrial);
    let pred=mix(shifted,curIndirect,select(0.0,observation,fresh));
    let fallback=mix(outInd,curIndirect,select(0.0,0.48,fresh));
    outInd=mix(fallback,pred,change.w);
    if(qr_driftCorrection){outHistLen=min(outHistLen,3.0);}
    // Translate the first and second moments without inventing another
    // sample for a carried observation.
    let variance=max(0.0,outMom.y-outMom.x*outMom.x);
    let mu=luma(outInd);
    outMom=vec2f(mu,mu*mu+variance);
  }else if(newBounce){
    let soft=(castChange&64u)!=0u;
    let trust=select(1.0,0.52,soft);
    outInd=mix(outInd,curIndirect,trust);
    outHistLen=select(1.0,min(outHistLen,2.0),soft);
    outMom=mix(outMom,curMoments,trust);
  }
  let changingDisk=movingSource || (params.cfg.y&128u)!=0u;
  let recovering=select(0u,(params.cfg.y>>8u)&7u,qr_recover);
  if(qr_penumbra && (changingDisk || recovering!=0u)){
    // Opposing binary rays have mean v in {0, .5, 1}. 4(v-v²) is the
    // indicator that the two rays straddle a blocker. A sharp shadow from
    // a point light has no such pairs, even with a strong image gradient.
    let mixed=4.0*(dirMean3-dirM2_3);
    let moving=(vec3u(keepVisibility)&vec3u(1u,2u,4u))==vec3u(0u);
    let warm=(vec3u(recovering)&vec3u(1u,2u,4u))!=vec3u(0u);
    let eligible=select(warm,moving,changingDisk) & (mixed>vec3f(0.5));
    if(any(eligible)){
      let radius=select(3,5,qr_wide||qr_wideDisk);
      var sum=dirMean3;
      var total=dirCnt3;
      var mixedSum=mixed;
      for(var j=-radius;j<=radius;j++){
        for(var i=-radius;i<=radius;i++){
          if(max(abs(i),abs(j))<2){continue;}
          let pos=tCoord+vec2i(i,j);
          if(any(pos<vec2i(0))||any(pos>=vec2i(params.dims.xy))){continue;}
          let r2=f32(i*i+j*j)/f32(radius*radius);
          let w=max(0.0,1.0-r2*0.64);
          if(w<=0.0){continue;}
          let q=pos*scaleDiv;
          let normal=textureLoad(geomNormTex,q,0);
          let point=textureLoad(worldPosTex,q,0);
          if(normal.w!=geom.w || point.w<0.5 || dot(normal.xyz,geomNorm)<0.97 ||
             abs(dot(point.xyz-worldPos,geomNorm))>planeThresh){continue;}
          let v=textureLoad(rawDirectTex,pos,0).rgb;
          let weight=select(vec3f(0.0),vec3f(w),v>=vec3f(0.0));
          sum+=v*weight;
          total+=weight;
          mixedSum+=4.0*v*(1.0-v)*weight;
        }
      }
      let estimate=sum/max(total,vec3f(1.0));
      // A broad, locally straight penumbra has disagreement close to
      // 2 min(p,1-p). Low support signals thin or disconnected shadows.
      let possible=2.0*min(sum,total-sum);
      let fraction=mixedSum/max(possible,vec3f(1.0));
      let accept=smoothstep(vec3f(0.24),vec3f(0.66),fraction)*
                 smoothstep(vec3f(10.0),vec3f(22.0),total);
      var filtered=mix(outDir,estimate,accept);
      if(qr_recover && !changingDisk && histW>0.01){
        // Correct only the current observation's share. Preserve valid
        // reprojected history while the light stays at its new position.
        let corrected=outDir+(estimate-curDirect)*observationWeight*accept;
        filtered=select(outDir,clamp(corrected,vec3f(0.0),vec3f(1.0)),curDirectAO.rgb>=vec3f(0.0));
      }
      outDir=select(outDir,filtered,eligible);
    }
  }
  if(qr_prismWeave){
    // Repeating the same pair adds no new visibility information. Feed
    // the surface-aware spatial filter directly, even on the first draw.
    let panels=(vec3u(params.cfg.y>>12u)&vec3u(1u,2u,4u))!=vec3u(0u);
    outDir=select(outDir,curDirect,panels);
  }
  var dirVar = dirSpatialVar / max(effDirLen * 0.65, 1.0);
  if (params.cfg.z == 2u && dirSpatialVar > 0.002) {
    // Boost penumbra variance floor strictly inside active moving shadow edges so A-Trous Pass 0..2 fuses them velvet-smooth!
    dirVar = max(dirVar, 0.045);
  }
  var indVar = max(0.0, outMom.y - outMom.x * outMom.x);
  if (outHistLen < 4.0) {
    indVar = max(indVar, luma(indStd * indStd) * 1.5);
  }
  // V52.1 Motion-adaptive spatial variance floor lets A-Trous fuse moving interior walls silky-smooth without corner bleed!
  if (moveTPre > 0.05) {
    indVar = max(indVar, luma(indStd * indStd) * mix(0.0, 1.45, moveTPre));
  }

  if(qr_guidedSky && (params.cfg.y & 2048u)!=0u && !cosineSample && !isGlassOrMirror && indNeighCnt>=4.0 && outHistLen<8.){
    // Account for the variance of the short-history spatial estimate.
    let residual=luma(outInd)-indNeighLumMean;
    indVar=max(indVar,residual*residual*2.0*(1.-smoothstep(3.,8.,outHistLen)));
  }
  textureStore(outDirectTex, tCoord, vec4<f32>(outDir, dirVar));
  textureStore(outIndirectTex, tCoord, vec4<f32>(outInd, indVar));
  // A moving reflected object can cross a stationary receiver. Its view
  // ray is deterministic, so the old floor's color and depth must not
  // override the current surface on an edit.
  if(qr_reflectionPath && isMirror && rawIrrad.w>=-1.5){
    let delta=abs(curPhysHitDist-abs(histHitDist))/max(0.02,curPhysHitDist);
    if(params.cfg.z!=0u || (!qr_mirrorDetail && delta>0.06) || motionPx>0.15){outSpec=curSpec;}
    outHitDist=curHitDist;
  }
  // A moving reflection on a stationary recipient has no primary motion.
  // Test current-frame disagreement against uncertainty of its local mean.
  if((glossMean || (curSpec4.w>.001 && !gatherGloss && roughness>.12 && roughness<.56)) && rawIrrad.w>=-1.5 &&
     (params.cfg.z!=0u || motionPx>0.15 || resetHistory)){
    let e2=dot(outSpec-specMean,outSpec-specMean);
    let r=dot(specStd,specStd)/max(nCnt-1.,1.)+.0025*dot(specMean,specMean)+.0001;
    let innovation=select(e2/(e2+.25*r),1.,resetHistory);
    // The correction reuses the same samples. A sparse, bright outlier
    // must not undo the temporal update by acting as fresh evidence here.
    let w=(1.-sparseGloss)*smoothstep(.065,.145,roughness)*
      (1.-smoothstep(.38,.55,roughness))*max(innovation,moveTPre);
    outSpec=mix(outSpec,arcMean,w*select(smoothstep(3.,7.,nCnt)*mix(.23,.78,smoothstep(.2,.98,specLumStd/(specLumMean+.006))),1.,glossMean));
    outHitDist=mix(outHitDist,curHitDist,select(0.,w,glossMean));
  }
  // A rigid surface can reproject onto itself even when the refracted
  // background moved. The wavelet reconstructs these fixed GGX sites
  // in the current frame. Preserve both the new path and its key.
  if (isGlass && curHitDist > 0.) {
    outSpec = curSpec4.rgb;
    outHitDist = curHitDist;
  }
  textureStore(outSpecTex, tCoord, vec4<f32>(outSpec, outHitDist));
  textureStore(outMomentsTex, tCoord, vec4<f32>(outMom.x, outMom.y, outHistLen, outAO));
}

fn localRise(delta:vec3f,n:vec3f,eye:f32)->f32 {
  let d2=max(dot(delta,delta),1.e-10);
  let above=dot(n,delta)*inverseSqrt(d2);
  return smoothstep(.21,.58,above)*(1.-smoothstep(.004,.045,d2/max(eye*eye,1.e-6)));
}

fn facingGap(a:vec3f,b:vec3f)->f32 {
  return smoothstep(.04,.52,-dot(a,b));
}

fn trackedSurface(key:f32,oldKey:f32,pointW:f32,oldPointW:f32)->bool{
  if(key==oldKey){return true;}
  // Bridge only rest-to-motion or motion-to-rest on the same opaque mesh.
  // Negative optical keys and different moving slots cannot cross.
  let owner=fract(pointW);
  return min(key,oldKey)==0. && owner>0. && owner==fract(oldPointW) &&
         max(key,oldKey)==owner*32.;
}

// Reconstruct an incident-light mean from measured paths and their
// white throughput. Add only the spatial detail in the link estimate
// relative to the same matched neighborhood. A constant estimate
// cancels even when the cache is uniformly too bright or dark.
@group(0) @binding(31) var<storage,read> correctionData:array<vec4u>;
fn linkCorrection(tc:vec2i,p:vec3f,n:vec3f,r:f32,plane:f32,interleaved:bool)->vec4f{
 let dim=params.dims.xy;
 let pixels=dim.x*dim.y;
 let start=5u*pixels;
 let index=start+u32(tc.y)*dim.x+u32(tc.x);
 if(params.cfg.x<2u || arrayLength(&correctionData)<6u*pixels){return vec4f(0.);}
 let tick=params.cfg.w+1u;
 let first=correctionData[index];
 if((!interleaved && first.w!=tick) || tick==0u){return vec4f(0.);}
 let center=select(vec4f(unpack2x16float(first.x),unpack2x16float(first.y)),vec4f(0.),interleaved);
 const radius=3;
 let inverse=1./f32((radius+1)*(radius+1));
 var weight=0.;
 var response=0.;
 var measured=vec3f(0.);
 var predicted=vec4f(0.);
 for(var y= -radius;y<=radius;y++){
   for(var x= -radius;x<=radius;x++){
     let q=tc+vec2i(x,y);
     let falloff=max(0.,1.-f32(x*x+y*y)*inverse);
     if(any(vec2u(q)>=dim) || falloff<=0.){continue;}
     let data=correctionData[start+u32(q.y)*dim.x+u32(q.x)];
     if(data.w!=tick){continue;}
     let terms=unpack2x16float(data.z);
     let dr=abs(terms.y-r);
     if(dr>=.05){continue;}
     let coord=vec2i(min(params.dims.zw-1u,vec2u(q)*params.cfg.x));
     let norm=textureLoad(worldNormTex,coord,0).xyz;
     let offset=textureLoad(worldPosTex,coord,0).xyz-p;
     let h=abs(dot(offset,n));
     let align=dot(n,norm);
     if(h>=min(.009,plane) || align<=.985){continue;}
     let estimate=vec4f(unpack2x16float(data.x),unpack2x16float(data.y));
     let raw=textureLoad(rawSpecTex,q,0);
     if(raw.w<=.001 || raw.w>=512.){continue;}
     let w=falloff*smoothstep(.985,.999,align)*(1.-smoothstep(.01,.05,dr));
     measured+=w*raw.xyz;
     predicted+=vec4f(estimate.xyz,1.)*(w*terms.x*estimate.a);
     response+=w*terms.x;
     weight+=w;
   }
 }
 if(weight<1. || response<=.01){return vec4f(0.);}
 let certainty=center.a*min(1.,predicted.w/response);
 let detail=(center.xyz-predicted.xyz/max(.001,predicted.w))*certainty;
 let confidence=smoothstep(.33,.43,r)*smoothstep(3.,9.,weight)*smoothstep(.12,.5,response/weight);
 return vec4f(max(vec3f(0.),measured/response+detail),confidence);
}
