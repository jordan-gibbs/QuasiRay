// Native-resolution temporal resolve. The two color grids have the same size.
// A fresh sample at integer i sees i + jitter. History lives on unjittered pixel centers.
struct ResolveParams {
  size: vec2u,
  flags: u32, // reset, camera motion, geometry motion, gliding light, light cut
  frame: u32,
  jitter: vec2f,
  sharpness: f32,
  unused: f32,
  camera: vec4f,
}

@group(0) @binding(0) var<uniform> cfg: ResolveParams;
@group(0) @binding(1) var current: texture_2d<f32>;
@group(0) @binding(2) var history: texture_2d<f32>;
@group(0) @binding(3) var velocity: texture_2d<f32>;
@group(0) @binding(4) var reactive: texture_2d<f32>;
@group(0) @binding(5) var world: texture_2d<f32>;
@group(0) @binding(6) var oldWorld: texture_2d<f32>;
@group(0) @binding(7) var geom: texture_2d<f32>;
@group(0) @binding(8) var oldGeom: texture_2d<f32>;
@group(0) @binding(9) var predicted: texture_2d<f32>;
@group(0) @binding(10) var linearSampler: sampler;
@group(0) @binding(11) var historyOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(12) var resolvedOut: texture_storage_2d<rgba16float, write>;

var<workgroup> colors: array<vec3f, 100>;
var<workgroup> points: array<vec4f, 100>;

fn pixelLimit(p: vec2i) -> vec2i {
  return clamp(p, vec2i(0), vec2i(cfg.size)-1);
}

// YCoCg with a common soft highlight shoulder. Limit only overshoot on the
// inverse transform, so the identity path retains radiance above display white.
fn encode(rgb: vec3f) -> vec3f {
  let c = clamp(rgb, vec3f(0.0), vec3f(65504.0));
  let y = dot(c, vec3f(0.25, 0.5, 0.25));
  return vec3f(y, (c.r-c.b)*0.5, c.g-y) / (1.0 + y*0.35);
}
fn decode(c: vec3f) -> vec3f {
  let x = c.x - c.z;
  let rgb = vec3f(x+c.y, c.x+c.z, x-c.y) / max(1.0-0.35*c.x, 1e-5);
  return clamp(rgb, vec3f(0.0), vec3f(65504.0));
}

fn loadTap(base: vec2i, i: u32) {
  let p = pixelLimit(base + vec2i(i32(i%10u), i32(i/10u)) - 1);
  colors[i] = encode(textureLoad(current,p,0).rgb);
  points[i] = textureLoad(world,p,0);
}

// Three linear samples per axis reconstruct four Catmull-Rom coefficients.
// Only the two positive middle weights are combined by the texture sampler.
fn cubic(f: f32) -> vec4f {
  let left = -0.5*f*(1.0-f)*(1.0-f);
  let right = -0.5*f*f*(1.0-f);
  let inner = 1.0-left-right;
  let t = f*(0.5+f*(2.0-1.5*f));
  return vec4f(left, inner, right, t/inner);
}
fn reproject(p: vec2f) -> vec4f {
  let root = floor(p);
  let wx = cubic(p.x-root.x);
  let wy = cubic(p.y-root.y);
  let x = clamp(root.x + vec3f(-1.0,wx.w,2.0),vec3f(0.0),vec3f(f32(cfg.size.x)-1.0));
  let y = clamp(root.y + vec3f(-1.0,wy.w,2.0),vec3f(0.0),vec3f(f32(cfg.size.y)-1.0));
  let u = (x+0.5)/f32(cfg.size.x);
  let v = (y+0.5)/f32(cfg.size.y);
  let top = textureSampleLevel(history,linearSampler,vec2f(u.x,v.x),0.0)*wx.x
          + textureSampleLevel(history,linearSampler,vec2f(u.y,v.x),0.0)*wx.y
          + textureSampleLevel(history,linearSampler,vec2f(u.z,v.x),0.0)*wx.z;
  let mid = textureSampleLevel(history,linearSampler,vec2f(u.x,v.y),0.0)*wx.x
          + textureSampleLevel(history,linearSampler,vec2f(u.y,v.y),0.0)*wx.y
          + textureSampleLevel(history,linearSampler,vec2f(u.z,v.y),0.0)*wx.z;
  let bot = textureSampleLevel(history,linearSampler,vec2f(u.x,v.z),0.0)*wx.x
          + textureSampleLevel(history,linearSampler,vec2f(u.y,v.z),0.0)*wx.y
          + textureSampleLevel(history,linearSampler,vec2f(u.z,v.z),0.0)*wx.z;
  return top*wy.x + mid*wy.y + bot*wy.z;
}

// Compact reconstruction at offset t = -jitter. Keep the first moment exact,
// tapering the outer negative lobe at silhouettes and large radiance jumps.
fn weights(t: f32, ringing: f32) -> vec3f {
  let f = abs(t);
  let tail = -0.5*f*(1.0-f)*(1.0-f)*ringing;
  let pos = vec3f(tail,1.0-f-2.0*tail,f+tail);
  return select(pos,pos.zyx,t<0.0);
}
fn filter3x3(i: u32, x: vec3f, y: vec3f) -> vec3f {
  return (colors[i-11u]*x.x + colors[i-10u]*x.y + colors[i-9u]*x.z)*y.x
       + (colors[i-1u]*x.x  + colors[i]*x.y     + colors[i+1u]*x.z)*y.y
       + (colors[i+9u]*x.x  + colors[i+10u]*x.y + colors[i+11u]*x.z)*y.z;
}

fn separation(p: vec4f, q: vec4f, n: vec3f, span: f32) -> f32 {
  if ((p.w > 0.5) != (q.w > 0.5)) { return 1.0; }
  let d = p.xyz-q.xyz;
  let outOfPlane = smoothstep(0.28*span,1.35*span,abs(dot(d,n)));
  let jump = smoothstep(16.0*span*span,64.0*span*span,dot(d,d));
  return max(outOfPlane,jump);
}

// The history pixel is unjittered but its associated geometry was sampled
// at a jittered location. Give tangential movement on a plane more slack
// than travel normal to it. A sky pixel must have been sky in the old view.
fn agrees(q: vec2i, expect: vec4f, n: vec4f, span: f32, reach2: f32) -> bool {
  let p = textureLoad(oldWorld,q,0);
  if (expect.w < 0.5) { return p.w < 0.5; }
  if (p.w < 0.5) { return false; }
  let other = textureLoad(oldGeom,q,0);
  let d = p.xyz-expect.xyz;
  let sameKey = other.w==n.w || (min(other.w,n.w)==0.0 && max(other.w,n.w)>0.0);
  return sameKey && dot(other.xyz,n.xyz)>0.65 && dot(d,d)<reach2 &&
         abs(dot(d,other.xyz))<max(0.0003,span*0.85);
}

fn clipRay(h: vec3f, lo: vec3f, hi: vec3f) -> vec3f {
  let center = (lo+hi)*0.5;
  let delta = h-center;
  let unit = abs(delta)/max((hi-lo)*0.5,vec3f(1e-6));
  return center + delta/max(1.0,max(unit.x,max(unit.y,unit.z)));
}

@compute @workgroup_size(8,8,1)
fn main(@builtin(global_invocation_id) gid: vec3u,
        @builtin(local_invocation_id) lid: vec3u,
        @builtin(local_invocation_index) lane: u32) {
  let base = vec2i(gid.xy-lid.xy);
  loadTap(base,lane);
  if (lane < 36u) { loadTap(base,lane+64u); }
  workgroupBarrier();
  if (any(gid.xy>=cfg.size)) { return; }

  let p = vec2i(gid.xy);
  let i = lid.x + lid.y*10u + 11u;
  let wp = points[i];
  let n = textureLoad(geom,p,0);
  let ray = wp.xyz-cfg.camera.xyz;
  let dist = max(length(ray),1e-4);
  let span = max(1e-5,dist/f32(cfg.size.y));
  let edge = max(max(separation(wp,points[i-1u],n.xyz,span),separation(wp,points[i+1u],n.xyz,span)),
                 max(separation(wp,points[i-10u],n.xyz,span),separation(wp,points[i+10u],n.xyz,span)));

  let center = colors[i];
  var lo = center;
  var hi = center;
  var sum = vec3f(0.0);
  var square = vec3f(0.0);
  for (var j=0u; j<9u; j++) {
    let c = colors[i-11u+(j/3u)*10u+j%3u];
    lo = min(lo,c);
    hi = max(hi,c);
    sum += c;
    square += c*c;
  }
  let mean = sum/9.0;
  let spread = sqrt(max(vec3f(0.0),square/9.0-mean*mean));
  let t = clamp(-cfg.jitter,vec2f(-0.5),vec2f(0.5));
  let contrast = (hi.x-lo.x)/(0.06+mean.x);
  let lobes = (1.0-0.85*edge)*(1.0-0.8*smoothstep(0.7,2.2,contrast));
  let fresh = clamp(filter3x3(i,weights(t.x,lobes),weights(t.y,lobes)),lo,hi);
  let glide = (cfg.flags&8u)!=0u;
  let cut = (cfg.flags&16u)!=0u;
  let moving = (cfg.flags&6u)!=0u;
  // A moving silhouette carries its foreground velocity through a
  // background sample on the next jitter phase. Reproject color at p but
  // validate the representative foreground on its own lane.
  var anchor=p;
  if(qr_pivot && moving && edge>0.1){
    var nearest=select(1e20,dot(ray,ray),wp.w>0.5);
    for(var j=0u;j<9u;j++){
      let site=points[i-11u+(j/3u)*10u+j%3u];
      let r=site.xyz-cfg.camera.xyz;
      let d2=dot(r,r);
      if(site.w>0.5 && d2<nearest){
        nearest=d2;
        anchor=pixelLimit(p+vec2i(i32(j%3u)-1,i32(j/3u)-1));
      }
    }
  }
  let vel = textureLoad(velocity,anchor,0);
  let flow = vel.xy*vec2f(cfg.size)*vec2f(0.5,-0.5);
  let speed = select(0.0,length(flow),moving);
  let motion = smoothstep(0.02,3.0,speed);
  let prev = vec2f(p)-flow;

  var old = vec4f(0.0);
  var confidence = 1.0;
  if ((cfg.flags&1u)!=0u) {
    confidence = 0.0;
  } else if (!moving) {
    // A change of first hit here can only be jitter coverage. Rejecting
    // it for mismatched depth is exactly what makes thin rails shimmer.
    old = textureLoad(history,p,0);
  } else if (any(prev<vec2f(0.0)) || any(prev>vec2f(cfg.size)-1.0)) {
    confidence = 0.0;
  } else {
    let pred = textureLoad(predicted,anchor,0);
    let q = pixelLimit(vec2i(round(prev))+anchor-p);
    let checkNormal = textureLoad(geom,anchor,0);
    let grazing = abs(dot(n.xyz,ray))/dist;
    let reach = span*clamp(3.6/max(grazing,0.1),4.0,15.0);
    if (!agrees(q,pred,checkNormal,span,reach*reach)) {
      let side = vec2i(select(vec2i(-1),vec2i(1),prev>=round(prev)));
      let dx = pixelLimit(q+vec2i(side.x,0));
      let dy = pixelLimit(q+vec2i(0,side.y));
      // At fractional coverage keep some history if a second footprint
      // tap still sees the same surface. A true reveal has no such tap.
      if (edge>0.05 && (agrees(dx,pred,checkNormal,span,reach*reach) || agrees(dy,pred,checkNormal,span,reach*reach))) {
        confidence = select(0.58,0.92,qr_pivot);
      } else {
        confidence = 0.0;
      }
    }
    if (confidence>0.0) {
      if (speed<0.01) { old = textureLoad(history,p,0); }
      else { old = reproject(prev); }
    }
  }

  // Alpha carries a short coverage memory. A one-pixel rail may be entirely
  // absent on an individual jitter phase. Its history is still valid at rest.
  let coverage = max(edge,saturate(old.a)*confidence*mix(0.90,0.48,motion));
  let hold = smoothstep(0.10,0.53,coverage)*(1.0-motion);
  let sampleColor = mix(fresh,center,0.30*hold);
  let h = encode(old.rgb);
  let slack = vec3f(0.0015+0.012*mean.x);
  let radius = spread*mix(1.72,1.34,motion);
  let lower = min(sampleColor,max(lo,mean-radius))-slack;
  let upper = max(sampleColor,min(hi,mean+radius))+slack;
  let clipped = clipRay(h,lower,upper);
  var safeHistory = mix(clipped,h,hold);

  // A translating light changes smooth shading coherently. React strongly
  // there even if specular response is low. Within the range of an existing
  // high-contrast edge, however, a difference is usually just coverage.
  let mask = textureLoad(reactive,p,0).rgb;
  let diff = max(abs(sampleColor-h)-spread*0.78,vec3f(0.0));
  let error = max(diff.x,0.65*max(diff.y,diff.z))/(0.055+mean.x);
  // Even a very large residual is ambiguous when a static subpixel edge
  // disappears on this jitter phase. Do not let it release coverage.
  let change = smoothstep(0.025,0.21,error)*(1.0-hold);
  let glint = saturate(mask.g*2.7 + mask.b*motion);
  let extra = select(mask.r*0.35,mask.b*0.24,glide);
  var alpha = mix(0.064,0.27,motion) + extra + 0.17*glint;
  alpha = mix(alpha,0.046+select(0.0,0.023,glide),hold);
  let response = mix(0.44,0.82,max(motion,select(0.0,1.0,glide)));
  alpha = mix(alpha,max(alpha,response),change);
  if(qr_pivot){
    let band=smoothstep(0.05,0.6,coverage);
    let localStep=smoothstep(0.08,0.55,mask.r);
    let rimStep=smoothstep(0.015,0.18,mask.b);
    let chase=select(0.04,0.42*rimStep,glide);
    // The old foreground color cannot represent a newly shadowed layer.
    // Bound coverage by the neighborhood during light motion. Stable
    // layers at a stationary camera retain their subpixel memory.
    safeHistory=mix(clipped,h,hold*select(1.0,0.32,glide));
    let flatAlpha=select(mix(0.055,0.35,motion),mix(0.19,0.69,localStep),glide);
    let edgeAlpha=mix(0.045,0.18,motion)+chase*0.48;
    alpha=mix(flatAlpha,edgeAlpha,band);
    alpha=mix(alpha,max(alpha,response),change*(1.0-0.89*band));
  }
  if (cut) { alpha = max(alpha,mix(0.98,0.62,hold)); }

  // Give near-center samples more weight, with no extra history on a reveal.
  let phaseWeight = clamp(1.12-0.74*dot(t,t),0.72,1.12);
  let startup = 1.0/f32(min(cfg.frame,31u)+1u);
  alpha = max(startup,alpha*mix(phaseWeight,1.0,max(change,select(0.0,1.0,cut))));
  alpha = 1.0-confidence*(1.0-saturate(alpha));
  let resolved = mix(safeHistory,sampleColor,alpha);
  let clean = decode(resolved);
  textureStore(historyOut,p,vec4f(clean,coverage));

  // Display only. The low-pass filter has the same first moment as the
  // fresh reconstruction. Suppress ringing on geometry and quiet regions.
  let bx = vec3f(0.25-0.5*t.x,0.5,0.25+0.5*t.x);
  let by = vec3f(0.25-0.5*t.y,0.5,0.25+0.5*t.y);
  let low = filter3x3(i,bx,by).x;
  let detail = resolved.x-low;
  let limit = min(0.18*(resolved.x+0.012),0.28*(hi.x-lo.x));
  let strength = saturate(cfg.sharpness)*(1.0-coverage)*smoothstep(0.025,0.13,contrast);
  let boost = clamp(detail*strength,-limit,limit);
  let display = clean*(1.0+boost/max(resolved.x,0.006));
  textureStore(resolvedOut,p,vec4f(clamp(display,vec3f(0.0),vec3f(65504.0)),1.0));
}
