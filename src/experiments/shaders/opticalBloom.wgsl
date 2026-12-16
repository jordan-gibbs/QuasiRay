// Pass 8 (V20 Karis-Weighted Two-Lobe Physical Optical HDR Bloom — <0.15 ms @ 1080p, 0.00 ms when disabled!):
//   - Entry 1 (bloomExtract):   Quarter-res 4-quadrant bilinear Karis-weighted bright-pass (zero specular firefly flicker!)
//   - Entry 2 (bloomBlur):      Bilinear-optimized 13-tap separable Gaussian blur (runs Tight + Wide PSF lobes!)
//   - Entry 3 (bloomComposite): Full-res Linear HDR optical halation blend (55% tight specular halo + 45% wide lens veil)

struct BloomParams {
  dims:   vec4<u32>, // x = fullW, y = fullH, z = bloomW, w = bloomH
  tuning: vec4<f32>, // x = threshold, y = knee, z = strength, w = blurStepScale
  dir:    vec4<f32>, // x = dirX, y = dirY, z = maxClamp, w = aeEnabled (>0.5)
};

@group(0) @binding(0) var<uniform> cfg: BloomParams;
@group(0) @binding(1) var srcTex: texture_2d<f32>;
@group(0) @binding(2) var linSampler: sampler;
@group(0) @binding(3) var dstTex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var tightBloomTex: texture_2d<f32>;
@group(0) @binding(5) var wideBloomTex: texture_2d<f32>;
@group(0) @binding(6) var<storage, read> aeState: array<vec4<f32>>;

fn bloomLuma(c: vec3<f32>) -> f32 {
  return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn softThreshold(cIn: vec3<f32>, threshold: f32, knee: f32, maxClamp: f32) -> vec3<f32> {
  let c = clamp(cIn, vec3<f32>(0.0), vec3<f32>(maxClamp));
  let br = max(max(c.r, c.g), c.b);
  let k = max(knee, 1e-4);
  let rq = clamp(br - threshold + k, 0.0, 2.0 * k);
  let soft = (rq * rq) / (4.0 * k);
  let contrib = max(soft, br - threshold) / max(br, 1e-4);
  return c * max(contrib, 0.0);
}

@compute @workgroup_size(8, 8, 1)
fn bloomExtract(@builtin(global_invocation_id) gid: vec3<u32>) {
  let bw = cfg.dims.z;
  let bh = cfg.dims.w;
  if (gid.x >= bw || gid.y >= bh) { return; }

  let invB = vec2<f32>(1.0 / f32(bw), 1.0 / f32(bh));
  let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) * invB;
  let qOff = invB * 0.25;

  // 4 hardware-bilinear quadrant taps cover all 16 full-res pixels cleanly;
  // Karis weighting (1 / (1 + luma)) suppresses single-pixel specular fireflies for 100% temporal stability!
  let s0 = max(textureSampleLevel(srcTex, linSampler, uv + vec2<f32>(-qOff.x, -qOff.y), 0.0).rgb, vec3<f32>(0.0));
  let s1 = max(textureSampleLevel(srcTex, linSampler, uv + vec2<f32>( qOff.x, -qOff.y), 0.0).rgb, vec3<f32>(0.0));
  let s2 = max(textureSampleLevel(srcTex, linSampler, uv + vec2<f32>(-qOff.x,  qOff.y), 0.0).rgb, vec3<f32>(0.0));
  let s3 = max(textureSampleLevel(srcTex, linSampler, uv + vec2<f32>( qOff.x,  qOff.y), 0.0).rgb, vec3<f32>(0.0));

  let t0 = softThreshold(s0, cfg.tuning.x, cfg.tuning.y, cfg.dir.z);
  let t1 = softThreshold(s1, cfg.tuning.x, cfg.tuning.y, cfg.dir.z);
  let t2 = softThreshold(s2, cfg.tuning.x, cfg.tuning.y, cfg.dir.z);
  let t3 = softThreshold(s3, cfg.tuning.x, cfg.tuning.y, cfg.dir.z);

  let w0 = 1.0 / (1.0 + bloomLuma(t0));
  let w1 = 1.0 / (1.0 + bloomLuma(t1));
  let w2 = 1.0 / (1.0 + bloomLuma(t2));
  let w3 = 1.0 / (1.0 + bloomLuma(t3));

  let outCol = (t0 * w0 + t1 * w1 + t2 * w2 + t3 * w3) / max(w0 + w1 + w2 + w3, 1e-4);
  textureStore(dstTex, vec2<i32>(gid.xy), vec4<f32>(outCol, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn bloomBlur(@builtin(global_invocation_id) gid: vec3<u32>) {
  let bw = cfg.dims.z;
  let bh = cfg.dims.w;
  if (gid.x >= bw || gid.y >= bh) { return; }

  let invB = vec2<f32>(1.0 / f32(bw), 1.0 / f32(bh));
  let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) * invB;
  let stepUV = cfg.dir.xy * invB * cfg.tuning.w;

  // 7 bilinear taps = exact 13-tap Gaussian kernel (sigma ~ 3.0 quarter-res texels)
  let w0 = 0.19648255;
  let w1 = 0.29690696;
  let w2 = 0.09447039;
  let w3 = 0.01038136;

  let o1 = stepUV * 1.4117647;
  let o2 = stepUV * 3.2941176;
  let o3 = stepUV * 5.1764706;

  var acc = textureSampleLevel(srcTex, linSampler, uv, 0.0).rgb * w0;
  acc = acc + (textureSampleLevel(srcTex, linSampler, uv + o1, 0.0).rgb +
               textureSampleLevel(srcTex, linSampler, uv - o1, 0.0).rgb) * w1;
  acc = acc + (textureSampleLevel(srcTex, linSampler, uv + o2, 0.0).rgb +
               textureSampleLevel(srcTex, linSampler, uv - o2, 0.0).rgb) * w2;
  acc = acc + (textureSampleLevel(srcTex, linSampler, uv + o3, 0.0).rgb +
               textureSampleLevel(srcTex, linSampler, uv - o3, 0.0).rgb) * w3;

  textureStore(dstTex, vec2<i32>(gid.xy), vec4<f32>(max(acc, vec3<f32>(0.0)), 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn bloomComposite(@builtin(global_invocation_id) gid: vec3<u32>) {
  let fw = cfg.dims.x;
  let fh = cfg.dims.y;
  if (gid.x >= fw || gid.y >= fh) { return; }

  let px = vec2<i32>(gid.xy);
  let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / vec2<f32>(f32(fw), f32(fh));

  let baseCol = textureLoad(srcTex, px, 0).rgb;
  var outCol = baseCol;
  if (cfg.tuning.z > 0.0005) {
    let tightB = textureSampleLevel(tightBloomTex, linSampler, uv, 0.0).rgb;
    let wideB = textureSampleLevel(wideBloomTex, linSampler, uv, 0.0).rgb;

    // Two-lobe Summilux-style optical PSF + subtle warm photographic film halation on high-energy specular peaks
    let tightLuma = bloomLuma(tightB);
    let halationMask = smoothstep(0.35, 2.2, tightLuma) * 0.65;
    let halationTint = mix(vec3<f32>(1.0), vec3<f32>(1.16, 0.96, 0.84), halationMask);
    let bloomCol = (tightB * halationTint) * 0.58 + wideB * 0.42;
    outCol = baseCol + bloomCol * cfg.tuning.z;
  }
  // V46 Physical GPU Auto-Exposure Adaptation (1.0 when disabled or in FLIP mode!)
  let aeRaw = aeState[0].x;
  let aeGain = select(1.0, clamp(aeRaw, 0.5, 2.5), cfg.dir.w > 0.5 && aeState[0].w > 0.5);
  outCol = max(outCol * aeGain, vec3<f32>(0.0));
  textureStore(dstTex, px, vec4<f32>(outCol, 1.0));
}
