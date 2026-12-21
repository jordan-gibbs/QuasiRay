// One record for each 8x8 footprint. Gather only fresh samples on the
// anchor surface. Previous illumination has a negative alpha and is never
// fed through this filter, including when the adaptive queue is sparse.
struct TileParams {
  dims: vec4u,
  cfg: vec4u,
  tuning: vec4f,
};
struct Footprint {
  position: vec4f,  // anchor position, effective sample count
  surface: vec4f,   // geometric normal, identity
  light: vec4f,     // irradiance mean, variance of luminance
  center: vec4f,    // weighted trace centroid and unused lanes
};
@group(0) @binding(0) var<uniform> params: TileParams;
@group(0) @binding(1) var positions: texture_2d<f32>;
@group(0) @binding(2) var normals: texture_2d<f32>;
@group(0) @binding(3) var indirect: texture_2d<f32>;
@group(0) @binding(4) var<storage,read_write> outputTiles: array<Footprint>;
var<workgroup> sums: array<vec4f,64>;
var<workgroup> centers: array<vec3f,64>;

@compute @workgroup_size(8,8)
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane:u32,
        @builtin(local_invocation_id) local:vec3u) {
  let start = group.xy * 8u;
  let last = params.dims.xy - 1u;
  let center = min(start + 4u,last);
  let coord = vec2i(min(center*params.cfg.x,params.dims.zw-1u));
  let anchor = textureLoad(positions,coord,0);
  let geom = textureLoad(normals,coord,0);
  let pixel = start + local.xy;
  let p = min(pixel,last);
  let fc = vec2i(min(p*params.cfg.x,params.dims.zw-1u));
  let wp = textureLoad(positions,fc,0);
  let n = textureLoad(normals,fc,0);
  let d = wp.xyz-anchor.xyz;
  let sample = textureLoad(indirect,vec2i(p),0);
  let valid = all(pixel<=last) && anchor.w>0.5 && wp.w>0.5 && n.w==geom.w && geom.w>=0.0 &&
    sample.w>=0.0 && dot(n.xyz,geom.xyz)>0.985 &&
    max(abs(dot(d,n.xyz)),abs(dot(d,geom.xyz))) < min(0.006,params.tuning.z);
  let y = dot(sample.rgb,vec3f(0.2126,0.7152,0.0722));
  sums[lane] = select(vec4f(0.0),vec4f(sample.rgb,y*y),valid);
  centers[lane] = select(vec3f(0.0),vec3f(vec2f(p),1.0),valid);
  for (var i=32u; i>0u; i >>= 1u) {
    workgroupBarrier();
    if (lane<i) {
      sums[lane] += sums[lane+i];
      centers[lane] += centers[lane+i];
    }
  }
  if (lane==0u) {
    let count = centers[0].z;
    let m = sums[0]/max(count,1.0);
    let lum = dot(m.rgb,vec3f(0.2126,0.7152,0.0722));
    let index = group.y*((params.dims.x+7u)/8u)+group.x;
    outputTiles[index] = Footprint(vec4f(anchor.xyz,count),geom,
      vec4f(m.rgb,max(0.0,m.w-lum*lum)),vec4f(centers[0].xy/max(count,1.0),0.0,0.0));
  }
}
