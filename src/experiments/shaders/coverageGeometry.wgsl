struct Triangle { origin:vec4f, u:vec4f, v:vec4f }
@group(0) @binding(0) var<storage,read> triangles:array<Triangle>;
struct CoverageFrame {
  transforms:array<mat4x4f,16>,
  rawFromDisplay:vec4f,
  relight:vec4f,
  inverseVP:mat4x4f,
  eye:vec4f,emitters:array<vec4f,16>,capTransforms:array<mat3x3f,16>,spheres:vec4f,
}
@group(0) @binding(1) var<uniform> coverage:CoverageFrame;

@vertex fn project(@builtin(vertex_index) i:u32, @builtin(instance_index) slot:u32) -> @builtin(position) vec4f {
  let tri=triangles[i/3u];
  let local=tri.origin.xyz + select(vec3f(0),tri.u.xyz,i%3u==1u) + select(vec3f(0),tri.v.xyz,i%3u==2u);
  return coverage.transforms[slot]*vec4f(local,1);
}
