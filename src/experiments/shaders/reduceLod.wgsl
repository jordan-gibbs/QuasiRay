// Pass 2: Bottom-Up Area-Weighted Radiance Reduction (L0 -> L1 and L1 -> L2)

struct Gaussian {
  posArea:    vec4<f32>,
  normalRgh:  vec4<f32>,
  tangentSu:  vec4<f32>,
  bitangSv:   vec4<f32>,
  albedoMet:  vec4<f32>,
  emissiveId: vec4<f32>, // w = childStart
  radCount:   vec4<f32>, // xyz = outgoing radiance, w = childCount
};

struct ReduceParams {
  counts: vec4<u32>, // x = parentCount, y = childTotalCount, z = 0, w = 0
};

@group(0) @binding(0) var<uniform> params: ReduceParams;
@group(0) @binding(1) var<storage, read> children: array<Gaussian>;
@group(0) @binding(2) var<storage, read_write> parents: array<Gaussian>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= params.counts.x) { return; }

  let p = parents[idx];
  let start = u32(max(p.emissiveId.w, 0.0));
  let count = u32(max(p.radCount.w, 0.0));
  let maxEnd = min(start + count, params.counts.y);

  var radSum = vec3<f32>(0.0);
  var areaSum = 0.0;

  for (var i = start; i < maxEnd; i = i + 1u) {
    let c = children[i];
    let a = max(c.posArea.w, 1e-6);
    radSum = radSum + c.radCount.xyz * a;
    areaSum = areaSum + a;
  }

  let avgRad = radSum / max(areaSum, 1e-6);
  parents[idx].radCount = vec4<f32>(avgRad, p.radCount.w);
}
