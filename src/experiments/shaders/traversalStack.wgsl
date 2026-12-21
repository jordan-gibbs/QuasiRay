// One 32-entry BVH stack per executing invocation in a 64-lane workgroup.
// Store equal depths consecutively. Each lane owns a disjoint column even
// when the contact pass steals a ray from another pixel. No barriers needed.
// Walkers reuse these 8 KiB sequentially. Never nest a walk on a live stack.
var<workgroup> traversalStack: array<u32, 2048>;
var<private> traversalLane: u32;

fn traversalIndex(depth: i32) -> u32 {
  return u32(depth) * 64u + traversalLane;
}
