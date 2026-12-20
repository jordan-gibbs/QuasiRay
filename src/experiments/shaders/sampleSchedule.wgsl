// One source of truth for the queue, direct dispatch and ReSTIR neighbors.
// A one-pixel pan can indefinitely follow one proposal if parity only flips
// with the low frame bit. The four-frame sequence 0,1,1,0 breaks that lock.
fn proposalParity(frame: u32) -> u32 {
  return (frame ^ (frame >> 1u)) & 1u;
}

// A linear tile phase can move with the camera, starving whole strips.
// Preserve 8x8 locality for visibility and NEE. Each stationary sample
// still has a bounded refresh interval and sees both proposals.
fn refreshOffset(p: vec2<u32>) -> u32 {
  let key = ((p.x >> 3u) * 1664525u) ^ ((p.y >> 3u) * 1013904223u);
  let hash = (key ^ (key >> 16u)) * 0x7feb352du;
  return (hash ^ (hash >> 15u)) & 0xffffffu;
}
