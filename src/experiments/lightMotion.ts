// Normalize point-light motion by its reach in local scene units.
// Use its inverse-square reach at four units of peak incident intensity,
// bounded by one eighth of the scene diagonal for very bright lights.
// The diagnostic wide variant doubles these length scales.
// The renderer still validates receiver histories and traces new shadows.
export function pointMotion(now:Float32Array,prev:Float32Array,offset:number,diagonal:number,wide=false){
  const x=now[offset]-prev[offset],y=now[offset+1]-prev[offset+1],z=now[offset+2]-prev[offset+2]
  if(x===0 && y===0 && z===0)return 0
  const peak=Math.max(0,prev[offset+4],prev[offset+5],prev[offset+6])
  const reach=Math.max(.001,Math.min(diagonal*(wide ? .25 : .125),Math.max(prev[offset+7],(wide?1:.5)*Math.sqrt(peak))))
  return Math.max(2e-4,Math.sqrt(x*x+y*y+z*z)/reach)
}
