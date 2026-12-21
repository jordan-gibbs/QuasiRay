// Appended to the surfel, ray and ReSTIR uniforms. Copy the same float
// bounds as the TLAS refit. Four lanes per group match the BVH4 slab layout.
// The static slot has no AABB test and never contributes to the union.
export const VISIT_BYTES=416
export function packVisits(tlas:Float32Array,count:number,out:Float32Array){
  if(!Number.isInteger(count)||count<0||count>16||tlas.length<count*40||out.byteLength<VISIT_BYTES)
    throw RangeError('Invalid instance packet layout')
  out.fill(0,0,VISIT_BYTES/4)
  let active=0
  for(let i=0;i<count;i++){
    const j=40*i+32
    if(tlas[j+7]<.5)continue
    const firstMobile=(active&0xfffe)===0
    active|=1<<i
    if(i===0)continue
    const dst=8+24*(i>>2)+(i&3)
    for(let axis=0;axis<3;axis++){
      const lo=tlas[j+axis],hi=tlas[j+4+axis]
      out[dst+axis*4]=lo
      out[dst+12+axis*4]=hi
      out[axis]=firstMobile?lo:Math.min(out[axis],lo)
      out[4+axis]=firstMobile?hi:Math.max(out[4+axis],hi)
    }
  }
  // Every 16-bit mask is represented exactly as f32.
  out[3]=active
}
