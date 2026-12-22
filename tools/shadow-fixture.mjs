// Build the same v0, e1, e2 and endpoint arrays used during SDK scene preparation.
import {Vector3} from 'three/webgpu'

export function packed(mesh) {
  const g=mesh.index?mesh.toNonIndexed():mesh
  const pos=g.getAttribute('position')
  const count=pos.count/3
  const geom=new Float32Array(12*count)
  const ends=new Float32Array(6*count)
  g.computeBoundingBox()
  for(let i=0;i<count;i++){
    const a=new Vector3().fromBufferAttribute(pos,i*3)
    const b=new Vector3().fromBufferAttribute(pos,i*3+1)
    const c=new Vector3().fromBufferAttribute(pos,i*3+2)
    a.toArray(geom,i*12)
    b.toArray(ends,i*6)
    c.toArray(ends,i*6+3)
    b.sub(a).toArray(geom,i*12+4)
    c.sub(a).toArray(geom,i*12+8)
  }
  return [geom,ends,count,g.boundingBox.min,g.boundingBox.max]
}
