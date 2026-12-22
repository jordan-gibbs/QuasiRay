// A light cut and continuous rigid motion are mutually exclusive. Reuse the
// box payload of the cut for contact motion. Leave the first two vectors
// reserved. The active count in the frame flags makes old data unreachable.
import type { DynamicInstanceEntry } from './gpuSceneBvh'

export function packContactMotion(entries: readonly DynamicInstanceEntry[], out: Float32Array) {
  let count = 0
  bodies: for (const body of entries) {
    if (!body.movedThisFrame || !body.root.visible || body.hasTransmissive || body.emissiveCount) continue
    const {localBoundsMin:lo, localBoundsMax:hi} = body
    const a = body.curModelMatrix.elements, b = body.prevModelMatrix.elements
    // Reject scale changes per axis. The other two axes can easily
    // hide a large thickness change on a thin panel.
    for (let j=0; j<12; j+=4) {
      const current = a[j]**2 + a[j+1]**2 + a[j+2]**2
      const previous = b[j]**2 + b[j+1]**2 + b[j+2]**2
      if (current < .81*previous || current > 1.21*previous) continue bodies
    }
    const x = (lo.x+hi.x)*.5, y = (lo.y+hi.y)*.5, z = (lo.z+hi.z)*.5
    const sx = (hi.x-lo.x)*.5, sy = (hi.y-lo.y)*.5, sz = (hi.z-lo.z)*.5
    let radius2 = 0, shift2 = 0, deformation2 = 0
    const base = 8*(count+1)
    if (base+8>out.length) break
    for (let i=0; i<3; i++) {
      // A pivot can lie outside the mesh. Follow the bounds center in both
      // transforms, including off-center rotation about the object's origin.
      const ax=a[i], ay=a[i+4], az=a[i+8]
      const p = ax*x + ay*y + az*z + a[i+12]
      const v = b[i]*x + b[i+4]*y + b[i+8]*z + b[i+12] - p
      out[base+i]=p
      out[base+4+i]=v
      radius2 += (ax*sx)**2 + (ay*sy)**2 + (az*sz)**2
      deformation2 += ((b[i]-ax)*sx)**2 + ((b[i+4]-ay)*sy)**2 + ((b[i+8]-az)*sz)**2
      shift2 += v*v
    }
    // A translation is a poor proxy for a large rotation, scaling, a
    // teleport or an object that is stationary to within numerical error.
    if (!(radius2>1e-12 && shift2>1e-6*radius2 && shift2<.49*radius2 && deformation2<.09*radius2)) continue
    out[base+3]=body.slot
    out[base+7]=1/Math.sqrt(radius2)
    count++
  }
  return count
}
