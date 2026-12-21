import {PerspectiveCamera,Ray,Vector3} from 'three/webgpu'
import {ballColors,type LightBalls} from '../lightBalls'

const up = new Vector3(0,1,0)
const down = new Vector3(0,-1,0)

export function fitView(camera:PerspectiveCamera,aspect:number) {
  // Preserve horizontal clearance for the three emitters on narrow screens.
  camera.fov = Math.min(94,Math.max(42,Math.atan(.53/aspect)*360/Math.PI))
  camera.aspect = aspect
  camera.updateProjectionMatrix()
}

export function openingView(camera:PerspectiveCamera,target:Vector3) {
  target.set(2.04,.60,2.1)
  const distance = 4.4*Math.max(1,.53/(camera.aspect*Math.tan(camera.fov*Math.PI/360)))
  camera.position.set(Math.sin(.34),.246,Math.cos(.34)).multiplyScalar(distance).add(target)
  camera.lookAt(target)
  camera.updateMatrixWorld()
}

// Three drops in a row across the field of view. Sweep for actual support
// at every release, including after the camera moves over a block or stair.
export function dropTrio(balls:LightBalls,camera:PerspectiveCamera,target:Vector3,tint:number) {
  const right = new Vector3(1,0,0).applyQuaternion(camera.quaternion)
  const forward = new Vector3().crossVectors(up,right)
  const ray = new Ray(new Vector3(),down)
  const depth = target.distanceTo(camera.position)
  const width = depth*Math.tan(camera.fov*Math.PI/360)*camera.aspect
  const spacing = Math.min(1,Math.max(.49,width/2.25))
  balls.clear()
  for(const [x,z,side,ahead,fall] of [
    [-1.56,.02,.44,.05,-1.8],
    [1.54,-.56,.02,.28,-.15],
    [-.17,-.28,-.015,-.14,-.6],
  ]){
    const color = (tint + balls.count) % ballColors.length
    for(const offset of [0,.38,-.38,.76,-.76]){
      ray.origin.copy(target).addScaledVector(right,x*spacing).addScaledVector(forward,z*spacing+offset)
      ray.origin.y += 4
      if(!balls.drop(ray,color))continue
      // Initial impulses only. LightBalls integrates the flight and contacts.
      const last = balls.balls[balls.count-1]
      last.velocity.copy(right).multiplyScalar(side).addScaledVector(forward,ahead).setY(fall)
      break
    }
  }
}

export function seedCourt(balls:LightBalls,camera:PerspectiveCamera,target:Vector3) {
  dropTrio(balls,camera,target,0)
  // Open on an actual mid-flight step of the same trio the visitor can drop.
  for(let i=0;i<52;i++)balls.advance(1/180)
}
