import {PerspectiveCamera,Vector3,Ray} from 'three/webgpu'
import {ballColors,type LightBalls} from '../lightBalls'
import {focus} from './scene'

export function fitStudio(camera:PerspectiveCamera,aspect:number){
  camera.fov=Math.min(85,2*Math.atan(Math.tan(17.15*Math.PI/180)*Math.max(1,1.01/aspect))*180/Math.PI)
  camera.aspect=aspect
  camera.updateProjectionMatrix()
}
export function openStudio(camera:PerspectiveCamera,target:Vector3){
  target.fromArray(focus)
  target.y-=.18
  camera.position.copy(target).add(new Vector3(-4.8,2.85,5.64))
  camera.lookAt(target)
  camera.updateMatrixWorld()
}

export function dropStudio(balls:LightBalls,camera:PerspectiveCamera,target:Vector3,first=0){
  balls.clear()
  const front=camera.position.clone().sub(target).setY(0).normalize()
  const right=new Vector3(front.z,0,-front.x)
  const ray=new Ray(new Vector3(),new Vector3(0,-1,0))
  // Use the actual picked surface and the camera's horizontal basis. The
  // launch velocities stagger the bounces without changing gravity.
  for(const [tint,x,z,speed] of [[0,-1.60,.64,-1.56],[1,1.93,.36,-.25],[2,-.12,1.52,-.78]]){
    for(const offset of [0,.25,-.25,.50,-.50]){
      ray.origin.copy(target).addScaledVector(right,x).addScaledVector(front,z+offset).setY(7)
      if(!balls.drop(ray,(first+tint)%ballColors.length))continue
      balls.balls[balls.count-1].velocity.y=speed
      break
    }
  }
}
