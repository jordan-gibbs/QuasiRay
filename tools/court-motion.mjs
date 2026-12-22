// A single repeatable orbit for browser presentation and offscreen GPU
// profiling. Sample the original transforms, independent of frame pacing.
import {Vector3} from 'three/webgpu'

export function courtMotion(world,camera,target,{columnOnly=false}={}){
  const arm=camera.position.clone().sub(target),up=new Vector3(0,1,0)
  const glass=world.objects.get(8),column=world.objects.get(4)
  const z=glass.position.z,x=column.position.x
  return (i,count)=>{
    const angle=i/(count-1)*Math.PI*2
    // Isolate opaque edits without changing the light or column trajectory.
    if(!columnOnly){
      camera.position.copy(arm).applyAxisAngle(up,-.19*(1-Math.cos(angle))).add(target)
      camera.lookAt(target)
      glass.position.z=z+.42*Math.sin(angle*2)
    }
    column.position.x=x+.65*Math.sin(angle)
    if(!Number.isFinite(glass.position.z+column.position.x+camera.position.lengthSq())){
      throw Error('Invalid court replay transforms at frame '+i)
    }
  }
}
