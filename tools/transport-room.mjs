// Enclosed, colored test room. The slats and the partition are separate
// meshes. Both sides of the partition should keep their own bounce colors.
import * as T from 'three/webgpu'
import {RoundedBoxGeometry} from 'three/addons/geometries/RoundedBoxGeometry.js'

export function transportRoom(){
  const scene=new T.Scene(),shell=new T.Group(),objects=new Map()
  const sun=new T.DirectionalLight()
  sun.userData.shadowRadius=.009
  scene.add(sun,sun.target,shell)
  const paint=(color,roughness=.68)=>new T.MeshStandardMaterial({color,roughness})
  const plaster=paint(0xe5dfd9),cobalt=paint(0x275499),rust=paint(0xb44b24)
  const shape=(geometry,material,x,y,z,mobile=false)=>{
    const mesh=new T.Mesh(geometry,material)
    mesh.position.set(x,y,z)
    if(mobile){scene.add(mesh);objects.set(objects.size+1,mesh)}
    else shell.add(mesh)
    return mesh
  }
  const box=(x,y,z,w,h,d,material=plaster)=>shape(new T.BoxGeometry(w,h,d),material,x,y,z)
  box(0,-.09,1,10,.18,12,paint(0xbdb9b0,.44))
  box(0,2.25,-5.06,10,4.5,.12)
  box(-5.06,2.25,1,.12,4.5,12,rust)
  box(5.06,2.25,1,.12,4.5,12,cobalt)
  box(0,2.25,7.06,10,4.5,.12)
  box(-1.55,4.56,1,6.9,.12,12)
  box(3.9,4.56,1,2.2,.12,12)
  box(2.35,4.56,3.5,.9,.12,7)
  box(2.35,4.56,-4.45,.9,.12,1.1)
  box(-.46,1.32,-2.92,.04,2.64,2.36)
  for(let i=0;i<7;i++)box(-3.25+i*.38,1.29,-1.68,.108,2.58,.145)
  box(-2.11,2.65,-1.68,2.39,.14,.18)
  const seat=paint(0x55724e,.54)
  shape(new RoundedBoxGeometry(2.25,.45,.95,2,.033),seat,1.67,.225,-1.14,true).rotation.y=-.24
  shape(new T.SphereGeometry(.42,64,32),new T.MeshPhysicalMaterial({
    transmission:1,ior:1.51,roughness:.02,thickness:.75,attenuationColor:0xe0fff8,attenuationDistance:1.4
  }),1.38,.87,-1.21,true)
  shape(new T.CylinderGeometry(.38,.49,1.66,48),paint(0xe2cc8e,.27),-1.96,.83,.27,true)
  scene.updateMatrixWorld(true)
  return {scene,shell,sun,objects,dispose(){
    const resources=new Set()
    scene.traverse(o=>{if(o.isMesh){resources.add(o.geometry);resources.add(o.material)}})
    for(const r of resources)r.dispose()
    scene.clear()
  }}
}

export function roomView(camera,target){
  camera.position.set(.21,1.73,5.7)
  target.set(-.09,1.35,-1.52)
  camera.lookAt(target);camera.updateMatrixWorld()
}

export function roomLights(world,radius){
  const balls=[]
  let t=0
  function clear(){
    for(const {lamp} of balls)lamp.removeFromParent()
    balls.length=0
  }
  function advance(dt){
    t+=dt
    const a=t*Math.PI
    balls[0].lamp.position.set(-2.1-1.05*Math.cos(1.25*a),1.65+.58*Math.sin(1.55*a),-3.67)
    balls[1].lamp.position.set(2.26+1.32*Math.sin(a-.9),1.74+.48*Math.cos(2*a),-3.28+.37*Math.sin(a))
    balls[2].lamp.position.set(-1.25*Math.sin(1.5*a+.27),1.43+.64*Math.cos(2.3*a),1.18+.24*Math.sin(2.15*a))
    for(const {lamp} of balls)lamp.updateMatrixWorld(true)
  }
  function reset(){
    clear();t=0
    for(const [color,power] of [[0xff9e63,5.3],[0x54afff,4.3],[0xffebdc,1.78]]){
      const lamp=new T.PointLight(color,power)
      Object.assign(lamp.userData,{visibleSphere:true,radius,shadowRadius:radius})
      world.scene.add(lamp)
      balls.push({lamp})
    }
    advance(0)
  }
  return {balls,reset,advance,clear,dispose:clear}
}
