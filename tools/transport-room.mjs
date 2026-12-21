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

// Daylight transport under independent rigid motion. Keep the camera and sun
// fixed so an error near a contact cannot be attributed to a moving light.
export function contactStage(){
  const scene=new T.Scene(),shell=new T.Group(),objects=new Map()
  const sun=new T.DirectionalLight()
  sun.userData.shadowRadius=.045
  scene.add(sun,sun.target,shell)
  const shape=(geo,color,roughness,x,y,z,dynamic=false)=>{
    const mesh=new T.Mesh(geo,new T.MeshStandardMaterial({color,roughness}))
    mesh.position.set(x,y,z)
    if(dynamic){objects.set(objects.size+1,mesh);scene.add(mesh)}
    else shell.add(mesh)
    return mesh
  }
  shape(new T.BoxGeometry(18,.2,15),0xdbd5c8,.65,0,-.1,1)
  shape(new T.BoxGeometry(15,7,.2),0xbabbb4,.62,0,3.5,-3.2)
  for(let j=0;j<4;j++)shape(new RoundedBoxGeometry(2,.45,1.35,2,.025),
    0xede8df,.43,1.85,.225+.45*j,-1.65-.20*j)
  const cone=shape(new T.CylinderGeometry(.67,.91,1.66,80),0xd66634,.44,0,.83,0,true)
  const panel=shape(new RoundedBoxGeometry(1.35,1.5,.71,3,.055),0x33689e,.32,0,.75,0,true)
  const sphere=shape(new T.SphereGeometry(.46,64,36),0xf6f1d4,.26,0,.46,0,true)
  function pose(frame){
    const t=(frame+1)*2*Math.PI/72
    cone.position.x=-1.78+1.19*Math.sin(t)
    cone.position.z=.1+.15*Math.sin(2*t)
    panel.position.x=1.85+.71*Math.cos(1.5*t)
    panel.position.z=.24+.4*Math.sin(t)
    panel.rotation.y=.24+.64*Math.sin(1.5*t)
    sphere.position.set(.06+1.18*Math.cos(t),.46+.52*Math.max(0,Math.sin(t*2)),1.87)
    scene.updateMatrixWorld(true)
  }
  pose(-1)
  return {scene,shell,sun,objects,pose,dispose(){
    scene.traverse(o=>{if(o.isMesh){o.geometry.dispose();o.material.dispose()}})
    scene.clear()
  }}
}

// A second pass through the same transforms under moving colored sources.
// The high lights clear the tops of the props. The low light passes in
// front of them and stays clear of the sphere at the top of its bounce.
export function crossingLights(world,radius){
  const balls=[0xffaf75,0x66b7ff,0xff6bb5].map((color,i)=>{
    const lamp=new T.PointLight(color,[2.8,3.1,.95][i])
    Object.assign(lamp.userData,{visibleSphere:true,radius,shadowRadius:radius})
    world.scene.add(lamp)
    return {lamp}
  })
  let t=0
  function advance(dt){
    t+=dt
    const a=t*Math.PI*2
    balls[0].lamp.position.set(-1.2+1.7*Math.sin(a),2.18+.22*Math.cos(2*a),.7+.52*Math.cos(a))
    balls[1].lamp.position.set(1.66-1.4*Math.sin(a),2.04+.25*Math.sin(a),-.4+.6*Math.sin(1.8*a))
    balls[2].lamp.position.set(-2.1*Math.cos(.8*a),.72+.33*Math.cos(2*a),2.85)
    for(const {lamp} of balls)lamp.updateMatrixWorld(true)
  }
  advance(0)
  return {balls,advance,dispose(){for(const {lamp} of balls)lamp.removeFromParent()}}
}
