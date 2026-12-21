import * as T from 'three/webgpu'
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js'
import type { HdriEnvData } from '../../src/sdk/index'

export type Vec = [number,number,number]

export class World {
  readonly scene=new T.Scene()
  readonly shell=new T.Group()
  readonly sun=new T.DirectionalLight()
  readonly fill=new T.RectAreaLight()
  readonly objects=new Map<number,T.Group>()

  constructor() {
    this.scene.add(this.shell,this.sun,this.sun.target,this.fill)
    this.scene.background=new T.Color(0xb7cee0)
    this.sun.userData.shadowRadius=.009
    this.fill.intensity=0
  }

  dispose(){
    const resources=new Set<T.BufferGeometry | T.Material | T.Texture>()
    this.scene.traverse(mesh=>{
      if(!(mesh instanceof T.Mesh))return
      resources.add(mesh.geometry)
      for(const material of [mesh.material].flat()){
        resources.add(material)
        for(const value of Object.values(material))if(value instanceof T.Texture)resources.add(value)
      }
    })
    for(const resource of resources){
      if(resource instanceof T.Texture)(resource.image as ImageBitmap)?.close?.()
      resource.dispose()
    }
    this.scene.clear()
  }
}

export const courtLooks = {
  dusk: {angle:160, elevation:9, power:13, exposure:.31*.22, tint:0x779aff, mix:.65},
  daylight: {angle:132, elevation:34, power:100, exposure:.31, tint:0xff993c, mix:.14},
} as const
export const duskExposure=courtLooks.dusk.exposure

// A single sun and a sunless procedural sky. Neither the transport links
// nor the collision world need to be rebuilt when the time of day changes.
export function lightCourt(world:World,look:keyof typeof courtLooks,angle:number,elevation:number,power:number,color?:number){
  const a=angle*Math.PI/180,e=elevation*Math.PI/180
  const {tint,mix}=courtLooks[look]
  world.sun.position.set(Math.sin(a)*Math.cos(e),Math.sin(e),Math.cos(a)*Math.cos(e)).multiplyScalar(20)
  if(color===undefined)world.sun.color.setHex(0xffffff).lerp(new T.Color(tint),mix)
  else world.sun.color.setHex(color)
  world.sun.intensity=4.3*power/100
  world.sun.updateMatrixWorld()
}

export function makeCourt(){
  const world=new World()
  court(world.shell)
  const {angle,elevation,power}=courtLooks.dusk
  lightCourt(world,'dusk',angle,elevation,power)
  const block=new T.Mesh(new RoundedBoxGeometry(1,1,1,3,.023),plaster(.52))
  const sphere=new T.Mesh(new T.SphereGeometry(.5,64,40),plaster(.24))
  const column=new T.Mesh(new T.CylinderGeometry(.41,.41,1.92,72),plaster(.52))
  const glass=new T.Mesh(new T.SphereGeometry(.5,96,64),new T.MeshPhysicalMaterial({
    transmission:1,ior:1.5,thickness:1,roughness:.015,metalness:0,
    attenuationColor:new T.Color(0xe2f9f6),attenuationDistance:1.5,
  }))
  function place(mesh:T.Mesh,pos:Vec,size:number,degrees=0){
    const group=new T.Group()
    const child=mesh.clone()
    child.position.y=mesh===column?.96:.5
    group.add(child)
    group.position.fromArray(pos)
    group.rotation.y=degrees*Math.PI/180
    group.scale.setScalar(size)
    world.objects.set(world.objects.size+1,group)
    world.scene.add(group)
  }
  place(block,[-1.54,0,.14],1.08,12)
  place(sphere,[-1.54,1.08,.14],1.2)
  place(block,[1.3,0,1.21],.93,-16)
  place(column,[2.27,0,-1.91],1.55)
  place(sphere,[-.3,0,2.15],.68)
  place(block,[-6.53,1.62,-1.35],1.37,17)
  place(column,[-4.78,1.62,-2.38],1.2)
  place(glass,[2.92,0,2.38],1.14)
  world.scene.updateMatrixWorld(true)
  return world
}
export function skyMap():HdriEnvData {
  const width=128, height=64
  const marginalCdf = new Float32Array(height)
  const conditionalCdf = new Float32Array(width*height)
  const rgba16f = new Uint16Array(width*height*4)
  let total=0
  for(let y=0;y<height;y++){
    const t=Math.PI*(y+0.5)/height
    const c=new T.Color(1.5,1.63,1.86)
    if (y<height/2) c.lerp(new T.Color(0.19,0.55,1.21), Math.pow(Math.cos(t),0.35))
    else c.lerp(new T.Color(0.37,0.38,0.4), Math.min(1,-Math.cos(t)*6))
    const pixel=[c.r,c.g,c.b,1].map(v=>T.DataUtils.toHalfFloat(v))
    total+=(0.2126*c.r+0.7152*c.g+0.0722*c.b)*Math.sin(t)
    marginalCdf[y]=total
    for(let x=0;x<width;x++){
      conditionalCdf[y*width+x]=(x+1)/width
      rgba16f.set(pixel,(y*width+x)*4)
    }
  }
  for(let y=0;y<height;y++) marginalCdf[y]/=total
  marginalCdf[height-1]=1
  return {name:'Day sky',width,height,rgba16f,marginalCdf,conditionalCdf,totalLuminance:total*2*Math.PI**2/height,sunDir:[0,1,0]}
}

function plaster(roughness=0.63) {
  return new T.MeshStandardMaterial({color:0xf4f4f2,roughness})
}

function court(shell:T.Group) {
  const wall=plaster(), floor=plaster(0.47)
  function slab(x:number,y:number,z:number,w:number,h:number,d:number,mat=wall) {
    const block=new T.Mesh(new RoundedBoxGeometry(w,h,d,1,0.014),mat)
    block.position.set(x,y+h/2,z)
    shell.add(block)
  }
  // The walkway wraps behind the arcade and around the stair landing.
  slab(0,-0.28,0,32,0.28,32,floor)
  for(const s of [-1,1]){
    slab(s*15.8,0,0,0.4,2.3,31.2)
    slab(0,0,s*15.8,32,2.3,0.4)
  }
  const arches = new T.Shape()
  arches.moveTo(-8,0)
  for(let i=0;i<4;i++){
    const x=-6+i*4
    arches.lineTo(x-1.52,0)
    arches.lineTo(x-1.52,2.9)
    arches.absarc(x,2.9,1.52,Math.PI,0,true)
    arches.lineTo(x+1.52,0)
  }
  arches.lineTo(8,0); arches.lineTo(8,5.65); arches.lineTo(-8,5.65); arches.closePath()
  const arcade=new T.Mesh(new T.ExtrudeGeometry(arches,{depth:0.84,bevelSegments:2,bevelSize:0.016,bevelThickness:0.016,curveSegments:40}),wall)
  arcade.position.set(0,0.005,-5.5)
  shell.add(arcade)
  slab(0,5.65,-6.04,16.3,0.19,3.05)
  slab(-10.6,0,-4.95,5.2,5.65,1.1)
  slab(10.6,0,-4.95,5.2,5.65,1.1)
  slab(-8.65,0,0.05,0.72,7.6,10.2)
  slab(-5.98,0,-1.9,4.64,1.62,4.7)
  for(let i=0;i<9;i++) slab(-5.98,0,0.64+i*0.38,4.64,1.62-0.18*i,0.38)
  // An open colonnade with a slatted canopy.
  for(let i=0;i<7;i++) {
    slab(7.3,0,-3.8+i*2.6,0.62,4.3,0.65)
    slab(10,4.3,-3.8+i*2.6,6.3,0.28,0.66)
    slab(10,4.3,-2.5+i*2.6,6.3,0.28,0.32)
  }
  slab(7.3,4.04,4.62,0.69,0.26,17.6)
  slab(12.6,0,4.62,0.9,4.3,17.6)
  slab(-4.8,0,11.8,15.2,3.5,0.65)
  slab(-10.2,0,8.7,2.3,5.5,2.4)
  slab(-11.9,0,1,1.8,3,6)
  slab(-7,0,-12.9,6,6.9,1.5)
  slab(2.55,0,-12.9,7.5,4,1.5)
  for(let i=0;i<5;i++) slab(1.1+i*1.25,0,-9.86,0.42,5.4-i*0.45,1.6)
}
