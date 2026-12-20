import * as T from 'three/webgpu'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { MeshBVH } from 'three-mesh-bvh'
import { World, type Vec } from '../world'
import { applyFruitFinish } from '../../../src/scenes/fruitFinish'
import type { HdriEnvData } from '../../../src/sdk/index'

// The same CC0 Poly Haven models, orientation and finish as Kitchen Orbit.
// Work in kitchen units until the entire assembly is scaled to the physics rig.
const scans=[
  ['Board', import.meta.env.BASE_URL+'assets/orbit/wooden_cutting_board.glb',1.325,0,.016,0,0,0,0,.69,0,0],
  ['Apple',import.meta.env.BASE_URL+'assets/orbit/food_apple_01.glb',1.75,.1043,.1071,-.00997,.59+Math.PI/2,.00356,.98,.90,.38,.14],
  ['Lime',import.meta.env.BASE_URL+'assets/orbit/food_lime_01.glb',1.75,-.027,.022,-.15,-.63,1.58,.20,.90,.34,.16],
  ['Pomegranate',import.meta.env.BASE_URL+'assets/orbit/food_pomegranate_01.glb',1.61,.092,-.084,.12,-.485,-.16,.72,.77,.28,.18],
] as const

export function seatOnBoard(board:T.Group,fruit:T.Group[]) {
  const mesh=board.getObjectByProperty('isMesh',true) as T.Mesh
  const surface=mesh.geometry.clone().applyMatrix4(mesh.matrixWorld)
  try {
    const tree=new MeshBVH(surface)
    const top=tree.getBoundingBox(new T.Box3()).max.y
    const ray=new T.Ray(new T.Vector3(),new T.Vector3(0,-1,0))
    const p=new T.Vector3()
    for(const scan of fruit){
      let correction=-Infinity
      scan.traverse(mesh=>{
        if(!(mesh instanceof T.Mesh))return
        const attr=mesh.geometry.getAttribute('position')
        for(let i=0;i<attr.count;i++){
          p.fromBufferAttribute(attr,i).applyMatrix4(mesh.matrixWorld)
          if(top-p.y<=correction)continue
          ray.origin.set(p.x,top+.01,p.z)
          const hit=tree.raycastFirst(ray,T.DoubleSide)
          if(hit)correction=Math.max(correction,hit.point.y-p.y)
        }
      })
      if(!Number.isFinite(correction))throw Error('No board under '+scan.name)
      scan.position.y+=correction
      scan.updateMatrixWorld(true)
    }
  }finally{surface.dispose()}
}

async function scan(file:typeof scans[number],loader:Pick<GLTFLoader,'loadAsync'>){
  const [name,url,scale,x,z,rx,ry,rz,wax,spec,weight,thickness]=file
  const {scene}=await loader.loadAsync(url)
  scene.traverse(mesh=>{
    if(!(mesh instanceof T.Mesh))return
    const geo=mesh.geometry
    if(geo.index && geo.attributes.uv && !geo.attributes.tangent)geo.computeTangents()
    const src=mesh.material as T.MeshStandardMaterial
    const material=new T.MeshPhysicalMaterial({
      color:src.color, map:src.map,roughnessMap:src.roughnessMap,roughness:src.roughness,
      metalness:src.metalness,metalnessMap:src.metalnessMap,side:src.side,
      aoMap:src.aoMap,aoMapIntensity:src.aoMapIntensity,normalMap:src.normalMap,normalScale:src.normalScale,
      ior:name==='Apple'||name==='Board'?1.45:1.44,specularIntensity:spec,
      clearcoat:name==='Apple'?.03:0,clearcoatRoughness:.29,
    })
    if(wax)applyFruitFinish(material,wax)
    if(weight)material.userData.sss={profile:'fruit',weight,thickness}
    for(const tex of [material.map,material.normalMap,material.roughnessMap,material.aoMap]){
      if(tex){tex.anisotropy=16;tex.minFilter=T.LinearMipmapLinearFilter;tex.needsUpdate=true}
    }
    mesh.material=material
    src.dispose()
    mesh.castShadow=mesh.receiveShadow=true
  })
  const pivot=new T.Group().add(scene)
  scene.scale.setScalar(scale)
  scene.rotation.set(rx,0,rz)
  const bounds=new T.Box3().setFromObject(pivot,true)
  const center=bounds.getCenter(new T.Vector3())
  pivot.position.set(-center.x,-bounds.min.y,-center.z)
  const holder=new T.Group().add(pivot)
  holder.name=name
  holder.position.set(x,0,z)
  holder.rotation.y=ry
  holder.updateMatrixWorld(true)
  return holder
}

// A soft, azimuthally invariant fill with no baked key or window reflection.
export function studioFill():HdriEnvData {
  const width=128,height=64
  const marginalCdf=new Float32Array(height),conditionalCdf=new Float32Array(width*height)
  const rgba16f=new Uint16Array(4*width*height)
  let total=0
  for(let y=0;y<height;y++){
    const theta=Math.PI*(y+.5)/height
    const intensity=.63+.35*Math.cos(theta)
    const v=T.DataUtils.toHalfFloat(intensity)
    total+=intensity*Math.sin(theta)
    marginalCdf[y]=total
    for(let x=0;x<width;x++){
      const i=y*width+x
      conditionalCdf[i]=(x+1)/width
      rgba16f.set([v,v,v,0x3c00],4*i)
    }
  }
  for(let i=0;i<height;i++)marginalCdf[i]/=total
  marginalCdf[height-1]=1
  return {name:'Neutral studio',width,height,marginalCdf,conditionalCdf,rgba16f,
    totalLuminance:total*2*Math.PI**2/height,sunDir:[0,1,0]}
}

export const focus:Vec=[.45,1.12,.28]
export const scale=10

export async function setupStudio(onAsset:(n:number)=>void,loader:Pick<GLTFLoader,'loadAsync'>=new GLTFLoader()){
  const world=new World()
  let count=0
  const [board,...food]=await Promise.all(scans.map(async item=>{
    const loaded=await scan(item,loader)
    onAsset(++count)
    return loaded
  }))
  seatOnBoard(board,food)
  const subject=new T.Group().add(board,...food)
  subject.scale.setScalar(scale)
  subject.rotation.y=-.25
  // A seamless white sweep around the table keeps the background continuous
  // through a full orbit. The same meshes receive light and ball collisions.
  const white=new T.MeshStandardMaterial({color:0xf8f8f6,roughness:.64})
  const floor=new T.Mesh(new T.CircleGeometry(10,96),white)
  floor.rotation.x=-Math.PI/2
  const path:T.Vector2[]=[]
  for(let i=0;i<=24;i++){
    const a=i/24*Math.PI/2
    path.push(new T.Vector2(10+3*Math.sin(a),3-3*Math.cos(a)))
  }
  path.push(new T.Vector2(13,9.5))
  const cove=new T.Mesh(new T.LatheGeometry(path.reverse(),96),white)
  world.shell.add(floor,cove,subject)
  world.sun.userData.shadowRadius=.075
  world.fill.width=4.2
  world.fill.height=3.7
  world.scene.updateMatrixWorld(true)
  return world
}

export function lightStudio(world:World,degrees:number,strength:number,color:number){
  const a=degrees*Math.PI/180
  const key=new T.Vector3(Math.sin(a),.89,Math.cos(a)).normalize()
  world.sun.position.copy(key).multiplyScalar(18)
  world.sun.color.setHex(color)
  world.sun.intensity=3.75*strength
  world.fill.color.setHex(color)
  world.fill.intensity=4.2*strength
  world.fill.position.copy(key).multiplyScalar(7.4)
  world.fill.lookAt(...focus)
  world.scene.updateMatrixWorld(true)
}
