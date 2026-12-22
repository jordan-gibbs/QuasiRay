// The Node and browser replays use the same object transforms, lights and
// trajectory. Texture decoding belongs to the respective host.
import * as T from 'three/webgpu'

function stand(subject) {
  const box=new T.Box3().setFromObject(subject)
  if(box.isEmpty())throw new Error('Empty scan')
  const center=box.getCenter(new T.Vector3())
  const size=box.getSize(new T.Vector3())
  const k=1.8/Math.max(size.x,size.y,size.z)
  const pivot=new T.Group()
  const holder=new T.Group()
  holder.add(subject)
  holder.position.copy(center).multiplyScalar(-1)
  holder.position.y=-box.min.y
  pivot.add(holder)
  pivot.scale.setScalar(k)
  pivot.userData.dynamicGI=true
  return {pivot,y:size.y*k*.48}
}

export function scanFixture(subject,width,height,rigid) {
  const {pivot,y}=stand(subject)
  const scene=new T.Scene()
  const base=new T.Mesh(new T.BoxGeometry(14,.06,14),new T.MeshStandardMaterial({color:0xbdb6ab,roughness:.58}))
  base.position.y=-.03
  const wall=new T.Mesh(new T.BoxGeometry(14,7,.08),base.material)
  wall.position.set(0,3,-2.4)
  const key=new T.RectAreaLight(0xfff3da,12,1.8,1.3)
  key.position.set(-1.9,2.85,1.7)
  key.lookAt(0,.5,0)
  if(rigid)base.userData.dynamicGI=wall.userData.dynamicGI=true
  scene.add(base,wall,pivot,key)
  const camera=new T.PerspectiveCamera(36,width/height,.04,32)
  camera.position.set(1.35,y+1.02,3.38)
  camera.lookAt(0,y,0)
  return {scene,key,camera,pivot,y,dispose(){
    const resources=new Set()
    scene.traverse(m=>{
      if(!m.isMesh)return
      resources.add(m.geometry)
      for(const mat of [m.material].flat()){
        resources.add(mat)
        for(const v of Object.values(mat))if(v?.isTexture)resources.add(v)
      }
    })
    for(const r of resources)r.dispose()
    scene.clear()
  }}
}

// Interleave sorted paths so related assets are distributed across rigs.
// Each subject moves independently. The added dielectric and two visible
// sources exercise ray paths through and between the original materials.
export function groupMotion(f,subjects,stress){
  const pivots=[f.pivot,...subjects.map(subject=>stand(subject).pivot)]
  for(const pivot of pivots){
    pivot.scale.multiplyScalar(.65)
    f.scene.add(pivot)
  }
  const r=.56
  const lens=new T.Mesh(new T.SphereGeometry(r,80,48),
    new T.MeshPhysicalMaterial({transmission:1,roughness:.01,ior:1.49,thickness:1.12}))
  lens.userData.dynamicGI=true
  const lights=[0x68caff,0xff6686].map(color=>{
    const point=new T.PointLight(color,2.8)
    Object.assign(point.userData,{visibleSphere:true,radius:.12,shadowRadius:.12})
    return point
  })
  f.scene.add(lens,...lights)
  f.key.intensity=stress?2:6
  let gem,sun
  if(stress){
    // The rear lens crosses the view through the sphere. Its support height
    // stays fixed as it rotates about the vertical axis.
    gem=new T.Mesh(new T.IcosahedronGeometry(.39),lens.material.clone())
    gem.geometry.computeBoundingBox()
    gem.position.set(0,-gem.geometry.boundingBox.min.y,-.09)
    gem.userData.dynamicGI=true
    gem.material.ior=1.68
    gem.material.attenuationColor.setHex(0x46ddbd)
    gem.material.attenuationDistance=.5
    sun=new T.DirectionalLight(0xffecce,1.2)
    sun.userData.shadowRadius=.012
    f.scene.add(gem,sun)
  }
  const move=(camera,t)=>{
    const a=t*Math.PI
    camera.position.set(1.3*Math.cos(a),1.76,4.65)
    camera.lookAt(0,.61,0)
    f.key.position.x=-2.7*Math.cos(a)
    f.key.lookAt(0,.5,0)
    lens.position.set(.24*Math.sin(2*a),r,.96)
    if(stress){
      gem.position.x=.56*Math.cos(a*2)
      gem.rotation.y=1.3*a
      sun.position.set(Math.cos(a),.84,.6)
    }
    pivots.forEach((p,j)=>{
      const x=j<3?(j-1)*1.62:(j-3.5)*3.24
      p.position.set(x+.09*Math.sin(2*a+j),0,(j<3?(stress?-1.22:-.94):.87)+.12*Math.cos(2*a-j))
      p.rotation.y=(j%2?1:-1)*(a*.45+j*.7)
    })
    lights.forEach((lamp,i)=>{
      const phase=a*2+i*Math.PI
      lamp.position.set(1.9*Math.cos(phase),1.54+.18*Math.cos(phase*2),.64+1.32*Math.sin(phase))
    })
  }
  move(f.camera,0)
  return move
}
