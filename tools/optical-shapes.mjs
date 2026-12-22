// Independent silhouettes for the optional optical replay. The shared room
// provides a directional light and three moving sources. A tiled surface
// behind the glass makes a wrong exit direction easy to see.
import * as T from 'three/webgpu'
import {fixture} from './lighting-fixtures.mjs'

export const shapes=['knot','sheets','carafe','crystal','glass-first','backing-first']
export function opticalShape(name){
  const f=fixture('moving-glass')
  const ball=f.model.children[0],material=ball.material
  ball.geometry.dispose()
  material.attenuationDistance=1.48
  material.attenuationColor.set(0xb5e8d5)
  material.roughness=.019
  ball.rotation.y=.48
  if(name==='knot'){
    ball.geometry=new T.TorusKnotGeometry(.46,.155,104,18,2,3)
    material.ior=1.31
    ball.position.y=.92
    ball.rotation.x=.6
  }else if(name==='sheets'){
    ball.geometry=new T.BoxGeometry(1.61,1.37,.055)
    ball.position.y=.685
    for(const z of [-.36,-.18,.18,.36]){
      const pane=ball.clone()
      pane.material=material.clone()
      pane.material.ior=1.28+.38*(z+.4)
      pane.position.z=z
      pane.rotation.y+=z*.25
      f.model.add(pane)
    }
  }else if(name==='glass-first' || name==='backing-first'){
    // The dielectric exit and its opaque backing share a plane. Reverse
    // insertion order to exercise both tie orders in mixed BVH leaves.
    ball.geometry=new T.BoxGeometry(1.5,1.25,.5)
    ball.position.y=.625
    material.ior=1.62
    const backing=new T.Mesh(new T.BoxGeometry(1.5,1.25,.125),
      new T.MeshStandardMaterial({color:0xe35c24,roughness:.45}))
    backing.rotation.copy(ball.rotation)
    backing.position.copy(ball.position)
    backing.translateZ(-.3125)
    f.model.add(backing)
    if(name==='backing-first')f.model.add(ball)
    f.model.scale.set(1.06,1.12,.85)
  }else if(name==='carafe'){
    const profile=[
      [0,.08],[.38,.08],[.51,.19],[.49,.86],[.24,1.09],[.17,1.44],
      [.13,1.44],[.21,1.10],[.44,.83],[.45,.2],[.37,.14],[0,.14]
    ]
    ball.geometry=new T.LatheGeometry(profile.map(([r,y])=>new T.Vector2(r,y)),64)
    ball.position.y=-.08
    material.ior=1.52
  }else{
    ball.geometry=new T.OctahedronGeometry(.95,1)
    material.ior=1.96
    ball.position.y=.95
  }
  const map=new T.DataTexture(new Uint8Array([224,170,75,255,10,41,60,255,8,34,40,255,208,200,158,255]),2,2)
  map.wrapS=map.wrapT=T.RepeatWrapping
  map.repeat.set(9,7)
  map.colorSpace=T.SRGBColorSpace
  map.needsUpdate=true
  for(const mesh of f.scene.children)if(mesh.isMesh)mesh.material.map=map
  f.source.userData.shadowRadius=.029
  f.camera.position.set(.31,1.1,3.85)
  f.camera.lookAt(0,.79,0)
  return f
}
