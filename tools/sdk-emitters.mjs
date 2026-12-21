// Read each shadow channel before and after reconstruction. This opaque
// fixture leaves both textures intact. Glass reuses the input for disk rays.
import * as T from 'three/webgpu'
import assert from 'node:assert/strict'
import {contactStage} from './transport-room.mjs'
import {gpuTarget} from './gpu-target.mjs'
import {QuasiRayRenderer,buildProceduralHdri} from '../dist-sdk/index.js'
const world=contactStage()
// Partial workgroups in both directions.
const w=557,h=347
const cam=new T.PerspectiveCamera(40,w/h,.035,100)
cam.position.set(.45,2.3,5.8);cam.lookAt(0,.64,.3);cam.updateMatrixWorld()
const lights=[world.sun]
for(let i=1;i<=7;i++){
  const rect=i===4||i===5
  const l=rect?new T.RectAreaLight(0xf5e8aa,1,1.8,1.3):new T.PointLight(0xcaffa5,1.2)
  l.position.set(i===4?-1.9:i===5?1.9:2-i*.3,2.85,1.7)
  if(rect)l.lookAt(0,.5,0)
  world.scene.add(l)
  lights.push(l)
}
world.scene.updateMatrixWorld(true)
const gpu=await gpuTarget(w,h,{minimumLimits:true}),renderer=gpu.newRenderer()
const gi=new QuasiRayRenderer(renderer,world.scene,cam,{lighting:'dynamic',quality:'ultra',autoExposure:false,hdri:buildProceduralHdri('studio'),dynamicObjects:[...world.objects.values()]})
const device=gpu.device
async function read(texture,W,H){
  const row=Math.ceil(W*8/256)*256
  const r=device.createBuffer({size:row*H,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ})
  try{
    const enc=device.createCommandEncoder()
    enc.copyTextureToBuffer({texture},{buffer:r,bytesPerRow:row},[W,H])
    device.queue.submit([enc.finish()])
    await r.mapAsync(GPUMapMode.READ)
    const a=new Float16Array(r.getMappedRange())
    const result=new Float32Array(W*H*5)
    for(let y=0;y<H;y++)for(let x=0;x<W;x++){
      const i=y*row/2+4*x,p=5*(y*W+x),packed=a[i+3]
      assert(Number.isInteger(packed)&&packed>=0&&packed<=1023)
      result[p]=a[i];result[p+1]=a[i+1];result[p+2]=a[i+2]
      result[p+3]=(packed&31)/31;result[p+4]=(packed>>5)/31
    }
    return result
  }finally{r.destroy()}
}

// Slots 6 and 7 share a half float. Alternate which is binary. A blurred
// integer would move both channels even when the other source is sharp.
const switched=[3,6,7],softChanges=new Map(),hardShadows=new Map()
let samples=0
try{
  await gi.init()
  const e=gi.engine
  for(let i=0;i<12;i++){
    world.pose(3+i*5)
    const radii=[0,.24,0,.15]
    lights[6].userData.shadowRadius=radii[i%4]
    lights[7].userData.shadowRadius=radii[(i+1)%4]
    lights[3].userData.shadowRadius=radii[i>>2]
    for(const j of switched)lights[j].position.x=1.5*Math.sin(i*.7+j)
    gi.notifyLightGliding()
    await gpu.renderFrame(gi)
    const W=e.traceW,H=e.traceH
    const raw=await read(e.rawDirectTex,W,H),done=await read(e.rawEmiNeeTex,W,H)
    for(let l=3;l<8;l++){
      const soft=lights[l].isRectAreaLight||lights[l].userData.shadowRadius>0
      for(let k=l-3;k<done.length;k+=5){
        assert(done[k]>=0&&done[k]<=1)
        if(soft){
          if(raw[k]!==done[k])softChanges.set(l,(softChanges.get(l)||0)+1)
        }else{
          assert.equal(done[k],raw[k],'Hard shadow changed in slot '+l)
          if(!done[k])hardShadows.set(l,(hardShadows.get(l)||0)+1)
          samples++
        }
      }
    }
  }
  for(const slot of switched)assert(hardShadows.has(slot),'No hard shadows in slot '+slot)
  for(let slot=3;slot<8;slot++)assert(softChanges.has(slot),'No soft updates in slot '+slot)
  assert.deepEqual(gpu.errors,[])
  console.log('Matched',samples,'hard shadow samples with all five soft channels exercised')
}finally{gi.dispose();renderer.dispose();world.dispose();gpu.dispose()}
process.exit(0)
