// Two identical lamp sweeps. Only the side of the room containing the
// second off-camera glass object changes. Neither object shadows the subject.
// Compare the direct visibility before filtering and the presented RGB.
import assert from 'node:assert/strict'
import {pathToFileURL} from 'node:url'
import * as T from 'three/webgpu'
import {QuasiRayRenderer} from '../dist-sdk/index.js'
import {fixture} from './lighting-fixtures.mjs'
import {gpuTarget} from './gpu-target.mjs'

const frames=16,width=768,height=512
async function replay(gpu,Renderer,direction,consume){
  const f=fixture('one-emitter')
  const lamp=f.emitters[0]
  f.source.intensity=.02
  lamp.position.set(-.94,2,.57)
  lamp.intensity=12
  lamp.userData.radius=lamp.userData.shadowRadius=.28
  const start=direction>0?7:-9
  const glass=new T.MeshPhysicalMaterial({transmission:1,thickness:1,roughness:.02})
  const geometry=new T.SphereGeometry(.42,24,16)
  const balls=[-7,start].map(x=>{
    const mesh=new T.Mesh(geometry,glass)
    mesh.position.set(x,.5,-.4)
    mesh.userData.dynamicGI=true
    f.scene.add(mesh)
    return mesh
  })
  const renderer=gpu.newRenderer()
  const gi=new Renderer(renderer,f.scene,f.camera,{
    quality:'ultra',lighting:'dynamic',hdri:'studio',hdriExposure:.015,autoExposure:false,proxyBudget:4096
  })
  const device=gpu.device
  let buffer
  try{
    await gi.init()
    gi.notifyLightChanged()
    for(let j=0;j<14;j++)await gpu.renderFrame(gi)
    const {traceW:w,traceH:h}=gi.getStats().resolution
    const pitch=Math.ceil(w*8/256)*256
    buffer=device.createBuffer({size:pitch*h,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ})
    for(let frame=0;frame<frames;frame++){
      balls[1].position.x=start+direction*(.1+.07*frame)
      lamp.position.x=-.94+.02*frame
      gi.notifyLightGliding()
      await gpu.renderFrame(gi)
      const enc=device.createCommandEncoder()
      enc.copyTextureToBuffer({texture:gi.engine.rawDirectTex},{buffer,bytesPerRow:pitch},[w,h])
      device.queue.submit([enc.finish()])
      await buffer.mapAsync(GPUMapMode.READ)
      const packed=new Float16Array(buffer.getMappedRange())
      const visibility=new Float32Array(w*h)
      for(let y=0;y<h;y++)for(let x=0;x<w;x++){
        // The sun occupies slot zero, the point light is in slot one.
        visibility[y*w+x]=packed[y*pitch/2+x*4+1]
      }
      buffer.unmap()
      consume(frame,visibility,await gpu.pixels())
    }
    assert.deepEqual(gpu.errors,[])
  }finally{buffer?.destroy();gi.dispose();renderer.dispose();f.dispose()}
}

async function measure(gpu,Renderer){
  const control=[]
  await replay(gpu,Renderer,1,(i,visibility,rgb)=>{control[i]={visibility,rgb}})
  let largeChanges=0,peak=0,sum=0,rgbChanges=0,rgbSum=0,rgbPeak=0
  let response=0
  const first=control[0].visibility,last=control.at(-1).visibility
  for(let i=0;i<first.length;i++)if(Math.abs(first[i]-last[i])>.1)response++
  assert(response>first.length*.005,'Lamp motion did not change the shadow')
  await replay(gpu,Renderer,-1,(i,visibility,rgb)=>{
    const prior=control[i]
    for(let j=0;j<visibility.length;j++){
      const d=Math.abs(visibility[j]-prior.visibility[j])
      if(d>.1)largeChanges++
      peak=Math.max(peak,d)
      sum+=d
    }
    for(let j=0;j<rgb.length;j+=4){
      let worst=0
      for(let k=j;k<j+3;k++){
        const d=Math.abs(rgb[k]-prior.rgb[k])
        rgbSum+=d
        worst=Math.max(worst,d)
      }
      if(worst>3)rgbChanges++
      rgbPeak=Math.max(rgbPeak,worst)
    }
    control[i]=null
  })
  return {frames,response,largeChanges,peak,mean:sum/(first.length*frames),
    rgbChanges,rgbPeak,rgbMean:rgbSum/(width*height*3*frames)}
}

async function run(){
  const gpu=await gpuTarget(width,height)
  try{
    const reference=process.env.QUASIRAY_REFERENCE
    if(reference){
      const prior=await import(pathToFileURL(reference).href)
      console.log('Previous',JSON.stringify(await measure(gpu,prior.QuasiRayRenderer)))
    }
    const result=await measure(gpu,QuasiRayRenderer)
    console.log('Current',JSON.stringify(result))
    // Small differences in secondary transport can reach the final composite.
    assert(result.mean<.0005 && result.largeChanges<frames,'Unrelated glass changed the shadow')
    assert(result.rgbChanges<width*height*frames*.0001,'Unrelated glass changed the image')
  }finally{gpu.dispose()}
}
run().then(()=>process.exit(0),err=>{console.error(err);process.exit(1)})
