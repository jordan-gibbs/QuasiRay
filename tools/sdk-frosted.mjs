// Check view-dependent glass itself, including the rim. A stable wall
// can hide large errors on a small moving object in a whole-frame mean.
import assert from 'node:assert/strict'
import {QuasiRayRenderer} from '../dist-sdk/index.js'
import {gpuTarget} from './gpu-target.mjs'
import {applyGlassRoughness} from './lighting-fixtures.mjs'
import {opticalShape} from './optical-shapes.mjs'

const fixtures = [
  ['knot', .21], ['sheets', .24], ['carafe', .36], ['crystal', .48],
  ['glass-first', .26], ['backing-first', .26]
]

function change(mask,a,b) {
  let count=0,sum=0,large=0
  for(let p=0;p<mask.length;p++){
    if(!mask[p])continue
    const i=4*p
    const difference=(Math.abs(a[i]-b[i])+Math.abs(a[i+1]-b[i+1])+Math.abs(a[i+2]-b[i+2]))/3
    count++
    sum+=difference
    if(difference>12)large++
  }
  assert(count>1000,'Missing glass coverage')
  return {pixels:count,mean:sum/count,over12:large/count}
}

async function run() {
  const w=1280,h=720
  const gpu=await gpuTarget(w,h,{timestamps:false})
  const renderer=gpu.newRenderer()
  let gi,previous,camera
  async function draw(n) {
    for(let i=0;i<n;i++)await gpu.renderFrame(gi)
    return gpu.pixels()
  }
  try{
    for(const [name,roughness] of fixtures){
      const f=opticalShape(name)
      applyGlassRoughness(f.scene,roughness)
      f.camera.aspect=w/h
      f.camera.updateProjectionMatrix()
      if(!gi){
        camera=f.camera
        gi=new QuasiRayRenderer(renderer,f.scene,camera,{
          lighting:'dynamic',quality:'ultra',hdri:'studio',hdriExposure:.28,
          autoExposure:false,proxyBudget:12544
        })
        await gi.init()
      }else{
        gi.setScene(f.scene)
        await gi.prepareScene()
        previous.dispose()
      }
      previous=f
      const pose=t=>{
        f.pose(t)
        if(camera!==f.camera)camera.copy(f.camera)
      }
      pose(0)
      gi.notifyLightChanged()
      gi.resetHistory()
      const first=await draw(1)
      const start=await draw(14)
      const opening=change(await gpu.glassMask(gi),first,start)
      for(let i=1;i<=15;i++){
        pose(i/15)
        gi.notifyLightGliding()
        await gpu.renderFrame(gi)
      }
      const moving=await gpu.pixels()
      const mask=await gpu.glassMask(gi)
      const next=change(mask,moving,await draw(1))
      const stop=change(mask,moving,await draw(13))
      assert(change(mask,start,moving).mean>1,'No response in '+name)
      for(const [phase,result] of Object.entries({opening,next,stop})){
        assert(result.mean<1 && result.over12<.01,name+' '+phase+' '+JSON.stringify(result))
      }
      console.log(name,{opening,next,stop})
    }
    assert.deepEqual(gpu.errors,[])
    console.log('Passed',fixtures.length,'rough glass replays')
  }finally{
    gi?.dispose()
    previous?.dispose()
    renderer.dispose()
    gpu.dispose()
  }
}
run().then(()=>process.exit(0),error=>{console.error(error);process.exit(1)})
