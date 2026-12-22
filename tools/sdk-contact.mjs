// Replay a moving mesh with the real SDK. The object-only case sends no
// lighting notifications. The mixed case moves lights + camera as well.
// A separately reset reference sees exactly the last pose of each run.
import assert from 'node:assert/strict'
import {pathToFileURL} from 'node:url'
import {fixture} from './lighting-fixtures.mjs'
import {gpuTarget} from './gpu-target.mjs'

const baseline=process.env.QUASIRAY_REFERENCE
const {QuasiRayRenderer}=await import(baseline?pathToFileURL(baseline).href:'../dist-sdk/index.js')
const w=768,h=512
const cases=['large','tiny','split-level','dynamic-only','texture','three-emitters','moving-glass']
function difference(a,b){
  let sum=0,count=0
  for(let i=0;i<a.length;i+=4){
    const error=Math.abs(a[i]-b[i])+Math.abs(a[i+1]-b[i+1])+Math.abs(a[i+2]-b[i+2])
    sum+=error
    if(error>=30)count++
  }
  return {mean:+(sum/(w*h*3)).toFixed(4),above10:+(100*count/(w*h)).toFixed(4)}
}

async function run(){
  const gpu=await gpuTarget(w,h,{timestamps:false,minimumLimits:true})
  const renderer=gpu.newRenderer()
  let gi,previous,camera
  const draw=async n=>{for(let k=0;k<n;k++)await gpu.renderFrame(gi)}
  try{
    for(const name of cases){
      const f=fixture(name)
      if(!gi){
        camera=f.camera
        gi=new QuasiRayRenderer(renderer,f.scene,camera,{quality:'ultra',lighting:'dynamic',
          proxyBudget:4096,autoExposure:false,hdri:'studio',hdriExposure:.28})
        await gi.init()
      }else{
        camera.copy(f.camera)
        gi.setScene(f.scene)
        await gi.prepareScene()
        previous.dispose()
      }
      previous=f
      const target=t=>{
        f.pose(t)
        if(camera!==f.camera)camera.copy(f.camera)
      }
      for(const [mode,frames] of [['object',8],['slow',32],['mixed',8]]){
        function move(t){
          if(mode==='mixed'){target(t);return}
          // Only the prop moves. Use exactly the mixed sequence's end pose.
          f.model.position.x=.74*t
          f.model.rotation.y=-.42*t
          f.scene.updateMatrixWorld(true)
        }
        target(1)
        move(0)
        gi.resetHistory()
        await draw(20)
        const start=await gpu.pixels()
        for(let k=1;k<=frames;k++){
          move(k/frames)
          if(mode==='mixed')gi.notifyLightGliding()
          await draw(1)
        }
        const live=await gpu.pixels()
        const motion=difference(start,live)
        await draw(7)
        const drift=difference(live,await gpu.pixels())
        gi.resetHistory()
        await draw(48)
        const held=await gpu.pixels()
        const error=difference(live,held)
        await draw(12)
        const control=difference(held,await gpu.pixels())
        assert(motion.mean>control.mean,'Frozen pose on '+name)
        console.log(JSON.stringify({name,mode,motion,drift,error,control}))
        // The mean can hide a bright trail spanning thousands of pixels.
        // A reference build is measured even if it predates this guard.
        if(!baseline)assert(error.above10<3,'Too many large residuals on '+name+' '+mode)
      }
    }
    assert.deepEqual(gpu.errors,[])
  }finally{
    gi?.dispose()
    previous?.dispose()
    renderer.dispose()
    gpu.dispose()
  }
}
run().then(()=>process.exit(0),error=>{console.error(error);process.exit(1)})
