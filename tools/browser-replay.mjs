// Development-only browser test. Fixed output and trace grids, no image
// readbacks. Use the viewer's animation loop unless measuring throughput.
import { PerspectiveCamera,Vector3,WebGPURenderer } from 'three/webgpu'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { groupMotion,scanFixture } from './scan-rig.mjs'
import { applyGlassRoughness,fixture } from './lighting-fixtures.mjs'
import { browserIntervals,captureFrame,gpuTimings } from './gpu-timings.mjs'
import { courtMotion } from './court-motion.mjs'
import { QuasiRayRenderer } from '../src/sdk/index'
import { makeCourt, Space, LightBalls, fitView, openingView, seedCourt, skyMap,
  courtLooks, lightCourt, FrameQueue, visibleFrames } from './showcase-scenes'

const output=document.querySelector('output')
const options=new URLSearchParams(location.search)
const throughput=options.has('throughput')
const rigid=options.has('rigid'),lights=options.has('lights')
const columnOnly=!lights && options.has('column')
const sky=options.has('daylight')?'daylight':'dusk'
const look=courtLooks[sky]
const scans=options.has('scans')
const shadows=options.has('shadows')
const label=scans?'Five scans · Two lenses':shadows?'Sun · Changing light count':sky+' · '+(rigid?'Movable shell':'Fixed shell')+
  (lights?' · Light motion only':columnOnly?' · Moving column and lights':'')
const fail=e=>{output.textContent='Replay failed. '+e.message;console.error(e)}
const display=lines=>{output.textContent=lines.join('\n')}

// All courtyard views contain glass and use a different shadow pipeline.
// Keep a network-free opaque test for first draw and light-count changes.
function shadowReplay(width,height){
  const {scene,camera,emitters,pose,dispose}=fixture('three-emitters')
  camera.aspect=width/height
  camera.updateProjectionMatrix()
  const counts=[1,2,3,2,1,0]
  const move=(i,total)=>{
    const t=i/total
    const count=counts[Math.floor(t*counts.length)]
    emitters.forEach((lamp,j)=>{lamp.visible=j<count})
    pose(.5-.5*Math.cos(t*2*Math.PI))
  }
  move(0,1)
  return {scene,camera,settings:{skyIntensity:1},description:'Moving sun and 0–3 spheres',move,dispose}
}

function courtReplay(width,height){
  const world=makeCourt(),space=new Space(world),balls=new LightBalls(space)
  const roughness=applyGlassRoughness(world.scene,options.get('glass-roughness'))
  lightCourt(world,sky,look.angle,look.elevation,look.power)
  const camera=new PerspectiveCamera(40,width/height,.035,100),target=new Vector3()
  fitView(camera,width/height)
  openingView(camera,target)
  seedCourt(balls,camera,target)
  const move=courtMotion(world,camera,target,{columnOnly})
  const roots=[...world.objects.values()]
  if(rigid)roots.push(world.shell)
  return {scene:world.scene,camera,roughness,
    settings:{hdri:skyMap(),hdriExposure:look.exposure,dynamicObjects:roots,bloom:{strength:.022},lensOptics:{vignette:.18}},
    description:lights?'Three bouncing lights':columnOnly?'Moving column and three lights':'Moving camera, glass, column and three lights',
    move(i,total){
      if(!lights)move(i,total)
      balls.advance(.5/60)
    },
    dispose(){balls.dispose();space.dispose();world.dispose()}
  }
}

async function scanReplay(width,height){
  // Keep the heavy overlapping-glass trajectory reproducible without
  // downloading the other twenty assets in the development collection.
  const paths=[
    'sunlit_loft/potted_plant_02/potted_plant_02_2k.gltf',
    'sunlit_loft/book_encyclopedia_set_01/book_encyclopedia_set_01_2k.gltf',
    'lion_head/lion_head_4k.gltf',
    'sunlit_loft/tea_set_01/tea_set_01_1k.gltf',
    'sunlit_loft/wine_bottles_01/wine_bottles_01_1k.gltf',
  ]
  display([label,'Loading source glTFs…'])
  const loader=new GLTFLoader()
  const models=await Promise.all(paths.map(async path=>(await loader.loadAsync('/assets/'+path)).scene))
  const stage=scanFixture(models[0],width,height,rigid)
  const move=groupMotion(stage,models.slice(1),true)
  return {...stage,description:'Scans, overlapping lenses, moving lights and camera',
    settings:{hdri:'studio',hdriExposure:.2},
    move(i,total){move(stage.camera,(i+1)/total)}
  }
}

async function run(){
  const setup=performance.now()
  const width=1920,height=1080
  const renderer=new WebGPURenderer({canvas:document.querySelector('canvas'),antialias:false})
  renderer.setSize(width,height,false)
  const replay=scans?await scanReplay(width,height):shadows?shadowReplay(width,height):courtReplay(width,height)
  const gi=new QuasiRayRenderer(renderer,replay.scene,replay.camera,{
    lighting:'dynamic',quality:'ultra',autoExposure:false,...replay.settings
  })
  const start=performance.now()
  display([label+' · 1920 × 1080','Preparing WebGPU pipelines…'])
  await gi.init()
  const initialized=performance.now()
  const device=renderer.backend.device
  const adapter=[device.adapterInfo?.vendor,device.adapterInfo?.architecture].filter(Boolean).join(' ')||'WebGPU'
  const queue=new FrameQueue()
  const total=360,warmup=30,times=[]
  const timer=gi.engine?.profiler,spans=new Array(total),passes=new Map(),submits=[]
  const skipped=[],retired=Object.create(null)
  const tasks=globalThis.PerformanceObserver?.supportedEntryTypes?.includes('longtask')?[]:null
  const observer=tasks&&new PerformanceObserver(list=>tasks.push(...list.getEntries()))
  observer?.observe({type:'longtask'})
  let dropped=0,broken=false,frame=0,ready=0,drained=0
  const idle=[]
  const reject=e=>{broken=true;clearInterval(watch);observer?.disconnect();fail(e)}
  const stats=()=>{
    const s=gi.getStats()
    const {displayW,displayH,renderW,renderH,traceW,traceH}=s.resolution
    const glass=replay.roughness==null?'':' · Glass '+replay.roughness
    return [label+glass+' · '+s.activeTier+' · '+displayW+' × '+displayH+(throughput?' · GPU queue pacing':''),
      'Render '+renderW+' × '+renderH+' · Trace '+traceW+' × '+traceH+' · '+s.worldLighting,
      s.triangles.toLocaleString()+' triangles · '+s.instanceCount+' instances · '+adapter]
  }
  // Slow software adapters and occluded windows can both appear stuck at
  // frame zero. Observe progress without advancing a pose or issuing work.
  let callbacks=0,priorCallbacks=0,priorFrame=0
  const watch=setInterval(()=>{
    if(frame-priorFrame<8 && !idle.length){
      const reason=document.hidden?'Replay paused while the tab is hidden':
        callbacks===priorCallbacks?'Waiting for an animation callback':
        frame===priorFrame && queue.full?'Waiting for the GPU queue':'Rendering'
      const progress=frame<warmup?'Warm-up '+frame+' / '+warmup:
        frame===warmup+total?'Finishing GPU work':replay.description+' · '+(frame-warmup)+' / '+total
      display([...stats(),progress,reason+' · '+(callbacks-priorCallbacks)+' callbacks in the last interval'])
    }
    priorFrame=frame
    priorCallbacks=callbacks
  },1000)
  display([...stats(),'Warming up…'])
  function finish(){
    clearInterval(watch)
    if(observer){tasks.push(...observer.takeRecords());observer.disconnect()}
    const first=times[0]
    const intervals=times.slice(1).map((t,i)=>t-times[i]).sort((a,b)=>a-b)
    const quant=p=>intervals[Math.ceil(intervals.length*p)-1].toFixed(2)
    const fps=1000*total/(drained-first)
    const emptyFps=1000*(idle.length-1)/(idle.at(-1)-idle[0])
    if(timer)timer.onFrame=timer.onPass=undefined
    const {measuredSpanMs:gpu,completionMs,passMs}=gpuTimings(spans,passes)
    const gpuLine=gpu?[
      'GPU work · '+gpu.n+' samples · median '+gpu.median+' · p95 '+gpu.p95+' · max '+gpu.max+' ms',
      gpu.late+' GPU spans above 16.67 ms · '+(completionMs?completionMs.late+' / '+completionMs.n+' late completions · '+completionMs.lateWithGap+' with work in budget':'no adjacent intervals'),
      ...passMs.slice(0,5).map(p=>p.name+' · '+p.median+' / '+p.p95+' ms'),
    ]:['GPU timestamps unavailable']
    const slowest=browserIntervals(times,skipped,retired,submits,spans,tasks).slice(0,3)
    const ms=v=>v==null?'–':v.toFixed(1)
    submits.sort((a,b)=>a-b)
    const units=throughput?' completed draws/s including final GPU drain · presentation unmeasured':' FPS including final GPU drain'
    display([...stats(),total+' frames · '+fps.toFixed(1)+units,
      'Browser with rendering paused · '+emptyFps.toFixed(1)+' callbacks/s over '+(idle.length-1)+' intervals',
      'Submission intervals in ms · median '+quant(.5)+' · p95 '+quant(.95)+' · p99 '+quant(.99),
      'Longest '+quant(1)+' ms · '+intervals.filter(t=>t>40).length+' over 40 ms'+(throughput?'':' · '+dropped+' queue skips'),
      'CPU submit · p95 '+submits[Math.ceil(submits.length*.95)-1].toFixed(2)+' · max '+submits.at(-1).toFixed(2)+' ms',
      ...gpuLine,
      'Time to first frame from SDK init '+ready.toFixed(2)+' s · including scene setup '+(ready+(start-setup)/1000).toFixed(2)+' s',
      'Scene setup '+ms(start-setup)+' ms · SDK init '+ms(initialized-start)+' ms · first draw and wait '+ms(ready*1000-initialized+start)+' ms',
      'Longest intervals · ms · frame / elapsed / CPU / callback gap / skips / slot delay / GPU gap / long task',
      ...slowest.map(x=>[x.frame,ms(x.ms),ms(x.submit),ms(x.callbackGap),x.skips,ms(x.slotDelay),ms(x.gpuGap),ms(x.task)].join(' / '))])
  }
  function draw(){
    try{
      const now=performance.now()
      const i=frame-warmup
      if(i>=0){
        times.push(now)
        if(timer?.supported)captureFrame(timer,i,spans,passes)
        replay.move(i,total)
        gi.notifyLightGliding()
        if(i%90===0)display([...stats(),replay.description+' · '+i+' / '+total])
      }
      gi.render()
      if(i>=0)submits.push(performance.now()-now)
      const done=device.queue.onSubmittedWorkDone()
      queue.track(done,reject)
      const last=frame===warmup+total-1
      if(i===-warmup||i>=-1)done.then(()=>{
        const t=performance.now()
        if(i===-warmup)ready=(t-start)/1000
        if(i>=-1)retired[i]=t
        if(last)drained=t
        // In throughput mode start after warmup drains. Each fence frees
        // a slot before this callback, including the final warmup fence.
        if(throughput && i>=-1 && !last)fillQueue()
      },reject)
      frame++
      return true
    }catch(error){reject(error);return false}
  }
  function fillQueue(){
    while(!broken && !document.hidden && frame<warmup+total && !queue.full){
      if(!draw())break
    }
  }
  const stop=visibleFrames(time=>{
    callbacks++
    if(broken)return false
    // Measure the browser's own animation cadence in this same visible tab.
    // Start after the last queue fence and exclude idle callbacks from FPS.
    if(frame===warmup+total){
      if(!drained)return true
      idle.push(time)
      if(idle.length<=45)return true
      finish()
      return false
    }
    if(throughput && frame>=warmup)return true
    if(queue.full){
      if(frame>=warmup){
        dropped++
        const callbacks=skipped[frame-warmup]??=[]
        callbacks.push(performance.now())
      }
      return true
    }
    return draw()
  },()=>{
    if(frame>warmup || (throughput && frame===warmup))reject(new Error('Tab hidden during measurement. Reload to restart.'))
  })
  window.addEventListener('pagehide',()=>{broken=true;clearInterval(watch);observer?.disconnect();stop();gi.dispose();renderer.dispose();replay.dispose()},{once:true})
}
run().catch(fail)
