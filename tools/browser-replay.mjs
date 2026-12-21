// Development-only browser test. Fixed output and trace grids, no image
// readbacks, and the same bounded requestAnimationFrame loop as the viewer.
import { PerspectiveCamera,Vector3,WebGPURenderer } from 'three/webgpu'
import { QuasiRayRenderer } from '../src/sdk/index'
import { makeCourt, Space, LightBalls, fitView, openingView, seedCourt, skyMap,
  duskExposure, FrameQueue, visibleFrames } from './showcase-scenes'

const output=document.querySelector('output')
const options=new URLSearchParams(location.search)
const rigid=options.has('rigid'),lights=options.has('lights')
const label=(rigid?'Movable shell':'Fixed shell')+(lights?' · Light motion only':'')
const fail=e=>{output.textContent='Replay failed. '+e.message;console.error(e)}
const display=lines=>{output.textContent=lines.join('\n')}

async function run(){
  const width=1920,height=1080
  const renderer=new WebGPURenderer({canvas:document.querySelector('canvas'),antialias:false})
  renderer.setSize(width,height,false)
  const world=makeCourt(),space=new Space(world),balls=new LightBalls(space)
  const camera=new PerspectiveCamera(40,width/height,.035,100),target=new Vector3()
  fitView(camera,width/height)
  openingView(camera,target)
  seedCourt(balls,camera,target)
  const arm=camera.position.clone().sub(target),up=new Vector3(0,1,0)
  const roots=[...world.objects.values()]
  if(rigid)roots.push(world.shell)
  const gi=new QuasiRayRenderer(renderer,world.scene,camera,{
    lighting:'dynamic',quality:'ultra',autoExposure:false,hdri:skyMap(),hdriExposure:duskExposure,
    dynamicObjects:roots,bloom:{strength:.022},lensOptics:{vignette:.18}
  })
  const start=performance.now()
  display([label+' · 1920 × 1080','Preparing WebGPU pipelines…'])
  await gi.init()
  const device=renderer.backend.device
  const queue=new FrameQueue()
  const total=360,warmup=30,times=[]
  let dropped=0,broken=false,frame=0,ready=0
  const reject=e=>{broken=true;fail(e)}
  const glass=world.objects.get(8),column=world.objects.get(4)
  const rest=glass.position.clone(),columnRest=column.position.clone()
  const stats=()=>{
    const s=gi.getStats()
    const {displayW,displayH,traceW,traceH}=s.resolution
    return [label+' · '+s.activeTier+' · '+displayW+' × '+displayH,
      'Trace '+traceW+' × '+traceH+' · '+s.worldLighting]
  }
  function finish(end){
    const first=times[0]
    const intervals=times.slice(1).map((t,i)=>t-times[i]).sort((a,b)=>a-b)
    const quant=p=>intervals[Math.ceil(intervals.length*p)-1].toFixed(2)
    const fps=1000*total/(end-first)
    display([...stats(),total+' frames · '+fps.toFixed(1)+' FPS including final GPU drain',
      'Frame intervals in ms · median '+quant(.5)+' · p95 '+quant(.95)+' · p99 '+quant(.99),
      'Longest '+quant(1)+' ms · '+intervals.filter(t=>t>40).length+' over 40 ms · '+dropped+' queue skips',
      'Time to first frame '+ready.toFixed(1)+' s · '+device.adapterInfo?.vendor])
  }
  const stop=visibleFrames(()=>{
    if(broken)return false
    if(queue.full){if(frame>=warmup)dropped++;return true}
    try{
      const now=performance.now()
      const i=frame-warmup
      if(i>=0){
        times.push(now)
        if(!lights){
          const u=i/(total-1),angle=u*Math.PI*2
          camera.position.copy(arm).applyAxisAngle(up,-.19*(1-Math.cos(angle))).add(target)
          camera.lookAt(target)
          glass.position.z=rest.z+.42*Math.sin(angle*2)
          column.position.x=columnRest.x+.65*Math.sin(angle)
        }
        balls.advance(.5/60)
        gi.notifyLightGliding()
        if(i%90===0)display([...stats(),(lights?'Three bouncing lights':'Moving camera, glass, column and three lights')+' · '+i+' / '+total])
      }
      gi.render()
      const done=device.queue.onSubmittedWorkDone()
      queue.track(done,reject)
      if(frame===0)done.then(()=>{ready=(performance.now()-start)/1000},reject)
      frame++
      if(frame===warmup+total){
        done.then(()=>finish(performance.now()),reject)
        return false
      }
      return true
    }catch(error){reject(error);return false}
  },()=>{
    if(frame>warmup&&frame<warmup+total)reject(new Error('Tab hidden during measurement. Reload to restart.'))
  })
  window.addEventListener('pagehide',()=>{stop();gi.dispose();renderer.dispose();balls.dispose();space.dispose();world.dispose()},{once:true})
}
run().catch(fail)
