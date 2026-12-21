// Verify the actual two showcase scenes using the packaged SDK and no
// presentation clock. Time a steady-state queue with at most 2 frames
// in flight. Capture the first, moving and held images outside timing.
import { courtMotion } from './court-motion.mjs'
import { scenes } from './load-showcase.mjs'
import { PerformanceObserver } from 'node:perf_hooks'
import { mkdirSync, writeFileSync } from 'node:fs'
import { createHash } from 'node:crypto'
import { PerspectiveCamera, Vector3 } from 'three/webgpu'
import { QuasiRayRenderer } from '../dist-sdk/index.js'
import { gpuTarget } from './gpu-target.mjs'
import assert from 'node:assert/strict'
import {createCanvas,ImageData} from '@napi-rs/canvas'

// Load the same local GLBs and run the registered wax finish through the
// CPU canvas in the offscreen harness. No thumbnail or proxy texture.
import {loadImage} from '@napi-rs/canvas'
import {readFile} from 'node:fs/promises'
import {DataTexture} from 'three/webgpu'
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'


async function scanStudio(setupStudio){
  globalThis.self={...globalThis.self,URL}
  globalThis.document??={createElement:()=>createCanvas(2,2)}
  globalThis.createImageBitmap=async blob=>{
    const image=await loadImage(Buffer.from(await blob.arrayBuffer()))
    const c=createCanvas(image.width,image.height)
    c.getContext('2d').drawImage(image,0,0)
    return c
  }
  const parser=new GLTFLoader()
  const studio=await setupStudio(()=>{},{
    async loadAsync(url){
      const bytes=await readFile(new URL('../public'+url,import.meta.url))
      return parser.parseAsync(bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.length),'')
    }
  })
  const textures=new Map()
  studio.scene.traverse(o=>{
    if(!o.isMesh)return
    for(const m of [o.material].flat())for(const [k,t] of Object.entries(m)){
      if(!t?.isTexture || t.isDataTexture || !t.image?.getContext)continue
      if(!textures.has(t)){
        const next=new DataTexture().copy(t)
        const {width,height}=t.image
        const rgba=t.image.getContext('2d').getImageData(0,0,width,height).data
        // Texture.copy aliases the source. Give this upload separate storage.
        const pixels=new DataTexture(new Uint8Array(rgba.buffer,rgba.byteOffset,rgba.byteLength),width,height)
        next.source=pixels.source
        next.needsUpdate=true
        textures.set(t,next)
      }
      m[k]=textures.get(t)
    }
  })
  if(textures.size<12)throw Error('Some scan textures are missing ('+textures.size+')')
  return studio
}
const width=1920,height=1080
// Optional offline control. Sleep briefly inside the timed region while
// Dawn is busy to test whether rapid Node fence polling affects throughput.
// Both runs require real queue completion and record every frame, even stalls.
const daylight=process.argv.includes('--daylight')
const mixed=process.argv.includes('--mixed'),lights=process.argv.includes('--lights')
assert(Number(daylight)+Number(mixed)+Number(lights)<=1,'Choose only one replay mode')
const single=mixed||lights
const pace=process.argv.includes('--pace')
const profile=process.argv.includes('--profile')
const signal=new Int32Array(new SharedArrayBuffer(4))
const frames=Number(process.env.REPLAY_FRAMES??(single?360:180))
assert(Number.isSafeInteger(frames)&&frames>=30&&frames<=1800)
const quant=(a,p)=>+a[Math.ceil(a.length*p)-1].toFixed(3)
function summary(a){
  const sorted=[...a].sort((a,b)=>a-b)
  return {fps:+(1000*a.length/a.reduce((x,y)=>x+y,0)).toFixed(1),p50:quant(sorted,.5),
    p95:quant(sorted,.95),p99:quant(sorted,.99),max:quant(sorted,1),late:a.filter(x=>x>1000/60).length}
}
// Match delayed timestamps by submission. GPU timestamps share a clock
// with each other, not with performance.now(). Never subtract across clocks.
function timingReport(wall,spans,stalls,passes,starts,collections){
  const work=[],gaps=[]
  const gpuMs=i=>spans[i]?Number(spans[i].last-spans[i].first)/1e6:null
  const gapMs=i=>spans[i]&&spans[i-1]?Number(spans[i].first-spans[i-1].last)/1e6:null
  for(let i=0;i<wall.length;i++){
    if(spans[i])work.push(gpuMs(i))
    if(spans[i]&&spans[i-1])gaps.push(gapMs(i))
  }
  function dist(a){
    if(!a.length)return null
    a.sort((x,y)=>x-y)
    return {n:a.length,median:quant(a,.5),p95:quant(a,.95),p99:quant(a,.99),max:quant(a,1)}
  }
  for(const stall of stalls){
    const i=stall.frame
    // The timed submission waits for the previous fence, except on drain.
    stall.neighbors=[i-1,i,i+1].filter(j=>j>=0&&j<wall.length).map(frame=>({
      frame,gpuMs:gpuMs(frame),gapMs:gapMs(frame)
    }))
  }
  // GC entries and frame starts both use the Node performance clock. A
  // collection may span multiple intervals. Only count the actual overlap.
  const overlap=starts.map((start,i)=>{
    const stop=start+wall[i]
    let ms=0
    for(const [a,b] of collections)ms+=Math.max(0,Math.min(stop,b)-Math.max(start,a))
    return ms
  })
  for(const stall of stalls)stall.gcMs=+overlap[stall.frame].toFixed(3)
  const passMs=[...passes].map(([name,times])=>({name,...dist(times.filter(Number.isFinite))}))
    .sort((a,b)=>b.median-a.median)
  return {measuredSpanMs:dist(work),betweenSpansMs:dist(gaps),passMs,
    gcMs:+overlap.reduce((a,b)=>a+b,0).toFixed(3)}
}
function capture(gpu,pixels,name){
  let min=255,max=0
  for(let i=0;i<pixels.length;i+=4){
    const y=(pixels[i]+pixels[i+1]+pixels[i+2])/3
    min=Math.min(y,min);max=Math.max(y,max)
    if(gpu.bgra)[pixels[i],pixels[i+2]]=[pixels[i+2],pixels[i]]
  }
  assert(max-min>32,'Empty output at '+name)
  if(process.argv.includes('--preview')){
    const canvas=createCanvas(width,height)
    canvas.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(pixels.buffer),width,height),0,0)
    mkdirSync('artifacts',{recursive:true})
    writeFileSync('artifacts/'+name+'.webp',canvas.toBuffer('image/webp',94))
  }
  return createHash('sha256').update(pixels).digest('hex').slice(0,16)
}
async function run(){
  const s=await scenes()
  const gpu=await gpuTarget(width,height)
  const arch=gpu.adapter
  const up=new Vector3(0,1,0)
  try{
    for(const studio of (daylight||single)?[false]:[false,true]){
      const name=studio?'studio':daylight?'daylight':'court'
      const start=performance.now()
      const world=studio?await scanStudio(s.setupStudio):s.makeCourt()
      const space=new s.Space(world),balls=new s.LightBalls(space)
      const camera=new PerspectiveCamera(40,width/height,.035,100),target=new Vector3()
      if(studio){
        s.fitStudio(camera,width/height)
        s.openStudio(camera,target)
        s.lightStudio(world,-118,.88,0xffffff)
      }else{
        s.fitView(camera,width/height)
        s.openingView(camera,target)
        if(daylight){
          const {angle,elevation,power}=s.courtLooks.daylight
          s.lightCourt(world,'daylight',angle,elevation,power)
        }else s.seedCourt(balls,camera,target)
      }
      const renderer=gpu.newRenderer()
      let observer
      const gi=new QuasiRayRenderer(renderer,world.scene,camera,{
        lighting:'dynamic',quality:'ultra',autoExposure:false,
        hdri:studio?s.studioFill():s.skyMap(),hdriExposure:studio?.64:daylight?s.courtLooks.daylight.exposure:s.duskExposure,
        dynamicObjects:[...world.objects.values()],
        bloom:{strength:.022},lensOptics:{vignette:.18}
      })
      try{
        const beginInit=performance.now()
        await gi.init()
        const initMs=Math.round(performance.now()-beginInit)
        gi.notifyLightChanged()
        await gpu.renderFrame(gi)
        const firstFrameMs=Math.round(performance.now()-beginInit)
        for(let i=1;i<6;i++)await gpu.renderFrame(gi)
        const prepMs=Math.round(performance.now()-start)
        const first=capture(gpu,await gpu.pixels(),name+'-opening')
        const info=gi.getStats()
        const grid=info.resolution
        assert.equal(info.activeTier,'ultra')
        assert.equal(grid.displayW,width);assert.equal(grid.displayH,height)
        assert.equal(grid.renderW,width);assert.equal(grid.renderH,height)
        assert.equal(grid.traceW,640);assert.equal(grid.traceH,360)
        const arm=camera.position.clone().sub(target)
        const move=mixed?courtMotion(world,camera,target):null
        const poses=single?[mixed?'mixed':'lights']:studio?['key','lights']:['orbit','lights']
        for(const pose of poses){
          if(pose==='lights' && !single){
            if(studio){
              s.lightStudio(world,-50,.105,0xfffaff)
              gi.settings.hdriExposure=.165
              s.dropStudio(balls,camera,target)
            }else s.seedCourt(balls,camera,target)
            gi.notifyLightChanged()
          }
          // Single-leg modes share the browser's opening trio and 30 warmup frames.
          for(let i=0;i<(single?24:20);i++)await gpu.renderFrame(gi)
          const ms=[],stalls=[],spans=[]
          const timer=profile?gi.engine.profiler:null
          if(timer)assert(timer.supported,'Profiling requires GPU timestamp queries')
          const passes=new Map(),starts=[],collections=[]
          const collect=entries=>{
            for(const e of entries)collections.push([e.startTime,e.startTime+e.duration])
          }
          observer=profile?new PerformanceObserver(list=>collect(list.getEntries())):null
          observer?.observe({entryTypes:['gc']})
          let last=null,rest=1
          for(let i=0;i<frames;i++){
            const begin=performance.now()
            if(move)move(i,frames)
            if(pose==='orbit'){
              const angle=.42*(.5-.5*Math.cos(Math.PI*i/(frames-1)))
              camera.position.copy(arm).applyAxisAngle(up,-angle).add(target)
              camera.lookAt(target)
            }
            if(pose==='key')s.lightStudio(world,-118+i*34/60,.88,0xffffff)
            else {
              balls.advance(.5/60)
              assert.equal(balls.count,daylight && pose==='orbit'?0:3)
            }
            gi.notifyLightGliding()
            if(timer){
              starts.push(begin)
              // The profiler captures callbacks on submit. Missing readbacks
              // leave a hole, and repeated passes sum within their own frame.
              timer.onFrame=(first,last)=>{spans[i]={first,last}}
              timer.onPass=(name,ms)=>{
                let times=passes.get(name)
                if(!times)passes.set(name,times=[])
                times[i]=(times[i]??0)+ms
              }
            }
            gi.render()
            const submit=performance.now()-begin
            const done=gpu.device.queue.onSubmittedWorkDone()
            let sleepMs=0
            if(last){
              if(pace && rest>0)Atomics.wait(signal,0,0,rest)
              const wait=performance.now()
              sleepMs=wait-begin-submit
              await last
              const pending=performance.now()-wait
              rest=Math.min(24,Math.max(0,rest+Math.min(2,(pending-.4)*.65)))
            }
            last=done
            if(i===frames-1)await done
            const fenceMs=performance.now()-begin-submit-sleepMs
            await new Promise(resolve=>setImmediate(resolve))
            if(gpu.errors.length)throw Error(gpu.errors[0])
            const dt=performance.now()-begin
            if(dt>40 && stalls.length<8) stalls.push({frame:i,submitMs:+submit.toFixed(2),dtMs:+dt.toFixed(2),
              ...(profile?{sleepMs:+sleepMs.toFixed(2),fenceMs:+fenceMs.toFixed(2)}:{})})
            ms.push(dt)
          }
          if(timer){
            timer.onFrame=timer.onPass=undefined
            collect(observer.takeRecords())
            observer.disconnect()
          }
          const moving=capture(gpu,await gpu.pixels(),name+'-'+pose)
          assert.notEqual(moving,first)
          for(let i=0;i<24;i++)await gpu.renderFrame(gi)
          const held=capture(gpu,await gpu.pixels(),name+'-'+pose+'-held')
          console.log(JSON.stringify({name,pose,arch,pace,version:info.version,prepMs,frames,grid,triangles:info.triangles,
            links:info.worldLighting,giMs:gi.getStats().gpuGiMs,stalls,first,moving,held,...summary(ms),
            ...(profile?{initMs,firstFrameMs,...timingReport(ms,spans,stalls,passes,starts,collections)}:{})}))
        }
      }finally{
        observer?.disconnect()
        gi.dispose();renderer.dispose();balls.dispose();space.dispose();world.dispose()
      }
    }
  }finally{gpu.dispose()}
}
run().then(()=>process.exit(0),e=>{console.error(String(e.stack||e).replace(/data:text\/javascript;base64,[A-Za-z0-9/+=]+/g,'showcase-scenes'));process.exit(1)})
