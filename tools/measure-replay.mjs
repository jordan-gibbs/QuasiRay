// Shared offscreen submission and timing. Bound both replays to two
// outstanding submissions and include the final drain in wall time.
import {PerformanceObserver} from 'node:perf_hooks'
import assert from 'node:assert/strict'

import {captureFrame,frameBudget,gpuTimings,quant} from './gpu-timings.mjs'

const signal=new Int32Array(new SharedArrayBuffer(4))
function summary(a){
  const sorted=[...a].sort((a,b)=>a-b)
  return {fps:+(1000*a.length/a.reduce((x,y)=>x+y,0)).toFixed(1),p50:quant(sorted,.5),
    p95:quant(sorted,.95),p99:quant(sorted,.99),max:quant(sorted,1),late:a.filter(x=>x>frameBudget).length}
}
function timingReport(wall,spans,stalls,passes,starts,collections){
  // GC entries and frame starts both use the Node performance clock. A
  // collection may span multiple intervals. Only count the actual overlap.
  const overlap=starts.map((start,i)=>{
    const stop=start+wall[i]
    let ms=0
    for(const [a,b] of collections)ms+=Math.max(0,Math.min(stop,b)-Math.max(start,a))
    return ms
  })
  for(const stall of stalls)stall.gcMs=+overlap[stall.frame].toFixed(3)
  return {...gpuTimings(spans,passes,stalls),
    gcMs:+overlap.reduce((a,b)=>a+b,0).toFixed(3)}
}


// Locate the strongest local lighting change in the uncompressed pixels.
// Scan the whole output so a small trouble spot cannot hide in an average.
function summarizeChanges(width,height,channel) {
  assert(Number.isSafeInteger(width)&&width>0&&Number.isSafeInteger(height)&&height>0)
  const block=16
  const hist=new Uint32Array(256)
  let strongest=0,sum=0,large=0,ax=0,ay=0
  for(let by=0;by<height;by+=block)for(let bx=0;bx<width;bx+=block){
    const bottom=Math.min(height,by+block),right=Math.min(width,bx+block)
    let s=0
    for(let y=by;y<bottom;y++)for(let x=bx;x<right;x++){
      const i=4*(y*width+x)
      const d=(channel(i)+channel(i+1)+channel(i+2))/3
      s+=d
      hist[Math.round(d)]++
      if(d>12)large++
    }
    sum+=s
    const avg=s/((right-bx)*(bottom-by))
    if(avg>strongest){strongest=avg;ax=bx;ay=by}
  }
  let p=0,n=0
  while(n+hist[p]<width*height*.99){n+=hist[p++]}
  return {mean:+(sum/(width*height)).toFixed(4),p99:p,maxBlock:+strongest.toFixed(3),over12:large,x:ax,y:ay}
}

// Monitor every draw, including those between reference checkpoints.
// The strongest jump is a single transition. Overshoot tracks each
// channel's largest excursion beyond its first and last values, even if
// different parts of the image peak on different draws.
export function settlingTrace(width,height){
  assert(Number.isSafeInteger(width)&&width>0&&Number.isSafeInteger(height)&&height>0)
  const size=width*height*4
  const first=new Uint8Array(size),last=new Uint8Array(size)
  const low=new Uint8Array(size),high=new Uint8Array(size)
  let frames=0,worstStep
  return {
    push(pixels){
      assert(pixels instanceof Uint8Array && pixels.length===size)
      if(!frames){
        first.set(pixels)
        low.set(pixels)
        high.set(pixels)
      }else{
        const step=localDrift(last,pixels,width,height)
        if(!worstStep||step.maxBlock>worstStep.maxBlock)worstStep={from:frames,to:frames+1,...step}
        for(let i=0;i<size;i++){
          low[i]=Math.min(low[i],pixels[i])
          high[i]=Math.max(high[i],pixels[i])
        }
      }
      last.set(pixels)
      frames++
    },
    summary(){
      assert(frames>=2)
      const overshoot=summarizeChanges(width,height,i=>Math.max(
        high[i]-Math.max(first[i],last[i]),Math.min(first[i],last[i])-low[i]))
      return {frames,worstStep,overshoot}
    }
  }
}

export function localDrift(a,b,width,height) {
  assert(width*height*4===a.length&&a.length===b.length)
  return summarizeChanges(width,height,i=>Math.abs(a[i]-b[i]))
}

// How far does the intermediate frame move outside the range spanned
// by the last moving and final held frames? Measure each channel so a
// hue flash is visible even when the average brightness stays constant.
export function localOvershoot(start,frame,end,width,height) {
  assert(width*height*4===start.length&&start.length===frame.length&&frame.length===end.length)
  return summarizeChanges(width,height,i=>Math.max(0,
    frame[i]-Math.max(start[i],end[i]),Math.min(start[i],end[i])-frame[i]))
}

// Optional control for Dawn's Node event pump. Some builds post a fresh
// immediate for every unsuccessful poll. On a busy queue this can dominate
// allocation and GC. A short CPU pause once per event-loop turn lets the
// current poll retire. All waits and the last GPU fence are still timed.
// This is a CPU-intensive diagnostic, strictly outside the browser and SDK.
const pollIntervalMs=.1
function startPollBackoff(){
  assert(typeof Atomics.pause==='function','Polling control needs Atomics.pause (Node 24)')
  let count=0
  function step(){
    const start=performance.now()
    do{Atomics.pause()}while(performance.now()-start<pollIntervalMs)
    count++
    next=setImmediate(step)
    next.unref()
  }
  let next=setImmediate(step)
  next.unref()
  return {stop:()=>clearImmediate(next),ticks:()=>count}
}

export async function measureReplay(gpu,gi,{frames,profile,pace,pollBackoff=false},pose){
  assert(Number.isSafeInteger(frames)&&frames>=30&&frames<=1800)
  assert(!(pollBackoff&&pace),'Choose either --poll-backoff or --pace')
  const ms=[],stalls=[],spans=new Array(frames)
  const timer=profile?gi.engine.profiler:null
  if(timer)assert(timer.supported,'Profiling requires GPU timestamp queries')
  const passes=new Map(),starts=[],collections=[]
  const collect=entries=>{
    for(const e of entries)collections.push([e.startTime,e.startTime+e.duration])
  }
  const observer=profile?new PerformanceObserver(list=>collect(list.getEntries())):null
  const backoff=pollBackoff?startPollBackoff():null
  try{
    observer?.observe({entryTypes:['gc']})
    let last=null,rest=1
    for(let i=0;i<frames;i++){
      const begin=performance.now()
      pose(i)
      gi.notifyLightGliding()
      if(timer){
        starts.push(begin)
        captureFrame(timer,i,spans,passes)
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
    if(observer)collect(observer.takeRecords())
    return {stalls,...summary(ms),
      ...(backoff?{pollBackoffUs:pollIntervalMs*1000,backoffTicks:backoff.ticks()}:{}),
      ...(profile?timingReport(ms,spans,stalls,passes,starts,collections):{})}
  }finally{
    backoff?.stop()
    if(timer)timer.onFrame=timer.onPass=undefined
    observer?.disconnect()
  }
}
