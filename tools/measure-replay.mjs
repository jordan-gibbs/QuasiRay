// Shared offscreen submission and timing. Bound both replays to two
// outstanding submissions and include the final drain in wall time.
import {PerformanceObserver} from 'node:perf_hooks'
import assert from 'node:assert/strict'

const frameBudget=1000/60
const signal=new Int32Array(new SharedArrayBuffer(4))
const quant=(a,p)=>+a[Math.ceil(a.length*p)-1].toFixed(3)
function summary(a){
  const sorted=[...a].sort((a,b)=>a-b)
  return {fps:+(1000*a.length/a.reduce((x,y)=>x+y,0)).toFixed(1),p50:quant(sorted,.5),
    p95:quant(sorted,.95),p99:quant(sorted,.99),max:quant(sorted,1),late:a.filter(x=>x>frameBudget).length}
}
// Match delayed timestamps by submission. GPU timestamps share a clock
// with each other, not with performance.now(). Never subtract across clocks.
function timingReport(wall,spans,stalls,passes,starts,collections){
  const work=[],gaps=[],completions=[]
  let lateWithGap=0
  const gpuMs=i=>spans[i]?Number(spans[i].last-spans[i].first)/1e6:null
  const gapMs=i=>spans[i]&&spans[i-1]?Number(spans[i].first-spans[i-1].last)/1e6:null
  for(let i=0;i<wall.length;i++){
    if(spans[i])work.push(gpuMs(i))
    // Only adjacent samples on the GPU clock are comparable. A missing
    // readback must not make a double-length frame. Include idle time
    // before this frame, independently of the host's two-deep fence loop.
    if(spans[i]&&spans[i-1]){
      gaps.push(gapMs(i))
      const elapsed=Number(spans[i].last-spans[i-1].last)/1e6
      completions.push(elapsed)
      if(elapsed>frameBudget && gpuMs(i)<=frameBudget)lateWithGap++
    }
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
  const budget=a=>a.length?{...dist(a),late:a.filter(x=>x>frameBudget).length}:null
  return {measuredSpanMs:budget(work),betweenSpansMs:dist(gaps),passMs,
    completionMs:completions.length?{...budget(completions),lateWithGap}:null,
    gcMs:+overlap.reduce((a,b)=>a+b,0).toFixed(3)}
}


// Locate the strongest local lighting change in the uncompressed pixels.
// Scan the whole output so a small trouble spot cannot hide in an average.
export function localDrift(a,b,width,height) {
  assert(width>0&&height>0&&width*height*4===a.length&&a.length===b.length)
  const block=16
  const hist=new Uint32Array(256)
  let strongest=0,sum=0,large=0,ax=0,ay=0
  for(let by=0;by<height;by+=block)for(let bx=0;bx<width;bx+=block){
    const bottom=Math.min(height,by+block),right=Math.min(width,bx+block)
    let s=0
    for(let y=by;y<bottom;y++)for(let x=bx;x<right;x++){
      const i=4*(y*width+x)
      const d=(Math.abs(a[i]-b[i])+Math.abs(a[i+1]-b[i+1])+Math.abs(a[i+2]-b[i+2]))/3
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

export async function measureReplay(gpu,gi,{frames,profile,pace},pose){
  assert(Number.isSafeInteger(frames)&&frames>=30&&frames<=1800)
  const ms=[],stalls=[],spans=[]
  const timer=profile?gi.engine.profiler:null
  if(timer)assert(timer.supported,'Profiling requires GPU timestamp queries')
  const passes=new Map(),starts=[],collections=[]
  const collect=entries=>{
    for(const e of entries)collections.push([e.startTime,e.startTime+e.duration])
  }
  const observer=profile?new PerformanceObserver(list=>collect(list.getEntries())):null
  observer?.observe({entryTypes:['gc']})
  try{
    let last=null,rest=1
    for(let i=0;i<frames;i++){
      const begin=performance.now()
      pose(i)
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
    if(observer)collect(observer.takeRecords())
    return {stalls,...summary(ms),
      ...(profile?timingReport(ms,spans,stalls,passes,starts,collections):{})}
  }finally{
    if(timer)timer.onFrame=timer.onPass=undefined
    observer?.disconnect()
  }
}
