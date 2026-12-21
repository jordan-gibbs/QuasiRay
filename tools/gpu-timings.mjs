// These timestamps bracket QuasiRay's instrumented passes. Camera updates,
// rasterization before the first timestamp and presentation are outside them.
export const frameBudget=1000/60
export const quant=(a,p)=>+a[Math.ceil(a.length*p)-1].toFixed(3)

export function captureFrame(timer,i,spans,passes){
  // Capture callbacks at submission so out-of-order readbacks keep their
  // original frame number. Multiple invocations of one pass add together.
  timer.onFrame=(first,last)=>{spans[i]={first,last}}
  timer.onPass=(name,ms)=>{
    let times=passes.get(name)
    if(!times)passes.set(name,times=[])
    times[i]=(times[i]??0)+ms
  }
}

// Match delayed timestamps by submission. GPU timestamps share a clock
// with each other, not with performance.now(). Never subtract across clocks.
export function gpuTimings(spans,passes,stalls=[]){
  const work=[],gaps=[],completions=[]
  let lateWithGap=0
  const gpuMs=i=>spans[i]?Number(spans[i].last-spans[i].first)/1e6:null
  const gapMs=i=>spans[i]&&spans[i-1]?Number(spans[i].first-spans[i-1].last)/1e6:null
  for(let i=0;i<spans.length;i++){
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
    stall.neighbors=[i-1,i,i+1].filter(j=>j>=0&&j<spans.length).map(frame=>({
      frame,gpuMs:gpuMs(frame),gapMs:gapMs(frame)
    }))
  }
  const passMs=[...passes].flatMap(([name,times])=>{
    const stats=dist(times.filter(Number.isFinite))
    return stats?[{name,...stats}]:[]
  })
    .sort((a,b)=>b.median-a.median)
  const budget=a=>a.length?{...dist(a),late:a.filter(x=>x>frameBudget).length}:null
  return {measuredSpanMs:budget(work),betweenSpansMs:dist(gaps),passMs,
    completionMs:completions.length?{...budget(completions),lateWithGap}:null}
}
