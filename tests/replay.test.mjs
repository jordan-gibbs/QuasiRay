import { test } from 'node:test'
import assert from 'node:assert/strict'
import { localDrift, localOvershoot, measureReplay, settlingTrace } from '../tools/measure-replay.mjs'
import { browserIntervals, captureFrame, gpuTimings } from '../tools/gpu-timings.mjs'
import { WebGPUTimestampProfiler } from '../src/metrics/gpuTimer.ts'

test('timestamp slots preserve skipped passes until readback and discard stale names on reuse',async t=>{
  // Only supply the flag constants if the host has no native WebGPU.
  for(const [key,value] of Object.entries({
    GPUBufferUsage:{QUERY_RESOLVE:1,COPY_SRC:2,COPY_DST:4,MAP_READ:8},GPUMapMode:{READ:1},
  }))if(!(key in globalThis)){
    globalThis[key]=value
    t.after(()=>{delete globalThis[key]})
  }
  const pending=[],events=[]
  const timer=new WebGPUTimestampProfiler({
    features:new Set(['timestamp-query']),
    createQuerySet:()=>({destroy(){}}),
    createBuffer:()=>({
      mapState:'unmapped',destroy(){},unmap(){},
      mapAsync:()=>new Promise(resolve=>pending.push(resolve)),
      getMappedRange:()=>BigInt64Array.of(0n,1000000n,2000000n,5000000n).buffer,
    }),
  },2)
  t.after(()=>timer.dispose())
  function issue(id,full=true){
    timer.onPass=(name,ms)=>events.push([id,name,ms])
    timer.beginFrame()
    const writes=timer.timestampWritesFor('trace'+id)
    if(full){
      timer.recordSkippedPass('skip')
      assert.equal(timer.timestampWritesFor('post').beginningOfPassWriteIndex,2)
      assert.equal(timer.timestampWritesFor('overflow'),undefined)
    }
    timer.submitAndScheduleRead()
    return writes
  }
  const first=issue(0)
  issue(1)
  issue(2)
  assert.equal(issue(3,false),undefined)
  pending[0]();await Promise.resolve()
  assert.deepEqual(events,[[0,'trace0',1],[0,'skip',0],[0,'post',3]])
  assert.equal(issue(4,false),first)
  pending[2]();pending[1]();pending[3]();await Promise.resolve()
  assert.deepEqual(events.slice(3).map(([id])=>id),[2,2,2,1,1,1,4])
  assert.deepEqual(timer.getTimings(),[{name:'trace4',ms:1}])
})

test('delayed GPU callbacks keep submission order and sum repeated passes per frame',()=>{
  const spans=new Array(3),passes=new Map(),timer={}
  const callbacks=spans.fill(null).map((_,i)=>{
    captureFrame(timer,i,spans,passes)
    return {...timer}
  })
  callbacks[2].onFrame(40000000n,49000000n)
  callbacks[2].onPass('trace',4)
  callbacks[0].onPass('trace',2)
  callbacks[0].onPass('trace',1)
  callbacks[0].onPass('empty',NaN)
  callbacks[0].onFrame(0n,11000000n)
  callbacks[1].onFrame(13000000n,26000000n)
  const r=gpuTimings(spans,passes)
  assert.equal(r.measuredSpanMs.max,13)
  assert.equal(r.completionMs.max,23)
  assert.equal(r.completionMs.lateWithGap,1)
  assert.deepEqual(r.passMs,[{name:'trace',n:2,median:3,p95:4,p99:4,max:4}])
})

test('browser intervals distinguish queue skips, callback gaps and late fences on separate clocks',()=>{
  const t=700000000000000000n
  const spans=[{last:t},{first:t+3000000n,last:t+18000000n},undefined,{first:t+80000000n}]
  const rows=browserIntervals([10,60,140,160],[,[26,43]],{'-1':51,0:55,1:142},[1,2,3,4],spans,
    [{startTime:77,duration:70}])
  assert.deepEqual(rows,[
    {frame:2,ms:80,submit:2,skips:0,callbackGap:80,slotDelay:0,gpuGap:null,task:63},
    {frame:1,ms:50,submit:1,skips:2,callbackGap:17,slotDelay:41,gpuGap:3,task:0},
    {frame:3,ms:20,submit:3,skips:0,callbackGap:20,slotDelay:2,gpuGap:null,task:7},
  ])
  const [noData]=browserIntervals([0,17],[],{},[2],[],null)
  assert.deepEqual(noData,{frame:1,ms:17,submit:2,skips:0,callbackGap:17,slotDelay:null,gpuGap:null,task:null})
})

test('a browser without GPU timestamps reports no samples',()=>{
  assert.deepEqual(gpuTimings(new Array(360),new Map()),{
    measuredSpanMs:null,betweenSpansMs:null,passMs:[],completionMs:null
  })
})

test('GPU cadence counts gaps separately and never bridges a missing readback',async()=>{
  const profiler={supported:true}
  const gpu={device:{queue:{onSubmittedWorkDone:()=>Promise.resolve()}},errors:[]}
  let frame=0,now=1000000000000000000n
  const gi={engine:{profiler},notifyLightGliding(){},render(){
    const i=frame++
    const first=now+(i===2?9000000n:0n)
    now=first+(i===1?20000000n:10000000n)
    if(i!==4)profiler.onFrame(first,now)
  }}
  const r=await measureReplay(gpu,gi,{frames:30,profile:true,pace:false},()=>{})
  assert.equal(r.measuredSpanMs.n,29)
  assert.equal(r.measuredSpanMs.late,1)
  assert.equal(r.betweenSpansMs.max,9)
  assert.deepEqual(r.completionMs,{n:27,median:10,p95:19,p99:20,max:20,late:2,lateWithGap:1})
})

test('the stop comparison ignores alpha and counts strict per-pixel RGB changes',()=>{
  const a=new Uint8Array(4*10*10)
  const b=a.slice()
  b.set([36,0,0,255, 0,39,0,255])
  assert.deepEqual(localDrift(a,b,10,10),{mean:.25,p99:12,maxBlock:.25,over12:1,x:0,y:0})
  assert.throws(()=>localDrift(a,b,10,9))
})

test('settling permits in-range changes but identifies both bright and dark pulses',()=>{
  const a=Uint8Array.of(80,140,110,0, 0,255,245,0)
  const b=Uint8Array.of(95,130,100,0, 255,0,235,0)
  const frame=Uint8Array.of(116,109,105,255, 44,127,245,255)
  // One pixel overshoots by 21 red and undershoots by 21 green.
  const expected={mean:7,p99:14,maxBlock:7,over12:1,x:0,y:0}
  assert.deepEqual(localOvershoot(a,frame,b,2,1),expected)
  assert.deepEqual(localOvershoot(b,frame,a,2,1),expected)
  assert.equal(localOvershoot(a,b,b,2,1).maxBlock,0)
  assert.throws(()=>localOvershoot(a,frame.subarray(4),b,2,1))
})

test('settling distinguishes one-frame jumps from the largest excursions between checkpoints',()=>{
  const trace=settlingTrace(1,1)
  const frame=new Uint8Array(4)
  assert.throws(()=>trace.push(frame.subarray(1)))
  // Reuse the input to simulate a readback pool. The second channel
  // dips on draw 3, after the red spike on draw 2. Ignore alpha.
  for(const px of [[10,90,8,0],[100,80,9,255],[20,20,10,0],[30,50,11,255]]){
    frame.set(px)
    trace.push(frame)
  }
  const {frames,worstStep,overshoot}=trace.summary()
  assert.equal(frames,4)
  assert.deepEqual(worstStep,{from:2,to:3,mean:47,p99:47,maxBlock:47,over12:1,x:0,y:0})
  assert.deepEqual(overshoot,{mean:33.3333,p99:33,maxBlock:33.333,over12:1,x:0,y:0})
})

test('steady drift has no overshoot even when total change is large',()=>{
  const trace=settlingTrace(1,1)
  trace.push(new Uint8Array(4))
  assert.throws(()=>trace.summary())
  for(const value of [10,20,30])trace.push(new Uint8Array(4).fill(value))
  assert.equal(trace.summary().overshoot.maxBlock,0)
  assert.equal(trace.summary().worstStep.maxBlock,10)
})

test('a flicker at the screen edge is measured using only pixels inside the frame',()=>{
  const a=new Uint8Array(4*17*17)
  const b=a.slice()
  b.fill(255,b.length-4)
  assert.deepEqual(localDrift(a,b,17,17),{mean:.8824,p99:0,maxBlock:255,over12:1,x:16,y:16})
  assert.deepEqual(localDrift(b,b,17,17),{mean:0,p99:0,maxBlock:0,over12:0,x:0,y:0})
})

test('polling control preserves pose order, outstanding work and the final fence',async t=>{
  if(typeof Atomics.pause!=='function')return t.skip('Requires Node 24')
  let rendered=0,drained=0
  const gi={notifyLightGliding(){},render(){rendered++}}
  const queue={onSubmittedWorkDone(){
    const submitted=rendered
    return new Promise(resolve=>setImmediate(()=>{drained=submitted;resolve()}))
  }}
  const gpu={device:{queue},errors:[]}
  const options={frames:30,pollBackoff:true}
  const result=await measureReplay(gpu,gi,options,i=>{
    assert.equal(i,rendered)
    assert.ok(rendered-drained<=1)
  })
  assert.equal(drained,30)
  assert.ok(result.backoffTicks>0)
  assert.equal(result.pollBackoffUs,100)
  await assert.rejects(measureReplay(gpu,gi,{...options,pace:true},()=>{}),/Choose either/)
  assert.equal(rendered,30)
})
