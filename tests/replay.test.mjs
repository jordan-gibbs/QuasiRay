import { test } from 'node:test'
import assert from 'node:assert/strict'
import { localDrift, localOvershoot, measureReplay } from '../tools/measure-replay.mjs'
import { captureFrame, gpuTimings } from '../tools/gpu-timings.mjs'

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

test('a flicker at the screen edge is measured using only pixels inside the frame',()=>{
  const a=new Uint8Array(4*17*17)
  const b=a.slice()
  b.fill(255,b.length-4)
  assert.deepEqual(localDrift(a,b,17,17),{mean:.8824,p99:0,maxBlock:255,over12:1,x:16,y:16})
  assert.deepEqual(localDrift(b,b,17,17),{mean:0,p99:0,maxBlock:0,over12:0,x:0,y:0})
})
