import { test } from 'node:test'
import assert from 'node:assert/strict'
import { localDrift, measureReplay } from '../tools/measure-replay.mjs'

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

test('a flicker at the screen edge is measured using only pixels inside the frame',()=>{
  const a=new Uint8Array(4*17*17)
  const b=a.slice()
  b.fill(255,b.length-4)
  assert.deepEqual(localDrift(a,b,17,17),{mean:.8824,p99:0,maxBlock:255,over12:1,x:16,y:16})
  assert.deepEqual(localDrift(b,b,17,17),{mean:0,p99:0,maxBlock:0,over12:0,x:0,y:0})
})
