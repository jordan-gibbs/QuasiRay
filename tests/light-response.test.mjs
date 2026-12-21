import {test} from 'node:test'
import assert from 'node:assert/strict'
import {phase,compareHeld,compareSweep,comparePath,receiverPattern,contactBand} from '../tools/light-response.mjs'

const areas=[[2,3],[5,7]]
const rgb=(a,b)=>Float32Array.of(a,a,a,b,b,b)
const ramp=Array.from({length:36},(_,i)=>rgb(i,255-i*2))

test('pose repeats distinguish a one-channel flash from a persistent offset',()=>{
  const samples=ramp.map(p=>p.slice())
  for(const p of samples)p[1]+=1
  const offset=comparePath(ramp,samples,areas)
  assert.equal(offset.mean,.167)
  assert.equal(offset.curvature.max,0)
  samples[13][5]-=6
  const flash=comparePath(ramp,samples,areas)
  assert.equal(flash.frame,13)
  assert.deepEqual(flash.xy,[5,7])
  assert.equal(flash.curvature.max,6)
  assert.equal(flash.over2,1)
  assert.throws(()=>comparePath(ramp,samples.slice(1),areas),RangeError)
  assert.throws(()=>comparePath(ramp,samples,areas.slice(1)),RangeError)
  samples[1][0]=NaN
  assert.throws(()=>comparePath(ramp,samples,areas),RangeError)
})

const checkpointFrames=[6,12,18,24]
function checkpoints(samples){
  return checkpointFrames.map(frame=>({frame,target:samples[frame],control:samples[frame]}))
}

test('linear intensity changes cancel while a colored flash stays localized',()=>{
  assert.equal(phase(ramp,areas).max,0)
  const burst=ramp.map(p=>p.slice())
  burst[17][5]+=4
  burst[17][3]-=3
  const score=phase(burst,areas)
  assert.equal(score.frame,17)
  assert.deepEqual(score.xy,[5,7])
  assert.equal(score.over2,1)
  assert.equal(score.max,4)
})

test('a three-frame lag is measurable even when the live signal is perfectly smooth',()=>{
  const behind=ramp.map((_,i)=>ramp[Math.max(0,i-3)])
  const scores=compareHeld(behind,checkpoints(ramp))
  assert.equal(scores.bestOffset,3)
  assert.equal(scores.bestError,0)
  assert.equal(scores.mean,4.5)
  assert.equal(compareHeld(ramp,checkpoints(ramp)).bestOffset,0)
  const flat=ramp.map(()=>ramp[0])
  assert.equal(compareHeld(flat,checkpoints(flat)).bestOffset,0)
})

test('a genuine moving boundary cancels against co-located light poses',()=>{
  const frames=ramp.map((_,i)=>rgb(i<13?20:110,7))
  const holds=frames.map(target=>({target,control:target}))
  const scores=compareSweep(frames,holds,areas)
  assert.equal(scores.reference.max,45)
  assert.equal(scores.residual.max,0)
  const blurred=frames.map((p,i)=>i===13?rgb(65,7):p)
  assert.equal(compareSweep(blurred,holds,areas).residual.max,45)
})

test('receiver pattern measures alternating error at the trace spacing and respects excluded pixels',()=>{
  const w=10,h=9,d=2
  const errors=new Float32Array(w*h).fill(NaN)
  const measure=()=>receiverPattern(errors,w,h,d)
  assert.deepEqual(measure(),{step:d,count:0,rms:null,over1:0})
  for(let y=0;y<h;y+=d)for(let x=0;x<w;x+=d)errors[x+y*w]=3*x-2*y+9
  assert.deepEqual(measure(),{step:d,count:9,rms:0,over1:0})
  for(let y=0;y<h;y+=d)for(let x=0;x<w;x+=d)errors[x+y*w]+=(x/d+y/d)%2?2:-2
  assert.deepEqual(measure(),{step:d,count:9,rms:2,over1:9})
  errors[0]=NaN
  assert.deepEqual(measure(),{step:d,count:8,rms:2,over1:8})
  assert.throws(()=>receiverPattern(errors,w,h,0),RangeError)
})

test('contact band uses Euclidean distance, clips rows and omits the rim and nonreceivers',()=>{
  const mask=Uint8Array.from([
    2,1,1,1,1,1,
    1,0,1,1,1,1,
    1,1,1,1,1,1,
    1,1,1,1,2,2
  ])
  const initial=mask.slice()
  assert.deepEqual([...contactBand(mask,6,4,2)],[
    0,1,1,0,0,0,
    1,0,0,0,1,1,
    1,0,0,1,1,1,
    0,0,1,1,0,0
  ])
  assert.deepEqual(mask,initial)
  assert.throws(()=>contactBand(mask,6,4,0),RangeError)
  assert.throws(()=>contactBand(mask,6,3,1),RangeError)
})
