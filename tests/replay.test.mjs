import { test } from 'node:test'
import assert from 'node:assert/strict'
import { localDrift } from '../tools/measure-replay.mjs'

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
