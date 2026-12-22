import { test } from 'node:test'
import assert from 'node:assert/strict'
import { BoxGeometry, SphereGeometry, TorusGeometry, Vector3 } from 'three/webgpu'
import { fitShadowBound, MAX_BOUND_FACES } from '../src/experiments/shadowBounds.ts'
import { packed } from '../tools/shadow-fixture.mjs'

test('rigid shadow bounds fit a box and a stretched sphere with a UV seam',()=>{
  const box=fitShadowBound(...packed(new BoxGeometry(2,4,8).translate(-3,5,9)))
  assert.deepEqual([...box.slice(0,3)],[-3,5,9])
  assert.deepEqual([...box.slice(4,7)],[1,.5,.25])
  assert(box[3]<-.99 && box[3]>-1)
  const ball=fitShadowBound(...packed(new SphereGeometry(1,48,32).scale(1,2,4)))
  assert(ball[3]>.98 && ball[3]<1 && ball[7]>1 && ball[7]<1.01)
})

test('holes, nearly joined edges, inconsistent winding and duplicate faces cannot assert a shadow',()=>{
  const g=new BoxGeometry(2,2,2).toNonIndexed()
  const [geom,ends,n,lo,hi]=packed(g)
  assert.equal(fitShadowBound(geom,ends,n-1,lo,hi),null)
  const dup=new Float32Array([...geom,...geom.slice(0,12)])
  const repeated=new Float32Array([...ends,...ends.slice(0,6)])
  assert.equal(fitShadowBound(dup,repeated,n+1,lo,hi),null)
  const p=g.getAttribute('position')
  const b=new Vector3().fromBufferAttribute(p,1),c=new Vector3().fromBufferAttribute(p,2)
  p.setXYZ(1,c.x,c.y,c.z);p.setXYZ(2,b.x,b.y,b.z)
  assert.equal(fitShadowBound(...packed(g)),null)
  p.setXYZ(2,c.x,c.y,c.z);p.setXYZ(1,b.x*.999999,b.y,b.z)
  assert.equal(fitShadowBound(...packed(g)),null)
})

test('surfaces without an interior around the bounds center fall back to traversal',()=>{
  assert.equal(fitShadowBound(...packed(new TorusGeometry(2,.5,12,48))),null)
  const [geom,ends,n,lo,hi]=packed(new BoxGeometry())
  assert.equal(fitShadowBound(geom,ends,n,lo,lo),null)
  assert.equal(fitShadowBound(geom,ends,MAX_BOUND_FACES+1,lo,hi),null)
  geom[0]=NaN
  assert.equal(fitShadowBound(geom,ends,n,lo,hi),null)
})


test('only uniform transmission can skip per-triangle classification',()=>{
  const args=packed(new BoxGeometry(2,2,2))
  const [geom,ends,n,lo,hi]=args
  geom[11]=.05
  assert(fitShadowBound(...args)[7]>0)
  geom[11]=.050001
  assert.equal(fitShadowBound(...args),null)
  for(let i=0;i<n;i++)geom[12*i+11]=1
  assert(fitShadowBound(...args)[7]<0)
  assert.equal(fitShadowBound(geom,ends,n,lo,hi.clone().multiplyScalar(.999)),null)
  ends[0]=NaN
  assert.equal(fitShadowBound(...args),null)
})
