import { test } from 'node:test'
import assert from 'node:assert/strict'
import { Matrix4, Vector3 } from 'three/webgpu'
import { buildMobileGrid, buildMobileReceivers } from '../src/experiments/mobileReceivers.ts'

// One compact leaf and one large triangle per rigid slot. The two surfaces
// coincide in local coordinates and have different world transforms.
function triangles(materials=[0,0]){
  const n=materials.length
  const nodes=new Uint32Array(n*28)
  const triGeomData=new Float32Array(n*12),triShadeData=new Float32Array(n*24)
  const dynamicInstances=materials.map((transmission,i)=>{
    nodes[28*i+24]=(1<<24)|i
    triGeomData.set([0,0,0,0, 6,0,0,0, 0,4,0,0],12*i)
    triShadeData.set([0,0,1,.6,.8,.8,.8,0,0,0,0,transmission],24*i)
    return {slot:i+1,blasRoot:i,curModelMatrix:new Matrix4().makeRotationY(i*.8).setPosition(2*i,1,-i),
      localBoundsMin:new Vector3(),localBoundsMax:new Vector3(6,4,0)}
  })
  return {nodesBuf:nodes.buffer,nodeCount:n,triCount:n,triGeomData,triShadeData,dynamicInstances}
}

function lookup(words,slots,slot,p){
  const h=words.length-8*(slots-slot+1),floats=new Float32Array(words.buffer)
  const n=words[h+7]
  const dims=[n&255,(n>>8)&255,n>>16]
  const [x,y,z]=dims.map((d,k)=>Math.max(0,Math.min(d-1,Math.floor((p[k]-floats[h+k])*floats[h+4+k]*d))))
  const address=words.length-2*words[h+3]+4*(x+dims[0]*(y+dims[1]*z))
  assert(address>=0&&address+4<=words.length-slots*8)
  return [...new Uint16Array(words.buffer,address*4,8)].filter(id=>id!==65535)
}

test('rigid-only lighting has no static prefix and no cross-object aliases',()=>{
  const bvh=triangles()
  const field=buildMobileReceivers(bvh,new Float32Array(),new Uint32Array([0]),512,true)
  assert.equal(field.staticCount,0)
  assert.equal(field.count,512)
  const grid=buildMobileGrid(bvh,field)
  for(let slot=1;slot<=2;slot++){
    assert.equal(field.indices[1+2*(slot-1)],0xfffffffe)
    const start=field.indices.length-4-8*field.count
    for(const p of [[.1,.1,0],[3.2,1.4,0],[2.5,.3,0],[1.2,2.5,0]]){
      const ids=lookup(grid,2,slot,p)
      assert(ids.length>0)
      assert(ids.every(id=>field.indices[start+id*8+3]===slot))
      assert(ids.some(id=>new Vector3().fromArray(new Float32Array(field.indices.buffer),start+8*id)
        .distanceToSquared(new Vector3(...p))<4*field.data[id*28+3]))
    }
  }
})

test('static prefix survives a mixed solve and glass-only bodies have no diffuse samples',()=>{
  const bvh=triangles([1,0])
  const rows=new Float32Array(3*28).fill(.5)
  const indices=new Uint32Array([0,2,1])
  const field=buildMobileReceivers(bvh,rows,indices,256,true)
  const grid=buildMobileGrid(bvh,field)
  assert.deepEqual(field.data.slice(0,rows.length),rows)
  assert.deepEqual(field.indices.slice(0,indices.length),indices)
  assert.deepEqual(lookup(grid,2,1,[1,1,0]),[])
  const ids=lookup(grid,2,2,[1,1,0])
  assert(ids.length && ids.every(id=>id>=3&&id<259))
  for(const [geometry,budget] of [[triangles([1]),64],[triangles(),0],[triangles(),1]]){
    assert.equal(buildMobileReceivers(geometry,new Float32Array(),new Uint32Array(),budget,true).count,0)
  }
})
