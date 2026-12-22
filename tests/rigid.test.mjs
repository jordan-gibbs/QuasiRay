import { test } from 'node:test'
import assert from 'node:assert/strict'
import { packContactMotion } from '../src/experiments/contactMotion.ts'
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

test('mobile diffuse transport samples the packed map once, in linear light, at the receiver',()=>{
  const bvh=triangles([0])
  const shade=bvh.triShadeData
  // A two-by-two tile with gutters. Every probe lies within the four
  // texel centers, including when wrapping negative coordinates.
  bvh.atlasData=new Uint8Array(4*4*4)
  bvh.atlasWidth=bvh.atlasHeight=4
  bvh.atlasRects=new Float32Array([.25,.25,.5,.5])
  bvh.atlasTexCount=1
  for(let i=0;i<4;i++){
    bvh.atlasData.set([i%2?255:0,i<2?0:255,128,255],4*(5+i%2+4*(i>>1)))
  }
  shade.set([.4,.8,.6,.2],4)
  shade.set([-.75,1.25,-.25,1.25,-.75,1.75,0,2],12)
  const receivers=()=>buildMobileReceivers(bvh,new Float32Array(),new Uint32Array(),24)
  const field=receivers()
  assert.equal(field.count,24)
  for(let i=0;i<field.count;i++){
    const d=28*i
    const x=field.data[d]/6,y=(field.data[d+1]-1)/4
    const rgb=[.4*x,.8*(1-y),.6*.2158605]
    rgb.forEach((v,c)=>assert(Math.abs(v-field.data[d+16+c])<1e-6))
    assert.equal(field.data[d+19],shade[7])
    assert.deepEqual([...field.data.slice(d+8,d+11)],[0,0,0])
  }
  shade[19]=-2
  const plain=receivers()
  assert(Math.abs(.8*(plain.data[1]-1)/4-plain.data[17])<1e-6)
  shade[18]=-1
  assert.deepEqual(receivers().data.slice(16,20),shade.slice(4,8))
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

function blocker(slot,options={}){
  return {
    slot,root:{visible:true},movedThisFrame:true,emissiveCount:0,hasTransmissive:false,
    curModelMatrix:new Matrix4().makeTranslation(.125,0,0),prevModelMatrix:new Matrix4(),
    localBoundsMin:new Vector3(-1,0,-1),localBoundsMax:new Vector3(1,2,1),...options
  }
}

test('contact motion uses the previous center, including off-axis pivots and nonuniform scale',()=>{
  const a=new Matrix4().makeRotationZ(.1).scale(new Vector3(2,3,1))
  const b=new Matrix4().makeScale(2,3,1)
  const out=new Float32Array(16*8).fill(-1)
  const n=packContactMotion([blocker(2,{movedThisFrame:false}),blocker(4,{curModelMatrix:a,prevModelMatrix:b}),blocker(15)],out)
  assert.equal(n,2)
  assert(out.subarray(0,8).every(v=>v===-1))
  const center=new Vector3(0,1,0).applyMatrix4(a)
  assert(new Vector3().fromArray(out,8).distanceTo(center)<1e-6)
  assert(new Vector3().fromArray(out,12).add(center).distanceTo(new Vector3(0,3,0))<1e-6)
  assert.equal(out[11],4)
  assert(Math.abs(out[15]-1/Math.sqrt(14))<1e-6)
  assert.deepEqual(Array.from(out.subarray(16,23)),[.125,1,0,15,-.125,0,0])
})

test('contact motion skips teleports, hidden and optical objects, emitters and large rotations',()=>{
  const out=new Float32Array(16*8)
  const ignored=[
    {curModelMatrix:new Matrix4()}, {root:{visible:false}},
    {hasTransmissive:true}, {emissiveCount:1},
    {curModelMatrix:new Matrix4().makeTranslation(12,0,0)},
    {curModelMatrix:new Matrix4().makeRotationZ(Math.PI/2).setPosition(1,1.05,0)},
    {curModelMatrix:new Matrix4().makeScale(1,.65,1).setPosition(0,.4,0)}
  ]
  assert.equal(packContactMotion(ignored.map((o,i)=>blocker(i+1,o)),out),0)
  assert.equal(packContactMotion(Array.from({length:15},(_,i)=>blocker(i+1)),out),15)
  assert.equal(out[15*8+3],15)
})
