// Compare the production WGSL bounds against exhaustive triangle tests.
// Do this in local space with finite endpoints and nonzero ray offsets.
import assert from 'node:assert/strict'
import {BoxGeometry,SphereGeometry,IcosahedronGeometry} from 'three/webgpu'
import {fitShadowBound} from '../src/experiments/shadowBounds.ts'
import {packed} from './shadow-fixture.mjs'
import {gpuTarget} from './gpu-target.mjs'
import {readFileSync} from 'node:fs'

const source=name=>readFileSync(new URL('../src/experiments/shaders/'+name+'.wgsl',import.meta.url),'utf8')
const code=String.raw`
const qr_fused=true;
${source('bvhCommon')}
struct Param { shadowBounds:array<vec4f,32>, }
struct Ray { begin:vec4f, end:vec4f, }
@group(0) @binding(0) var<uniform> params:Param;
@group(0) @binding(1) var<storage,read> tris:array<TriGeom>;
@group(0) @binding(2) var<storage,read> rays:array<Ray>;
@group(0) @binding(3) var<storage,read_write> stats:array<atomic<u32>>;
${source('shadowBounds')}
@compute @workgroup_size(64)
fn probe(@builtin(global_invocation_id) id:vec3u) {
  let ray=rays[id.x];
  let v=ray.end.xyz-ray.begin.xyz;
  let d=normalize(v);
  let lo=ray.begin.w;
  let hi=length(v)-ray.end.w;
  if(hi<=lo){return;}
  let quick=boundVisibility(1u,ray.begin.xyz,d,lo,hi);
  if(quick<0.){atomicAdd(&stats[2],1u);return;}
  var hit=false;
  for(var i=0u;i<arrayLength(&tris);i++){
    if(intersectTriangle(ray.begin.xyz,d,tris[i],lo,hi,1.e-9).hit){hit=true;break;}
  }
  atomicAdd(&stats[u32(quick)],1u);
  if(hit!=(quick==0.)){
     atomicAdd(&stats[3u+u32(quick)],1u);
     atomicMax(&stats[5],id.x);
  }
}`

const n=131072
let seed=1433184
function random(){seed=(Math.imul(1664525,seed)+1013904223)>>>0;return seed/2147483648-1}
function segments(bound){
  // Include parallel components and origins or endpoints in the inner volume.
  const rays=new Float32Array(8*n)
  for(let j=0;j<n;j++){
    for(let k=0;k<3;k++){
      const origin=random()*(j%5===0?.98:1.7)
      const end=j%5===1&&k<2?origin:random()*(j%5===2?.98:1.7)
      rays[j*8+k]=origin/bound[4+k]+bound[k]
      rays[j*8+4+k]=end/bound[4+k]+bound[k]
    }
    rays[j*8+3]=.001+Math.abs(random())*.03
    rays[j*8+7]=.001+Math.abs(random())*.02
  }
  return rays
}

async function check(device,pipe,shape){
  const args=packed(shape),bound=fitShadowBound(...args)
  assert(bound,'No shell for '+shape.type)
  const params=new Float32Array(128)
  params.set(bound,8)
  const entries=[params,args[0],segments(bound),new Uint32Array(6)].map((data,binding)=>{
    const kind=binding===0?GPUBufferUsage.UNIFORM:GPUBufferUsage.STORAGE
    const buffer=device.createBuffer({size:data.byteLength,usage:kind|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST})
    device.queue.writeBuffer(buffer,0,data)
    return {binding,resource:{buffer}}
  })
  const out=device.createBuffer({size:24,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ})
  try{
    const enc=device.createCommandEncoder(),pass=enc.beginComputePass()
    pass.setPipeline(pipe)
    pass.setBindGroup(0,device.createBindGroup({layout:pipe.getBindGroupLayout(0),entries}))
    pass.dispatchWorkgroups(n/64)
    pass.end()
    enc.copyBufferToBuffer(entries[3].resource.buffer,0,out,0,24)
    device.queue.submit([enc.finish()])
    await out.mapAsync(GPUMapMode.READ)
    const [hits,misses,uncertain,falseHits,falseMisses,last]=new Uint32Array(out.getMappedRange())
    assert(hits>0 && misses>0 && uncertain>0,'Missing decision type on '+shape.type)
    assert.equal(falseHits+falseMisses,0,'Incorrect visibility on '+shape.type+' including ray '+last)
    console.log(shape.type,args[2],'triangles,',hits,'hits,',misses,'misses,',uncertain,'fallbacks')
  }finally{
    out.destroy()
    for(const {resource} of entries)resource.buffer.destroy()
  }
}

async function run(){
  const gpu=await gpuTarget(64,64,{timestamps:false})
  try{
    const compute={module:gpu.device.createShaderModule({code}),entryPoint:'probe'}
    const pipe=await gpu.device.createComputePipelineAsync({layout:'auto',compute})
    const shapes=[
      new BoxGeometry(2,1,4),
      new SphereGeometry(1,32,20).scale(.5,1,2),
      new IcosahedronGeometry(1,0),
      new SphereGeometry(1,16,16).rotateZ(.56).scale(.16,1,.9)
    ]
    for(const shape of shapes)await check(gpu.device,pipe,shape)
    assert.deepEqual(gpu.errors,[])
  }finally{gpu.dispose()}
}
run().then(()=>process.exit(0),err=>{console.error(err);process.exit(1)})
