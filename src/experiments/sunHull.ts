import type {GpuSceneBvhData} from './gpuSceneBvh'

// Child indices follow their parents in the uploaded DFS layout. Reverse
// order gives each node its height in a single pass, even in a deep tree.
// A whole height can be fitted in one dispatch with no cross-group races.
export function hullLevels(bvh:Pick<GpuSceneBvhData,'nodesBuf'|'nodeCount'|'instanceCount'|'instanceUniformData'>){
  const count=bvh.nodeCount
  if(count<=0 || count>=0x1000000 || ((count*28)>bvh.nodesBuf.byteLength/4))return []
  const roots=new Uint32Array(bvh.instanceUniformData.buffer,bvh.instanceUniformData.byteOffset,bvh.instanceUniformData.length)
  if(bvh.instanceCount<2 || bvh.instanceCount>16 || count*112!==bvh.nodesBuf.byteLength)return []
  const owners=new Uint8Array(count)
  for(let i=1;i<bvh.instanceCount;i++){
    const root=roots[40*i+35]
    if(root>=count || !root || root<=roots[40*(i-1)+35])return []
    owners[root]=i
  }
  const nodes=new Uint32Array(bvh.nodesBuf)
  let slot=0
  for(let i=0;i<count;i++){
    if(owners[i]!==0)slot=owners[i]
    owners[i]=slot
  }
  const levels:number[][]=[]
  const heights=new Uint8Array(count)
  for(let i=count-1;i>=0;i--){
    if(!owners[i])continue
    let h=0
    for(let j=0;j<4;j++){
      const child=nodes[28*i+24+j]
      if(!child || child>>>24)continue
      if(child<=i || child>=count || owners[child]!==owners[i])return []
      h=Math.max(h,heights[child]+1)
    }
    if(h>63)return []
    heights[i]=h
    ;(levels[h]??=[]).push((owners[i]<<24)|i)
  }
  return levels
}

export class SunHull {
  readonly buffer:GPUBuffer
  private plan?:GPUBuffer
  private layers:{offset:number,size:number,group?:GPUBindGroup}[]=[]
  private readonly key=new Uint32Array(648)
  private known=false
  fit=false
  constructor(device:GPUDevice,bvh:GpuSceneBvhData){
    // Static nodes are a contiguous prefix. The GPU recovers its length
    // from the two binding sizes, so checked scene uploads need no offset.
    const roots=new Uint32Array(bvh.instanceUniformData.buffer,bvh.instanceUniformData.byteOffset,bvh.instanceUniformData.length)
    const bytes=bvh.instanceCount>1?(bvh.nodeCount-roots[75])*160:0
    const levels=bytes>0 && bytes<=Math.min(device.limits.maxStorageBufferBindingSize,64*1024*1024)?hullLevels(bvh):[]
    this.buffer=device.createBuffer({label:'Directional hulls',size:levels.length?bytes:160,usage:GPUBufferUsage.STORAGE})
    if(!levels.length)return
    const stride=Math.max(device.limits.minStorageBufferOffsetAlignment,256)
    let size=0
    for(const list of levels){
      this.layers.push({offset:size,size:list.length*4})
      size+=Math.ceil(list.length*4/stride)*stride
    }
    const plan=device.createBuffer({label:'Hierarchy schedule',size,usage:GPUBufferUsage.STORAGE,mappedAtCreation:true})
    const words=new Uint32Array(plan.getMappedRange())
    levels.forEach((list,i)=>words.set(list,this.layers[i].offset/4))
    plan.unmap()
    this.plan=plan
  }
  prepare(ab:ArrayBuffer,canUse:boolean){
    this.fit=false
    const w=new Uint32Array(ab)
    const f=new Float32Array(ab)
    if(!this.plan || !canUse || !w[4] || f[31]<.5 || !(f[35]>0 && f[35]<.30))return false
    // Same cone, transforms, roots and active geometry. Camera, jitter,
    // warmup and movement of other lights don't change this hierarchy.
    const a=this.key
    let rebuild=!this.known || w[28]!==a[0] || w[29]!==a[1] || w[30]!==a[2] || w[35]!==a[3] || w[15]!==a[4]
    for(let k=0;k<640&&!rebuild;k++)if(w[k+348]!==a[8+k])rebuild=true
    if(rebuild){
      a[0]=w[28];a[1]=w[29];a[2]=w[30];a[3]=w[35];a[4]=w[15]
      a.set(w.subarray(348,988),8)
    }
    this.fit=rebuild
    // A skipped contact dispatch must never publish a new key.
    if(rebuild)this.known=false
    return true
  }
  record(device:GPUDevice,pass:GPUComputePassEncoder,pipe:GPUComputePipeline,params:GPUBuffer,nodes:GPUBuffer,geom:GPUBuffer){
    if(!this.plan || !this.fit)return
    pass.setPipeline(pipe)
    for(const layer of this.layers){
      layer.group??=device.createBindGroup({layout:pipe.getBindGroupLayout(0),entries:[
        {binding:0,resource:{buffer:params}},{binding:7,resource:{buffer:nodes}},{binding:8,resource:{buffer:geom}},
        {binding:32,resource:{buffer:this.buffer}},{binding:33,resource:{buffer:this.plan,offset:layer.offset,size:layer.size}}
      ]})
      pass.setBindGroup(0,layer.group)
      pass.dispatchWorkgroups(Math.ceil(layer.size/256))
    }
    this.known=true
    this.fit=false
  }
  dispose(){this.plan?.destroy();this.buffer.destroy()}
}
