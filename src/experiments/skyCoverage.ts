import type {Matrix4} from 'three/webgpu'
import type {GpuSceneBvhData} from './gpuSceneBvh'

// A coverage-only raster, independent of light sampling and temporal history.
// Draw the existing BLAS triangles in their current model frames. A single
// byte per sample handles sky transitions. Interior silhouettes need depth.
const slots=16
// Transform pixel *centers* by the projection that actually produced
// this frame. The jitter phase can advance/reset during frame setup and
// Three's view offset can slightly change aspect at even render sizes.
export function rawFromDisplay(display:number[],raw:number[],w:number,h:number,rw:number,rh:number){
  const sx=raw[0]/display[0],sy=raw[5]/display[5]
  return [sx*rw/w,sy*rh/h,(1-sx+sx*display[8]-raw[8])*rw/2,(1-sy-sy*display[9]+raw[9])*rh/2]
}
type EdgeHistory={sun?:GPUTexture,useSun:0|1|2,old:GPUTexture,next:GPUTexture,frame:number,reuse?:'fixed'|'motion',valid:boolean,classify:boolean}
type Sampling={centered?:boolean,highlight?:{bits:GPUBuffer,eye:ArrayLike<number>,lights:Float32Array,sphereMask:number,spheresOnly:boolean,paint:GPUTexture,lobes:GPUTexture,normals:GPUTexture,valid:boolean},guided?:boolean,edges?:EdgeHistory,display:Matrix4,raw:Matrix4,velocity:GPUTexture,normals:GPUTexture,movingLamp?:boolean}
type Scene=Pick<GpuSceneBvhData,'triCount'|'nodeCount'|'nodesBuf'|'dynamicInstances'|'coverageMasks'>
export function coverageBatches(scene:Scene) {
  const words=new Uint32Array(scene.nodesBuf)
  const ranges:{first:number,count:number,slot:number}[]=[]
  let cursor=0
  // BVH leaves are contiguous per BLAS, but their traversal order is arbitrary.
  const roots=[{slot:0,blasRoot:0},...scene.dynamicInstances]
  for(let i=0;i<roots.length;i++){
    const {slot,blasRoot}=roots[i]
    const end=roots[i+1]?.blasRoot??scene.nodeCount
    if(slot>=slots || end>scene.nodeCount || end*28>words.length)return []
    let first=scene.triCount,last=0,count=0
    for(let j=blasRoot;j<end;j++){
      for(let k=28*j+24;k<28*j+28;k++){
        const v=words[k],n=v>>>24
        if(!n)continue
        const base=v&0xffffff
        first=Math.min(first,base)
        last=Math.max(last,base+n)
        count+=n
      }
    }
    if(!count)continue
    if(first!==cursor || last-first!==count || last>scene.triCount)return []
    ranges.push({first,count,slot})
    cursor=last
  }
  return cursor===scene.triCount?ranges:[]
}

export class SkyCoverage {
  private cap?:GPUTexture
  private capView?:GPUTextureView

  private maskRaster?:GPURenderPipeline
  private maskLayout?:GPUBuffer
  private maskImage?:GPUTextureView
  private maskFilter?:GPUSampler
  private blended=false
  get hasBlendedMasks(){return !!this.maskLayout && this.blended}
  setMasks(layout:Float32Array|undefined,atlas:GPUTexture){
    this.dropCaps()
    this.maskLayout?.destroy()
    this.maskLayout=undefined
    this.maskImage=undefined
    this.geometry=undefined
    if(!layout||!this.capActive||!this.ranges.length)return
    const gpu=this.gpu
    if(!this.maskRaster){
      const module=gpu.createShaderModule({label:'Masked sample coverage',code:"struct Triangle { origin:vec4f, u:vec4f, v:vec4f }\n@group(0) @binding(0) var<storage,read> triangles:array<Triangle>;\nstruct CoverageFrame {\n  transforms:array<mat4x4f,16>,\n  rawFromDisplay:vec4f,\n  relight:vec4f,\n  inverseVP:mat4x4f,\n  eye:vec4f,emitters:array<vec4f,16>,capTransforms:array<mat3x3f,16>,\n}\n@group(0) @binding(1) var<uniform> coverage:CoverageFrame;\n\n@vertex fn project(@builtin(vertex_index) i:u32, @builtin(instance_index) slot:u32) -> @builtin(position) vec4f {\n  let tri=triangles[i/3u];\n  let local=tri.origin.xyz + select(vec3f(0),tri.u.xyz,i%3u==1u) + select(vec3f(0),tri.v.xyz,i%3u==2u);\n  return coverage.transforms[slot]*vec4f(local,1);\n}\n\nstruct TriShade {\n  normalRgh:     vec4<f32>, // xyz = geometric face normal, w = roughness\n  albedoMet:     vec4<f32>, // xyz = albedo (or attenuationColor if transmissive), w = metalness\n  emissiveTrans: vec4<f32>, // xyz = emissive, w = transmission (>0.05 glass, <-0.05 SSS)\n  uv01:          vec4<f32>, // xy = uv0, zw = uv1\n  uv2Meta:       vec4<f32>, // xy = uv2, z = atlasIdx (-1 if none, 0..63), w = signed tangent code (positive if albedo flipY)\n  vNormPack:     vec4<f32>, // xyz = octahedral-packed smooth vertex normals (n0, n1, n2), w = signed object/material IDs (positive for smooth)\n}\nfn decodeOctNormal(packedF: f32) -> vec3<f32> {\n  let u = bitcast<u32>(packedF);\n  let ix = f32(u & 0xffffu) * (2.0 / 65535.0) - 1.0;\n  let iy = f32((u >> 16u) & 0xffffu) * (2.0 / 65535.0) - 1.0;\n  var n = vec3<f32>(ix, iy, 1.0 - abs(ix) - abs(iy));\n  if (n.z < 0.0) {\n    let ox = (1.0 - abs(n.y)) * select(-1.0, 1.0, n.x >= 0.0);\n    let oy = (1.0 - abs(n.x)) * select(-1.0, 1.0, n.y >= 0.0);\n    n.x = ox;\n    n.y = oy;\n  }\n  return normalize(n);\n}\n\nstruct MaskInfo {\n  rects:array<vec4f,64>,\n  // x is alpha cutoff, negative for blended coverage and zero for opaque.\n  // y is opacity. z and w select repeat, clamp or mirrored repeat.\n  materials:array<vec4f,256>,\n}\n@group(0) @binding(2) var<uniform> maskData:MaskInfo;\n@group(0) @binding(3) var maskImage:texture_2d<f32>;\n@group(0) @binding(4) var maskFilter:sampler;\n\nfn maskUv(v:f32,wrap:f32)->f32{\n  if(wrap<.5){return fract(v);}\n  if(wrap<1.5){return clamp(v,0.,1.);}\n  return 1.-abs(2.*fract(.5*v)-1.);\n}\n\n// Extra multisampled surface normals, for comparison against the differential fit.\n// Decode the BLAS normal at each vertex. Interpolation happens at the\n// actual four MSAA positions in the same pass that rasterizes depth.\nstruct CapVertex {\n @builtin(position) position:vec4f,\n @location(0) @interpolate(perspective,sample) normal:vec3f,\n @location(1) @interpolate(flat) roughness:f32,\n @location(2) @interpolate(perspective,sample) uv:vec2f,\n @location(3) @interpolate(flat) material:u32,\n @location(4) @interpolate(flat) tile:i32,\n}\n@group(0) @binding(16) var<storage,read> capAttributes:array<TriShade>;\n@group(0) @binding(15) var capNormalMap:texture_multisampled_2d<f32>;\n\n@vertex fn projectCap(@builtin(vertex_index) i:u32,@builtin(instance_index) slot:u32)->CapVertex{\n let tri=triangles[i/3u];\n let pos=tri.origin.xyz+select(vec3f(0.),tri.u.xyz,i%3u==1u)+select(vec3f(0.),tri.v.xyz,i%3u==2u);\n let shade=capAttributes[i/3u];\n var vertex=shade.normalRgh.xyz;\n if(shade.vNormPack.w>.5){vertex=decodeOctNormal(shade.vNormPack[i%3u]);}\n if(slot!=0u){vertex=coverage.capTransforms[slot]*vertex;}\n let corner=i%3u;\n var uv=select(select(shade.uv01.xy,shade.uv01.zw,corner==1u),shade.uv2Meta.xy,corner==2u);\n if(shade.uv2Meta.w>0.){uv.y=1.-uv.y;}\n return CapVertex(coverage.transforms[slot]*vec4f(pos,1.),vertex,shade.normalRgh.a,\n     uv,u32(abs(shade.vNormPack.w))&255u,i32(shade.uv2Meta.z));\n}\n@fragment fn storeCap(inputData:CapVertex,@builtin(sample_index) sampleId:u32)->@location(0) vec4f{\n let policy=maskData.materials[inputData.material];\n if(policy.x!=0.){\n   var a=policy.y;\n   if(inputData.tile>=0){\n     let rect=maskData.rects[u32(inputData.tile)];\n     let uv=vec2f(maskUv(inputData.uv.x,policy.z),maskUv(inputData.uv.y,policy.w));\n     a*=textureSampleLevel(maskImage,maskFilter,rect.xy+uv*rect.zw,0.).a;\n   }\n   // Blend has no binary boundary. Estimate fractional sample visibility\n   // for the depth guide only. Leave color and opacity to the main raster.\n   if(policy.x<0.){\n     let threshold=(f32(sampleId)+.5)*.25;\n     if(a<threshold){discard;}\n   }else if(a<policy.x){discard;}\n }\n\n let n=inputData.normal;\n var oct=n.xy/max(1.e-8,dot(abs(n),vec3f(1.)));\n if(n.z<0.){oct=(1.-abs(oct.yx))*select(vec2f(-1.),vec2f(1.),oct>=vec2f(0.));}\n let packed=vec2u(clamp(round((oct*.5+.5)*4095.),vec2f(0.),vec2f(4095.)));\n let bytes=vec3u(packed.x&255u,packed.y&255u,(packed.x>>8u)|((packed.y>>8u)<<4u));\n return vec4f(vec3f(bytes)/255.,max(1./255.,inputData.roughness));\n}\n"})
      this.maskRaster=gpu.createRenderPipeline({
        label:'Masked sample coverage',layout:'auto',vertex:{module,entryPoint:'projectCap'},
        fragment:{module,entryPoint:'storeCap',targets:[{format:'rgba8unorm'}]},
        depthStencil:{format:'depth24plus',depthWriteEnabled:true,depthCompare:'less'},
        primitive:{topology:'triangle-list',cullMode:'none'},multisample:{count:4}})
      this.maskFilter=gpu.createSampler({minFilter:'linear',magFilter:'linear'})
    }
    this.maskLayout=gpu.createBuffer({label:'Mask table',size:layout.byteLength,
        usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST})
    gpu.queue.writeBuffer(this.maskLayout,0,layout.buffer as ArrayBuffer)
    // Material policies follow the 64 atlas rectangles. A negative cutoff
    // denotes fractional opacity, where the depth samples alone are insufficient.
    this.blended=layout.some((v,i)=>i>=256 && i%4===0 && v<0)
    this.maskImage=atlas.createView()
  }
  private raster!:GPURenderPipeline
  private resolve!:GPUComputePipeline
  private details?:GPUComputePipeline
  private detailsMap=new WeakMap<GPUBindGroup,GPUBindGroup>()
  private readonly gpu:GPUDevice
  private readonly scale:1|2
  private readonly depth:boolean
  private readonly matrices=new Float32Array(slots*16+92+slots*12+4)
  private readonly uniform:GPUBuffer
  private ranges:ReturnType<typeof coverageBatches>=[]
  get hasDepthLayers(){return this.depth && this.ranges.length>0}
  private lastEdgeFrame=-2
  private geometry?:GPUBindGroup
  private multi?:GPUTexture
  private mask?:GPUTexture
  private msView?:GPUTextureView
  private view?:GPUTextureView
  private cache=new WeakMap<GPUTexture, {raw:GPUTexture,src:GPUTexture,out:GPUTexture,surfaces:GPUTexture,velocity?:GPUTexture,
    normals?:GPUTexture,old?:GPUTexture,next?:GPUTexture,sun?:GPUTexture,lobes?:GPUTexture,shading?:GPUTexture,paint?:GPUTexture,bg:GPUBindGroup}>()
  readonly ready:Promise<void>
  constructor(device:GPUDevice,source:string,smooth=false,scale:1|2=1,depth=false,private capActive=false) {
    this.scale=scale
    this.depth=depth
    this.gpu=device
    this.uniform=device.createBuffer({size:this.matrices.byteLength,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST})
    const module=device.createShaderModule({label:'Opaque coverage',
      code:'const integrate = '+smooth+';\nconst dense = '+(scale===2)+';\n'+source})
    this.ready=Promise.all([
      device.createRenderPipelineAsync({label:'Coverage only',layout:'auto',
        vertex:{module,entryPoint:capActive?'projectCap':'project'},
        ...(capActive?{fragment:{module,entryPoint:'storeCap',targets:[{format:'rgba8unorm' as const}]}}:{}),
        ...(depth
          ?{depthStencil:{format:'depth24plus' as const,depthWriteEnabled:true,depthCompare:'less' as const}}
          :{fragment:{module,entryPoint:'opaque',targets:[{format:'r8unorm' as const}]}}),
        primitive:{topology:'triangle-list',cullMode:'none'},multisample:{count:4}}),
      device.createComputePipelineAsync({label:'Coverage resolve',layout:'auto',compute:{module,entryPoint:'resolve'}})
      ,...(capActive?[device.createComputePipelineAsync({label:'Relief shading',layout:'auto',compute:{module,entryPoint:'reliefResolve'}})]:[])
    ]).then(([r,c,d])=>{this.raster=r;this.resolve=c;this.details=d})
  }
  private fullCaps:{buffer:GPUBuffer,bg:GPUBindGroup,count:number,slot:number}[]=[]
  private dropCaps(){
    for(const c of this.fullCaps)c.buffer.destroy()
    this.fullCaps.length=0
  }
  setScene(bvh:Scene,opaque=true){
    this.lastEdgeFrame=-2
    this.ranges=opaque?coverageBatches(bvh):[]
    this.geometry=undefined
    this.cache=new WeakMap()
  }
  private resize(width:number,height:number){
    if(this.multi?.width===width&&this.multi.height===height)return
    this.multi?.destroy()
    this.mask?.destroy()
    const size={width,height}
    this.lastEdgeFrame=-2
    this.multi=this.gpu.createTexture({label:'Coverage samples',size,sampleCount:4,
      usage:GPUTextureUsage.RENDER_ATTACHMENT|(this.depth?GPUTextureUsage.TEXTURE_BINDING:0),
      format:this.depth?'depth24plus':'r8unorm'})
    this.msView=this.multi.createView()
    if(this.capActive){
      this.cap?.destroy()
      this.cap=this.gpu.createTexture({label:'Sample normals',size,sampleCount:4,format:'rgba8unorm',
        usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.TEXTURE_BINDING})
      this.capView=this.cap.createView()
    }
    if(this.depth)this.view=this.msView
    else{
      this.mask=this.gpu.createTexture({label:'Opaque fraction',size,
        usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.TEXTURE_BINDING,format:'r8unorm'})
      this.view=this.mask.createView()
    }
    this.cache=new WeakMap()
  }
  encode(enc:GPUCommandEncoder,geom:GPUBuffer,scene:Scene,vp:Matrix4,raw:GPUTexture,src:GPUTexture,
         world:GPUTexture,surfaces:GPUTexture,out:GPUTexture,stamps:(name:string)=>GPUComputePassTimestampWrites|undefined,
         sampling?:Sampling,attributes?:GPUBuffer){
    if(!this.ranges.length || out.width!==src.width || out.height!==src.height)return src
    if(!sampling && (src.width!==raw.width || src.height!==raw.height))return src
    if(this.scale*Math.max(src.width,src.height)>this.gpu.limits.maxTextureDimension2D)return src
    this.resize(src.width*this.scale,src.height*this.scale)
    if(!this.geometry){
      const entries:GPUBindGroupEntry[]=[{binding:0,resource:{buffer:geom}},{binding:1,resource:{buffer:this.uniform}}]
      if(this.capActive)entries.push({binding:16,resource:{buffer:attributes!}})

      if(this.maskLayout)entries.push({binding:2,resource:{buffer:this.maskLayout}},
        {binding:3,resource:this.maskImage!},{binding:4,resource:this.maskFilter!})
      const raster=this.maskLayout?this.maskRaster!:this.raster
      this.geometry=this.gpu.createBindGroup({layout:raster.getBindGroupLayout(0),entries})
      if(this.maskLayout && scene.coverageMasks?.length){
        const align=this.gpu.limits.minStorageBufferOffsetAlignment
        for(const {g,s,count,slot} of scene.coverageMasks){
          if(slot>=slots)continue
          const offset=Math.ceil(g.byteLength/align)*align
          const buffer=this.gpu.createBuffer({label:'Full cutout',usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST,size:offset+s.byteLength})
          this.gpu.queue.writeBuffer(buffer,0,g.buffer as ArrayBuffer)
          this.gpu.queue.writeBuffer(buffer,offset,s.buffer as ArrayBuffer)
          const bg=this.gpu.createBindGroup({layout:raster.getBindGroupLayout(0),
            entries:entries.map(item=>item.binding===0?{binding:0,resource:{buffer,size:g.byteLength}}:
              item.binding===16?{binding:16,resource:{buffer,offset}}:item)})
          this.fullCaps.push({buffer,bg,count,slot})
        }
      }
    }
    this.matrices.set(vp.elements)
    if(sampling)this.matrices.set(rawFromDisplay(sampling.display.elements,sampling.raw.elements,
      src.width,src.height,raw.width,raw.height),slots*16)
    this.matrices[slots*16+4]=sampling?.movingLamp?1:0
    const e=sampling?.edges
    // History mode 0 discards, 1 follows lamp changes, 2 holds a fixed pose, 3 checks motion per pixel.
    this.matrices[slots*16+5]=e && this.lastEdgeFrame===e.frame-1 ? (e.reuse==='motion'?3:e.reuse==='fixed'?2:e.valid?1:0) : 0
    // 0 off, 1 classify, 2 moving casters, 3 moving sun.
    this.matrices[slots*16+6]=e?.classify?1+e.useSun:0
    this.matrices[slots*16+7]=sampling?.guided?(sampling?.centered?2:1):0
    this.lastEdgeFrame=e && e.old.width===src.width && e.old.height===src.height?e.frame:-2
    const local=vp.clone();this.matrices.set(local.copy(vp).invert().elements,slots*16+8)
    for(const entry of scene.dynamicInstances){
      this.matrices.set(local.multiplyMatrices(vp,entry.curModelMatrix).elements,entry.slot*16)
      if(this.capActive){
        const a=local.copy(entry.curModelMatrix).invert().transpose().elements
        for(let i=0;i<12;i++)this.matrices[slots*16+92+entry.slot*12+i]=a[i]
      }
    }
    const highlight=sampling?.highlight
    this.matrices[this.matrices.length-4]=highlight?.sphereMask??0
    this.matrices[this.matrices.length-3]=highlight?.spheresOnly?1:0
    if(highlight){
      this.matrices.set(highlight.eye,slots*16+24)
      this.matrices[slots*16+27]=highlight.valid?1:0
      this.matrices.set(highlight.lights,slots*16+28)
    }
    this.gpu.queue.writeBuffer(this.uniform,0,this.matrices)
    const pass=enc.beginRenderPass({label:'Opaque sample coverage',timestampWrites:stamps('6e. Opaque coverage'),
      colorAttachments:this.capActive?[{view:this.capView!,loadOp:'clear',storeOp:'store',clearValue:[0,0,0,0]}]:this.depth?[]:[{view:this.msView!,resolveTarget:this.view!,loadOp:'clear',storeOp:'discard',clearValue:[0,0,0,0]}],
      depthStencilAttachment:this.depth?{view:this.msView!,depthLoadOp:'clear',depthStoreOp:'store',depthClearValue:1}:undefined})
    pass.setPipeline(this.maskLayout?this.maskRaster!:this.raster)
    pass.setBindGroup(0,this.geometry)
    for(const {first,count,slot} of this.ranges){
      if(slot && !scene.dynamicInstances[slot-1]?.root.visible)continue;
      pass.draw(count*3,1,first*3,slot)
    }
    for(const {bg,count,slot} of this.fullCaps){
      if(slot && !scene.dynamicInstances[slot-1]?.root.visible)continue
      pass.setBindGroup(0,bg)
      pass.draw(count*3,1,0,slot)
    }
    pass.end()
    let entry=this.cache.get(world)
    if(!entry||entry.src!==src||entry.raw!==raw||entry.out!==out||entry.surfaces!==surfaces||
      entry.velocity!==sampling?.velocity||entry.normals!==sampling?.normals || entry.old!==e?.old || entry.next!==e?.next||entry.sun!==e?.sun||entry.lobes!==highlight?.lobes||entry.paint!==highlight?.paint||entry.shading!==highlight?.normals){
      const views=[this.view!,world.createView(),raw.createView(),src.createView(),out.createView()]
      if(this.depth)views.push(surfaces.createView())
      if(sampling)views.push(sampling.velocity.createView(),sampling.normals.createView())
      if(e)views.push(e.old.createView(),e.next.createView())
      if(e?.sun)views.push(e.sun.createView())
      if(highlight)views.push(highlight.lobes.createView(),highlight.normals.createView())
      if(this.capActive)views.push(this.capView!)
      const bg=this.gpu.createBindGroup({layout:this.resolve.getBindGroupLayout(0),
        entries:[...(this.depth?[{binding:1,resource:{buffer:this.uniform}}]:[]),
          ...views.map((resource,i)=>({binding:i+2,resource})),...(this.capActive?[{binding:17,resource:highlight!.paint.createView()},{binding:18,resource:{buffer:highlight!.bits}}]:[])]})
      if(this.capActive){
        this.detailsMap.set(bg,this.gpu.createBindGroup({layout:this.details!.getBindGroupLayout(0),
          entries:[{binding:1,resource:{buffer:this.uniform}},
            ...[2,3,4,6,7,13,14,15].map(binding=>({binding,resource:views[binding-2]})),
            {binding:17,resource:highlight!.paint.createView()},{binding:19,resource:views[9]}]}))
      }
      this.cache.set(world,entry={raw,src,out,surfaces,velocity:sampling?.velocity,normals:sampling?.normals,old:e?.old,next:e?.next,sun:e?.sun,lobes:highlight?.lobes,shading:highlight?.normals,paint:highlight?.paint,bg})
    }
    const post=enc.beginComputePass({label:'Coverage resolve',timestampWrites:stamps('6f. Coverage resolve')})
    post.setPipeline(this.resolve)
    post.setBindGroup(0,entry.bg)
    post.dispatchWorkgroups(Math.ceil(src.width/8),Math.ceil(src.height/8))
    if(this.capActive&&highlight?.valid&&sampling?.centered){
      post.end()
      const small=enc.beginComputePass({label:"Relief",timestampWrites:stamps("6g. Fine relief")})
      small.setPipeline(this.details!)
      small.setBindGroup(0,this.detailsMap.get(entry.bg)!)
      small.dispatchWorkgroups(Math.ceil(src.width/8),Math.ceil(src.height/8))
      small.end()
    }else post.end()
    return out
  }
  dispose(){
    this.multi?.destroy()
    this.mask?.destroy()
    this.dropCaps()
    this.maskLayout?.destroy();this.cap?.destroy();this.uniform.destroy()
  }
}
