// Node/Dawn harness for the same WebGPU command graph as the interactive renderer.
// An offscreen texture stands in for the canvas. No mocked lighting or shaders.
import assert from 'node:assert/strict'
import {create,globals} from 'webgpu'
import {createCanvas,ImageData} from '@napi-rs/canvas'
import * as T from 'three/webgpu'

export async function gpuTarget(width,height,{timestamps=true,minimumLimits=false}={}) {
  assert(Number.isSafeInteger(width)&&width>0&&Number.isSafeInteger(height)&&height>0)
  // Pad the copy buffer only. The camera and target must match the original
  // browser viewport exactly, including widths not divisible by 64.
  Object.assign(globalThis,globals,{ImageData})
  const gpu=create([])
  Object.defineProperty(navigator,'gpu',{value:gpu})
  globalThis.self={requestAnimationFrame(){return 0},cancelAnimationFrame(){}}
  globalThis.window={location:{search:''}}
  globalThis.document={createElement:()=>createCanvas(2,2)}
  const adapter=await gpu.requestAdapter({powerPreference:'high-performance'})
  assert(adapter,'Requires a native WebGPU adapter')
  const limits=['maxStorageBuffersPerShaderStage','maxStorageTexturesPerShaderStage','maxStorageBufferBindingSize','maxBufferSize']
  const device=await adapter.requestDevice({
    requiredFeatures:timestamps&&adapter.features.has('timestamp-query')?['timestamp-query']:[],
    requiredLimits:minimumLimits?{}:Object.fromEntries(limits.map(k=>[k,adapter.limits[k]]))
  })
  const errors=[]
  device.addEventListener('uncapturederror',e=>errors.push(e.error.message))
  const format=gpu.getPreferredCanvasFormat()
  let row,pitch,target,readback
  function resize(w,h){
    assert(Number.isSafeInteger(w)&&w>0&&Number.isSafeInteger(h)&&h>0)
    width=w
    height=h
    row=w*4
    pitch=Math.ceil(row/256)*256
    target?.destroy()
    readback?.destroy()
    target=device.createTexture({size:[width,height],format,
      usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.COPY_SRC|GPUTextureUsage.TEXTURE_BINDING})
    readback=device.createBuffer({size:pitch*height,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ})
  }
  resize(width,height)
  async function pixels(){
    const cmd=device.createCommandEncoder()
    cmd.copyTextureToBuffer({texture:target},{buffer:readback,bytesPerRow:pitch},[width,height])
    device.queue.submit([cmd.finish()])
    await readback.mapAsync(GPUMapMode.READ)

    const mapped=new Uint8Array(readback.getMappedRange())
    const bytes=new Uint8Array(row*height)
    if(pitch===row)bytes.set(mapped)
    else for(let y=0;y<height;y++)bytes.set(mapped.subarray(y*pitch,y*pitch+row),y*row)
    readback.unmap()
    return bytes
  }
  // Sample the actual raster winner. A mesh's projected extent can
  // include other objects, holes or a background visible past its rim.
  async function glassMask(gi) {
    const texture=gi.engine.cachedGbufRefs[4]
    assert(texture.width===width && texture.height===height && texture.format==='rgba16float')
    const stride=Math.ceil(width*8/256)*256
    const read=device.createBuffer({size:stride*height,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ})
    try{
      const cmd=device.createCommandEncoder()
      cmd.copyTextureToBuffer({texture},{buffer:read,bytesPerRow:stride},[width,height])
      device.queue.submit([cmd.finish()])
      await read.mapAsync(GPUMapMode.READ)
      const material=new Uint16Array(read.getMappedRange())
      const mask=new Uint8Array(width*height)
      for(let y=0;y<height;y++)for(let x=0;x<width;x++){
        mask[y*width+x]=T.DataUtils.fromHalfFloat(material[y*stride/2+x*4])>.05
      }
      return mask
    }finally{read.destroy()}
  }
  function newRenderer() {
    const canvas={width,height,style:{},addEventListener(){},removeEventListener(){},setAttribute(){}}
    const context={canvas,configure(){},unconfigure(){},getCurrentTexture:()=>target}
    const renderer=new T.WebGPURenderer({device,canvas,context,antialias:false})
    renderer.setSize(width,height,false)
    return renderer
  }
  async function renderFrame(gi) {
    gi.render()
    const submitted=performance.now()
    await device.queue.onSubmittedWorkDone()
    await new Promise(resolve=>setImmediate(resolve))
    if(errors.length)throw Error(errors[0])
    return submitted
  }
  return {device,errors,resize,pixels,glassMask,newRenderer,renderFrame,bgra:format.startsWith('bgra'),
    adapter:adapter.info?.description || adapter.info?.architecture || 'WebGPU',
    dispose(){readback.destroy();target.destroy();device.destroy()}}
}
