// Repeat the same app sequence with and without intersection reuse. The
// renderer and GPU survive the scene changes. Retain only pixel digests.
import {createCanvas,ImageData} from '@napi-rs/canvas'
import {mkdirSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {pathToFileURL} from 'node:url'
import {QuasiRayRenderer} from '../dist-sdk/index.js'
import {gpuTarget} from './gpu-target.mjs'
import {fixture} from './lighting-fixtures.mjs'
import {opticalShape,shapes} from './optical-shapes.mjs'

// Partial workgroups on both grids. The larger one crosses the optical budget.
const coverage=process.argv.includes('--coverage')
const width=coverage?1103:559,height=coverage?735:351
// A separate package can catch a traversal change shared by both paths.
const reference=process.env.QUASIRAY_REFERENCE
const controlRenderer=reference?(await import(pathToFileURL(reference).href)).QuasiRayRenderer:QuasiRayRenderer
const varied=process.argv.includes('--shapes')
const edits=62,frames=edits+(coverage||process.argv.includes('--motion')?32:0)
assert(!coverage||!varied,'Run --coverage separately from --shapes')
const cases=coverage?['two-lenses','clear-glass']:varied?shapes:['two-lenses','amber-glass','plaster','clear-glass','moving-glass']

const sheet=process.argv.includes('--sheet') && createCanvas(width*2,height*Math.ceil(cases.length/2))

// Read just the visible area for the zoom check. The renderer never maps
// the pool or needs COPY_SRC on it. This small probe is test-only.
function areaProbe(device){
  const module=device.createShaderModule({code:`
    @group(0) @binding(0) var<storage, read> header: vec2u;
    @group(0) @binding(1) var<storage, read_write> area: u32;
    @compute @workgroup_size(1) fn main() { area = header.y; }
  `})
  const pipeline=device.createComputePipeline({layout:'auto',compute:{module,entryPoint:'main'}})
  const value=device.createBuffer({size:4,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC})
  const out=device.createBuffer({size:4,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST})
  return {
    async read(buffer){
      const enc=device.createCommandEncoder()
      const pass=enc.beginComputePass()
      pass.setPipeline(pipeline)
      pass.setBindGroup(0,device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[
        {binding:0,resource:{buffer,size:8}},{binding:1,resource:{buffer:value}}
      ]}))
      pass.dispatchWorkgroups(1)
      pass.end()
      enc.copyBufferToBuffer(value,0,out,0,4)
      device.queue.submit([enc.finish()])
      await out.mapAsync(GPUMapMode.READ)
      const area=new Uint32Array(out.getMappedRange())[0]
      out.unmap()
      return area
    },
    dispose(){value.destroy();out.destroy()}
  }
}

async function replay(gpu,renderer,forceFresh) {
  const Renderer=forceFresh?controlRenderer:QuasiRayRenderer
  const hashes=[],areas=[]
  const probe=coverage&&!forceFresh?areaProbe(gpu.device):null
  let gi,previous,camera,replayed=0
  try {
    for(const name of cases){
      const f=varied?opticalShape(name):fixture(name)
      if(coverage){
        f.camera.zoom=name==='two-lenses'?1.72:2.7
        f.camera.updateProjectionMatrix()
      }
      if(!gi){
        camera=f.camera
        gi=new Renderer(renderer,f.scene,camera,{
          quality:'ultra',lighting:'dynamic',autoExposure:false,hdri:'studio',proxyBudget:4096
        })
        await gi.init()
      }else{
        camera.copy(f.camera)
        gi.setScene(f.scene)
        await gi.prepareScene()
        previous.dispose()
      }
      previous=f
      gi.settings.maxPathBounces=12
      gi.settings.hdriExposure=.27
      const engine=gi.engine
      const radius=f.source.userData.shadowRadius
      for(let frame=0;frame<frames;frame++){
        f.emitters[0]?.position.set(Math.sin(frame*.17)*1.34,1.4+.32*Math.cos(frame*.3),1.12)
        // Cross the disk width threshold with the camera and surfaces fixed.
        // A radius edit invalidates visibility but leaves glass hits intact.
        if(frame===4)f.source.userData.shadowRadius=.009
        if(frame===6)f.source.userData.shadowRadius=radius
        if(frame>8 && frame<=17){
          f.source.position.x+=.41
          f.source.lookAt(0,0,0)
        }
        if(frame===20)camera.position.x+=.00001
        if(frame===23)camera.position.x+=.163
        // This first edit is below the SDK's rigid refit threshold.
        if(frame===27)f.model.position.x+=.000003
        if(frame===30)f.model.position.x+=.31
        if(frame===34)f.model.visible=false
        if(frame===38)f.model.visible=true
        if(frame===41)gi.settings.maxPathBounces=4
        if(frame===45)gi.settings.maxPathBounces=14
        if(frame===48)f.source.intensity=0
        if(frame===52)f.source.intensity=1.4
        if(frame===56)gi.resetHistory()
        // Exercise both packed per-light response and single-source RGB.
        // Leave the sun unchanged across the channel layout switches.
        if(frame===57 || frame===60){
          for(const lamp of f.emitters)lamp.visible=frame===60
        }
        if(frame>=edits){
          // Move and rotate the object under a moving sun, emitters and
          // camera. The SDK keeps one camera across scene replacements.
          f.pose((frame-edits+1)/(frames-edits))
          if(camera!==f.camera)camera.copy(f.camera)
          if(coverage){
            camera.zoom=1+2.1*(frame-edits)/(frames-edits-1)
            camera.updateProjectionMatrix()
          }
        }
        gi.notifyLightGliding()
        // Force a fresh BVH walk regardless of the control's cache budget.
        if(forceFresh)engine.opticalValid=false
        await gpu.renderFrame(gi)
        const flags=new Uint32Array(engine.scratchTraceAb,4272,1)[0]
        const replay=(flags&8192)!==0
        const label=name+' frame '+frame
        if(replay)replayed++
        if(forceFresh || frame>=edits || name==='plaster' || [0,20,23,27,28,29,30,34,38,41,45,56].includes(frame)){
          assert(!replay,'Stale surface path on '+label)
        }else if([4,5,6,8,11,61].includes(frame)){
          assert(replay,'No path reuse on '+label)
          assert.equal(!!(flags&16384),![4,6,11].includes(frame),'Unexpected sun visibility reuse on '+label)
        }
        if(probe && (frame===2 || frame===8 || frame>=edits)){
          const area=await probe.read(engine.nativeVisibilityBuffer)
          assert(area>=0&&area<=width*height,'Bad optical count on '+label)
          if(frame===8)assert.equal(area,areas.at(-1),'Lighting changed coverage on '+label)
          areas.push(area)
        }
        const pixels=await gpu.pixels()
        hashes.push(createHash('sha256').update(pixels).digest('hex'))
        if(sheet && !forceFresh && frame===8){
          if(gpu.bgra)for(let j=0;j<pixels.length;j+=4)[pixels[j],pixels[j+2]]=[pixels[j+2],pixels[j]]
          const tile=cases.indexOf(name)
          const image=new ImageData(new Uint8ClampedArray(pixels),width,height)
          sheet.getContext('2d').putImageData(image,(tile%2)*width,Math.floor(tile/2)*height)
        }
      }
    }
    assert.deepEqual(gpu.errors,[])
    if(probe){
      assert(areas.some(a=>a>0&&a<225000),'Missing full native glass')
      assert(areas.some(a=>a>225000&&a<352566),'Missing coverage transition')
      assert(areas.some(a=>a>352566),'Missing large glass fallback')
      console.log('Visible glass ranged from',Math.min(...areas),'to',Math.max(...areas),'pixels')
    }
    return {hashes,replayed}
  }finally{
    probe?.dispose()
    gi?.dispose()
    previous?.dispose()
  }
}

async function run(){
  const gpu=await gpuTarget(width,height,{timestamps:false,minimumLimits:true})
  const renderer=gpu.newRenderer()
  try{
    const control=await replay(gpu,renderer,true)
    const test=await replay(gpu,renderer,false)
    assert(test.replayed>0)
    assert.equal(test.hashes.length,control.hashes.length)
    test.hashes.forEach((hash,i)=>assert.equal(hash,control.hashes[i],
      'Optical replay mismatch on '+cases[Math.floor(i/frames)]+' frame '+i%frames))
    if(sheet){
      mkdirSync('artifacts',{recursive:true})
      writeFileSync('artifacts/optical-'+(coverage?'coverage':varied?'shapes':'fixtures')+'.webp',sheet.toBuffer('image/webp',96))
    }
    console.log('Matched',test.hashes.length,'frames including',test.replayed,'with optical reuse',reference?'against '+reference:'against fresh rays')
  }finally{renderer.dispose();gpu.dispose()}
}
run().then(()=>process.exit(0),err=>{console.error(err);process.exit(1)})
