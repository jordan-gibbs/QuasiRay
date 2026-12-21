// Repeat the same app sequence with and without intersection reuse. The
// renderer and GPU survive the scene changes. Retain only pixel digests.
import {createCanvas,ImageData} from '@napi-rs/canvas'
import {mkdirSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {pathToFileURL} from 'node:url'
import {QuasiRayRenderer,setLightSphere} from '../dist-sdk/index.js'
import {BoxGeometry,Mesh,MeshStandardMaterial} from 'three/webgpu'
import {gpuTarget} from './gpu-target.mjs'
import {fixture} from './lighting-fixtures.mjs'
import {opticalShape,shapes} from './optical-shapes.mjs'
import {SHADOW_BOUND_FLOATS} from '../src/experiments/shadowBounds.ts'
import {VISIT_BYTES} from '../src/experiments/instancePackets.ts'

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

// Test-only readback. A correct displayed image can hide a dark fallback
// until the next zoom. Check every shared trace sample against the native
// result before either filtered image can mask a bad handoff.
function areaProbe(device){
  const module=device.createShaderModule({code:`
    struct Stats {
      visible:u32,
      covered:atomic<u32>,
      different:atomic<u32>,
    }
    struct Grid { dims:vec4u, counts:vec4u }
    @group(0) @binding(0) var<storage, read> header:vec2u;
    @group(0) @binding(1) var<storage, read_write> stats:Stats;
    @group(0) @binding(2) var nativeImage:texture_2d<f32>;
    @group(0) @binding(3) var specular:texture_2d<f32>;
    @group(0) @binding(4) var<uniform> grid:Grid;
    @compute @workgroup_size(8,8)
    fn main(@builtin(global_invocation_id) id:vec3u){
      if(all(id.xy==vec2u(0u))){stats.visible=header.y;}
      if(header.y>225000u || any(id.xy>=grid.dims.xy)){return;}
      let block=vec2u(grid.counts.w);
      let p=id.xy*block;
      let fine=textureLoad(nativeImage,p,0);
      if(fine.w>=0.){return;}
      let size=min(block,grid.dims.zw-p);
      atomicAdd(&stats.covered,size.x*size.y);
      let low=textureLoad(specular,id.xy,0);
      if(any(low!=vec4f(fine.rgb,0.))){atomicAdd(&stats.different,1u);}
    }
  `})
  const pipeline=device.createComputePipeline({layout:'auto',compute:{module,entryPoint:'main'}})
  const value=device.createBuffer({size:12,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST})
  const out=device.createBuffer({size:12,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST})
  return {
    async read(engine,label){
      const enc=device.createCommandEncoder()
      enc.clearBuffer(value)
      const pass=enc.beginComputePass()
      pass.setPipeline(pipeline)
      pass.setBindGroup(0,device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[
        {binding:0,resource:{buffer:engine.nativeVisibilityBuffer,size:8}},
        {binding:1,resource:{buffer:value}},
        {binding:2,resource:engine.renderSssOutTex.createView()},
        {binding:3,resource:engine.rawSpecGlassTex.createView()},
        {binding:4,resource:{buffer:engine.traceUniformBuf,size:32}},
      ]}))
      pass.dispatchWorkgroups(Math.ceil(engine.traceW/8),Math.ceil(engine.traceH/8))
      pass.end()
      enc.copyBufferToBuffer(value,0,out,0,12)
      device.queue.submit([enc.finish()])
      await out.mapAsync(GPUMapMode.READ)
      const [area,covered,different]=new Uint32Array(out.getMappedRange())
      out.unmap()
      if(area<=225000){
        assert.equal(covered,area,'Missing shared glass coverage on '+label)
        assert.equal(different,0,'Mismatched native and coarse glass on '+label)
      }
      return area
    },
    dispose(){value.destroy();out.destroy()}
  }
}

// A candidate hit reads transmission from TriGeom.e2.w before it
// fetches TriShade. Verify the duplicated field after BLAS packing.
function checkTransmission(bvh,name){
  const {triCount,triGeomData,triShadeData}=bvh
  for(let i=0;i<triCount;i++){
    assert.equal(triGeomData[i*12+11],triShadeData[i*24+11],
      'Transmission mismatch in '+name+' triangle '+i)
  }
}

// Read back the CPU uniform at the same offset as the glass shader. Check
// the current transform independently, including hide, wake and setScene.
const boundOffset=4288+VISIT_BYTES+16
function checkSpheres(engine,label){
  const bvh=engine.bvhData
  const data=new Float32Array(engine.scratchTraceAb,boundOffset+16*SHADOW_BOUND_FLOATS*4,64)
  let offset=0
  function sphere(center,minRadius){
    for(const [i,x] of center.toArray().entries())assert.equal(data[offset+i],Math.fround(x),label)
    assert(data[offset+3]>=Math.fround(minRadius)*(1-1.e-6),label)
    offset+=4
  }
  if(bvh.staticHasTransmissive)sphere(bvh.staticTransCenter,bvh.staticTransRadius)
  for(const entry of bvh.dynamicInstances){
    if(!entry.hasTransmissive || bvh.instanceUniformData[40*entry.slot+39]<.5)continue
    sphere(entry.transLocalCenter.clone().applyMatrix4(entry.curModelMatrix),
      entry.transLocalRadius*entry.curModelMatrix.getMaxScaleOnAxis())
  }
  assert(!data.subarray(offset).some(x=>x!==0),'Stale glass volume on '+label)
}

// Camera-facing silhouette, transmitted rays, and objects disappearing
// while another one continues to move. The first box starts over the lens
// to exercise pixels that had no stored path when the pool was allocated.
function occluders(scene){
  function box(x,z,color){
    const mesh=new Mesh(new BoxGeometry(.31,1.85,.22),new MeshStandardMaterial({color}))
    mesh.userData.dynamicGI=true
    mesh.position.set(x,.95,z)
    scene.add(mesh)
    return mesh
  }
  const near=box(coverage?1.9:.4,1.1,0xd01d38),far=box(-1.48,-1.24,0x15b87c)
  // Start above the native budget, then occlude enough glass to switch
  // grids while old tiles are still present and the camera is fixed.
  if(coverage)near.scale.x=2.8
  return frame=>{
    if(frame>=7 && frame<=17){
      near.position.x=.4+Math.sin((frame-6)*.55)*1.24
      near.visible=frame!==10 && frame!==11
      if(frame<=12)far.position.x+=.33
      if(frame===14)far.visible=false
      if(frame===16)far.visible=true
      return true
    }
    if(frame>=46 && frame<=54){
      far.rotation.y+=.21
      far.position.x-=.21
      return true
    }
    return false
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
      const move=name==='clear-glass'?occluders(f.scene):null
      let editedSlots=0,switchedToNative=false
      // Exercise all eight slots, including the shared final channel, across
      // hide, wake, source removal and the transition back to one light.
      if(name==='moving-glass'){
        while(f.emitters.length<7){
          const lamp=f.emitters[0].clone()
          f.scene.add(lamp)
          f.emitters.push(lamp)
        }
        f.pose(0)
      }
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
      // A previous package may have a different trace uniform layout.
      if(!forceFresh || !reference){
        const actual=new Float32Array(engine.scratchTraceAb,boundOffset,16*SHADOW_BOUND_FLOATS)
        if(forceFresh){
          // Compare against full triangle traversal in both shadow shaders.
          actual.fill(0)
        }else{
          checkTransmission(engine.bvhData,name)
          const expected=new Float32Array(actual.length)
          for(const {slot,shadowBound} of engine.bvhData.dynamicInstances){
            if(shadowBound)expected.set(shadowBound,slot*SHADOW_BOUND_FLOATS)
          }
          assert.deepEqual(actual,expected,'Stale shadow bounds in '+name)
          if(name==='clear-glass')assert(actual[SHADOW_BOUND_FLOATS+7]<0,'Missing glass shell')
          if(name==='plaster')assert(actual[SHADOW_BOUND_FLOATS+7]>0,'Missing opaque shell')
          if(['knot','glass-first','backing-first'].includes(name))assert(!actual.some(Boolean),'Unexpected shell in '+name)
        }
      }
      const radius=f.source.userData.shadowRadius
      const lamp=f.emitters[0],power=lamp?.intensity,localRadius=lamp?.userData.shadowRadius
      for(let frame=0;frame<frames;frame++){
        const partial=move?.(frame)
        lamp?.position.set(Math.sin(frame*.17)*1.34,1.4+.32*Math.cos(frame*.3),1.12)
        // Keep glass paths fixed while changing finite visibility and power.
        if(lamp){
          if(frame===12)setLightSphere(lamp,0)
          if(frame===13)setLightSphere(lamp,.19)
          if(frame===14)lamp.userData.visibleSphere=false
          if(frame===15)lamp.intensity=power*.002
          if(frame===16)setLightSphere(lamp,localRadius)
          if(frame===18)lamp.intensity=power
        }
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
        // Force fresh optical paths and a new caustic field on the control.
        if(forceFresh){
          engine.opticalValid=false
          if(engine.submittedCaustics)engine.submittedCaustics[0]=0
        }
        await gpu.renderFrame(gi)
        const flags=new Uint32Array(engine.scratchTraceAb,4272,1)[0]
        const replay=(flags&8192)!==0
        const label=name+' frame '+frame
        if(!forceFresh)checkSpheres(engine,label)
        if(name==='moving-glass' && frame===2)assert.equal(new Uint32Array(engine.scratchTraceAb,16,1)[0],8,label)
        if(replay)replayed++
        if(forceFresh || frame>=edits || name==='plaster' || [0,20,23,27,28,29,30,34,38,41,45,56].includes(frame)){
          assert(!replay,'Stale surface path on '+label)
        }else if(partial){
          const mask=new Uint32Array(engine.scratchTraceAb,4284,1)[0]>>>16
          assert(replay && mask!==0,'No partial replay on '+label)
          // The second box stops moving before the first one. Any path
          // that touched either one must still be validated against both.
          if(frame===7){
            assert((mask&(mask-1))!==0,'Expected two moving roots on '+label)
            editedSlots=mask
          }
          if(frame<=17)assert.equal(mask,editedSlots,'Lost a changed root on '+label)
          else assert.equal(mask&(mask-1),0,'Stale edit mask after recapture on '+label)
          assert(!(flags&16384),'Sun reused across opaque motion on '+label)
        }else if(move && (frame===18 || frame===55)){
          assert.equal((flags>>12)&3,1,'Missing recapture after opaque motion on '+label)
        }else if([4,5,6,8,11,18,61].includes(frame)){
          assert(replay,'No path reuse on '+label)
          assert.equal(!!(flags&16384),![4,6,11].includes(frame),'Unexpected sun visibility reuse on '+label)
        }
        if(probe && (frame===2 || frame===6 || partial || frame>=edits)){
          const area=await probe.read(engine,label)
          assert(area>=0&&area<=width*height,'Bad optical count on '+label)
          if(frame===6)assert.equal(area,areas.at(-1),'Lighting changed coverage on '+label)
          if(move && frame===6)assert(area>352566,'Expected initial coarse glass on '+label)
          if(partial && area>0 && area<225000)switchedToNative=true
          if(move && frame===17)assert(switchedToNative,'Missing partial reveal on '+label)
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
