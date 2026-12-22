// Test the SDK as an app would use it, including changes on a live renderer.
import assert from 'node:assert/strict'
import { Color, DataUtils, PointLight } from 'three/webgpu'
import { QuasiRayRenderer, setLightSphere } from '../dist-sdk/index.js'
import { gpuTarget } from './gpu-target.mjs'
import { fixture } from './lighting-fixtures.mjs'

const modes = ['dlaa','tsr-fine','tsr-quality','tsr-balanced','tsr-perf','legacy-taa','off']
const sizes = [[641,359],[273,487],[319,181],[192,192],[517,225],[257,365],[640,360]]
const curves = ['preview','aces','agx','agx-neutral']
// A fixed UV margin used to throw away the outer column of history
// above 500 samples per axis. Check all four edges at actual texel centers.
// The camera sees only the flat wall, including at the edges.
async function checkBorderHistory(gpu,gi,renderer,camera,draw) {
  const device=gpu.device
  gi.setQuality('ultra')
  gi.setDof(0)
  gi.settings.upscaleMode='dlaa'
  camera.position.set(0,3.2,2)
  camera.lookAt(0,3.2,-2)
  const data=device.createBuffer({size:24,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST})
  try {
    for(const [w,h] of [[1537,192],[192,1537]]){
      gpu.resize(w,h)
      renderer.setSize(w,h,false)
      camera.aspect=w/h
      camera.fov=20/Math.max(1,camera.aspect)
      camera.updateProjectionMatrix()
      gi.setSize(w,h)
      await gi.prepareScene()
      gi.resetHistory()
      await draw(8)
      const {traceW,traceH}=gi.getStats().resolution
      assert(Math.max(traceW,traceH)>500)
      const engine=gi.engine
      const texture=engine.momentsPair[engine.tempPing]
      assert.equal(texture.format,'rgba16float')
      const cmd=device.createCommandEncoder()
      const midX=traceW>>1,midY=traceH>>1
      const probes=w>h?[[0,midY],[midX,midY],[traceW-1,midY]]:[[midX,0],[midX,midY],[midX,traceH-1]]
      for(const [i,[x,y]] of probes.entries()){
        cmd.copyTextureToBuffer({texture,origin:[x,y,0]},{buffer:data,offset:i*8},[1,1,1])
      }
      device.queue.submit([cmd.finish()])
      await data.mapAsync(GPUMapMode.READ)
      const words=new Uint16Array(data.getMappedRange())
      const ages=probes.map((_,i)=>DataUtils.fromHalfFloat(words[4*i+2]))
      data.unmap()
      assert(ages.every(age=>Number.isFinite(age)&&age>1),
        'Lost surface history on '+traceW+' × '+traceH+' grid. Edge, center, edge ages were '+ages.join(', '))
    }
  } finally {data.destroy()}
}

// Verify compilation at the boundary between scene preparation and rendering.
// A normal draw can synchronously create a missing pipeline and hide a stall.
function checkPreparedMaterials(gi, allMaterials) {
  const engine = gi.engine
  for (const name of ['glass','windowPipeline','finiteGuide','finiteProject','finiteSample','finiteGather','finiteReceiver',
    'causticTracePipeline','causticResolvePipeline']) {
    assert(engine[name].current, name+' missing for clear glass')
  }
  for (const name of ['contactPipeline','larchGuide','fitPipeline','mirrorPipeline','metalPipeline']) {
    assert.equal(!!engine[name].current, allMaterials, name+' preparation mismatch')
    assert(!engine[name].pending, name+' still compiling')
  }
}

async function exercise(gpu, lighting, delayed=false) {
  const {scene,camera,model,source,dispose} = fixture('clear-glass')
  const background = scene.background = new Color(0x242526)
  const renderer = gpu.newRenderer()
  const gi = new QuasiRayRenderer(renderer,scene,camera,{
    quality:'auto',lighting,hdri:'studio',autoExposure:true,proxyBudget:3072,
  })
  let count = 0
  async function draw(n) {
    for(let j=0;j<n;j++) {
      await gpu.renderFrame(gi)
      count++
    }
  }
  try {
    // Warmup must compile the same light-free G-buffer variant as a
    // real frame. The application's layer selection must survive both.
    source.layers.enable(6)
    const masks=[]
    const layer=source.layers.mask
    const render=renderer.render
    if(lighting==='dynamic'){
      renderer.render=function(object,...args){
        if(object===scene && this.getMRT())masks.push(source.layers.mask)
        return render.call(this,object,...args)
      }
    }
    try {
      // Load glass into an initially empty scene. The shared pipelines
      // can compile while both material variants wait for the model.
      const children=[...scene.children]
      scene.remove(...children)
      let calls=0, uploadedAtReady
      async function loadScene(target){
        calls++
        assert.equal(target,scene)
        if(lighting==='dynamic'){
          const engine=gi.engine
          for(const pipeline of [...engine.traceOpaque,...engine.traceFull,engine.glass]){
            assert(!pipeline.current&&!pipeline.pending,'Speculated before the shared work began')
          }
          uploadedAtReady=engine.ready.then(()=>!!engine.bvhData)
          // Hold back the model until the compiler is idle. No wall-clock
          // delay or assumption about the driver's shader cache is needed.
          if(delayed)await engine.ready
        }
        await new Promise(resolve=>setImmediate(resolve))
        assert.equal(gi.getStats().triangles,0)
        assert.equal(masks.length,0,'Material warmup saw the incomplete scene')
        target.add(...children)
      }
      await Promise.all([gi.init({loadScene}),gi.init({loadScene}),gi.init()])
      assert.equal(calls,1)
      if(lighting==='dynamic'){
        assert(gi.engine.traceFull.every(p=>p.current),'Glass trace stages missing after loading')
        const speculative=!(await uploadedAtReady)
        if(delayed)assert(speculative,'Expected to exercise the slow asset path')
        assert(gi.engine.traceOpaque.every(p=>!!p.current===speculative&&!p.pending),
          'Opaque traces should start only when shared work finishes before upload')
      }
      assert(gi.getStats().triangles>0)
      assert.equal(source.layers.mask,layer)
      assert.equal(gi.getStats().qualityMode,'auto')
      // Starting on legacy TAA and switching as the upscaler finishes
      // invalidates lighting history even when the camera never moved.
      if(gi.engine.temporalUpscaler){
        assert(gi.engine.isTemporalUpscalerReady(),lighting+' upscaler still compiling after init')
      }
      if(lighting==='dynamic')checkPreparedMaterials(gi,false)
      await draw(1)
      assert.equal(source.layers.mask,layer)
      if(lighting==='dynamic')assert.deepEqual(masks,[0,0],'Geometry warmup differed from first draw')
    } finally {renderer.render=render}
    if(delayed){
      assert.deepEqual(gpu.errors,[])
      console.log('Passed delayed glass initialization and first draw')
      return
    }
    const {renderW,renderH}=gi.getStats().resolution
    await draw(3)
    const grid=gi.getStats().resolution
    assert.deepEqual([grid.renderW,grid.renderH],[renderW,renderH],lighting+' grid changed during startup')
    if(lighting==='dynamic')checkPreparedMaterials(gi,false)
    const preload = gi.prepareScene({allMaterials:true})
    await Promise.all([preload,gi.prepareScene(),draw(2)])
    if(lighting==='dynamic'){
      checkPreparedMaterials(gi,true)
      const opaque=fixture('one-emitter')
      try {
        gi.setScene(opaque.scene)
        await gi.prepareScene()
        for(let i=0;i<4;i++){
          opaque.pose(i*.06)
          gi.notifyLightGliding()
          await draw(1)
        }
        gi.setScene(scene)
        await gi.prepareScene()
        await draw(2)
      } finally {opaque.dispose()}
    }
    assert(gi.focusAtNdc(0,0)>0)
    const lamp = new PointLight(0xffc484,5)
    lamp.position.set(1,1.5,.76)
    for(const [i,mode] of modes.entries()) {
      const [w,h] = sizes[i]
      console.log('Testing',lighting,mode,w,h)
      gpu.resize(w,h)
      renderer.setSize(w,h,false)
      camera.aspect = w/h
      camera.updateProjectionMatrix()
      gi.settings.upscaleMode = mode
      gi.setSize(w,h)
      gi.setToneMapping(curves[i%curves.length])
      gi.setBloom(i%2*.04)
      gi.setLensOptics(i%2*.15,0)
      gi.setDof(i%2*2,3.7)
      if(i===1) {
        setLightSphere(lamp,.2)
        scene.add(lamp)
        await gi.setHdri('sunset')
      }
      if(i===2) {
        model.visible = false
        setLightSphere(lamp,0)
        await gi.setHdri(null)
        assert.equal(scene.background,background)
        assert.equal(scene.environment,null)
      }
      if(i===3) {
        scene.remove(lamp)
        model.visible = true
        model.position.x += .5
        await gi.setHdri('conservatory')
      }
      if(i===4) {
        gi.setQuality('eco')
        gi.rebuildScene()
      }
      if(i===5) gi.setQuality('high')
      if(i===6) gi.setQuality('auto')
      await gi.prepareScene()
      gi.notifyLightChanged()
      await draw(6)
      const g = gi.getStats().resolution
      assert.equal(g.mode,mode)
      assert.equal(g.displayW,w)
      assert.equal(g.displayH,h)
      assert(g.traceW>0 && g.traceH>0 && g.renderW<=w && g.renderH<=h)
      assert.equal(camera.aspect,w/h)
      const pixels = await gpu.pixels()
      const colors = new Set()
      for(let j=0;j<pixels.length && colors.size<=64;j+=4)
        colors.add((pixels[j]<<16)|(pixels[j+1]<<8)|pixels[j+2])
      assert(colors.size>64,'Flat '+mode+' output')
      if(mode==='dlaa'){
        // A shifted view must move the rasterized mesh and the lighting
        // together. Geometry jitter must not overwrite the requested tile.
        const dx=Math.floor(w/6)
        camera.setViewOffset(w,h,dx,0,w,h)
        const saved={...camera.view}
        gi.resetHistory()
        await draw(6)
        assert.deepEqual(camera.view,saved)
        const shifted=await gpu.pixels()
        let aligned=0,same=0
        for(let y=0;y<h;y++)for(let x=0;x<w-dx;x++){
          const p=4*(y*w+x)
          for(let c=0;c<3;c++){
            aligned+=Math.abs(shifted[p+c]-pixels[p+4*dx+c])
            same+=Math.abs(shifted[p+c]-pixels[p+c])
          }
        }
        assert(aligned<same*.65,'Unexpected view offset error '+aligned/same)
        camera.clearViewOffset()
      }
    }
    if(lighting==='dynamic')await checkBorderHistory(gpu,gi,renderer,camera,draw)
    console.log('Passed',lighting,count,'frames')
  } finally {
    gi.dispose()
    gi.dispose()
    renderer.dispose()
    dispose()
  }
  assert.equal(scene.background,background)
  assert.equal(scene.environment,null)
  await assert.rejects(gi.init(),/disposed/)
  assert.deepEqual(gpu.errors,[])
}

// An outdoor sun can gain or lose a sphere on any draw. Count pipeline
// requests, including synchronous ones that would stall the first edit.
async function changeLightCount(gpu) {
  const f=fixture('one-emitter')
  const {scene,camera,emitters:[lamp]}=f
  const second=new PointLight(0xff4488,4)
  setLightSphere(second,.15)
  second.position.set(-1,1.5,.75)
  const renderer=gpu.newRenderer()
  const gi=new QuasiRayRenderer(renderer,scene,camera,{
    quality:'ultra',lighting:'dynamic',skyIntensity:1,autoExposure:false,proxyBudget:3072
  })
  const device=gpu.device
  const requests=[]
  const methods=['createComputePipeline','createComputePipelineAsync']
  const originals=methods.map(key=>device[key])
  try {
    for(const [i,key] of methods.entries()){
      device[key]=function(descriptor){
        if(descriptor.compute.entryPoint==='mainContact')requests.push(key)
        return originals[i].call(this,descriptor)
      }
    }
    await gi.init()
    assert.deepEqual(requests,['createComputePipelineAsync'])
    const first=gi.engine.contactPipeline.current
    assert(first)
    let last
    for(const n of [1,2,1,0,1]){
      lamp.visible=n>=1
      if(n===2)scene.add(second)
      else scene.remove(second)
      gi.notifyLightChanged()
      await gpu.renderFrame(gi)
      assert.equal(gi.lightDescriptors.length,n+1,'Expected the sun plus the visible lamps')
      const pixels=await gpu.pixels()
      if(last){
        let delta=0
        for(let i=0;i<pixels.length;i++)delta+=Math.abs(last[i]-pixels[i])
        assert(delta/(3*pixels.length/4)>1,'Lamp count change did not reach the first frame')
      }
      last=pixels
      assert.equal(gi.engine.contactPipeline.current,first)
    }
    assert.deepEqual(requests,['createComputePipelineAsync'],'Compiled another contact shader during a light edit')
    assert.deepEqual(gpu.errors,[])
  } finally {
    for(const [i,key] of methods.entries())device[key]=originals[i]
    gi.dispose()
    renderer.dispose()
    f.dispose()
  }
}

async function failedLoad(gpu) {
  const renderer=gpu.newRenderer()
  const {scene,camera,dispose}=fixture('plaster')
  const background=scene.background
  const gi=new QuasiRayRenderer(renderer,scene,camera,{lighting:'dynamic',hdri:'studio'})
  try {
    const loadScene=async()=>{throw Error('Missing model')}
    const first=gi.init({loadScene})
    await Promise.all([first,gi.init()].map(p=>assert.rejects(p,/Missing model/)))
    await assert.rejects(gi.init(),/disposed/)
    assert.equal(scene.background,background)
    assert.equal(scene.environment,null)
    assert.deepEqual(gpu.errors,[])
  } finally {gi.dispose();renderer.dispose();dispose()}
}

async function run() {
  const gpu = await gpuTarget(384,256,{timestamps:false})
  try {
    await changeLightCount(gpu)
    for(const mode of ['standard','dynamic']) await exercise(gpu,mode)
    await exercise(gpu,'dynamic',true)
    await failedLoad(gpu)
  } finally { gpu.dispose() }
}
run().then(()=>process.exit(0),err=>{console.error(err);process.exit(1)})
