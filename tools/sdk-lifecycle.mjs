// Test the SDK as an app would use it, including changes on a live renderer.
import assert from 'node:assert/strict'
import { Color, PointLight } from 'three/webgpu'
import { QuasiRayRenderer, setLightSphere } from '../dist-sdk/index.js'
import { gpuTarget } from './gpu-target.mjs'
import { fixture } from './lighting-fixtures.mjs'

const modes = ['dlaa','tsr-fine','tsr-quality','tsr-balanced','tsr-perf','legacy-taa','off']
const sizes = [[641,359],[273,487],[319,181],[192,192],[517,225],[257,365],[640,360]]
const curves = ['preview','aces','agx','agx-neutral']
async function exercise(gpu, lighting) {
  const {scene,camera,model,dispose} = fixture('clear-glass')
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
    await Promise.all([gi.init(),gi.init()])
    assert.equal(gi.getStats().qualityMode,'auto')
    await draw(4)
    const preload = gi.prepareScene({allMaterials:true})
    await Promise.all([preload,gi.prepareScene(),draw(2)])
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

async function run() {
  const gpu = await gpuTarget(384,256,{timestamps:false})
  try {
    for(const mode of ['standard','dynamic']) await exercise(gpu,mode)
  } finally { gpu.dispose() }
}
run().then(()=>process.exit(0),err=>{console.error(err);process.exit(1)})
