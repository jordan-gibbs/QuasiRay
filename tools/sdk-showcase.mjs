// Verify the actual two showcase scenes using the packaged SDK and no
// presentation clock. Time a steady-state queue with at most 2 frames
// in flight. Capture the first, moving and held images outside timing.
import { courtMotion } from './court-motion.mjs'
import { scenes } from './load-showcase.mjs'
import { measureReplay } from './measure-replay.mjs'
import { mkdirSync, writeFileSync } from 'node:fs'
import { createHash } from 'node:crypto'
import { PerspectiveCamera, Vector3 } from 'three/webgpu'
import {pathToFileURL} from 'node:url'
import { gpuTarget } from './gpu-target.mjs'
import assert from 'node:assert/strict'
import {createCanvas,ImageData} from '@napi-rs/canvas'

// Load the same local GLBs and run the registered wax finish through the
// CPU canvas in the offscreen harness. No thumbnail or proxy texture.
import {loadImage} from '@napi-rs/canvas'
import {readFile} from 'node:fs/promises'
import {DataTexture} from 'three/webgpu'
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'


async function scanStudio(setupStudio,world){
  globalThis.self={...globalThis.self,URL}
  globalThis.document??={createElement:()=>createCanvas(2,2)}
  globalThis.createImageBitmap=async blob=>{
    const image=await loadImage(Buffer.from(await blob.arrayBuffer()))
    const c=createCanvas(image.width,image.height)
    c.getContext('2d').drawImage(image,0,0)
    return c
  }
  const parser=new GLTFLoader()
  const studio=await setupStudio(world,()=>{},{
    async loadAsync(url){
      const bytes=await readFile(new URL('../public'+url,import.meta.url))
      return parser.parseAsync(bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.length),'')
    }
  })
  const textures=new Map()
  studio.scene.traverse(o=>{
    if(!o.isMesh)return
    for(const m of [o.material].flat())for(const [k,t] of Object.entries(m)){
      if(!t?.isTexture || t.isDataTexture || !t.image?.getContext)continue
      if(!textures.has(t)){
        const next=new DataTexture().copy(t)
        const {width,height}=t.image
        const rgba=t.image.getContext('2d').getImageData(0,0,width,height).data
        // Texture.copy aliases the source. Give this upload separate storage.
        const pixels=new DataTexture(new Uint8Array(rgba.buffer,rgba.byteOffset,rgba.byteLength),width,height)
        next.source=pixels.source
        next.needsUpdate=true
        textures.set(t,next)
      }
      m[k]=textures.get(t)
    }
  })
  if(textures.size<12)throw Error('Some scan textures are missing ('+textures.size+')')
}
const width=1920,height=1080
// Optional offline control. Sleep briefly inside the timed region while
// Dawn is busy to test whether rapid Node fence polling affects throughput.
// Both runs require real queue completion and record every frame, even stalls.
const daylight=process.argv.includes('--daylight')
const mixed=process.argv.includes('--mixed'),lights=process.argv.includes('--lights')
const columnOnly=process.argv.includes('--column')
assert(Number(daylight)+Number(mixed)+Number(lights)+Number(columnOnly)<=1,'Choose only one replay mode')
const single=mixed||lights||columnOnly
const pace=process.argv.includes('--pace')
const pollBackoff=process.argv.includes('--poll-backoff')
const profile=process.argv.includes('--profile')
const startup=process.argv.includes('--startup')
const serialAssets=process.argv.includes('--serial-assets')
const asyncScene=process.argv.includes('--async-scene')
assert(!asyncScene || (startup&&!serialAssets),'Use --async-scene with --startup and without --serial-assets')
const studioOnly=process.argv.includes('--studio')
const assetDelay=Number(process.env.ASSET_DELAY_MS??0)
assert(Number.isSafeInteger(assetDelay)&&assetDelay>=0&&assetDelay<=60000&&(!assetDelay||startup),
  'ASSET_DELAY_MS simulates 0–60000 ms of model latency in --startup only')
assert(!(studioOnly&&(daylight||single)),'Choose a court or a studio trajectory')
const compare=process.argv.includes('--compare-motion')
const reference=process.env.QUASIRAY_REFERENCE
if(compare){
  assert(reference,'Set QUASIRAY_REFERENCE to the previous SDK for --compare-motion')
  assert(!startup&&!profile&&!pace&&!pollBackoff&&!process.argv.includes('--preview'),
    'Run the hash comparison separately from previews and timing')
}
const current=new URL('../dist-sdk/index.js',import.meta.url).href
const prior=reference?pathToFileURL(reference).href:null
if(compare)assert.notEqual(prior,current,'Choose an earlier build, not the current SDK')
const frames=Number(process.env.REPLAY_FRAMES??(single?360:180))
assert(Number.isSafeInteger(frames)&&frames>=30&&frames<=1800)
function capture(gpu,pixels,name){
  let min=255,max=0
  for(let i=0;i<pixels.length;i+=4){
    const y=(pixels[i]+pixels[i+1]+pixels[i+2])/3
    min=Math.min(y,min);max=Math.max(y,max)
    if(gpu.bgra)[pixels[i],pixels[i+2]]=[pixels[i+2],pixels[i]]
  }
  assert(max-min>32,'Empty output at '+name)
  if(process.argv.includes('--preview')){
    const canvas=createCanvas(width,height)
    canvas.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(pixels.buffer),width,height),0,0)
    mkdirSync('artifacts',{recursive:true})
    writeFileSync('artifacts/'+name+'.webp',canvas.toBuffer('image/webp',94))
  }
  return createHash('sha256').update(pixels).digest('hex').slice(0,16)
}
async function run(){
  const s=await scenes()
  const gpu=await gpuTarget(width,height)
  const arch=gpu.adapter
  const up=new Vector3(0,1,0)
  // One device and the same flight path. The optional readbacks are
  // serialized outside the timing mode and retain only digests.
  async function play(entry,check){
    const {QuasiRayRenderer}=await import(entry)
    for(const studio of studioOnly?[true]:(daylight||single)?[false]:[false,true]){
      const name=studio?'studio':daylight?'daylight':'court'
      const start=performance.now()
      const world=studio?new s.World():s.makeCourt()
      // Older SDKs load the full scene before init. The candidate should
      // render the same first frame when preparation and loading overlap.
      const overlap=studio ? (entry===current || asyncScene) && !serialAssets : asyncScene
      let space,balls,assetMs
      const setup=async()=>{
        const begin=performance.now()
        if(studio){
          if(assetDelay)await new Promise(done=>setTimeout(done,assetDelay))
          await scanStudio(s.setupStudio,world)
        }
        space=new s.Space(world)
        balls=new s.LightBalls(space)
        if(studio)assetMs=Math.round(performance.now()-begin)
      }
      if(!studio || !overlap)await setup()
      const camera=new PerspectiveCamera(40,width/height,.035,100),target=new Vector3()
      if(studio){
        s.fitStudio(camera,width/height)
        s.openStudio(camera,target)
        s.lightStudio(world,-118,.88,0xffffff)
      }else{
        s.fitView(camera,width/height)
        s.openingView(camera,target)
        if(daylight){
          const {angle,elevation,power}=s.courtLooks.daylight
          s.lightCourt(world,'daylight',angle,elevation,power)
        }else s.seedCourt(balls,camera,target)
      }
      // Present the same court to the SDK as an asynchronous model. Only
      // its availability changes. Keep the rig, geometry order and camera.
      let loadScene=setup
      if(!studio && overlap){
        const children=world.scene.children.slice()
        world.scene.remove(...children)
        loadScene=async scene=>{
          const begin=performance.now()
          if(assetDelay)await new Promise(done=>setTimeout(done,assetDelay))
          scene.add(...children)
          assetMs=Math.round(performance.now()-begin)
        }
      }
      const renderer=gpu.newRenderer()
      const gi=new QuasiRayRenderer(renderer,world.scene,camera,{
        lighting:'dynamic',quality:'ultra',autoExposure:false,
        hdri:studio?s.studioFill():s.skyMap(),hdriExposure:studio?.64:daylight?s.courtLooks.daylight.exposure:s.duskExposure,
        dynamicObjects:[...world.objects.values()],
        bloom:{strength:.022},lensOptics:{vignette:.18}
      })
      let index=0
      async function draw(stage){
        await gpu.renderFrame(gi)
        if(check){
          const digest=createHash('sha256').update(await gpu.pixels()).digest('hex')
          check(name+' '+stage+' frame '+(++index),digest)
        }
      }
      try{
        const beginInit=performance.now()
        if(overlap)await gi.init({loadScene})
        else await gi.init()
        const initMs=Math.round(performance.now()-beginInit)
        gi.notifyLightChanged()
        await draw('initial')
        const firstFrameMs=Math.round(performance.now()-beginInit)
        const totalFirstMs=Math.round(performance.now()-start)
        // Read after the first queue drain. A warm image alone could hide
        // a different first-frame grid, exposure or missing scene light.
        const initial=startup?capture(gpu,await gpu.pixels(),name+'-first'):undefined
        for(let i=1;i<6;i++)await draw('opening')
        const prepMs=Math.round(performance.now()-start)
        const first=capture(gpu,await gpu.pixels(),name+'-opening')
        const info=gi.getStats()
        const grid=info.resolution
        assert.equal(info.activeTier,'ultra')
        assert.equal(grid.displayW,width);assert.equal(grid.displayH,height)
        assert.equal(grid.renderW,width);assert.equal(grid.renderH,height)
        assert.equal(grid.traceW,640);assert.equal(grid.traceH,360)
        if(startup){
          console.log(JSON.stringify({name,arch,grid,initMs,firstFrameMs,totalFirstMs,assetMs,
            assetDelayMs:(studio||overlap)?assetDelay:0,overlap,initial,sixth:first}))
          assert.deepEqual(gpu.errors,[])
          continue
        }
        const arm=camera.position.clone().sub(target)
        const move=mixed||columnOnly?courtMotion(world,camera,target,{columnOnly}):null
        const poses=single?[mixed?'mixed':columnOnly?'column':'lights']:studio?['key','lights']:['orbit','lights']
        for(const pose of poses){
          if(pose==='lights' && !single){
            if(studio){
              s.lightStudio(world,-50,.105,0xfffaff)
              gi.settings.hdriExposure=.165
              s.dropStudio(balls,camera,target)
            }else s.seedCourt(balls,camera,target)
            gi.notifyLightChanged()
          }
          // Single-leg modes share the browser's opening trio and 30 warmup frames.
          for(let i=0;i<(single?24:20);i++)await draw(pose+' warmup')
          const advance=i=>{
            if(move)move(i,frames)
            if(pose==='orbit'){
              const angle=.42*(.5-.5*Math.cos(Math.PI*i/(frames-1)))
              camera.position.copy(arm).applyAxisAngle(up,-angle).add(target)
              camera.lookAt(target)
            }
            if(pose==='key')s.lightStudio(world,-118+i*34/60,.88,0xffffff)
            else {
              balls.advance(.5/60)
              assert.equal(balls.count,daylight && pose==='orbit'?0:3)
            }
          }
          if(check){
            for(let i=0;i<frames;i++){
              advance(i)
              gi.notifyLightGliding()
              await draw(pose+' moving')
            }
            assert.notEqual(capture(gpu,await gpu.pixels(),name+'-'+pose),first)
            for(let i=0;i<24;i++)await draw(pose+' held')
            assert.deepEqual(gpu.errors,[])
            continue
          }
          const measured=await measureReplay(gpu,gi,{frames,profile,pace,pollBackoff},advance)
          const moving=capture(gpu,await gpu.pixels(),name+'-'+pose)
          assert.notEqual(moving,first)
          for(let i=0;i<24;i++)await gpu.renderFrame(gi)
          const held=capture(gpu,await gpu.pixels(),name+'-'+pose+'-held')
          console.log(JSON.stringify({name,pose,arch,pace,version:info.version,prepMs,frames,grid,triangles:info.triangles,
            links:info.worldLighting,giMs:gi.getStats().gpuGiMs,first,moving,held,...measured,
            ...(profile?{initMs,firstFrameMs}:{})}))
        }
      }finally{
        gi.dispose();renderer.dispose();balls?.dispose();space?.dispose();world.dispose()
      }
    }
  }
  try{
    if(!compare)return await play(startup&&prior?prior:current)
    const expected=new Map()
    await play(prior,(label,digest)=>expected.set(label,digest))
    const total=expected.size
    assert(total>frames,'Missing reference frames')
    await play(current,(label,digest)=>{
      assert.equal(digest,expected.get(label),'Frame mismatch at '+label)
      expected.delete(label)
    })
    assert.equal(expected.size,0,'Missing candidate frames')
    console.log('Matched '+total+' frames at 1920 × 1080 Ultra against '+reference)
  }finally{gpu.dispose()}
}
run().then(()=>process.exit(0),e=>{console.error(String(e.stack||e).replace(/data:text\/javascript;base64,[A-Za-z0-9/+=]+/g,'showcase-scenes'));process.exit(1)})
