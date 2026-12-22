// A single neutral rig for every original glTF in the repository. This
// deliberately bypasses all hero-scene material and light adjustments.
import assert from 'node:assert/strict'
import { mkdir, readdir, readFile, writeFile } from 'node:fs/promises'
import { dirname, join, resolve, sep } from 'node:path'
import sharp from 'sharp'
import * as T from 'three/webgpu'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import {pathToFileURL} from 'node:url'
import {createHash} from 'node:crypto'
import {localDrift,localOvershoot,measureReplay} from './measure-replay.mjs'
import { gpuTarget } from './gpu-target.mjs'
import { scanFixture,groupMotion } from './scan-rig.mjs'

const baseline=process.env.QUASIRAY_REFERENCE
const current=new URL('../dist-sdk/index.js',import.meta.url).href
const prior=baseline?pathToFileURL(baseline).href:null
const compare=process.argv.includes('--compare-motion')

const rigid=process.argv.includes('--rigid')
const groups=process.argv.includes('--groups')
const glide=process.argv.includes('--glide')
const reverse=process.argv.includes('--reverse')
assert(!reverse||glide,'Use --reverse with --groups --glide')
const settle=process.argv.includes('--settle')
const motion=compare||groups||settle||process.argv.includes('--motion')
const pace=process.argv.includes('--pace')
const pollBackoff=process.argv.includes('--poll-backoff')
const timed=Number(process.env.REPLAY_FRAMES??90)
const output='artifacts/scans'+(rigid?'-rigid':'')+(groups?'-groups':motion?'-motion':'')+(glide?'-glide':'')+(reverse?'-reverse':'')+(settle?'-settle':'')+(baseline?'-reference':'')
const width=motion?1920:640,height=motion?1080:432,tileW=groups?640:300,tileH=groups?360:motion?169:202
const root=resolve('public/assets')
const disk=process.argv.includes('--sheet')
if(glide){
  assert(groups&&!compare&&!disk&&!pace&&!pollBackoff&&!process.argv.includes('--motion'),
    'Use --groups --glide with optional --reverse and --settle, separately from timing and contact sheets')
}
if(compare){
  assert(prior && prior!==current,'Set QUASIRAY_REFERENCE to a separate previous SDK for --compare-motion')
  assert(!disk&&!settle&&!pace&&!pollBackoff,'Compare pixels separately from timing, drift and contact sheets')
}
if(motion)assert(Number.isSafeInteger(timed)&&timed>=30&&timed<=1800)
sharp.cache(false)
globalThis.ProgressEvent ??= class extends Event {
  constructor(type,options) {super(type);Object.assign(this,options)}
}

async function model(path) {
  const asset=JSON.parse(await readFile(join(root,path),'utf8'))
  const local=uri=>{
    const file=resolve(root,dirname(path),decodeURIComponent(uri))
    assert(file.startsWith(root+sep),'External glTF dependency')
    return file
  }
  for(const buf of asset.buffers){
    const bytes=await readFile(local(buf.uri))
    assert.equal(bytes.length,buf.byteLength)
    buf.uri='data:application/octet-stream;base64,'+bytes.toString('base64')
  }
  // Decode the source textures in memory, limiting each to 1024 pixels.
  // GLTFLoader still binds maps and applies material and color-space rules.
  const loader=new GLTFLoader()
  loader.register(()=>({
    name:'LocalImageDecoder',
    async loadTexture(index){
      const texture=asset.textures[index]
      const data=await sharp(local(asset.images[texture.source].uri))
        .resize({width:1024,height:1024,fit:'inside',withoutEnlargement:true})
        .ensureAlpha().raw().toBuffer({resolveWithObject:true})
      const {width:w,height:h,channels}=data.info
      assert.equal(channels,4)
      const tex=new T.DataTexture(new Uint8Array(data.data.buffer,data.data.byteOffset,data.data.byteLength),w,h)
      tex.wrapS=tex.wrapT=T.RepeatWrapping
      tex.magFilter=T.LinearFilter
      tex.minFilter=T.LinearMipMapLinearFilter
      tex.generateMipmaps=true
      tex.needsUpdate=true
      return tex
    }
  }))
  const {scene}=await loader.parseAsync(asset,'')
  return scene
}

function delta(a,b) {
  let sum=0,n=0
  for(let y=80;y<height-80;y++)for(let x=144;x<width-144;x++){
    const i=4*(y*width+x)
    for(let channel=i;channel<i+3;channel++){sum+=Math.abs(a[channel]-b[channel]);n++}
  }
  return +(sum/n).toFixed(3)
}

// Slowly advance every transform and light together. An excursion in
// the middle of a three-frame window can flag a sample that appears and
// vanishes, even if the object itself is changing brightness smoothly.
// Keep this serialized readback separate from all throughput measurements.
async function glides(capture,measureStop){
  const curves=[]
  const ends=reverse?[.17,.51,.86]:[.33,.68,1]
  const count=reverse?19:25,step=reverse?-.00027:.00011,warmup=reverse?10:16
  for(const end of ends){
    let start,before,previous,peak,total=0,large=0
    for(let i=-warmup;i<count;i++){
      const current=await capture(end+(i-count+1)*step,i>=0)
      if(i<0)continue
      if(i===0)start=current
      if(i>=2){
        const change=localOvershoot(before,previous,current,width,height)
        total+=change.mean
        large+=change.over12
        if(!peak||change.maxBlock>peak.maxBlock)peak={frame:i-1,...change}
      }
      before=previous
      previous=current
    }
    const travel=localDrift(start,previous,width,height)
    const drift=settle?await measureStop(previous):undefined
    curves.push({end,count,step,travel,mean:+(total/(count-2)).toFixed(4),over12:large,peak,drift})
  }
  return curves
}

async function play(gpu,entry,check){
  const {QuasiRayRenderer}=await import(entry)
  const files=(await readdir(root,{recursive:true})).filter(f=>f.endsWith('.gltf')).sort()
  assert(files.length>=25)
  const batches=groups?Math.ceil(files.length/5):files.length
  const cols=groups?2:5
  const loads=batches+(groups?1:0)
  const density=[]
  const renderer=gpu.newRenderer()
  const rows=[],tiles=[],crops=[]
  const cw=320,ch=192
  let gi,camera,previous,count=0
  async function draw(){
    await gpu.renderFrame(gi)
    count++
    if(check){
      const raw=await gpu.pixels()
      check(count,createHash('sha256').update(raw).digest('hex'))
      return raw
    }
  }
  function validate(raw){
    if(gpu.bgra)for(let i=0;i<raw.length;i+=4)[raw[i],raw[i+2]]=[raw[i+2],raw[i]]
    const colors=new Set()
    for(let i=0;i<raw.length && colors.size<=1024;i+=4)colors.add((raw[i]<<16)|(raw[i+1]<<8)|raw[i+2])
    assert(colors.size>1024,'Flat image')
    return raw
  }
  async function frames(n){
    let last
    for(let i=0;i<n;i++)last=await draw()
    return validate(last??await gpu.pixels())
  }
  async function hold(moving){
    const one=await frames(1)
    const four=await frames(3)
    const held=await frames(8)
    const end=await frames(24)
    const samples=[moving,one,four,held]
    const drift=samples.map((frame,i)=>({
      heldFrames:[0,1,4,12][i],...localDrift(frame,end,width,height),
      overshoot:i?localOvershoot(moving,frame,end,width,height):undefined
    }))
    return {held,samples,end,drift}
  }
  try {
    for(let index=0;index<loads;index++){
      const stress=index===batches
      const paths=stress?density.sort((a,b)=>b.triangles-a.triangles).slice(0,5).map(x=>x.path)
        :files.filter((_,i)=>i%batches===index)
      const path=paths.join(' + ')
      const models=await Promise.all(paths.map(model))
      if(groups && !stress){
        models.forEach((subject,i)=>{
          let triangles=0
          subject.traverse(m=>{
            if(m.isMesh)triangles+=(m.geometry.index??m.geometry.attributes.position).count/3
          })
          density.push({path:paths[i],triangles})
        })
      }
      const f=scanFixture(models[0],width,height,rigid)
      const move=groups?groupMotion(f,models.slice(1),stress):null
      if(!gi){
        camera=f.camera
        gi=new QuasiRayRenderer(renderer,f.scene,camera,{
          lighting:'dynamic',quality:motion?'ultra':'high',hdri:'studio',hdriExposure:.2,autoExposure:false,
          ...(motion?{}:{proxyBudget:4096}),
        })
        await gi.init()
      }else{
        camera.copy(f.camera)
        gi.setScene(f.scene)
        await gi.prepareScene()
        previous.dispose()
      }
      previous=f
      gi.notifyLightChanged()
      if(motion){
        const first=await frames(30)
        const info=gi.getStats()
        const {renderW,renderH,traceW,traceH}=info.resolution
        assert.equal(info.activeTier,'ultra')
        assert.deepEqual([renderW,renderH,traceW,traceH],[1920,1080,640,360])
        assert(info.instanceCount>=1+paths.length+Number(groups)+Number(stress) && info.triangles>24)
        if(rigid)assert(info.worldLighting.startsWith('world'),'Lost transport on '+path)
        const advance=i=>{
          const t=(i+1)/timed
          if(move)return move(camera,t)
          const angle=t*Math.PI
          f.key.position.x=-1.9*Math.cos(angle)
          f.key.lookAt(0,.5,0)
          f.pivot.position.x=.26*Math.sin(angle*2)
          f.pivot.rotation.y=1.3*t
          camera.position.x=1.35*Math.cos(angle)
          camera.lookAt(0,f.y,0)
        }
        if(glide){
          const curves=await glides(async(t,read)=>{
            move(camera,t)
            gi.notifyLightGliding()
            await draw()
            if(read)return gpu.pixels()
          },async last=>(await hold(validate(last))).drift)
          assert(curves.every(c=>c.travel.mean>0),'No response on '+path)
          const row={path:path.split(sep).join('/'),stress,curves}
          console.log(JSON.stringify(row))
          rows.push(row)
          continue
        }
        if(check){
          // Read every draw separately, including startup, disocclusion and
          // release. Never include this serialization in the throughput run.
          let moving
          for(let i=0;i<timed;i++){
            advance(i)
            gi.notifyLightGliding()
            moving=await draw()
          }
          assert(delta(first,validate(moving))>0,'No response on '+path)
          for(let i=0;i<12;i++)await draw()
          continue
        }
        const measured=await measureReplay(gpu,gi,{frames:timed,profile:true,pace,pollBackoff},advance)
        count+=timed
        const moving=await frames(0)
        const {held,drift,samples,end}=settle?await hold(moving):{held:await frames(12)}
        if(settle&&disk){
          // A pulse can peak several frames after the last movement.
          const {x,y}=drift.reduce((a,b)=>b.maxBlock>a.maxBlock?b:a)
          const left=Math.min(width-cw,Math.max(0,x+8-cw/2))
          const top=Math.min(height-ch,Math.max(0,y+8-ch/2))
          for(const [col,frame] of [...samples,end].entries()){
            const input=await sharp(frame,{raw:{width,height,channels:4}})
              .extract({left,top,width:cw,height:ch}).png().toBuffer()
            crops.push({input,top:ch*index,left:col*cw})
          }
        }
        const digest=bytes=>createHash('sha256').update(bytes).digest('hex').slice(0,16)
        const row={path:path.split(sep).join('/'),triangles:info.triangles,lighting:info.worldLighting,
          instances:info.instanceCount,stress,grid:[renderW,renderH,traceW,traceH],frames:timed,pace,first:digest(first),moving:digest(moving),
          held:digest(held),move:delta(first,moving),stop:delta(moving,held),drift,...measured}
        assert(row.move>0 && row.first!==row.moving,'No response on '+path)
        assert(row.measuredSpanMs?.n>0,'No GPU samples on '+path)
        rows.push(row)
        console.log(row.path,row.fps,row.measuredSpanMs.median,row.measuredSpanMs.p95,row.stop)
        if(disk){
          const image=await sharp(moving,{raw:{width,height,channels:4}}).resize(tileW,tileH,{fit:'contain'}).webp({quality:90}).toBuffer()
          tiles.push({input:image,left:tileW*(index%cols),top:tileH*Math.floor(index/cols)})
        }
        continue
      }
      const first=await frames(10)
      const control=await frames(6)
      for(let i=1;i<=12;i++){
        f.key.position.x=-1.9+i*3.8/12
        f.key.lookAt(0,.5,0)
        gi.notifyLightGliding()
        await gpu.renderFrame(gi)
        count++
      }
      gi.notifyLightChanged()
      const lit=await frames(6)
      f.pivot.rotation.y+=.65
      f.pivot.position.x=.22
      const moved=await frames(6)
      const info=gi.getStats()
      const row={path:path.split(sep).join('/'),triangles:info.triangles,lighting:info.worldLighting,control:delta(first,control),light:delta(control,lit),move:delta(lit,moved)}
      console.log(row.path,row.triangles,row.control,row.light,row.move)
      assert(info.instanceCount>=2 && info.triangles>24)
      if(rigid)assert(info.worldLighting.startsWith('world'), 'Lost transport on '+path)
      assert(row.light>3*row.control && row.move>3*row.control,'No isolated change in '+path)
      rows.push(row)
      if(disk){
        const image=await sharp(control,{raw:{width,height,channels:4}}).resize(tileW,tileH).webp({quality:90}).toBuffer()
        tiles.push({input:image,left:tileW*(index%cols),top:tileH*Math.floor(index/cols)})
      }
    }
    assert.deepEqual(gpu.errors,[])
  } finally {
    gi?.dispose()
    previous?.dispose()
    renderer.dispose()
  }
  if(check){
    assert.equal(count,loads*(30+timed+12))
    return count
  }
  if(disk||motion)await mkdir('artifacts',{recursive:true})
  if(disk){
    if(settle){
      await sharp({create:{width:cw*5,height:ch*loads,channels:3,background:'black'}})
        .composite(crops).png().toFile(output+'.png')
    }
    await sharp({create:{width:tileW*cols,height:tileH*Math.ceil(loads/cols),channels:3,background:'black'}})
      .composite(tiles).webp({quality:93}).toFile(output+'.webp')
  }
  if(disk||motion){
    await writeFile(output+'.json',JSON.stringify({adapter:gpu.adapter,frames:count,rows},null,2)+'\n')
  }
  console.log('Passed',rows.length,groups?'groups of glTF assets in':'glTF assets in',count,'frames')
}
async function run(){
  const gpu=await gpuTarget(width,height,{timestamps:motion&&!compare&&!glide})
  globalThis.self.URL=URL
  try{
    if(!compare)return await play(gpu,prior??current)
    const expected=[]
    const total=await play(gpu,prior,(i,digest)=>{expected[i-1]=digest})
    const matched=await play(gpu,current,(i,digest)=>{
      const rig=Math.floor((i-1)/(timed+42))+1
      const local=(i-1)%(timed+42)
      const stage=local<30?'opening':local<30+timed?'moving':'held'
      const frame=local+1-(local<30?0:local<30+timed?30:30+timed)
      assert.equal(digest,expected[i-1],`Mismatch in rig ${rig} at ${stage} frame ${frame} (draw ${i})`)
    })
    assert.equal(matched,total)
    console.log('Matched',total,'frames at 1920 × 1080 Ultra against',baseline)
  }finally{gpu.dispose()}
}
run().then(()=>process.exit(0),e=>{console.error(e);process.exit(1)})
