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
import {localDrift,measureReplay} from './measure-replay.mjs'
import { gpuTarget } from './gpu-target.mjs'

const baseline=process.env.QUASIRAY_REFERENCE
const {QuasiRayRenderer}=await import(baseline?pathToFileURL(baseline).href:'../dist-sdk/index.js')

const rigid=process.argv.includes('--rigid')
const groups=process.argv.includes('--groups')
const settle=process.argv.includes('--settle')
const motion=groups||settle||process.argv.includes('--motion')
const pace=process.argv.includes('--pace')
const timed=Number(process.env.REPLAY_FRAMES??90)
const output='artifacts/scans'+(rigid?'-rigid':'')+(groups?'-groups':motion?'-motion':'')+(settle?'-settle':'')+(baseline?'-reference':'')
const width=motion?1920:640,height=motion?1080:432,tileW=groups?640:300,tileH=groups?360:motion?169:202
const root=resolve('public/assets')
const disk=process.argv.includes('--sheet')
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

function stand(subject) {
  const box=new T.Box3().setFromObject(subject)
  assert(!box.isEmpty())
  const center=box.getCenter(new T.Vector3())
  const size=box.getSize(new T.Vector3())
  const k=1.8/Math.max(size.x,size.y,size.z)
  const pivot=new T.Group()
  const holder=new T.Group()
  holder.add(subject)
  holder.position.copy(center).multiplyScalar(-1)
  holder.position.y=-box.min.y
  pivot.add(holder)
  pivot.scale.setScalar(k)
  pivot.userData.dynamicGI=true
  return {pivot,y:size.y*k*.48}
}

function fixture(subject) {
  const {pivot,y}=stand(subject)
  const scene=new T.Scene()
  const base=new T.Mesh(new T.BoxGeometry(14,.06,14),new T.MeshStandardMaterial({color:0xbdb6ab,roughness:.58}))
  base.position.y=-.03
  const wall=new T.Mesh(new T.BoxGeometry(14,7,.08),base.material)
  wall.position.set(0,3,-2.4)
  const key=new T.RectAreaLight(0xfff3da,12,1.8,1.3)
  key.position.set(-1.9,2.85,1.7)
  key.lookAt(0,.5,0)
  if(rigid)base.userData.dynamicGI=wall.userData.dynamicGI=true
  scene.add(base,wall,pivot,key)
  const camera=new T.PerspectiveCamera(36,width/height,.04,32)
  camera.position.set(1.35,y+1.02,3.38)
  camera.lookAt(0,y,0)
  return {scene,key,camera,pivot,y,dispose(){
    const resources=new Set()
    scene.traverse(m=>{
      if(!m.isMesh)return
      resources.add(m.geometry)
      for(const mat of [m.material].flat()){
        resources.add(mat)
        for(const v of Object.values(mat))if(v?.isTexture)resources.add(v)
      }
    })
    for(const r of resources)r.dispose()
    scene.clear()
  }}
}

// Interleave sorted paths so related assets are distributed across rigs.
// Each subject moves independently. The added dielectric and two visible
// sources exercise ray paths through and between the original materials.
function groupMotion(f,subjects,stress){
  const pivots=[f.pivot,...subjects.map(subject=>stand(subject).pivot)]
  for(const pivot of pivots){
    pivot.scale.multiplyScalar(.65)
    f.scene.add(pivot)
  }
  const r=.56
  const lens=new T.Mesh(new T.SphereGeometry(r,80,48),
    new T.MeshPhysicalMaterial({transmission:1,roughness:.01,ior:1.49,thickness:1.12}))
  lens.userData.dynamicGI=true
  const lights=[0x68caff,0xff6686].map(color=>{
    const point=new T.PointLight(color,2.8)
    Object.assign(point.userData,{visibleSphere:true,radius:.12,shadowRadius:.12})
    return point
  })
  f.scene.add(lens,...lights)
  f.key.intensity=stress?2:6
  let gem,sun
  if(stress){
    // The rear lens crosses the view through the sphere. Its support height
    // stays fixed as it rotates about the vertical axis.
    gem=new T.Mesh(new T.IcosahedronGeometry(.39),lens.material.clone())
    gem.geometry.computeBoundingBox()
    gem.position.set(0,-gem.geometry.boundingBox.min.y,-.09)
    gem.userData.dynamicGI=true
    gem.material.ior=1.68
    gem.material.attenuationColor.setHex(0x46ddbd)
    gem.material.attenuationDistance=.5
    sun=new T.DirectionalLight(0xffecce,1.2)
    sun.userData.shadowRadius=.012
    f.scene.add(gem,sun)
  }
  const move=(camera,t)=>{
    const a=t*Math.PI
    camera.position.set(1.3*Math.cos(a),1.76,4.65)
    camera.lookAt(0,.61,0)
    f.key.position.x=-2.7*Math.cos(a)
    f.key.lookAt(0,.5,0)
    lens.position.set(.24*Math.sin(2*a),r,.96)
    if(stress){
      gem.position.x=.56*Math.cos(a*2)
      gem.rotation.y=1.3*a
      sun.position.set(Math.cos(a),.84,.6)
    }
    pivots.forEach((p,j)=>{
      const x=j<3?(j-1)*1.62:(j-3.5)*3.24
      p.position.set(x+.09*Math.sin(2*a+j),0,(j<3?(stress?-1.22:-.94):.87)+.12*Math.cos(2*a-j))
      p.rotation.y=(j%2?1:-1)*(a*.45+j*.7)
    })
    lights.forEach((lamp,i)=>{
      const phase=a*2+i*Math.PI
      lamp.position.set(1.9*Math.cos(phase),1.54+.18*Math.cos(phase*2),.64+1.32*Math.sin(phase))
    })
  }
  move(f.camera,0)
  return move
}

function delta(a,b) {
  let sum=0,n=0
  for(let y=80;y<height-80;y++)for(let x=144;x<width-144;x++){
    const i=4*(y*width+x)
    for(let channel=i;channel<i+3;channel++){sum+=Math.abs(a[channel]-b[channel]);n++}
  }
  return +(sum/n).toFixed(3)
}

async function run(){
  const files=(await readdir(root,{recursive:true})).filter(f=>f.endsWith('.gltf')).sort()
  assert(files.length>=25)
  const batches=groups?Math.ceil(files.length/5):files.length
  const cols=groups?2:5
  const loads=batches+(groups?1:0)
  const density=[]
  const gpu=await gpuTarget(width,height,{timestamps:motion})
  globalThis.self.URL=URL
  const renderer=gpu.newRenderer()
  const rows=[],tiles=[],crops=[]
  const cw=320,ch=192
  let gi,camera,previous,count=0
  async function frames(n){
    for(let i=0;i<n;i++){await gpu.renderFrame(gi);count++}
    const raw=await gpu.pixels()
    if(gpu.bgra)for(let i=0;i<raw.length;i+=4)[raw[i],raw[i+2]]=[raw[i+2],raw[i]]
    const colors=new Set()
    for(let i=0;i<raw.length && colors.size<=1024;i+=4)colors.add((raw[i]<<16)|(raw[i+1]<<8)|raw[i+2])
    assert(colors.size>1024,'Flat image')
    return raw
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
      const f=fixture(models[0])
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
        const measured=await measureReplay(gpu,gi,{frames:timed,profile:true,pace},i=>{
          const t=(i+1)/timed
          if(move)return move(camera,t)
          const angle=t*Math.PI
          f.key.position.x=-1.9*Math.cos(angle)
          f.key.lookAt(0,.5,0)
          f.pivot.position.x=.26*Math.sin(angle*2)
          f.pivot.rotation.y=1.3*t
          camera.position.x=1.35*Math.cos(angle)
          camera.lookAt(0,f.y,0)
        })
        count+=timed
        const moving=await frames(0)
        const one=settle?await frames(1):null
        const four=settle?await frames(3):null
        const held=await frames(settle?8:12)
        let drift
        if(settle){
          const end=await frames(24)
          drift=[moving,one,four,held].map((frame,i)=>({
            heldFrames:[0,1,4,12][i],...localDrift(frame,end,width,height)
          }))
          if(disk){
            // Keep only the worst patch, at the same location on all three frames.
            const {x,y}=drift[0]
            const left=Math.min(width-cw,Math.max(0,x+8-cw/2))
            const top=Math.min(height-ch,Math.max(0,y+8-ch/2))
            for(const [col,frame] of [moving,one,end].entries()){
              const input=await sharp(frame,{raw:{width,height,channels:4}})
                .extract({left,top,width:cw,height:ch}).png().toBuffer()
              crops.push({input,top:ch*index,left:col*cw})
            }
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
    gpu.dispose()
  }
  if(disk||motion)await mkdir('artifacts',{recursive:true})
  if(disk){
    if(settle){
      await sharp({create:{width:cw*3,height:ch*loads,channels:3,background:'black'}})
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
run().then(()=>process.exit(0),e=>{console.error(e);process.exit(1)})
