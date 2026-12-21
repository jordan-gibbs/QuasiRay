// A single neutral rig for every original glTF in the repository. This
// deliberately bypasses all hero-scene material and light adjustments.
import assert from 'node:assert/strict'
import { mkdir, readdir, readFile, writeFile } from 'node:fs/promises'
import { dirname, join, resolve, sep } from 'node:path'
import sharp from 'sharp'
import * as T from 'three/webgpu'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { QuasiRayRenderer } from '../dist-sdk/index.js'
import { gpuTarget } from './gpu-target.mjs'

const rigid=process.argv.includes('--rigid')
const output=rigid?'artifacts/scans-rigid':'artifacts/scans'
const width=640,height=432,tileW=300,tileH=202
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

function fixture(subject) {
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
  const y=size.y*k*.48
  camera.position.set(1.35,y+1.02,3.38)
  camera.lookAt(0,y,0)
  return {scene,key,camera,pivot,dispose(){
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
  const gpu=await gpuTarget(width,height,{timestamps:false})
  globalThis.self.URL=URL
  const renderer=gpu.newRenderer()
  const rows=[],tiles=[]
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
    for(const [index,path] of files.entries()){
      const f=fixture(await model(path))
      if(!gi){
        camera=f.camera
        gi=new QuasiRayRenderer(renderer,f.scene,camera,{
          lighting:'dynamic',quality:'high',hdri:'studio',hdriExposure:.2,autoExposure:false,proxyBudget:4096,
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
        tiles.push({input:image,left:tileW*(index%5),top:tileH*Math.floor(index/5)})
      }
    }
    assert.deepEqual(gpu.errors,[])
  } finally {
    gi?.dispose()
    previous?.dispose()
    renderer.dispose()
    gpu.dispose()
  }
  if(disk){
    await mkdir('artifacts',{recursive:true})
    await sharp({create:{width:tileW*5,height:tileH*Math.ceil(files.length/5),channels:3,background:'black'}})
      .composite(tiles).webp({quality:93}).toFile(output+'.webp')
    await writeFile(output+'.json',JSON.stringify({adapter:gpu.adapter,frames:count,rows},null,2)+'\n')
  }
  console.log('Passed',rows.length,'glTF assets in',count,'frames')
}
run().then(()=>process.exit(0),e=>{console.error(e);process.exit(1)})
