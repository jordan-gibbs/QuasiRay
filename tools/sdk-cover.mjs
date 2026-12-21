// Render the repository cover through the SDK. This is an offline still
// capture with a native ray grid and subpixel views. It is excluded from
// the interactive frame-time tests.
import assert from 'node:assert/strict'
import {mkdirSync} from 'node:fs'
import {createCanvas,ImageData,GlobalFonts} from '@napi-rs/canvas'
import * as T from 'three/webgpu'
import sharp from 'sharp'
import {QuasiRayRenderer,setLightSphere} from '../dist-sdk/index.js'
import {scenes} from './load-showcase.mjs'
import {gpuTarget} from './gpu-target.mjs'

const w=2240,h=1120
const n=3
const out='artifacts/cover'
async function run(){
  const s=await scenes(),gpu=await gpuTarget(w,h),renderer=gpu.newRenderer()
  const world=s.makeCourt()
  const glass=world.objects.get(8)
  const mid=new T.Box3().setFromObject(glass).getCenter(new T.Vector3())
  const angle=3.58,dir=new T.Vector3(Math.sin(angle),0,Math.cos(angle))
  const right=new T.Vector3(dir.z,0,-dir.x)
  const point=(x,y,z)=>mid.clone().addScaledVector(dir,z).addScaledVector(right,x).setY(y)
  const aim=point(-.80,mid.y+.05,0)
  const camera=new T.PerspectiveCamera(30,2,.035,100)
  camera.position.copy(aim).addScaledVector(dir,3.5)
  camera.position.y+=.225*3.5
  camera.lookAt(aim);camera.updateMatrixWorld()
  for(const [x,y,z,id] of [[-.86,.70,-.25,2],[.83,1.04,-.35,1]]){
    const {color,power}=s.ballColors[id]
    const lamp=new T.PointLight(color,power)
    lamp.position.copy(point(x,y,z))
    setLightSphere(lamp,s.ballRadius)
    world.scene.add(lamp)
  }
  s.lightCourt(world,'dusk',72,19,8)
  const gi=new QuasiRayRenderer(renderer,world.scene,camera,{
    lighting:'dynamic',quality:'ultra',hdri:s.skyMap(),hdriExposure:.064,autoExposure:false,
    dynamicObjects:[...world.objects.values()],bloom:{strength:.06},lensOptics:{vignette:.44}
  })
  try{
    await gi.init()
    gi.settings.halfResTrace=false
    gi.settings.dynamicMotionScale=false
    const accumulate=new Float32Array(w*h*3)
    const energy=Float32Array.from({length:256},(_,v)=>v*v)
    for(let j=0;j<n;j++)for(let i=0;i<n;i++){
      camera.setViewOffset(w,h,(i+.5)/n-.5,(j+.5)/n-.5,w,h)
      gi.resetHistory()
      for(let t=0;t<24;t++)await gpu.renderFrame(gi)
      const {traceW,traceH}=gi.getStats().resolution
      assert.deepEqual([traceW,traceH],[w,h])
      const p=await gpu.pixels()
      for(let k=0,r=0;k<p.length;k+=4){
        accumulate[r++]+=energy[p[k+(gpu.bgra?2:0)]]
        accumulate[r++]+=energy[p[k+1]]
        accumulate[r++]+=energy[p[k+(gpu.bgra?0:2)]]
      }
      console.log('Captured subpixel view',j*n+i+1,'of',n*n)
    }
    assert.deepEqual(gpu.errors,[])
    const rgb=Buffer.from(accumulate.map(x=>Math.round(Math.sqrt(x)/n)))
    mkdirSync(out,{recursive:true})
    assert(GlobalFonts.registerFromPath('src/fonts/google-sans-latin.woff2','QuasiSans'))
    for(const [file,width] of [['hero',w],['social-preview',1280]]){
      const height=width/2
      const canvas=createCanvas(width,height),ctx=canvas.getContext('2d')
      const data=await sharp(rgb,{raw:{width:w,height:h,channels:3}}).resize(width,height).ensureAlpha().raw().toBuffer()
      ctx.putImageData(new ImageData(new Uint8ClampedArray(data),width,height),0,0)
      ctx.fillStyle='#fff'
      function line(weight,size,tracking,txt,y){
        ctx.font=weight+' '+size*width+'px QuasiSans'
        ctx.letterSpacing=tracking*size*width+'px'
        ctx.fillText(txt,.065*width,y*height)
      }
      line(640,.083,-.065,'QuasiRay',.455)
      line(465,.026,-.025,'Ray tracing approximation',.57)
      line(465,.026,-.025,'in your browser',.6324)
      const info=await sharp(canvas.toBuffer('image/png')).removeAlpha().png({compressionLevel:9}).toFile(out+'/'+file+'.png')
      console.log(file,info.size)
      if(file==='social-preview')assert(info.size<1024*1024)
    }
  }finally{gi.dispose();world.dispose();renderer.dispose();gpu.dispose()}
}
run().then(()=>process.exit(0),e=>{console.error(String(e.stack||e).replace(/data:text\/javascript;base64,\S+/g,'scenes'));process.exit(1)})
