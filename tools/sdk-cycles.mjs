// Optional independent Cycles comparison. Generate six denoised references
// once, then repeat any number of live and static SDK runs against them.
// The same transforms feed both engines. No frame sequences are saved.
import * as T from 'three/webgpu'
import {transportRoom,roomView,roomLights,contactStage,crossingLights} from './transport-room.mjs'
import {spawn} from 'node:child_process'
import {once} from 'node:events'
import fs from 'node:fs'
import {resolve} from 'node:path'
import {createHash} from 'node:crypto'
import {createInterface} from 'node:readline'
import assert from 'node:assert/strict'
import sharp from 'sharp'
import {pathToFileURL} from 'node:url'
import {scenes} from './load-showcase.mjs'
import {gpuTarget} from './gpu-target.mjs'
import {receiverPattern,contactBand} from './light-response.mjs'
import {localDrift,settlingTrace} from './measure-replay.mjs'
const s=await scenes(),w=960,h=540
const poses=[6,18,27,35,51,70]
const name=process.argv[2]||'open',generate=process.argv.includes('--generate')
const startup=process.argv.includes('--startup')
const settle=process.argv.includes('--settle')
assert(!settle||startup,'Use --settle with --startup')
const poseArg=process.argv.find(arg=>arg.startsWith('--pose='))
const pose=poseArg?Number(poseArg.slice(7)):poses[0]
assert(!poseArg||startup,'Choose --pose only with --startup')
assert(!startup||(!generate&&poses.includes(pose)),'Use --startup with an existing reference pose from '+poses.join(', '))
const rigid=process.argv.includes('--rigid')
const sdk=process.env.QUASIRAY_REFERENCE
const compare=process.env.REPLAY_LABEL||(sdk?'reference':'candidate')
assert(/^[a-zA-Z0-9_-]+$/.test(compare)&&['open','wide','gallery','room','contact','crossing'].includes(name))
const room=name==='room',crossing=name==='crossing',contact=name==='contact'||crossing
const automatic=process.argv.includes('--auto-motion')
assert(!automatic||(name==='contact'&&!startup),'Automatic object motion requires the moving contact scene')
const world=contact?contactStage():room?transportRoom():s.makeCourt()
const space=room||contact?null:new s.Space(world)
const balls=crossing?crossingLights(world,s.ballRadius):contact?null:
  room?roomLights(world,s.ballRadius):new s.LightBalls(space)
const studio=process.argv.includes('--studio-hdri')
const exposure=studio ? .2 : name==='contact'?s.courtLooks.daylight.exposure:s.duskExposure
const {angle,elevation,power}=s.courtLooks.dusk
if(name==='contact')s.lightCourt(world,'daylight',298,52,65)
else s.lightCourt(world,'dusk',angle,elevation,power)
// The same luminous rectangle as the moving scan rig, held above
// the subjects to isolate their changing visibility and bounce.
const panel=process.argv.includes('--area-key')?new T.RectAreaLight(0xfff3da,6,1.8,1.3):null
if(panel){
  panel.position.set(-1.9,2.85,1.7)
  panel.lookAt(0,.5,0)
  world.scene.add(panel)
}
const cam=new T.PerspectiveCamera(40,w/h,.035,100),target=new T.Vector3()
s.fitView(cam,w/h);s.openingView(cam,target)
if(contact){cam.position.set(.45,2.3,5.8);cam.lookAt(0,.64,.3)}
else if(room){roomView(cam,target);balls.reset()}else s.seedCourt(balls,cam,target)
if(name==='wide'){cam.position.set(2.18,1.94,6.72);cam.lookAt(.6,2.19,-3.5)}
if(name==='gallery'){cam.position.set(-1.3,1.42,5.18);cam.lookAt(1.05,1.18,.17)}
cam.updateMatrixWorld(true);world.scene.updateMatrixWorld(true)
// Share the exact radiance samples. A concentrated environment uses
// different indirect proposals from the broad daylight hemisphere.
const hdri=studio?(await import('../src/experiments/hdriEnvMap.ts')).buildProceduralHdri('studio'):s.skyMap()
const out='artifacts/cycles/'+name+(studio?'-studio':'') + (panel?'-key':'')
fs.mkdirSync(out,{recursive:true})
const pack=a=>Buffer.from(a.buffer,a.byteOffset,a.byteLength).toString('base64')
const surfaces=[],meshes=[],states=[],path=[]
world.scene.traverseVisible(o=>{
 if(!o.isMesh)return
 meshes.push(o)
 const g=o.geometry,m=o.material
 assert(!Array.isArray(m)&&!m.map&&!m.metalness)
 const P=g.attributes.position.array,N=g.attributes.normal.array,F=g.index?Uint32Array.from(g.index.array):Uint32Array.from({length:P.length/3},(_,i)=>i)
 surfaces.push({P:pack(P),N:pack(N),F:pack(F),base:m.color.toArray(),rough:m.roughness,model:o.matrixWorld.toArray(),
 trans:m.transmission||0,ior:m.ior,dye:m.attenuationColor?.toArray(),absorption:m.attenuationDistance})
})
const sources=balls?.balls??[]
const start=sources.map(b=>b.lamp.position.clone())
for(let frame=0;frame<=poses.at(-1);frame++){
 balls?.advance(.5/60)
 world.pose?.(frame)
 path.push(sources.map(b=>b.lamp.position.clone()))
 if(poses.includes(frame))states.push({frame,
  ...(contact?{models:meshes.map(o=>o.matrixWorld.toArray())}:{}),cam:cam.matrixWorld.toArray(),fov:cam.fov,vp:cam.projectionMatrix.clone().multiply(cam.matrixWorldInverse).toArray(),
  lamps:sources.map(({lamp:l})=>({pos:l.position.toArray(),power:l.intensity,radius:l.userData.shadowRadius,color:l.color.toArray()}))})
}
world.pose?.(-1)
const light=world.sun
const info={width:w,height:h,reference:128,states,surfaces,exposure,
 sky:{width:hdri.width,height:hdri.height,buffer:pack(hdri.rgba16f)},
 panel:panel&&{matrix:panel.matrixWorld.toArray(),width:panel.width,height:panel.height,
   color:panel.color.toArray(),radiance:panel.intensity},
 sun:{dir:light.position.clone().normalize().toArray(),color:light.color.toArray(),power:light.intensity,radius:light.userData.shadowRadius}}
const script='tools/cycles-reference.py'
const digest=createHash('sha256').update(JSON.stringify(info)).update(fs.readFileSync(script)).digest('hex')
const checksum=file=>createHash('sha256').update(fs.readFileSync(file)).digest('hex')
const hashes=()=>poses.map(frame=>checksum(out+'/cycles-'+frame+'.png'))
const manifest=out+'/reference.json'
if(generate){
 const device=process.env.CYCLES_DEVICE||'CPU'
 const threads=Number(process.env.CYCLES_THREADS||0)
 assert(Number.isSafeInteger(threads)&&threads>=0&&threads<=1024)
 const dump=JSON.stringify({...info,output:resolve(out),device})
 const child=spawn(process.env.BLENDER_EXE||'blender',['--background','--factory-startup','--disable-autoexec','--threads',String(threads),'--python-exit-code','4','--python',script],{windowsHide:true,stdio:['pipe','pipe','pipe']})
 const done=once(child,'close')
 const lines=[],errors=[]
 child.stdin.on('error',e=>console.error(e.message))
 let count=0
 for(const stream of [child.stdout,child.stderr])createInterface({input:stream}).on('line',l=>{
   if(l.startsWith('FRAME')){count++;console.log(l)}else{
     if(errors.length<4&&/error|exception|failed/i.test(l))errors.push(l.slice(-480))
     lines.push(l.slice(-360));if(lines.length>14)lines.shift()}
 })
 child.stdin.end(dump+'\n')
 if((await done)[0]!==0||count!==poses.length){console.error([...errors,...lines].join('\n'));process.exit(1)}
 fs.writeFileSync(manifest,JSON.stringify({digest,device,images:hashes(),samples:info.reference},null,2))
 process.exit(0)
}
assert(fs.existsSync(manifest),'Generate the Cycles reference for '+name+' first with --generate')
const reference=JSON.parse(fs.readFileSync(manifest,'utf8'))
assert.equal(reference.digest,digest,'Scene or reference renderer changed. Run --generate again.')
assert.deepEqual(reference.images,hashes(),'Reference images changed. Run --generate again.')
const entry=sdk||'dist-sdk/index.js'
const {QuasiRayRenderer}=await import(pathToFileURL(entry).href)
const gpu=await gpuTarget(w,h),renderer=gpu.newRenderer()
function set(p,frame=-1){
 world.pose?.(frame)
 p.forEach((pos,i)=>{sources[i].lamp.position.copy(pos);sources[i].lamp.updateMatrixWorld(true)})
}
// Upload the reference pose itself. Resetting the display history after
// a moving sequence would leave other GPU state already populated.
if(startup)set(path[pose],pose)
else set(start)
const gi=new QuasiRayRenderer(renderer,world.scene,cam,{lighting:'dynamic',quality:'ultra',autoExposure:false,hdri,hdriExposure:exposure,dynamicObjects:[...world.objects.values(),...(rigid?[world.shell]:[])]})
const draw=async n=>{for(let i=0;i<n;i++)await gpu.renderFrame(gi)}
const rows=[]
let previous
const prefix=(rigid?'mobile-':'fixed-')+(automatic?'auto-':'')

// Evaluate the stationary receiver separately. Silhouette motion can
// dominate a whole-image lighting score. Keep only visible ground pixels
// with a two-pixel margin and compare identical locations between poses.
// Score the remaining band adjacent to another object separately.
async function groundMask(){
 const engine=gi.engine
 const texture=engine.worldPos32Pair[1-engine.gbufPing]
 assert(texture.width===w && texture.height===h && texture.format==='rgba32float')
 const device=gpu.device
 const read=device.createBuffer({size:w*h*16,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ})
 try{
   const cmd=device.createCommandEncoder()
   cmd.copyTextureToBuffer({texture},{buffer:read,bytesPerRow:w*16},[w,h])
   device.queue.submit([cmd.finish()])
   await read.mapAsync(GPUMapMode.READ)
   const positions=new Float32Array(read.getMappedRange())
   const floor=p=>positions[4*p+3]>.5&&Math.abs(positions[4*p+1])<.0005
   const mask=new Uint8Array(w*h)
   const adjacent=(p,q)=>positions[4*q+3]>.5 && positions[4*q+3]%1!==positions[4*p+3]%1
   for(let y=2;y<h-2;y++)for(let x=2;x<w-2;x++){
     const p=x+y*w
     if(!floor(p))continue
     if(floor(p-2)&&floor(p+2)&&floor(p-2*w)&&floor(p+2*w))mask[p]=1
     else if(adjacent(p,p-2)||adjacent(p,p+2)||adjacent(p,p-2*w)||adjacent(p,p+2*w))mask[p]=2
   }
   return mask
 }finally{read.destroy()}
}

// Use the same transmission threshold as the native glass pass. Read the
// raster winner so an object hidden behind an opaque surface is excluded.
async function glassMask(){
 const engine=gi.engine
 if(!engine.hasTransmissive)return null
 const texture=engine.cachedGbufRefs[4]
 assert(texture.width===w && texture.height===h && texture.format==='rgba16float')
 const device=gpu.device
 const read=device.createBuffer({size:w*h*8,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ})
 try{
   const cmd=device.createCommandEncoder()
   cmd.copyTextureToBuffer({texture},{buffer:read,bytesPerRow:w*8},[w,h])
   device.queue.submit([cmd.finish()])
   await read.mapAsync(GPUMapMode.READ)
   const material=new Uint16Array(read.getMappedRange())
   const mask=new Uint8Array(w*h)
   for(let p=0;p<mask.length;p++)mask[p]=T.DataUtils.fromHalfFloat(material[p*4])>.05
   return mask
 }finally{read.destroy()}
}

async function readColor() {
 const rgb=await gpu.pixels()
 if(gpu.bgra)for(let i=0;i<rgb.length;i+=4){const v=rgb[i];rgb[i]=rgb[i+2];rgb[i+2]=v}
 return rgb
}
async function score(index,mode,frame) {
 const rgb=await readColor()
 const ref=await sharp(out+'/cycles-'+index+'.png').removeAlpha().raw().toBuffer()
 if(process.argv.includes('--preview') && (startup?frame===1||frame===64:index===35||index===70)){
   await sharp(rgb,{raw:{width:w,height:h,channels:4}}).removeAlpha().png()
     .toFile(out+'/'+prefix+compare+'-'+mode+index+(startup?'-'+frame:'')+'.png')
 }
 assert.equal(ref.length,w*h*3)
 // A Cycles point light is invisible on camera rays. Exclude the emitter
 // and a conservative boundary from both engines, including edge scores.
 const ballsMask=path[index].map(p=>{
  const uv=p.clone().project(cam)
  const r=1.4*s.ballRadius*cam.projectionMatrix.elements[5]*h/(-2*p.clone().applyMatrix4(cam.matrixWorldInverse).z)+4
  return [(uv.x+1)*w*.5,(1-uv.y)*h*.5,r*r]
 })
 // Compare the *change* in illumination between poses as well. Constant
 // material or exposure errors are otherwise liable to hide lag.
 const floor=contact?await groundMask():null
  const glass=await glassMask()
  let nGlass=0,sumGlass=0,squareGlass=0,sharedGlass=0,errorGlass=0
 // At 540p the first two pixels are already scored in rim. Extend
 // out to about 16 pixels, keeping the outer transition separate.
 const band=contact?contactBand(floor,w,h,14):null
 let nBand=0,sumBand=0,squareBand=0,biasBand=0,sharedBand=0,errorBand=0
 const residual=contact?new Float32Array(w*h).fill(NaN):null
 let nGround=0,sumGround=0,errorGround=0,sharedGround=0,nRim=0,sumRim=0
 if(startup||previous?.mode!==mode)previous=undefined
 const clear=(x,y,mask)=>!mask.some(([cx,cy,r])=>(x-cx)**2+(y-cy)**2<r)
 let n=0,m=0,q=0,bias=[0,0,0],nWall=0,mWall=0,nSlope=0,edge=0
 let change=0,signal=0,count=0,dot=0,power=0
 for(let y=2;y<h-2;y++)for(let x=2;x<w-2;x++){
  if(!clear(x,y,ballsMask))continue
  const shared=previous&&clear(x,y,previous.ballsMask)
  const p=x+y*w
  let signed=0
  for(let c=0;c<3;c++){
    const a=p*4+c,b=p*3+c
    const d=rgb[a]-ref[b]
    m+=Math.abs(d);q+=d*d;n++;bias[c]+=d
    if(glass?.[p]){sumGlass+=Math.abs(d);squareGlass+=d*d;nGlass++}
    if(floor?.[p]===1){sumGround+=Math.abs(d);nGround++;signed+=d}
    if(floor?.[p]===2){sumRim+=Math.abs(d);nRim++}
    if(band?.[p]){sumBand+=Math.abs(d);squareBand+=d*d;biasBand+=d;nBand++}
    if(shared){
      const observed=rgb[a]-previous.rgb[a],target=ref[b]-previous.ref[b]
      change+=Math.abs(observed-target);signal+=Math.abs(target);count++
      if(glass?.[p]&&previous.glass?.[p]){errorGlass+=Math.abs(observed-target);sharedGlass++}
      if(floor?.[p]===1&&previous.floor[p]===1){
        const error=Math.abs(observed-target)
        errorGround+=error;sharedGround++
        // Use the union to capture both arrival and departure. The
        // receiver must be visible and outside the rim in both poses.
        if(band[p]||previous.band[p]){errorBand+=error;sharedBand++}
      }
      dot+=observed*target;power+=target*target
    }
    if(y<h*.36){nWall++;mWall+=Math.abs(d)}
    for(const off of [1,w]){
      const diff=(rgb[a+4*off]-rgb[a-4*off]-ref[b+3*off]+ref[b-3*off])*.5
      edge+=diff*diff;nSlope++
    }
  }
  if(floor?.[p]===1)residual[p]=signed/3
 }
 assert(n>0&&nWall>0)
 const motion=count?{change:change/count,signal:signal/count,response:dot/Math.max(1,power)}:null
 rows.push({index,mode,frame,mae:m/n,rmse:Math.sqrt(q/n),upper:mWall/nWall,bias:bias.map(v=>v*3/n),slope:Math.sqrt(edge/nSlope),motion})
  if(nGlass){
    rows.at(-1).glass={pixels:nGlass/3,mae:sumGlass/nGlass,rms:Math.sqrt(squareGlass/nGlass)}
    if(sharedGlass)motion.glassChange=errorGlass/sharedGlass
  }
 if(contact){
   assert(nGround>1000&&nRim>0&&(!previous||sharedGround>1000))
   rows.at(-1).rim={pixels:nRim/3,mae:sumRim/nRim}
   assert(nBand>0&&(!previous||sharedBand>0))
   rows.at(-1).band={pixels:nBand/3,mae:sumBand/nBand,rms:Math.sqrt(squareBand/nBand),bias:biasBand/nBand}
   if(previous)motion.bandChange=errorBand/sharedBand
   const pattern=receiverPattern(residual,w,h,gi.engine.scaleDiv)
   assert(pattern.count>0)
   rows.at(-1).floor={pixels:nGround/3,mae:sumGround/nGround,pattern}
   if(previous)motion.floorChange=errorGround/sharedGround
 }
 if(!startup)previous={mode,rgb,ref,ballsMask,floor,band,glass}
 return rgb
}
async function opening(){
 // Retain only these seven checkpoints until the last draw completes.
 // Keep the full-frame convergence metric separate from the masked
 // error against Cycles. Drift alone cannot detect a stable bias.
 const checkpoints=[1,2,4,6,12,24,64]
 const trace=settle?settlingTrace(w,h):null
 const pixels=[]
 let count=0
 gi.notifyLightChanged()
 for(const frame of checkpoints){
  if(trace){
    while(count+1<frame){
      await draw(1)
      trace.push(await readColor())
      count++
    }
  }
  await draw(frame-count)
  count=frame
  const color=await score(pose,'startup',frame)
  trace?.push(color)
  pixels.push(color)
 }
 assert.deepEqual(gpu.errors,[])
 for(const [i,row] of rows.entries()){
  row.drift=localDrift(pixels[i],pixels.at(-1),w,h)
  console.log(JSON.stringify({name,pose,frame:row.frame,mae:row.mae,glass:row.glass?.mae,
    slope:row.slope,meanDrift:row.drift.mean,maxBlock:row.drift.maxBlock,over12:row.drift.over12}))
 }
 const settling=trace?.summary()
 if(settling)console.log('Settling',JSON.stringify(settling))
 fs.writeFileSync(out+'/'+prefix+compare+'-startup-'+pose+'.json',
   JSON.stringify({name,rigid,studio,areaKey:!!panel,adapter:gpu.adapter,sdk:checksum(entry),reference,rows,settling},null,2))
}
async function motionReplay(){
 gi.notifyLightChanged();gi.resetHistory();await draw(39)
 for(let i=0;i<path.length;i++){
  set(path[i],i)
  if(!automatic)gi.notifyLightGliding()
  await draw(1)
  if(poses.includes(i))await score(i,'live')
 }
 for(const i of poses){
  set(path[i],i);gi.notifyLightChanged();gi.resetHistory();await draw(64);await score(i,'held')
 }
 assert.deepEqual(gpu.errors,[])
 fs.writeFileSync(out+'/'+prefix+compare+'.json',JSON.stringify({name,rigid,automatic,studio,areaKey:!!panel,adapter:gpu.adapter,sdk:checksum(entry),reference,rows},null,2))
 for(const mode of ['live','held']){
  const matches=rows.filter(r=>r.mode===mode)
  const get=fn=>+(matches.reduce((sum,r)=>sum+fn(r),0)/matches.length).toFixed(3)
  const transitions=matches.slice(1).map(r=>r.motion)
  const glassViews=matches.filter(r=>r.glass),glassPairs=transitions.filter(v=>v.glassChange!=null)
  const avg=k=>+(transitions.reduce((sum,v)=>sum+v[k],0)/transitions.length).toFixed(4)
  console.log(JSON.stringify({name,rigid,automatic,studio,areaKey:!!panel,compare,mode,mae:get(r=>r.mae),upper:get(r=>r.upper),
    ...(glassViews.length?{glassMae:+(glassViews.reduce((sum,r)=>sum+r.glass.mae,0)/glassViews.length).toFixed(4)}:{}),
    ...(glassPairs.length?{glassChange:+(glassPairs.reduce((sum,v)=>sum+v.glassChange,0)/glassPairs.length).toFixed(4)}:{}),
    rms:get(r=>r.rmse),slope:get(r=>r.slope),bias:[0,1,2].map(i=>get(r=>r.bias[i])),
    ...(contact?{ground:get(r=>r.floor.mae),floorPattern:get(r=>r.floor.pattern.rms),rim:get(r=>r.rim.mae),groundChange:avg('floorChange'),
      band:get(r=>r.band.mae),bandRms:get(r=>r.band.rms),bandBias:get(r=>r.band.bias),bandChange:avg('bandChange')}:{}),
    change:avg('change'),signal:avg('signal'),response:avg('response')}))
 }
}
try{
 await gi.init()
 if(startup)await opening()
 else await motionReplay()
}finally{gi.dispose();renderer.dispose();balls?.dispose();space?.dispose();world.dispose();gpu.dispose()}
process.exit(0)
