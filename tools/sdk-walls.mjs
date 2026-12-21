// Measure fluctuations in a fixed view of distant walls or horizontal
// receivers. Require the center and corners to lie on the same surface.
import {phase,compareHeld,compareSweep,comparePath,fmt} from './light-response.mjs'
import * as T from 'three/webgpu'
import {transportRoom,roomView,roomLights} from './transport-room.mjs'
import {scenes} from './load-showcase.mjs'
import {gpuTarget} from './gpu-target.mjs'
import {mkdirSync,writeFileSync} from 'node:fs'
import {pathToFileURL} from 'node:url'
import {createCanvas,ImageData} from '@napi-rs/canvas'
import assert from 'node:assert/strict'

const sdk=process.env.QUASIRAY_REFERENCE
const {QuasiRayRenderer}=await import(sdk?pathToFileURL(sdk).href:'../dist-sdk/index.js')
const w=process.argv.includes('--1080')?1920:1280,h=w*9/16
const tier=process.argv.includes('--high')?'high':'ultra'
const steps=Number(process.env.REPLAY_FRAMES||72)
assert(Number.isSafeInteger(steps)&&steps>=3&&steps<=900)
const staggered=process.argv.includes('--staggered')
const room=staggered||process.argv.includes('--room'),rigid=process.argv.includes('--rigid')
const floor=process.argv.includes('--floor')
const view=staggered?'staggered':room?'room':process.argv.includes('--wide')?'wide':'opening'
const id=process.env.WALL_ID||view+(rigid?'-rigid':'')+(floor?'-floor':'')
assert(/^[a-z0-9_-]+$/i.test(id))
const dir='artifacts/walls/'+id
const s=await scenes()
const wide=process.argv.includes('--wide')
assert(!(wide&&room),'Choose a single camera view')
const repeat=process.argv.includes('--repeat')
const sweep=process.argv.includes('--sweep')
const matched=process.argv.includes('--matched-samples')
const align=matched||sweep||process.argv.includes('--checkpoints')
if(align)assert(steps>=30,'Use at least 30 frames for the hold comparisons')
if(sweep)assert(steps<=180,'Use at most 180 frames for a complete hold sweep')
const looks=['dusk','daylight'].filter(l=>process.argv.includes('--'+l))
if(!looks.length)looks.push('dusk','daylight')
function patches(world,camera){
  const ray=new T.Raycaster(),screen=new T.Vector2()
  world.scene.updateMatrixWorld(true)
  function hit(x,y){
    ray.setFromCamera(screen.set(2*(x+.5)/w-1,1-2*(y+.5)/h),camera)
    return ray.intersectObjects(world.scene.children,true)[0]
  }
  const patches=[]
  for(let y=6;y<(floor?h-6:h*.55);y+=12)for(let x=6;x<w-6;x+=12){
    const a=hit(x,y)
    if(!a||(!floor&&a.distance<7)||!a.face)continue
    const normal=a.face.normal.clone().applyNormalMatrix(new T.Matrix3().getNormalMatrix(a.object.matrixWorld))
    if(floor?normal.y<.997:Math.abs(normal.y)>.08)continue
    if(![[-4,-4],[4,-4],[-4,4],[4,4]].every(([dx,dy])=>{
      const b=hit(x+dx,y+dy)
      return b?.object===a.object&&b.face.normal.dot(a.face.normal)>.998&&Math.abs(b.distance-a.distance)<.24
    }))continue
    patches.push([x,y,a.point,normal])
  }
  assert(patches.length>50)
  return patches
}
function sample(data,areas){
  const values=new Float32Array(areas.length*3)
  for(let k=0;k<areas.length;k++){
    const [x,y]=areas[k]
    for(let j=-3;j<=3;j++)for(let i=-3;i<=3;i++){
      const p=(x+i+(y+j)*w)*4
      for(let c=0;c<3;c++)values[3*k+c]+=data[p+c]/49
    }
  }
  return values
}
async function run(){
  const gpu=await gpuTarget(w,h)
  const renderer=gpu.newRenderer(),camera=new T.PerspectiveCamera(40,w/h,.035,100),target=new T.Vector3()
  const world=room?transportRoom():s.makeCourt(),space=room?null:new s.Space(world)
  const radius=staggered ? .105 : s.ballRadius
  const dt=(staggered ? .78 : .5)/60
  const balls=room?roomLights(world,radius):new s.LightBalls(space)
  if(staggered){
    // Thin, overlapping blockers on the low lamps' path to the floor.
    for(let j=0;j<5;j++){
      const height=.28+.16*j
      const block=new T.Mesh(new T.BoxGeometry(.24,height,.36),
        new T.MeshStandardMaterial({color:j%2?0x2a645a:0xbb8a4c,roughness:.48}))
      block.position.set(-.9+.47*j,height/2,-.48+.17*j)
      block.rotation.y=.28*j
      world.shell.add(block)
    }
  }
  const roots=[...world.objects.values()]
  if(rigid)roots.push(world.shell)
  s.fitView(camera,w/h)
  function reset(){
    if(staggered){
      camera.position.set(-2.8,1.38,4.9)
      target.set(-.15,.68,-.34)
      camera.lookAt(target);camera.updateMatrixWorld()
      balls.reset()
      for(const {lamp} of balls.balls)lamp.intensity*=.67
      return
    }
    if(room){roomView(camera,target);balls.reset();return}
    s.openingView(camera,target)
    s.seedCourt(balls,camera,target)
    if(wide){camera.position.set(2.18,1.94,6.72);camera.lookAt(.6,2.19,-3.5);camera.updateMatrixWorld()}
  }
  reset()
  const surfaces=patches(world,camera)
  // A moving, visible light crossing a wall is a real silhouette. Reject
  // the projected path and bloom pad for the entire comparison.
  const path=[]
  for(let i=0;i<=steps;i++){
    for(const ball of balls.balls){
      const p=ball.lamp.position.clone().project(camera)
      const z=-ball.lamp.position.clone().applyMatrix4(camera.matrixWorldInverse).z
      const r=1.3*radius*camera.projectionMatrix.elements[5]*h/(2*z)
      path.push([(p.x+1)*w/2,(1-p.y)*h/2,r+20])
    }
    balls.advance(dt)
  }
  balls.clear()
  const visible=surfaces.filter(([x,y])=>path.every(([u,v,r])=>(x-u)**2+(y-v)**2>r*r))
  // Seeding uses the target and camera basis at the opening pose.
  reset()
  const gi=new QuasiRayRenderer(renderer,world.scene,camera,{lighting:'dynamic',quality:tier,autoExposure:false,hdri:s.skyMap(),hdriExposure:s.duskExposure,dynamicObjects:roots,bloom:{strength:.022},lensOptics:{vignette:.18}})
  const draw=async n=>{for(let i=0;i<n;i++)await gpu.renderFrame(gi)}
  const record=async()=>{await draw(1);return await gpu.pixels()}
  function save(pixels,name){
    if(!process.argv.includes('--preview'))return
    const data=new Uint8ClampedArray(pixels)
    if(gpu.bgra)for(let p=0;p<data.length;p+=4){const t=data[p];data[p]=data[p+2];data[p+2]=t}
    const canvas=createCanvas(w,h)
    canvas.getContext('2d').putImageData(new ImageData(data,w,h),0,0)
    writeFileSync(dir+'/'+name+'.png',canvas.toBuffer('image/png'))
  }
  try{
    await gi.init()
    mkdirSync(dir,{recursive:true})
    for(const look of looks){
      const areas=look==='dusk'?visible:surfaces
      if(look==='daylight')balls.clear()
      const {angle,elevation,power,exposure}=s.courtLooks[look]
      const sun=i=>s.lightCourt(world,look,angle+i*34/60,elevation,power)
      sun(0);gi.settings.hdriExposure=exposure
      gi.notifyLightChanged();gi.resetHistory()
      const startTick=gi.engine.frameIndex
      const warmup=24
      await draw(warmup)
      const held=[],live=[],poses=[]
      const pose=frame=>({frame,lights:balls.balls.map(b=>b.lamp.position.clone())})
      const setPose=anchor=>{
        if(look==='dusk')anchor.lights.forEach((p,j)=>{
          const light=balls.balls[j].lamp
          light.position.copy(p);light.updateMatrixWorld(true)
        })
        else sun(anchor.frame+1)
      }
      const origin=pose(-1)
      const times=new Set(Array.from({length:9},(_,i)=>5+Math.round((steps-14)*i/8)))
      for(let i=0;i<15;i++)held.push(sample(await record(),areas))
      const stats=gi.getStats()
      let peak=-1,frames=[],previous
      for(let i=0;i<steps;i++){
        if(look==='dusk')balls.advance(dt)
        else sun(i+1)
        if(align||repeat)poses.push(pose(i))
        gi.notifyLightGliding()
        const pixels=await record()
        live.push(sample(pixels,areas))
        if(i>=2){
          const step=phase(live.slice(-3),areas)
          if(step.max>peak){peak=step.max;frames=[previous,pixels]}
        }
        previous=pixels
      }
      const movement=live.at(-1).map((v,i)=>Math.abs(v-held.at(-1)[i]))
      const metrics={look,wide,room,staggered,rigid,floor,w,h,tier,areas:areas.length,steps,grid:stats.resolution.traceW,
        response:fmt(movement.reduce((a,b)=>a+b)/movement.length),
        held:phase(held,areas),live:phase(live,areas)}
      save(frames[0],look+'-peak');save(frames[1],look+'-next')
      save(previous,look+'-moving')
      gi.notifyLightChanged()
      await draw(30)
      const final=await gpu.pixels()
      save(final,look+'-held')
      const late=sample(final,areas)
      const error=late.map((v,i)=>Math.abs(v-live.at(-1)[i])).sort()
      metrics.stop={mean:fmt(error.reduce((a,b)=>a+b)/error.length),p99:fmt(error[Math.floor(.99*error.length)]),max:fmt(error.at(-1))}
      if(align){
        // Measure the worst transient independently. A large second
        // difference also occurs when an actual shadow boundary passes.
        const peakFrames=[metrics.live.frame-1,metrics.live.frame,metrics.live.frame+1]
        const framesToHold=sweep?poses.keys():new Set([...times,...peakFrames])
        for(const frame of framesToHold){
          const anchor=poses[frame]
          setPose(anchor)
          gi.notifyLightChanged()
          gi.resetHistory()
          if(matched){
            // Diagnostic only. Start every independent hold at the same
            // point in the R2 sequence. Leave the live run untouched.
            assert(Number.isSafeInteger(gi.engine.frameIndex))
            gi.engine.frameIndex=0
          }
          await draw(48)
          anchor.control=sample(await gpu.pixels(),areas)
          await draw(16)
          anchor.target=sample(await gpu.pixels(),areas)
        }
        metrics.checkpoints={...compareHeld(live,Array.from(times,frame=>poses[frame])),matched}
        const j=3*areas.findIndex(([x,y])=>x===metrics.live.xy[0]&&y===metrics.live.xy[1])
        const excess=[0,1,2].map(c=>{
          const [a,b,d]=peakFrames.map(frame=>live[frame][j+c]-poses[frame].target[j+c])
          return Math.abs(b-(a+d)*.5)
        })
        metrics.checkpoints.peakResidual=fmt(Math.max(...excess))
        if(sweep){
          metrics.sweep=compareSweep(live,poses,areas)
        }
      }
      assert(metrics.response>Math.max(.1,metrics.held.mean*5),'The receivers did not respond to the moving light')
      if(look==='daylight'){
        // A moving shadow edge can produce a legitimate large signal. Keep
        // the complete score and independently check sun visibility around
        // the peak with CPU rays against the original meshes.
        const [x,y]=metrics.live.xy
        const [,,p,n]=areas.find(a=>a[0]===x&&a[1]===y)
        const ray=new T.Raycaster()
        const visibility=[]
        for(let j=Math.max(0,metrics.live.frame-4);j<=Math.min(steps-1,metrics.live.frame+4);j++){
          sun(j+1)
          ray.set(p.clone().addScaledVector(n,.002),world.sun.position.clone().normalize())
          const exposed=ray.ray.direction.dot(n)>0&&!ray.intersectObjects(world.scene.children,true).length
          visibility.push(exposed?1:0)
        }
        metrics.peakSunVisibility=visibility
      }
      if(repeat){
        // Changing the sequence index only on these diagnostic passes
        // keeps the original live sequence and all its holds untouched.
        const replay=async backwards=>{
          setPose(backwards?poses.at(-1):origin)
          gi.notifyLightChanged()
          gi.resetHistory()
          assert(Number.isSafeInteger(startTick)&&startTick>=0)
          gi.engine.frameIndex=startTick+37
          await draw(warmup+held.length)
          const other=[]
          for(let i=0;i<steps;i++){
            const index=backwards?steps-1-i:i
            setPose(poses[index])
            gi.notifyLightGliding()
            other[index]=sample(await record(),areas)
          }
          return comparePath(live,other,areas)
        }
        metrics.phase=await replay(false)
        metrics.back=await replay(true)
      }
      console.log(JSON.stringify(metrics))
      writeFileSync(dir+'/'+look+'.json',JSON.stringify(metrics,null,2)+'\n')
    }
    assert.deepEqual(gpu.errors,[])
  }finally{
    gi.dispose();renderer.dispose();balls.dispose();space?.dispose();world.dispose();gpu.dispose()
  }
}
run().then(()=>process.exit(0),e=>{console.error(String(e.stack||e).replace(/data:text\/javascript;base64,\S+/g,'scenes'));process.exit(1)})
