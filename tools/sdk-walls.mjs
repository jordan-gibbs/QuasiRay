// Use fixed views and measure the temporal curvature of the RGB signal on
// distant walls. Only keep samples well inside a single vertical surface.
import * as T from 'three/webgpu'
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
const id=process.env.WALL_ID||(process.argv.includes('--wide')?'wide':'opening')
assert(/^[a-z0-9_-]+$/i.test(id))
const dir='artifacts/walls/'+id
const s=await scenes()
const wide=process.argv.includes('--wide')
function patches(world,camera){
  const ray=new T.Raycaster(),screen=new T.Vector2()
  world.scene.updateMatrixWorld(true)
  function hit(x,y){
    ray.setFromCamera(screen.set(2*(x+.5)/w-1,1-2*(y+.5)/h),camera)
    return ray.intersectObjects(world.scene.children,true)[0]
  }
  const patches=[]
  for(let y=6;y<h*.55;y+=12)for(let x=6;x<w-6;x+=12){
    const a=hit(x,y)
    if(!a||a.distance<7||!a.face||Math.abs(a.face.normal.y)>.08)continue
    if(![[-4,-4],[4,-4],[-4,4],[4,4]].every(([dx,dy])=>{
      const b=hit(x+dx,y+dy)
      return b?.object===a.object&&b.face.normal.dot(a.face.normal)>.998&&Math.abs(b.distance-a.distance)<.24
    }))continue
    patches.push([x,y,a.point,a.face.normal.clone().transformDirection(a.object.matrixWorld)])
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
const fmt=x=>+x.toFixed(3)
function phase(frames,areas){
  let total=0,high=0,count=0,worst=[0,0,0]
  const maxes=new Float32Array(areas.length)
  for(let i=1;i<frames.length-1;i++){
    const [a,b,c]=[frames[i-1],frames[i],frames[i+1]]
    for(let k=0;k<areas.length;k++){
      let score=0
      for(let p=k*3;p<k*3+3;p++)score=Math.max(score,Math.abs(b[p]-.5*(a[p]+c[p])))
      total+=score;high+=Number(score>2);count++
      maxes[k]=Math.max(maxes[k],score)
      if(score>worst[0])worst=[score,i,k]
    }
  }
  const [peak,frame,id]=worst
  maxes.sort()
  return {mean:fmt(total/count),over2:high,patchP95:fmt(maxes[Math.floor(.95*maxes.length)]),max:fmt(peak),frame,xy:areas[id].slice(0,2)}
}
async function run(){
  const gpu=await gpuTarget(w,h)
  const renderer=gpu.newRenderer(),camera=new T.PerspectiveCamera(40,w/h,.035,100),target=new T.Vector3()
  const world=s.makeCourt(),space=new s.Space(world),balls=new s.LightBalls(space)
  s.fitView(camera,w/h);s.openingView(camera,target)
  s.seedCourt(balls,camera,target)
  if(wide){camera.position.set(2.18,1.94,6.72);camera.lookAt(.6,2.19,-3.5);camera.updateMatrixWorld()}
  const surfaces=patches(world,camera)
  // A moving, visible light crossing a wall is a real silhouette. Reject
  // the projected path and bloom pad for the entire comparison.
  const path=[]
  for(let i=0;i<=steps;i++){
    for(const ball of balls.balls){
      const p=ball.lamp.position.clone().project(camera)
      const z=-ball.lamp.position.clone().applyMatrix4(camera.matrixWorldInverse).z
      const r=1.3*s.ballRadius*camera.projectionMatrix.elements[5]*h/(2*z)
      path.push([(p.x+1)*w/2,(1-p.y)*h/2,r+20])
    }
    balls.advance(.5/60)
  }
  balls.clear()
  const visible=surfaces.filter(([x,y])=>path.every(([u,v,r])=>(x-u)**2+(y-v)**2>r*r))
  // Seeding uses the target and camera basis at the opening pose.
  s.openingView(camera,target)
  s.seedCourt(balls,camera,target)
  if(wide){camera.position.set(2.18,1.94,6.72);camera.lookAt(.6,2.19,-3.5);camera.updateMatrixWorld()}
  const gi=new QuasiRayRenderer(renderer,world.scene,camera,{lighting:'dynamic',quality:tier,autoExposure:false,hdri:s.skyMap(),hdriExposure:s.duskExposure,dynamicObjects:[...world.objects.values()],bloom:{strength:.022},lensOptics:{vignette:.18}})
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
    for(const look of ['dusk','daylight']){
      const areas=look==='dusk'?visible:surfaces
      if(look==='daylight')balls.clear()
      const {angle,elevation,power,exposure}=s.courtLooks[look]
      const sun=i=>s.lightCourt(world,look,angle+i*34/60,elevation,power)
      sun(0);gi.settings.hdriExposure=exposure
      gi.notifyLightChanged();gi.resetHistory()
      await draw(24)
      const held=[],live=[]
      for(let i=0;i<15;i++)held.push(sample(await record(),areas))
      const stats=gi.getStats()
      let peak=-1,frames=[],previous
      for(let i=0;i<steps;i++){
        if(look==='dusk')balls.advance(.5/60)
        else sun(i+1)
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
      const metrics={look,wide,w,h,tier,areas:areas.length,steps,grid:stats.resolution.traceW,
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
      assert(metrics.response>Math.max(.1,metrics.held.mean*5),'The walls did not respond to the moving light')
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
      console.log(JSON.stringify(metrics))
      writeFileSync(dir+'/'+look+'.json',JSON.stringify(metrics,null,2)+'\n')
    }
    assert.deepEqual(gpu.errors,[])
  }finally{
    gi.dispose();renderer.dispose();balls.dispose();space.dispose();world.dispose();gpu.dispose()
  }
}
run().then(()=>process.exit(0),e=>{console.error(String(e.stack||e).replace(/data:text\/javascript;base64,\S+/g,'scenes'));process.exit(1)})