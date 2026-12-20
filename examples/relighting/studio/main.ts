import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { Raycaster,Vector2 } from 'three/webgpu'
import { Display } from '../display'
import { FrameQueue,visibleFrames } from '../visibleFrames'
import { Space } from '../space'
import { ballColors,LightBalls } from '../lightBalls'
import { setupStudio,lightStudio,studioFill,focus } from './scene'
import { fitStudio,openStudio,dropStudio } from './motion'

const $=<T extends HTMLElement=HTMLElement>(id:string)=>document.getElementById(id) as T
const canvas=$<HTMLCanvasElement>('scene')
const progress=document.querySelector('progress')!
const direction=$<HTMLInputElement>('direction'),power=$<HTMLInputElement>('power')
const pause=$<HTMLButtonElement>('pause'),clear=$<HTMLButtonElement>('clear')
const playIcon='<svg viewBox="0 0 24 24"><path d="M8 5v14l11-7z"/></svg>'
const pauseIcon='<svg viewBox="0 0 24 24"><path d="M8 5v14m8-14v14"/></svg>'
const gels=[
  {name:'White',color:0xffffff},{name:'Amber',color:0xffb15d},
  {name:'Rose',color:0xff5085},{name:'Violet',color:0xa780ff},
  {name:'Sky blue',color:0x55ccff},{name:'Mint',color:0x5affbc},
]

let failed=false
function fail(error:unknown){
  if(failed)return
  failed=true
  console.error(error)
  $('controls').hidden=true
  $('loading').hidden=false
  progress.hidden=true
  $('step').textContent=error instanceof Error?error.message:String(error)
  $('retry').hidden=false
}
$('retry').onclick=()=>location.reload()

async function main(){
  if(!navigator.gpu)throw Error('This studio needs WebGPU. Try a recent Chrome or Edge with hardware acceleration enabled.')
  const world=await setupStudio(n=>{
    $('step').textContent='Loading fruit and board · '+n+' / 4'
    progress.value=n
  })
  const space=new Space(world),balls=new LightBalls(space)
  const display=new Display(canvas),camera=display.camera
  const orbit=new OrbitControls(camera,canvas)
  orbit.enableDamping=true
  orbit.dampingFactor=.17
  orbit.rotateSpeed=.62
  orbit.zoomSpeed=.7
  orbit.minDistance=3.4
  orbit.maxDistance=12
  orbit.minPolarAngle=.09
  orbit.maxPolarAngle=Math.PI*.468
  orbit.maxTargetRadius=1.65
  orbit.cursor.fromArray(focus)
  function fit(){
    fitStudio(camera,innerWidth/Math.max(innerHeight,1))
  }
  function home(){
    fit()
    orbit.enableDamping=false
    orbit.update()
    openStudio(camera,orbit.target)
    orbit.update()
    orbit.enableDamping=true
  }
  home()
  addEventListener('resize',fit)
  let drops=false,spin=false,angle=+direction.value,gel=0,tint=1
  const updateLight=()=>{
    lightStudio(world,angle,drops?.105:+power.value/100,drops?0xfffaff:gels[gel].color)
    direction.setAttribute('aria-valuetext',Math.round(angle)+' degrees')
    power.setAttribute('aria-valuetext',power.value+' percent')
    document.body.classList.toggle('dim',drops||+power.value<22)
  }
  updateLight()
  $('step').textContent='Preparing QuasiRay…'
  progress.value=5
  await display.init(world,fail,studioFill())
  if(failed)return
  const gi=display.gi
  gi.settings.hdriExposure=.64
  $('step').textContent='Lighting the studio…'
  progress.value=6
  for(let i=0;i<6;i++){
    display.draw()
    await display.flush()
    if(failed)return
    if(i===0)progress.value=7
  }
  const setSpin=(active:boolean)=>{
    spin=active
    $('turn').innerHTML=spin?pauseIcon:playIcon
    $('turn').setAttribute('aria-pressed',String(spin))
    $('turn').title=spin?'Pause rotation':'Rotate light'
    $('turn').setAttribute('aria-label',$('turn').title)
  }
  function status(){
    pause.disabled=clear.disabled=!balls.count
    pause.innerHTML=balls.paused?playIcon:pauseIcon
    pause.title=balls.paused?'Resume balls':'Pause balls'
    pause.setAttribute('aria-label',pause.title)
    const touch=matchMedia('(pointer: coarse)').matches
    $('hint').textContent=drops?'Tap to drop a light · Drag to orbit':'Drag to orbit · '+(touch?'Pinch':'Scroll')+' to zoom'
  }
  function swatches(){
    const list=drops?ballColors:gels
    $('colors').replaceChildren(...list.map(({name,color},i)=>{
      const b=document.createElement('button')
      b.title=name
      b.setAttribute('aria-label',name)
      b.setAttribute('aria-pressed',String(i===(drops?tint:gel)))
      b.style.setProperty('--tone','#'+color.toString(16).padStart(6,'0'))
      b.append(document.createElement('i'))
      b.onclick=()=>{
        if(drops)tint=i
        else{gel=i;updateLight();gi.notifyLightChanged()}
        for(const other of $('colors').children)other.setAttribute('aria-pressed',String(other===b))
      }
      return b
    }))
  }
  function trio(){
    dropStudio(balls,camera,orbit.target)
    gi.notifyLightChanged()
    status()
  }
  function mode(next:boolean){
    drops=next
    setSpin(false)
    balls.clear()
    $('lampTools').hidden=drops
    $('ballTools').hidden=!drops
    $('light').setAttribute('aria-pressed',String(!drops))
    $('balls').setAttribute('aria-pressed',String(drops))
    canvas.classList.toggle('drop',drops)
    gi.settings.hdriExposure=drops?.165:.64
    updateLight()
    swatches()
    if(drops)trio()
    else{gi.notifyLightChanged();status()}
  }
  $('light').onclick=()=>{if(drops)mode(false)}
  $('balls').onclick=()=>{if(!drops)mode(true)}
  $('turn').onclick=()=>setSpin(!spin)
  direction.oninput=()=>{setSpin(false);angle=+direction.value;updateLight();gi.notifyLightGliding()}
  power.oninput=()=>{updateLight();gi.notifyLightGliding()}
  $('trio').onclick=trio
  pause.onclick=()=>{balls.paused=!balls.paused;status()}
  clear.onclick=()=>{balls.clear();gi.notifyLightChanged();status()}
  $('reset').onclick=()=>{
    home()
    angle=+direction.defaultValue
    direction.value=direction.defaultValue
    power.value=power.defaultValue
    gel=0
    tint=1
    mode(false)
    gi.resetHistory()
  }

  const picker=new Raycaster(),ndc=new Vector2()
  let tap:{id:number,x:number,y:number}|null=null
  canvas.addEventListener('pointerdown',e=>{
    tap=drops&&e.isPrimary&&e.button===0&&!e.shiftKey?{id:e.pointerId,x:e.clientX,y:e.clientY}:null
  })
  canvas.addEventListener('pointermove',e=>{
    if(tap&&Math.hypot(tap.x-e.clientX,tap.y-e.clientY)>5)tap=null
  })
  canvas.addEventListener('pointercancel',()=>tap=null)
  canvas.addEventListener('pointerup',e=>{
    const hit=tap
    tap=null
    if(!hit||hit.id!==e.pointerId||!drops||Math.hypot(hit.x-e.clientX,hit.y-e.clientY)>5)return
    ndc.set(2*e.clientX/innerWidth-1,1-2*e.clientY/innerHeight)
    picker.setFromCamera(ndc,camera)
    if(balls.drop(picker.ray,tint)){gi.notifyLightChanged();status()}
    else $('hint').textContent='Tap the board or the floor to place a light'
  })
  swatches()
  status()
  progress.value=8
  $('loading').hidden=true
  $('controls').hidden=false
  const queue=new FrameQueue()
  let last=performance.now()
  const stop=visibleFrames(now=>{
    if(failed)return false
    if(queue.full)return true
    const dt=Math.max(0,Math.min(.05,(now-last)/1000))
    last=now
    try{
      orbit.update()
      if(orbit.target.y<.32){
        camera.position.y+=.32-orbit.target.y
        orbit.target.y=.32
        camera.updateMatrixWorld()
      }
      if(spin){
        angle=(angle+dt*34+540)%360-180
        direction.value=String(Math.round(angle))
        updateLight()
        gi.notifyLightGliding()
      }
      const count=balls.count
      if(balls.advance(dt*.64))gi.notifyLightGliding()
      if(count!==balls.count){gi.notifyLightChanged();status()}
      display.draw(now)
      queue.track(display.flush(),fail)
    }catch(e){fail(e);return false}
    return true
  },()=>{last=performance.now();display.budget.reset()})
  addEventListener('pagehide',e=>{
    if(e.persisted)return
    stop();orbit.dispose();balls.dispose();space.dispose();display.dispose();world.dispose()
  })
}
void main().catch(fail)
