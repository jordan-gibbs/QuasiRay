import {Raycaster,Vector2} from 'three/webgpu'
import {OrbitControls} from 'three/addons/controls/OrbitControls.js'
import {Display} from '../display'
import {ballColors,LightBalls} from '../lightBalls'
import {Space} from '../space'
import {FrameQueue,visibleFrames} from '../visibleFrames'
import {makeCourt,duskExposure} from '../world'
import {dropTrio,fitView,openingView,seedCourt} from './motion'

const el = (id:string)=>document.getElementById(id)!
const button = (id:string)=>el(id) as HTMLButtonElement
const nextFrame = ()=>new Promise(requestAnimationFrame)

export async function run(stage:(text:string)=>void,fail:(error:unknown)=>void,ready:()=>void) {
  stage('Building Dusk Court…')
  await nextFrame()
  const canvas = el('view') as HTMLCanvasElement
  const display = new Display(canvas)
  const world = makeCourt()
  const space = new Space(world)
  const balls = new LightBalls(space)
  const camera = display.camera
  const orbit = new OrbitControls(camera,canvas)
  orbit.enableDamping = true
  orbit.dampingFactor = .15
  orbit.rotateSpeed = .68
  orbit.minDistance = 1.5
  orbit.maxDistance = 13
  orbit.maxPolarAngle = Math.PI*.49
  orbit.minPolarAngle = .06
  orbit.minTargetRadius = 0
  orbit.maxTargetRadius = 6
  const resize = ()=>fitView(camera,innerWidth/innerHeight)
  resize()
  window.addEventListener('resize',resize)
  let stopped = false
  function stop(error:unknown){
    stopped = true
    fail(error)
  }

  let selected = 0
  let speed = .5
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches
  function home(){
    orbit.enableDamping = false
    orbit.update()
    openingView(camera,orbit.target)
    orbit.cursor.copy(orbit.target)
    orbit.enableDamping = true
    orbit.update()
    seedCourt(balls,camera,orbit.target)
    balls.paused = reduced
    selected = 0
    speed = .5
  }
  home()

  stage('Preparing the lighting shaders…')
  await nextFrame()
  await display.init(world,stop)
  if(stopped)return
  const gi = display.gi
  gi.settings.hdriExposure = duskExposure
  gi.notifyLightChanged()
  stage('Rendering the first frame…')
  await nextFrame()
  for(let i=0;i<5 && !stopped;i++){
    display.draw()
    await display.flush()
  }
  if(stopped)return

  const palette = el('palette')
  const pause = button('pause')
  const rate = button('rate')
  const clear = button('clear')
  const ray = new Raycaster()
  const pointer = new Vector2()
  const touch = matchMedia('(pointer: coarse)').matches
  const gestures = el('gestures')
  const notice = el('notice')
  if(touch){
    el('tap').textContent='Tap'
    el('zoom').textContent='Pinch to zoom'
  }
  let timer = 0
  function hint(message:string){
    gestures.hidden = true
    notice.textContent = message
    clearTimeout(timer)
    timer = window.setTimeout(()=>{
      notice.textContent = ''
      gestures.hidden = false
    },2400)
  }
  const colors = ballColors.map(({name,color},index)=>{
    const swatch = document.createElement('button')
    swatch.style.setProperty('--color','#'+color.toString(16).padStart(6,'0'))
    swatch.title = name+' ('+(index+1)+')'
    swatch.setAttribute('aria-label',name)
    swatch.setAttribute('aria-keyshortcuts',String(index+1))
    swatch.onclick = ()=>select(index)
    palette.append(swatch)
    return swatch
  })
  function select(index:number){
    selected = index
    colors.forEach((item,i)=>item.setAttribute('aria-pressed',String(i===selected)))
  }
  function update(){
    pause.disabled = clear.disabled = !balls.count
    const action = balls.paused?'Resume lights':'Pause lights'
    pause.title = action+' (Space)'
    pause.setAttribute('aria-label',action)
    el('play-icon').toggleAttribute('hidden',!balls.paused)
    el('pause-icon').toggleAttribute('hidden',balls.paused)
    rate.textContent = speed+'×'
    rate.title = speed===1?'Switch to half speed':'Switch to normal speed'
    rate.setAttribute('aria-label',rate.title)
  }
  function changed(){
    gi.notifyLightChanged()
    update()
  }
  button('reset').onclick = ()=>{
    home()
    gi.resetHistory()
    select(selected)
    changed()
  }
  button('trio').onclick = ()=>{
    dropTrio(balls,camera,orbit.target,selected)
    if(balls.count<3)hint('Aim at an open area for all three lights')
    changed()
  }
  pause.onclick = ()=>{
    balls.paused = !balls.paused
    update()
  }
  clear.onclick = ()=>{
    balls.clear()
    changed()
  }
  rate.onclick = ()=>{
    speed = speed===1 ? .5 : 1
    update()
  }
  function drop(x:number,y:number){
    pointer.set(2*x/innerWidth-1,1-2*y/innerHeight)
    ray.setFromCamera(pointer,camera)
    if(balls.drop(ray.ray,selected))changed()
    else hint('Aim at a clear surface')
  }

  // OrbitControls owns drags and multi-touch. A quick tap on the view
  // releases a light at the actual intersection with the court geometry.
  let tap:{id:number,x:number,y:number}|undefined
  canvas.addEventListener('pointerdown',e=>{
    tap = e.isPrimary && !e.button && !e.shiftKey && !e.ctrlKey && !e.metaKey && !e.altKey
      ? {id:e.pointerId,x:e.clientX,y:e.clientY} : undefined
  })
  document.addEventListener('pointermove',e=>{
    if(tap && Math.hypot(e.clientX-tap.x,e.clientY-tap.y)>6)tap=undefined
  })
  document.addEventListener('pointerup',e=>{
    if(tap?.id===e.pointerId && Math.hypot(e.clientX-tap.x,e.clientY-tap.y)<=6)drop(e.clientX,e.clientY)
    tap=undefined
  })
  document.addEventListener('pointercancel',()=>{tap=undefined})
  window.addEventListener('blur',()=>{tap=undefined})
  window.addEventListener('keydown',e=>{
    if(stopped||e.repeat||e.altKey||e.ctrlKey||e.metaKey)return
    if(e.code==='Space' && e.target instanceof HTMLButtonElement)return
    const keys:Record<string,string> = {KeyT:'trio',KeyF:'pause',Space:'pause',KeyC:'clear',KeyR:'reset'}
    if(keys[e.code])button(keys[e.code]).click()
    else if(/^Digit[1-6]$/.test(e.code))select(Number(e.code.slice(-1))-1)
    else if(e.code==='KeyB'){
      if(balls.throw(camera,true,selected))changed()
      else hint('Aim into open space')
    }else return
    e.preventDefault()
  })

  select(selected)
  update()
  ready()
  if(['eco','balanced'].includes(gi.getStats().activeTier))hint('Quality adjusted for this device')
  const queue = new FrameQueue()
  let last = performance.now()
  const stopDrawing = visibleFrames(time=>{
    if(stopped)return false
    if(queue.full)return true
    try{
      orbit.update()
      if(orbit.target.y<.12){
        camera.position.y+=.12-orbit.target.y
        orbit.target.y=.12
        camera.updateMatrixWorld()
      }
      const count = balls.count
      const moved = balls.advance((time-last)*.001*speed)
      last = time
      if(count!==balls.count)changed()
      else if(moved)gi.notifyLightGliding()
      display.draw(time)
      queue.track(display.flush(),stop)
      return true
    }catch(error){
      stop(error)
      return false
    }
  },()=>{
    last = performance.now()
    display.budget.reset()
  })
  window.addEventListener('pagehide',event=>{
    if(event.persisted)return
    stopped=true
    stopDrawing()
    orbit.dispose()
    balls.dispose()
    space.dispose()
    display.dispose()
    world.dispose()
  })
}
