import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import type { Ray } from 'three/webgpu'
import { Display } from '../display'
import { FrameQueue,visibleFrames } from '../visibleFrames'
import { Space } from '../space'
import { ballColors,LightBalls } from '../lightBalls'
import { setupStudio,lightStudio,studioFill,focus } from './scene'
import { fitStudio,openStudio,dropStudio } from './motion'
import { courtLooks, lightCourt, makeCourt, skyMap, World } from '../world'
import { dropTrio, fitView, openingView, seedCourt } from '../court/motion'
import { Loading } from './loading'
import { orbControls } from './interaction'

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


type Look='studio'|'daylight'|'dusk'
const requested=():Look=>location.hash==='#daylight'?'daylight':location.hash==='#dusk'?'dusk':'studio'
const loading=new Loading()
const elevation=$<HTMLInputElement>('elevation')
const reduced=matchMedia('(prefers-reduced-motion: reduce)').matches
const touch=matchMedia('(pointer: coarse)').matches
const selectText=touch?'Tap':'Click'
const links=document.querySelectorAll<HTMLAnchorElement>('nav a')
function markLook(look:Look){
  for(const a of links) {
    if(a.hash==='#'+look)a.setAttribute('aria-current','page')
    else a.removeAttribute('aria-current')
  }
  const name=look==='studio'?'Fruit Studio':look==='dusk'?'Dusk Court':'Daylight Court'
  document.title=name+' · QuasiRay'
  canvas.setAttribute('aria-label',name+'. Drag to orbit, Shift-drag to pan, click to drop a light, drag an orb to move it.')
  document.body.classList.toggle('court',look!=='studio')
}
markLook(requested())

let failed=false
function showPoster(){
  const look=requested()
  markLook(look)
  document.body.classList.toggle('dim',look==='dusk')
  const poster=$<HTMLImageElement>('poster')
  poster.src=look==='studio'
    ?new URL('../../../docs/gallery/09-studio-key.webp',import.meta.url).href
    :look==='dusk'?new URL('../../../docs/gallery/07-dusk-court.webp',import.meta.url).href
    :new URL('../../../docs/gallery/10-daylight-court.webp',import.meta.url).href
  poster.hidden=false
}
function fail(error:unknown){
  if(failed)return
  failed=true
  console.error(error)
  loading.stop()
  $('controls').hidden=$('qualityNote').hidden=canvas.hidden=true
  $('loading').hidden=false
  $('loading').classList.add('error')
  progress.hidden=true
  showPoster()
  addEventListener('hashchange',showPoster)
  const message=!navigator.gpu?'WebGPU is unavailable.':'The GPU could not start or lost its connection.'
  $('step').textContent='Still preview. '+message+' Try a WebGPU browser with hardware acceleration enabled.'
  $('retry').hidden=false
}
$('retry').onclick=()=>location.reload()

async function main(){
  if(!navigator.gpu)throw Error('WebGPU unavailable')
  const display=new Display(canvas),camera=display.camera
  const orbit=new OrbitControls(camera,canvas)
  orbit.enableDamping=true
  orbit.enablePan=true
  orbit.zoomSpeed=.7
  orbit.maxDistance=13
  orbit.minPolarAngle=.09
  let world:World,space:Space,balls:LightBalls
  let look:Look=requested()
  let switching=false,disposed=false,started=false
  let drops=false,spin=false,angle=0,gel=0,tint=0,speed=.5
  let hintTimer=0,offerTrio=false
  const studio=()=>look==='studio'
  const ready=()=>started && !switching && !failed && !disposed
  const changed=(final=true)=>{
    if(final)display.gi.notifyLightChanged()
    else display.gi.notifyLightGliding()
  }

  function fit(){
    const aspect=innerWidth/Math.max(innerHeight,1)
    if(studio())fitStudio(camera,aspect)
    else fitView(camera,aspect)
  }
  function home(){
    orbit.enableDamping=false
    orbit.update()
    fit()
    orbit.minDistance=studio()?3.4:1.5
    orbit.maxDistance=studio()?12:13
    orbit.maxPolarAngle=Math.PI*(studio()?.468:.49)
    orbit.maxTargetRadius=studio()?1.65:6
    orbit.dampingFactor=studio()?.17:.15
    orbit.rotateSpeed=studio()?.62:.68
    if(studio()){
      openStudio(camera,orbit.target)
      orbit.cursor.fromArray(focus)
    }else{
      openingView(camera,orbit.target)
      orbit.cursor.copy(orbit.target)
    }
    orbit.update()
    orbit.enableDamping=true
    balls.clear()
    offerTrio=look==='daylight'
    if(look==='dusk')seedCourt(balls,camera,orbit.target)
    balls.paused=reduced && balls.count>0
    speed=.5
    tint=0
  }
  addEventListener('resize',fit)
  function updateLight(){
    const strength=Number(power.value)
    if(look==='studio'){
      lightStudio(world,angle,strength/100,gels[gel].color)
      display.gi.settings.hdriExposure=.165+.475*Math.min(1,Math.max(0,(strength-11)/77))
    }else{
      lightCourt(world,look,angle,Number(elevation.value),strength,gel===0?undefined:gels[gel].color)
      display.gi.settings.hdriExposure=courtLooks[look].exposure
    }
    direction.setAttribute('aria-valuetext',Math.round(angle)+' degrees')
    elevation.setAttribute('aria-valuetext',elevation.value+' degrees')
    power.setAttribute('aria-valuetext',power.value+' percent')
    document.body.classList.toggle('dim',look==='dusk'||(studio()&&strength<30))
  }
  function setSpin(active:boolean){
    spin=active
    $('turn').innerHTML=spin?pauseIcon:playIcon
    $('turn').setAttribute('aria-pressed',String(spin))
    $('turn').title=spin?'Pause rotation':'Rotate light'
    $('turn').setAttribute('aria-label',$('turn').title)
  }
  function status(){
    pause.disabled=clear.disabled=!balls.count
    pause.innerHTML=balls.paused?playIcon:pauseIcon
    pause.title=balls.paused?'Resume orbs':'Pause orbs'
    pause.setAttribute('aria-label',pause.title)
    $('speed').textContent=speed+'×'
    $('speed').title=speed===1?'Slow down orbs':'Use normal speed'
    if(!hintTimer)$('hint').textContent=drops?
      selectText+' to drop · Drag orbs to move · Drag to orbit':
      'Drag to orbit · '+(touch?'Pinch':'Scroll')+' to zoom · '+selectText+' to drop an orb'
  }
  function hint(text:string){
    window.clearTimeout(hintTimer)
    $('hint').textContent=text
    hintTimer=window.setTimeout(()=>{hintTimer=0;if(ready())status()},2800)
  }
  function swatches(){
    const list=drops?ballColors:gels
    $('colors').replaceChildren(...list.map(({name,color},i)=>{
      const b=document.createElement('button')
      const skyDefault=!studio()&&!drops&&i===0
      b.title=skyDefault?'Natural sunlight':name
      b.setAttribute('aria-label',b.title)
      b.setAttribute('aria-pressed',String(i===(drops?tint:gel)))
      b.style.setProperty('--tone','#'+color.toString(16).padStart(6,'0'))
      b.append(document.createElement('i'))
      b.onclick=()=>{
        if(drops)tint=i
        else{gel=i;updateLight();changed()}
        for(const other of $('colors').children)other.setAttribute('aria-pressed',String(other===b))
      }
      return b
    }))
  }
  function trio(){
    offerTrio=false
    if(studio())dropStudio(balls,camera,orbit.target,tint)
    else dropTrio(balls,camera,orbit.target,tint)
    if(balls.count<3)hint('Aim at an open area for all three orbs')
    changed()
    status()
  }
  function tools(orbs:boolean){
    drops=orbs
    $('lampTools').hidden=drops
    $('ballTools').hidden=!drops
    $('heightLabel').hidden=studio()
    $('lampName').textContent=studio()?'Light':'Sun'
    $('light').setAttribute('aria-pressed',String(!drops))
    $('balls').setAttribute('aria-pressed',String(drops))
    canvas.classList.toggle('drop',drops)
    swatches()
    status()
  }
  function preset(){
    setSpin(false)
    gel=0
    const defaults=look==='studio'?{angle:-118,power:88,elevation:42}:courtLooks[look]
    angle=defaults.angle
    direction.value=String(angle)
    power.value=String(defaults.power)
    elevation.value=String(defaults.elevation)
    tools(look==='dusk')
    updateLight()
    changed()
  }
  // Orbs are real scene lights. Opening the sun controls never deletes them.
  function orbs(){
    if(drops)return
    setSpin(false)
    if(studio() && !balls.count && power.value==='88'){
      power.value='11'
      updateLight()
    }
    tools(true)
  }
  function drop(ray:Ray){
    if(balls.drop(ray,tint)){
      offerTrio=false
      if(!drops && studio() && balls.count===1 && power.value==='88'){
        power.value='11'
        updateLight()
      }
      orbs()
      changed()
      status()
    }else hint('Aim at the board or an open surface')
  }
  const pointer=orbControls(canvas,camera,()=>ready()?balls:undefined,drop,changed)
  $('light').onclick=()=>{if(drops)tools(false)}
  $('balls').onclick=()=>{orbs();if(!balls.count)trio()}
  $('turn').onclick=()=>{setSpin(!spin);if(!spin)changed()}
  direction.oninput=()=>{setSpin(false);angle=+direction.value;updateLight();changed(false)}
  power.oninput=elevation.oninput=()=>{updateLight();changed(false)}
  direction.onchange=power.onchange=elevation.onchange=()=>changed()
  $('trio').onclick=trio
  pause.onclick=()=>{balls.paused=!balls.paused;changed();status()}
  $('speed').onclick=()=>{speed=speed===1?.5:1;status()}
  clear.onclick=()=>{pointer.cancel();balls.clear();changed();status()}
  $('reset').onclick=()=>{
    pointer.cancel()
    home()
    preset()
    display.gi.resetHistory()
  }
  window.addEventListener('keydown',e=>{
    if(!ready()||e.repeat||e.altKey||e.ctrlKey||e.metaKey||e.target instanceof HTMLInputElement)return
    if(e.code==='Space' && (e.target instanceof HTMLButtonElement||e.target instanceof HTMLAnchorElement))return
    if(e.code==='KeyR')$('reset').click()
    else if(e.code==='KeyC')clear.click()
    else if(e.code==='KeyT'){orbs();trio()}
    else if(e.code==='Space'||e.code==='KeyF')pause.click()
    else if(/^Digit[1-6]$/.test(e.code)){
      const swatch=$('colors').children[Number(e.code.at(-1))-1] as HTMLButtonElement
      swatch.click()
    }else return
    e.preventDefault()
  })

  let last=0,preparing=false,prepared=false
  // Compile the other set's trace shaders after showing the first frame.
  // The same GPU pipelines are reused on demand even if the user switches early.
  function prefetch(){
    if(preparing || prepared || !ready() || document.hidden)return
    if(!['high','ultra'].includes(display.gi.getStats().activeTier))return
    preparing=true
    void display.gi.prepareScene({allMaterials:true}).then(()=>{
      prepared=true
    },()=>{ /* A foreground switch will retry and surface any error. */ }).finally(()=>{preparing=false})
  }
  async function switchScene(next:Look){
    if(switching||disposed||failed)return
    pointer.cancel()
    window.clearTimeout(hintTimer)
    hintTimer=0
    const reuse=started && next!=='studio' && !studio()
    look=next
    markLook(next)
    if(reuse){
      // Introduce the trio once when entering from an untouched daylight view.
      // Preserve any lights the visitor has already placed, paused or cleared.
      if(next==='dusk' && offerTrio){
        offerTrio=false
        seedCourt(balls,camera,orbit.target)
        balls.paused=reduced && balls.count>0
      }
      preset()
      return
    }
    const first=!started
    switching=true
    $('controls').hidden=$('qualityNote').hidden=true
    orbit.enabled=false
    const prepare=loading.begin(studio(),!started,!prepared)
    await new Promise(requestAnimationFrame)
    const nextWorld=studio()?new World():makeCourt()
    const hdri=studio()?studioFill():skyMap()
    const loadScene=studio()?async()=>{
      await setupStudio(nextWorld,n=>{if(!disposed && !failed)loading.assets(n)})
      // A device error can end startup while model requests are in flight.
      if(disposed||failed){
        if(first)nextWorld.dispose()
        return
      }
      prepare()
    }:undefined
    if(!loadScene)prepare()
    try{
      if(first){
        await display.init(nextWorld,fail,hdri,loadScene)
      }else{
        await loadScene?.()
        if(disposed||failed){nextWorld.dispose();return}
        await display.changeScene(nextWorld,hdri)
        balls.dispose()
        space.dispose()
        world.dispose()
      }
    }catch(error){
      nextWorld.dispose()
      throw error
    }
    if(disposed||failed){nextWorld.dispose();return}
    world=nextWorld
    space=new Space(world)
    balls=new LightBalls(space)
    home()
    preset()
    loading.warm()
    for(let i=0;i<6;i++){
      display.draw()
      await display.flush()
      if(disposed||failed)return
    }
    $('qualityNote').hidden=!['balanced','eco'].includes(display.gi.getStats().activeTier)
    last=performance.now()
    orbit.enabled=true
    if(!first)prepared=true
    started=true
    switching=false
    loading.done()
    $('controls').hidden=false
    if(look!==requested())await switchScene(requested())
    else requestAnimationFrame(prefetch)
  }

  addEventListener('hashchange',()=>{
    if(failed)return
    if(look!==requested())void switchScene(requested()).catch(fail)
  })
  const queue=new FrameQueue()
  await switchScene(requested())
  if(failed||disposed)return
  const stop=visibleFrames(now=>{
    if(failed||disposed)return false
    if(switching||queue.full)return true
    const dt=Math.max(0,Math.min(.05,(now-last)/1000))
    last=now
    try{
      if(!pointer.dragging)orbit.update()
      const floor=studio()?.32:.12
      if(orbit.target.y<floor){
        camera.position.y+=floor-orbit.target.y
        orbit.target.y=floor
        camera.updateMatrixWorld()
      }
      if(spin){
        angle=(angle+dt*34+540)%360-180
        direction.value=String(Math.round(angle))
        updateLight()
        changed(false)
      }
      const count=balls.count
      if(!pointer.dragging && balls.advance(dt*speed))changed(false)
      if(count!==balls.count){changed();status()}
      display.draw(now)
      queue.track(display.flush(),fail)
    }catch(e){fail(e);return false}
    return true
  },()=>{last=performance.now();display.budget.reset()})
  addEventListener('pagehide',e=>{
    if(e.persisted)return
    disposed=true
    loading.stop()
    stop()
    orbit.dispose()
    balls.dispose()
    space.dispose()
    display.dispose()
    world.dispose()
  })
}
void main().catch(fail)
