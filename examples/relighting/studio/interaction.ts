import { Plane, Raycaster, Vector2, Vector3, type PerspectiveCamera, type Ray } from 'three/webgpu'
import type { LightBalls } from '../lightBalls'

// Let OrbitControls handle ordinary drags, shift-pans and pinches. A drag
// beginning on a visible orb instead translates it in a camera-facing plane.
export function orbControls(canvas:HTMLCanvasElement,camera:PerspectiveCamera,
  current:()=>LightBalls|undefined, drop:(ray:Ray)=>void, changed:(final:boolean)=>void){
  const caster=new Raycaster(),ndc=new Vector2(),plane=new Plane()
  const offset=new Vector3(),hit=new Vector3()
  let tap:{id:number,x:number,y:number}|undefined
  let grab:{id:number,owner:LightBalls,ball:LightBalls['balls'][number],moved:boolean}|undefined
  const ray=(ev:PointerEvent)=>{
    const rect=canvas.getBoundingClientRect()
    ndc.set(2*(ev.clientX-rect.left)/rect.width-1,1-2*(ev.clientY-rect.top)/rect.height)
    caster.setFromCamera(ndc,camera)
    return caster.ray
  }
  function release(){
    if(!grab)return
    const {id,moved}=grab
    grab=undefined
    canvas.classList.remove('moving')
    if(canvas.hasPointerCapture(id))canvas.releasePointerCapture(id)
    if(moved)changed(true)
  }
  function cancel(){tap=undefined;release()}
  canvas.addEventListener('pointerdown',ev=>{
    tap=undefined
    if(grab){ev.stopImmediatePropagation();return}
    const owner=current()
    if(!owner||!ev.isPrimary||ev.button!==0||ev.shiftKey||ev.altKey||ev.ctrlKey||ev.metaKey)return
    const r=ray(ev)
    const ball=owner.pick(r)
    if(!ball){
      tap={id:ev.pointerId,x:ev.clientX,y:ev.clientY}
      return
    }
    plane.setFromNormalAndCoplanarPoint(camera.getWorldDirection(new Vector3()),ball.lamp.position)
    if(!r.intersectPlane(plane,hit))return
    offset.subVectors(ball.lamp.position,hit)
    ev.stopImmediatePropagation()
    canvas.setPointerCapture(ev.pointerId)
    canvas.classList.add('moving')
    grab={id:ev.pointerId,owner,ball,moved:false}
  },true)
  canvas.addEventListener('pointermove',ev=>{
    if(tap && Math.hypot(tap.x-ev.clientX,tap.y-ev.clientY)>5)tap=undefined
    if(grab?.id!==ev.pointerId)return
    ev.stopImmediatePropagation()
    if(ray(ev).intersectPlane(plane,hit) && grab.owner.reposition(grab.ball,hit.add(offset))){
      grab.moved=true
      changed(false)
    }
  },true)
  canvas.addEventListener('pointerup',ev=>{
    if(grab?.id===ev.pointerId){ev.stopImmediatePropagation();release();return}
    const start=tap
    tap=undefined
    if(current() && start?.id===ev.pointerId && Math.hypot(start.x-ev.clientX,start.y-ev.clientY)<=5)drop(ray(ev))
  },true)
  canvas.addEventListener('pointercancel',cancel)
  canvas.addEventListener('lostpointercapture',cancel)
  window.addEventListener('blur',cancel)
  return {cancel,get dragging(){return !!grab}}
}
