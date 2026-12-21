import {setLightSphere} from '../../src/sdk/index'
import {PointLight,Ray,Sphere,Vector3,type Camera} from 'three/webgpu'
import type {Space} from './space'

export const ballRadius=.165
const dt=1/180,gravity=9.81,restitution=.895
const palette=[
  {name:'Ember',color:0xff6435,power:4.2,offset:-.54,lateral:-1.48,speed:5.55,lift:1.16},
  {name:'Cyan',color:0x30ceff,power:3.6,offset:.46,lateral:1.7,speed:5,lift:.8},
  {name:'Violet',color:0xba58ff,power:4.6,offset:0,lateral:.45,speed:4.65,lift:2.7},
]
export const ballColors=[
  ...palette,
  {name:'Mint',color:0x24f599,power:3.45},
  {name:'Rose',color:0xff336e,power:4.2},
  {name:'Gold',color:0xffcb37,power:3.6},
]
const up=new Vector3(0,1,0)

// The emitter is a live light. Its visible shell must never occlude its
// own shadow rays, or force a scene rebuild when a ball is thrown.
function emitter(i:number) {
  const {color,power}=palette[i]
  const lamp=new PointLight(color,power)
  lamp.name='Light ball '+(i+1)
  setLightSphere(lamp,ballRadius)
  return {lamp,checkContact:true,position:new Vector3(),previous:new Vector3(),velocity:new Vector3()}
}
type Ball=ReturnType<typeof emitter>

export class LightBalls {
  private readonly space:Space
  private readonly pool:Ball[]
  private readonly normal=new Vector3()
  private readonly old=new Vector3()
  private time=0
  private cursor=0
  private active:Ball[]=[]
  paused=false
  constructor(space:Space){
    this.space=space
    this.pool=palette.map((_,i)=>emitter(i))
  }
  get balls():readonly Ball[]{return this.active}
  get count(){return this.active.length}

  // Pick only visible emitters, before the nearest opaque surface.
  pick(ray:Ray) {
    const shell=new Sphere(new Vector3(),ballRadius)
    const point=new Vector3()
    let nearest=this.space.cast(ray,-1,100,true)?.distance??Infinity
    let choice:Ball|undefined
    for(const ball of this.active){
      shell.center.copy(ball.lamp.position)
      if(!ray.intersectSphere(shell,point))continue
      const distance=point.distanceTo(ray.origin)
      if(distance>=nearest)continue
      nearest=distance
      choice=ball
    }
    return choice
  }

  // Move along the drag segment in short steps. Never teleport a light
  // through a thin surface or through another orb on a fast pointer move.
  reposition(ball:Ball,destination:Vector3) {
    if(!this.active.includes(ball))return false
    const start=ball.lamp.position.clone()
    const steps=Math.min(160,Math.ceil(start.distanceTo(destination)/(ballRadius*.4)))
    if(!steps)return false
    const target=destination.clone().sub(start).clampLength(0,steps*ballRadius*.4).add(start)
    const p=new Vector3()
    let moved=false
    for(let i=1;i<=steps;i++){
      p.lerpVectors(start,target,i/steps)
      if(this.space.sphereContact(p,ballRadius,this.normal)>0 ||
        this.active.some(other=>other!==ball && other.lamp.position.distanceToSquared(p)<4*ballRadius*ballRadius))break
      ball.lamp.position.copy(p)
      moved=true
    }
    if(moved){
      ball.position.copy(ball.lamp.position)
      ball.previous.copy(ball.position)
      ball.velocity.setScalar(0)
      ball.lamp.updateMatrixWorld(true)
    }
    return moved
  }

  // Launch relative to the current view, including a walker's pitch. Sweep
  // the spawn path in short increments to avoid firing through nearby props.
  throw(camera:Camera,aimed=false,tint=-1){
    const launch=palette[this.cursor],ball=this.pool[this.cursor]
    const forward=camera.getWorldDirection(new Vector3())
    const right=new Vector3(1,0,0).applyQuaternion(camera.quaternion)
    const ray=new Ray(camera.getWorldPosition(new Vector3()),forward.clone().multiplyScalar(1.8)
      .addScaledVector(right,aimed?0:launch.offset).addScaledVector(up,-.55))
    const range=ray.direction.length()
    ray.direction.normalize()
    const wall=this.space.cast(ray,-1,range+ballRadius,true)
    const far=Math.min(range,(wall?.distance??Infinity)-ballRadius)
    const start=new Vector3()
    let allowed=0
    for(let d=.09;d<far+.09;d+=.09){
      ray.at(Math.min(d,far),start)
      if(this.space.sphereContact(start,ballRadius,this.normal)>0)break
      allowed=Math.min(d,far)
    }
    if(allowed<ballRadius*1.6)return false
    ray.at(allowed,ball.position)
    ball.velocity.copy(forward).multiplyScalar(launch.speed)
      .addScaledVector(right,aimed?0:launch.lateral).addScaledVector(up,launch.lift)
    return this.activate(ball,tint)
  }

  // Start at the picked surface and sweep upwards. A ceiling or shelf
  // shortens the fall instead of teleporting the light through it.
  drop(ray:Ray,tint=-1){
    const hit=this.space.cast(ray,-1,100,true)
    if(!hit || hit.normal.y<-.5)return false
    const ball=this.pool[this.cursor]
    // Put the bottom of the ball above the pick, even when the ray
    // catches a vertical face inside the bevel between two surfaces.
    const p=hit.point.clone().addScaledVector(hit.normal,ballRadius+.003)
    p.y=hit.point.y+ballRadius+.003
    // At a crease the picked face clears only one side of the sphere.
    // Resolve adjacent faces locally before testing overhead clearance.
    for(let contact=0;contact<4;contact++){
      const depth=this.space.sphereContact(p,ballRadius,this.normal)
      if(depth<=0)break
      if(this.normal.y<-.5)return false
      p.addScaledVector(this.normal,depth+.003)
      // Bound lateral drift to a diameter. Vertical clearance only
      // changes the release height, leaving the landing spot alone.
      if(Math.hypot(p.x-hit.point.x,p.z-hit.point.z)>2*ballRadius)return false
    }
    const base=p.y
    let height=0
    for(let step=0;step<=22;step++){
      p.y=base+.08*step
      if(this.space.sphereContact(p,ballRadius,this.normal)>0)break
      if(this.active.some(other=>other!==ball && other.position.distanceToSquared(p)<(2*ballRadius+.01)**2))continue
      height=p.y-base
    }
    if(height<ballRadius)return false
    ball.position.copy(p).setY(base+height)
    ball.velocity.setScalar(0)
    return this.activate(ball,tint)
  }

  private activate(ball:Ball,tint:number){
    const i=this.cursor,shade=ballColors[tint]??palette[i]
    ball.lamp.color.setHex(shade.color)
    ball.lamp.intensity=shade.power
    ball.previous.copy(ball.position)
    ball.lamp.position.copy(ball.position)
    if(!ball.lamp.parent){
      this.active.push(ball)
      this.space.world.scene.add(ball.lamp)
    }
    ball.lamp.updateMatrixWorld(true)
    this.cursor=this.count===this.pool.length?(i+1)%this.pool.length:this.pool.findIndex(b=>!b.lamp.parent)
    this.paused=false
    return true
  }

  private collide(ball:Ball){
    const {position:p,velocity:v}=ball,n=this.normal
    const depth=this.space.sphereContact(p,ballRadius,n)
    if(depth<=0){
      ball.checkContact=false
      return
    }
    p.addScaledVector(n,depth+1e-6)
    const incoming=-v.dot(n)
    if(incoming<=0)return
    v.addScaledVector(n,incoming)
    // Separate rolling friction from normal restitution. Below the rebound
    // threshold the ball can come to exact rest without flickering contacts.
    const rebound=incoming>.32
    v.multiplyScalar(rebound ? .67 : Math.exp(-2.5*dt))
    if(rebound)v.addScaledVector(n,restitution*incoming)
    else if(v.lengthSq()<.0009)v.setScalar(0)
  }

  private pair(a:Ball,b:Ball){
    const n=this.normal.subVectors(a.position,b.position),d=n.length()
    if(d>=2*ballRadius)return
    if(d>1e-7)n.multiplyScalar(1/d)
    else n.set(1,0,0)
    const push=ballRadius-.5*d
    a.position.addScaledVector(n,push)
    b.position.addScaledVector(n,-push)
    a.checkContact=b.checkContact=true
    const closing=n.dot(b.velocity)-n.dot(a.velocity)
    if(closing<=0)return
    const impulse=.5*(1+restitution)*closing
    a.velocity.addScaledVector(n,impulse)
    b.velocity.addScaledVector(n,-impulse)
  }

  // Fixed substeps cap travel well below the radius even during frame drops.
  // Resting emitters still test support so moving a pedestal releases them.
  advance(seconds:number) {
    if(this.paused||!this.count)return false
    this.time+=Math.min(.1,Math.max(0,seconds))
    let moved=false
    while(this.time+1e-10>=dt){
      this.time-=dt
      for(const ball of this.active){
        ball.previous.copy(ball.position)
        ball.velocity.y-=gravity*dt
        ball.velocity.clampLength(0,16)
        ball.position.addScaledVector(ball.velocity,dt)
        // A clear position stays clear for this substep until a pair pushes
        // it. Always retest after integration, even for a resting emitter.
        ball.checkContact=true
      }
      for(let k=0;k<3;k++){
        for(let i=0;i<this.count;i++)for(let j=0;j<i;j++)this.pair(this.active[i],this.active[j])
        for(const ball of this.active)if(ball.checkContact)this.collide(ball)
      }
    }
    // Interpolate the visible emitter and its lighting together. This avoids
    // alternating one-step and two-step jumps on 120 Hz displays.
    for(const {lamp,position,previous} of this.active){
      if(position.y<this.space.limits.min.y-3)lamp.removeFromParent()
      this.old.copy(lamp.position)
      lamp.position.lerpVectors(previous,position,Math.max(0,this.time/dt))
      if(this.old.distanceToSquared(lamp.position)>1e-12)moved=true
      lamp.updateMatrixWorld(true)
    }
    if(this.active.some(b=>!b.lamp.parent)){
      this.active=this.active.filter(b=>b.lamp.parent)
      this.cursor=this.pool.findIndex(b=>!b.lamp.parent)
    }
    return moved
  }
  clear(){
    for(const {lamp} of this.active)lamp.removeFromParent()
    this.time=0;this.cursor=0;this.active=[];this.paused=false
  }
  dispose(){
    this.clear()
    for(const {lamp} of this.pool)lamp.dispose()
  }
}
