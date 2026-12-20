// Use browser frame intervals for the whole loop. GPU pass timestamps alone
// miss simulation, raster, the compositor and queue backpressure.
const target=1000/60
const startupMs=600
const maxFrames=180

export class FrameBudget {
  private samples=new Float64Array(maxFrames)
  private count=0
  private cursor=0
  private previous=-1
  private warmUntil=0
  private wasMoving=false
  private lastMotion=-Infinity
  private work=0
  private windowMs=0
  private windowFrames=0
  private recoveryMs=0

  private clearPressure() {
    this.work=this.windowMs=this.windowFrames=this.recoveryMs=0
    this.lastMotion=-Infinity
    this.wasMoving=false
  }

  // Call at scene/tier changes, resizes and both visibility transitions.
  reset() {
    this.count=this.cursor=0
    this.previous=-1
    this.clearPressure()
  }

  // The interval ending now measures the previous render. A stationary
  // camera always gets full work, even on the first frame after a sprint.
  tick(now:number,moving:boolean,automatic:boolean) {
    if(!Number.isFinite(now) || now<0 || now<=this.previous){
      this.reset()
      return 0
    }
    const prior=this.previous
    if(prior<0)this.warmUntil=now+startupMs
    const dt=now-prior
    this.previous=now
    if(prior<this.warmUntil)return 0
    this.samples[this.cursor]=dt
    this.cursor=(this.cursor+1)%maxFrames
    this.count=Math.min(this.count+1,maxFrames)
    const rested=!this.wasMoving && now-this.lastMotion>250
    if(!automatic || rested) {
      if(this.lastMotion!==-Infinity)this.clearPressure()
      if(!automatic)return 0
    }
    if(this.wasMoving)this.observe(dt)
    this.wasMoving=moving
    if(moving)this.lastMotion=now
    return moving?this.work:0
  }

  private observe(dt:number) {
    // Keep real stalls in the percentiles. Limit their influence on the
    // controller so a single long task cannot reduce quality.
    this.windowMs+=Math.min(dt,2*target)
    this.windowFrames++
    if(this.windowFrames<8 || this.windowMs<200)return
    const mean=this.windowMs/this.windowFrames
    if(mean>target*1.14) {
      this.work=Math.min(1,this.work+0.25)
      this.recoveryMs=0
    } else if(mean<=target*1.04) {
      this.recoveryMs+=this.windowMs
      if(this.recoveryMs>=600) {
        this.work=Math.max(0,this.work-0.125)
        this.recoveryMs=0
      }
    } else this.recoveryMs=0
    this.windowMs=this.windowFrames=0
  }

  // Only the optional stats overlay sorts a copy.
  percentiles() {
    if(!this.count)return null
    const sorted=this.samples.slice(0,this.count).sort()
    const rank=(p:number)=>sorted[Math.ceil(this.count*p)-1]
    const fps=1000*this.count/sorted.reduce((sum,x)=>sum+x,0)
    return {fps,p50:rank(0.50),p95:rank(0.95),p99:rank(0.99),count:this.count}
  }
}
