// Explicitly park the render loop when a preview leaves the foreground.
// Some embedded browsers keep delivering callbacks to background tabs.
// Reset timing on transitions so the pause never counts as a slow frame.
export function visibleFrames(draw:(time:number)=>boolean, reset:()=>void,
  clock:Pick<Window,'requestAnimationFrame'|'cancelAnimationFrame'>=window,
  page:Pick<Document,'hidden'|'addEventListener'|'removeEventListener'>=document){
  let pending:number|undefined
  let stopped=false
  function schedule(){
    if(!stopped && !page.hidden && pending===undefined)
      pending=clock.requestAnimationFrame(frame)
  }
  function cancel(){
    if(pending!==undefined)clock.cancelAnimationFrame(pending)
    pending=undefined
  }
  function stop(){
    stopped=true
    page.removeEventListener('visibilitychange',transition)
    cancel()
  }
  function transition(){
    cancel()
    reset()
    schedule()
  }
  function frame(t:number){
    pending=undefined
    if(stopped||page.hidden)return
    if(draw(t))schedule()
    else stop()
  }
  page.addEventListener('visibilitychange',transition)
  schedule()
  return stop
}

// Limit the number of frames already submitted to WebGPU. A completion
// only frees a slot. Only the animation loop can start another draw.
export class FrameQueue {
  private pending=0
  private readonly limit:number
  constructor(limit=2) {
    if(!Number.isSafeInteger(limit)||limit<1)throw new RangeError('Invalid frame limit')
    this.limit=limit
  }
  get full(){return this.pending>=this.limit}
  track(completion:Promise<void>,onError:(error:unknown)=>void){
    this.pending++
    completion.then(()=>{this.pending--},error=>{
      this.pending--
      onError(error)
    })
  }
}
