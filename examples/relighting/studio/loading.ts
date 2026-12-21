// The browser exposes completion, not a compile percentage. Estimate the
// current stage from previous successful runs on this device. The last few
// percent are reserved for real GPU completion, including the first frames.
type Stage='assets'|'shaders'|'studio'|'switch'|'warm'
const seconds:Record<Stage,number>={assets:4,shaders:21,studio:21,switch:2,warm:1}
export class Loading {
  private timer=0
  private start=0
  private stage?:Stage
  private from=0
  private to=0
  private duration=0
  private later=0
  private panel=document.getElementById('loading')!
  private bar=document.querySelector('progress')!
  private step=document.getElementById('step')!
  private estimate=document.getElementById('estimate')!

  private secondsFor(stage:Stage){
    try{
      const n=Number(localStorage.getItem('quasiray.02.'+stage))
      if(n>.05 && n<180)return n
    }catch{ /* Storage disabled */ }
    return seconds[stage]
  }
  private finishStage(){
    const elapsed=(performance.now()-this.start)/1000
    if(this.stage && elapsed>.05 && elapsed<180 && !document.hidden){
      try{localStorage.setItem('quasiray.02.'+this.stage,String(elapsed))}catch{ /* Storage disabled */ }
    }
    this.stage=undefined
  }
  begin(studio:boolean,first:boolean,compiling:boolean){
    this.panel.hidden=false
    this.bar.value=0
    // The first studio visit overlaps downloads and shader preparation.
    // Measure their combined duration once instead of adding two estimates.
    if(studio && first){
      this.set('studio','Loading fruit and preparing lighting…',.96,this.secondsFor('warm'))
      return ()=>{this.step.textContent='Preparing lighting…'}
    }
    const compile=first||compiling?'shaders':'switch'
    const next=this.secondsFor(compile)+this.secondsFor('warm')
    const share=studio?this.secondsFor('assets')/(next+this.secondsFor('assets')):0
    if(studio)this.set('assets','Loading fruit and board…',share,next)
    return ()=>{
      this.set(compile,compile==='shaders'?'Preparing lighting shaders…':'Updating the scene…',.96,this.secondsFor('warm'))
    }
  }
  assets(n:number){
    if(this.stage==='studio'){
      this.step.textContent='Preparing lighting · '+n+' / 4 models loaded'
      return
    }
    this.step.textContent='Loading fruit and board · '+n+' / 4'
    this.bar.value=Math.max(this.bar.value,n/4*this.to)
  }
  warm(){this.set('warm','Rendering the first frame…',.995,0)}
  private set(stage:Stage,label:string,to:number,later:number){
    this.finishStage()
    this.start=performance.now()
    this.stage=stage
    this.from=this.bar.value=stage==='assets'?0:this.to>to?0:this.to
    this.to=to
    this.duration=this.secondsFor(stage)
    this.later=later
    this.step.textContent=label
    clearInterval(this.timer)
    this.tick()
    this.timer=window.setInterval(()=>this.tick(),250)
  }
  private tick(){
    const elapsed=(performance.now()-this.start)/1000
    const remaining=Math.ceil(this.duration-elapsed+this.later)
    this.estimate.textContent=remaining>1?'About '+remaining+' seconds left':
      this.stage==='warm'?'Almost ready…':'Still preparing · '+Math.floor(elapsed)+'s elapsed'
    this.bar.value=Math.max(this.bar.value,this.from+(this.to-this.from)*Math.min(.95,elapsed/this.duration))
  }
  done(){
    clearInterval(this.timer)
    this.finishStage()
    this.panel.hidden=true
  }
  stop(){clearInterval(this.timer)}
}
