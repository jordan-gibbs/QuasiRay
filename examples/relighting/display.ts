import { WebGPURenderer, PerspectiveCamera } from 'three/webgpu'
import { QuasiRayRenderer, QUALITY_TIERS, type HdriEnvData } from '../../src/sdk/index'
import { FrameBudget } from './frameBudget'
import { type World, skyMap } from './world'

export class Display {
  readonly camera = new PerspectiveCamera(53,1,.035,100)
  readonly budget = new FrameBudget()
  private position = this.camera.position.clone()
  private orientation = this.camera.quaternion.clone()
  private renderer:WebGPURenderer
  private device!:GPUDevice
  gi!:QuasiRayRenderer
  private overlay?:HTMLDivElement
  private lastStats=0
  private dirty=true
  private disposed=false
  private resized=()=>{this.dirty=true}

  constructor(canvas:HTMLCanvasElement){
    this.renderer=new WebGPURenderer({canvas,antialias:false,powerPreference:'high-performance'})
  }

  async init(world:World,onFailure:(message:string)=>void,hdri:HdriEnvData=skyMap(),
             loadScene?:()=>Promise<void>){
    if(!navigator.gpu)throw Error('WebGPU is unavailable. Check browser graphics acceleration.')
    await this.renderer.init()
    const device=(this.renderer.backend as {device?:GPUDevice}).device
    if(!device)throw Error('Could not open a WebGPU device.')
    this.device=device
    device.addEventListener('uncapturederror',e=>{if(!this.disposed)onFailure(e.error.message)})
    void device.lost.then(info=>{if(!this.disposed && info.reason!=='destroyed')onFailure('Graphics device disconnected. Reload to reconnect.')})
    this.renderer.setSize(640,400,false)
    this.gi=new QuasiRayRenderer(this.renderer,world.scene,this.camera,{
      lighting:'dynamic',quality:'auto',hdri,autoExposure:false,
      dynamicObjects:[...world.objects.values()],
      bloom:{strength:.022},lensOptics:{vignette:.18},
      onTierChange:this.resized,
    })
    await this.gi.init({loadScene})
    window.addEventListener('resize',this.resized)
    if(new URLSearchParams(location.search).has('stats')){
      this.overlay=document.createElement('div')
      this.overlay.style.cssText='position:fixed;top:82px;left:20px;padding:6px 10px;background:#10151cdd;color:white;font:12px/1.55 monospace;white-space:pre;pointer-events:none;border-radius:6px;z-index:5'
      document.body.append(this.overlay)
    }
  }

  // Keep one device and one compiled renderer alive across the two sets.
  // Drain outstanding draws before the SDK releases their scene resources.
  async changeScene(world:World,hdri:HdriEnvData){
    await this.flush()
    if(this.disposed)return
    this.gi.setScene(world.scene,[...world.objects.values()])
    await Promise.all([this.gi.setHdri(hdri),this.gi.prepareScene()])
    this.gi.resetHistory()
    this.budget.reset()
    this.dirty=true
  }

  draw(timestamp?:number){
    if(this.dirty){
      this.budget.reset()
      const {dprCap,maxPixels}=QUALITY_TIERS[this.gi.getStats().activeTier]
      const ratio=Math.min(dprCap,devicePixelRatio,Math.sqrt(maxPixels/(innerWidth*innerHeight)))
      const width=Math.max(2,Math.round(innerWidth*ratio)),height=Math.max(2,Math.round(innerHeight*ratio))
      this.renderer.setSize(width,height,false)
      this.camera.aspect=width/height
      this.camera.updateProjectionMatrix()
      this.dirty=false
    }
    const {position,quaternion}=this.camera
    const moving=position.distanceToSquared(this.position)>1e-10 || Math.abs(quaternion.dot(this.orientation))<1-1e-9
    this.position.copy(position)
    this.orientation.copy(quaternion)
    this.gi.settings.workPressure=timestamp===undefined || document.hidden?0:this.budget.tick(timestamp,moving,true)
    this.gi.render()
    if(this.overlay && timestamp!==undefined && timestamp-this.lastStats>1000){
      this.lastStats=timestamp
      const timing=this.budget.percentiles()
      const {activeTier,resolution}=this.gi.getStats()
      if(timing && resolution){
        const {displayW,displayH,traceW,traceH}=resolution
        this.overlay.textContent=[
          activeTier+' · '+displayW+'×'+displayH+' · trace '+traceW+'×'+traceH,
          timing.fps.toFixed(1)+' FPS · p95 '+timing.p95.toFixed(1)+' ms · '+timing.count+' frames',
        ].join('\n')
      }
    }
  }
  flush(){return this.device.queue.onSubmittedWorkDone()}
  dispose(){
    this.disposed=true
    window.removeEventListener('resize',this.resized)
    this.overlay?.remove()
    this.gi?.dispose()
    this.renderer.dispose()
  }
}
