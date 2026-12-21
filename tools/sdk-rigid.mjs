// Paired rigid motion replays. Same geometry, transforms, lights and camera.
// Only the classification of the stationary surfaces changes. The comparison
// measures consistency with the fixed-receiver path, not physical accuracy.
import assert from 'node:assert/strict'
import { mkdirSync, writeFileSync } from 'node:fs'
import { pathToFileURL } from 'node:url'
import { createCanvas, ImageData } from '@napi-rs/canvas'
import * as T from 'three/webgpu'
import { fixture } from './lighting-fixtures.mjs'
import { gpuTarget } from './gpu-target.mjs'

const baseline=process.env.QUASIRAY_REFERENCE
const {QuasiRayRenderer}=await import(baseline?pathToFileURL(baseline).href:'../dist-sdk/index.js')
const preview=process.argv.includes('--preview')
const w=768,h=512, tier='ultra'
const cases=['sun','rough-metal','moving-glass','three-emitters','split-level','dark']
const grid=preview?createCanvas(w*3,h*cases.length):null
const rgb=(a,b)=>{
  let sum=0
  for(let k=0;k<a.length;k+=4) for(let c=0;c<3;c++)sum+=Math.abs(a[k+c]-b[k+c])
  return +(sum/(w*h*3)).toFixed(3)
}
// Sum the same strong luminance gradients at the same coordinates. A blur
// can reduce a drift score, but it also destroys contrast on these edges.
function contrast(ref,test){
  const luma=(a,i)=>(a[i]+2*a[i+1]+a[i+2])*.25
  let a=0,b=0
  for(let y=0;y<h-1;y++)for(let x=0;x<w-1;x++){
    const i=(y*w+x)*4
    for(const j of [i+4,i+w*4]){
      const d=luma(ref,j)-luma(ref,i)
      if(Math.abs(d)<32)continue
      a+=Math.abs(d)
      b+=(luma(test,j)-luma(test,i))*Math.sign(d)
    }
  }
  assert(a>0,'Missing reference edges')
  return +(b/a).toFixed(3)
}

function shot(pixels,x,y,bgra){
  if(!preview)return
  const data=new Uint8ClampedArray(pixels)
  if(bgra)for(let k=0;k<data.length;k+=4){
    const r=data[k];data[k]=data[k+2];data[k+2]=r
  }
  grid.getContext('2d').putImageData(new ImageData(data,w,h),x*w,y*h)
}

async function run(){
  const gpu=await gpuTarget(w,h,{timestamps:false,minimumLimits:true})
  const renderer=gpu.newRenderer()
  let gi,previous,camera
  const results=[]
  try{
    for(const [i,name] of cases.entries()){
      let control
      for(const allMovable of [false,true]){
        const f=fixture(name)
        for(const obj of f.scene.children)if(obj.isMesh)obj.userData.dynamicGI=allMovable
        // A second independently moving blocker leaves newly visible areas on the back wall.
        const blade=new T.Mesh(new T.BoxGeometry(1.1,2.25,.12),new T.MeshStandardMaterial({color:0x758ec8}))
        blade.position.set(-1.65,1.13,-.87)
        blade.userData.dynamicGI=true
        f.scene.add(blade)
        if(!gi){
          camera=f.camera
          gi=new QuasiRayRenderer(renderer,f.scene,camera,{lighting:'dynamic',quality:tier,proxyBudget:4096,autoExposure:false,hdri:'studio'})
          await gi.init()
        }else{
          camera.copy(f.camera)
          gi.setScene(f.scene)
          await gi.prepareScene()
          previous.dispose()
        }
        previous=f
        gi.settings.hdriExposure=name==='dark'?.018:.28
        const draw=async n=>{for(let j=0;j<n;j++)await gpu.renderFrame(gi)}
        const at=t=>{
          f.pose(t)
          if(camera!==f.camera)camera.copy(f.camera)
          blade.position.x=-1.65+2.68*t
          blade.rotation.y=1.32*t-.54
          f.scene.updateMatrixWorld(true)
        }
        at(0);gi.notifyLightChanged();gi.resetHistory()
        await draw(10)
        const begin=await gpu.pixels()
        for(let k=1;k<=20;k++){at(k/20);gi.notifyLightGliding();await draw(1)}
        const end=await gpu.pixels()
        gi.notifyLightChanged();await draw(12)
        const held=await gpu.pixels()
        const light=f.source
        light.color.setHex(0xff651a);light.intensity*=3
        gi.notifyLightChanged();await draw(1)
        const first=await gpu.pixels()
        await draw(11)
        const late=await gpu.pixels()
        const row={name,allMovable,path:gi.getStats().worldLighting,move:rgb(begin,end),stop:rgb(end,held),
          response:rgb(first,held),settle:rgb(first,late)}
        assert(row.move>1&&row.response>.15,'No visible motion or light response in '+name)
        if(allMovable){
          row.poseDifference=rgb(held,control.held)
          row.relitDifference=rgb(late,control.late)
          row.edgeRatio=contrast(control.held,held)
          if(!baseline){
            assert(row.path.startsWith('world'),'Lost the rigid field in '+name)
            assert(row.edgeRatio>.85,'Lost edge contrast in '+name)
            assert(row.settle<row.response*.25,'Large change after relighting '+name)
          }
          shot(held,1,i,gpu.bgra);shot(first,2,i,gpu.bgra)

          // Move every receiver together with the camera and light sources.
          // Relative transforms and the environment direction stay identical.
          const offset=new T.Vector3(1.125,.375,-.75)
          const origin=camera.position.clone()
          const target=light.target?.position.clone()
          for(let k=1;k<=8;k++){
            f.scene.position.copy(offset).multiplyScalar(k/8)
            if(target)light.target.position.copy(target).add(f.scene.position)
            camera.position.copy(origin).add(f.scene.position)
            camera.updateMatrixWorld()
            f.scene.updateMatrixWorld(true)
            gi.notifyLightGliding()
            await draw(1)
          }
          const translated=await gpu.pixels()
          gi.notifyLightChanged();await draw(12)
          const translatedHeld=await gpu.pixels()
          row.translation=rgb(late,translated)
          row.translationHeld=rgb(late,translatedHeld)
          row.translatedEdges=contrast(late,translated)
          if(!baseline){
            assert(row.translatedEdges>.84,'Lost contrast after translation in '+name)
            assert(row.translationHeld<1.5,'Lighting depends on world origin in '+name)
          }
        }else{
          control={held,late}
          shot(held,0,i,gpu.bgra)
        }
        results.push(row)
        console.log(JSON.stringify(row))
      }
    }
    // With no diffuse material there should be no active rigid field. Restore
    // diffuse support without recreating the renderer or changing the lights.
    if(!baseline){
      const f=fixture('moving-glass')
      for(const obj of [...f.scene.children])if(obj.isMesh){
        obj.userData.dynamicGI=true
        obj.material.metalness=1
      }
      camera.copy(f.camera)
      gi.setScene(f.scene)
      await gi.prepareScene()
      previous.dispose()
      previous=f
      await gpu.renderFrame(gi)
      const fallback=gi.getStats()
      assert.equal(fallback.worldLighting,'live rays')
      assert(fallback.gaussiansL0>0)
      for(const obj of f.scene.children)if(obj.isMesh)obj.material.metalness=0
      gi.rebuildScene()
      await gi.prepareScene()
      await gpu.renderFrame(gi)
      assert(gi.getStats().worldLighting.startsWith('world'))
    }
    if(preview||process.argv.includes('--report')){
      mkdirSync('artifacts/rigid-transport',{recursive:true})
      const file='artifacts/rigid-transport/'+(baseline?'baseline':'candidate')
      if(preview)writeFileSync(file+'.webp',grid.toBuffer('image/webp',92))
      writeFileSync(file+'.json',JSON.stringify({adapter:gpu.adapter,w,h,tier,results},null,2)+'\n')
    }
  }finally{
    gi?.dispose()
    previous?.dispose()
    renderer.dispose()
    gpu.dispose()
  }
  assert.deepEqual(gpu.errors,[])
}
run().then(()=>process.exit(0),error=>{console.error(error);process.exit(1)})
