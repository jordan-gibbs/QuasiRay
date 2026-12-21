// Sample the production photon field on two tightly stacked opaque meshes.
// Only the upper panel can receive a photon through the glass. Read the actual
// raster tags at exposed points on both meshes, then probe them under the lens.
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {QuasiRayRenderer} from '../dist-sdk/index.js'
import {Group} from 'three/webgpu'
import {gpuTarget} from './gpu-target.mjs'
import {fixture} from './lighting-fixtures.mjs'

const width=512,height=384
const source=name=>readFileSync(new URL('../src/experiments/shaders/'+name+'.wgsl',import.meta.url),'utf8')
function between(s,start,end){
  const a=s.indexOf(start),b=s.indexOf(end,a+1)
  assert(a>=0 && b>a,start)
  return s.slice(a,b)
}
function probe(device){
  const bvh=source('bvhCommon'),resolve=source('upsampleAndTaa')
  const code=`
    const qr_rasterSlots=true;
    ${between(bvh,'struct RectFrame','struct EmissiveTri')}
    ${between(bvh,'fn normalBucket6','fn decodeOctNormal')}
    ${between(resolve,'struct TaaParams','// LTC integration')}
    @group(0) @binding(0) var<uniform> params:TaaParams;
    @group(0) @binding(1) var<storage,read> causticSmooth:array<vec4u>;
    @group(0) @binding(2) var materials:texture_2d<f32>;
    @group(0) @binding(3) var<storage,read_write> result:array<vec4f>;
    ${source('causticGrid')}
    ${between(resolve,'fn photonLookup','fn querySurfelDomDir')}
    @compute @workgroup_size(8,8)
    fn main(@builtin(global_invocation_id) id:vec3u){
      let st=(vec2f(id.xy)+.5)/128.-.5;
      let panel=textureLoad(materials,vec2i(select(317,405,id.z==1u),192),0);
      // Probe either side of each discontinuity, using the real photons
      // that landed on the top plate. Compare both energy and direction.
      let step=bitcast<f32>(params.cfg2.z);
      let offset=select(-1.e-4,1.e-4,(id.z&1u)!=0u);
      var depth=select(0.,-.004,id.z==1u);
      var n=vec3f(0.,1.,0.);
      if(id.z==2u || id.z==3u){n=normalize(vec3f(1.+offset,1.,0.));}
      if(id.z==4u || id.z==5u){depth=max(.003,step*.75)*(.5+offset);}
      if(id.z==6u || id.z==7u){depth=2.*step*(.5+offset);}
      let pos=vec3f(st.x*3.,depth,st.y*3.);
      var moment=vec3f(0.);
      let flux=queryCausticField(pos,n,&moment,panel);
      let index=id.x+128u*(id.y+128u*id.z);
      if(id.z<2u){result[index]=vec4f(flux/65536.,panel.r);}
      else{result[index]=vec4f(flux.x+flux.y+flux.z,moment)/65536.;}
    }
  `
  const module=device.createShaderModule({code})
  const pipeline=device.createComputePipeline({layout:'auto',compute:{module,entryPoint:'main'}})
  const layers=8,stride=128*128*4,size=layers*stride*4
  const value=device.createBuffer({size,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC})
  const out=device.createBuffer({size,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST})
  return {
    async read(engine){
      const enc=device.createCommandEncoder()
      const pass=enc.beginComputePass()
      pass.setPipeline(pipeline)
      pass.setBindGroup(0,device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[
        {binding:0,resource:{buffer:engine.taaUniformBuf}},
        {binding:1,resource:{buffer:engine.causticSmoothBuf}},
        {binding:2,resource:engine.cachedGbufRefs[4].createView()},
        {binding:3,resource:{buffer:value}},
      ]}))
      pass.dispatchWorkgroups(16,16,layers)
      pass.end()
      enc.copyBufferToBuffer(value,0,out,0,size)
      device.queue.submit([enc.finish()])
      await out.mapAsync(GPUMapMode.READ)
      const data=new Float32Array(out.getMappedRange())
      try{
        const sum=[0,0],tags=[data[3],data[stride+3]]
        for(let i=0;i<2*stride;i+=4)sum[+(i>=stride)]+=data[i]+data[i+1]+data[i+2]
        const transitions=['projection','fine depth','broad depth']
        for(const [j,label] of transitions.entries()){
          const start=(2+2*j)*stride
          let energy=0,error=0
          for(let i=start;i<start+stride;i++){
            energy+=Math.abs(data[i])
            error+=Math.abs(data[i]-data[i+stride])
          }
          assert(energy>1,label+' probe has no signal')
          assert(error/energy<.001,label+' seam, relative error '+error/energy)
        }
        return {sum,tags}
      }finally{out.unmap()}
    },
    dispose(){value.destroy();out.destroy()}
  }
}
// Validate the actual skip signal and probe the field after each edit.
// Repeated light notifications must not retrace a camera-only orbit.
async function checkReuse(gpu,gi,sample,{source,camera,model},initial){
  const {profiler}=gi.engine
  const record=profiler.recordSkippedPass
  let skipped
  profiler.recordSkippedPass=function(name){
    if(name.startsWith('1b.'))skipped=true
    return record.call(this,name)
  }
  async function frame(label,expectReuse){
    skipped=false
    gi.notifyLightGliding()
    await gpu.renderFrame(gi)
    assert.equal(skipped,expectReuse,'Unexpected photon reuse on '+label)
    const {sum}=await sample.read(gi.engine)
    assert.equal(sum[1],0,'Light leaked onto the lower panel on '+label)
    return sum[0]
  }
  try{
    camera.position.x+=.001
    assert.equal(await frame('camera motion',true),initial)
    camera.position.x-=.001
    source.intensity*=.5
    const dim=await frame('light intensity',false)
    assert(Math.abs(dim/initial-.5)<.002,'Missed first frame of light edit')
    assert.equal(await frame('held light',true),dim)
    source.intensity+=.000001
    await frame('sub-threshold light edit',false)
    source.intensity=2
    await frame('restored light',false)
    model.position.x+=.05
    await frame('moving glass',false)
    await frame('held glass',true)
    model.position.x-=.05
    await frame('restored glass',false)
    const budget=gi.settings.causticPhotons
    gi.settings.causticPhotons=budget/2
    await frame('photon budget',false)
    gi.settings.causticPhotons=budget
    await frame('restored budget',false)
    gi.rebuildScene()
    await gi.prepareScene()
    assert.equal(await frame('replaced buffers',false),initial)
  }finally{
    profiler.recordSkippedPass=record
  }
}

async function run(){
  const gpu=await gpuTarget(width,height,{timestamps:false,minimumLimits:true})
  const renderer=gpu.newRenderer(),sample=probe(gpu.device)
  const f=fixture('clear-glass')
  const {scene,camera,model,source,emitters}=f
  const lower=scene.children.find(o=>o.isMesh)
  const upper=lower.clone()
  upper.scale.set(.4,.02,.56)
  upper.position.y=-.001
  lower.position.y=-.054
  scene.add(upper)
  camera.position.set(0,10,.01)
  camera.lookAt(0,0,0)
  camera.aspect=width/height
  camera.updateProjectionMatrix()
  model.position.y=.45
  const gi=new QuasiRayRenderer(renderer,scene,camera,{
    quality:'ultra',lighting:'dynamic',autoExposure:false,hdri:'studio',proxyBudget:4096
  })
  try{
    await gi.init()
    source.intensity=2
    const group=new Group()
    const reference=[]
    for(const arrangement of ['static','separate','shared','scattering']){
      if(arrangement==='separate'){
        upper.userData.dynamicGI=lower.userData.dynamicGI=true
      }
      if(arrangement==='shared'){
        delete upper.userData.dynamicGI
        delete lower.userData.dynamicGI
        upper.position.x=lower.position.x=0
        group.userData.dynamicGI=true
        group.add(upper,lower)
        scene.add(group)
      }
      if(arrangement==='scattering'){
        upper.material=upper.material.clone()
        upper.material.userData.sss={profile:'fruit',weight:.32,thickness:.12}
      }
      if(arrangement!=='static'){
        gi.rebuildScene()
        await gi.prepareScene({allMaterials:true})
      }
      for(const [i,x] of [0,.42,-.64].entries()){
        source.position.set(x,4,.15)
        source.lookAt(0,0,0)
        emitters[0].visible=i!==0
        emitters[0].position.set(x-.4,3,.2)
        if(arrangement==='separate'){
          upper.position.x=x*.24
          lower.position.x=-x*.09
        }
        group.position.x=x*.24
        gi.notifyLightGliding()
        await gpu.renderFrame(gi)
        const {sum,tags}=await sample.read(gi.engine)
        const label=arrangement+' '+i
        assert.notEqual(tags[0],tags[1],'Indistinguishable receivers on '+label)
        assert(sum[0]>10,'Missing energy on the exposed receiver on '+label)
        assert.equal(sum[1],0,'Light leaked through the upper receiver on '+label)
        if(arrangement==='static')reference.push(sum[0])
        assert(Math.abs(sum[0]/reference[i]-1)<.01,'Exposed energy changed on '+label)
        if(arrangement==='static' && i===0)await checkReuse(gpu,gi,sample,f,sum[0])
        for(const [j,mesh] of [upper,lower].entries()){
          if(tags[j]<-.05){assert(arrangement==='scattering'&&j===0);continue}
          assert.equal(Math.abs(Math.round(tags[j]*1024)),gi.engine.rasterSlot(mesh),'Wrong motion tag on '+label)
        }
      }
    }
    console.log('Passed 12 stacked receiver probes including motion, shared transforms, scattering and photon reuse')
    assert.equal(gpu.errors.length,0)
  }finally{
    sample.dispose()
    gi.dispose()
    f.dispose()
    renderer.dispose()
    gpu.dispose()
  }
}
run().then(()=>process.exit(0),err=>{console.error(err);process.exit(1)})
