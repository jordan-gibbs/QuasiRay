// Sample the production photon field on two tightly stacked opaque meshes.
// Only the upper panel can receive a photon through the glass. Read the actual
// raster tags at exposed points on both meshes, then probe them under the lens.
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {QuasiRayRenderer} from '../dist-sdk/index.js'
import {BoxGeometry,DataUtils,Group,Mesh,MeshPhysicalMaterial,MeshStandardMaterial,
  PlaneGeometry,RectAreaLight,Scene,SphereGeometry} from 'three/webgpu'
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

// Two facing diffuse patches exchange light. The exact solution for a
// unit input on the first patch is [1,rho] / (1-rho²). Start from that
// solution plus a small antisymmetric error, then exercise the production
// four-gather warm start. No light or material changes during the test.
async function checkFeedback(device){
  const transport=source('worldTransport')
  const code=`
    ${between(transport,'fn estimateLight','fn reduceWorld')}
    @group(0) @binding(0) var<storage,read_write> result:array<vec2f>;
    @compute @workgroup_size(1)
    fn main(@builtin(global_invocation_id) id:vec3u){
      let rho=.5+f32(id.x)*.01;
      let lighting=vec2f(1.,0.);
      let exact=vec2f(1.,rho)/(1.-rho*rho);
      var value=exact+vec2f(.1,-.1);
      var peak=0.;
      for(var frame=0;frame<32;frame++){
        let first=lighting+rho*value.yx;
        let second=lighting+rho*first.yx;
        let prior=lighting+rho*second.yx;
        let current=lighting+rho*prior.yx;
        value=finishLight(vec3f(current,0.),vec3f(prior,0.),vec3f(second,0.),vec3f(rho),rho,1.,true).xy;
        peak=max(peak,length(value-exact));
      }
      result[id.x]=vec2f(peak,length(value-exact));
    }`
  const count=50,size=count*8
  const module=device.createShaderModule({code,label:'Repeated indirect lighting'})
  const pipeline=await device.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:'main'}})
  const data=device.createBuffer({size,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC})
  const read=device.createBuffer({size,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST})
  try{
    const group=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:data}}]})
    const encoder=device.createCommandEncoder()
    const pass=encoder.beginComputePass()
    pass.setPipeline(pipeline)
    pass.setBindGroup(0,group)
    pass.dispatchWorkgroups(count)
    pass.end()
    encoder.copyBufferToBuffer(data,0,read,0,size)
    device.queue.submit([encoder.finish()])
    await read.mapAsync(GPUMapMode.READ)
    const errors=new Float32Array(read.getMappedRange())
    for(let i=0;i<count;i++){
      assert(errors[2*i]<.142 && errors[2*i+1]<.001,'Unstable warm start for reflectance '+(50+i)+'%')
    }
    console.log('Passed 50 facing-surface feedback probes across 32 updates')
  }finally{read.destroy();data.destroy()}
}

// A printed layer 50 microns above a substrate, five metres from the eye.
// Reversing draw order exposes depth ties. Check both the winning material
// and the reconstructed position used for secondary rays.
async function checkLayers(gpu,gi,camera){
  const scene=new Scene(),plane=new PlaneGeometry(3,3)
  const label=new Mesh(plane,new MeshStandardMaterial({color:0x0066cc}))
  const backing=new Mesh(plane,new MeshStandardMaterial({color:0xcc6600}))
  label.position.z=-5
  backing.position.z=-5.00005
  scene.add(label,backing)
  camera.near=.004
  camera.far=100
  camera.fov=45
  camera.position.set(0,0,0)
  camera.lookAt(0,0,-1)
  camera.updateProjectionMatrix()
  const device=gpu.device,origin=[width/2-8,height/2-8]
  const read=device.createBuffer({size:8192,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST})
  try{
    gi.setScene(scene)
    await gi.prepareScene()
    for(const x of [-.01,0,.01]){
      camera.position.x=x
      label.renderOrder=x===0 ? -1 : 1
      await gpu.renderFrame(gi)
      const e=gi.engine
      assert(e.nativeFootprints,'Layer probe did not exercise native resolution')
      const encoder=device.createCommandEncoder()
      encoder.copyTextureToBuffer({texture:e.worldPos32Pair[1-e.gbufPing],origin},
        {buffer:read,bytesPerRow:256},[16,16])
      encoder.copyTextureToBuffer({texture:e.cachedGbufRefs[3],origin},
        {buffer:read,offset:4096,bytesPerRow:256},[16,16])
      device.queue.submit([encoder.finish()])
      await read.mapAsync(GPUMapMode.READ)
      const bytes=read.getMappedRange(),xyz=new Float32Array(bytes),rgb=new Uint16Array(bytes,4096)
      for(let i=0;i<256;i++){
        const base=(i>>4)*128+(i%16)*4
        assert(DataUtils.fromHalfFloat(rgb[base+2])>.5 && rgb[base]===0,'Backing won the depth test')
        assert(Math.abs(xyz[4*i+2]+5)<.000005,'Inaccurate layer position '+xyz[4*i+2])
      }
      read.unmap()
    }
    console.log('Passed 768 thin-layer depth and position probes across camera and draw-order changes')
  }finally{
    read.destroy()
    plane.dispose()
    label.material.dispose()
    backing.material.dispose()
  }
}

async function checkGloss(gpu,gi,camera,{roughness,radius,halfCrop,shift}){
  const scene=new Scene()
  const sphere=new Mesh(new SphereGeometry(radius,96,64),
    new MeshStandardMaterial({metalness:1,roughness,color:0xf7c185}))
  scene.add(sphere)
  camera.position.set(0,0,3)
  camera.lookAt(0,0,0)
  camera.fov=45
  camera.near=.035
  camera.far=100
  camera.aspect=width/height
  camera.updateProjectionMatrix()
  try{
    gi.setScene(scene)
    await gi.prepareScene()
    // Stay inside the silhouette. No light, sky or geometry changes while
    // sampling, so variation here is reconstruction noise or settling.
    const crop=async()=>{
      await gpu.renderFrame(gi)
      const bytes=await gpu.pixels()
      const out=new Uint8Array((2*halfCrop)**2*3)
      let i=0
      for(let y=-halfCrop;y<halfCrop;y++){
        for(let x=-halfCrop;x<halfCrop;x++){
          const offset=4*((height/2+y)*width+width/2+x)
          for(let channel=0;channel<3;channel++)out[i++]=bytes[offset+channel]
        }
      }
      return out
    }
    const delta=(a,b)=>a.reduce((sum,v,i)=>sum+Math.abs(v-b[i]),0)/a.length
    const first=await crop()
    let drift=0
    for(let i=0;i<16;i++)drift=Math.max(drift,delta(first,await crop()))
    assert(drift<.25,'Stationary glossy reflection changed after the first frame by '+drift)
    // A black frame or stale history would pass the stability check.
    camera.position.x=shift
    const response=delta(first,await crop())
    assert(response>5,'Glossy reflection failed to respond to the camera move')
    console.log('Passed first-frame glossy reflection check at roughness',roughness,'drift',drift.toFixed(3),'motion',response.toFixed(2))
  }finally{
    sphere.geometry.dispose()
    sphere.material.dispose()
  }
}

// The blocker sits halfway between a white wall at z=0 and a light at z=2.
// Its vertical edge divides the light at x=-receiver.x. The camera sees
// only the wall in the sampled band. A tinted pane behind the edge makes
// one ray of a straddling pair traverse glass while its partner is blocked.
async function checkPanel(gpu,gi,camera,mode){
  const withGlass=mode==='tinted pane'
  const scene=new Scene()
  const wall=new Mesh(new PlaneGeometry(6,5),new MeshStandardMaterial({roughness:.86}))
  const blocker=new Mesh(new BoxGeometry(3,1,.002),wall.material)
  blocker.position.set(-1.5,.85,1)
  // Coincident red, green and blue lights have identical visibility. A
  // checkerboard skip of the third light would change only that channel.
  const colors=mode==='three panels'?[0xff0000,0x00ff00,0x0000ff]:[0xffffff]
  const lamps=colors.map(c=>new RectAreaLight(c,6,1.2,.6))
  const move=x=>lamps.forEach(lamp=>lamp.position.set(x,1.7,2))
  move(0)
  scene.add(wall,blocker,...lamps)
  let pane
  if(withGlass){
    pane=new Mesh(new BoxGeometry(4,1.2,.04),new MeshPhysicalMaterial({
      transmission:1,thickness:.04,roughness:.01,ior:1.48,attenuationDistance:.08
    }))
    pane.material.attenuationColor.setRGB(.12,.53,1)
    pane.position.set(0,1.02,1.2)
    scene.add(pane)
  }
  camera.position.set(0,0,3)
  camera.lookAt(0,0,0)
  camera.fov=45
  camera.aspect=width/height
  camera.updateProjectionMatrix()
  const device=gpu.device
  // Dynamic Ultra resolves the third wavelet into slot 0 on the 3x grid.
  // Read visibility before any display history or exposure can hide noise.
  const read=device.createBuffer({size:96*8*8,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST})
  const sample=async()=>{
    await gpu.renderFrame(gi)
    const e=gi.engine
    const enc=device.createCommandEncoder()
    enc.copyTextureToBuffer({texture:e.atrousDirPair[0],origin:[37,60]},
      {buffer:read,bytesPerRow:96*8},[96,8])
    device.queue.submit([enc.finish()])
    await read.mapAsync(GPUMapMode.READ)
    const a=Float32Array.from(new Uint16Array(read.getMappedRange()),DataUtils.fromHalfFloat)
    read.unmap()
    return a
  }
  const delta=(a,b)=>a.reduce((sum,v,i)=>sum+(i%4===3?0:Math.abs(v-b[i])),0)/(96*8*3)
  const band=(a,lo,hi,k)=>{
    let sum=0
    for(let y=0;y<8;y++)for(let x=lo;x<hi;x++)sum+=a[4*(y*96+x)+k]
    return sum/((hi-lo)*8)
  }
  try{
    gi.setScene(scene)
    await gi.prepareScene()
    const first=await sample()
    // Compare the penumbra and both sides of it to independent quadrature.
    // Integrate cos(receiver)*cos(emitter)/r^2, two Fresnel losses and the
    // optical distance inside the pane. No engine sampling code is reused.
    const scale=6*Math.tan(Math.PI/8)/height
    const tint=[.12,.53,1]
    const check=(a,offset)=>{
      for(const [lo,hi] of [[0,5],[45,51],[91,96]]){
        const expected=[0,0,0]
        for(let y=60;y<68;y++)for(let x=lo+37;x<hi+37;x++){
          const px=(3*x+.5-width/2)*scale,py=(height/2-3*y-.5)*scale
          const rgb=[0,0,0]
          let mass=0
          for(let j=0;j<24;j++)for(let i=0;i<48;i++){
            const dx=offset+1.2*((i+.5)/48-.5)-px,dy=1.7+.6*((j+.5)/24-.5)-py
            const ci=2/Math.sqrt(4+dx*dx+dy*dy)
            const w=ci**4
            mass+=w
            if(px+.5*dx<=0)continue
            const n=1.48,ct=Math.sqrt(1-(1-ci*ci)/(n*n))
            const f=.5*(((ci-n*ct)/(ci+n*ct))**2+((n*ci-ct)/(n*ci+ct))**2)
            for(let k=0;k<3;k++)rgb[k]+=w*(withGlass?(1-f)**2*tint[k]**(.5/ct):1)
          }
          for(let k=0;k<3;k++)expected[k]+=rgb[k]/mass/((hi-lo)*8)
        }
        for(let k=0;k<3;k++){
          const actual=band(a,lo,hi,k)
          assert(Math.abs(actual-expected[k])<.04,
            `Panel offset ${offset}, ${mode}, column ${lo}, channel ${k} gave ${actual}, expected ${expected[k]}`)
        }
      }
    }
    check(first,0)
    let step=0
    let last=first
    let peak=0
    for(let i=0;i<8;i++){last=await sample(); peak=Math.max(peak,delta(first,last))}
    for(let i=0;i<12;i++){
      move(.0004*(i+1))
      gi.notifyLightGliding()
      const next=await sample()
      step=Math.max(step,delta(last,next))
      last=next
    }
    move(.58)
    gi.notifyLightGliding()
    const end=await sample()
    let drift=0
    for(let i=0;i<12;i++)drift=Math.max(drift,delta(end,await sample()))
    check(end,.58)
    assert(Math.max(peak,drift)<.002,'Panel shadows changed while held')
    assert(step<.006,'A small panel move caused a shadow jump of '+step)
    assert(delta(first,end)>.1,'Panel failed to relight the receiver')
    console.log('Passed panel shadow check',mode,
      'largest step',step.toFixed(5),'held drift',Math.max(peak,drift).toFixed(5))
  }finally{
    read.destroy()
    wall.geometry.dispose()
    wall.material.dispose()
    blocker.geometry.dispose()
    pane?.geometry.dispose()
    pane?.material.dispose()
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
    await checkFeedback(gpu.device)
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
    await checkLayers(gpu,gi,camera)
    await checkGloss(gpu,gi,camera,{roughness:.22,radius:.72,halfCrop:70,shift:.15})
    // A small satin reflector covers a broad range of normals per pixel.
    await checkGloss(gpu,gi,camera,{roughness:.43,radius:.135,halfCrop:8,shift:.045})
    for(const mode of ['single panel','tinted pane','three panels'])await checkPanel(gpu,gi,camera,mode)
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
