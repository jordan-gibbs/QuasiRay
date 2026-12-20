const loading = document.getElementById('loading')!
const stage = document.getElementById('stage')!
const demo = document.getElementById('demo')!

let failed = false
function fail(reason:unknown){
  if(failed)return
  failed = true
  console.error(reason)
  demo.hidden = true
  loading.hidden = false
  stage.textContent = !navigator.gpu
    ? 'Dusk Court needs WebGPU. Open it in a supported browser with graphics acceleration enabled.'
    : 'Couldn’t start the live court. Check graphics acceleration or try another browser.'
  loading.querySelector<HTMLElement>('.loader')!.hidden = true
  document.getElementById('retry')!.hidden = false
}

if(!navigator.gpu)fail('WebGPU unavailable')
else import('./live').then(async ({run})=>{
  await run(text=>{if(!failed)stage.textContent=text},fail,()=>{
    if(!failed){
      demo.hidden=false
      loading.hidden=true
    }
  })
}).catch(fail)
