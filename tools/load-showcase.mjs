import { build } from 'vite'
import { fileURLToPath } from 'node:url'

// Load the actual examples with the same Three.js instance as the host.
// In the GPU replay the SDK import resolves to the built package. CPU-only
// tests run before building the SDK and just need the light helper.
export async function scenes({source=false}={}){
  const library=new URL('../dist-sdk/index.js',import.meta.url).href
  const output=await build({configFile:false,publicDir:false,logLevel:'error',base:'/',
    plugins:[{name:'use-packaged-quasiray',enforce:'pre',
      resolveId(id){if(id.endsWith('/src/sdk/index'))return source?fileURLToPath(new URL('../src/sdk/setLightSphere.ts',import.meta.url)):{id:'quasiray',external:true}}
    }],
    build:{write:false,target:'es2022',lib:{entry:'tools/showcase-scenes.ts',formats:['es']},
      rolldownOptions:{
        external:id=>id.startsWith('three/')||id==='three-mesh-bvh',
        output:{paths:id=>id==='quasiray'?library:import.meta.resolve(id)}
      }}})
  const code=[output].flat().flatMap(v=>v.output).find(o=>o.type==='chunk').code
  return import('data:text/javascript;base64,'+Buffer.from(code+'\n//# sourceURL=showcase-scenes.mjs').toString('base64'))
}
