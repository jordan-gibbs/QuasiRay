// Separate the display clock from the lighting sample counter. An explicit
// camera reset restarts coverage. Relighting and scale changes do not.
export function usesGameResolve(enabled:boolean,mode:string,lensRadius=0){
  return enabled && mode==='dlaa' && lensRadius<=0
}

export function resolveFlags(reset:boolean,camera:boolean,geometry:boolean,lightMode:number){
  return +reset | (+camera<<1) | (+geometry<<2) |
    (lightMode===2 ? 8 : lightMode===1 ? 16 : 0)
}

// Pixel offsets in the view-offset convention (Y down). Same eight
// Halton phases as the normal native-size temporal reconstruction.
export const displayJitter = Array.from({length:8},(_,phase)=>{
  const sample=(base:number)=>{
    let n=(phase+1)%8+1, x=0, weight=1/base
    while(n>0){
      x+=(n%base)*weight
      weight/=base
      n=Math.floor(n/base)
    }
    return x-0.5
  }
  return [sample(2),sample(3)] as const
})
