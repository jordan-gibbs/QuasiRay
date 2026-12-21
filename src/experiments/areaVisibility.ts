// Three independent visibility channels at most. The first light alone is
// replicated into RGB. A grouped blue channel must never be treated as an
// area sample, and a transmitted RGB shadow has no spare scalar channels.
export function packAreaSources(out:Float32Array,lights:Float32Array,axes:Float32Array,
    count:number,separate:boolean,transmission:boolean) {
  out.fill(0)
  if(transmission||count<1)return 0
  let mask=0
  const channels=count===1?3:count>3&&!separate?2:Math.min(3,count)
  for(let c=0;c<channels;c++){
    const i=count===1?0:c*8
    if(lights[i+3]!==-1)continue
    const radius=Math.min(Math.hypot(axes[i],axes[i+1],axes[i+2]),
      Math.hypot(axes[i+4],axes[i+5],axes[i+6]))
    const x=lights[i],y=lights[i+1],z=lights[i+2]
    if(!(radius>0&&Number.isFinite(radius+x+y+z)))continue
    out[4*c]=x
    out[4*c+1]=y
    out[4*c+2]=z
    out[4*c+3]=radius
    mask|=1<<c
  }
  return mask
}
