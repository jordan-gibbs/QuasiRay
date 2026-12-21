export const fmt=x=>+x.toFixed(3)
// Local second difference of RGB patch means. Smooth linear light motion
// cancels exactly. Count excursions once per patch and frame, taking the
// largest absolute component to retain changes in hue.
export function phase(frames,areas){
  let total=0,high=0,count=0,worst=[-1,1,0]
  const maxes=new Float32Array(areas.length)
  for(let i=1;i<frames.length-1;i++){
    const [a,b,c]=[frames[i-1],frames[i],frames[i+1]]
    for(let k=0;k<areas.length;k++){
      let score=0
      for(let p=k*3;p<k*3+3;p++)score=Math.max(score,Math.abs(b[p]-.5*(a[p]+c[p])))
      total+=score;high+=Number(score>2);count++
      maxes[k]=Math.max(maxes[k],score)
      if(score>worst[0])worst=[score,i,k]
    }
  }
  const [peak,frame,id]=worst
  maxes.sort()
  return {mean:fmt(total/count),over2:high,patchP95:fmt(maxes[Math.floor(.95*maxes.length)]),max:fmt(peak),frame,xy:areas[id].slice(0,2)}
}
// Repeat exact light poses after the complete moving sequence, so a hold
// cannot train the live history. Use the same surfaces and times for each
// candidate. A positive bestOffset indicates that later live frames match
// the held positions better. This measures response, not physical accuracy.
export function compareHeld(live,anchors){
  const distances=[]
  for(let offset=-5;offset<=8;offset++){
    let total=0,count=0
    for(const {frame,target} of anchors){
      const moving=live[frame+offset]
      for(let k=0;k<target.length;k++)total+=Math.abs(target[k]-moving[k])
      count+=target.length
    }
    distances.push({offset,error:total/count})
  }
  const best=distances.reduce((a,b)=>
    b.error<a.error || (b.error===a.error && Math.abs(b.offset)<Math.abs(a.offset))?b:a,distances[5])
  let late=0,count=0,energy=0
  const errors=[]
  for(const {frame,target,control} of anchors)for(let k=0;k<target.length;k++){
    errors.push(Math.abs(target[k]-live[frame][k]))
    energy+=Math.abs(target[k]-anchors[0].target[k])
    late+=Math.abs(target[k]-control[k]);count++
  }
  errors.sort((a,b)=>a-b)
  return {frames:anchors.map(a=>a.frame),mean:fmt(distances[5].error),p99:fmt(errors[Math.floor(.99*count)]),
    bestOffset:best.offset,bestError:fmt(best.error),holdDrift:fmt(late/count),range:fmt(energy/count)}
}

// A fast, correctly moving shadow has large curvature even if the
// renderer is exact. Compare each live frame to a stationary observation
// at its own light positions before looking for changes in the error.
export function compareSweep(live,poses,areas){
  const residual=live.map((frame,i)=>frame.map((v,k)=>v-poses[i].target[k]))
  const control=poses.map(({target,control})=>target.map((v,k)=>v-control[k]))
  return {
    residual:phase(residual,areas),
    control:phase(control,areas),
    reference:phase(poses.map(p=>p.target),areas)
  }
}

// Compare patches at identical poses. A second forward run measures
// repeatability. A time-reversed run also exposes direction-dependent lag.
// Keep the frame order of the first run for localization.
export function comparePath(live,other,areas) {
  if(live.length!==other.length||live.length<3||!areas.length)throw new RangeError('Mismatched paths')
  const n=areas.length*3
  let total=0,squares=0,peak=-1,patch=0,frame=0,over2=0
  const gap=live.map((colors,i)=>{
    if(colors.length!==n||other[i].length!==n)throw new RangeError('Mismatched patches')
    const diff=new Float32Array(n)
    for(let j=0;j<n;j++){
      const d=colors[j]-other[i][j]
      if(!Number.isFinite(d))throw new RangeError('Invalid patch color')
      diff[j]=d
      total+=Math.abs(d)
      squares+=d*d
      if(Math.abs(d)>peak){peak=Math.abs(d);patch=Math.floor(j/3);frame=i}
      if(Math.abs(d)>2)over2++
    }
    return diff
  })
  const count=n*live.length
  return {mean:fmt(total/count),rms:fmt(Math.sqrt(squares/count)),max:fmt(peak),over2,
    xy:areas[patch].slice(0,2),frame,curvature:phase(gap,areas)}
}

// Use the receiver grid spacing in both directions. An alternating ±A
// residual keeps amplitude A, while a constant offset or ramp cancels.
// NaN marks excluded pixels. Require all nine taps on the same surface.
export function receiverPattern(errors,width,height,step){
  if(!Number.isInteger(step)||step<1||errors.length!==width*height)throw new RangeError('Invalid receiver grid')
  const line=step*width
  const horizontal=p=>(errors[p-step]+errors[p+step]-2*errors[p])*.25
  let sum=0,count=0,over1=0
  for(let y=step;y<height-step;y+=step)for(let x=step;x<width-step;x+=step){
    const p=x+y*width
    const v=(horizontal(p-line)+horizontal(p+line)-2*horizontal(p))*.25
    if(!Number.isFinite(v))continue
    sum+=v*v
    count++
    if(Math.abs(v)>1)over1++
  }
  return {step,count,rms:count?Math.sqrt(sum/count):null,over1}
}

// Mask values in the Cycles replay are 0 for excluded pixels, 1 for
// interior floor and 2 for the two-pixel rim next to another object.
// Measure the transition beyond that rim without counting the rim itself.
export function contactBand(mask,width,height,radius){
  if(!Number.isInteger(width)||width<1||!Number.isInteger(height)||height<1||
     !Number.isInteger(radius)||radius<1||mask.length!==width*height)throw new RangeError('Invalid contact grid')
  const band=new Uint8Array(mask.length)
  for(let p=0;p<mask.length;p++){
    if(mask[p]!==2)continue
    const x=p%width,y=Math.floor(p/width)
    for(let row=Math.max(0,y-radius);row<=Math.min(height-1,y+radius);row++){
      const dx=Math.floor(Math.sqrt(radius*radius-(row-y)**2))
      band.fill(1,row*width+Math.max(0,x-dx),row*width+Math.min(width,x+dx+1))
    }
  }
  for(let p=0;p<band.length;p++)if(mask[p]!==1)band[p]=0
  return band
}
