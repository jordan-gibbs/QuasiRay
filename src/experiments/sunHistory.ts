// A deterministic contact ray is identical when its projected geometry,
// light and jitter sample are identical. This stores no color or lighting
// history. A moving view or caster bypasses the cache and needs no clear.
const phases=8
const words=4016/4
function match(a:Uint32Array,b:Uint32Array,start:number,end:number){
  for(let i=start;i<end;i++)if(a[i]!==b[i])return false
  return true
}
export class SunHistory {
  private readonly view=new Float64Array(16)
  private readonly previous=new Uint32Array(words)
  private readonly jitter=Array.from({length:phases},()=>new Uint32Array(16))
  private available=false
  private known=false
  private used=0
  clear=false
  resize(width:number,height:number,limit:number){
    this.invalidate()
    const bytes=width*height*phases
    this.available=bytes>0 && bytes<=Math.min(limit,32*1024*1024)
    return this.available?bytes:4
  }
  invalidate(){
    this.known=false
    this.used=0
    this.clear=false
  }
  // Return 0 for direct evaluation, otherwise a one-based phase. A clear is
  // issued once at the first reusable frame, never during continuous motion.
  query(trace:ArrayBuffer,reconstruct:ArrayBuffer,matrix:ArrayLike<number>,enable:boolean){
    this.clear=false
    const a=new Uint32Array(trace,0,words),b=this.previous
    if(!enable || !this.available || !a[4] || !(new Float32Array(trace,112+12,1)[0]>=.5)){
      this.invalidate()
      return 0
    }
    let fixed=this.known && match(a,b,2,4) && match(a,b,11,15) &&
      match(a,b,28,36) && match(a,b,1392/4,3952/4) && match(a,b,3968/4,4016/4)
    for(let k=0;fixed && k<16;k++)fixed=this.view[k]===matrix[k]
    if(!fixed){
      b.set(a)
      this.view.set(matrix)
      this.known=true
      this.used=0
      return 0
    }
    const key=new Uint32Array(reconstruct,16,16)
    for(let i=0;i<this.used;i++)if(match(key,this.jitter[i],0,16))return 1+i
    if(this.used>=phases)return 0
    this.clear=this.used===0
    this.jitter[this.used].set(key)
    return ++this.used
  }
}
