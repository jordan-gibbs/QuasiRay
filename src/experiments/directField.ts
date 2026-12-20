// One visibility word per receiver, then a planar array of integrated
// rectangles. Place these rows after any directional data and before the rigid grid, whose base
// address is measured from the end of the buffer. No ninth storage binding.
const visibilityBytes = 8, rectangleBytes = 32;
// Keep transport.w unchanged. Other passes also bind it as caster.flags.w.
// The high packet bound has an unused fourth lane in this uniform only.
const flags = (3200+28)/4;
const propOnly = 3164/4;
const rectStart = 2896 / 4, instanceStart = 336 / 4;
const active = 2;
const capacityShift = 10;
const same = (a:Uint32Array,b:Uint32Array,start:number,end:number) => {
  for (let at=start; at<end; ++at) if (a[at]!==b[at]) return false;
  return true;
};

export class DirectField {
  private readonly integral:boolean;
  private capacity = -1;
  private valid = false;
  private readonly previous = new Uint32Array(3152/4);

  constructor(integral:boolean){ this.integral=integral; }

  allocate(count:number, available:number, rectCount:number, triangles:Float32Array) {
    this.valid=false;
    this.capacity=-1;
    const prefix=count*visibilityBytes;
    if (count<=0 || prefix>available) return 0;
    // A blocked stochastic SSS hit is not distinguishable from an opaque
    // blocker in surfelShadow's return value. Never freeze such observations.
    for (let i=11; i<triangles.length; i+=12) if (triangles[i] < -0.05) return 0;
    this.capacity=this.integral
      ? Math.min(8,rectCount,Math.floor((available-prefix)/(count*rectangleBytes))) : 0;
    return prefix+count*this.capacity*rectangleBytes;
  }

  // allocate() rejects stochastic materials even when no rectangle rows are needed.
  get deterministicShadows(){ return this.capacity >= 0; }

  invalidate(){ this.valid=false; }

  // Compare full GPU words against the last *dispatched* direct pass. Tiny
  // edits below the motion classifier's epsilon must still miss the cache.
  prepare(ab:ArrayBuffer,reset:boolean,particles:boolean) {
    const a=new Uint32Array(ab,0,flags+1);
    const b=this.previous;
    a[flags]=a[propOnly]&1;
    if (reset || a[3]<2) this.invalidate();
    if (this.capacity<0 || particles || a[81]!==0 || (a[flags]&1)!==0) {
      // During prop motion the baseline may early-return on only a subset of
      // receivers. Do not publish partially updated visibility as complete.
      this.invalidate();
      return;
    }
    const count=Math.min(8,a[1]);
    let mask=0;
    if (this.valid && a[0]===b[0] && a[1]===b[1] && a[80]===b[80] &&
        same(a,b,8,16) && same(a,b,instanceStart,rectStart)) {
      for (let i=0; i<count; ++i) {
        const light=16+i*8,rect=rectStart+i*8;
        // A changed type can renumber all subsequent rectangle planes.
        if (a[light+3]!==b[light+3]) { mask=0; break; }
        if (same(a,b,light,light+8) && same(a,b,rect,rect+8)) mask|=1<<i;
      }
    }
    a[flags]|=active | (mask<<2) | (this.capacity<<capacityShift);
  }

  commit(ab:ArrayBuffer) {
    if ((new Uint32Array(ab,flags*4,1)[0]&active)===0) return;
    this.previous.set(new Uint32Array(ab,0,this.previous.length));
    this.valid=true;
  }
}

// Auto-layout reflection only sees read/write binding 6 on the trial.
// Other pipelines retain their original read-only storage layout.
export function fieldBinding(enabled:boolean) {
  return `@group(0) @binding(6) var<storage, ${enabled?'read_write':'read'}> hashMeta: array<vec2<u32>>;
fn putField(row:u32, words:vec2u) { ${enabled?'hashMeta[row] = words;':''} }`;
}
