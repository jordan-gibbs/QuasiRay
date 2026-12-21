// Conservative inner and outer volumes for binary shadow rays. The fit
// stays in the same local frame as the triangles through every rigid refit.
type Point = {x:number, y:number, z:number}
export const SHADOW_BOUND_FLOATS = 8
// Limit temporary storage and topology work on high-density scans.
export const MAX_BOUND_FACES = 65536

export function fitShadowBound(geom:Float32Array, ends:Float32Array, count:number, lo:Point, hi:Point):Float32Array|null {
  if(!Number.isInteger(count) || count<4 || count>MAX_BOUND_FACES || geom.length<12*count || ends.length<6*count)return null
  const dx=hi.x-lo.x, dy=hi.y-lo.y, dz=hi.z-lo.z
  if(!(Math.min(dx,dy,dz)>0))return null
  const bound=new Float32Array([(lo.x+hi.x)*.5,(lo.y+hi.y)*.5,(lo.z+hi.z)*.5,0,2/dx,2/dy,2/dz,0])
  if(!bound.every(Number.isFinite))return null
  const [cx,cy,cz,,sx,sy,sz]=bound
  let ball=1,box=1,outer2=1,orientation=0

  // A direct shadow probe reports glass separately. The comparison must
  // agree with the packed float actually read by the triangle intersector.
  const glass=geom[11]>Math.fround(.05)
  for(let i=0;i<count;i++){
    const p=i*12,q=i*6
    if((geom[p+11]>Math.fround(.05))!==glass)return null
    const x=(geom[p]-cx)*sx, y=(geom[p+1]-cy)*sy, z=(geom[p+2]-cz)*sz
    const ux=geom[p+4]*sx, uy=geom[p+5]*sy, uz=geom[p+6]*sz
    const vx=geom[p+8]*sx, vy=geom[p+9]*sy, vz=geom[p+10]*sz
    const nx=uy*vz-uz*vy, ny=uz*vx-ux*vz, nz=ux*vy-uy*vx
    const h=nx*x+ny*y+nz*z
    if(i===0)orientation=Math.sign(h)
    const face=h*orientation
    if(!(face>0))return null
    // All oriented faces must see the center from the same side. The
    // support of a radius-r ball is r*|n|2 and a cube's is r*|n|1.
    ball=Math.min(ball,face/Math.sqrt(nx*nx+ny*ny+nz*nz))
    box=Math.min(box,face/(Math.abs(nx)+Math.abs(ny)+Math.abs(nz)))
    if(ball<.2)return null
    const bx=(ends[q]-cx)*sx,by=(ends[q+1]-cy)*sy,bz=(ends[q+2]-cz)*sz
    const ex=(ends[q+3]-cx)*sx,ey=(ends[q+4]-cy)*sy,ez=(ends[q+5]-cz)*sz
    if(!(Math.max(Math.abs(x),Math.abs(y),Math.abs(z),Math.abs(bx),Math.abs(by),Math.abs(bz),
                  Math.abs(ex),Math.abs(ey),Math.abs(ez))<=1.0001))return null
    if(Math.max(Math.abs(x+ux-bx),Math.abs(y+uy-by),Math.abs(z+uz-bz),
                Math.abs(x+vx-ex),Math.abs(y+vy-ey),Math.abs(z+vz-ez))>1e-5)return null
    outer2=Math.max(outer2,x*x+y*y+z*z,bx*bx+by*by+bz*bz,ex*ex+ey*ey+ez*ez)
  }
  // A closed oriented surface with consistently signed face distances
  // encloses the center. No triangle cuts either inner volume. Reject any
  // boundary, unpaired seam or edge with more than two incident faces.
  if(!isClosed(geom,ends,count,bound))return null
  // Use the larger inscribed volume. Negative selects the box in WGSL.
  bound[3]=.998*(box**3>Math.PI/6*ball**3?-box:ball)
  // A negative outer value identifies a uniformly transmissive shell.
  bound[7]=(glass?-1:1)*outer2*1.002
  return bound.every(Number.isFinite)?bound:null
}

// Check topology only after the cheaper plane tests have passed.
function isClosed(geom:Float32Array, ends:Float32Array, count:number, bound:Float32Array) {
  const [cx,cy,cz,,sx,sy,sz]=bound
  // Work with the authored endpoints for adjacency. Adding a rounded edge
  // back to a rounded origin can split otherwise identical vertices.
  // At most three new vertices and three new edges per triangle. Open
  // addressing keeps the tables below 75% load even for an open mesh.
  // Always compare the full key on collisions. Keep IDs one-based.
  const size=2**Math.ceil(Math.log2(count*4)), mask=size-1
  const vertices=new Float64Array(3*size)
  const slots=new Uint8Array(size)
  const edges=new Float64Array(size)
  let unpaired=0
  const mix=(x:number,y:number,z:number)=>{
    const h=Math.imul(x,73856093)^Math.imul(y,19349663)^Math.imul(z,83492791)
    return (h^(h>>>16))&mask
  }
  function vertex(x:number,y:number,z:number){
    // UV seams at the poles can differ by sin(pi) in local coordinates.
    x=Math.round(x*1e12); y=Math.round(y*1e12); z=Math.round(z*1e12)
    let i=mix(x,y,z)
    while(slots[i]){
      const p=3*i
      if(vertices[p]===x && vertices[p+1]===y && vertices[p+2]===z)return i+1
      i=(i+1)&mask
    }
    slots[i]=1
    vertices[i*3]=x;vertices[i*3+1]=y;vertices[i*3+2]=z
    return i+1
  }
  function edge(a:number,b:number){
    if(a===b)return false
    // Each directed edge must have exactly one reversed partner. The
    // positive key is exact in f64 even at the face limit. Use a second
    // range for matched pairs so a third incident face is rejected.
    const lo=Math.min(a,b),hi=Math.max(a,b)
    const key=lo*size+hi, signed=a<b?key:-key
    let i=mix(lo,hi,0)
    while(edges[i]){
      const prior=edges[i]
      if(prior===-signed){edges[i]=key+size*size;unpaired--;return true}
      if(prior===signed || prior===key+size*size)return false
      i=(i+1)&mask
    }
    edges[i]=signed
    unpaired++
    return true
  }
  for(let i=0;i<count;i++){
    const p=i*12,q=i*6
    const a=vertex((geom[p]-cx)*sx,(geom[p+1]-cy)*sy,(geom[p+2]-cz)*sz)
    const b=vertex((ends[q]-cx)*sx,(ends[q+1]-cy)*sy,(ends[q+2]-cz)*sz)
    const c=vertex((ends[q+3]-cx)*sx,(ends[q+4]-cy)*sy,(ends[q+5]-cz)*sz)
    if(!edge(a,b)||!edge(b,c)||!edge(c,a))return false
  }
  return unpaired===0
}
