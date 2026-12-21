// Receiver field for rigid BLASes. Existing static receiver and hash offsets
// do not move. A scene consisting entirely of rigid objects has no prefix.
//
// hashIndices trailer (u32 words):
//   [static hash ...] [2 packed words per dynamic triangle]
//   [8 words per mobile rest pose] [staticCount, count, firstTriangle, hashLength]
// Each word holds two relative IDs, low half first, invalid=65535. The
// reserved first word 0xfffffffe selects spatial lookup on broad triangles.
// Rest rows hold local point (3xf32), slot (u32), local face normal and area
// (4xf32). Slot must not be encoded in emissiveId.w, which stores confidence.
import { Matrix3, Vector3 } from 'three/webgpu'
import type { GpuSceneBvhData } from './gpuSceneBvh'

const stride=28, geomStride=12, shadeStride=24, nodeWords=28
const missing=0xffff
const fract=(n:number)=>n-Math.floor(n)
type Instance=GpuSceneBvhData['dynamicInstances'][number]
type Range={entry:Instance, first:number, end:number, area:number, normal:Matrix3, scale:number}
type Anchor={pos:Vector3,normal:Vector3,area:number,surface:number,idx:number}
type Atlas=Pick<GpuSceneBvhData,'atlasRects'|'atlasData'|'atlasWidth'|'atlasHeight'|'atlasTexCount'>
type Geometry=Pick<GpuSceneBvhData,'nodesBuf'|'nodeCount'|'triCount'|'triGeomData'|'triShadeData'|'dynamicInstances'> & Partial<Atlas>

const srgb=Float32Array.from({length:256},(_,i)=>{
  const x=i/255
  return x<=.04045 ? x/12.92 : ((x+.055)/1.055)**2.4
})

// Match sampleHitAlbedo at this receiver's rest-space barycentrics. The
// mesh builder has already applied UV transforms. Hardware decodes sRGB
// before interpolation and the atlas gutters repeat the edge texels.
function tintReceiver(bvh:Geometry,shade:Float32Array,s:number,u:number,v:number,data:Float32Array,d:number){
  const slot=shade[s+18]
  if(slot<0 || slot>=(bvh.atlasTexCount??0))return // factor already includes any unpacked map
  const {atlasRects:rect,atlasData:p,atlasWidth:w,atlasHeight:h}=bvh
  if(!rect||!p||!w||!h)return
  const tile=4*slot
  const a=fract(shade[s+12]*(1-u-v)+shade[s+14]*u+shade[s+16]*v)
  const b=fract(shade[s+13]*(1-u-v)+shade[s+15]*u+shade[s+17]*v)
  const x=(rect[tile]+rect[tile+2]*a)*w-.5
  const y=(rect[tile+1]+rect[tile+3]*(shade[s+19]>.5?1-b:b))*h-.5
  // Leave the factor untouched on invalid UVs or an incomplete tile.
  if(!(x>=0 && y>=0 && x<w-1 && y<h-1))return
  const x0=Math.floor(x),y0=Math.floor(y)
  const tx=x-x0,ty=y-y0
  const first=4*(y0*w+x0)
  for(let c=0;c<3;c++){
    const i=first+c,j=i+4*w
    const top=srgb[p[i]]*(1-tx)+srgb[p[i+4]]*tx
    const bottom=srgb[p[j]]*(1-tx)+srgb[p[j+4]]*tx
    data[d+c]*=top*(1-ty)+bottom*ty
  }
}

// A probe can only use a sample within two receiver spacings. Insert each
// sample in the cells touched by that radius, in original order to preserve
// tie breaks. Hash collisions only enlarge the exact candidate test.
function localAnchors(anchors:Anchor[],spacing:number){
  const radius=2*Math.sqrt(spacing)
  const scale=1/(radius*2)
  const key=(x:number,y:number,z:number)=>Math.imul(x,73856093)^Math.imul(y,19349663)^Math.imul(z,83492791)
  const bins=new Map<number,Anchor[]>()
  for(const a of anchors){
    const {x,y,z}=a.pos
    const i=Math.floor((x-radius)*scale),j=Math.floor((y-radius)*scale),k=Math.floor((z-radius)*scale)
    for(let cell=0;cell<8;cell++){
      const id=key(i+(cell&1),j+((cell>>1)&1),k+(cell>>2))
      const bin=bins.get(id)
      if(bin)bin.push(a)
      else bins.set(id,[a])
    }
  }
  const empty:Anchor[]=[]
  return (p:Vector3)=>bins.get(key(Math.floor(p.x*scale),Math.floor(p.y*scale),Math.floor(p.z*scale)))??empty
}

// Derive final *global* ranges from the compacted leaf IDs. The builder can
// discard triangles, flatten instancing and permute leaves, so the source
// Object3D triangle count and original vertex offsets are not valid here.
function ranges(bvh:Geometry):Range[] {
  const words=new Uint32Array(bvh.nodesBuf)
  const out:Range[]=[]
  const roots=bvh.dynamicInstances
  for(let i=0;i<roots.length;i++){
    const entry=roots[i]
    const endNode=roots[i+1]?.blasRoot??bvh.nodeCount
    let first=bvh.triCount,end=0,count=0
    for(let node=entry.blasRoot;node<endNode;node++){
      for(let k=node*nodeWords+24;k<node*nodeWords+28;k++){
        const meta=words[k],n=meta>>>24
        if(!n)continue
        const start=meta&0xffffff
        first=Math.min(first,start)
        end=Math.max(end,start+n)
        count+=n
      }
    }
    if(!count||end-first!==count||end>bvh.triCount||(i>0&&first!==out[i-1].end))return []
    const world=entry.curModelMatrix
    out.push({entry,first,end,area:0,normal:new Matrix3().getNormalMatrix(world),
      scale:Math.abs(world.determinant())})
  }
  return out.at(-1)?.end===bvh.triCount ? out : []
}

export function buildMobileReceivers(
  bvh:Geometry,staticData:Float32Array,staticIndices:Uint32Array,budget=384,spatial=false
){
  if(staticData.length%stride)throw Error('Expected 28 floats per static Gaussian')
  if(!Number.isSafeInteger(budget)||budget<0)throw Error('Invalid mobile receiver budget')
  const start=performance.now(),staticCount=staticData.length/stride
  // 64 links of 20 bytes each fit at most 32768 rows in the 40 MiB pool.
  const maxCount=Math.min(budget,Math.max(0,32768-staticCount))
  const groups=maxCount?ranges(bvh):[]
  const firstTriangle=groups[0]?.first??bvh.triCount
  const dynamicTriangles=bvh.triCount-firstTriangle
  const geom=bvh.triGeomData,shade=bvh.triShadeData
  const area=new Float64Array(dynamicTriangles)
  const point=new Vector3(),e1=new Vector3(),e2=new Vector3(),face=new Vector3()
  const worldNormal=new Vector3()
  let total=0,eligible=0,slots=0
  for(const g of groups){
    if(!(g.scale>1e-12))continue
    for(let tri=g.first;tri<g.end;tri++){
      const t=tri*geomStride,s=tri*shadeStride
      // Unsupported lobes and emitters keep their existing live shader.
      if(shade[s+7]>=.94||Math.abs(shade[s+11])>.05||
        shade[s+8]**2+shade[s+9]**2+shade[s+10]**2>.000001)continue
      e1.fromArray(geom,t+4)
      e2.fromArray(geom,t+8)
      const size=face.crossVectors(e1,e2).applyMatrix3(g.normal).length()*.5*g.scale
      if(!Number.isFinite(size)||size<1e-10)continue
      area[tri-firstTriangle]=size
      g.area+=size
      eligible++
    }
    if(g.area>0){slots++;total+=g.area}
  }

  // A short footer also marks an inactive cache. A huge dynamic mesh can
  // consume more memory in the triangle lookup than in the actual field.
  // Keep the extra allocation bounded, reducing density before falling back.
  // Includes two radiance rows, prior field, 64 links, directional data,
  // boundary terms and up to three grid cells per receiver plus slot headers.
  const fixedBytes=dynamicTriangles*8+16+groups.length*(32+64*16)
  const perReceiver=32+3*112+64*20+424+160+3*16
  const available=Math.min(maxCount,Math.floor((4*1024*1024-fixedBytes)/perReceiver))
  const count=slots&&available>=slots ? available : 0
  const bytes=fixedBytes+count*perReceiver
  const data=new Float32Array(staticData.length+count*stride)
  data.set(staticData)
  const base=staticIndices.length
  const rest=base+(count?2*dynamicTriangles:0)
  const footer=rest+count*8
  const indices=new Uint32Array(footer+4)
  const floats=new Float32Array(indices.buffer)
  indices.set(staticIndices)
  indices.fill(0xffffffff,base,rest)
  indices.set([staticCount,count,firstTriangle,base],footer)
  let assigned=0,coveredArea=0,supported=0
  const floor=slots?Math.min(8,Math.floor(count/slots)):0
  const free=count-floor*slots
  let running=0

  for(const g of groups){
    if(!count||!g.area)continue
    const {entry}=g
    const members=floor+Math.round((running+g.area)/total*free)-Math.round(running/total*free)
    running+=g.area
    const spacing=g.area/members
    let tri=g.first,cdf=area[tri-firstTriangle]
    const anchors:Anchor[]=[]
    for(let k=0;k<members;k++){
      const target=spacing*(k+.5)
      while(tri<g.end-1&&cdf<target)cdf+=area[++tri-firstTriangle]
      const t=tri*geomStride,s=tri*shadeStride
      const u=Math.sqrt(fract((k+1)*.7548776662466927)),b=fract((k+1)*.5698402909980532)
      point.fromArray(geom,t).addScaledVector(e1.fromArray(geom,t+4),u*(1-b))
        .addScaledVector(e2.fromArray(geom,t+8),u*b)
      face.fromArray(shade,s).normalize()
      worldNormal.copy(face).applyMatrix3(g.normal)
      const jacobian=g.scale*worldNormal.length()
      worldNormal.normalize()
      const idx=assigned++,r=rest+idx*8,d=(staticCount+idx)*stride
      point.toArray(floats,r)
      indices[r+3]=entry.slot
      face.toArray(floats,r+4)
      floats[r+7]=spacing/jacobian
      point.applyMatrix4(entry.curModelMatrix)
      point.toArray(data,d)
      data[d+3]=spacing
      worldNormal.toArray(data,d+4)
      data[d+7]=shade[s+3]
      // Outgoing light carries this patch's reflectance to the next hit.
      // Stored incident irradiance stays untinted for the visible surface.
      data.set(shade.subarray(s+4,s+8),d+16)
      tintReceiver(bvh,shade,s,u*(1-b),u*b,data,d+16)
      anchors.push({pos:point.clone(),normal:worldNormal.clone(),area:spacing,
        surface:Math.abs(shade[s+23]),idx})
    }
    // Assign compatible anchors to centroid and three corners. Lookup is
    // O(1) for every ray, independent of triangle count or camera motion.
    const linear=new Matrix3().setFromMatrix4(entry.curModelMatrix)
    const center=new Vector3(),corner1=new Vector3(),corner2=new Vector3()
    const probes=[center,point,corner1,corner2]
    const chosen=new Uint16Array(4)
    const nearby=members*(g.end-g.first)>16384 ? localAnchors(anchors,spacing) : undefined
    for(let j=g.first;j<g.end;j++){
      if(!area[j-firstTriangle])continue
      const t=j*geomStride,s=j*shadeStride
      const surface=Math.abs(shade[s+23])
      worldNormal.fromArray(shade,s).applyMatrix3(g.normal).normalize()
      point.fromArray(geom,t).applyMatrix4(entry.curModelMatrix)
      e1.fromArray(geom,t+4).applyMatrix3(linear)
      e2.fromArray(geom,t+8).applyMatrix3(linear)
      // On a large triangle the centroid and corners leave most hits
      // outside the kernel. Route those triangles to the rest-space grid.
      if(spatial && area[j-firstTriangle]>spacing*2){
        indices[base+2*(j-firstTriangle)]=0xfffffffe
        supported++
        coveredArea+=area[j-firstTriangle]
        continue
      }
      center.copy(point).addScaledVector(e1,1/3).addScaledVector(e2,1/3)
      corner1.copy(point).add(e1);corner2.copy(point).add(e2)
      chosen.fill(missing)
      for(let q=0;q<4;q++){
        const test=probes[q]
        let score=Infinity
        for(const a of nearby?nearby(test):anchors){
          if(a.surface!==surface||a.idx===chosen[0]||a.idx===chosen[1]||a.idx===chosen[2])continue
          const angle=a.normal.dot(worldNormal)
          if(angle<.80)continue
          const dx=test.x-a.pos.x,dy=test.y-a.pos.y,dz=test.z-a.pos.z
          const d2=dx*dx+dy*dy+dz*dz
          if(d2>4*a.area||d2>=score)continue
          const depth=Math.max(Math.abs(dx*worldNormal.x+dy*worldNormal.y+dz*worldNormal.z),
            Math.abs(dx*a.normal.x+dy*a.normal.y+dz*a.normal.z))
          // Near-parallel faces must be coplanar, even in one multi-layer
          // mesh. Permit curvature in proportion to the normal deviation.
          if(depth>Math.min(.002,Math.sqrt(a.area)*.01)+Math.sqrt(Math.max(0,.65*(1-angle)*d2)))continue
          const rank=d2+12*depth*depth
          if(rank<score){score=rank;chosen[q]=a.idx}
        }
      }
      const k=base+2*(j-firstTriangle)
      indices[k]=chosen[0]|(chosen[1]<<16)
      indices[k+1]=chosen[2]|(chosen[3]<<16)
      if(indices[k]!==0xffffffff||indices[k+1]!==0xffffffff){
        supported++
        coveredArea+=area[j-firstTriangle]
      }
    }
  }
  if(assigned!==count)throw Error('Inconsistent mobile receiver count')
  return {data,indices,count,staticCount,firstTriangle,stats:{
    dynamicTriangles,eligible,supported,slots,coverage:total?coveredArea/total:0,
    bytes:count?bytes:16,buildMs:performance.now()-start
  }}
}

// Spatial lookup in rest space for primary hits and triangles spanning
// many samples. Each cell packs eight closest absolute u16 receiver IDs.
// Headers live at the end of hashMeta, after the optional directional and
// direct fields. Relative offsets count vec2u rows backwards from the end.
export function buildMobileGrid(
  bvh: Pick<Geometry,'dynamicInstances'>,
  field: Pick<ReturnType<typeof buildMobileReceivers>,'count'|'staticCount'|'data'|'indices'>
){
  const {count,staticCount,data,indices}=field
  const rest=indices.length-4-8*count
  const slots=bvh.dynamicInstances
  let words=0
  const layouts=slots.map(entry=>{
    let first=0
    while(first<count&&indices[rest+first*8+3]!==entry.slot)first++
    let end=first
    while(end<count&&indices[rest+end*8+3]===entry.slot)end++
    const members=end-first
    const extent=entry.localBoundsMax.clone().sub(entry.localBoundsMin)
    const offset=words
    const dims=[4,4,4]
    if(members>32){
      const spacing=Math.sqrt(Math.max(data[(staticCount+first)*stride+3],1e-9))
      const m=entry.curModelMatrix
      const axis=new Vector3()
      for(let j=0;j<3;j++){
        const length=extent.getComponent(j)*axis.setFromMatrixColumn(m,j).length()
        dims[j]=Math.max(2,Math.min(48,Math.ceil(1.4*length/spacing)))
      }
      // Bound total storage for thin sheets, filaments and hollow objects.
      while(dims[0]*dims[1]*dims[2]>members*3)dims[dims.indexOf(Math.max(...dims))]--
    }
    words+=4*dims[0]*dims[1]*dims[2]
    return {entry,first,end,offset,extent,dims}
  })
  const cells=new Uint32Array(words+slots.length*8)
  const bounds=new Float32Array(cells.buffer)
  const ids=new Uint16Array(8),d2=new Float64Array(8),center=new Vector3()
  cells.fill(0xffffffff)
  for(const {entry,first,end,offset,extent,dims:[nx,ny,nz]} of layouts){
    const base=words+(entry.slot-1)*8
    const lo=entry.localBoundsMin
    lo.toArray(bounds,base)
    cells[base+3]=(cells.length-offset)/2
    for(let k=0;k<3;k++)bounds[base+4+k]=1/Math.max(1e-6,extent.getComponent(k))
    cells[base+7]=nx|(ny<<8)|(nz<<16)
    if(first===end)continue
    for(let c=0;c<nx*ny*nz;c++){
      center.set((c%nx+.5)/nx,(Math.floor(c/nx)%ny+.5)/ny,(Math.floor(c/(nx*ny))+.5)/nz)
      center.multiply(extent).add(lo).applyMatrix4(entry.curModelMatrix)
      ids.fill(missing)
      d2.fill(Infinity)
      for(let i=first;i<end;i++){
        const id=staticCount+i,o=id*stride
        const x=data[o]-center.x,y=data[o+1]-center.y,z=data[o+2]-center.z
        const dist=x*x+y*y+z*z
        if(dist>=d2[7])continue
        let k=7
        while(k>0&&dist<d2[k-1]){d2[k]=d2[k-1];ids[k]=ids[k-1];k--}
        ids[k]=id
        d2[k]=dist
      }
      for(let k=0;k<4;k++)cells[offset+c*4+k]=ids[k*2]|(ids[k*2+1]<<16)
    }
  }
  return cells
}
