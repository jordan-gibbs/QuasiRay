// Opt-in auxiliary field for rigid BLASes. Existing static receiver and hash
// offsets do not move. The transient WGSL bindings remain unchanged.
//
// hashIndices trailer (u32 words):
//   [static hash ...] [2 packed words per dynamic triangle]
//   [8 words per mobile rest pose] [staticCount, count, firstTriangle, hashLength]
// Each packed word holds two mobile-relative IDs, low half first, invalid=65535.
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
type Geometry=Pick<GpuSceneBvhData,'nodesBuf'|'nodeCount'|'triCount'|'triGeomData'|'triShadeData'|'dynamicInstances'>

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
  bvh:Geometry,staticData:Float32Array,staticIndices:Uint32Array,budget=384
){
  if(staticData.length%stride)throw Error('Expected 28 floats per static Gaussian')
  if(!Number.isSafeInteger(budget)||budget<0)throw Error('Invalid mobile receiver budget')
  const start=performance.now(),staticCount=staticData.length/stride
  // Retain the 32 MiB link ceiling even in the largest opt-in scene.
  const maxCount=Math.min(budget,Math.max(0,32768-staticCount))
  const groups=maxCount&&staticCount?ranges(bvh):[]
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
  const bytes=dynamicTriangles*8+maxCount*(32+2*112+1024+16+32)+16
  const count=slots&&maxCount>=slots&&bytes<=4*1024*1024 ? maxCount : 0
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
      // Zero incident light and confidence before the first solve. Start
      // from the uncompensated base factor. Texture detail belongs to hits.
      data.set(shade.subarray(s+4,s+8),d+16)
      anchors.push({pos:point.clone(),normal:worldNormal.clone(),area:spacing,
        surface:Math.abs(shade[s+23]),idx})
    }
    // Assign compatible anchors to centroid and three corners. Lookup is
    // O(1) for every ray, independent of triangle count or camera motion.
    const linear=new Matrix3().setFromMatrix4(entry.curModelMatrix)
    const center=new Vector3(),corner1=new Vector3(),corner2=new Vector3()
    const probes=[center,point,corner1,corner2]
    const chosen=new Uint16Array(4)
    for(let j=g.first;j<g.end;j++){
      if(!area[j-firstTriangle])continue
      const t=j*geomStride,s=j*shadeStride
      const surface=Math.abs(shade[s+23])
      worldNormal.fromArray(shade,s).applyMatrix3(g.normal).normalize()
      point.fromArray(geom,t).applyMatrix4(entry.curModelMatrix)
      e1.fromArray(geom,t+4).applyMatrix3(linear)
      e2.fromArray(geom,t+8).applyMatrix3(linear)
      center.copy(point).addScaledVector(e1,1/3).addScaledVector(e2,1/3)
      corner1.copy(point).add(e1);corner2.copy(point).add(e2)
      chosen.fill(missing)
      for(let q=0;q<4;q++){
        const test=probes[q]
        let score=Infinity
        for(const a of anchors){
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

// Rasterized primaries have no BLAS triangle ID. Only the mobile directional
// trial uses this small index of nearby receiver IDs, immediately after the
// angular tables in hashMeta. It never changes the layout of hashIndices.
// Each slot occupies 132 vec2u: local min and inverse extent, then 4^3 cells
// of eight 16-bit IDs. Rigid motion preserves both addresses and distances.
export function buildMobileGrid(
  bvh: Pick<Geometry,'dynamicInstances'>,
  field: Pick<ReturnType<typeof buildMobileReceivers>,'count'|'staticCount'|'data'|'indices'>
){
  const {count,staticCount,data,indices}=field
  const rest=indices.length-4-8*count
  const words=8+64*4
  const cells=new Uint32Array(bvh.dynamicInstances.length*words)
  const bounds=new Float32Array(cells.buffer)
  const ids=new Uint16Array(8),d2=new Float64Array(8),center=new Vector3()
  cells.fill(0xffffffff)
  for(const entry of bvh.dynamicInstances){
    const base=(entry.slot-1)*words
    const lo=entry.localBoundsMin,hi=entry.localBoundsMax
    lo.toArray(bounds,base)
    for(let k=0;k<3;k++){
      bounds[base+4+k]=1/Math.max(1e-6,hi.getComponent(k)-lo.getComponent(k))
    }
    // The original rest rows and committed mobile rows have the same order.
    let first=0
    while(first<count&&indices[rest+first*8+3]!==entry.slot)first++
    if(first===count)continue
    let end=first+1
    while(end<count&&indices[rest+end*8+3]===entry.slot)end++
    for(let c=0;c<64;c++){
      center.set(((c&3)+.5)*.25,(((c>>2)&3)+.5)*.25,((c>>4)+.5)*.25)
      center.x=lo.x+(hi.x-lo.x)*center.x
      center.y=lo.y+(hi.y-lo.y)*center.y
      center.z=lo.z+(hi.z-lo.z)*center.z
      center.applyMatrix4(entry.curModelMatrix)
      ids.fill(missing)
      d2.fill(Infinity)
      for(let i=first;i<end;i++){
        const id=staticCount+i,o=id*stride
        const x=data[o]-center.x,y=data[o+1]-center.y,z=data[o+2]-center.z
        const dist=x*x+y*y+z*z
        if(dist>=d2[7])continue
        let k=7
        while(k>0&&dist<d2[k-1]){
          d2[k]=d2[k-1]
          ids[k]=ids[k-1]
          k--
        }
        ids[k]=id
        d2[k]=dist
      }
      for(let k=0;k<4;k++)cells[base+8+c*4+k]=ids[k*2]|(ids[k*2+1]<<16)
    }
  }
  return cells
}
