import { Box3, BufferGeometry, DoubleSide, Float32BufferAttribute, Group, Matrix4, Mesh, Ray, Vector3, type Object3D } from 'three/webgpu'
import { MeshBVH } from 'three-mesh-bvh'
import type { World } from './world'

type Body = { tree:MeshBVH, bounds:Box3, world:Matrix4, inverse:Matrix4, scale:number, id:number }
export type Hit = { point:Vector3, normal:Vector3, id:number, distance:number }

// Keep one tree per rigid model. Only its matrix and broad-phase box change on drag.
function bake(root:Object3D) {
  const vertices:number[]=[], indices:number[]=[]
  const v=new Vector3(), m=new Matrix4()
  root.updateWorldMatrix(true,true)
  const inv=root.matrixWorld.clone().invert()
  root.traverse(o=>{
    if(!(o instanceof Mesh))return
    m.multiplyMatrices(inv,o.matrixWorld)
    const p=o.geometry.attributes.position, idx=o.geometry.index
    const start=vertices.length/3
    for(let i=0;i<p.count;i++){
      v.fromBufferAttribute(p,i).applyMatrix4(m)
      vertices.push(v.x,v.y,v.z)
    }
    if(idx) for(let i=0;i<idx.count;i++) indices.push(idx.getX(i)+start)
    else for(let i=0;i<p.count;i++) indices.push(i+start)
  })
  const geometry=new BufferGeometry()
  geometry.setAttribute('position',new Float32BufferAttribute(vertices,3))
  geometry.setIndex(indices)
  return new MeshBVH(geometry)
}

const localRay=new Ray()
const localCenter=new Vector3(), nearest={point:new Vector3(),distance:0,faceIndex:0}
export class Space {
  private trees=new Map<string,MeshBVH>()
  private bodies=new Map<number,Body>()
  readonly world:World
  readonly limits:Box3
  constructor(world:World) {
    this.world=world
    this.bind(0,world.shell)
    this.limits=this.localBox(0).expandByScalar(-0.25)
    this.limits.min.y=0.12
    this.sync()
  }
  private bind(id:number, root:Object3D) {
    const key=id===0?'shell':root.name
    let tree=this.trees.get(key)
    if (!tree) {tree=bake(root);this.trees.set(key,tree)}
    this.bodies.set(id,{tree,id,world:root.matrixWorld,inverse:new Matrix4(),scale:1,bounds:new Box3()})
    this.refit(id)
  }
  sync() {
    for(const id of this.bodies.keys()) if(id&&!this.world.objects.has(id))this.bodies.delete(id)
    for(const [id,obj] of this.world.objects){
      if(this.bodies.get(id)?.world!==obj.matrixWorld)this.bind(id,obj)
      else this.refit(id)
    }
  }
  refit(id:number) {
    const b=this.bodies.get(id)!
    b.inverse.copy(b.world).invert()
    b.scale=b.world.getMaxScaleOnAxis()
    b.tree.getBoundingBox(b.bounds).applyMatrix4(b.world)
  }
  localBox(id:number) {return this.bodies.get(id)!.tree.getBoundingBox(new Box3())}
  cast(ray:Ray,ignore=-1,far=100,solid=false):Hit|null {
    let result:Hit|null=null
    for(const body of this.bodies.values()){
      if(body.id===ignore || !ray.intersectsBox(body.bounds) || (solid && this.world.objects.get(body.id)?.name==='Light')) continue
      localRay.copy(ray).applyMatrix4(body.inverse)
      const hit=body.tree.raycastFirst(localRay,DoubleSide,0.0001,far/body.scale)
      if(!hit)continue
      far=hit.distance*body.scale
      const normal=hit.face!.normal.clone().transformDirection(body.world)
      if(normal.dot(ray.direction)>0)normal.negate()
      result={point:hit.point.applyMatrix4(body.world),distance:far,normal,id:body.id}
    }
    return result
  }
  // Return the deepest contact in world metres. Re-query after separating
  // so a tread and its riser can both contribute in one physics step.
  sphereContact(center:Vector3,r:number,normal:Vector3) {
    let depth=0
    for(const b of this.bodies.values()){
      if(b.bounds.distanceToPoint(center)>=r-depth || this.world.objects.get(b.id)?.name==='Light')continue
      localCenter.copy(center).applyMatrix4(b.inverse)
      const hit=b.tree.closestPointToPoint(localCenter,nearest,0,(r-depth)/b.scale)
      if(!hit || hit.distance<1e-8)continue
      depth=r-hit.distance*b.scale
      normal.subVectors(localCenter,hit.point).transformDirection(b.world)
    }
    return depth
  }
  dispose(){for(const tree of this.trees.values())tree.geometry.dispose();this.trees.clear();this.bodies.clear()}
}

const offsets=[[0,0],[0.12,0],[-0.12,0],[0,0.12],[0,-0.12]]
