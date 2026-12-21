// A blocker X of a directional light satisfies X - O = t*(D + r*B)
// with t > tMin and B in the unit disk normal to D. In any transverse
// direction U this implies dot(r*D ± U, X-O) >= 0. Project vertices on
// eight such planes and depth. A failed test rejects a whole child.
// Surviving leaves still use the original 128 sample positions on the disk.
struct HullNode {
  left:vec4f, right:vec4f, bottom:vec4f, top:vec4f, depth:vec4f,
  sw:vec4f, ne:vec4f, se:vec4f, nw:vec4f, children:vec4u,
}
@group(0) @binding(32) var<storage,read_write> sunHulls:array<HullNode>;
@group(0) @binding(33) var<storage,read> hullPlan:array<u32>;

fn hullReduce(v:vec4f)->f32{return max(max(v.x,v.y),max(v.z,v.w));}
fn directionsXY(q:vec3f)->vec4f{return q.z+vec4f(q.x,-q.x,q.y,-q.y);}
fn directionsUV(q:vec3f)->vec4f{
  let uv=vec2f(q.x+q.y,q.x-q.y)*.70710678118655;
  return q.z+vec4f(uv.x,-uv.x,uv.y,-uv.y);
}

// The CPU records one dispatch per height of this wide tree. Children
// are finalized in an earlier dispatch. No thread writes its own inputs.
@compute @workgroup_size(64)
fn fitHulls(@builtin(global_invocation_id) gid:vec3u){
  if(gid.x>=arrayLength(&hullPlan)){return;}
  let offset=arrayLength(&bvhNodes)-arrayLength(&sunHulls);
  let item=hullPlan[gid.x];
  let id=item&0xffffffu;
  let obj=params.instances[item>>24u];
  let light=params.lights[0];
  let d=light.posType.xyz/max(length(light.posType.xyz),1e-5);
  let basis=transpose(buildTBN(d));
  let children=bvhNodes[id].slotInfo;
  var result:HullNode;
  result.children=children;
  for(var j=0u;j<4u;j++){
    let child=children[j];
    var a=vec4f(-1e30);
    var b=vec4f(-1e30);
    var z= -1e30;
    if(child>>24u!=0u){
      let begin=child&0xffffffu;
      for(var i=begin;i<begin+(child>>24u);i++){
        let tg=triGeom[i];
        for(var k=0u;k<3u;k++){
          let local=tg.v0.xyz+select(vec3f(0.),select(tg.e1.xyz,tg.e2.xyz,k==2u),k!=0u);
          let vertex=(obj.worldMatrix*vec4f(local,1.)).xyz;
          let p=basis*vertex;
          let eps=.00002*(1.+max(abs(vertex.x),max(abs(vertex.y),abs(vertex.z))));
          let q=vec3f(p.xy,p.z*light.colorInt.w+eps);
          a=max(a,directionsXY(q));
          b=max(b,directionsUV(q));
          z=max(z,p.z+eps);
        }
      }
    }else if(child!=0u){
      let h=sunHulls[child-offset];
      a=vec4f(hullReduce(h.left),hullReduce(h.right),hullReduce(h.bottom),hullReduce(h.top));
      b=vec4f(hullReduce(h.sw),hullReduce(h.ne),hullReduce(h.se),hullReduce(h.nw));
      z=hullReduce(h.depth);
    }
    result.left[j]=a.x; result.right[j]=a.y;
    result.bottom[j]=a.z; result.top[j]=a.w;
    result.depth[j]=z;
    result.sw[j]=b.x; result.ne[j]=b.y;
    result.se[j]=b.z; result.nw[j]=b.w;
  }
  sunHulls[id-offset]=result;
}

fn hullVisits(node:u32,q:vec3f,z:f32)->vec4u{
  let a=directionsXY(q);
  let b=directionsUV(q);
  let offset=arrayLength(&bvhNodes)-arrayLength(&sunHulls);
  let t=sunHulls[node-offset];
  let valid=(t.depth>=vec4f(z))&(t.left>=vec4f(a.x))&(t.right>=vec4f(a.y))&
    (t.bottom>=vec4f(a.z))&(t.top>=vec4f(a.w))&(t.sw>=vec4f(b.x))&
    (t.ne>=vec4f(b.y))&(t.se>=vec4f(b.z))&(t.nw>=vec4f(b.w));
  return select(vec4u(0u),t.children,valid);
}
