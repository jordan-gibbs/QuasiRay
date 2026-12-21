// The static spatial index stays intact while a rigid body moves. Its
// compacted BLAS triangle identifies up to four compatible rest samples.
// Called only where the packed trailer was allocated and uploaded.
fn mobileCellAt(p:vec3f,slot:u32,instances:u32)->DirectionalCell{
  let rest=(params.instances[slot].invMatrix*vec4f(p,1.)).xyz;
  return mobileCellLocal(rest,slot,instances);
}

fn mobileCandidates(tri:u32,p:vec3f,slot:u32,instances:u32) -> vec4u {
  let f=arrayLength(&hashIndices)-4u;
  let first=hashIndices[f+2u];
  let base=hashIndices[f+3u];
  let count=hashIndices[f+1u];
  let offset=base+2u*(tri-first);
  if(tri<first || offset+1u>=f-count*8u) {return vec4u(0xffffffffu);}
  let a=hashIndices[offset];
  if(a==0xfffffffeu){
    let cell=mobileCellAt(p,slot,instances).ids;
    let absolute=vec4u(cell.x&65535u,cell.x>>16u,cell.y&65535u,cell.y>>16u);
    return select(vec4u(0xffffffffu),absolute,absolute!=vec4u(65535u));
  }
  let b=hashIndices[offset+1u];
  let ids=vec4u(a&65535u,a>>16u,b&65535u,b>>16u);
  return select(vec4u(0xffffffffu),ids+hashIndices[f],ids<vec4u(count));
}

fn mobileWeight(g:Gaussian, p:vec3f, n:vec3f) -> f32 {
  let cosN=dot(g.normalRgh.xyz,n);
  let delta=g.posArea.xyz-p;
  let area=max(1e-7,g.posArea.w);
  let d2=dot(delta,delta)/area;
  if(cosN<=0.80 || d2>=4.0) {return 0.0;}
  let depth=max(abs(dot(delta,n)),abs(dot(delta,g.normalRgh.xyz)));
  let plane=min(.003,.015*sqrt(area));
  if(depth>plane+sqrt(max(0.,.72*(1.-cosN)*dot(delta,delta)))){return 0.;}
  let w=cosN*cosN*(1.0-0.25*d2);
  return w*w/(0.2+d2);
}
