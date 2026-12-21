// Compare two completed Gaussian irradiance solves in the same normal-
// partitioned world hash used by the renderer. Store scheduling hints only.
// A hash collision can request extra work. It cannot transfer radiance
// across surfaces. The indices cover static receivers only.
@group(0) @binding(0) var<storage,read> fieldNow: array<Gaussian>;
@group(0) @binding(1) var<storage,read> fieldThen: array<Gaussian>;
@group(0) @binding(2) var<storage,read> spans: array<vec2u>;
@group(0) @binding(3) var<storage,read> members: array<u32>;
@group(0) @binding(4) var<storage,read_write> requery: array<u32>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id:vec3u){
  let b=id.x;
  if(b>=arrayLength(&requery)){return;}
  let range=spans[b];
  var peak=0.0;
  var sum=0.0;
  let count=min(range.y,24u);
  for(var i=0u;i<count;i++){
    let index=members[range.x+i];
    let a=fieldThen[index].indirectSu.xyz;
    let c=fieldNow[index].indirectSu.xyz;
    // Match the incident signal, before receiver albedo, in linear RGB.
    // This preserves saturated color shifts that have little luma change.
    let d=length(c-a)/(0.055+max(length(a),length(c)));
    sum+=d;
    peak=max(peak,d);
  }
  let mean=sum/max(f32(count),1.0);
  let refresh=select(peak>0.175 || mean>0.075,peak>0.32 || mean>0.16,qr_transportTrial);
  let longStep=qr_pulse || qr_pulseSoft || qr_pulseWide || qr_fieldCarry;
  let drift=longStep && (peak>0.014 || mean>0.004);
  requery[b]=select(select(0u,select(32u,64u,qr_pulseSoft||qr_fieldCarry),drift),32u,refresh);
}
