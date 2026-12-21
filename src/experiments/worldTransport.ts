import type { WebGPUTimestampProfiler } from '../metrics/gpuTimer';

// One group per receiver. Every segment stores the original endpoint and its
// dynamic override. Keep this limit independent of browser allocation limits.
export const directions = 64;
// Word 0 packs a 7-bit ray count, one aperture bit and the mobile count.
// Word 1 is 1 on initial build, otherwise the union of changed slots << 1.
// Keep word 3 exclusively for movement. The caster pass reads it as a bool.
export function transportLayout(active:boolean, mobile:number, skyMoment:boolean) {
  return (active ? directions | (skyMoment ? 0x80 : 0) : 0) | (mobile << 8);
}
export const bytesPerReceiver = 20 * directions;
// 16 angular blocks and one decoded mean / rotation, each a vec2u.
export const directionalStride = 17 * 8;
const stride = 40; // TLAS_INSTANCE_FLOATS
const labels = ['1w. Static transport', '1w. Dynamic blockers', '1w. Gather 1', '1w. Gather 2', '1w. Gather 3', '1w. Gather 4'];

// Include both endpoints of the motion. A segment behind the old position
// may become visible even when it misses the new bounding box entirely.
export function expandSweptBounds(bounds: Float32Array, old: Float32Array, current: Float32Array, slot: number) {
  const index = slot * stride + 32;
  for (const data of [old, current]) {
    if (data[index+7] < 0.5) continue;
    for (let i = 0; i < 3; i++) {
      bounds[i] = Math.min(bounds[i], data[index+i] - 0.002);
      bounds[i+4] = Math.max(bounds[i+4], data[index+4+i] + 0.002);
    }
  }
}

// Visibility occupies three channels. R and G are independent, B is the
// weighted visibility of all remaining lights. Even an intensity edit can
// change the set of traced emitters, so compare the full descriptors.
export function unchangedVisibility(count: number, oldCount: number,
  lights: Float32Array, oldLights: Float32Array, rects: Float32Array, oldRects: Float32Array) {
  const common = Math.min(count, oldCount);
  let mask = common <= 0 ? 0 : common === 1 ? 1 : common === 2 || count !== oldCount ? 3 : 7;
  for (let light = 0; light < common; ++light) {
    for (let i = light * 8; i < light * 8 + 8; ++i) {
      if (lights[i] !== oldLights[i] || rects[i] !== oldRects[i]) {
        mask &= ~(1 << Math.min(light, 2));
        break;
      }
    }
  }
  return mask;
}

type Bindings = {
  uniform: GPUBuffer, nodes: GPUBuffer, geom: GPUBuffer, shade: GPUBuffer,
  samples: [GPUBuffer, GPUBuffer], meta: GPUBuffer, indices: GPUBuffer,
  environment: GPUTextureView, sampler: GPUSampler,
};

export class WorldTransport {
  private pipelines: GPUComputePipeline[] = [];
  private groups = new Map<number, GPUBindGroup>();
  private movedSlots = 0;
  private dirty = new Float32Array(8);
  private links?: GPUBuffer;
  public short=false; public extra=0; private boundary?: GPUBuffer;
  private baked = false;
  private readonly fastGather:boolean;
  private eligibleSources=0;
  private savedSources=0;
  private readonly gatheredLights = new Uint32Array(128);
  private pendingLights?: Uint32Array;
  // Allocating visibility links only needs the selected layout. Dispatch
  // still waits for the engine readiness barrier, including every world pass.
  private requested = false;
  public get planned() { return this.requested; }
  public get supported() { return this.pipelines.length === (this.directional ? 6 : 5); }
  public get active() { return !!this.links; }
  public get changed() { return this.dirty[0] <= this.dirty[4]; }
  public get status() {
    return this.links ? (this.baked ? 'world' : 'preparing') + ' · ' +
      (this.links.size/20).toLocaleString('en-US') + ' links' : 'live rays';
  }
  private readonly device: GPUDevice;
  public readonly directional: boolean;
  constructor(device: GPUDevice, directional = false, fastGather = false) {
    this.fastGather=fastGather;
    this.device = device;
    this.directional = directional;
    this.clearDirty();
  }

  public async init(module: GPUShaderModule) {
    this.requested = true;
    const entries = ['bakeWorld', 'refitWorld', 'gatherWorld', 'propagateWorld'];
    if (this.directional) entries.push('propagateDirectional');
    entries.push('propagateEarly'); this.pipelines = await Promise.all(entries.map(entryPoint =>
      this.device.createComputePipelineAsync({label:entryPoint,layout:'auto',compute:{module,entryPoint}})));
  }

  public fits(receivers: number) {
    const limits = this.device.limits;
    return Number.isSafeInteger(receivers) && receivers > 0 && receivers <= limits.maxComputeWorkgroupsPerDimension &&
      bytesPerReceiver * receivers <= Math.min(40*1024*1024, limits.maxStorageBufferBindingSize, limits.maxBufferSize);
  }
  public setScene(receivers: number) {
    this.dispose();
    if (!this.planned || !this.fits(receivers)) return;
    const size = bytesPerReceiver * receivers;
    this.boundary = this.device.createBuffer({label:'World boundaries', size:receivers*16*(this.fastGather?10:2), usage:GPUBufferUsage.STORAGE});
    this.links = this.device.createBuffer({
      label:'World visibility',size,usage:GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
  }
  public invalidateBindings() { this.groups.clear(); }
  public moved(old: Float32Array, current: Float32Array, slot: number, motion = true) {
    if (!this.links) return;
    if (!motion) {
      // The motion classifier uses an epsilon. A reused segment
      // needs the exact matrices that the GPU received and the active flag.
      const start = slot * stride;
      let at = start;
      while (at < start + 32 && old[at] === current[at]) ++at;
      if (at === start + 32 && old[start+39] === current[start+39]) return;
    }
    expandSweptBounds(this.dirty,old,current,slot);
    this.movedSlots |= 1 << slot;
  }
  private clearDirty() { this.movedSlots = 0; this.dirty.set([1e30,1e30,1e30,0,-1e30,-1e30,-1e30,0]); }
  public uniforms(data: ArrayBuffer, mobile=0, skyMoment=false) {
    new Uint32Array(data,3152,4).set([transportLayout(this.active,mobile,skyMoment), this.baked ? this.movedSlots << 1 : 1,0,0]);
    new Float32Array(data,3168,8).set(this.dirty);
  }
  // DirectField compares the exact light, basis, sky and instance words.
  // It refuses stochastic blockers and partially updated rigid sweeps.
  // Its clock is the last direct dispatch. Gather 1 can be skipped while
  // direct updates continue, so intersect validity until Gather 1 executes.
  public prepareGather(data:ArrayBuffer, deterministic=false) {
    if (!this.fastGather || !this.links) return;
    const flags=new Uint32Array(data,3200+28,1);
    const direct=flags[0]&0x3fff;
    const count=Math.min(new Uint32Array(data,4,1)[0],8);
    this.pendingLights = new Uint32Array(data,0,3152/4);
    // Only hard, deterministic visibility can survive a prop edit.
    const swept = deterministic && this.changed && this.baked;
    this.eligibleSources=((direct&2)!==0 || swept) ? (1<<count)-1 : 0;
    if (!this.baked) this.savedSources=0;
    this.savedSources &= this.eligibleSources;
    if (swept) {
      // DirectField invalidates its own partial sweeps. The first gather
      // visits every endpoint, so compare against its own last dispatch.
      for (let i=0; i<count; i++) {
        for (let j=i*8;j<i*8+8;j++) {
          if (this.gatheredLights[j]!==this.pendingLights[16+j] ||
              this.gatheredLights[64+j]!==this.pendingLights[724+j]) {
            this.savedSources &= ~(1<<i);
            break;
          }
        }
      }
    } else this.savedSources &= this.changed ? 0 : (direct>>>2);
    // The lower bits still belong to DirectField. This is the surfel
    // packet, separate from the contact phase in the screen-space trace.
    const update=(swept && this.eligibleSources!==0) || this.savedSources!==this.eligibleSources;
    flags[0]=direct | (this.savedSources<<16) | (update?1<<24:0);
  }
  public record(enc: GPUCommandEncoder, profiler: WebGPUTimestampProfiler, source: number,
                instances: number, reuseBoundary: boolean, bindings: Bindings | null, reuseSkyMoment = false) {
    // Aperture directions depend on visibility and receiver orientation only.
    // A relight still runs every propagation step, including the final one.
    const refreshDirections = this.directional && !(reuseSkyMoment && this.baked && !this.changed);
    for(let k=0;k<labels.length+this.extra;k++){const pass=k<3?k:k===labels.length+this.extra-1?5:3+((k-3)&1);
      if (!this.links || !bindings || (this.short && (pass===3 || pass===4)) || (pass === 0 && this.baked) ||
          (pass === 1 && (instances < 2 || (this.baked && !this.changed)))) {
        if(k<=4||pass===5)profiler.recordSkippedPass(labels[pass]);
        continue;
      }
      const input = pass > 2 && pass % 2 ? 1-source : source;
      // Once the links and illumination are unchanged, the sky and
      // unmatched endpoints are invariant. Area-light sources can keep
      // accumulating without retracing the same endpoint shadows.
      // Update the directional table on the last gather only. Interior
      // propagations keep the ordinary pipeline and touch no extra storage.
      const phase = refreshDirections && pass === labels.length - 1 ? 4 :
        pass === 2 && this.baked && !this.changed && reuseBoundary ? 3 : Math.min(pass,3);
      const stage=phase===3 && pass<labels.length-1 ? this.pipelines.length-1 : phase; const pipeline = this.pipelines[stage];
      const key = stage*2 + input;
      let bg = this.groups.get(key);
      if (!bg) {
        const b = bindings;
        const buffer = (binding:number, resource:GPUBuffer) => ({binding,resource:{buffer:resource}});
        const entries: GPUBindGroupEntry[] = [
          buffer(0,b.uniform),buffer(4,b.samples[input]),buffer(12,this.links),
        ];
        if (stage < 3) entries.push(buffer(1,b.nodes),buffer(2,b.geom),buffer(3,b.shade));
        if (stage >= 2) entries.push(buffer(5,b.samples[1-input]),buffer(13,this.boundary!));
        if (stage <= 1) entries.push(buffer(6,b.meta),buffer(7,b.indices));
        // Stages 2/4 do not bind the read-only hash at 6. In the diagnostic
        // only they write angular data into the suffix of the same buffer.
        if (this.directional && (stage === 2 || stage === 4)) entries.push(buffer(14,b.meta));
        if (stage === 2) entries.push(
          {binding:9,resource:b.environment},{binding:10,resource:b.sampler});
        bg = this.device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries});
        this.groups.set(key,bg);
      }
      const p = enc.beginComputePass({label:labels[pass],timestampWrites:profiler.timestampWritesFor(k<=4||pass===5?labels[pass]:'1w. Added gather '+k)});
      p.setPipeline(pipeline);
      p.setBindGroup(0,bg);
      p.dispatchWorkgroups(this.links.size / bytesPerReceiver);
      p.end();
      if (stage===2 && this.fastGather && this.pendingLights) {
        this.savedSources=this.eligibleSources;
        if (this.savedSources) {
          // The frame packet is reused, so copy only the light and rectangle words.
          this.gatheredLights.set(this.pendingLights.subarray(16,80));
          this.gatheredLights.set(this.pendingLights.subarray(724,788),64);
        }
      }
    }
    if (bindings && this.links) {
      this.baked = true;
      this.clearDirty();
    }
  }
  public dispose() {
    this.invalidateBindings();
    this.boundary?.destroy();
    this.boundary = undefined;
    this.links?.destroy();
    this.links = undefined;
    this.baked = false;
    this.pendingLights=undefined;
    this.savedSources=this.eligibleSources=0;
    this.clearDirty();
  }
}
