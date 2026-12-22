/**
 * Non-blocking WebGPU timestamp-query pass profiler.
 * Measures exact GPU execution time per compute/render pass without stalling the pipeline.
 */
export interface PassTiming {
  name: string;
  ms: number;
}

interface QuerySlot {
  querySet: GPUQuerySet;
  resolveBuf: GPUBuffer;
  readBuf: GPUBuffer;
  inFlight: boolean;
  writes: GPUComputePassTimestampWrites[];
  passCount: number;
  names: string[];
  indices: number[];
  entryCount: number;
}

export class WebGPUTimestampProfiler {
  readonly supported: boolean;
  private device: GPUDevice;
  private maxPasses: number;
  private slots: QuerySlot[] = [];
  private activeSlot: QuerySlot | null = null;
  private nextSlotIdx = 0;
  private smoothedMs = new Map<string, number>();
  private orderedNames: string[] = [];
  // Optional benchmarking hook. Capture it at submit so a delayed readback
  // still belongs to the frame that issued the timestamp queries.
  public onPass?: (name: string, ms: number) => void;
  /** Raw timestamp span of the instrumented passes, before smoothing. */
  public onFrame?: (firstNs: bigint, lastNs: bigint) => void;

  /** Approximate scaling factor from local GPU to RTX 3060 Laptop reference budget */
  public scaleTo3060 = 1.0;

  constructor(device: GPUDevice, maxPasses = 12) {
    this.device = device;
    this.maxPasses = maxPasses;
    this.supported = device.features.has('timestamp-query');

    if (this.supported) {
      const numSlots = 3; // triple-buffered non-blocking readback
      const queryCount = maxPasses * 2;
      const byteSize = queryCount * 8;
      for (let i = 0; i < numSlots; i++) {
        const querySet = device.createQuerySet({ type: 'timestamp', count: queryCount });
        this.slots.push({
          querySet,
          writes: Array.from({length: maxPasses}, (_, j) => ({
            querySet, beginningOfPassWriteIndex: j * 2, endOfPassWriteIndex: j * 2 + 1,
          })),
          resolveBuf: device.createBuffer({
            size: byteSize,
            usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
          }),
          readBuf: device.createBuffer({
            size: byteSize,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
          }),
          inFlight: false,
          passCount: 0,
          names: [],
          indices: [],
          entryCount: 0,
        });
      }
    }
  }

  public calibrateForAdapter(adapterDesc: string): void {
    const d = adapterDesc.toLowerCase();
    if (d.includes('5090')) this.scaleTo3060 = 5.0;
    else if (d.includes('5080') || d.includes('4090')) this.scaleTo3060 = 4.2;
    else if (d.includes('5070 ti') || d.includes('4080') || d.includes('7900 xtx')) this.scaleTo3060 = 3.4;
    else if (d.includes('5070') || d.includes('4070') || d.includes('3090') || d.includes('7900') || d.includes('9070') || d.includes('m4 max')) this.scaleTo3060 = 2.6;
    else if (d.includes('3080') || d.includes('4060') || d.includes('7800') || d.includes('m3 max')) this.scaleTo3060 = 1.8;
    else if (d.includes('3070') || d.includes('7700') || d.includes('6800') || d.includes('m4 pro') || d.includes('m2 max')) this.scaleTo3060 = 1.45;
    else if (d.includes('3060') || d.includes('4050') || d.includes('7600') || d.includes('6700') || d.includes('arc a7') || d.includes('m3 pro')) this.scaleTo3060 = 1.0;
    else if (d.includes('2060') || d.includes('3050') || d.includes('1660') || d.includes('m2 pro') || d.includes('m3') || d.includes('m4')) this.scaleTo3060 = 0.72;
    else if (d.includes('1650') || d.includes('1060') || d.includes('m1') || d.includes('m2') || d.includes('780m') || d.includes('680m') || d.includes('iris xe')) this.scaleTo3060 = 0.45;
    else if (d.includes('uhd') || d.includes('vega') || d.includes('intel') || (d.includes('radeon') && !d.includes('rx '))) this.scaleTo3060 = 0.25;
    else this.scaleTo3060 = 1.5;
  }

  public beginFrame(): void {
    this.activeSlot = null;
    if (!this.supported) return;

    for (let i = 0; i < this.slots.length; i++) {
      const idx = (this.nextSlotIdx + i) % this.slots.length;
      const slot = this.slots[idx];
      if (!slot.inFlight && slot.readBuf.mapState === 'unmapped') {
        slot.passCount = 0;
        slot.entryCount = 0;
        this.activeSlot = slot;
        this.nextSlotIdx = (idx + 1) % this.slots.length;
        return;
      }
    }
  }

  public timestampWritesFor(passName: string): GPUComputePassTimestampWrites | undefined {
    const slot = this.activeSlot;
    if (!slot || slot.passCount >= this.maxPasses) return undefined;
    const passIdx = slot.passCount++;
    slot.names[slot.entryCount] = passName;
    slot.indices[slot.entryCount++] = passIdx;
    return slot.writes[passIdx];
  }

  /** Records a skipped half-rate pass as 0.00 ms in-order so EMA reflects true amortized GPU ms with zero UI flicker. */
  public recordSkippedPass(passName: string): void {
    const slot = this.activeSlot;
    if (!slot) return;
    slot.names[slot.entryCount] = passName;
    slot.indices[slot.entryCount++] = -1;
  }

  public endFrame(encoder: GPUCommandEncoder): void {
    const slot = this.activeSlot;
    if (!slot || slot.passCount === 0) return;

    const count = slot.passCount * 2;
    encoder.resolveQuerySet(slot.querySet, 0, count, slot.resolveBuf, 0);
    encoder.copyBufferToBuffer(slot.resolveBuf, 0, slot.readBuf, 0, count * 8);
  }

  public submitAndScheduleRead(): void {
    const slot = this.activeSlot;
    this.activeSlot = null;
    if (!slot || slot.passCount === 0) return;

    const onPass = this.onPass;
    const onFrame = this.onFrame;
    // beginFrame cannot reuse this slot until the readback finishes.
    // Keep skipped and measured pass names in the slot across the await.
    const capturedCount = slot.passCount;
    slot.inFlight = true;
    slot.readBuf
      .mapAsync(GPUMapMode.READ)
      .then(() => {
        const view = new BigInt64Array(slot.readBuf.getMappedRange(0, capturedCount * 16));
        onFrame?.(view[0], view[capturedCount * 2 - 1]);
        const alpha = 0.15;
        for (let i = 0; i < slot.entryCount; i++) this.orderedNames[i] = slot.names[i];
        this.orderedNames.length = slot.entryCount;
        for (let i = 0; i < slot.entryCount; i++) {
          const name = slot.names[i], queryIdx = slot.indices[i];
          let ms = 0.0;
          if (queryIdx >= 0) {
            const dtNs = Number(view[queryIdx * 2 + 1] - view[queryIdx * 2]);
            if (dtNs < 0 || dtNs >= 5e9) continue;
            ms = dtNs * 1e-6;
          }
          onPass?.(name, ms);
          const prev = this.smoothedMs.get(name);
          this.smoothedMs.set(name, prev === undefined ? ms : prev * (1 - alpha) + ms * alpha);
        }
        slot.readBuf.unmap();
        slot.inFlight = false;
      })
      .catch(() => {
        try {
          if (slot.readBuf.mapState === 'mapped') slot.readBuf.unmap();
        } catch {
          // ignore
        }
        slot.inFlight = false;
      });
  }

  public getTimings(): PassTiming[] {
    return this.orderedNames.map((name) => ({
      name,
      ms: this.smoothedMs.get(name) ?? 0,
    }));
  }

  public getTotalMs(): number {
    let total = 0;
    for (const name of this.orderedNames) {
      total += this.smoothedMs.get(name) ?? 0;
    }
    return total;
  }

  public dispose(): void {
    for (const s of this.slots) {
      s.querySet.destroy();
      s.resolveBuf.destroy();
      s.readBuf.destroy();
    }
    this.slots = [];
  }
}
