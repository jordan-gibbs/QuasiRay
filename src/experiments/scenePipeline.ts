// Prepare the passes used by the uploaded scene. An editor can still change
// materials or reconstruction modes synchronously between two frames.
export class ScenePipeline {
  private current?: GPUComputePipeline;
  private pending?: Promise<void>;
  private readonly descriptor: GPUComputePipelineDescriptor;

  private readonly device: GPUDevice;
  constructor(device: GPUDevice, label: string, module: GPUShaderModule,
              entryPoint: string, constants?: Record<string, number>) {
    this.device = device;
    this.descriptor = {label, layout: 'auto', compute: {module, entryPoint, constants}};
  }

  prepare(): Promise<void> {
    if (this.current) return Promise.resolve();
    return this.pending ??= this.device.createComputePipelineAsync(this.descriptor).then(p => {
      // If a synchronous draw raced initialization, retain its pipeline.
      // Auto layouts are exclusive to the pipeline used to create them.
      this.current ??= p;
    }).finally(() => { this.pending = undefined; });
  }

  get(): GPUComputePipeline {
    return this.current ??= this.device.createComputePipeline(this.descriptor);
  }
}
