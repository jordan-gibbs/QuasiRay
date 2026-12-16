import * as THREE from 'three/webgpu';
import { WebGPUPathTracer } from 'three-gpu-pathtracer/webgpu';
import { GpuMetricReadback } from '../metrics/gpuMetricReadback';

export interface ReferenceSnapshot {
  width: number;
  height: number;
  samples: number;
  /** Persistent linear HDR RenderTarget populated cleanly via WebGPUPathTracer.renderTo() */
  renderTarget: THREE.RenderTarget;
  /** Linear HDR texture ready for Three.js TSL sampling (same ACES curve as live!) */
  threeTexture: THREE.Texture;
  /** Tone-mapped ACES [0..1] RGB downsampled to metricReadback resolution for exact FLIP/relMSE */
  metricRGB: Float32Array;
  sceneId: string;
}

export class PathTraceHarness {
  private renderer: THREE.WebGPURenderer;
  private pathTracer: WebGPUPathTracer | null = null;
  private initializedSceneId: string | null = null;
  private building: Promise<void> | null = null;
  private maxBounces = 6;

  public setMaxBounces(value: number): void {
    this.maxBounces = Math.round(Math.min(21, Math.max(4, value)));
    if (this.pathTracer) {
      this.pathTracer.maxBounces = this.maxBounces;
      this.reset();
    }
  }
  public currentSamples = 0;
  public samplesPerSecond = 0;
  public lastFrameMs = 0;

  constructor(renderer: THREE.WebGPURenderer) {
    this.renderer = renderer;
  }

  public async ensureScene(scene: THREE.Scene, camera: THREE.PerspectiveCamera, sceneId: string): Promise<void> {
    // A compare request during progressive initialization must wait for
    // the scene instead of starting a capture with an uninitialized tracer.
    while (this.building) await this.building;
    if (this.pathTracer && this.initializedSceneId === sceneId) {
      this.pathTracer.setCamera(camera);
      this.pathTracer.updateCamera();
      return;
    }

    this.building = this.buildScene(scene, camera, sceneId);
    try {
      await this.building;
    } finally {
      this.building = null;
    }
  }

  private async buildScene(scene: THREE.Scene, camera: THREE.PerspectiveCamera, sceneId: string): Promise<void> {
    if (this.pathTracer) {
      this.pathTracer.dispose();
      this.pathTracer = null;
    }
    const pt = new WebGPUPathTracer(this.renderer);
    try {
      pt.maxBounces = this.maxBounces;
      pt.clampIndirect = 12;
      pt.dynamicLowRes = false;
      pt.minSamples = 1;
      pt.renderDelay = 0;
      pt.fadeDuration = 0;
      pt.adaptiveFrameBudget = true;
      pt.targetFrameTime = 16;
      pt.stableNoise = true;

      pt.addEventListener('progress', (ev: any) => {
        if (ev.samples) {
          this.currentSamples = ev.samples.avg ?? this.currentSamples;
          this.samplesPerSecond = ev.samples.samplesPerSecond ?? this.samplesPerSecond;
        }
      });

      await pt.setScene(scene, camera);
      pt.maxBounces = this.maxBounces;
      this.pathTracer = pt;
      this.initializedSceneId = sceneId;
      this.currentSamples = 0;
    } catch (error) {
      pt.dispose();
      throw error;
    }
  }

  public reset(): void {
    if (!this.pathTracer) return;
    this.pathTracer.reset();
    this.currentSamples = 0;
  }

  public updateCamera(): void {
    if (!this.pathTracer) return;
    this.pathTracer.updateCamera();
    this.currentSamples = 0;
  }

  public updateLights(): void {
    if (!this.pathTracer) return;
    this.pathTracer.updateLights();
    this.currentSamples = 0;
  }

  public updateTransforms(): void {
    if (!this.pathTracer) return;
    this.pathTracer.updateTransforms();
    this.currentSamples = 0;
  }

  public setMaxSamples(maxSamples: number): void {
    if (!this.pathTracer) return;
    this.pathTracer.maxSamples = maxSamples;
  }

  public renderOneStep(): { samples: number; frameTime: number; complete: boolean } {
    if (!this.pathTracer) {
      return { samples: 0, frameTime: 0, complete: false };
    }
    this.pathTracer.renderSample();
    this.lastFrameMs = this.pathTracer.frameTime ?? 0;
    return {
      samples: this.currentSamples,
      frameTime: this.lastFrameMs,
      complete: this.pathTracer.complete,
    };
  }

  public async pollSampleCounts(): Promise<{ avg: number; finished: number; sps: number }> {
    if (!this.pathTracer) return { avg: 0, finished: 0, sps: 0 };
    const counts = await this.pathTracer.getSampleCountsAsync();
    this.currentSamples = counts.avg;
    this.samplesPerSecond = counts.samplesPerSecond;
    return {
      avg: counts.avg,
      finished: counts.finished,
      sps: counts.samplesPerSecond,
    };
  }

  /**
   * Captures the converged linear HDR path-traced accumulation directly into a Three.js RenderTarget
   * via WebGPUPathTracer.renderTo() — zero swapchain copy errors and exact linear HDR match!
   */
  public async captureReferenceSnapshot(
    samples: number,
    sceneId: string,
    metricReadback: GpuMetricReadback
  ): Promise<ReferenceSnapshot | null> {
    if (!this.pathTracer) return null;

    const drawSize = this.renderer.getDrawingBufferSize(new THREE.Vector2());
    const rt = new THREE.RenderTarget(Math.max(2, drawSize.width), Math.max(2, drawSize.height), {
      type: THREE.HalfFloatType,
      format: THREE.RGBAFormat,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      depthBuffer: false,
    });

    const prevTone = this.renderer.toneMapping;
    const prevCS = this.renderer.outputColorSpace;
    this.renderer.toneMapping = THREE.NoToneMapping;
    this.renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
    try {
      this.pathTracer.renderTo(rt, { output: 'accumulated', resize: true });
    } catch (error) {
      rt.dispose();
      throw error;
    } finally {
      this.renderer.outputColorSpace = prevCS;
      this.renderer.toneMapping = prevTone;
    }

    const backend: any = this.renderer.backend;
    const gpuTex: GPUTexture | undefined = backend.get(rt.texture)?.texture;
    let metricRGB: Float32Array = new Float32Array(metricReadback.width * metricReadback.height * 3);
    if (gpuTex) {
      // Wait briefly if a live readback is finishing so reference readback always succeeds
      for (let attempt = 0; attempt < 10; attempt++) {
        const res = await metricReadback.readRGB(gpuTex, true, false);
        if (res) {
          metricRGB = res;
          break;
        }
        await new Promise((r) => setTimeout(r, 15));
      }
    }

    return {
      width: rt.width,
      height: rt.height,
      samples,
      renderTarget: rt,
      threeTexture: rt.texture,
      metricRGB,
      sceneId,
    };
  }

  public invalidateScene(): void {
    this.initializedSceneId = null;
    this.currentSamples = 0;
  }

  public dispose(): void {
    if (this.pathTracer) {
      this.pathTracer.dispose();
      this.pathTracer = null;
    }
    this.initializedSceneId = null;
  }
}
