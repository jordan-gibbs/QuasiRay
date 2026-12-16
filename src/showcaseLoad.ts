import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { loadKitchenOrbitScene } from './scenes/kitchenOrbitScene';
import files from './showcaseFiles.json';

type Asset = { path: string; bytes: number };
const byteTotal = Object.values(files).reduce((sum, asset) => sum + asset.bytes, 0);
const key = 'quasiray.startup.v1';

// Transfer and shader compilation overlap. The last stage includes the scene
// upload and actual GPU completion, so a cached download can't report 100%.
export class ShowcaseLoad {
  private readonly label = document.getElementById('loading-label')!;
  private readonly progress = document.getElementById('load-progress') as HTMLProgressElement;
  private readonly percent = document.getElementById('load-percent')!;
  private readonly eta = document.getElementById('load-time')!;
  private readonly abort = new AbortController();
  private readonly start = performance.now();
  private bytes = 0;
  private firstByte = 0;
  private lastByte = 0;
  private decoded = 0;
  private compiled = 0;
  private finalStart = 0;
  private lastTick = 0;
  private lastBytes = 0;
  private rate = 0;
  private shown = 0;
  private timer = 0;
  // Priors for a first visit only. Retain measured device times locally.
  private gpuMs = 3500;
  private finishMs = 1300;

  constructor() {
    try {
      const saved = JSON.parse(localStorage.getItem(key) || 'null');
      if (saved?.gpu > 0 && saved.gpu < 60000 && saved.finish > 0 && saved.finish < 60000) {
        this.gpuMs = Number(saved.gpu);
        this.finishMs = Number(saved.finish);
      }
    } catch { /* Storage can be disabled. */ }
    this.update();
    this.timer = window.setInterval(() => this.update(), 200);
  }

  private update() {
    const now = performance.now();
    if (this.firstByte && now - this.lastTick >= 180) {
      const rate = (this.bytes - this.lastBytes) / (now - this.lastTick);
      this.rate = this.rate ? this.rate * 0.8 + rate * 0.2 : rate;
      this.lastTick = now;
      this.lastBytes = this.bytes;
    }
    const remaining = Math.max(0, byteTotal - this.bytes);
    const elapsed = now - this.start;
    const compiling = !this.compiled;
    const finalElapsed = this.finalStart ? now - this.finalStart : 0;
    const share = 72 * (1 - remaining / byteTotal) + 10 * this.decoded / Object.keys(files).length +
      (compiling ? 0 : 10) + (this.finalStart ? 5 : 0);
    this.shown = Math.max(this.shown, Math.floor(share));
    this.progress.value = this.shown;
    this.percent.textContent = this.shown + '%';
    const phase = this.finalStart ? 'Rendering first frame' : remaining ? 'Loading scene' :
      compiling ? 'Preparing graphics' : 'Preparing textures';
    if (this.label.textContent !== phase) this.label.textContent = phase;

    const networkMs = remaining && this.rate ? remaining / this.rate : 0;
    const gpuLeft = compiling ? Math.max(0, this.gpuMs - elapsed) : 0;
    const estimate = Math.max(networkMs, gpuLeft) + Math.max(0, this.finishMs - finalElapsed);
    let message: string;
    if (remaining && (!this.rate || this.bytes < 65536)) {
      message = elapsed < 2500 ? 'Estimating time…' : 'Waiting for data…';
    } else if (remaining && now - this.lastByte > 1600) {
      message = 'Waiting for data…';
    } else if (!remaining && ((compiling && !gpuLeft) || finalElapsed >= this.finishMs)) {
      message = 'Finishing on your GPU…';
    } else {
      const seconds = Math.max(1, Math.ceil(estimate / 1000));
      message = seconds >= 90 ? 'About ' + Math.round(seconds / 60) + ' minutes left' :
        'About ' + seconds + (seconds === 1 ? ' second left' : ' seconds left');
    }
    if (message !== this.eta.textContent) this.eta.textContent = message;
  }

  private async read(root: string, asset: Asset): Promise<ArrayBuffer> {
    const response = await fetch(root + asset.path, { signal: this.abort.signal });
    if (!response.ok) throw new Error(asset.path + ' returned ' + response.status);
    const reader = response.body?.getReader();
    if (!reader) throw new Error('No response body for ' + asset.path);
    const data = new Uint8Array(asset.bytes);
    let offset = 0;
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      data.set(value, offset);
      offset += value.byteLength;
      this.bytes += value.byteLength;
      this.lastByte = performance.now();
      if (!this.firstByte) this.firstByte = this.lastTick = this.lastByte;
    }
    if (offset !== asset.bytes) throw new Error('Incomplete asset: ' + asset.path);
    return data.buffer;
  }

  async kitchen(root: string) {
    const parser = new GLTFLoader();
    const [scene, lighting] = await Promise.all([
      loadKitchenOrbitScene(root, {
        loadAsync: async url => {
          const source = url.slice(url.lastIndexOf('/') + 1) as keyof typeof files;
          const gltf = await parser.parseAsync(await this.read(root, files[source]), '');
          this.decoded++;
          return gltf;
        },
      }),
      this.read(root, files.lighting).then(data => { this.decoded++; return data; }),
    ]);
    return { scene, lighting };
  }

  gpuReady() {
    this.compiled = performance.now() - this.start;
    this.update();
  }

  preparingFrame() {
    this.finalStart = performance.now();
    this.update();
  }

  stop() {
    window.clearInterval(this.timer);
    this.abort.abort();
  }

  complete() {
    this.stop();
    this.progress.value = 100;
    this.percent.textContent = '100%';
    try {
      localStorage.setItem(key, JSON.stringify({
        gpu: Math.round(this.compiled),
        finish: Math.round(performance.now() - this.finalStart),
      }));
    } catch { /* Best effort. */ }
  }
}
