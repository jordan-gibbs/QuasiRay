import * as THREE from 'three/webgpu';

let cachedDetailPromise: Promise<THREE.CanvasTexture> | null = null;

/**
 * Loads our AI-generated orthographic macro Carrara marble scan (`/assets/photoscans/marble_micro_detail.jpg`),
 * removes low-frequency shading drift via periodic high-pass filtering, applies a smooth toroidal 4-edge
 * wrap blend so tiling is 100% mathematically seamless, and packs a 4-channel micro-detail map:
 *   R = high-pass crystalline mineral grain  [0..1], neutral 0.5
 *   G = Sobel dU micro-normal slope          [0..1], neutral 0.5
 *   B = Sobel dV micro-normal slope          [0..1], neutral 0.5
 *   A = micro-pore roughness breakup delta   [0..1], neutral 0.5
 */
export function loadMarbleMicroDetailTexture(): Promise<THREE.CanvasTexture> {
  if (cachedDetailPromise) return cachedDetailPromise;

  cachedDetailPromise = new Promise<THREE.CanvasTexture>((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      const size = 512;
      const srcCanvas = document.createElement('canvas');
      srcCanvas.width = size;
      srcCanvas.height = size;
      const sctx = srcCanvas.getContext('2d')!;
      sctx.drawImage(img, 0, 0, size, size);
      const srcData = sctx.getImageData(0, 0, size, size).data;

      // 1. Extract grayscale luminance heightfield [0..1]
      const raw = new Float32Array(size * size);
      for (let i = 0; i < size * size; i++) {
        const o = i * 4;
        raw[i] = (0.299 * srcData[o] + 0.587 * srcData[o + 1] + 0.114 * srcData[o + 2]) / 255.0;
      }

      // 2. Separable periodic low-pass (radius 18 px) -> pure high-pass removes any macro drift or vignette
      const R = 18;
      const tmp = new Float32Array(size * size);
      const blur = new Float32Array(size * size);
      const win = 2 * R + 1;
      const mask = size - 1;

      for (let y = 0; y < size; y++) {
        const rowOff = y * size;
        let acc = 0;
        for (let k = -R; k <= R; k++) acc += raw[rowOff + (k & mask)];
        for (let x = 0; x < size; x++) {
          tmp[rowOff + x] = acc / win;
          acc += raw[rowOff + ((x + R + 1) & mask)] - raw[rowOff + ((x - R) & mask)];
        }
      }
      for (let x = 0; x < size; x++) {
        let acc = 0;
        for (let k = -R; k <= R; k++) acc += tmp[((k & mask) * size) + x];
        for (let y = 0; y < size; y++) {
          blur[y * size + x] = acc / win;
          acc += tmp[(((y + R + 1) & mask) * size) + x] - tmp[(((y - R) & mask) * size) + x];
        }
      }

      const hp = new Float32Array(size * size);
      for (let i = 0; i < size * size; i++) {
        hp[i] = raw[i] - blur[i];
      }

      // 3. Toroidal 4-edge seamless cross-fade (blends shifted half-tile copy near borders so tile edges vanish)
      const seamless = new Float32Array(size * size);
      const half = size >> 1;
      const edgeWidth = 0.16;
      const smooth01 = (t: number) => {
        const c = Math.max(0, Math.min(1, t));
        return c * c * (3 - 2 * c);
      };
      for (let y = 0; y < size; y++) {
        const fy = Math.min(y, size - 1 - y) / (size * edgeWidth);
        const wy = smooth01(fy);
        for (let x = 0; x < size; x++) {
          const fx = Math.min(x, size - 1 - x) / (size * edgeWidth);
          const wx = smooth01(fx);
          const w = wx * wy;
          const a = hp[y * size + x];
          const b = hp[((y + half) & mask) * size + ((x + half) & mask)];
          seamless[y * size + x] = a * w + b * (1.0 - w);
        }
      }

      // Normalize RMS variance so strength is consistent and predictable
      let sumSq = 0;
      for (let i = 0; i < seamless.length; i++) sumSq += seamless[i] * seamless[i];
      const std = Math.max(Math.sqrt(sumSq / seamless.length), 1e-4);
      const invNorm = 0.16 / std; // maps +/-3 sigma cleanly inside [-0.48, +0.48]

      // 4. Pack RGBA: R = grain, G = Sobel dU, B = Sobel dV, A = pore/roughness breakup
      const outCanvas = document.createElement('canvas');
      outCanvas.width = size;
      outCanvas.height = size;
      const octx = outCanvas.getContext('2d')!;
      const outImg = octx.createImageData(size, size);
      const d = outImg.data;

      const sampleH = (x: number, y: number) => seamless[((y & mask) * size) + (x & mask)] * invNorm;
      const clampByte = (v: number) => Math.max(0, Math.min(255, Math.round(v * 255)));

      for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
          const hC = sampleH(x, y);
          const tl = sampleH(x - 1, y - 1), tc = sampleH(x, y - 1), tr = sampleH(x + 1, y - 1);
          const ml = sampleH(x - 1, y),                             mr = sampleH(x + 1, y);
          const bl = sampleH(x - 1, y + 1), bc = sampleH(x, y + 1), br = sampleH(x + 1, y + 1);

          const dU = (tr + 2 * mr + br - (tl + 2 * ml + bl)) * 0.42;
          const dV = (bl + 2 * bc + br - (tl + 2 * tc + tr)) * 0.42;
          // Recessed micro-pores (negative hC) become slightly rougher; raised calcite flecks slightly smoother
          const roughDelta = -hC * 1.15;

          const o = (y * size + x) * 4;
          d[o + 0] = clampByte(0.5 + hC);
          d[o + 1] = clampByte(0.5 - dU);
          d[o + 2] = clampByte(0.5 - dV);
          d[o + 3] = clampByte(0.5 + roughDelta);
        }
      }

      octx.putImageData(outImg, 0, 0);
      const tex = new THREE.CanvasTexture(outCanvas);
      tex.colorSpace = THREE.NoColorSpace;
      tex.wrapS = THREE.RepeatWrapping;
      tex.wrapT = THREE.RepeatWrapping;
      tex.minFilter = THREE.LinearMipmapLinearFilter;
      tex.magFilter = THREE.LinearFilter;
      tex.generateMipmaps = true;
      tex.anisotropy = 16;
      tex.needsUpdate = true;
      resolve(tex);
    };
    img.onerror = (e) => reject(new Error(`Failed to load marble_micro_detail.jpg: ${e}`));
    img.src = '/assets/photoscans/marble_micro_detail.jpg';
  });

  return cachedDetailPromise;
}
