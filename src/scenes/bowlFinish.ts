import * as THREE from 'three/webgpu';

/**
 * The bowl scan carries very dark shading under its lip. Correct that broad
 * variation once, before mip generation, so its grain survives minification.
 * Use one gain for all channels to keep the wood's original hue.
 */
export function applyCarvedWoodFinish(material: THREE.MeshStandardMaterial): void {
  material.normalScale.multiplyScalar(0.68);
  material.roughness *= 0.97;
  const tex = material.map;
  if (!tex?.image) return;
  const src = tex.image as HTMLImageElement;
  const canvas = document.createElement('canvas');
  canvas.width = src.width;
  canvas.height = src.height;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) return;

  // A 32-texel neighborhood on the 4K map separates the grain from the
  // broad changes in pigment. Work in strips to bound temporary memory.
  const field = document.createElement('canvas');
  field.width = field.height = 128;
  const low = field.getContext('2d');
  if (!low) return;
  low.imageSmoothingQuality = 'high';
  low.drawImage(src, 0, 0, field.width, field.height);
  ctx.drawImage(field, 0, 0, canvas.width, canvas.height);

  const gain = Float32Array.from({ length: 256 }, (_, luma) =>
    THREE.MathUtils.clamp((120 / Math.max(1, luma)) ** 0.82, 0.98, 2.05)
  );
  for (let y = 0; y < src.height; y += 128) {
    const h = Math.min(128, src.height - y);
    const broad = ctx.getImageData(0, y, src.width, h).data;
    ctx.drawImage(src, 0, y, src.width, h, 0, y, src.width, h);
    const strip = ctx.getImageData(0, y, src.width, h);
    const data = strip.data;
    for (let i = 0; i < data.length; i += 4) {
      const avg = (54 * broad[i] + 183 * broad[i + 1] + 19 * broad[i + 2]) >> 8;
      const local = (54 * data[i] + 183 * data[i + 1] + 19 * data[i + 2]) >> 8;
      // Stop dark padding between UV islands from adding a bright outline.
      const g = gain[Math.max(local - 12, avg)];
      data[i] *= g;
      data[i + 1] *= g;
      data[i + 2] *= g;
    }
    ctx.putImageData(strip, 0, y);
  }
  tex.image = canvas;
  tex.needsUpdate = true;
}
