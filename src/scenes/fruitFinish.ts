import * as THREE from 'three/webgpu';

/**
 * Derive a thin, uneven wax finish from the scan's registered colour map.
 * The red fruit has very little variation in its packed roughness channel.
 * Separate pale flecks and broader patches from the local pigment colour.
 * Bake once so the G-buffer and reference renderer sample the same 4K map.
 */
export function applyFruitFinish(material: THREE.MeshStandardMaterial, strength: number): void {
  const { map, roughnessMap } = material;
  if (!map?.image || !roughnessMap?.image || strength <= 0) return;
  const src = roughnessMap.image as HTMLImageElement;
  const coating = document.createElement('canvas');
  const field = document.createElement('canvas');
  // The scans share a square UV layout. Leave the original pore normals intact.
  const size = 1024;
  field.width = field.height = size;
  const ctx = field.getContext('2d', { willReadFrequently: true });
  coating.width = src.width;
  coating.height = src.height;
  const dst = coating.getContext('2d');
  if (!ctx || !dst) return;

  ctx.imageSmoothingQuality = 'high';
  const layer = (scale: number) => {
    ctx.drawImage(map.image as CanvasImageSource, 0, 0, scale, scale);
    if (scale !== size) ctx.drawImage(field, 0, 0, scale, scale, 0, 0, size, size);
    return ctx.getImageData(0, 0, size, size);
  };
  const fine = layer(size);
  const medium = layer(128).data;
  const broad = layer(32).data;
  const pixels = fine.data;
  for (let i = 0; i < pixels.length; i += 4) {
    const patch = (medium[i] - broad[i]) * 0.45 + (medium[i + 1] - broad[i + 1]) * 0.55;
    const fleck = Math.max(0, pixels[i + 1] - medium[i + 1]);
    pixels[i] = pixels[i + 2] = 0;
    pixels[i + 1] = strength * THREE.MathUtils.clamp(9 + 0.85 * patch + 1.1 * fleck, 0, 32);
    pixels[i + 3] = 255;
  }
  ctx.putImageData(fine, 0, 0);
  dst.drawImage(src, 0, 0);
  // Add only to perceptual roughness (G). Preserve the other packed channels,
  // sampler, UV transform, and any shared metalness map.
  dst.globalCompositeOperation = 'lighter';
  dst.drawImage(field, 0, 0, src.width, src.height);
  roughnessMap.image = coating;
  roughnessMap.needsUpdate = true;
}
