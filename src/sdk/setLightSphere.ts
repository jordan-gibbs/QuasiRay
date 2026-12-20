import type { PointLight } from 'three/webgpu';

/**
 * Give a Three.js point light a finite source radius in world units.
 * Dynamic lighting draws the source directly, including its reflections.
 * Zero restores a point source. Moving the light never rebuilds geometry.
 */
export function setLightSphere(light: PointLight, radius: number): void {
  if (!light?.isPointLight) throw new TypeError('Expected a Three.js PointLight.');
  if (!Number.isFinite(radius) || radius < 0) {
    throw new RangeError('Light radius must be a finite, non-negative number.');
  }
  light.userData.visibleSphere = radius > 0;
  light.userData.radius = radius;
  light.userData.shadowRadius = radius;
}
