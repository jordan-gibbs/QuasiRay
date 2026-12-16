import * as THREE from 'three/webgpu';
import { GAUSSIAN_FLOATS, GaussianProxyHierarchy } from './meshToGaussianProxy';

export type ProxyVizMode = 'radiance' | 'albedo' | 'normal' | 'lod1' | 'lod2';

/**
 * Interactive oriented elliptical Gaussian disk visualizer dropped directly into the Three.js scene.
 * Lets you inspect L0 / L1 / L2 proxy coverage, tangent anisotropy, normals, albedo, and live lit radiance.
 */
export class GaussianProxyVisualizer {
  public readonly group: THREE.Group;
  private mesh: THREE.InstancedMesh | null = null;
  private diskGeo: THREE.CircleGeometry;
  private material: THREE.MeshBasicMaterial;
  private hierarchy: GaussianProxyHierarchy | null = null;
  private currentMode: ProxyVizMode = 'radiance';

  constructor() {
    this.group = new THREE.Group();
    this.group.name = 'GaussianProxyOverlay';
    this.group.visible = false;
    this.group.userData.isProxyOverlay = true;

    this.diskGeo = new THREE.CircleGeometry(1.0, 14);
    this.material = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.88,
      depthWrite: true,
    });
  }

  public setHierarchy(hierarchy: GaussianProxyHierarchy, mode: ProxyVizMode): void {
    this.hierarchy = hierarchy;
    this.currentMode = mode;
    this.rebuildInstances();
  }

  public setMode(mode: ProxyVizMode): void {
    if (this.currentMode === mode && this.mesh) return;
    this.currentMode = mode;
    if (this.hierarchy) this.rebuildInstances();
  }

  public setVisible(visible: boolean): void {
    this.group.visible = visible;
  }

  /**
   * Updates per-instance displayed colors when live GPU radiance is read back or updated.
   */
  public updateRadianceColors(l0RadianceRGB: Float32Array | null, l1RadianceRGB: Float32Array | null): void {
    if (!this.mesh || !this.hierarchy) return;
    if (this.currentMode !== 'radiance' && this.currentMode !== 'lod1') return;

    const src = this.currentMode === 'lod1' ? l1RadianceRGB : l0RadianceRGB;
    if (!src) return;

    const count = this.mesh.count;
    const c = new THREE.Color();
    for (let i = 0; i < count; i++) {
      // Tone-map linear HDR radiance lightly for readable inspection
      const r = src[i * 3 + 0];
      const g = src[i * 3 + 1];
      const b = src[i * 3 + 2];
      c.setRGB(r / (1 + r), g / (1 + g), b / (1 + b));
      this.mesh.setColorAt(i, c);
    }
    if (this.mesh.instanceColor) this.mesh.instanceColor.needsUpdate = true;
  }

  private rebuildInstances(): void {
    if (this.mesh) {
      this.group.remove(this.mesh);
      this.mesh.dispose();
      this.mesh = null;
    }
    if (!this.hierarchy) return;

    const useL2 = this.currentMode === 'lod2';
    const useL1 = this.currentMode === 'lod1';
    const data = useL2 ? this.hierarchy.l2Data : useL1 ? this.hierarchy.l1Data : this.hierarchy.l0Data;
    const count = useL2 ? this.hierarchy.l2Count : useL1 ? this.hierarchy.l1Count : this.hierarchy.l0Count;
    if (count === 0) return;

    const inst = new THREE.InstancedMesh(this.diskGeo, this.material, count);
    inst.userData.isProxyOverlay = true;
    inst.frustumCulled = false;

    const m = new THREE.Matrix4();
    const xAxis = new THREE.Vector3();
    const yAxis = new THREE.Vector3();
    const zAxis = new THREE.Vector3();
    const pos = new THREE.Vector3();
    const col = new THREE.Color();

    for (let i = 0; i < count; i++) {
      const o = i * GAUSSIAN_FLOATS;
      const px = data[o + 0], py = data[o + 1], pz = data[o + 2];
      const nx = data[o + 4], ny = data[o + 5], nz = data[o + 6];
      const tx = data[o + 8], ty = data[o + 9], tz = data[o + 10], su = data[o + 11];
      const bx = data[o + 12], by = data[o + 13], bz = data[o + 14], sv = data[o + 15];
      const ar = data[o + 16], ag = data[o + 17], ab = data[o + 18];
      const er = data[o + 20], eg = data[o + 21], eb = data[o + 22];

      // Slight normal lift so Gaussian ellipses sit crisply on top of triangles during inspection
      pos.set(px + nx * 0.012, py + ny * 0.012, pz + nz * 0.012);
      const vizScale = useL2 ? 0.85 : useL1 ? 0.82 : 0.78;
      xAxis.set(tx, ty, tz).multiplyScalar(su * vizScale);
      yAxis.set(bx, by, bz).multiplyScalar(sv * vizScale);
      zAxis.set(nx, ny, nz);

      m.makeBasis(xAxis, yAxis, zAxis);
      m.setPosition(pos);
      inst.setMatrixAt(i, m);

      if (this.currentMode === 'normal') {
        col.setRGB(nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5);
      } else if (this.currentMode === 'albedo') {
        col.setRGB(ar, ag, ab);
      } else if (this.currentMode === 'lod1' || this.currentMode === 'lod2') {
        // Tint lightly by albedo + emissive so clusters read cleanly
        const r = Math.min(1, ar + er);
        const g = Math.min(1, ag + eg);
        const b = Math.min(1, ab + eb);
        col.setRGB(r, g, b);
      } else {
        const r = Math.min(1, ar * 0.6 + er);
        const g = Math.min(1, ag * 0.6 + eg);
        const b = Math.min(1, ab * 0.6 + eb);
        col.setRGB(r, g, b);
      }
      inst.setColorAt(i, col);
    }

    inst.instanceMatrix.needsUpdate = true;
    if (inst.instanceColor) inst.instanceColor.needsUpdate = true;
    this.mesh = inst;
    this.group.add(inst);
  }

  public dispose(): void {
    if (this.mesh) {
      this.mesh.dispose();
      this.mesh = null;
    }
    this.diskGeo.dispose();
    this.material.dispose();
  }
}
