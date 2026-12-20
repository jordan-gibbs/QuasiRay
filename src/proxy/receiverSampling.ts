import { Box3, BufferAttribute, BufferGeometry, DoubleSide, Ray, Vector3 } from 'three/webgpu';
import { MeshBVH } from 'three-mesh-bvh';

interface Face {
  ax: number; ay: number; az: number;
  bx: number; by: number; bz: number;
  cx: number; cy: number; cz: number;
  nx: number; ny: number; nz: number;
  er: number; eg: number; eb: number;
  area: number;
  twoSided: boolean;
}

// Receivers can be buried on just part of a large triangle, for example
// where a pillar meets a floor. Only a verified, outward, opaque closed
// solid may reject points. An open wall or an inside-facing room cannot.
// Match exact positions across index, UV and normal seams. Cap extra
// loading work on high-poly models, retaining coverage if uncertain.
type Solids = { positions: number[]; bounds: Box3[] };
export function addSolid({positions, bounds}: Solids, faces: Face[], start: number, mirrored: boolean) {
  const size = (faces.length - start) * 3;
  if (size < 12 || size > 3 * 32768 || positions.length + 3 * size > 9 * 131072) return;
  const first = faces[start];
  const vertices = new Map<string, number>();
  const edges = new Set<number>();
  const id = (x: number, y: number, z: number) => {
    const key = x + ',' + y + ',' + z;
    let i = vertices.get(key);
    if (i === undefined) { i = vertices.size; vertices.set(key, i); }
    return i;
  };
  const pair = (i: number, j: number) => {
    if (edges.delete(j * size + i)) return true;
    const e = i * size + j;
    if (edges.has(e)) return false;
    edges.add(e);
    return true;
  };
  let volume3 = 0;
  for (let i = start; i < faces.length; i++) {
    const f = faces[i];
    const a = id(f.ax, f.ay, f.az), b = id(f.bx, f.by, f.bz), c = id(f.cx, f.cy, f.cz);
    if (!pair(a, b) || !pair(b, c) || !pair(c, a)) return;
    volume3 += f.area * ((f.ax - first.ax) * f.nx + (f.ay - first.ay) * f.ny + (f.az - first.az) * f.nz);
  }
  if (edges.size || volume3 <= 0) return;
  const box = new Box3(), v = new Vector3();
  for (let i = start; i < faces.length; i++) {
    const f = faces[i];
    box.expandByPoint(v.set(f.ax,f.ay,f.az));
    box.expandByPoint(v.set(f.bx,f.by,f.bz));
    box.expandByPoint(v.set(f.cx,f.cy,f.cz));
    positions.push(f.ax, f.ay, f.az);
    if (mirrored) positions.push(f.cx, f.cy, f.cz, f.bx, f.by, f.bz);
    else positions.push(f.bx, f.by, f.bz, f.cx, f.cy, f.cz);
  }
  bounds.push(box);
}

// Build once per static layout. Count exits minus entries since the nearest
// hit alone cannot classify contacts between two overlapping closed solids.
function makeBurialTest({positions, bounds}: Solids) {
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new BufferAttribute(new Float64Array(positions), 3));
  const bvh = new MeshBVH(geometry);
  const ray = new Ray();
  const normal = new Vector3();
  return (f: Face, a: number, b: number, c: number) => {
    normal.set(f.nx, f.ny, f.nz);
    ray.origin.set(f.ax*a + f.bx*b + f.cx*c, f.ay*a + f.by*b + f.cy*c, f.az*a + f.bz*b + f.cz*c);
    // Enough to step over float rounding at a shared boundary. Much smaller
    // than the tracing offset, so narrow air gaps still get their samples.
    const epsilon = Math.max(1e-6, ray.origin.length() * 1e-12);
    ray.origin.addScaledVector(normal, epsilon);
    if (bounds.length <= 128) {
      let candidate = false;
      for (const box of bounds) {
        if (box.containsPoint(ray.origin)) { candidate = true; break; }
      }
      if (!candidate) return false;
    }
    // Perturb the direction away from cardinal axes and triangle seams.
    ray.direction.set(f.nx + 0.197, f.ny - 0.127, f.nz + 0.263).normalize();
    let exits = 0;
    for (const hit of bvh.raycast(ray, DoubleSide)) {
      if (!hit.face) return false;
      const cosine = hit.face.normal.dot(ray.direction);
      if (Math.abs(cosine) < 1e-6) return false;
      exits += Math.sign(cosine);
    }
    return exits > 0;
  };
}

// The same R2 sequence continues through refill passes. Stratify again
// over the entire surface after rejection so the next face in draw order
// does not inherit the missing area. A two-sided sheet has independent
// incoming light on each side even when its geometry has no thickness.
export function planReceivers<T extends Face>(faces: T[], solids: Solids, budget: number) {
  const buried = solids.positions.length ? makeBurialTest(solids) : null;
  const samples = new Map<number, { face: T; points: number[] }>();
  let area = 0, emissiveArea = 0, emissiveSides = 0;
  for (const f of faces) {
    const w = f.area * (f.twoSided ? 2 : 1);
    area += w;
    if (f.er + f.eg + f.eb > 0.05) {
      emissiveArea += w;
      emissiveSides += f.twoSided ? 2 : 1;
    }
  }
  const target = Math.max(64, Math.floor(budget));
  const lights = Math.min(Math.floor(target * 0.12), 256, emissiveSides);
  // Reserve extra positions only when uniform area sampling would miss
  // small emitters. The total number of storage records remains fixed.
  const boost = emissiveArea ? Math.max(0, (lights * area / emissiveArea - target) / (target - lights)) : 0;
  const weight = area + boost * emissiveArea;
  const phi = 1.324717957244746;
  let placed = 0, attempts = 0, triedArea = 0, visibleArea = 0;
  for (let pass = 0; pass < 12 && placed < target && attempts < target * 8; pass++) {
    const step = weight / (target - placed);
    let carry = step * ((0.5 + pass / phi) % 1);
    for (let i = 0; i < faces.length; i++) {
      const f = faces[i];
      const scale = f.er + f.eg + f.eb > 0.05 ? 1 + boost : 1;
      for (let side = 0; side < (f.twoSided ? 2 : 1); side++) {
        carry += f.area * scale;
        if (carry < step) continue;
        const key = i * 2 + side;
        let group = samples.get(key);
        const face = group?.face ?? (side ? { ...f, nx: -f.nx, ny: -f.ny, nz: -f.nz } : f);
        while (carry >= step && placed < target) {
          carry -= step;
          attempts++;
          triedArea += 1 / scale;
          const r1 = (attempts / phi) % 1;
          const r2 = (attempts / (phi * phi)) % 1;
          const r = Math.sqrt(r1);
          if (buried?.(face, 1-r, r*(1-r2), r*r2)) continue;
          if (!group) { group = { face, points: [] }; samples.set(key, group); }
          group.points.push(r1, r2);
          visibleArea += 1 / scale;
          placed++;
        }
      }
    }
  }
  const exposedArea = area * visibleArea / triedArea;
  // A heavily nested model can exhaust the bounded whole-scene passes.
  // Spend any remaining slots only on faces with known exposed portions.
  // Use the observed count as the area estimate, then choose new points
  // there. Reject failed attempts without changing the area estimate.
  const groups = Array.from(samples.values());
  if (placed > 0 && placed < target) {
    const deficit = target - placed;
    let carry = 0.5;
    for (const {face, points} of groups) {
      const n = points.length / 2;
      carry += deficit * n / placed;
      const count = Math.floor(carry);
      carry -= count;
      for (let i = 0; i < count; i++) {
        attempts++;
        let r1 = (attempts / phi) % 1, r2 = (attempts / (phi * phi)) % 1;
        const anchor = (i % n) * 2;
        for (let retry = 0; retry < 16; retry++) {
          const r = Math.sqrt(r1);
          if (!buried?.(face, 1-r, r*(1-r2), r*r2)) {
            points.push(r1, r2);
            visibleArea += 1 / (face.er + face.eg + face.eb > 0.05 ? 1 + boost : 1);
            break;
          }
          r1 = (r1 + points[anchor]) * 0.5;
          r2 = (r2 + points[anchor + 1]) * 0.5;
        }
      }
    }
  }
  const sampleArea = visibleArea > 0 ? exposedArea / visibleArea : 0;
  return { groups, area: exposedArea, sampleArea, boost };
}
