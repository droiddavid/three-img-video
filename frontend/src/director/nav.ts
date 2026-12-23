import type { SceneObject } from '../types/scene';

/** Where people can walk: a grid over the floor with every piece of furniture (any object standing on the floor)
 * blocked, built at runtime from whatever the scene contains. Floors measured from a photo use their real
 * outline (the mesh's triangles); other floors use their box. */

const NOT_OBSTACLE = /\b(floor|rug|carpet|mat|ceiling|background|outside|terrain|water|path|road|grass|ground)\b/i;

export interface Footprint {
  id: string;
  /** Rotated rectangle on the floor: centre, half sizes, angle (radians about y). */
  cx: number;
  cz: number;
  hx: number;
  hz: number;
  a: number;
  top: number;
}

export class NavGrid {
  readonly cell: number;
  readonly x0: number;
  readonly z0: number;
  readonly nx: number;
  readonly nz: number;
  /** 1 = walkable */
  readonly free: Uint8Array;
  readonly footprints: Map<string, Footprint>;

  constructor(minX: number, minZ: number, maxX: number, maxZ: number, cell = 0.1) {
    this.cell = cell;
    this.x0 = minX;
    this.z0 = minZ;
    this.nx = Math.max(2, Math.ceil((maxX - minX) / cell));
    this.nz = Math.max(2, Math.ceil((maxZ - minZ) / cell));
    this.free = new Uint8Array(this.nx * this.nz);
    this.footprints = new Map();
  }

  idx(i: number, k: number) {
    return k * this.nx + i;
  }
  toCell(x: number, z: number): [number, number] {
    return [Math.floor((x - this.x0) / this.cell), Math.floor((z - this.z0) / this.cell)];
  }
  centre(i: number, k: number): [number, number] {
    return [this.x0 + (i + 0.5) * this.cell, this.z0 + (k + 0.5) * this.cell];
  }
  inside(i: number, k: number) {
    return i >= 0 && k >= 0 && i < this.nx && k < this.nz;
  }
  isFree(x: number, z: number) {
    const [i, k] = this.toCell(x, z);
    return this.inside(i, k) && this.free[this.idx(i, k)] === 1;
  }

  /** Mark a triangle (x,z corners) walkable. */
  fillTriangle(a: [number, number], b: [number, number], c: [number, number], v = 1) {
    const minX = Math.min(a[0], b[0], c[0]), maxX = Math.max(a[0], b[0], c[0]);
    const minZ = Math.min(a[1], b[1], c[1]), maxZ = Math.max(a[1], b[1], c[1]);
    const [i0, k0] = this.toCell(minX, minZ);
    const [i1, k1] = this.toCell(maxX, maxZ);
    const area = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
    if (Math.abs(area) < 1e-9) return;
    for (let k = Math.max(0, k0); k <= Math.min(this.nz - 1, k1); k++) {
      for (let i = Math.max(0, i0); i <= Math.min(this.nx - 1, i1); i++) {
        const [px, pz] = this.centre(i, k);
        const w0 = ((b[0] - px) * (c[1] - pz) - (c[0] - px) * (b[1] - pz)) / area;
        const w1 = ((c[0] - px) * (a[1] - pz) - (a[0] - px) * (c[1] - pz)) / area;
        const w2 = 1 - w0 - w1;
        if (w0 >= -0.01 && w1 >= -0.01 && w2 >= -0.01) this.free[this.idx(i, k)] = v;
      }
    }
  }

  /** Block a rotated rectangle grown by margin. */
  block(f: Footprint, margin: number) {
    const c = Math.cos(f.a), s = Math.sin(f.a);
    const hx = f.hx + margin, hz = f.hz + margin;
    const r = Math.hypot(hx, hz);
    const [i0, k0] = this.toCell(f.cx - r, f.cz - r);
    const [i1, k1] = this.toCell(f.cx + r, f.cz + r);
    for (let k = Math.max(0, k0); k <= Math.min(this.nz - 1, k1); k++) {
      for (let i = Math.max(0, i0); i <= Math.min(this.nx - 1, i1); i++) {
        const [px, pz] = this.centre(i, k);
        const dx = px - f.cx, dz = pz - f.cz;
        const lx = dx * c - dz * s, lz = dx * s + dz * c;
        if (Math.abs(lx) <= hx && Math.abs(lz) <= hz) this.free[this.idx(i, k)] = 0;
      }
    }
  }

  /** Nearest walkable point to (x, z). */
  nearestFree(x: number, z: number): [number, number] {
    const [ci, ck] = this.toCell(x, z);
    for (let r = 0; r < Math.max(this.nx, this.nz); r++) {
      let best: [number, number] | null = null;
      let bd = Infinity;
      for (let k = ck - r; k <= ck + r; k++) {
        for (let i = ci - r; i <= ci + r; i++) {
          if (Math.max(Math.abs(i - ci), Math.abs(k - ck)) !== r || !this.inside(i, k) || !this.free[this.idx(i, k)]) continue;
          const [px, pz] = this.centre(i, k);
          const d = (px - x) ** 2 + (pz - z) ** 2;
          if (d < bd) {
            bd = d;
            best = [px, pz];
          }
        }
      }
      if (best) return best;
    }
    return [x, z];
  }

  /** Straight line walkable? */
  clear(a: [number, number], b: [number, number]) {
    const n = Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) / (this.cell * 0.5));
    for (let j = 0; j <= n; j++) {
      const t = n ? j / n : 0;
      if (!this.isFree(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)) return false;
    }
    return true;
  }

  /** A* path (8 directions), smoothed so people walk in straight lines where they can. */
  path(from: [number, number], to: [number, number]): [number, number][] {
    const s = this.nearestFree(from[0], from[1]);
    const g = this.nearestFree(to[0], to[1]);
    if (this.clear(s, g)) return [from, g];
    const [si, sk] = this.toCell(s[0], s[1]);
    const [gi, gk] = this.toCell(g[0], g[1]);
    const N = this.nx * this.nz;
    const cost = new Float32Array(N).fill(Infinity);
    const prev = new Int32Array(N).fill(-1);
    const done = new Uint8Array(N);
    const heap: [number, number][] = [];
    const push = (f: number, n: number) => {
      heap.push([f, n]);
      let i = heap.length - 1;
      while (i > 0) {
        const p = (i - 1) >> 1;
        if (heap[p][0] <= heap[i][0]) break;
        [heap[p], heap[i]] = [heap[i], heap[p]];
        i = p;
      }
    };
    const pop = () => {
      const top = heap[0];
      const last = heap.pop()!;
      if (heap.length) {
        heap[0] = last;
        let i = 0;
        for (;;) {
          const l = 2 * i + 1, r = l + 1;
          let m = i;
          if (l < heap.length && heap[l][0] < heap[m][0]) m = l;
          if (r < heap.length && heap[r][0] < heap[m][0]) m = r;
          if (m === i) break;
          [heap[m], heap[i]] = [heap[i], heap[m]];
          i = m;
        }
      }
      return top;
    };
    const h = (i: number, k: number) => Math.hypot(i - gi, k - gk);
    const start = this.idx(si, sk), goal = this.idx(gi, gk);
    cost[start] = 0;
    push(h(si, sk), start);
    const dirs = [[1, 0, 1], [-1, 0, 1], [0, 1, 1], [0, -1, 1], [1, 1, Math.SQRT2], [1, -1, Math.SQRT2], [-1, 1, Math.SQRT2], [-1, -1, Math.SQRT2]];
    while (heap.length) {
      const [, n] = pop();
      if (done[n]) continue;
      done[n] = 1;
      if (n === goal) break;
      const i = n % this.nx, k = Math.floor(n / this.nx);
      for (const [di, dk, w] of dirs) {
        const a = i + di, b = k + dk;
        if (!this.inside(a, b)) continue;
        const m = this.idx(a, b);
        if (!this.free[m] || done[m]) continue;
        if (di && dk && (!this.free[this.idx(i + di, k)] || !this.free[this.idx(i, k + dk)])) continue; // no corner cutting
        const c = cost[n] + w;
        if (c < cost[m]) {
          cost[m] = c;
          prev[m] = n;
          push(c + h(a, b), m);
        }
      }
    }
    if (prev[goal] < 0 && goal !== start) return [from, g]; // unreachable: walk straight (better than standing still)
    const cells: [number, number][] = [];
    for (let n = goal; n >= 0; n = prev[n]) cells.push(this.centre(n % this.nx, Math.floor(n / this.nx)));
    cells.reverse();
    cells[cells.length - 1] = g;
    // string-pulling
    const out: [number, number][] = [from];
    let anchor: [number, number] = from;
    for (let j = 1; j < cells.length; j++) {
      if (!this.clear(anchor, cells[j])) {
        anchor = cells[j - 1];
        out.push(anchor);
      }
    }
    out.push(g);
    return out;
  }

  /** A walkable spot next to a footprint, facing it, nearest to where the person is now. */
  approach(f: Footprint, from: [number, number], gap = 0.35): [number, number] {
    const c = Math.cos(f.a), s = Math.sin(f.a);
    let best: [number, number] = [f.cx, f.cz];
    let bd = Infinity;
    for (let j = 0; j < 48; j++) {
      const t = (j / 48) * Math.PI * 2;
      // point on the grown rectangle's boundary in direction t (local frame)
      const dx = Math.cos(t), dz = Math.sin(t);
      const k = Math.min((f.hx + gap) / Math.max(1e-6, Math.abs(dx)), (f.hz + gap) / Math.max(1e-6, Math.abs(dz)));
      const lx = dx * k, lz = dz * k;
      const x = f.cx + lx * c + lz * s, z = f.cz - lx * s + lz * c;
      if (!this.isFree(x, z)) continue;
      const d = Math.hypot(x - from[0], z - from[1]);
      if (d < bd) {
        bd = d;
        best = [x, z];
      }
    }
    return bd < Infinity ? best : this.nearestFree(f.cx, f.cz);
  }
}

export function footprintOf(o: SceneObject): Footprint {
  return {
    id: o.id,
    cx: o.position[0],
    cz: o.position[2],
    hx: Math.max(0.05, o.size[0] / 2),
    hz: Math.max(0.05, o.size[2] / 2),
    a: ((o.rotation?.[1] ?? 0) * Math.PI) / 180,
    top: o.position[1] + o.size[1],
  };
}

function isFloor(o: SceneObject) {
  return o.kind === 'floor' || /\bfloor\b/i.test(o.label) || /^floor$/i.test(o.id);
}

/** Things people walk around: anything standing on the floor with some height that isn't floor covering, the
 * floor itself or the view outside. Hanging things (lights, wall cabinets) are left out by their height. */
export function isObstacle(o: SceneObject) {
  if (isFloor(o) || NOT_OBSTACLE.test(o.label) || NOT_OBSTACLE.test(o.id) || o.kind === 'ceiling' || o.kind === 'road') return false;
  if (o.kind === 'mesh' && /\bwall\b/i.test(o.label)) return false; // measured walls: the floor outline stops people
  return o.position[1] < 0.6 && o.size[1] > 0.12;
}

async function floorTriangles(o: SceneObject): Promise<[number, number][][] | null> {
  if (o.kind !== 'mesh' || !o.mesh_url || !o.mesh_info) return null;
  try {
    const buf = await (await fetch(o.mesh_url)).arrayBuffer();
    const n = o.mesh_info.vertices;
    const pos = new Float32Array(buf, 0, n * 3);
    let off = n * 12 + (o.mesh_info.uv ? n * 8 : 0) + (o.mesh_info.color ? n * 12 : 0);
    const idx = new Uint32Array(buf, off, o.mesh_info.indices);
    off = 0;
    const tris: [number, number][][] = [];
    for (let t = 0; t + 2 < idx.length; t += 3) {
      tris.push([0, 1, 2].map((j) => {
        const v = idx[t + j];
        return [pos[v * 3] + o.position[0], pos[v * 3 + 2] + o.position[2]] as [number, number];
      }));
    }
    return tris;
  } catch {
    return null;
  }
}

/** Build the walk map for a scene. */
export async function buildNav(objects: SceneObject[], radius = 0.25): Promise<NavGrid> {
  const floors = objects.filter(isFloor);
  const all = floors.length ? floors : objects.filter((o) => o.position[1] < 0.5);
  let minX = Infinity, minZ = Infinity, maxX = -Infinity, maxZ = -Infinity;
  for (const o of all.length ? all : objects) {
    const r = Math.hypot(o.size[0], o.size[2]) / 2;
    minX = Math.min(minX, o.position[0] - r);
    maxX = Math.max(maxX, o.position[0] + r);
    minZ = Math.min(minZ, o.position[2] - r);
    maxZ = Math.max(maxZ, o.position[2] + r);
  }
  if (!Number.isFinite(minX)) [minX, minZ, maxX, maxZ] = [-5, -5, 5, 5];
  const grid = new NavGrid(minX - 0.5, minZ - 0.5, maxX + 0.5, maxZ + 0.5);
  let filled = false;
  for (const f of floors) {
    const tris = await floorTriangles(f);
    if (tris) {
      tris.forEach((t) => grid.fillTriangle(t[0], t[1], t[2]));
      filled = true;
    } else {
      const fp = footprintOf(f);
      const c = Math.cos(fp.a), s = Math.sin(fp.a);
      const pt = (lx: number, lz: number): [number, number] => [fp.cx + lx * c + lz * s, fp.cz - lx * s + lz * c];
      const a = pt(-fp.hx, -fp.hz), b = pt(fp.hx, -fp.hz), cc = pt(fp.hx, fp.hz), d = pt(-fp.hx, fp.hz);
      grid.fillTriangle(a, b, cc);
      grid.fillTriangle(a, cc, d);
      filled = true;
    }
  }
  if (!filled) grid.free.fill(1);
  // keep people a body's width away from the floor's edge (walls)
  const edge = Math.round(radius / grid.cell);
  if (edge > 0) {
    const copy = grid.free.slice();
    for (let k = 0; k < grid.nz; k++) for (let i = 0; i < grid.nx; i++) {
      if (!copy[grid.idx(i, k)]) continue;
      outer: for (let dk = -edge; dk <= edge; dk++) for (let di = -edge; di <= edge; di++) {
        const a = i + di, b = k + dk;
        if (!grid.inside(a, b) || !copy[grid.idx(a, b)]) {
          grid.free[grid.idx(i, k)] = 0;
          break outer;
        }
      }
    }
  }
  for (const o of objects) {
    const fp = footprintOf(o);
    grid.footprints.set(o.id, fp);
    if (isObstacle(o)) grid.block(fp, radius);
  }
  return grid;
}
