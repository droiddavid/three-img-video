import * as THREE from 'three';
import type { SceneObject } from '../types/scene';
import { Batch, hashString, jitter, plainMat, rng, shade } from './procedural';
import type { World } from './world';

/**
 * Trees, palms, bushes, ferns and whole forests. Each tree is added to a Batch so a forest of
 * hundreds of trees is merged into a few meshes (one per material).
 */

type Rand = () => number;

interface Palette {
  leaves: THREE.Material[];
  trunk: THREE.Material;
  dark: THREE.Material;
}

const DEG = Math.PI / 180;
const V = (x = 0, y = 0, z = 0) => new THREE.Vector3(x, y, z);
const E = (x = 0, y = 0, z = 0) => new THREE.Euler(x, y, z);

// Shared unit geometries (scaled per use).
const G = {
  trunk: new THREE.CylinderGeometry(0.7, 1, 1, 7, 1).translate(0, 0.5, 0),
  blob: new THREE.IcosahedronGeometry(1, 1),
  cone: new THREE.ConeGeometry(1, 1, 9, 1).translate(0, 0.5, 0),
  leaf: new THREE.BoxGeometry(1, 0.02, 1).translate(0.5, 0, 0),
  vine: new THREE.CylinderGeometry(1, 1, 1, 4, 1).translate(0, -0.5, 0),
};
const lumpy = [0, 1, 2, 3].map((i) => jitter(new THREE.IcosahedronGeometry(1, 1), 0.35, 100 + i));

function palette(o: SceneObject, kind: string): Palette {
  const base = o.color || (kind === 'conifer' ? '#2f5a32' : '#3f7a35');
  return {
    leaves: [shade(base, -0.15), base, shade(base, 0.12), shade(base, -0.3)].map((c) => plainMat(c, { flatShading: true, roughness: 0.9 })),
    trunk: plainMat(o.secondary_color || '#5a4030', { roughness: 1 }),
    dark: plainMat(shade(base, -0.45), { flatShading: true }),
  };
}

const pick = <T,>(r: Rand, a: T[]) => a[Math.floor(r() * a.length)];

function broadleaf(b: Batch, p: Palette, m: THREE.Matrix4, h: number, r: Rand) {
  const tw = h * 0.045;
  b.put(G.trunk, p.trunk, m, V(), E(), V(tw, h * 0.6, tw));
  const n = 4 + Math.floor(r() * 3);
  for (let i = 0; i < n; i++) {
    const a = r() * Math.PI * 2, d = h * (0.05 + r() * 0.14), s = h * (0.17 + r() * 0.1);
    b.put(pick(r, lumpy), pick(r, p.leaves), m, V(Math.cos(a) * d, h * (0.6 + r() * 0.22), Math.sin(a) * d), E(r(), r(), r()), V(s, s * 0.8, s));
  }
}

function jungleTree(b: Batch, p: Palette, m: THREE.Matrix4, h: number, r: Rand) {
  const tw = h * 0.04;
  b.put(G.trunk, p.trunk, m, V(), E(0, 0, (r() - 0.5) * 0.08), V(tw, h * 0.8, tw));
  for (let i = 0; i < 3; i++) {
    // buttress roots
    const a = (i / 3) * Math.PI * 2 + r();
    b.put(G.cone, p.trunk, m, V(Math.cos(a) * tw * 0.8, 0, Math.sin(a) * tw * 0.8), E(0, a, 0), V(tw * 0.9, h * 0.12, tw * 0.25));
  }
  const n = 5 + Math.floor(r() * 3);
  for (let i = 0; i < n; i++) {
    const a = r() * Math.PI * 2, d = h * (0.08 + r() * 0.2), s = h * (0.13 + r() * 0.08);
    const pos = V(Math.cos(a) * d, h * (0.78 + r() * 0.12), Math.sin(a) * d);
    b.put(pick(r, lumpy), pick(r, p.leaves), m, pos, E(r(), r(), r()), V(s * 1.3, s * 0.55, s * 1.3));
    if (r() < 0.7) {
      const len = h * (0.15 + r() * 0.3);
      b.put(G.vine, p.dark, m, pos.clone().add(V(0, -s * 0.3, 0)), E(), V(h * 0.004, len, h * 0.004));
    }
  }
}

function conifer(b: Batch, p: Palette, m: THREE.Matrix4, h: number, r: Rand) {
  const tw = h * 0.035;
  b.put(G.trunk, p.trunk, m, V(), E(), V(tw, h * 0.3, tw));
  const tiers = 4;
  for (let i = 0; i < tiers; i++) {
    const t = i / tiers;
    const rad = h * (0.22 - t * 0.14) * (0.9 + r() * 0.2);
    b.put(G.cone, pick(r, p.leaves), m, V(0, h * (0.18 + t * 0.2), 0), E(0, r() * 3, 0), V(rad, h * (0.42 - t * 0.06), rad));
  }
}

function palm(b: Batch, p: Palette, m: THREE.Matrix4, h: number, r: Rand) {
  const lean = (r() - 0.5) * 0.5, dir = r() * Math.PI * 2;
  const seg = 6, tw = h * 0.028;
  let x = 0, y = 0, z = 0;
  for (let i = 0; i < seg; i++) {
    const tilt = lean * (i / seg);
    const len = h / seg;
    b.put(G.trunk, p.trunk, m, V(x, y, z), E(Math.sin(dir) * tilt, 0, Math.cos(dir) * tilt), V(tw * (1 - i * 0.05), len * 1.02, tw * (1 - i * 0.05)));
    x += Math.sin(tilt) * len * Math.cos(dir);
    z -= Math.sin(tilt) * len * Math.sin(dir);
    y += Math.cos(tilt) * len;
  }
  const fronds = 8 + Math.floor(r() * 4);
  for (let i = 0; i < fronds; i++) {
    const a = (i / fronds) * Math.PI * 2 + r() * 0.3;
    const len = h * (0.32 + r() * 0.1);
    b.put(G.leaf, pick(r, p.leaves), m, V(x, y, z), E(0, a, -(20 + r() * 30) * DEG), V(len, 1, h * 0.06));
  }
}

function bush(b: Batch, p: Palette, m: THREE.Matrix4, s: number, r: Rand) {
  const n = 2 + Math.floor(r() * 3);
  for (let i = 0; i < n; i++) {
    const k = s * (0.35 + r() * 0.25);
    b.put(pick(r, lumpy), pick(r, p.leaves), m, V((r() - 0.5) * s * 0.6, k * 0.6, (r() - 0.5) * s * 0.6), E(r(), r(), r()), V(k, k * 0.75, k));
  }
}

function fern(b: Batch, p: Palette, m: THREE.Matrix4, s: number, r: Rand) {
  const n = 7 + Math.floor(r() * 5);
  for (let i = 0; i < n; i++) {
    const a = (i / n) * Math.PI * 2 + r() * 0.4;
    b.put(G.leaf, pick(r, p.leaves), m, V(0, s * 0.1, 0), E(0, a, (25 + r() * 30) * DEG), V(s * (0.6 + r() * 0.4), 1, s * 0.18));
  }
}

type TreeFn = (b: Batch, p: Palette, m: THREE.Matrix4, h: number, r: Rand) => void;
const TREES: Record<string, TreeFn> = { broadleaf, jungle: jungleTree, conifer, palm, pine: conifer, oak: broadleaf };

function treeFor(style: string, r: Rand): TreeFn {
  const s = style.toLowerCase();
  if (s === 'jungle' || s === 'tropical' || s === 'rainforest') {
    const x = r();
    return x < 0.55 ? jungleTree : x < 0.8 ? palm : broadleaf;
  }
  if (s === 'mixed') return r() < 0.5 ? broadleaf : conifer;
  return TREES[s] ?? broadleaf;
}

/** A single tree at the object's origin. size[1] = height. */
export function buildTree(o: SceneObject, g: THREE.Group) {
  const r = rng(o.seed ?? hashString(o.id));
  const style = o.style ?? 'broadleaf';
  const p = palette(o, style);
  const b = new Batch();
  treeFor(style, r)(b, p, new THREE.Matrix4(), o.size[1], r);
  g.add(b.build(`${o.id}/tree`));
}

export function buildBush(o: SceneObject, g: THREE.Group) {
  const r = rng(o.seed ?? hashString(o.id));
  const p = palette(o, 'bush');
  const b = new Batch();
  const s = Math.max(o.size[0], o.size[1]);
  ((o.style ?? '').toLowerCase() === 'fern' ? fern : bush)(b, p, new THREE.Matrix4(), s, r);
  g.add(b.build(`${o.id}/bush`));
}

/**
 * Scatter trees (and undergrowth for jungles) over size[0] x size[2], following the terrain and
 * skipping building footprints. The group sits at the object's position; trees are placed in its local frame.
 */
export function buildForest(o: SceneObject, g: THREE.Group, world: World, worldY: number) {
  const [w, h, d] = o.size;
  const style = (o.style ?? 'broadleaf').toLowerCase();
  const jungle = ['jungle', 'tropical', 'rainforest'].includes(style);
  const r = rng(o.seed ?? hashString(o.id));
  const p = palette(o, style);
  const count = Math.max(1, Math.min(400, o.count ?? Math.round((w * d) / (jungle ? 40 : 80))));
  const [ox, , oz] = o.position;
  const b = new Batch();
  const m = new THREE.Matrix4();
  const at = (lx: number, lz: number) => {
    const x = ox + lx, z = oz + lz;
    return { x, z, y: world.heightAt(x, z) - worldY };
  };
  const spot = (margin: number) => {
    for (let tries = 0; tries < 12; tries++) {
      // Ellipse, denser towards the middle edge band.
      const a = r() * Math.PI * 2, rr = Math.sqrt(r());
      const lx = Math.cos(a) * rr * (w / 2), lz = Math.sin(a) * rr * (d / 2);
      const q = at(lx, lz);
      if (!world.blocked(q.x, q.z, margin)) return { lx, lz, y: q.y };
    }
    return null;
  };

  for (let i = 0; i < count; i++) {
    const s = spot(h * 0.15);
    if (!s) continue;
    const th = h * (0.6 + r() * 0.7);
    m.makeRotationY(r() * Math.PI * 2).setPosition(s.lx, s.y - 0.1, s.lz);
    treeFor(style, r)(b, p, m, th, r);
  }
  if (jungle || style === 'broadleaf' || style === 'mixed') {
    const under = Math.round(count * (jungle ? 2.2 : 0.8));
    for (let i = 0; i < under; i++) {
      const s = spot(0.5);
      if (!s) continue;
      const sz = 0.8 + r() * (jungle ? 2 : 1.2);
      m.makeRotationY(r() * Math.PI * 2).setPosition(s.lx, s.y - 0.05, s.lz);
      (jungle && r() < 0.5 ? fern : bush)(b, p, m, sz, r);
    }
  }
  g.add(b.build(`${o.id}/trees`));
}

/** Boulder: a lumpy, flattened rock sunk a little into the ground. */
export function buildRock(o: SceneObject, g: THREE.Group) {
  const [w, h, d] = o.size;
  const geo = jitter(new THREE.DodecahedronGeometry(0.5, 1), 0.25, o.seed ?? hashString(o.id));
  const mesh = new THREE.Mesh(geo, plainMat(o.color || '#7d7a72', { flatShading: true, roughness: 1 }));
  mesh.scale.set(w, h * 1.2, d);
  mesh.position.y = h * 0.4;
  g.add(mesh);
}
