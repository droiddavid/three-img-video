import * as THREE from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';

/** Small seeded helpers shared by the procedural builders (terrain, vegetation, castles). */

export function rng(seed: number) {
  let a = seed >>> 0 || 1;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function hashString(s: string) {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619);
  return h >>> 0;
}

function hash2(x: number, z: number, seed: number) {
  let h = Math.imul(x, 374761393) + Math.imul(z, 668265263) + Math.imul(seed, 982451653);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

/** Smooth 2D value noise in [-1, 1]. */
export function noise2(x: number, z: number, seed = 0) {
  const xi = Math.floor(x), zi = Math.floor(z);
  const xf = x - xi, zf = z - zi;
  const u = xf * xf * (3 - 2 * xf), v = zf * zf * (3 - 2 * zf);
  const a = hash2(xi, zi, seed), b = hash2(xi + 1, zi, seed), c = hash2(xi, zi + 1, seed), d = hash2(xi + 1, zi + 1, seed);
  return (a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v) * 2 - 1;
}

/** Fractal noise, roughly [-1, 1]. */
export function fbm(x: number, z: number, seed = 0, octaves = 4) {
  let sum = 0, amp = 0.5, f = 1, norm = 0;
  for (let i = 0; i < octaves; i++) {
    sum += amp * noise2(x * f, z * f, seed + i * 17);
    norm += amp;
    amp *= 0.5;
    f *= 2.03;
  }
  return sum / norm;
}

export const smoothstep = (e0: number, e1: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - e0) / (e1 - e0)));
  return t * t * (3 - 2 * t);
};

// ---------------------------------------------------------------- textures

const texCache = new Map<string, THREE.Texture>();

function canvasTexture(key: string, size: number, draw: (ctx: CanvasRenderingContext2D, size: number) => void) {
  const hit = texCache.get(key);
  if (hit) return hit;
  const c = document.createElement('canvas');
  c.width = c.height = size;
  draw(c.getContext('2d')!, size);
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 4;
  texCache.set(key, t);
  return t;
}

/** Light-grey ashlar blocks with mortar; tinted by the material colour. One tile = STONE_TILE metres. */
export const STONE_TILE = 2;
export function stoneTexture() {
  return canvasTexture('stone', 512, (ctx, s) => {
    const r = rng(7);
    ctx.fillStyle = '#8c8c8c';
    ctx.fillRect(0, 0, s, s);
    const rows = 8, rowH = s / rows;
    for (let y = 0; y < rows; y++) {
      const off = (y % 2) * 0.5;
      const cols = 4;
      for (let x = -1; x <= cols; x++) {
        const bw = s / cols;
        const x0 = (x + off) * bw;
        const g = 200 + Math.floor(r() * 50);
        ctx.fillStyle = `rgb(${g},${g - 4},${g - 10})`;
        ctx.fillRect(x0 + 3, y * rowH + 3, bw - 6, rowH - 6);
        for (let k = 0; k < 40; k++) {
          const v = g - 30 + Math.floor(r() * 50);
          ctx.fillStyle = `rgba(${v},${v},${v},0.35)`;
          ctx.fillRect(x0 + 3 + r() * (bw - 10), y * rowH + 3 + r() * (rowH - 10), 2 + r() * 6, 2 + r() * 4);
        }
      }
    }
  });
}

/** Mottled grass/soil detail; tinted by vertex colours. One tile = 4 m. */
export function groundTexture() {
  return canvasTexture('ground', 256, (ctx, s) => {
    const r = rng(11);
    ctx.fillStyle = '#d8d8d8';
    ctx.fillRect(0, 0, s, s);
    for (let i = 0; i < 2500; i++) {
      const v = 170 + Math.floor(r() * 85);
      ctx.fillStyle = `rgba(${v},${v},${v},0.5)`;
      ctx.fillRect(r() * s, r() * s, 1 + r() * 3, 1 + r() * 3);
    }
  });
}

/** Overlapping tiles / shingles for roofs. */
export function roofTexture() {
  return canvasTexture('roof', 256, (ctx, s) => {
    const r = rng(5);
    ctx.fillStyle = '#9a9a9a';
    ctx.fillRect(0, 0, s, s);
    const rows = 8, rh = s / rows;
    for (let y = 0; y < rows; y++) {
      for (let x = -1; x < 9; x++) {
        const v = 190 + Math.floor(r() * 60);
        ctx.fillStyle = `rgb(${v},${v},${v})`;
        ctx.fillRect((x + (y % 2) * 0.5) * (s / 8) + 1, y * rh + 1, s / 8 - 2, rh - 3);
      }
    }
  });
}

// ---------------------------------------------------------------- materials

export function stoneMat(color: string) {
  return new THREE.MeshStandardMaterial({ color, map: stoneTexture(), roughness: 0.92, metalness: 0 });
}

export function plainMat(color: string, extra: THREE.MeshStandardMaterialParameters = {}) {
  return new THREE.MeshStandardMaterial({ color, roughness: 0.85, metalness: 0, ...extra });
}

export function shade(hex: string, amount: number) {
  const c = new THREE.Color(hex);
  return '#' + (amount >= 0 ? c.lerp(new THREE.Color('#ffffff'), amount) : c.lerp(new THREE.Color('#000000'), -amount)).getHexString();
}

// ---------------------------------------------------------------- geometry with metre-scaled UVs

/** Multiply UVs so a texture tile covers `tile` metres, given the geometry's UVs already run in metres. */
export function scaleUV(geo: THREE.BufferGeometry, k: number) {
  const uv = geo.getAttribute('uv') as THREE.BufferAttribute | undefined;
  if (!uv) return geo;
  for (let i = 0; i < uv.count; i++) uv.setXY(i, uv.getX(i) * k, uv.getY(i) * k);
  uv.needsUpdate = true;
  return geo;
}

/** Box with UVs in tiles (so stone blocks keep the same size on every face). */
export function tiledBox(w: number, h: number, d: number, tile = STONE_TILE) {
  const g = new THREE.BoxGeometry(w, h, d);
  const uv = g.getAttribute('uv') as THREE.BufferAttribute;
  // Face order: +x, -x, +y, -y, +z, -z; 4 vertices each.
  const dims: [number, number][] = [[d, h], [d, h], [w, d], [w, d], [w, h], [w, h]];
  for (let f = 0; f < 6; f++) {
    for (let k = 0; k < 4; k++) {
      const i = f * 4 + k;
      uv.setXY(i, (uv.getX(i) * dims[f][0]) / tile, (uv.getY(i) * dims[f][1]) / tile);
    }
  }
  return g;
}

export function tiledCylinder(rTop: number, rBottom: number, h: number, seg = 28, tile = STONE_TILE, open = false) {
  const g = new THREE.CylinderGeometry(rTop, rBottom, h, seg, 1, open);
  const uv = g.getAttribute('uv') as THREE.BufferAttribute;
  const circ = Math.PI * 2 * Math.max(rTop, rBottom);
  for (let i = 0; i < uv.count; i++) uv.setXY(i, (uv.getX(i) * circ) / tile, (uv.getY(i) * h) / tile);
  return g;
}

/** Mesh with its bottom-centre at (x, y, z). */
export function place(geo: THREE.BufferGeometry, m: THREE.Material, x = 0, y = 0, z = 0) {
  geo.computeBoundingBox();
  const mesh = new THREE.Mesh(geo, m);
  mesh.position.set(x, y - geo.boundingBox!.min.y, z);
  return mesh;
}

/** Moves vertices by a seeded offset; shared corners move together so faces stay closed. */
export function jitter(geo: THREE.BufferGeometry, amount: number, seed: number) {
  const pos = geo.getAttribute('position') as THREE.BufferAttribute;
  const r = rng(seed);
  const moved = new Map<string, [number, number, number]>();
  for (let i = 0; i < pos.count; i++) {
    const key = `${pos.getX(i).toFixed(3)},${pos.getY(i).toFixed(3)},${pos.getZ(i).toFixed(3)}`;
    let o = moved.get(key);
    if (!o) {
      o = [(r() - 0.5) * amount, (r() - 0.5) * amount, (r() - 0.5) * amount];
      moved.set(key, o);
    }
    pos.setXYZ(i, pos.getX(i) + o[0], pos.getY(i) + o[1], pos.getZ(i) + o[2]);
  }
  geo.computeVertexNormals();
  return geo;
}

/**
 * Collects many small pieces and merges them into one mesh per material.
 * Thousands of leaves and trunks become a handful of draw calls.
 */
export class Batch {
  private parts = new Map<THREE.Material, THREE.BufferGeometry[]>();
  private m = new THREE.Matrix4();

  add(geo: THREE.BufferGeometry, mat: THREE.Material, matrix: THREE.Matrix4) {
    let g = geo.index ? geo.toNonIndexed() : geo.clone();
    for (const name of Object.keys(g.attributes)) if (!['position', 'normal', 'uv'].includes(name)) g.deleteAttribute(name);
    if (!g.getAttribute('uv')) g.setAttribute('uv', new THREE.Float32BufferAttribute(new Float32Array((g.getAttribute('position').count) * 2), 2));
    g = g.applyMatrix4(matrix);
    const list = this.parts.get(mat) ?? [];
    list.push(g);
    this.parts.set(mat, list);
  }

  /** Adds `geo` transformed by position / euler rotation / scale, then by `parent`. */
  put(geo: THREE.BufferGeometry, mat: THREE.Material, parent: THREE.Matrix4, pos: THREE.Vector3, rot = new THREE.Euler(), scale = new THREE.Vector3(1, 1, 1)) {
    this.m.compose(pos, new THREE.Quaternion().setFromEuler(rot), scale);
    this.add(geo, mat, parent.clone().multiply(this.m));
  }

  build(name: string): THREE.Group {
    const g = new THREE.Group();
    g.name = name;
    for (const [mat, geos] of this.parts) {
      const merged = mergeGeometries(geos, false);
      geos.forEach((x) => x.dispose());
      if (!merged) continue;
      const mesh = new THREE.Mesh(merged, mat);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      g.add(mesh);
    }
    this.parts.clear();
    return g;
  }
}
