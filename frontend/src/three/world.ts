import { roadTop } from './street';
import * as THREE from 'three';
import type { SceneObject } from '../types/scene';
import { fbm, hashString, smoothstep } from './procedural';

/**
 * Scene-wide knowledge the builders need: the height of the ground anywhere (from terrain objects),
 * and the footprints of buildings and other solid things (so forests don't grow through walls).
 */
export interface World {
  heightAt: (x: number, z: number) => number;
  blocked: (x: number, z: number, margin?: number) => boolean;
  hasTerrain: boolean;
  /** Rough radius of the whole scene, for shadows and fog. */
  extent: number;
  /** Every road on the stage (crossing roads open up for each other at junctions). */
  roads: SceneObject[];
}

const DEG = Math.PI / 180;
const NON_BLOCKING = new Set(['terrain', 'forest', 'path', 'plane', 'floor', 'rug', 'tree', 'bush', 'road']);

/** Plateau radius (0..1 of the footprint) for each terrain style. */
function plateau(style: string) {
  if (style === 'mountain') return 0;
  if (style === 'plateau') return 0.55;
  return 0.3; // hill
}

export function isFlat(o: SceneObject) {
  const s = (o.style ?? '').toLowerCase();
  return s === 'flat' || s === 'ground' || s === 'plain' || s === 'meadow' || (o.size[1] <= 1.2 && s !== 'mountain' && s !== 'hill');
}

/** Height of terrain `o` above its own base at a point in its local frame (x, z relative to its centre). */
export function terrainLocalHeight(o: SceneObject, lx: number, lz: number): number {
  const [w, h, d] = o.size;
  const seed = o.seed ?? hashString(o.id);
  if (isFlat(o)) {
    const inside = Math.abs(lx) <= w / 2 && Math.abs(lz) <= d / 2;
    if (!inside) return -Infinity;
    return 0.12 * fbm(lx / 9, lz / 9, seed, 3) + 0.06;
  }
  const r = Math.hypot(lx / (w / 2), lz / (d / 2));
  if (r >= 1) return -Infinity;
  const style = (o.style ?? 'hill').toLowerCase();
  const p = plateau(style);
  // Warp the outline so it isn't a perfect ellipse.
  const rr = r * (1 + 0.12 * fbm(lx / (w * 0.35) + 3, lz / (d * 0.35) - 7, seed, 2));
  let f: number;
  if (style === 'mountain') {
    f = Math.pow(Math.max(0, 1 - rr), 1.7);
  } else {
    const t = Math.min(1, Math.max(0, (rr - p) / (1 - p)));
    f = rr <= p ? 1 : 1 - t * t * (3 - 2 * t);
  }
  const rough = style === 'mountain' ? 0.18 : 0.07;
  const edge = smoothstep(p, p + 0.2, r) * (1 - smoothstep(0.85, 1, r));
  const n = rough * h * fbm(lx / (w * 0.18), lz / (d * 0.18), seed, 4) * (style === 'mountain' ? 1 : edge);
  return Math.max(0, f * h + n) - 0.25 * smoothstep(0.9, 1, r); // edge dips under the ground so it blends
}

function toLocal(o: SceneObject, x: number, z: number): [number, number] {
  const dx = x - o.position[0], dz = z - o.position[2];
  const a = -(o.rotation[1] ?? 0) * DEG;
  return [dx * Math.cos(a) + dz * Math.sin(a), -dx * Math.sin(a) + dz * Math.cos(a)];
}

export function makeWorld(objects: SceneObject[], camera?: [number, number, number]): World {
  const terrains = objects.filter((o) => o.kind === 'terrain');
  const solids = objects
    .filter((o) => !NON_BLOCKING.has(o.kind))
    .map((o) => {
      const [w, , d] = o.size;
      const r = o.kind === 'castle' ? Math.hypot(w, d) / 2 * 0.85 + 3 : Math.max(w, d) / 2 + (o.kind === 'water' ? 0.5 : 1.2);
      return { x: o.position[0], z: o.position[2], r };
    });
  // Keep a clearing around the camera so the first view isn't the inside of a tree.
  if (camera) solids.push({ x: camera[0], z: camera[2], r: 10 });

  const heightAt = (x: number, z: number) => {
    let best = -Infinity;
    for (const t of terrains) {
      const [lx, lz] = toLocal(t, x, z);
      const h = terrainLocalHeight(t, lx, lz);
      if (h > -Infinity) best = Math.max(best, t.position[1] + h);
    }
    return best > -Infinity ? best : 0;
  };

  let extent = 10;
  for (const o of objects) {
    if (o.kind === 'terrain' && isFlat(o)) continue; // the ground plane itself shouldn't blow up the shadow box
    extent = Math.max(extent, Math.hypot(o.position[0], o.position[2]) + Math.max(o.size[0], o.size[2]) / 2);
  }

  return {
    heightAt,
    blocked: (x, z, margin = 0) => solids.some((s) => (x - s.x) ** 2 + (z - s.z) ** 2 < (s.r + margin) ** 2),
    hasTerrain: terrains.length > 0,
    extent: Math.min(extent, 200),
    roads: objects.filter((o) => o.kind === 'road'),
  };
}

/** Objects that are terrain-like layers, not solid things another object can rest on. */
const NOT_SUPPORT = new Set(['terrain', 'forest', 'path', 'water', 'rug', 'plane', 'ceiling']);
/** Default attachment when the model gives none (a window is on a wall in any scene). */
const DEFAULT_ATTACH: Record<string, string> = { window: 'wall', picture: 'wall' };

function footprintContains(o: SceneObject, x: number, z: number, pad = 0) {
  const [lx, lz] = toLocal(o, x, z);
  return Math.abs(lx) <= o.size[0] / 2 + pad && Math.abs(lz) <= o.size[2] / 2 + pad;
}

/** Floors sit at y = 0 unless the model clearly meant an upper storey. */
function floorY(f: SceneObject) {
  return f.position[1] >= 2 ? f.position[1] : 0;
}

/**
 * Gravity for any scene. Models often give an object's centre height, or a rough y, so the app works out
 * where each thing really rests: on the highest surface under it (terrain, a floor, or the top of another
 * object) that is at or below where the model put it. Only things explicitly attached to a wall or ceiling
 * (attach = "wall" / "ceiling") keep a height in the air. Nothing here depends on the kind of scene.
 * Returns the final world y of every object's base, by id.
 */
/** The highest terrain point under an object's footprint (sampled every 2 m). */
function highestGroundUnder(o: SceneObject, world: World) {
  const a = (o.rotation[1] ?? 0) * (Math.PI / 180);
  const [w, , d] = o.size;
  let best = -Infinity;
  for (let lx = -w / 2; lx <= w / 2 + 0.01; lx += Math.min(2, w / 2)) {
    for (let lz = -d / 2; lz <= d / 2 + 0.01; lz += Math.min(2, d / 2)) {
      const x = o.position[0] + lx * Math.cos(a) + lz * Math.sin(a);
      const z = o.position[2] - lx * Math.sin(a) + lz * Math.cos(a);
      best = Math.max(best, world.heightAt(x, z));
    }
  }
  return best;
}

export function settle(objects: SceneObject[], world: World): Map<string, number> {
  const out = new Map<string, number>();
  const placed: { o: SceneObject; top: number }[] = [];
  const surfaceUnder = (o: SceneObject, limit: number) => {
    const [x, , z] = o.position;
    let best = world.hasTerrain ? world.heightAt(x, z) : 0;
    for (const p of placed) {
      if (p.o === o || NOT_SUPPORT.has(p.o.kind) || !footprintContains(p.o, x, z)) continue;
      // a road is low in the middle (the carriageway) and curb-high on its sidewalks
      const top = p.o.kind === 'road' ? p.top - p.o.size[1] + roadTop(p.o, toLocal(p.o, x, z)[0]) : p.top;
      if ((top <= limit || p.o.kind === 'road') && top > best) best = top; // whatever stands on a road rests on it
    }
    return best;
  };
  const ceilingOver = (o: SceneObject, ground: number) => {
    const walls = objects.filter((w) => w.kind === 'wall');
    return ground + (walls.length ? Math.max(...walls.map((w) => w.size[1])) : 2.7);
  };

  const roadLevel = world.hasTerrain ? Math.max(0, ...objects.filter((o) => o.kind === 'road').map((o) => highestGroundUnder(o, world))) : 0;
  // Lowest first, so supports are placed before what rests on them.
  const order = [...objects].sort((a, b) => a.position[1] - b.position[1]);
  for (const o of order) {
    const [x, y, z] = o.position;
    const h = o.size[1];
    let fy: number;
    if (o.kind === 'terrain' || o.kind === 'forest' || o.kind === 'path' || o.kind === 'mesh') fy = y; // measured or laid out: keep as is
    else if (o.kind === 'floor') fy = floorY(o);
    else if (o.kind === 'road') fy = roadLevel; // a rigid slab on the bumps; roads that meet are level with each other
    else if (o.on && objects.some((t) => t.id === o.on && t.kind === 'terrain')) fy = world.heightAt(x, z) + Math.max(0, y);
    else {
      const attach = (o.attach ?? DEFAULT_ATTACH[o.kind] ?? (o.kind === 'ceiling' ? 'ceiling' : 'none')).toLowerCase();
      const ground = surfaceUnder(o, -Infinity);
      const floorLevel = Math.max(ground, surfaceUnder(o, ground + 0.15)); // the floor slab, not furniture
      if (o.kind === 'ceiling') fy = ceilingOver(o, floorLevel);
      else if (attach === 'ceiling') fy = ceilingOver(o, floorLevel) - h;
      else if (attach === 'wall') fy = Math.min(Math.max(y, floorLevel + 0.1), ceilingOver(o, floorLevel) - h - 0.05);
      else fy = Math.max(floorLevel, surfaceUnder(o, y + 0.1)); // rests on whatever it was put on (or the floor)
    }
    out.set(o.id, fy);
    placed.push({ o, top: fy + h });
  }
  return out;
}

/** Is this an indoor scene (rooms) rather than a landscape? */
export function isIndoor(objects: SceneObject[]) {
  return !objects.some((o) => o.kind === 'terrain') && objects.some((o) => o.kind === 'wall' || o.kind === 'floor');
}

/** Terrain mesh: polar grid for hills / mountains, square grid for flat ground; colour by slope. */
export function buildTerrain(o: SceneObject, g: THREE.Group, map: THREE.Texture) {
  const [w, , d] = o.size;
  const top = new THREE.Color(o.color || '#5d7d3a');
  const slope = new THREE.Color(o.secondary_color || '#6b5a3e');
  const seed = o.seed ?? hashString(o.id);
  const positions: number[] = [];
  const uvs: number[] = [];
  const index: number[] = [];

  if (isFlat(o)) {
    const nx = Math.min(120, Math.max(16, Math.round(w / 2))), nz = Math.min(120, Math.max(16, Math.round(d / 2)));
    for (let j = 0; j <= nz; j++) {
      for (let i = 0; i <= nx; i++) {
        const x = -w / 2 + (w * i) / nx, z = -d / 2 + (d * j) / nz;
        positions.push(x, terrainLocalHeight(o, x, z), z);
        uvs.push(x / 4, z / 4);
      }
    }
    for (let j = 0; j < nz; j++) for (let i = 0; i < nx; i++) {
      const a = j * (nx + 1) + i, b = a + 1, c = a + nx + 1, e = c + 1;
      index.push(a, c, b, b, c, e);
    }
  } else {
    const rings = 64, segs = 128;
    positions.push(0, terrainLocalHeight(o, 0, 0), 0);
    uvs.push(0, 0);
    for (let k = 1; k <= rings; k++) {
      const r = k / rings * 0.999;
      for (let s = 0; s < segs; s++) {
        const a = (s / segs) * Math.PI * 2;
        const x = Math.cos(a) * r * (w / 2), z = Math.sin(a) * r * (d / 2);
        positions.push(x, terrainLocalHeight(o, x, z), z);
        uvs.push(x / 4, z / 4);
      }
    }
    for (let s = 0; s < segs; s++) index.push(0, 1 + ((s + 1) % segs), 1 + s);
    for (let k = 1; k < rings; k++) {
      const a0 = 1 + (k - 1) * segs, a1 = 1 + k * segs;
      for (let s = 0; s < segs; s++) {
        const s1 = (s + 1) % segs;
        index.push(a0 + s, a0 + s1, a1 + s, a0 + s1, a1 + s1, a1 + s);
      }
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(index);
  geo.computeVertexNormals();

  const nrm = geo.getAttribute('normal');
  const colors: number[] = [];
  const c = new THREE.Color();
  for (let i = 0; i < nrm.count; i++) {
    const steep = smoothstep(0.82, 0.55, nrm.getY(i)); // 0 = level, 1 = cliff
    const x = positions[i * 3], z = positions[i * 3 + 2];
    const v = 0.85 + 0.15 * fbm(x / 6, z / 6, seed + 99, 2);
    c.copy(top).lerp(slope, steep).multiplyScalar(v);
    colors.push(c.r, c.g, c.b);
  }
  geo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ vertexColors: true, map, roughness: 0.95, metalness: 0 }));
  mesh.receiveShadow = true;
  mesh.castShadow = !isFlat(o);
  mesh.name = `${o.id}/surface`;
  g.add(mesh);
}
