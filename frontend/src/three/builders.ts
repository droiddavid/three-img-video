import * as THREE from 'three';
import type { SceneObject } from '../types/scene';
import { buildCastle, buildCastleWall, buildGatehouse, buildHouse, buildKeep, buildPath, buildTower, buildWater } from './buildings';
import { groundTexture } from './procedural';
import { buildRoad, buildShelter } from './street';
import { makeVehicle } from './vehicles';
import { buildBush, buildForest, buildRock, buildTree } from './vegetation';
import { buildTerrain, makeWorld, settle, type World } from './world';

/**
 * Turns one SceneObject into a THREE.Group.
 * Every builder works in local space with the origin at the centre of the
 * object's bottom face, the front facing +z, and size = [w, h, d].
 */

type TextureLookup = (index: number | null | undefined) => THREE.Texture | null;

const DEG = Math.PI / 180;

function mat(color: string, extra: THREE.MeshStandardMaterialParameters = {}) {
  const params: THREE.MeshStandardMaterialParameters = { color: new THREE.Color(color), roughness: 0.75, metalness: 0.05, ...extra };
  if (!params.map) delete params.map; // three.js warns about map: undefined
  return new THREE.MeshStandardMaterial(params);
}

function shadowed<T extends THREE.Object3D>(o: T): T {
  o.traverse((c) => {
    if ((c as THREE.Mesh).isMesh) {
      c.castShadow = true;
      c.receiveShadow = true;
    }
  });
  return o;
}

/** Box whose bottom-centre sits at (x, y, z). */
function box(w: number, h: number, d: number, material: THREE.Material, x = 0, y = 0, z = 0) {
  const m = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), material);
  m.position.set(x, y + h / 2, z);
  return m;
}

function cyl(rTop: number, rBottom: number, h: number, material: THREE.Material, x = 0, y = 0, z = 0, seg = 24) {
  const m = new THREE.Mesh(new THREE.CylinderGeometry(rTop, rBottom, h, seg), material);
  m.position.set(x, y + h / 2, z);
  return m;
}

function lighten(hex: string, amount = 0.25) {
  return '#' + new THREE.Color(hex).lerp(new THREE.Color('#ffffff'), amount).getHexString();
}

function darken(hex: string, amount = 0.35) {
  return '#' + new THREE.Color(hex).lerp(new THREE.Color('#000000'), amount).getHexString();
}

interface Ctx {
  world: World;
  /** Final world-space y of the object's origin. */
  y: number;
}

type Builder = (o: SceneObject, g: THREE.Group, tex: TextureLookup, ctx: Ctx) => void;

const builders: Record<string, Builder> = {
  mesh: (o, g) => buildMeasuredMesh(o, g),
  terrain: (o, g) => buildTerrain(o, g, groundTexture()),
  water: (o, g) => buildWater(o, g),
  rock: (o, g) => buildRock(o, g),
  tree: (o, g) => buildTree(o, g),
  bush: (o, g) => buildBush(o, g),
  forest: (o, g, _t, ctx) => buildForest(o, g, ctx.world, ctx.y),
  path: (o, g, _t, ctx) => buildPath(o, g, ctx.world, ctx.y),
  castle: (o, g) => buildCastle(o, g),
  keep: (o, g) => buildKeep(o, g),
  tower: (o, g) => buildTower(o, g),
  castle_wall: (o, g) => buildCastleWall(o, g),
  gatehouse: (o, g) => buildGatehouse(o, g),
  house: (o, g) => buildHouse(o, g),
  road: (o, g, _t, ctx) => buildRoad(o, g, ctx.world.roads),
  shelter: (o, g) => buildShelter(o, g),
  vehicle: (o, g) => {
    // front towards +z; size = [width, height, length]
    g.add(makeVehicle([o.size[0], o.size[1], o.size[2]], o.color && o.color !== '#cccccc' ? o.color : '#8d9196'));
  },

  floor: (o, g, tex) => {
    const [w, h, d] = o.size;
    g.add(box(w, h, d, mat(o.color, { map: tex(o.image_index) ?? undefined, roughness: 0.6 })));
  },

  ceiling: (o, g) => {
    const [w, h, d] = o.size;
    g.add(box(w, h, d, mat(o.color)));
  },

  wall: (o, g, tex) => {
    const [w, h, d] = o.size;
    g.add(box(w, h, d, mat(o.color, { map: tex(o.image_index) ?? undefined, roughness: 0.9 })));
  },

  window: (o, g) => {
    const [w, h, d] = o.size;
    const f = Math.min(0.06, w * 0.08, h * 0.08);
    const frame = mat(o.color, { roughness: 0.5 });
    const glass = new THREE.MeshPhysicalMaterial({
      color: o.secondary_color ?? '#9fd4ff', transparent: true, opacity: 0.35, roughness: 0.05, metalness: 0.1,
    });
    g.add(box(w, f, d, frame, 0, 0, 0)); // bottom rail
    g.add(box(w, f, d, frame, 0, h - f, 0)); // top rail
    g.add(box(f, h, d, frame, -w / 2 + f / 2, 0, 0));
    g.add(box(f, h, d, frame, w / 2 - f / 2, 0, 0));
    g.add(box(f * 0.6, h - 2 * f, d * 0.8, frame, 0, f, 0)); // vertical mullion
    g.add(box(w - 2 * f, f * 0.6, d * 0.8, frame, 0, h / 2 - f * 0.3, 0)); // horizontal mullion
    const pane = box(w - 2 * f, h - 2 * f, 0.02, glass, 0, f, 0);
    pane.castShadow = false;
    g.add(pane);
    g.add(box(w + 0.12, 0.04, d + 0.1, frame, 0, -0.04, 0.05)); // sill
  },

  door: (o, g) => {
    const [w, h, d] = o.size;
    g.add(box(w, h, d * 0.5, mat(o.color, { roughness: 0.6 })));
    const trim = mat(darken(o.color, 0.2));
    g.add(box(w + 0.1, 0.06, d, trim, 0, h, 0));
    g.add(box(0.05, h, d, trim, -w / 2 - 0.025, 0, 0));
    g.add(box(0.05, h, d, trim, w / 2 + 0.025, 0, 0));
    const knob = new THREE.Mesh(new THREE.SphereGeometry(0.035, 16, 12), mat(o.secondary_color ?? '#c9a227', { metalness: 0.8, roughness: 0.3 }));
    knob.position.set(w * 0.38, h * 0.47, d * 0.3);
    g.add(knob);
  },

  sofa: (o, g) => {
    const [w, h, d] = o.size;
    const body = mat(o.color);
    const cushion = mat(o.secondary_color ?? lighten(o.color));
    const legs = mat('#2a2018');
    const legH = h * 0.1;
    const armW = Math.min(0.22, w * 0.1);
    const backD = d * 0.25;
    const baseH = h * 0.32;
    for (const sx of [-1, 1]) for (const sz of [-1, 1]) g.add(box(0.05, legH, 0.05, legs, sx * (w / 2 - 0.08), 0, sz * (d / 2 - 0.08)));
    g.add(box(w, baseH, d, body, 0, legH, 0));
    g.add(box(w, h - legH, backD, body, 0, legH, -d / 2 + backD / 2));
    for (const sx of [-1, 1]) g.add(box(armW, h * 0.62 - legH, d, body, sx * (w / 2 - armW / 2), legH, 0));
    const n = w > 1.6 ? 3 : 2;
    const cw = (w - 2 * armW) / n;
    for (let i = 0; i < n; i++) {
      const x = -w / 2 + armW + cw * (i + 0.5);
      g.add(box(cw - 0.02, h * 0.13, d - backD - 0.02, cushion, x, legH + baseH, backD / 2));
      g.add(box(cw - 0.04, (h - legH - baseH) * 0.75, 0.14, cushion, x, legH + baseH + h * 0.12, -d / 2 + backD + 0.07));
    }
  },

  chair: (o, g) => {
    const [w, h, d] = o.size;
    const m = mat(o.color);
    const seatH = h * 0.5;
    const t = Math.min(0.045, w * 0.09);
    for (const sx of [-1, 1]) for (const sz of [-1, 1]) g.add(box(t, seatH - 0.05, t, m, sx * (w / 2 - t / 2), 0, sz * (d / 2 - t / 2)));
    g.add(box(w, 0.05, d, mat(o.secondary_color ?? o.color), 0, seatH - 0.05, 0));
    g.add(box(w, h - seatH, 0.05, m, 0, seatH, -d / 2 + 0.025));
  },

  table: (o, g) => {
    const [w, h, d] = o.size;
    const m = mat(o.color, { roughness: 0.55 });
    const top = Math.min(0.05, h * 0.12);
    const leg = Math.min(0.07, w * 0.08);
    g.add(box(w, top, d, m, 0, h - top, 0));
    const legM = mat(o.secondary_color ?? o.color);
    for (const sx of [-1, 1]) for (const sz of [-1, 1]) g.add(box(leg, h - top, leg, legM, sx * (w / 2 - leg), 0, sz * (d / 2 - leg)));
  },

  bed: (o, g) => {
    const [w, h, d] = o.size;
    const frame = mat(o.color);
    const sheet = mat(o.secondary_color ?? '#f2efe8');
    const frameH = h * 0.45;
    g.add(box(w, frameH, d, frame));
    g.add(box(w - 0.06, h - frameH, d - 0.12, sheet, 0, frameH, 0.03));
    g.add(box(w, h * 1.9, 0.08, frame, 0, 0, -d / 2 + 0.04));
    g.add(box(w - 0.04, 0.05, d * 0.6, mat(lighten(o.color, 0.4)), 0, h, d * 0.18));
    const pillows = w > 1.2 ? [-w / 4, w / 4] : [0];
    for (const x of pillows) g.add(box(Math.min(0.6, w * 0.38), 0.12, 0.35, mat('#ffffff'), x, h, -d / 2 + 0.3));
  },

  shelf: (o, g) => {
    const [w, h, d] = o.size;
    const m = mat(o.color);
    const t = 0.03;
    g.add(box(t, h, d, m, -w / 2 + t / 2, 0, 0));
    g.add(box(t, h, d, m, w / 2 - t / 2, 0, 0));
    g.add(box(w, h, 0.01, m, 0, 0, -d / 2 + 0.005));
    const n = Math.max(2, Math.round(h / 0.4));
    for (let i = 0; i <= n; i++) g.add(box(w - 2 * t, t, d, m, 0, Math.min(i * (h / n), h - t), 0));
  },

  cabinet: (o, g) => {
    const [w, h, d] = o.size;
    g.add(box(w, h, d, mat(o.color)));
    const doors = w > 0.8 ? 2 : 1;
    const handle = mat(o.secondary_color ?? '#b8b8b8', { metalness: 0.8, roughness: 0.3 });
    for (let i = 0; i < doors; i++) {
      const cx = -w / 2 + (w / doors) * (i + 0.5);
      g.add(box(w / doors - 0.03, h - 0.06, 0.01, mat(lighten(o.color, 0.08)), cx, 0.03, d / 2 + 0.005));
      g.add(box(0.02, Math.min(0.15, h * 0.2), 0.03, handle, cx + (doors === 2 ? (i === 0 ? 1 : -1) * (w / doors / 2 - 0.06) : w / 2 - 0.08), h * 0.5, d / 2 + 0.02));
    }
  },

  lamp: (o, g) => {
    const [w, h] = o.size;
    const m = mat(o.color, { metalness: 0.5, roughness: 0.4 });
    const shadeColor = o.secondary_color ?? '#f5e6c8';
    g.add(cyl(w * 0.4, w * 0.45, 0.04, m));
    g.add(cyl(0.015, 0.015, h * 0.8, m, 0, 0.04, 0, 12));
    const shade = cyl(w * 0.28, w * 0.5, h * 0.2, mat(shadeColor, { emissive: new THREE.Color(shadeColor), emissiveIntensity: 0.6, side: THREE.DoubleSide }), 0, h * 0.8, 0);
    shade.castShadow = false;
    g.add(shade);
    const bulb = new THREE.PointLight(shadeColor, 4, 7, 2);
    bulb.position.set(0, h * 0.85, 0);
    bulb.castShadow = false;
    g.add(bulb);
  },

  plant: (o, g) => {
    const [w, h] = o.size;
    const potH = h * 0.3;
    g.add(cyl(w * 0.35, w * 0.26, potH, mat(o.color)));
    const leaf = mat(o.secondary_color ?? '#3f8f4a', { roughness: 0.9 });
    const blobs: [number, number, number, number][] = [
      [0, potH + h * 0.25, 0, w * 0.42],
      [w * 0.18, potH + h * 0.45, w * 0.05, w * 0.32],
      [-w * 0.15, potH + h * 0.5, -w * 0.08, w * 0.3],
      [0, potH + h * 0.62, 0, w * 0.26],
    ];
    for (const [x, y, z, r] of blobs) {
      const s = new THREE.Mesh(new THREE.IcosahedronGeometry(r, 1), leaf);
      s.position.set(x, Math.min(y, h - r), z);
      g.add(s);
    }
  },

  rug: (o, g, tex) => {
    const [w, h, d] = o.size;
    g.add(box(w, Math.max(h, 0.01), d, mat(o.color, { map: tex(o.image_index) ?? undefined, roughness: 1 })));
  },

  picture: (o, g, tex) => {
    const [w, h, d] = o.size;
    g.add(box(w, h, d, mat(o.color)));
    const map = tex(o.image_index);
    const art = new THREE.Mesh(
      new THREE.PlaneGeometry(w * 0.88, h * 0.88),
      map ? new THREE.MeshStandardMaterial({ map, roughness: 0.8 }) : mat(o.secondary_color ?? '#c8b48a'),
    );
    art.position.set(0, h / 2, d / 2 + 0.002);
    g.add(art);
  },

  tv: (o, g, tex) => {
    const [w, h, d] = o.size;
    g.add(box(w, h, d, mat(o.color ?? '#111111', { roughness: 0.4 })));
    const map = tex(o.image_index);
    const screen = new THREE.Mesh(
      new THREE.PlaneGeometry(w * 0.95, h * 0.92),
      map
        ? new THREE.MeshBasicMaterial({ map })
        : new THREE.MeshStandardMaterial({ color: '#0b1a2e', emissive: '#10243f', emissiveIntensity: 0.6, roughness: 0.1 }),
    );
    screen.position.set(0, h / 2, d / 2 + 0.002);
    g.add(screen);
  },

  box: (o, g, tex) => {
    const [w, h, d] = o.size;
    g.add(box(w, h, d, mat(o.color, { map: tex(o.image_index) ?? undefined })));
  },

  sphere: (o, g) => {
    const [w, h, d] = o.size;
    const m = new THREE.Mesh(new THREE.SphereGeometry(0.5, 32, 20), mat(o.color));
    m.scale.set(w, h, d);
    m.position.y = h / 2;
    g.add(m);
  },

  cylinder: (o, g) => {
    const [w, h, d] = o.size;
    const m = new THREE.Mesh(new THREE.CylinderGeometry(0.5, 0.5, 1, 32), mat(o.color));
    m.scale.set(w, h, d);
    m.position.y = h / 2;
    g.add(m);
  },

  cone: (o, g) => {
    const [w, h, d] = o.size;
    const m = new THREE.Mesh(new THREE.ConeGeometry(0.5, 1, 32), mat(o.color));
    m.scale.set(w, h, d);
    m.position.y = h / 2;
    g.add(m);
  },

  torus: (o, g) => {
    const [w, h, d] = o.size;
    const m = new THREE.Mesh(new THREE.TorusGeometry(0.35, 0.15, 16, 48), mat(o.color));
    m.scale.set(w, h, d / 0.3);
    m.position.y = h / 2;
    g.add(m);
  },

  plane: (o, g, tex) => {
    const [w, , d] = o.size;
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w, d), mat(o.color, { map: tex(o.image_index) ?? undefined, side: THREE.DoubleSide }));
    m.rotation.x = -Math.PI / 2;
    m.position.y = 0.002;
    g.add(m);
  },
};

export { makeWorld, settle };
export type { World };

/**
 * Builds one object. `world` (from makeWorld over all objects) supplies the ground height, so
 * objects sit on hills, and forests and paths follow the terrain.
 */
const LOOKS: Record<string, THREE.MeshStandardMaterialParameters> = {
  matte: { roughness: 0.9, metalness: 0 },
  glossy: { roughness: 0.15, metalness: 0.05 },
  metal: { roughness: 0.25, metalness: 0.9 },
  glass: { roughness: 0.05, metalness: 0, transparent: true, opacity: 0.35, depthWrite: false },
  emissive: { roughness: 0.6, metalness: 0 },
  fabric: { roughness: 0.95, metalness: 0 },
  wood: { roughness: 0.7, metalness: 0 },
  stone: { roughness: 0.9, metalness: 0 },
  plastic: { roughness: 0.4, metalness: 0 },
  water: { roughness: 0.05, metalness: 0.1, transparent: true, opacity: 0.8 },
};

/** General surface looks: the same rule for any object in any scene. */
function applyMaterial(g: THREE.Group, look: string, color: string) {
  const params = LOOKS[look];
  if (!params) return;
  g.userData.material = look;
  g.traverse((c) => {
    const m = c as THREE.Mesh;
    if (!m.isMesh) return;
    const swap = (src: THREE.Material) => {
      const std = src as THREE.MeshStandardMaterial;
      if (!std.isMeshStandardMaterial) return src;
      const next = std.clone();
      next.setValues(params);
      if (look === 'emissive') {
        next.emissive = new THREE.Color(color);
        next.emissiveIntensity = 1.5;
      }
      return next;
    };
    m.material = Array.isArray(m.material) ? m.material.map(swap) : swap(m.material);
    if (look === 'glass' || look === 'water') m.castShadow = false;
  });
}

/** Rows of identical things (seats, windows, lights, columns): copies of the parts, each `step` further along. */
function repeatParts(g: THREE.Group, count: number, step: [number, number, number]) {
  const parts = [...g.children];
  const n = Math.min(60, Math.max(1, Math.round(count)));
  for (let i = 1; i < n; i++) {
    const copy = new THREE.Group();
    copy.name = `${g.name}#${i + 1}`;
    copy.position.set(step[0] * i, step[1] * i, step[2] * i);
    parts.forEach((p) => copy.add(p.clone()));
    g.add(copy);
  }
}

// ------------------------------------------------------------------ meshes measured from a photo

const pendingMeshes = new Set<Promise<void>>();

/** Resolves once every photo mesh that is loading has arrived (used before rendering for comparisons). */
export function meshesReady(): Promise<void> {
  return Promise.allSettled([...pendingMeshes]).then(() => undefined);
}

const srgbToLinear = (c: number) => (c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4));

/**
 * Loads a binary mesh written by the photo-to-3D worker: float32 positions, [float32 uvs], [float32 colours],
 * uint32 indices. The surface is unlit and not tone-mapped, so from the photo's camera it looks like the photo.
 */
function buildMeasuredMesh(o: SceneObject, g: THREE.Group) {
  const info = o.mesh_info;
  if (!o.mesh_url || !info) {
    g.add(box(o.size[0], o.size[1], o.size[2], mat(o.color)));
    return;
  }
  const job = (async () => {
    const res = await fetch(o.mesh_url!);
    if (!res.ok) throw new Error(`Could not load ${o.mesh_url}`);
    const buf = await res.arrayBuffer();
    const n = info.vertices;
    let off = 0;
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(buf, off, n * 3), 3));
    off += n * 12;
    if (info.uv) {
      geo.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(buf, off, n * 2), 2));
      off += n * 8;
    }
    if (info.color) {
      const col = new Float32Array(buf.slice(off, off + n * 12));
      for (let i = 0; i < col.length; i++) col[i] = srgbToLinear(col[i]);
      geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
      off += n * 12;
    }
    geo.setIndex(new THREE.BufferAttribute(new Uint32Array(buf, off, info.indices), 1));
    geo.computeBoundingSphere();
    const material = new THREE.MeshBasicMaterial({ side: THREE.DoubleSide, toneMapped: false, vertexColors: info.color });
    if (o.texture_url && info.uv) {
      const t = await new THREE.TextureLoader().loadAsync(o.texture_url);
      t.colorSpace = THREE.SRGBColorSpace;
      t.anisotropy = 4;
      material.map = t;
      if (info.alpha) material.alphaTest = 0.5; // the object's exact outline is the texture's alpha
    } else if (!info.color) {
      material.color.set(o.color);
    }
    const m = new THREE.Mesh(geo, material);
    m.name = `${o.id}:surface`;
    m.castShadow = true;
    g.add(m);
  })().catch((e) => {
    console.error(e);
    g.add(box(o.size[0], o.size[1], o.size[2], mat(o.color)));
  });
  pendingMeshes.add(job);
  job.finally(() => pendingMeshes.delete(job));
}

export function buildObject(o: SceneObject, tex: TextureLookup, world: World, y: number): THREE.Group {
  const g = new THREE.Group();
  g.name = o.id;
  g.userData = { id: o.id, label: o.label, kind: o.kind, group: o.group ?? null };
  (builders[o.kind] ?? builders.box)(o, g, tex, { world, y });
  if (o.material && o.kind !== 'terrain') applyMaterial(g, o.material, o.color);
  if ((o.repeat_count ?? 1) > 1 && o.repeat_step && o.kind !== 'terrain') repeatParts(g, o.repeat_count!, o.repeat_step);
  g.position.set(o.position[0], y, o.position[2]);
  // Forests and paths are laid out in world axes, so they ignore rotation.
  if (o.kind !== 'forest' && o.kind !== 'path') g.rotation.set(o.rotation[0] * DEG, o.rotation[1] * DEG, o.rotation[2] * DEG);
  if (o.kind === 'path') g.rotation.set(0, 0, 0);
  return o.kind === 'terrain' ? g : shadowed(g);
}
