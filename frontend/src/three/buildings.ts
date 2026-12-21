import * as THREE from 'three';
import type { SceneObject } from '../types/scene';
import { STONE_TILE, hashString, place, plainMat, rng, roofTexture, scaleUV, shade, stoneMat, tiledBox, tiledCylinder } from './procedural';
import type { World } from './world';

/**
 * Castles and other buildings. Every building is a group of NAMED parts ("castle_1/tower_ne",
 * "castle_1/gatehouse", ...) with userData.part, so actors can later be sent to a part by name.
 * Masonry starts SINK metres below the object's origin so it never floats over a slope.
 */

const SINK = 4;
const DEG = Math.PI / 180;

interface Mats {
  stone: THREE.Material;
  trim: THREE.Material;
  roof: THREE.Material;
  dark: THREE.Material;
  wood: THREE.Material;
  iron: THREE.Material;
}

function mats(o: SceneObject): Mats {
  const stone = o.color || '#9a958a';
  const roof = new THREE.MeshStandardMaterial({ color: o.secondary_color || '#4a4f5a', map: roofTexture(), roughness: 0.8, flatShading: true });
  return {
    stone: stoneMat(stone),
    trim: stoneMat(shade(stone, -0.12)),
    roof,
    dark: plainMat('#16130f', { roughness: 1 }),
    wood: plainMat('#5b3b22', { roughness: 0.9 }),
    iron: plainMat('#2b2b2b', { metalness: 0.6, roughness: 0.5 }),
  };
}

function part(parent: THREE.Group, owner: string, name: string): THREE.Group {
  const g = new THREE.Group();
  g.name = `${owner}/${name}`;
  g.userData = { part: name, owner };
  parent.add(g);
  return g;
}

/** Stone box from y0 to y1 (bottom-centre at x, z). */
function block(g: THREE.Object3D, m: THREE.Material, w: number, y0: number, y1: number, d: number, x = 0, z = 0) {
  const mesh = place(tiledBox(w, y1 - y0, d), m, x, y0, z);
  g.add(mesh);
  return mesh;
}

/** Row of merlons (battlements) along local x, centred, on top of y. */
function merlons(g: THREE.Object3D, m: THREE.Material, length: number, y: number, z: number, thick: number) {
  const mw = 0.7, gap = 0.55, mh = 0.9;
  const n = Math.max(1, Math.floor((length + gap) / (mw + gap)));
  const span = n * mw + (n - 1) * gap;
  for (let i = 0; i < n; i++) block(g, m, mw, y, y + mh, thick, -span / 2 + mw / 2 + i * (mw + gap), z);
}

/** Merlons around a circle. */
function ringMerlons(g: THREE.Object3D, m: THREE.Material, r: number, y: number) {
  const n = Math.max(6, Math.round((Math.PI * 2 * r) / 1.3));
  for (let i = 0; i < n; i++) {
    const a = (i / n) * Math.PI * 2;
    const mesh = place(tiledBox(0.7, 0.9, 0.5), m, Math.cos(a) * (r - 0.25), y, Math.sin(a) * (r - 0.25));
    mesh.rotation.y = -a + Math.PI / 2;
    g.add(mesh);
  }
}

/** Dark slit / window on a face: thin box sticking out slightly at (x, y, z) facing rotY. */
function slit(g: THREE.Object3D, m: THREE.Material, x: number, y: number, z: number, rotY: number, w = 0.25, h = 1.1) {
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(w, h, 0.12), m);
  mesh.position.set(x, y + h / 2, z);
  mesh.rotation.y = rotY;
  mesh.castShadow = false;
  g.add(mesh);
}

/** Round tower: shaft, corbelled parapet, battlements or conical roof, arrow slits. Base at y = 0. */
export function roundTower(g: THREE.Group, M: Mats, r: number, h: number, style: string, seed: number) {
  const rnd = rng(seed);
  g.add(place(tiledCylinder(r, r * 1.06, h + SINK), M.stone, 0, -SINK, 0));
  g.add(place(tiledCylinder(r * 1.12, r * 1.0, 0.6), M.trim, 0, h, 0)); // corbel ring
  const top = h + 0.6;
  g.add(place(tiledCylinder(r * 1.12, r * 1.12, 0.12), M.trim, 0, top - 0.05, 0)); // floor of the walk
  const conical = style.includes('con') || style.includes('roof') || style.includes('spire');
  if (conical) {
    g.add(place(tiledCylinder(r * 1.12, r * 1.12, 1.2, 28, STONE_TILE, true), M.stone, 0, top, 0));
    const roofH = r * 2.4;
    const roof = place(scaleUV(new THREE.ConeGeometry(r * 1.35, roofH, 20, 1), 1), M.roof, 0, top + 1.2, 0);
    g.add(roof);
    const finial = place(new THREE.ConeGeometry(0.12, 1.4, 6), M.iron, 0, top + 1.2 + roofH - 0.1, 0);
    g.add(finial);
  } else {
    ringMerlons(g, M.stone, r * 1.12, top);
  }
  const levels = Math.max(1, Math.floor(h / 4));
  for (let l = 0; l < levels; l++) {
    const a = rnd() * Math.PI * 2;
    for (let k = 0; k < 3; k++) {
      const aa = a + (k * Math.PI * 2) / 3;
      slit(g, M.dark, Math.cos(aa) * (r * 1.03), 2 + l * 4, Math.sin(aa) * (r * 1.03), -aa + Math.PI / 2);
    }
  }
}

/** Straight curtain wall along local x with a wall-walk and battlements on the outer (+z) side. */
export function curtainWall(g: THREE.Group, M: Mats, length: number, h: number, t: number) {
  block(g, M.stone, length, -SINK, h, t);
  merlons(g, M.stone, length, h, t / 2 - 0.25, 0.5);
  block(g, M.trim, length, h - 0.15, h + 0.35, 0.4, 0, -t / 2 + 0.2); // inner parapet
}

/** Archway block: a stone slab of w x h x d with an arched opening of ow x oh, centred. */
function archBlock(w: number, h: number, d: number, ow: number, oh: number) {
  const s = new THREE.Shape();
  s.moveTo(-w / 2, -SINK);
  s.lineTo(w / 2, -SINK);
  s.lineTo(w / 2, h);
  s.lineTo(-w / 2, h);
  s.closePath();
  const hole = new THREE.Path();
  const spring = oh - ow / 2;
  hole.moveTo(-ow / 2, 0);
  hole.lineTo(ow / 2, 0);
  hole.lineTo(ow / 2, spring);
  hole.absarc(0, spring, ow / 2, 0, Math.PI, false);
  hole.lineTo(-ow / 2, 0);
  s.holes.push(hole);
  const geo = new THREE.ExtrudeGeometry(s, { depth: d, bevelEnabled: false, curveSegments: 16 });
  geo.translate(0, 0, -d / 2);
  return scaleUV(geo, 1 / STONE_TILE);
}

/** Gatehouse: arched passage with a portcullis between two round towers, facing +z. size = [w, h, d]. */
export function gatehouse(g: THREE.Group, M: Mats, w: number, h: number, d: number, style: string, seed: number, owner: string) {
  const ow = Math.min(4, w * 0.3), oh = Math.min(5.5, h * 0.55);
  const body = new THREE.Mesh(archBlock(w * 0.6, h, d, ow, oh), M.stone);
  g.add(body);
  merlons(g, M.stone, w * 0.6, h, d / 2 - 0.25, 0.5);
  merlons(g, M.stone, w * 0.6, h, -d / 2 + 0.25, 0.5);
  // passage floor, dark interior and portcullis
  block(g, M.trim, ow, -0.05, 0.05, d, 0, 0);
  const bars = part(g, owner, 'portcullis');
  for (let i = 0; i <= 6; i++) block(bars, M.iron, 0.08, 0.6, oh - 0.2, 0.08, -ow / 2 + 0.2 + (i * (ow - 0.4)) / 6, d / 2 - 0.4);
  for (let j = 0; j < 4; j++) block(bars, M.iron, ow - 0.3, 0.8 + j * ((oh - 1.6) / 3), 0.86 + j * ((oh - 1.6) / 3), 0.08, 0, d / 2 - 0.4);
  const tr = Math.min(w * 0.22, d * 0.6);
  for (const sx of [-1, 1]) {
    const t = part(g, owner, sx < 0 ? 'gate_tower_left' : 'gate_tower_right');
    t.position.set(sx * (w / 2 - tr), 0, d * 0.1);
    roundTower(t, M, tr, h * 1.15, style, seed + sx);
  }
  // doors swung open against the passage walls
  for (const sx of [-1, 1]) {
    const door = block(g, M.wood, 0.15, 0, oh * 0.8, ow * 0.55, sx * (ow / 2 - 0.1), d / 2 - ow * 0.3 - 0.6);
    door.name = `${owner}/gate_door_${sx < 0 ? 'left' : 'right'}`;
  }
}

/** Keep / great tower: tall square block with battlements, windows, a door and corner turrets. */
export function keep(g: THREE.Group, M: Mats, w: number, h: number, d: number, style: string, seed: number, owner: string) {
  block(g, M.stone, w, -SINK, h, d);
  block(g, M.trim, w + 0.6, h, h + 0.5, d + 0.6); // corbel band
  merlons(g, M.stone, w + 0.6, h + 0.5, d / 2 + 0.05, 0.5);
  merlons(g, M.stone, w + 0.6, h + 0.5, -d / 2 - 0.05, 0.5);
  const side = new THREE.Group();
  side.rotation.y = Math.PI / 2;
  merlons(side, M.stone, d + 0.6, h + 0.5, w / 2 + 0.05, 0.5);
  merlons(side, M.stone, d + 0.6, h + 0.5, -w / 2 - 0.05, 0.5);
  g.add(side);
  // windows on all four faces
  const floors = Math.max(1, Math.floor(h / 4.5));
  for (let f = 1; f <= floors; f++) {
    const y = f * (h / (floors + 1)) - 0.6;
    for (let i = -1; i <= 1; i++) {
      slit(g, M.dark, (i * w) / 3.5, y, d / 2 + 0.02, 0, 0.6, 1.4);
      slit(g, M.dark, (i * w) / 3.5, y, -d / 2 - 0.02, 0, 0.6, 1.4);
      slit(g, M.dark, w / 2 + 0.02, y, (i * d) / 3.5, Math.PI / 2, 0.6, 1.4);
      slit(g, M.dark, -w / 2 - 0.02, y, (i * d) / 3.5, Math.PI / 2, 0.6, 1.4);
    }
  }
  const door = part(g, owner, 'keep_door');
  block(door, M.wood, 1.8, 0, 3, 0.2, 0, d / 2 + 0.05);
  block(door, M.trim, 2.4, 3, 3.4, 0.4, 0, d / 2 + 0.1);
  const tr = Math.max(1, Math.min(w, d) * 0.12);
  let k = 0;
  for (const sx of [-1, 1]) for (const sz of [-1, 1]) {
    const t = part(g, owner, `keep_turret_${++k}`);
    t.position.set(sx * (w / 2), 0, sz * (d / 2));
    roundTower(t, M, tr, h + 2.5, style, seed + k);
  }
}

/** A complete castle: corner (and extra) towers, curtain walls, a gatehouse on +z, a keep and a courtyard. */
export function buildCastle(o: SceneObject, g: THREE.Group) {
  const [w, h, d] = o.size;
  const M = mats(o);
  const seed = o.seed ?? hashString(o.id);
  const style = (o.style ?? 'conical').toLowerCase();
  const t = Math.min(3, Math.max(1.6, h * 0.28)); // wall thickness
  const tr = Math.min(5, Math.max(2, Math.min(w, d) * 0.09)); // tower radius
  const th = h * 1.5;

  // Corner positions, then extra towers along the sides (count > 4), clockwise from front-left.
  const corners: [number, number][] = [[-w / 2, d / 2], [-w / 2, -d / 2], [w / 2, -d / 2], [w / 2, d / 2]];
  const n = Math.max(4, Math.min(12, o.count ?? 4));
  const ring: [number, number][] = [];
  const extra = n - 4;
  const sides = corners.map((c, k) => [c, corners[(k + 1) % 4]] as const);
  // distribute extra towers over the left, back and right sides (the front has the gatehouse)
  const perSide = [0, 0, 0, 0];
  for (let i = 0; i < extra; i++) perSide[[0, 1, 2, 0, 1, 2, 1][i % 7]]++;
  sides.forEach(([a, b], k) => {
    ring.push(a);
    for (let i = 1; i <= perSide[k]; i++) {
      const f = i / (perSide[k] + 1);
      ring.push([a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f]);
    }
  });

  ring.forEach(([x, z], i) => {
    const isCorner = corners.some(([cx, cz]) => cx === x && cz === z);
    const name = isCorner ? `tower_${z > 0 ? 'front' : 'back'}_${x < 0 ? 'left' : 'right'}` : `tower_${i + 1}`;
    const tg = part(g, o.id, name);
    tg.position.set(x, 0, z);
    roundTower(tg, M, isCorner ? tr : tr * 0.8, isCorner ? th : th * 0.85, style, seed + i);
  });

  // Curtain walls between consecutive towers. The front wall (last segment, corners[3] -> corners[0]) gets the gatehouse.
  const gw = Math.min(w * 0.45, Math.max(8, w * 0.28));
  for (let i = 0; i < ring.length; i++) {
    const a = ring[i], b = ring[(i + 1) % ring.length];
    const len = Math.hypot(b[0] - a[0], b[1] - a[1]);
    const ang = Math.atan2(-(b[1] - a[1]), b[0] - a[0]);
    const mid: [number, number] = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
    // outward normal (walls run clockwise seen from above), so battlements face outwards
    const isFront = Math.abs(a[1] - d / 2) < 1e-6 && Math.abs(b[1] - d / 2) < 1e-6;
    const pieces: [number, number][] = isFront
      ? [[-(len / 2), -gw / 2], [gw / 2, len / 2]] // two stubs either side of the gate
      : [[-(len / 2), len / 2]];
    pieces.forEach(([s0, s1], k) => {
      const segLen = s1 - s0 - 0.2;
      if (segLen <= 0.5) return;
      const wg = part(g, o.id, isFront ? `wall_front_${k ? 'right' : 'left'}` : `wall_${i + 1}`);
      wg.position.set(mid[0], 0, mid[1]);
      wg.rotation.y = ang;
      const inner = new THREE.Group();
      inner.position.x = (s0 + s1) / 2;
      // local +z must point outwards; flip when the outward side is -z
      const outward = new THREE.Vector3(0, 0, 1).applyAxisAngle(new THREE.Vector3(0, 1, 0), ang);
      if (outward.x * mid[0] + outward.z * mid[1] < 0) inner.rotation.y = Math.PI;
      curtainWall(inner, M, segLen, h, t);
      wg.add(inner);
    });
  }

  const gh = part(g, o.id, 'gatehouse');
  gh.position.set(0, 0, d / 2);
  gatehouse(gh, M, gw, h * 1.25, t * 2.2, style, seed + 50, o.id);

  const kp = part(g, o.id, 'keep');
  const kw = w * 0.32, kd = d * 0.3;
  kp.position.set(0, 0, -d / 2 + kd / 2 + tr + 2);
  keep(kp, M, kw, h * 2, kd, style, seed + 70, o.id);

  const yard = part(g, o.id, 'courtyard');
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(w - t, d - t), plainMat(shade(o.color || '#9a958a', -0.35), { roughness: 1 }));
  ground.rotation.x = -Math.PI / 2;
  ground.position.y = 0.04;
  ground.receiveShadow = true;
  yard.add(ground);
  // a well in the courtyard
  const well = part(g, o.id, 'well');
  well.position.set(w * 0.22, 0, d * 0.12);
  well.add(place(tiledCylinder(0.9, 0.9, 0.9, 16, 1, true), M.stone));
  well.add(place(new THREE.CylinderGeometry(0.75, 0.75, 0.05, 16), M.dark, 0, 0.6, 0));
}

export function buildKeep(o: SceneObject, g: THREE.Group) {
  const [w, h, d] = o.size;
  keep(g, mats(o), w, h, d, (o.style ?? 'crenellated').toLowerCase(), o.seed ?? hashString(o.id), o.id);
}

export function buildTower(o: SceneObject, g: THREE.Group) {
  const [w, h, d] = o.size;
  roundTower(g, mats(o), Math.max(0.8, Math.min(w, d) / 2), h, (o.style ?? 'crenellated').toLowerCase(), o.seed ?? hashString(o.id));
}

export function buildCastleWall(o: SceneObject, g: THREE.Group) {
  const [w, h, d] = o.size;
  curtainWall(g, mats(o), w, h, Math.max(1, d));
}

export function buildGatehouse(o: SceneObject, g: THREE.Group) {
  const [w, h, d] = o.size;
  gatehouse(g, mats(o), w, h, Math.max(2, d), (o.style ?? 'crenellated').toLowerCase(), o.seed ?? hashString(o.id), o.id);
}

/** Cottage: plastered walls on a stone plinth, pitched roof, door, windows, chimney. Front faces +z. */
export function buildHouse(o: SceneObject, g: THREE.Group) {
  const [w, h, d] = o.size;
  const wallH = h * 0.55;
  const wallM = plainMat(o.color || '#d8cdb4', { roughness: 0.95 });
  const M = mats({ ...o, color: '#8d877b' });
  block(g, M.stone, w + 0.2, -SINK, 0.5, d + 0.2);
  g.add(place(new THREE.BoxGeometry(w, wallH, d), wallM, 0, 0.5, 0));
  const roofH = h - wallH - 0.5;
  const s = new THREE.Shape();
  s.moveTo(-d / 2 - 0.4, 0);
  s.lineTo(d / 2 + 0.4, 0);
  s.lineTo(0, roofH);
  s.closePath();
  const roofGeo = scaleUV(new THREE.ExtrudeGeometry(s, { depth: w + 0.6, bevelEnabled: false }), 0.5);
  const roof = new THREE.Mesh(roofGeo, M.roof);
  roof.rotation.y = Math.PI / 2;
  roof.position.set(-(w + 0.6) / 2, 0.5 + wallH, 0);
  roof.name = `${o.id}/roof`;
  g.add(roof);
  const door = part(g, o.id, 'door');
  block(door, M.wood, 1, 0.5, 2.6, 0.1, -w * 0.15, d / 2 + 0.03);
  for (const x of [w * 0.22]) slit(g, M.dark, x, 1.5, d / 2 + 0.03, 0, 0.9, 0.9);
  for (const sx of [-1, 1]) slit(g, M.dark, sx * (w / 2 + 0.03), 1.5, 0, Math.PI / 2, 0.9, 0.9);
  block(g, M.stone, 0.6, 0.5 + wallH, 0.5 + wallH + roofH * 0.9, 0.6, w * 0.3, -d * 0.15);
}

/** Dirt or stone path draped over the terrain. size = [width, -, length], runs along local z. */
export function buildPath(o: SceneObject, g: THREE.Group, world: World, worldY: number) {
  const [w, , len] = o.size;
  const segs = Math.max(4, Math.round(len / 1.5));
  const geo = new THREE.PlaneGeometry(w, len, 2, segs);
  geo.rotateX(-Math.PI / 2);
  const pos = geo.getAttribute('position') as THREE.BufferAttribute;
  const a = (o.rotation[1] ?? 0) * DEG;
  for (let i = 0; i < pos.count; i++) {
    const lx = pos.getX(i), lz = pos.getZ(i);
    const rx = lx * Math.cos(a) + lz * Math.sin(a);
    const rz = -lx * Math.sin(a) + lz * Math.cos(a);
    pos.setXYZ(i, rx, world.heightAt(o.position[0] + rx, o.position[2] + rz) - worldY + 0.06, rz);
  }
  geo.computeVertexNormals();
  const mesh = new THREE.Mesh(geo, plainMat(o.color || '#8a7556', { roughness: 1 }));
  mesh.receiveShadow = true;
  g.add(mesh);
}

/** Lake / pond surface: an elliptical sheet slightly above the ground. */
export function buildWater(o: SceneObject, g: THREE.Group) {
  const [w, , d] = o.size;
  const geo = new THREE.CircleGeometry(0.5, 48);
  geo.rotateX(-Math.PI / 2);
  const m = new THREE.MeshPhysicalMaterial({ color: o.color || '#3d6f8a', roughness: 0.08, metalness: 0.1, transparent: true, opacity: 0.88, clearcoat: 1 });
  const mesh = new THREE.Mesh(geo, m);
  mesh.scale.set(w, 1, d);
  mesh.position.y = 0.2;
  mesh.receiveShadow = true;
  g.add(mesh);
  const bank = new THREE.Mesh(new THREE.RingGeometry(0.5, 0.56, 48).rotateX(-Math.PI / 2), plainMat('#6b5a3e', { roughness: 1 }));
  bank.scale.set(w, 1, d);
  bank.position.y = 0.17;
  g.add(bank);
}
