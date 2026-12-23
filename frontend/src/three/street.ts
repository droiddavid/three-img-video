import * as THREE from 'three';
import type { SceneObject } from '../types/scene';

/**
 * Roads and street furniture, for any town, city or country road the user describes.
 *
 * A road runs along its local z. size = [total width incl. sidewalks, curb height, length].
 * count = driving lanes (split half each way unless style says "one_way"); style may add "parking" (a parked-car
 * lane on each side) and "left_hand" (traffic keeps left). Whatever width is left over becomes raised sidewalks.
 */
const DEG = Math.PI / 180;
export const LANE_W = 3.3;
export const PARK_W = 2.4;
/** The carriageway stands this far above the road's origin, so uneven ground never shows through it. */
export const ROAD_LIFT = 0.08;
const SINK = 1.0; // reaches down into the ground it rests on

export interface RoadLayout {
  lanes: number;
  oneWay: boolean;
  parking: boolean;
  leftHand: boolean;
  /** half width of the carriageway (driving + parking lanes), metres from the centre line */
  half: number;
  sidewalk: number;
  curb: number;
  /** each lane's centre (local x) and which way it runs along local z (+1 / -1), outermost first per side */
  laneList: { x: number; dir: 1 | -1; parked: boolean }[];
}

export function roadLayout(o: SceneObject): RoadLayout {
  const style = (o.style ?? '').toLowerCase();
  const lanes = Math.max(1, Math.min(10, Math.round(o.count ?? 2)));
  const oneWay = /one[_\s-]?way/.test(style) || lanes === 1;
  const parking = /park/.test(style);
  const leftHand = /left/.test(style);
  const half = (lanes * LANE_W + (parking ? 2 * PARK_W : 0)) / 2;
  const curb = Math.min(0.25, Math.max(0.1, o.size[1] || 0.15));
  const sidewalk = Math.max(1.5, (o.size[0] - 2 * half) / 2);
  const laneList: RoadLayout['laneList'] = [];
  // right-hand traffic: facing +z, your right is -x, so the -x half runs +z
  const dirOf = (x: number): 1 | -1 => (oneWay ? 1 : ((x < 0) !== leftHand ? 1 : -1));
  let x = -half;
  if (parking) { laneList.push({ x: x + PARK_W / 2, dir: dirOf(x + PARK_W / 2), parked: true }); x += PARK_W; }
  for (let i = 0; i < lanes; i++) {
    const cx = x + LANE_W / 2;
    // the middle lane of an odd two-way road goes with the near side
    laneList.push({ x: cx, dir: dirOf(Math.abs(cx) < 0.01 ? -1 : cx), parked: false });
    x += LANE_W;
  }
  if (parking) laneList.push({ x: x + PARK_W / 2, dir: dirOf(x + PARK_W / 2), parked: true });
  return { lanes, oneWay, parking, leftHand, half, sidewalk, curb, laneList };
}

function plain(color: string, rough = 0.95) {
  return new THREE.MeshStandardMaterial({ color: new THREE.Color(color), roughness: rough, metalness: 0 });
}

/** Stretches of this road's local z where another road crosses it (its carriageway): no curb, sidewalk or lane
 * line there, so the junction is open. Works for any angle; a road that stops short of this one is ignored. */
export function crossings(o: SceneObject, roads: SceneObject[]): [number, number][] {
  const a = (o.rotation[1] ?? 0) * DEG;
  const len = o.size[2];
  const out: [number, number][] = [];
  for (const r of roads) {
    if (r === o || r.id === o.id) continue;
    const b = (r.rotation[1] ?? 0) * DEG;
    const sin = Math.abs(Math.sin(b - a));
    if (sin < 0.35) continue; // (nearly) parallel: not a junction
    // where r's centre line meets o's centre line, in o's local z, and in r's local z
    const ux = Math.sin(a), uz = Math.cos(a); // o runs along (ux, uz)
    const vx = Math.sin(b), vz = Math.cos(b);
    const dx = r.position[0] - o.position[0], dz = r.position[2] - o.position[2];
    const den = ux * vz - uz * vx;
    const t = (dx * vz - dz * vx) / den; // along o
    const s = (dx * uz - dz * ux) / den; // along r (negated direction is fine: we only need |s|)
    if (Math.abs(s) > r.size[2] / 2 + roadLayout(o).half + roadLayout(o).sidewalk) continue; // r doesn't reach o
    if (Math.abs(t) > len / 2 + 1) continue;
    const w = roadLayout(r).half / sin;
    out.push([t - w, t + w]);
  }
  return out.sort((p, q) => p[0] - q[0]);
}

/** The parts of [z0, z1] outside the gaps. */
function pieces(z0: number, z1: number, gaps: [number, number][]): [number, number][] {
  const out: [number, number][] = [];
  let at = z0;
  for (const [g0, g1] of gaps) {
    if (g1 <= at || g0 >= z1) continue;
    if (g0 > at) out.push([at, g0]);
    at = Math.max(at, g1);
  }
  if (at < z1) out.push([at, z1]);
  return out.filter(([p, q]) => q - p > 0.05);
}

/** Asphalt with lane markings, curbs and raised sidewalks on both sides, open where other roads cross. */
export function buildRoad(o: SceneObject, g: THREE.Group, roads: SceneObject[] = []) {
  const L = roadLayout(o);
  const len = Math.max(2, o.size[2]);
  const asphalt = plain(o.color && o.color !== '#cccccc' ? o.color : '#3b3c3f');
  const paving = plain(o.secondary_color || '#a9a59c');
  const white = plain('#e9e9e4', 0.7);
  const yellow = plain('#e0b23a', 0.7);

  const road = new THREE.Mesh(new THREE.BoxGeometry(2 * L.half, ROAD_LIFT + SINK, len), asphalt);
  road.position.y = (ROAD_LIFT - SINK) / 2;
  road.receiveShadow = true;
  road.name = 'carriageway';
  g.add(road);
  const gaps = crossings(o, roads);
  const open = pieces(-len / 2, len / 2, gaps);
  for (const side of [-1, 1]) {
    for (const [z0, z1] of open) {
      const pave = new THREE.Mesh(new THREE.BoxGeometry(L.sidewalk, ROAD_LIFT + L.curb + SINK, z1 - z0), paving);
      pave.position.set(side * (L.half + L.sidewalk / 2), (ROAD_LIFT + L.curb - SINK) / 2, (z0 + z1) / 2);
      pave.castShadow = pave.receiveShadow = true;
      pave.name = side < 0 ? 'sidewalk_left' : 'sidewalk_right';
      g.add(pave);
      const curbStone = new THREE.Mesh(new THREE.BoxGeometry(0.18, ROAD_LIFT + L.curb + 0.01 + SINK, z1 - z0), plain('#8c8a84'));
      curbStone.position.set(side * (L.half + 0.09), (ROAD_LIFT + L.curb + 0.01 - SINK) / 2, (z0 + z1) / 2);
      g.add(curbStone);
    }
  }

  const y = ROAD_LIFT + 0.004;
  const line = (x: number, w: number, m: THREE.Material, dash = 0, gap = 0) => {
    for (const [z0, z1] of open) stripe(x, w, m, dash, gap, z0, z1);
  };
  const stripe = (x: number, w: number, m: THREE.Material, dash: number, gap: number, z0: number, z1: number) => {
    if (!dash) {
      const s = new THREE.Mesh(new THREE.PlaneGeometry(w, z1 - z0).rotateX(-Math.PI / 2), m);
      s.position.set(x, y, (z0 + z1) / 2);
      g.add(s);
      return;
    }
    const geo = new THREE.PlaneGeometry(w, dash).rotateX(-Math.PI / 2);
    const n = Math.floor((z1 - z0) / (dash + gap));
    const inst = new THREE.InstancedMesh(geo, m, Math.max(1, n));
    const mtx = new THREE.Matrix4();
    for (let i = 0; i < n; i++) inst.setMatrixAt(i, mtx.makeTranslation(x, y, z0 + dash / 2 + i * (dash + gap)));
    inst.count = n;
    g.add(inst);
  };
  // edges of the driving lanes, lines between lanes
  const driving = L.laneList.filter((l) => !l.parked);
  const left = driving[0].x - LANE_W / 2;
  const right = driving[driving.length - 1].x + LANE_W / 2;
  line(left + 0.1, 0.12, white);
  line(right - 0.1, 0.12, white);
  for (let i = 1; i < driving.length; i++) {
    const x = (driving[i - 1].x + driving[i].x) / 2;
    if (driving[i - 1].dir !== driving[i].dir) {
      line(x - 0.1, 0.1, yellow);
      line(x + 0.1, 0.1, yellow);
    } else line(x, 0.12, white, 3, 6);
  }
  // parking bays
  if (L.parking) {
    for (const p of L.laneList.filter((l) => l.parked)) {
      const n = Math.floor(len / 6);
      const geo = new THREE.PlaneGeometry(PARK_W * 0.8, 0.1).rotateX(-Math.PI / 2);
      const inst = new THREE.InstancedMesh(geo, white, Math.max(1, n));
      const mtx = new THREE.Matrix4();
      let k = 0;
      for (let i = 0; i < n; i++) {
        const z = -len / 2 + 3 + i * 6;
        if (gaps.some(([g0, g1]) => z > g0 - 0.5 && z < g1 + 0.5)) continue;
        inst.setMatrixAt(k++, mtx.makeTranslation(p.x, y, z));
      }
      inst.count = k;
      g.add(inst);
    }
  }
}

/** Height of the road's surface above its origin at local x: the carriageway, or the curb-high sidewalk. */
export function roadTop(o: SceneObject, lx: number) {
  const L = roadLayout(o);
  return ROAD_LIFT + (Math.abs(lx) < L.half ? 0 : L.curb);
}

/** A roofed open shelter (bus stop, tram stop, market stall frame...): back panel, roof, posts, a bench. */
export function buildShelter(o: SceneObject, g: THREE.Group) {
  const [w, h, d] = o.size;
  const frame = plain(o.color && o.color !== '#cccccc' ? o.color : '#6f747a', 0.6);
  const glass = new THREE.MeshStandardMaterial({ color: '#b8c8d0', roughness: 0.1, metalness: 0, transparent: true, opacity: 0.45 });
  const add = (m: THREE.Mesh, x: number, yy: number, z: number) => {
    m.position.set(x, yy, z);
    m.castShadow = m.receiveShadow = true;
    g.add(m);
  };
  add(new THREE.Mesh(new THREE.BoxGeometry(w + 0.2, 0.08, d + 0.2), frame), 0, h - 0.04, 0);
  for (const x of [-w / 2, w / 2]) for (const z of [-d / 2, d / 2]) add(new THREE.Mesh(new THREE.BoxGeometry(0.08, h - 0.08, 0.08), frame), x, (h - 0.08) / 2, z);
  add(new THREE.Mesh(new THREE.BoxGeometry(w, h * 0.75, 0.03), glass), 0, 0.15 + h * 0.375, -d / 2);
  add(new THREE.Mesh(new THREE.BoxGeometry(0.03, h * 0.75, d * 0.8), glass), -w / 2, 0.15 + h * 0.375, -d * 0.1);
  add(new THREE.Mesh(new THREE.BoxGeometry(w * 0.7, 0.06, 0.4), frame), 0, 0.45, -d / 2 + 0.3);
  // sign post at the open end
  add(new THREE.Mesh(new THREE.CylinderGeometry(0.04, 0.04, 2.6, 10), frame), w / 2 + 0.5, 1.3, d / 2);
  add(new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.45, 0.45), plain('#d9d9d4', 0.6)), w / 2 + 0.5, 2.45, d / 2);
}

/** Places on the stage that are not one object, by name: where roads cross ("intersection", "intersection_2"...).
 * Shots can be on them; the AI director is told about them too (backend street_layout.spots). */
export function namedSpots(objects: SceneObject[]): { id: string; label: string; x: number; z: number; size: number }[] {
  const roads = objects.filter((o) => o.kind === 'road');
  const out: { id: string; label: string; x: number; z: number; size: number }[] = [];
  for (let i = 0; i < roads.length; i++) {
    for (let j = i + 1; j < roads.length; j++) {
      const o = roads[i], r = roads[j];
      const gap = crossings(o, [r])[0];
      if (!gap) continue;
      const t = (gap[0] + gap[1]) / 2;
      const a = (o.rotation[1] ?? 0) * DEG;
      const x = o.position[0] + t * Math.sin(a), z = o.position[2] + t * Math.cos(a);
      const n = out.length + 1;
      out.push({ id: n === 1 ? 'intersection' : `intersection_${n}`, label: `the intersection of ${o.label || o.id} and ${r.label || r.id}`,
        x, z, size: 2 * Math.max(roadLayout(o).half, roadLayout(r).half) });
    }
  }
  return out;
}
