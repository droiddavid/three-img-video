import * as THREE from 'three';
import type { SceneObject } from '../types/scene';

/**
 * Roads and street furniture, for any town, city or country road the user describes.
 *
 * A road runs along its local z. size = [total width incl. pavements, kerb height, length].
 * count = driving lanes (split half each way unless style says "one_way"); style may add "parking" (a parked-car
 * lane on each side) and "left_hand" (traffic keeps left). Whatever width is left over becomes raised pavements.
 */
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
  pavement: number;
  kerb: number;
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
  const kerb = Math.min(0.25, Math.max(0.1, o.size[1] || 0.15));
  const pavement = Math.max(1.5, (o.size[0] - 2 * half) / 2);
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
  return { lanes, oneWay, parking, leftHand, half, pavement, kerb, laneList };
}

function plain(color: string, rough = 0.95) {
  return new THREE.MeshStandardMaterial({ color: new THREE.Color(color), roughness: rough, metalness: 0 });
}

/** Asphalt with lane markings, kerbs and raised pavements on both sides. */
export function buildRoad(o: SceneObject, g: THREE.Group) {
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
  for (const side of [-1, 1]) {
    const pave = new THREE.Mesh(new THREE.BoxGeometry(L.pavement, ROAD_LIFT + L.kerb + SINK, len), paving);
    pave.position.set(side * (L.half + L.pavement / 2), (ROAD_LIFT + L.kerb - SINK) / 2, 0);
    pave.castShadow = pave.receiveShadow = true;
    pave.name = side < 0 ? 'pavement_left' : 'pavement_right';
    g.add(pave);
    const kerbStone = new THREE.Mesh(new THREE.BoxGeometry(0.18, ROAD_LIFT + L.kerb + 0.01 + SINK, len), plain('#8c8a84'));
    kerbStone.position.set(side * (L.half + 0.09), (ROAD_LIFT + L.kerb + 0.01 - SINK) / 2, 0);
    g.add(kerbStone);
  }

  const y = ROAD_LIFT + 0.004;
  const line = (x: number, w: number, m: THREE.Material, dash = 0, gap = 0, z0 = -len / 2, z1 = len / 2) => {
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
      for (let i = 0; i < n; i++) inst.setMatrixAt(i, mtx.makeTranslation(p.x, y, -len / 2 + 3 + i * 6));
      inst.count = n;
      g.add(inst);
    }
  }
}

/** Height of the road's surface above its origin at local x: the carriageway, or the kerb-high pavement. */
export function roadTop(o: SceneObject, lx: number) {
  const L = roadLayout(o);
  return ROAD_LIFT + (Math.abs(lx) < L.half ? 0 : L.kerb);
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
