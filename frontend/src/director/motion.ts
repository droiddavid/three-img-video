import * as THREE from 'three';
import type { Pose } from './mannequin';
import type { Action, ActionType, Script } from './types';
import type { Footprint, NavGrid } from './nav';

/** Turns a script into exact timed movements (deterministic: any time t can be evaluated, so playback,
 * scrubbing and frame-by-frame recording all agree). Everything is resolved against the current stage:
 * object footprints and the walk map, never anything specific to one kind of scene. */

const WALK = 1.25; // m/s
const RUN = 3.0;
const DRIVE = 9.0; // a car in town, about 32 km/h
const PACE = { slow: 0.6, normal: 1, fast: 1.5 } as const;
/** Vehicles: 'slow' is crawling traffic (about 8 km/h). Same numbers as backend services/script_repair.py. */
const VPACE = { slow: 0.25, normal: 1, fast: 1.6 } as const;
/** Size of a vehicle when the script gives none: an ordinary car. */
export const CAR: [number, number, number] = [1.85, 1.5, 4.5];
const DEFAULT_DUR: Partial<Record<ActionType, number>> = {
  turn_to: 0.9, look_at: 1.0, wait: 1.0, sit: 1.5, stand_up: 1.2, pick_up: 1.8, put_down: 1.6, give: 2.0,
  reach: 1.4, point: 1.6, wave: 2.2, talk: 2.5, nod: 1.2, shake_head: 1.2, handshake: 2.4, hug: 2.8, clap: 2.0, bow: 1.8,
};
const NEEDS_CLOSE: Partial<Record<ActionType, number>> = { pick_up: 0.75, put_down: 0.75, reach: 0.9, give: 0.8, handshake: 0.85, hug: 0.36 };
/** The script's durations are hints; nothing gets shorter than this share of its natural length. */
const MIN_SHARE = 0.75;
const SEAT_W = 0.62; // room one sitting person takes along a seat
/** Furniture words for "something to sit on" (any kind of scene); height decides when nothing is named so. */
const SEAT_WORDS = /\b(sofa|couch|chair|armchair|bench|stool|seat|settee|loveseat|ottoman|bed|pew|throne|sofa_\w+|chair_\w+)/i;

export interface StageInfo {
  /** Object labels by id (to tell seats from tables when the script doesn't say which). */
  labels?: Map<string, string>;
  camera?: { position: number[]; target: number[] } | null;
  /** Height of the highest surface at (x, z) below maxY, from the real scene geometry (null = nothing). */
  surfaceAt?: (x: number, z: number, maxY: number) => number | null;
}

export interface Seg {
  t0: number;
  t1: number;
  type: ActionType | 'idle' | 'respond';
  /** drive_to: share of the time spent speeding up / slowing down at each end */
  ramp?: number;
  from: [number, number];
  to: [number, number];
  path?: { pts: [number, number][]; cum: number[]; len: number };
  yaw0: number;
  yaw1: number;
  /** World point the hands / head go for (object top, other actor's chest...). */
  aim?: THREE.Vector3;
  aimActor?: string;
  sit0: number; // seat height while sitting at the start (or -1 standing)
  sit1: number;
  say?: string | null;
  respondTo?: ActionType;
  run?: boolean;
  /** Height of the feet above the floor at the start / end (standing on something). */
  y0: number;
  y1: number;
  /** For vaults / climbs: where the hands go (top of the obstacle). */
  grip?: THREE.Vector3;
}

export interface HoldEvent {
  t: number;
  object: string;
  holder: string | null;
  place?: THREE.Vector3; // where it was put down (bottom centre)
}

export interface Plan {
  duration: number;
  /** The cast members that are vehicles (no body, no pose). */
  vehicles: Set<string>;
  tracks: Map<string, Seg[]>;
  heights: Map<string, number>;
  holds: HoldEvent[];
  captions: { actor: string; t0: number; t1: number; text: string }[];
  warnings: string[];
}

interface State {
  pos: [number, number];
  yaw: number;
  t: number;
  sit: number; // -1 standing, else seat height
  holding: string | null;
  seat: { id: string; slot: number; front: [number, number] } | null;
  y: number; // standing on something this high (0 = the floor)
}

const yawTo = (from: [number, number], to: [number, number], fallback: number) => {
  const dx = to[0] - from[0], dz = to[1] - from[1];
  return Math.hypot(dx, dz) < 1e-3 ? fallback : Math.atan2(dx, dz);
};
const angDiff = (a: number, b: number) => {
  let d = b - a;
  while (d > Math.PI) d -= 2 * Math.PI;
  while (d < -Math.PI) d += 2 * Math.PI;
  return d;
};

function polyline(pts: [number, number][]) {
  const cum = [0];
  for (let i = 1; i < pts.length; i++) cum.push(cum[i - 1] + Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]));
  return { pts, cum, len: cum[cum.length - 1] };
}
export function along(p: { pts: [number, number][]; cum: number[]; len: number }, s: number): { x: number; z: number; yaw: number } {
  s = Math.max(0, Math.min(p.len, s));
  let i = 1;
  while (i < p.cum.length - 1 && p.cum[i] < s) i++;
  const a = p.pts[i - 1], b = p.pts[i];
  const seg = p.cum[i] - p.cum[i - 1] || 1;
  const k = (s - p.cum[i - 1]) / seg;
  return { x: a[0] + (b[0] - a[0]) * k, z: a[1] + (b[1] - a[1]) * k, yaw: Math.atan2(b[0] - a[0], b[1] - a[1]) };
}

export function compile(script: Script, nav: NavGrid, objectHeights: Map<string, { y: number; h: number }>, info: StageInfo = {}): Plan {
  const warnings: string[] = [];
  const tracks = new Map<string, Seg[]>();
  const heights = new Map<string, number>();
  const states = new Map<string, State>();
  const holds: HoldEvent[] = [];
  const captions: Plan['captions'] = [];
  const holder = new Map<string, string | null>(); // object -> actor

  const labels = info.labels ?? new Map<string, string>();
  const props = new Map((script.props ?? []).filter((p) => !nav.footprints.has(p.id)).map((p) => [p.id, p]));
  /** Where each prop is during compiling: on a support object / the floor, or in someone's hand. */
  const propAt = new Map<string, { x: number; z: number; y: number; on: string | null }>();
  const propFp = new Map<string, Footprint>();
  const fp = (id: string) => nav.footprints.get(id) ?? propFp.get(id);
  const surface = (x: number, z: number, maxY: number, fallback: number) => {
    const y = info.surfaceAt?.(x, z, maxY);
    return y == null || !Number.isFinite(y) ? fallback : y;
  };
  // camera frame on the floor: forward and right
  const cam = info.camera;
  let camF: [number, number] = [0, -1], camR: [number, number] = [1, 0], camP: [number, number] = [0, 5];
  if (cam?.position && cam?.target) {
    const fx = cam.target[0] - cam.position[0], fz = cam.target[2] - cam.position[2];
    const n = Math.hypot(fx, fz);
    if (n > 1e-6) {
      camF = [fx / n, fz / n];
      camR = [-camF[1], camF[0]];
      camP = [cam.position[0], cam.position[2]];
    }
  }
  const objTop = (id: string) => {
    const pa = propAt.get(id);
    if (pa) return pa.y + (props.get(id)?.size?.[1] ?? 0.2);
    const o = objectHeights.get(id);
    return o ? o.y + o.h : 0.8;
  };
  const objMid = (id: string) => {
    const pa = propAt.get(id);
    if (pa) return pa.y + (props.get(id)?.size?.[1] ?? 0.2) * 0.5;
    const o = objectHeights.get(id);
    return o ? o.y + o.h * 0.6 : 0.9;
  };

  // ---- seats: any object low enough to sit on; people sit on its open long side, facing out, side by side
  const taken = new Map<string, Set<number>>();
  const seatOf = (id: string, near: [number, number], h: number) => {
    const f = fp(id);
    if (!f) return null;
    const c = Math.cos(f.a), sn = Math.sin(f.a);
    const toWorld = (lx: number, lz: number): [number, number] => [f.cx + lx * c + lz * sn, f.cz - lx * sn + lz * c];
    const longX = f.hx >= f.hz;
    const half = longX ? f.hx : f.hz, depth = longX ? f.hz : f.hx;
    // the two candidate fronts; pick the one with room to stand in front (then: facing the camera, then: the person)
    const fronts = [1, -1].map((sgn) => {
      const n = longX ? toWorld(0, sgn) : toWorld(sgn, 0);
      const nv: [number, number] = [n[0] - f.cx, n[1] - f.cz];
      let room = 0;
      for (const u of [-0.6, 0, 0.6]) {
        const l = u * half;
        const p = longX ? toWorld(l, sgn * (depth + 0.45)) : toWorld(sgn * (depth + 0.45), l);
        if (nav.isFree(p[0], p[1])) room++;
      }
      const toCam = nv[0] * (camP[0] - f.cx) + nv[1] * (camP[1] - f.cz);
      const toMe = nv[0] * (near[0] - f.cx) + nv[1] * (near[1] - f.cz);
      return { sgn, nv, score: room * 10 + Math.sign(toCam) * 2 + Math.sign(toMe) };
    });
    const front = fronts[0].score >= fronts[1].score ? fronts[0] : fronts[1];
    const slots = Math.max(1, Math.floor((2 * half) / SEAT_W));
    const used = taken.get(id) ?? new Set<number>();
    let best = -1, bd = Infinity;
    for (let j = 0; j < slots; j++) {
      if (used.has(j)) continue;
      const l = (j - (slots - 1) / 2) * SEAT_W;
      const p = longX ? toWorld(l, 0) : toWorld(0, l);
      const d = Math.hypot(p[0] - near[0], p[1] - near[1]);
      if (d < bd) {
        bd = d;
        best = j;
      }
    }
    if (best < 0) best = 0; // full: squeeze onto the first place
    const l = (best - (slots - 1) / 2) * SEAT_W;
    const inset = Math.max(0, depth - Math.min(0.26, depth * 0.55)); // hips this far out from the centre line
    const sgn = front.sgn;
    const seatPt = longX ? toWorld(l, sgn * inset) : toWorld(sgn * inset, l);
    const frontPt = longX ? toWorld(l, sgn * (depth + 0.4)) : toWorld(sgn * (depth + 0.4), l);
    const top = objTop(id);
    let y = surface(seatPt[0], seatPt[1], Math.min(top + 0.02, 0.8 * h), Math.min(top, 0.46 * (h / 1.72)));
    if (y < 0.2 || y > 0.75 * (h / 1.72) * 0.9) y = Math.min(Math.max(0.3, Math.min(top, 0.46)), 0.6);
    return { id, slot: best, seat: seatPt, front: nav.nearestFree(frontPt[0], frontPt[1]), yaw: Math.atan2(front.nv[0], front.nv[1]), y };
  };
  const canSit = (id: string | null | undefined) => {
    if (!id || !fp(id) || props.has(id)) return false;
    const o = objectHeights.get(id);
    return !!o && o.y < 0.6 && o.y + o.h > 0.25;
  };
  const occupy = (st: State, seat: NonNullable<ReturnType<typeof seatOf>>) => {
    if (!taken.has(seat.id)) taken.set(seat.id, new Set());
    taken.get(seat.id)!.add(seat.slot);
    st.seat = { id: seat.id, slot: seat.slot, front: seat.front };
  };

  /** Where someone who "comes in from the left / right / back / front" starts: that side, as the camera sees it, a
   * short way from where they are going (or from the middle of the stage) — never the far rim of a ground that runs
   * to the horizon. */
  const ENTER_M = 12;
  const edgeSpot = (edge: string, i: number, near?: [number, number] | null): [number, number] => {
    let mx = 0, mz = 0, n = 0;
    for (let k = 0; k < nav.nz; k++) for (let j = 0; j < nav.nx; j++) if (nav.free[nav.idx(j, k)]) {
      const [x, z] = nav.centre(j, k);
      mx += x; mz += z; n++;
    }
    if (!n) return [0, 0];
    mx /= n; mz /= n;
    if (near) [mx, mz] = near;
    const dir: [number, number] = edge === 'left' ? [-camR[0], -camR[1]] : edge === 'right' ? camR
      : edge === 'back' ? camF : [-camF[0], -camF[1]];
    const across: [number, number] = edge === 'left' || edge === 'right' ? camF : camR;
    let best: [number, number] = [mx, mz], bs = -Infinity;
    for (let k = 0; k < nav.nz; k++) for (let j = 0; j < nav.nx; j++) if (nav.free[nav.idx(j, k)]) {
      const [x, z] = nav.centre(j, k);
      const dx = x - mx, dz = z - mz;
      if (dx * dx + dz * dz > ENTER_M * ENTER_M) continue;
      const off = dx * across[0] + dz * across[1] - (i % 2 ? 0.5 : -0.5) * Math.floor((i + 1) / 2) * 0.7;
      const sc = dx * dir[0] + dz * dir[1] - 0.35 * Math.abs(off);
      if (sc > bs) {
        bs = sc;
        best = [x, z];
      }
    }
    return best;
  };

  /** The first place an actor heads for (a scene object or a floor point), if the script gives one. */
  const firstGoal = (id: string): [number, number] | null => {
    for (const x of script.actions) {
      if (x.actor !== id) continue;
      if (x.target && fp(x.target)) return [fp(x.target)!.cx, fp(x.target)!.cz];
      if (x.at) return [x.at[0], x.at[1]];
    }
    return null;
  };

  // starting places
  const vehicles = new Set(script.actors.filter((a) => a.kind === 'vehicle').map((a) => a.id));
  script.actors.forEach((a, i) => {
    const h = a.kind === 'vehicle' ? (a.size ?? CAR)[1] : a.height ?? 1.72;
    heights.set(a.id, h);
    if (a.kind === 'vehicle') {
      // vehicles stand where the script puts them (roads aren't on the walk map), facing their way
      let vp: [number, number] = a.start ? [a.start[0], a.start[1]] : [i * 3, 0];
      let vyaw = Math.PI - ((a.facing ?? 0) * Math.PI) / 180;
      const was = a.replaces ? nav.footprints.get(a.replaces) : undefined;
      if (was) {
        // exactly where the scene's own vehicle stands, along its long side, the end nearest the script's facing
        vp = [was.cx, was.cz];
        const along = was.hx >= was.hz ? Math.atan2(Math.cos(was.a), -Math.sin(was.a)) : was.a;
        vyaw = Math.abs(angDiff(along, vyaw)) <= Math.PI / 2 ? along : along + Math.PI;
      } else if (a.enters_from) vp = edgeSpot(a.enters_from, i, firstGoal(a.id));
      else if (a.start_near && fp(a.start_near)) vp = [fp(a.start_near)!.cx, fp(a.start_near)!.cz];
      states.set(a.id, { pos: vp, yaw: vyaw, t: 0, sit: -1, holding: null, seat: null, y: 0 });
      tracks.set(a.id, []);
      return;
    }
    let p: [number, number] = a.start ? [a.start[0], a.start[1]] : [i * 0.8, 0];
    let yaw = Math.PI - ((a.facing ?? 0) * Math.PI) / 180; // facing in degrees, 0 = towards -z
    const st: State = { pos: p, yaw, t: 0, sit: -1, holding: null, seat: null, y: 0 };
    // seated at the start: on the named seat, else the nearest thing to sit on (seat-like names first)
    let seatId = a.start_pose === 'sitting' && canSit(a.start_near) ? a.start_near! : null;
    if (a.start_pose === 'sitting' && !seatId) {
      let bd = Infinity;
      for (const [id, f] of nav.footprints) {
        if (!canSit(id)) continue;
        const d = Math.hypot(f.cx - p[0], f.cz - p[1]) + (SEAT_WORDS.test(`${id} ${labels.get(id) ?? ''}`) ? 0 : 3);
        if (d < bd) {
          bd = d;
          seatId = id;
        }
      }
    }
    if (seatId) {
      const seat = seatOf(seatId, p, h)!;
      st.pos = seat.seat;
      st.yaw = seat.yaw;
      st.sit = seat.y;
      occupy(st, seat);
    } else {
      if (a.enters_from) {
        p = edgeSpot(a.enters_from, i, firstGoal(a.id));
        // face into the stage
        let mx = 0, mz = 0, n = 0;
        for (let k = 0; k < nav.nz; k += 2) for (let j = 0; j < nav.nx; j += 2) if (nav.free[nav.idx(j, k)]) {
          const c = nav.centre(j, k);
          mx += c[0]; mz += c[1]; n++;
        }
        const goal = firstGoal(a.id);
        if (goal) yaw = yawTo(p, goal, yaw); // towards where they are going
        else if (n) yaw = yawTo(p, [mx / n, mz / n], yaw);
      } else if (a.start_near && fp(a.start_near)) p = nav.approach(fp(a.start_near)!, p, 0.5);
      else if (a.start_near && states.has(a.start_near)) {
        const o = states.get(a.start_near)!.pos;
        p = [o[0] + 0.9, o[1]];
      }
      st.pos = nav.nearestFree(p[0], p[1]);
      st.yaw = yaw;
      if (a.start_pose === 'sitting') st.sit = 0.45 * (h / 1.72);
    }
    states.set(a.id, st);
    tracks.set(a.id, []);
  });

  // props: in a hand, on an object, or on the floor
  for (const pr of props.values()) {
    const size = pr.size ?? [0.3, 0.25, 0.12];
    const holderSt = pr.held_by ? states.get(pr.held_by) : undefined;
    if (holderSt && !holderSt.holding) {
      holderSt.holding = pr.id;
      holds.push({ t: 0, object: pr.id, holder: pr.held_by! });
      propAt.set(pr.id, { x: holderSt.pos[0], z: holderSt.pos[1], y: 0.8, on: null });
    } else {
      let x = 0, z = 0, y = 0, on: string | null = null;
      const f = pr.on ? nav.footprints.get(pr.on) : undefined;
      if (f) {
        // spread several props on one surface
        const n = [...propAt.values()].filter((q) => q.on === pr.on).length;
        x = f.cx + (n % 3 - 1) * Math.min(0.25, f.hx * 0.5);
        z = f.cz;
        on = pr.on!;
        y = surface(x, z, objTop(pr.on!) + 0.05, objTop(pr.on!));
      } else {
        const at = pr.at ?? [camP[0] + camF[0] * 3, camP[1] + camF[1] * 3];
        [x, z] = nav.nearestFree(at[0], at[1]);
      }
      propAt.set(pr.id, { x, z, y, on });
      holds.push({ t: 0, object: pr.id, holder: null, place: new THREE.Vector3(x, y, z) });
    }
    propFp.set(pr.id, { id: pr.id, cx: propAt.get(pr.id)!.x, cz: propAt.get(pr.id)!.z, hx: size[0] / 2, hz: size[2] / 2, a: 0, top: 0 });
  }
  /** What to walk up to for a target: the thing a prop rests on, else the target itself. */
  const reachTarget = (id: string) => propAt.get(id)?.on ?? id;

  const where = (target: string | null | undefined, at: [number, number] | null | undefined): [number, number] | null => {
    if (target && states.has(target)) return states.get(target)!.pos;
    if (target && propAt.has(target)) return [propAt.get(target)!.x, propAt.get(target)!.z];
    if (target && fp(target)) return [fp(target)!.cx, fp(target)!.cz];
    if (at) return [at[0], at[1]];
    return null;
  };
  const aimPoint = (target: string | null | undefined, at: [number, number] | null | undefined, type: ActionType): THREE.Vector3 | undefined => {
    if (target && states.has(target)) {
      const s = states.get(target)!;
      const h = heights.get(target) ?? 1.72;
      const y = type === 'hug' ? 0.72 * h : type === 'handshake' || type === 'give' ? 0.55 * h : 0.9 * h;
      return new THREE.Vector3(s.pos[0], s.sit >= 0 ? s.sit + 0.35 * h : y, s.pos[1]);
    }
    if (target && propAt.has(target)) {
      const pa = propAt.get(target)!;
      return new THREE.Vector3(pa.x, objMid(target), pa.z);
    }
    if (target && fp(target)) {
      const f = fp(target)!;
      const y = type === 'pick_up' || type === 'put_down' || type === 'reach' ? objTop(target) : objMid(target);
      return new THREE.Vector3(f.cx, y, f.cz);
    }
    if (at) return new THREE.Vector3(at[0], 0.9, at[1]);
    return undefined;
  };

  const push = (actor: string, seg: Seg) => {
    tracks.get(actor)!.push(seg);
    const s = states.get(actor)!;
    s.t = seg.t1;
    s.pos = seg.to;
    s.yaw = seg.yaw1;
    s.sit = seg.sit1;
    s.y = seg.y1;
  };
  const base = (s: State, t0: number, dur: number, type: Seg['type']): Seg => ({
    t0, t1: t0 + dur, type, from: s.pos, to: s.pos, yaw0: s.yaw, yaw1: s.yaw, sit0: s.sit, sit1: s.sit, y0: s.y, y1: s.y,
  });
  const standUp = (actor: string, s: State, dur = DEFAULT_DUR.stand_up!) => {
    if (s.sit < 0) return;
    const seg = base(s, s.t, dur, 'stand_up');
    seg.sit1 = -1;
    if (s.seat) {
      seg.to = s.seat.front;
      taken.get(s.seat.id)?.delete(s.seat.slot);
      s.seat = null;
    }
    push(actor, seg);
  };
  const walk = (actor: string, s: State, goal: [number, number], faceTo: [number, number] | null, run = false) => {
    standUp(actor, s);
    if (s.y > 0.05) jumpDown(actor, s, goal);
    const pts = nav.path(s.pos, goal);
    const p = polyline(pts);
    if (p.len < 0.05) {
      if (faceTo) turn(actor, s, faceTo);
      return;
    }
    const dur = p.len / ((run ? RUN : WALK) * pace) + 0.35;
    const seg = base(s, s.t, dur, run ? 'run_to' : 'walk_to');
    seg.path = p;
    seg.to = pts[pts.length - 1];
    seg.run = run;
    const endYaw = along(p, p.len).yaw;
    seg.yaw1 = faceTo ? yawTo(seg.to, faceTo, endYaw) : endYaw;
    push(actor, seg);
  };
  const turn = (actor: string, s: State, to: [number, number], dur?: number) => {
    const y1 = yawTo(s.pos, to, s.yaw);
    const d = Math.abs(angDiff(s.yaw, y1));
    if (d < 0.05 && dur == null) return;
    const seg = base(s, s.t, dur ?? 0.35 + (d / Math.PI) * 0.8, 'turn_to');
    seg.yaw1 = s.yaw + angDiff(s.yaw, y1);
    push(actor, seg);
  };
  /** Top of an obstacle at a floor point, from the real geometry when there is some. */
  const topAt = (id: string, x: number, z: number) => surface(x, z, objTop(id) + 0.05, objTop(id));
  /** Point inside a footprint, `inset` metres in from the edge nearest `from`. */
  const onTop = (f: Footprint, from: [number, number], inset: number): [number, number] => {
    const c = Math.cos(f.a), sn = Math.sin(f.a);
    const dx = from[0] - f.cx, dz = from[1] - f.cz;
    const lx = dx * c - dz * sn, lz = dx * sn + dz * c;
    const ix = Math.max(0, f.hx - inset), iz = Math.max(0, f.hz - inset);
    const qx = Math.max(-ix, Math.min(ix, lx)), qz = Math.max(-iz, Math.min(iz, lz));
    return [f.cx + qx * c + qz * sn, f.cz - qx * sn + qz * c];
  };
  const jumpDown = (actor: string, s: State, toward: [number, number] | null) => {
    if (s.y <= 0.05) return;
    // the nearest open floor in the direction asked (or ahead)
    const dir = toward ? [toward[0] - s.pos[0], toward[1] - s.pos[1]] : [Math.sin(s.yaw), Math.cos(s.yaw)];
    const n = Math.hypot(dir[0], dir[1]) || 1;
    let land: [number, number] | null = null;
    for (let d = 0.4; d <= 2.0 && !land; d += 0.1) {
      const x = s.pos[0] + (dir[0] / n) * d, z = s.pos[1] + (dir[1] / n) * d;
      if (nav.isFree(x, z)) land = [x, z];
    }
    land = land ?? nav.nearestFree(s.pos[0], s.pos[1]);
    const seg = base(s, s.t, 0.75 + Math.min(0.5, s.y * 0.3), 'jump_down');
    seg.to = land;
    seg.yaw1 = yawTo(s.pos, land, s.yaw);
    seg.y1 = 0;
    push(actor, seg);
  };
  const climbOnto = (actor: string, s: State, id: string) => {
    const f = nav.footprints.get(id);
    if (!f) return;
    standUp(actor, s);
    jumpDown(actor, s, [f.cx, f.cz]);
    const start = nav.approach(f, s.pos, 0.3);
    walk(actor, s, start, [f.cx, f.cz]);
    const dest = onTop(f, s.pos, Math.min(0.35, Math.min(f.hx, f.hz) * 0.6));
    const top = topAt(id, dest[0], dest[1]);
    const h = heights.get(actor) ?? 1.72;
    if (top > 0.9 * h) warnings.push(`${actor}: '${id}' is ${top.toFixed(1)} m high; a climb that high looks forced`);
    const seg = base(s, s.t, 1.0 + top * 0.9, 'climb_onto');
    seg.to = dest;
    seg.yaw1 = yawTo(s.pos, dest, s.yaw);
    seg.y1 = top;
    const edge = onTop(f, s.pos, 0.05);
    seg.grip = new THREE.Vector3(edge[0], top, edge[1]);
    push(actor, seg);
  };
  const vaultOver = (actor: string, s: State, id: string, run: boolean) => {
    const f = nav.footprints.get(id);
    if (!f) return;
    standUp(actor, s);
    jumpDown(actor, s, [f.cx, f.cz]);
    const near = nav.approach(f, s.pos, 0.35);
    walk(actor, s, near, [f.cx, f.cz], run);
    // straight across the obstacle to its far side
    const dx = f.cx - s.pos[0], dz = f.cz - s.pos[1];
    const n = Math.hypot(dx, dz) || 1;
    let far: [number, number] | null = null;
    for (let d = n; d <= n + Math.max(f.hx, f.hz) * 2 + 1.2 && !far; d += 0.1) {
      const x = s.pos[0] + (dx / n) * d, z = s.pos[1] + (dz / n) * d;
      if (d > n && nav.isFree(x, z)) far = [x, z];
    }
    if (!far) {
      warnings.push(`${actor}: no room to land behind '${id}'; climbing onto it instead`);
      climbOnto(actor, s, id);
      return;
    }
    const top = topAt(id, f.cx, f.cz);
    const span = Math.hypot(far[0] - s.pos[0], far[1] - s.pos[1]);
    const seg = base(s, s.t, 0.55 + span * 0.28 + top * 0.3, 'vault_over');
    seg.to = far;
    seg.yaw1 = yawTo(s.pos, far, s.yaw);
    seg.yaw0 = seg.yaw1;
    const g = onTop(f, s.pos, 0.08);
    seg.grip = new THREE.Vector3(g[0], top, g[1]);
    push(actor, seg);
  };

  const goNear = (actor: string, s: State, target: string | null | undefined, at: [number, number] | null | undefined, dist: number) => {
    const p = where(target, at);
    if (!p) return;
    const far = Math.hypot(p[0] - s.pos[0], p[1] - s.pos[1]);
    const f = target ? fp(reachTarget(target)) : undefined;
    const reach = f ? Math.max(0, far - Math.max(f.hx, f.hz)) : far;
    if (reach <= dist && !(target && states.has(target) && far > dist + 0.15)) {
      if (s.sit < 0) turn(actor, s, p);
      return;
    }
    let goal: [number, number];
    if (target && states.has(target)) {
      const d = Math.hypot(s.pos[0] - p[0], s.pos[1] - p[1]) || 1;
      goal = nav.nearestFree(p[0] + ((s.pos[0] - p[0]) / d) * dist, p[1] + ((s.pos[1] - p[1]) / d) * dist);
    } else if (f) goal = nav.approach(f, s.pos, Math.min(dist, 0.4));
    else goal = nav.nearestFree(p[0], p[1]);
    walk(actor, s, goal, p);
  };

  /** A vehicle drives straight to the goal, speeding up and slowing down at the ends. */
  const drive = (actor: string, s: State, goal: [number, number]) => {
    const len = Math.hypot(goal[0] - s.pos[0], goal[1] - s.pos[1]);
    if (len < 0.1) return;
    const v = DRIVE * pace;
    const ramp = Math.min(2.0, v / 3); // seconds to reach speed (about 3 m/s²)
    const dur = len / v + ramp;
    const seg = base(s, s.t, dur, 'drive_to');
    seg.path = polyline([s.pos, goal]);
    seg.to = goal;
    seg.yaw1 = yawTo(s.pos, goal, s.yaw);
    seg.ramp = ramp / dur;
    push(actor, seg);
  };

  let pace = 1;
  for (const a of script.actions) {
    const s = states.get(a.actor);
    if (!s) continue;
    pace = (vehicles.has(a.actor) ? VPACE : PACE)[a.speed ?? 'normal'] ?? 1;
    if (vehicles.has(a.actor)) {
      if (a.start != null && a.start > s.t) push(a.actor, base(s, s.t, a.start - s.t, 'idle'));
      const p = where(a.target ?? null, a.at ?? null);
      if (['walk_to', 'run_to', 'drive_to'].includes(a.type)) {
        if (!p) warnings.push(`${a.actor}: drive needs a target`);
        else {
          if (a.type === 'run_to' && !a.speed) pace = PACE.fast;
          // stop beside a person or an object, not inside it
          const f = a.target && !states.has(a.target) ? fp(a.target) : undefined;
          const stopShort = a.target ? (f ? Math.max(f.hx, f.hz) + 1.5 : 3.0) : 0;
          const d = Math.hypot(p[0] - s.pos[0], p[1] - s.pos[1]) || 1;
          const k = Math.max(0, d - stopShort) / d;
          drive(a.actor, s, [s.pos[0] + (p[0] - s.pos[0]) * k, s.pos[1] + (p[1] - s.pos[1]) * k]);
        }
      } else if (a.type === 'turn_to' && p) turn(a.actor, s, p, a.duration ?? 1.5);
      else push(a.actor, base(s, s.t, Math.max(0.5, a.duration ?? 1.5), 'idle'));
      continue;
    }
    if (a.start != null && a.start > s.t) {
      push(a.actor, base(s, s.t, a.start - s.t, 'idle'));
    }
    const target = a.target ?? null;
    const at = a.at ?? null;
    if (target && !states.has(target) && !fp(target)) warnings.push(`${a.actor}: '${target}' not on stage`);
    switch (a.type) {
      case 'drive_to':
      case 'walk_to':
      case 'run_to': {
        const p = where(target, at);
        if (!p) {
          warnings.push(`${a.actor}: ${a.type} needs a target`);
          break;
        }
        if (target && fp(target) && !states.has(target)) walk(a.actor, s, nav.approach(fp(reachTarget(target))!, s.pos), p, a.type === 'run_to');
        else if (target && states.has(target)) goNear(a.actor, s, target, null, 0.85);
        else walk(a.actor, s, nav.nearestFree(p[0], p[1]), null, a.type === 'run_to');
        break;
      }
      case 'climb_onto': {
        if (target && nav.footprints.has(target)) climbOnto(a.actor, s, target);
        else warnings.push(`${a.actor}: climb onto needs an object`);
        break;
      }
      case 'vault_over': {
        if (target && nav.footprints.has(target)) vaultOver(a.actor, s, target, true);
        else warnings.push(`${a.actor}: vault over needs an object`);
        break;
      }
      case 'jump_down': {
        if (s.y > 0.05) jumpDown(a.actor, s, where(target, at));
        break;
      }
      case 'jump': {
        standUp(a.actor, s);
        const seg = base(s, s.t, Math.max(0.7, a.duration ?? 0.9), 'jump');
        const p = where(target, at);
        if (p && s.y <= 0.05) {
          // a jump forward (across a gap or to a spot), at most ~1.5 m
          const dx = p[0] - s.pos[0], dz = p[1] - s.pos[1];
          const d = Math.min(1.5, Math.hypot(dx, dz));
          const n = Math.hypot(dx, dz) || 1;
          seg.to = nav.nearestFree(s.pos[0] + (dx / n) * d, s.pos[1] + (dz / n) * d);
          seg.yaw0 = seg.yaw1 = yawTo(s.pos, p, s.yaw);
        }
        push(a.actor, seg);
        break;
      }
      case 'crouch': {
        standUp(a.actor, s);
        push(a.actor, base(s, s.t, Math.max(0.8, a.duration ?? 2.0), 'crouch'));
        break;
      }
      case 'turn_to': {
        const p = where(target, at);
        if (p) turn(a.actor, s, p, a.duration ?? undefined);
        break;
      }
      case 'sit': {
        const h = heights.get(a.actor) ?? 1.72;
        const dur = Math.max(DEFAULT_DUR.sit! * MIN_SHARE, a.duration ?? DEFAULT_DUR.sit!);
        if (s.sit >= 0) break;
        if (canSit(target)) {
          const seat = seatOf(target!, s.pos, h)!;
          if (Math.hypot(s.pos[0] - seat.front[0], s.pos[1] - seat.front[1]) > 0.15) walk(a.actor, s, seat.front, seat.seat);
          const seg = base(s, s.t, dur, 'sit');
          seg.to = seat.seat;
          seg.yaw1 = s.yaw + angDiff(s.yaw, seat.yaw);
          seg.sit1 = seat.y;
          occupy(s, seat);
          push(a.actor, seg);
        } else {
          if (target) warnings.push(`${a.actor}: '${target}' is not something to sit on; sitting on the spot`);
          const seg = base(s, s.t, dur, 'sit');
          seg.sit1 = 0.45 * (h / 1.72);
          push(a.actor, seg);
        }
        break;
      }
      case 'stand_up': {
        standUp(a.actor, s, Math.max(DEFAULT_DUR.stand_up! * MIN_SHARE, a.duration ?? DEFAULT_DUR.stand_up!));
        break;
      }
      default: {
        const need = NEEDS_CLOSE[a.type];
        if (a.type === 'pick_up' && target && s.holding === target) break; // already in hand
        if (need && (target || at)) goNear(a.actor, s, target, at, need);
        else if ((target || at) && s.sit < 0 && !['look_at', 'talk', 'nod', 'shake_head', 'wait', 'clap', 'bow'].includes(a.type)) {
          const p = where(target, at);
          if (p) turn(a.actor, s, p);
        }
        const natural = a.type === 'talk' && a.say ? Math.max(1.5, a.say.split(/\s+/).length * 0.38) : DEFAULT_DUR[a.type] ?? 1.5;
        const dur = Math.max(natural * MIN_SHARE, a.duration ?? natural);
        const seg = base(s, s.t, dur, a.type);
        seg.aim = aimPoint(target, at, a.type);
        seg.aimActor = target && states.has(target) ? target : undefined;
        seg.say = a.say;
        if (a.type === 'talk' && a.say) captions.push({ actor: a.actor, t0: seg.t0, t1: seg.t1, text: a.say });
        // holding
        if (a.type === 'pick_up' && target && fp(target) && !states.has(target)) {
          if (s.holding) warnings.push(`${a.actor} already holds ${s.holding}`);
          holds.push({ t: seg.t0 + dur * 0.55, object: target, holder: a.actor });
          holder.set(target, a.actor);
          s.holding = target;
          propAt.delete(target);
        } else if (a.type === 'put_down' && s.holding) {
          const obj = s.holding;
          // on the target: the point of its top nearest the person, a little in from the edge; else the floor ahead
          const f = target && !states.has(target) ? nav.footprints.get(target) : undefined;
          let px = s.pos[0] + Math.sin(s.yaw) * 0.45, pz = s.pos[1] + Math.cos(s.yaw) * 0.45, py = 0;
          if (f) {
            const c = Math.cos(f.a), sn = Math.sin(f.a);
            const dx = s.pos[0] - f.cx, dz = s.pos[1] - f.cz;
            const lx = dx * c - dz * sn, lz = dx * sn + dz * c; // world -> local
            const size = props.get(obj)?.size ?? [0.2, 0.2, 0.2];
            const ix = Math.max(0, f.hx - Math.max(0.12, size[0] / 2 + 0.05)), iz = Math.max(0, f.hz - Math.max(0.12, size[2] / 2 + 0.05));
            const qx = Math.max(-ix, Math.min(ix, lx)), qz = Math.max(-iz, Math.min(iz, lz));
            px = f.cx + qx * c + qz * sn;
            pz = f.cz - qx * sn + qz * c;
            py = surface(px, pz, objTop(target!) + 0.05, objTop(target!));
          }
          seg.aim = new THREE.Vector3(px, py + 0.08, pz);
          holds.push({ t: seg.t0 + dur * 0.55, object: obj, holder: null, place: new THREE.Vector3(px, py, pz) });
          holder.set(obj, null);
          s.holding = null;
          if (props.has(obj)) propAt.set(obj, { x: px, z: pz, y: py, on: f ? target! : null });
        } else if (a.type === 'give' && s.holding && target && states.has(target)) {
          const obj = s.holding;
          holds.push({ t: seg.t0 + dur * 0.6, object: obj, holder: target });
          holder.set(obj, target);
          s.holding = null;
          states.get(target)!.holding = obj;
        }
        push(a.actor, seg);
        // the other person takes part in handshakes, hugs and hand-overs
        if (seg.aimActor && ['handshake', 'hug', 'give'].includes(a.type)) {
          const o = states.get(seg.aimActor)!;
          const r: Seg = {
            t0: seg.t0, t1: seg.t1, type: 'respond', respondTo: a.type, from: o.pos, to: o.pos,
            yaw0: o.yaw, yaw1: yawTo(o.pos, s.pos, o.yaw), sit0: o.sit, sit1: o.sit, y0: o.y, y1: o.y, aimActor: a.actor,
            aim: new THREE.Vector3(s.pos[0], (a.type === 'hug' ? 0.7 : 0.55) * (heights.get(a.actor) ?? 1.72), s.pos[1]),
          };
          if (o.t <= seg.t1 - 0.3) {
            if (o.t < seg.t0) push(seg.aimActor, base(o, o.t, seg.t0 - o.t, 'idle'));
            push(seg.aimActor, { ...r, t0: Math.max(o.t, seg.t0), yaw0: o.yaw });
          }
        }
      }
    }
  }
  let duration = 0;
  for (const segs of tracks.values()) duration = Math.max(duration, segs.length ? segs[segs.length - 1].t1 : 0);
  // everyone is on stage from the first frame, also actors with nothing to do
  for (const [id, segs] of tracks) {
    const st = states.get(id)!;
    if (!segs.length) segs.push(base(st, 0, Math.max(1, duration), 'idle'));
    else if (segs[0].t0 > 0) segs.unshift({ ...segs[0], t0: 0, t1: segs[0].t0, type: 'idle', to: segs[0].from, yaw1: segs[0].yaw0, sit1: segs[0].sit0, path: undefined });
  }
  holds.sort((x, y) => x.t - y.t);
  return { duration: Math.max(1, duration + 0.5), vehicles, tracks, heights, holds, captions, warnings };
}

// ------------------------------------------------------------------------------------------- evaluation

const smooth = (x: number) => (x <= 0 ? 0 : x >= 1 ? 1 : x * x * (3 - 2 * x));
/** 0 -> 1 -> 0 over a segment, with ramps of `ramp` seconds. */
const env = (t: number, t0: number, t1: number, ramp = 0.35) => {
  const r = Math.min(ramp, (t1 - t0) / 2);
  return Math.min(smooth((t - t0) / r), smooth((t1 - t) / r));
};

export interface ActorFrame {
  x: number;
  /** feet height (standing on something) */
  y: number;
  z: number;
  yaw: number;
  pose: Pose;
  /** world points the hands go for (null = by the side) and the head looks at */
  handR: THREE.Vector3 | null;
  handL: THREE.Vector3 | null;
  handW: number; // 0..1 how far the hands are on their way
  look: THREE.Vector3 | null;
  /** Feet planted on the floor (not sitting or getting up / down). */
  grounded: boolean;
}

function walkPose(phase: number, amt: number, run: boolean): Pose {
  const sw = Math.sin(phase) * (run ? 0.75 : 0.45) * amt;
  const kneeL = Math.max(0, Math.sin(phase + Math.PI * 0.5)) * (run ? 1.2 : 0.6) * amt;
  const kneeR = Math.max(0, Math.sin(phase + Math.PI * 1.5)) * (run ? 1.2 : 0.6) * amt;
  return {
    hipL: [-sw, 0, 0], hipR: [sw, 0, 0], kneeL: [kneeL + 0.05, 0, 0], kneeR: [kneeR + 0.05, 0, 0],
    ankleL: [-0.15 * kneeL, 0, 0], ankleR: [-0.15 * kneeR, 0, 0],
    shoulderL: [sw * 0.8, 0, 0.06], shoulderR: [-sw * 0.8, 0, -0.06],
    elbowL: [-(run ? 1.3 : 0.25) * amt - 0.1, 0, 0], elbowR: [-(run ? 1.3 : 0.25) * amt - 0.1, 0, 0],
    drop: Math.abs(Math.cos(phase)) * 0.02 * amt, lean: (run ? 0.2 : 0.04) * amt,
    chest: [0, -sw * 0.15, 0],
  };
}

function sitPose(k: number, seat: number, height: number): Pose {
  const hip = 0.53 * height;
  return {
    hipL: [-1.45 * k, 0, 0.05 * k], hipR: [-1.45 * k, 0, -0.05 * k],
    kneeL: [1.5 * k, 0, 0], kneeR: [1.5 * k, 0, 0],
    drop: (hip - (seat + 0.04 * height)) * k, lean: 0.05 * k,
    shoulderL: [-0.25 * k, 0, 0.05], shoulderR: [-0.25 * k, 0, -0.05], elbowL: [-0.6 * k, 0, 0], elbowR: [-0.6 * k, 0, 0],
  };
}

const ZERO_POSE: Pose = { shoulderL: [0, 0, 0.06], shoulderR: [0, 0, -0.06], elbowL: [-0.12, 0, 0], elbowR: [-0.12, 0, 0] };

/** A fresh standing pose (never share one: poses are edited in place). */
const zero = (): Pose => JSON.parse(JSON.stringify(ZERO_POSE));

function mix(a: Pose, b: Pose, w: number): Pose {
  const out: Pose = {};
  const keys = new Set([...Object.keys(a), ...Object.keys(b)]);
  for (const k of keys) {
    if (k === 'drop' || k === 'lean') {
      (out as Record<string, number>)[k] = ((a as Record<string, number>)[k] ?? 0) * (1 - w) + ((b as Record<string, number>)[k] ?? 0) * w;
    } else {
      const x = (a as Record<string, number[]>)[k] ?? [0, 0, 0];
      const y = (b as Record<string, number[]>)[k] ?? [0, 0, 0];
      (out as Record<string, number[]>)[k] = [0, 1, 2].map((i) => x[i] * (1 - w) + y[i] * w);
    }
  }
  return out;
}

/** How far to bend (hips/back) and crouch (knees) to get a hand down to height y. */
function bendFor(y: number, h: number, seated: boolean): { lean: number; squat: number } {
  const k = h / 1.72;
  const shoulder = (seated ? 1.05 : 1.41) * k, arm = 0.64 * k;
  const need = Math.max(0, shoulder - y - 0.6 * arm);
  const lean = Math.min(seated ? 0.6 : 1.0, need * 1.5);
  const squat = seated ? 0 : Math.max(0, Math.min(0.33 * h, need - 0.45 * k));
  return { lean: squat > 0.1 * k ? Math.min(lean, 0.75) : lean, squat };
}

/** Hands for a hug: around the other person's back, one a little higher than the other. */
function hugHands(x: number, z: number, yaw: number, other: THREE.Vector3): [THREE.Vector3, THREE.Vector3] {
  let dx = other.x - x, dz = other.z - z;
  const n = Math.hypot(dx, dz) || 1;
  dx /= n;
  dz /= n;
  const rx = -Math.cos(yaw), rz = Math.sin(yaw); // this person's right, in the world
  const r = new THREE.Vector3(other.x + rx * 0.15 + dx * 0.1, other.y - 0.03, other.z + rz * 0.15 + dz * 0.1);
  const l = new THREE.Vector3(other.x - rx * 0.15 + dx * 0.1, other.y + 0.05, other.z - rz * 0.15 + dz * 0.1);
  return [r, l];
}

export function evaluate(plan: Plan, actor: string, t: number): ActorFrame {
  const segs = plan.tracks.get(actor) ?? [];
  const h = plan.heights.get(actor) ?? 1.72;
  let seg = segs.find((s) => t >= s.t0 && t < s.t1) ?? null;
  if (!seg) seg = t < (segs[0]?.t0 ?? 0) ? null : segs[segs.length - 1] ?? null;
  if (!seg) return { x: 0, y: 0, z: 0, yaw: 0, pose: zero(), handR: null, handL: null, handW: 0, look: null, grounded: true };
  const k = Math.max(0, Math.min(1, (t - seg.t0) / Math.max(1e-6, seg.t1 - seg.t0)));
  const after = t >= seg.t1;
  let x = seg.to[0], z = seg.to[1], yaw = seg.yaw1;
  let y = after ? seg.y1 : seg.y0;
  let pose: Pose = zero();
  let handR: THREE.Vector3 | null = null, handL: THREE.Vector3 | null = null, handW = 0;
  let look: THREE.Vector3 | null = null;
  const sitting = (s: number) => (s >= 0 ? sitPose(1, s, h) : zero());

  if (plan.vehicles.has(actor)) {
    // a vehicle: only where it is and which way it points
    if (!after && seg.type === 'drive_to' && seg.path) {
      const r = Math.max(0.01, Math.min(0.45, seg.ramp ?? 0.2));
      // trapezoid speed: s(k) for accelerate over r, cruise, decelerate over r
      const vmax = 1 / (1 - r);
      const sk = k < r ? (vmax * k * k) / (2 * r) : k > 1 - r ? 1 - (vmax * (1 - k) * (1 - k)) / (2 * r) : vmax * (k - r / 2);
      const p = along(seg.path, sk * seg.path.len);
      x = p.x;
      z = p.z;
      yaw = seg.yaw0 + angDiff(seg.yaw0, p.yaw) * smooth(Math.min(1, k / Math.max(0.05, r)));
    } else if (!after && seg.type === 'turn_to') {
      yaw = seg.yaw0 + angDiff(seg.yaw0, seg.yaw1) * smooth(k);
      x = seg.from[0];
      z = seg.from[1];
    } else if (!after) {
      x = seg.from[0];
      z = seg.from[1];
      yaw = seg.yaw0;
    }
    return { x, y: 0, z, yaw, pose: zero(), handR: null, handL: null, handW: 0, look: null, grounded: true };
  }
  if (!after && (seg.type === 'walk_to' || seg.type === 'run_to' || seg.type === 'drive_to') && seg.path) {
    const walkTime = seg.t1 - seg.t0 - 0.35;
    const tt = t - seg.t0;
    const s = Math.min(seg.path.len, (tt / walkTime) * seg.path.len);
    const p = along(seg.path, s);
    x = p.x;
    z = p.z;
    const blendIn = smooth(tt / 0.3);
    const settle = tt > walkTime ? smooth((tt - walkTime) / 0.35) : 0;
    yaw = tt > walkTime ? p.yaw + angDiff(p.yaw, seg.yaw1) * settle : seg.yaw0 + angDiff(seg.yaw0, p.yaw) * blendIn;
    const amt = Math.min(blendIn, 1 - settle);
    pose = walkPose((s / (0.36 * h)) * Math.PI, amt, !!seg.run);
  } else if (!after && (seg.type === 'vault_over' || seg.type === 'climb_onto' || seg.type === 'jump_down' || seg.type === 'jump')) {
    const L = 0.245 * h;
    const tuck = (a: number): Pose => ({
      hipL: [-a, 0, 0.05], hipR: [-a, 0, -0.05], kneeL: [2 * a, 0, 0], kneeR: [2 * a, 0, 0], ankleL: [-a * 0.6, 0, 0], ankleR: [-a * 0.6, 0, 0],
      shoulderL: [-0.4, 0, 0.15], shoulderR: [-0.4, 0, -0.15], elbowL: [-0.5, 0, 0], elbowR: [-0.5, 0, 0],
    });
    if (seg.type === 'jump_down' || seg.type === 'jump') {
      // crouch, take off, fly in an arc, land in a crouch
      const kk = smooth(Math.max(0, Math.min(1, (k - 0.2) / 0.6)));
      x = seg.from[0] + (seg.to[0] - seg.from[0]) * kk;
      z = seg.from[1] + (seg.to[1] - seg.from[1]) * kk;
      yaw = seg.yaw0 + angDiff(seg.yaw0, seg.yaw1) * Math.min(1, k * 3);
      const fly = Math.max(0, Math.min(1, (k - 0.2) / 0.6));
      const hop = seg.type === 'jump' ? 0.35 : 0.12;
      y = seg.y0 + (seg.y1 - seg.y0) * fly + Math.sin(Math.PI * fly) * hop;
      const crouch = k < 0.2 ? Math.sin((k / 0.2) * Math.PI * 0.5) : k > 0.8 ? Math.sin(((1 - k) / 0.2) * Math.PI * 0.5) : 0.2;
      pose = mix(zero(), tuck(0.75), crouch);
      pose.shoulderL = [-1.0 * fly * (1 - fly) * 4, 0, 0.3];
      pose.shoulderR = [-1.0 * fly * (1 - fly) * 4, 0, -0.3];
      pose.lean = 0.25 * crouch;
    } else if (seg.type === 'vault_over') {
      // hands on the top, body swings over with the legs tucked, lands on the far side
      const kk = smooth(k);
      x = seg.from[0] + (seg.to[0] - seg.from[0]) * kk;
      z = seg.from[1] + (seg.to[1] - seg.from[1]) * kk;
      const top = seg.grip?.y ?? 0.8;
      const arc = Math.sin(Math.PI * kk);
      y = Math.max(0, top - 0.45 * h + 0.15) * arc;
      pose = mix(zero(), tuck(Math.min(1.25, 0.4 + top / L * 0.45)), arc);
      pose.lean = 0.35 * arc;
      if (seg.grip && k < 0.6) {
        handR = seg.grip.clone().add(new THREE.Vector3(Math.cos(yaw) * -0.15, 0.03, Math.sin(yaw) * 0.15));
        handL = seg.grip.clone().add(new THREE.Vector3(Math.cos(yaw) * 0.15, 0.03, -Math.sin(yaw) * 0.15));
        handW = env(k, 0, 0.6, 0.15);
      }
    } else {
      // climb: hands on the edge, pull up (body rises, knees tuck), step forward onto the top, stand up
      const top = seg.y1;
      const rise = smooth(Math.max(0, Math.min(1, (k - 0.15) / 0.55)));
      const step = smooth(Math.max(0, Math.min(1, (k - 0.55) / 0.4)));
      x = seg.from[0] + (seg.to[0] - seg.from[0]) * step;
      z = seg.from[1] + (seg.to[1] - seg.from[1]) * step;
      y = top * rise;
      const kneel = Math.sin(Math.PI * Math.min(1, k / 0.85));
      pose = mix(zero(), tuck(Math.min(1.2, 0.3 + top * 0.9)), kneel);
      pose.lean = 0.5 * kneel;
      if (seg.grip && k < 0.75) {
        handR = seg.grip.clone().add(new THREE.Vector3(Math.cos(yaw) * -0.18, 0.02, Math.sin(yaw) * 0.18));
        handL = seg.grip.clone().add(new THREE.Vector3(Math.cos(yaw) * 0.18, 0.02, -Math.sin(yaw) * 0.18));
        handW = env(k, 0, 0.75, 0.2);
      }
    }
  } else if (!after && seg.type === 'turn_to') {
    yaw = seg.yaw0 + angDiff(seg.yaw0, seg.yaw1) * smooth(k);
    pose = mix(sitting(seg.sit0), walkPose(k * Math.PI * 2, 0.35 * Math.sin(Math.PI * k), false), seg.sit0 >= 0 ? 0 : 1);
  } else if (!after && seg.type === 'sit') {
    const kk = smooth(k);
    x = seg.from[0] + (seg.to[0] - seg.from[0]) * smooth(Math.min(1, k * 1.6));
    z = seg.from[1] + (seg.to[1] - seg.from[1]) * smooth(Math.min(1, k * 1.6));
    yaw = seg.yaw0 + angDiff(seg.yaw0, seg.yaw1) * smooth(Math.min(1, k * 1.6));
    pose = sitPose(smooth(Math.max(0, (k - 0.35) / 0.65)), seg.sit1, h);
    void kk;
  } else if (!after && seg.type === 'stand_up') {
    const m = smooth(Math.max(0, (k - 0.3) / 0.7));
    x = seg.from[0] + (seg.to[0] - seg.from[0]) * m;
    z = seg.from[1] + (seg.to[1] - seg.from[1]) * m;
    pose = sitPose(1 - smooth(k), seg.sit0, h);
    pose.lean = (pose.lean ?? 0) + Math.sin(Math.PI * k) * 0.35;
  } else {
    pose = sitting(after ? seg.sit1 : seg.sit0);
    const e = after ? 0 : env(t, seg.t0, seg.t1);
    const tt = t - seg.t0;
    const aim = seg.aim ?? null;
    switch (seg.type) {
      case 'pick_up':
      case 'put_down':
      case 'reach': {
        handR = aim;
        handW = e;
        if (aim) {
          const b = bendFor(aim.y, h, seg.sit0 >= 0);
          pose.lean = (pose.lean ?? 0) + b.lean * e;
          if (b.squat > 0) {
            const L = 0.245 * h;
            const a = Math.acos(Math.max(0.2, (2 * L - b.squat * e) / (2 * L)));
            pose.hipL = [-a, 0, 0.04];
            pose.hipR = [-a, 0, -0.04];
            pose.kneeL = [2 * a, 0, 0];
            pose.kneeR = [2 * a, 0, 0];
            pose.ankleL = [-a, 0, 0];
            pose.ankleR = [-a, 0, 0];
          }
        }
        look = aim;
        break;
      }
      case 'give':
      case 'handshake': {
        handR = aim;
        handW = e;
        look = aim ? aim.clone().setY(0.92 * h) : null;
        if (seg.type === 'handshake') pose.elbowR = [-0.4, 0, Math.sin(tt * 9) * 0.15 * e];
        break;
      }
      case 'hug': {
        if (aim) [handR, handL] = hugHands(x, z, yaw, aim);
        handW = e;
        pose.lean = (pose.lean ?? 0) + 0.1 * e;
        look = aim ? aim.clone().setY(0.92 * h) : null;
        break;
      }
      case 'respond': {
        yaw = seg.yaw0 + angDiff(seg.yaw0, seg.yaw1) * smooth(Math.min(1, (t - seg.t0) / 0.5));
        if (seg.respondTo === 'hug' && aim) {
          [handR, handL] = hugHands(x, z, yaw, aim);
          pose.lean = (pose.lean ?? 0) + 0.1 * e;
        } else handR = aim;
        handW = e;
        look = aim ? aim.clone().setY(0.92 * h) : null;
        break;
      }
      case 'point': {
        handR = aim ? aim.clone() : null;
        handW = e;
        pose.elbowR = [0, 0, 0];
        look = aim;
        break;
      }
      case 'wave': {
        pose.shoulderR = [-0.3 * e, 0, -2.6 * e];
        pose.elbowR = [0, 0, -(0.5 + 0.45 * Math.sin(tt * 10)) * e];
        look = aim;
        break;
      }
      case 'talk': {
        const g = Math.sin(tt * 3.1) * 0.5 + 0.5, g2 = Math.sin(tt * 2.3 + 1) * 0.5 + 0.5;
        pose.shoulderR = [-0.35 * e * g, 0, -0.15 * e];
        pose.elbowR = [-(1.1 + 0.3 * g2) * e, 0, 0];
        pose.shoulderL = [-0.3 * e * g2, 0, 0.15 * e];
        pose.elbowL = [-(1.0 + 0.3 * g) * e, 0, 0];
        pose.head = [Math.sin(tt * 4.2) * 0.06 * e, 0, 0];
        look = aim;
        break;
      }
      case 'nod':
        pose.head = [Math.max(0, Math.sin(tt * 9)) * 0.35 * e, 0, 0];
        look = aim;
        break;
      case 'shake_head':
        pose.head = [0, Math.sin(tt * 10) * 0.45 * e, 0];
        look = aim;
        break;
      case 'clap': {
        const c = Math.abs(Math.sin(tt * 7));
        pose.shoulderL = [-1.0 * e, -0.4 * e * c, 0.2];
        pose.shoulderR = [-1.0 * e, 0.4 * e * c, -0.2];
        pose.elbowL = [-1.0 * e, 0, 0];
        pose.elbowR = [-1.0 * e, 0, 0];
        break;
      }
      case 'bow':
        pose.lean = (pose.lean ?? 0) + 0.8 * e;
        pose.head = [0.3 * e, 0, 0];
        break;
      case 'look_at':
        look = aim;
        break;
      case 'crouch': {
        const L = 0.245 * h;
        const a = Math.acos(Math.max(0.2, (2 * L - 0.3 * h * e) / (2 * L)));
        pose.hipL = [-a, 0, 0.06];
        pose.hipR = [-a, 0, -0.06];
        pose.kneeL = [2 * a, 0, 0];
        pose.kneeR = [2 * a, 0, 0];
        pose.ankleL = [-a, 0, 0];
        pose.ankleR = [-a, 0, 0];
        pose.lean = 0.45 * e;
        pose.shoulderL = [-0.5 * e, 0, 0.1];
        pose.shoulderR = [-0.5 * e, 0, -0.1];
        pose.elbowL = [-1.2 * e, 0, 0];
        pose.elbowR = [-1.2 * e, 0, 0];
        break;
      }
      default:
        break;
    }
    if (!after && seg.type !== 'respond') {
      // idle breathing
      pose.chest = [(pose.chest?.[0] ?? 0) + Math.sin(t * 1.6) * 0.015, pose.chest?.[1] ?? 0, 0];
    }
    void handL;
  }
  const moving = !after && ['sit', 'stand_up', 'vault_over', 'climb_onto', 'jump_down', 'jump'].includes(seg.type);
  const grounded = !moving && (after ? seg.sit1 : seg.sit0) < 0;
  return { x, y, z, yaw, pose, handR, handL, handW, look, grounded };
}

/** Script actions that need a target, for the editor. */
export const ACTIONS: { type: ActionType; target: 'object' | 'actor' | 'any' | 'none'; label: string }[] = [
  { type: 'climb_onto', target: 'object', label: 'climb onto' }, { type: 'vault_over', target: 'object', label: 'vault over' },
  { type: 'jump_down', target: 'any', label: 'jump down' }, { type: 'jump', target: 'any', label: 'jump' },
  { type: 'crouch', target: 'none', label: 'crouch / hide' },
  { type: 'walk_to', target: 'any', label: 'walk to' }, { type: 'run_to', target: 'any', label: 'run to' },
  { type: 'drive_to', target: 'any', label: 'drive to (vehicles)' },
  { type: 'turn_to', target: 'any', label: 'turn to' }, { type: 'look_at', target: 'any', label: 'look at' },
  { type: 'wait', target: 'none', label: 'wait' }, { type: 'sit', target: 'object', label: 'sit (on)' },
  { type: 'stand_up', target: 'none', label: 'stand up' }, { type: 'pick_up', target: 'object', label: 'pick up' },
  { type: 'put_down', target: 'object', label: 'put down (on)' }, { type: 'give', target: 'actor', label: 'give to' },
  { type: 'reach', target: 'any', label: 'reach for' }, { type: 'point', target: 'any', label: 'point at' },
  { type: 'wave', target: 'any', label: 'wave (at)' }, { type: 'talk', target: 'any', label: 'talk (to)' },
  { type: 'nod', target: 'none', label: 'nod' }, { type: 'shake_head', target: 'none', label: 'shake head' },
  { type: 'handshake', target: 'actor', label: 'shake hands with' }, { type: 'hug', target: 'actor', label: 'hug' },
  { type: 'clap', target: 'none', label: 'clap' }, { type: 'bow', target: 'none', label: 'bow' },
];
export type { Action };
