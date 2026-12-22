import * as THREE from 'three';
import type { Pose } from './mannequin';
import type { Action, ActionType, Script } from './types';
import type { NavGrid } from './nav';

/** Turns a script into exact timed movements (deterministic: any time t can be evaluated, so playback,
 * scrubbing and frame-by-frame recording all agree). Everything is resolved against the current stage:
 * object footprints and the walk map, never anything specific to one kind of scene. */

const WALK = 1.25; // m/s
const RUN = 3.0;
const DEFAULT_DUR: Partial<Record<ActionType, number>> = {
  turn_to: 0.9, look_at: 1.0, wait: 1.0, sit: 1.5, stand_up: 1.2, pick_up: 1.8, put_down: 1.6, give: 2.0,
  reach: 1.4, point: 1.6, wave: 2.2, talk: 2.5, nod: 1.2, shake_head: 1.2, handshake: 2.4, hug: 2.8, clap: 2.0, bow: 1.8,
};
const NEEDS_CLOSE: Partial<Record<ActionType, number>> = { pick_up: 0.75, put_down: 0.75, reach: 0.9, give: 0.9, handshake: 0.9, hug: 0.7 };

export interface Seg {
  t0: number;
  t1: number;
  type: ActionType | 'idle' | 'respond';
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
}

export interface HoldEvent {
  t: number;
  object: string;
  holder: string | null;
  place?: THREE.Vector3; // where it was put down (bottom centre)
}

export interface Plan {
  duration: number;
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

export function compile(script: Script, nav: NavGrid, objectHeights: Map<string, { y: number; h: number }>): Plan {
  const warnings: string[] = [];
  const tracks = new Map<string, Seg[]>();
  const heights = new Map<string, number>();
  const states = new Map<string, State>();
  const holds: HoldEvent[] = [];
  const captions: Plan['captions'] = [];
  const holder = new Map<string, string | null>(); // object -> actor

  const fp = (id: string) => nav.footprints.get(id);
  const objTop = (id: string) => {
    const o = objectHeights.get(id);
    return o ? o.y + o.h : 0.8;
  };
  const objMid = (id: string) => {
    const o = objectHeights.get(id);
    return o ? o.y + o.h * 0.6 : 0.9;
  };

  // starting places
  script.actors.forEach((a, i) => {
    const h = a.height ?? 1.72;
    heights.set(a.id, h);
    let p: [number, number] = a.start ? [a.start[0], a.start[1]] : [i * 0.8, 0];
    if (a.start_near && fp(a.start_near)) p = nav.approach(fp(a.start_near)!, p, 0.5);
    else if (a.start_near && states.has(a.start_near)) {
      const o = states.get(a.start_near)!.pos;
      p = [o[0] + 0.9, o[1]];
    }
    p = nav.nearestFree(p[0], p[1]);
    // a facing in degrees, 0 = towards -z
    const yaw = Math.PI - ((a.facing ?? 0) * Math.PI) / 180;
    states.set(a.id, { pos: p, yaw, t: 0, sit: -1, holding: null });
    tracks.set(a.id, []);
  });

  const where = (target: string | null | undefined, at: [number, number] | null | undefined): [number, number] | null => {
    if (target && states.has(target)) return states.get(target)!.pos;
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
  };
  const base = (s: State, t0: number, dur: number, type: Seg['type']): Seg => ({
    t0, t1: t0 + dur, type, from: s.pos, to: s.pos, yaw0: s.yaw, yaw1: s.yaw, sit0: s.sit, sit1: s.sit,
  });
  const standUp = (actor: string, s: State) => {
    if (s.sit < 0) return;
    const seg = base(s, s.t, DEFAULT_DUR.stand_up!, 'stand_up');
    seg.sit1 = -1;
    push(actor, seg);
  };
  const walk = (actor: string, s: State, goal: [number, number], faceTo: [number, number] | null, run = false) => {
    standUp(actor, s);
    const pts = nav.path(s.pos, goal);
    const p = polyline(pts);
    if (p.len < 0.05) {
      if (faceTo) turn(actor, s, faceTo);
      return;
    }
    const dur = p.len / (run ? RUN : WALK) + 0.35;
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
  const goNear = (actor: string, s: State, target: string | null | undefined, at: [number, number] | null | undefined, dist: number) => {
    const p = where(target, at);
    if (!p) return;
    const far = Math.hypot(p[0] - s.pos[0], p[1] - s.pos[1]);
    const f = target ? fp(target) : undefined;
    const reach = f ? Math.max(0, far - Math.max(f.hx, f.hz)) : far;
    if (reach <= dist) {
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

  for (const a of script.actions) {
    const s = states.get(a.actor);
    if (!s) continue;
    if (a.start != null && a.start > s.t) {
      push(a.actor, base(s, s.t, a.start - s.t, 'idle'));
    }
    const target = a.target ?? null;
    const at = a.at ?? null;
    if (target && !states.has(target) && !fp(target)) warnings.push(`${a.actor}: '${target}' not on stage`);
    switch (a.type) {
      case 'walk_to':
      case 'run_to': {
        const p = where(target, at);
        if (!p) {
          warnings.push(`${a.actor}: ${a.type} needs a target`);
          break;
        }
        if (target && fp(target) && !states.has(target)) walk(a.actor, s, nav.approach(fp(target)!, s.pos), p, a.type === 'run_to');
        else if (target && states.has(target)) goNear(a.actor, s, target, null, 0.85);
        else walk(a.actor, s, nav.nearestFree(p[0], p[1]), null, a.type === 'run_to');
        break;
      }
      case 'turn_to': {
        const p = where(target, at);
        if (p) turn(a.actor, s, p, a.duration ?? undefined);
        break;
      }
      case 'sit': {
        const seg = base(s, s.t, a.duration ?? DEFAULT_DUR.sit!, 'sit');
        const f = target ? fp(target) : undefined;
        const top = target ? objTop(target) : 0;
        if (f && top > 0.25 && top < 0.8) {
          // sit on it: move onto the seat from the side the person is on, ending with the back to it
          const d = Math.hypot(s.pos[0] - f.cx, s.pos[1] - f.cz) || 1;
          const k = Math.min(0.15, Math.min(f.hx, f.hz) * 0.4);
          seg.to = [f.cx + ((s.pos[0] - f.cx) / d) * k, f.cz + ((s.pos[1] - f.cz) / d) * k];
          seg.yaw1 = yawTo([f.cx, f.cz], s.pos, s.yaw);
          seg.sit1 = top;
          if (d > Math.max(f.hx, f.hz) + 0.9) {
            walk(a.actor, s, nav.approach(f, s.pos, 0.3), [f.cx, f.cz]);
            Object.assign(seg, base(s, s.t, a.duration ?? DEFAULT_DUR.sit!, 'sit'), {
              to: [f.cx + ((s.pos[0] - f.cx) / (Math.hypot(s.pos[0] - f.cx, s.pos[1] - f.cz) || 1)) * k,
                f.cz + ((s.pos[1] - f.cz) / (Math.hypot(s.pos[0] - f.cx, s.pos[1] - f.cz) || 1)) * k],
              yaw1: yawTo([f.cx, f.cz], s.pos, s.yaw), sit1: top,
            });
          }
        } else seg.sit1 = 0.45 * ((heights.get(a.actor) ?? 1.72) / 1.72); // on the spot, as on a stool
        push(a.actor, seg);
        break;
      }
      case 'stand_up': {
        if (s.sit < 0) break;
        const seg = base(s, s.t, a.duration ?? DEFAULT_DUR.stand_up!, 'stand_up');
        seg.sit1 = -1;
        push(a.actor, seg);
        break;
      }
      default: {
        const need = NEEDS_CLOSE[a.type];
        if (need && (target || at)) goNear(a.actor, s, target, at, need);
        else if ((target || at) && s.sit < 0 && !['look_at', 'talk', 'nod', 'shake_head', 'wait', 'clap', 'bow'].includes(a.type)) {
          const p = where(target, at);
          if (p) turn(a.actor, s, p);
        }
        const dur = a.duration ?? (a.type === 'talk' && a.say ? Math.max(1.5, a.say.split(/\s+/).length * 0.38) : DEFAULT_DUR[a.type] ?? 1.5);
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
        } else if (a.type === 'put_down' && s.holding) {
          const obj = s.holding;
          const p = seg.aim ?? new THREE.Vector3(s.pos[0] + Math.sin(s.yaw) * 0.45, 0, s.pos[1] + Math.cos(s.yaw) * 0.45);
          holds.push({ t: seg.t0 + dur * 0.55, object: obj, holder: null, place: new THREE.Vector3(p.x, target ? objTop(target) : 0, p.z) });
          holder.set(obj, null);
          s.holding = null;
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
            yaw0: o.yaw, yaw1: yawTo(o.pos, s.pos, o.yaw), sit0: o.sit, sit1: o.sit, aimActor: a.actor,
            aim: new THREE.Vector3(s.pos[0], 0.55 * (heights.get(a.actor) ?? 1.72), s.pos[1]),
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
  holds.sort((x, y) => x.t - y.t);
  return { duration: Math.max(1, duration + 0.5), tracks, heights, holds, captions, warnings };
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
  z: number;
  yaw: number;
  pose: Pose;
  /** world points the hands go for (null = by the side) and the head looks at */
  handR: THREE.Vector3 | null;
  handL: THREE.Vector3 | null;
  handW: number; // 0..1 how far the hands are on their way
  look: THREE.Vector3 | null;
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

const ZERO: Pose = { shoulderL: [0, 0, 0.06], shoulderR: [0, 0, -0.06], elbowL: [-0.12, 0, 0], elbowR: [-0.12, 0, 0] };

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

export function evaluate(plan: Plan, actor: string, t: number): ActorFrame {
  const segs = plan.tracks.get(actor) ?? [];
  const h = plan.heights.get(actor) ?? 1.72;
  let seg = segs.find((s) => t >= s.t0 && t < s.t1) ?? null;
  if (!seg) seg = t < (segs[0]?.t0 ?? 0) ? null : segs[segs.length - 1] ?? null;
  if (!seg) return { x: 0, z: 0, yaw: 0, pose: ZERO, handR: null, handL: null, handW: 0, look: null };
  const k = Math.max(0, Math.min(1, (t - seg.t0) / Math.max(1e-6, seg.t1 - seg.t0)));
  const after = t >= seg.t1;
  let x = seg.to[0], z = seg.to[1], yaw = seg.yaw1;
  let pose: Pose = { ...ZERO };
  let handR: THREE.Vector3 | null = null, handL: THREE.Vector3 | null = null, handW = 0;
  let look: THREE.Vector3 | null = null;
  const sitting = (s: number) => (s >= 0 ? sitPose(1, s, h) : ZERO);

  if (!after && (seg.type === 'walk_to' || seg.type === 'run_to') && seg.path) {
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
        if (aim && aim.y < 0.75 * h * 0.7) pose.lean = (pose.lean ?? 0) + e * Math.min(1.1, (0.75 * h - aim.y) * 1.1);
        if (aim && aim.y < 0.35) {
          pose.drop = (pose.drop ?? 0) + e * 0.25 * h;
          pose.kneeL = [0.9 * e, 0, 0];
          pose.kneeR = [0.9 * e, 0, 0];
          pose.hipL = [-0.8 * e, 0, 0];
          pose.hipR = [-0.8 * e, 0, 0];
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
        handR = aim;
        handL = aim;
        handW = e;
        look = aim ? aim.clone().setY(0.92 * h) : null;
        break;
      }
      case 'respond': {
        yaw = seg.yaw0 + angDiff(seg.yaw0, seg.yaw1) * smooth(Math.min(1, (t - seg.t0) / 0.5));
        handR = aim;
        handL = seg.respondTo === 'hug' ? aim : null;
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
      default:
        break;
    }
    if (!after && seg.type !== 'respond') {
      // idle breathing
      pose.chest = [(pose.chest?.[0] ?? 0) + Math.sin(t * 1.6) * 0.015, pose.chest?.[1] ?? 0, 0];
    }
    void handL;
  }
  return { x, z, yaw, pose, handR, handL, handW, look };
}

/** Script actions that need a target, for the editor. */
export const ACTIONS: { type: ActionType; target: 'object' | 'actor' | 'any' | 'none'; label: string }[] = [
  { type: 'walk_to', target: 'any', label: 'walk to' }, { type: 'run_to', target: 'any', label: 'run to' },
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
