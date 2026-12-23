import * as THREE from 'three';
import type { Plan } from './motion';
import type { Script, ShotSize, ShotSpec } from './types';

/** The shot list: when the film cuts, and where the camera is in each shot (size, angle, lens, move, side).
 * Works on any stage: every shot is framed on the cast, measured from the compiled animation. */

/** The lens each shot size gets when the script names none (35 mm full-frame equivalent), as in the backend. */
export const DEFAULT_LENS: Record<ShotSize, number> = { extreme_wide: 18, wide: 24, full: 35, medium: 50, close_up: 85, extreme_close_up: 100 };
export const MAX_SHOT_S = 8;
const MIN_SHOT_S = 1.0;

const SIZE_WORDS: Record<ShotSize, string> = {
  extreme_wide: 'extreme wide shot', wide: 'wide shot', full: 'full shot', medium: 'medium shot', close_up: 'close-up', extreme_close_up: 'extreme close-up',
};
const ANGLE_WORDS = { eye: 'eye level', high: 'high angle', low: 'low angle', overhead: 'overhead', ground: 'ground level' } as const;
const MOVE_WORDS = {
  static: 'still camera', pan: 'camera turns to follow', track: 'camera moves alongside', follow: 'camera follows behind',
  dolly_in: 'push in', dolly_out: 'pull back', crane_up: 'camera rises', crane_down: 'camera comes down', orbit: 'camera circles',
  handheld: 'handheld',
} as const;

export const lensOf = (s: ShotSpec) => Math.round(s.lens ?? DEFAULT_LENS[s.size] ?? 35);

/** "wide shot, high angle, 24 mm, still camera, on Runner A" */
export function shotWords(s: ShotSpec, names: Map<string, string>): string {
  const bits = [SIZE_WORDS[s.size] ?? s.size, ANGLE_WORDS[s.angle] ?? s.angle, `${lensOf(s)} mm`, MOVE_WORDS[s.move] ?? s.move];
  if (s.subject && names.has(s.subject)) bits.push(`on ${names.get(s.subject)}`);
  return bits.join(', ');
}

/** A shot line as the user typed it (the shot list's own words, edited): "0–4 s extreme wide shot, high angle,
 * 18 mm, still camera, on the intersection. What happens." Only what the line says is changed. `subjects` maps
 * words to ids (cast and places). Returns null when the text isn't a shot line. */
export function parseShotLine(text: string, shot: ShotSpec, subjects: { id: string; words: string[] }[]): ShotSpec | null {
  const t = text.trim().replace(/^shot\s*\d+\s*[:.\-–]?\s*/i, '');
  const lower = t.toLowerCase();
  const out: ShotSpec = { ...shot };
  let hits = 0;
  const size = ([['extreme wide', 'extreme_wide'], ['extreme close', 'extreme_close_up'], ['close-up', 'close_up'], ['close up', 'close_up'],
    ['closeup', 'close_up'], ['medium', 'medium'], ['full shot', 'full'], ['wide', 'wide']] as const).find(([w]) => lower.includes(w));
  if (size) { out.size = size[1]; hits++; }
  const angle = ([['high angle', 'high'], ['low angle', 'low'], ['eye level', 'eye'], ['eye-level', 'eye'], ['overhead', 'overhead'],
    ["bird's", 'overhead'], ['top down', 'overhead'], ['ground level', 'ground']] as const).find(([w]) => lower.includes(w));
  if (angle) { out.angle = angle[1]; hits++; }
  const mm = lower.match(/(\d{2,3})\s*mm\b/);
  if (mm) { out.lens = Math.max(10, Math.min(300, Number(mm[1]))); hits++; }
  const move = (Object.entries(MOVE_WORDS) as [ShotSpec['move'], string][]).find(([, w]) => lower.includes(w))
    ?? ([['still', 'static'], ['static', 'static'], ['pan', 'pan'], ['tracking', 'track'], ['alongside', 'track'], ['follow', 'follow'],
      ['dolly in', 'dolly_in'], ['push', 'dolly_in'], ['pull', 'dolly_out'], ['crane', 'crane_up'], ['rises', 'crane_up'],
      ['circle', 'orbit'], ['orbit', 'orbit'], ['handheld', 'handheld']] as const).find(([w]) => lower.includes(w))?.slice().reverse() as [ShotSpec['move'], string] | undefined;
  if (move) { out.move = move[0]; hits++; }
  const on = t.match(/\bon\s+(?:the\s+)?([^,.]+?)(?:\s+(?:showing|with|where|as|while)\b|[,.]|$)/i);
  if (on) {
    const want = on[1].toLowerCase().replace(/_/g, ' ').trim();
    // the closest name wins: "bus stop" is the bus stop, not the bus
    const fit = (w: string) => !w ? 0 : want === w ? 1000 : w.includes(want) && want.length >= 3 ? 500 + want.length
      : want.endsWith(` ${w}`) || (w.length >= 3 && want.includes(w)) ? w.length : 0;
    let found: { id: string; words: string[] } | undefined;
    let best = 0;
    for (const x of subjects) {
      const f = Math.max(...x.words.map(fit));
      if (f > best) { best = f; found = x; }
    }
    if (found) { out.subject = found.id; hits++; }
  }
  if (hits < 2) return null; // not a shot line: let the AI read it
  out.camera = null; // the words describe the camera now
  const dot = t.search(/\.\s+\S/);
  if (dot > 0) out.beat = t.slice(dot + 1).trim();
  return out;
}

const fmt = (t: number) => (Math.abs(t - Math.round(t)) < 0.05 ? `${Math.round(t)}` : t.toFixed(1));
/** "0–3 s" */
export const span = (s: ShotSpec) => `${fmt(s.start)}–${fmt(s.end ?? s.start)} s`;

/** The script's shots fitted to the real length of the animation: the AI guesses times before the stage has timed
 * the walks, so its shot times are stretched to the film; then every shot gets an end, short ones are merged and
 * none is longer than one video clip. No shots in the script: a director's coverage made from the action. */
export function resolveShots(script: Script, plan: Plan): ShotSpec[] {
  const D = plan.duration;
  const raw = [...(script.shots ?? [])].filter((s) => s && Number.isFinite(s.start)).sort((a, b) => a.start - b.start);
  let shots: ShotSpec[];
  if (!raw.length) shots = autoShots(script, plan);
  else {
    const starts = raw.map((s) => s.start);
    const gaps = starts.slice(1).map((t, i) => t - starts[i]).filter((g) => g > 0).sort((a, b) => a - b);
    const typical = gaps.length ? gaps[Math.floor(gaps.length / 2)] : D;
    const guessedEnd = Math.max(starts[starts.length - 1] + typical, 1);
    const lastEnd = raw[raw.length - 1].end;
    // shots already timed to this film (changed by hand, or kept from a correction) stay as they are
    const k = lastEnd != null && Math.abs(lastEnd - D) < 0.5 ? 1 : D / guessedEnd;
    shots = raw.map((s, i) => ({ ...s, start: i === 0 ? 0 : Math.min(D, s.start * k) }));
  }
  // ends, then merge shots shorter than MIN_SHOT_S into the one before
  const out: ShotSpec[] = [];
  shots.forEach((s, i) => {
    const end = i + 1 < shots.length ? shots[i + 1].start : D;
    if (end - s.start < MIN_SHOT_S && out.length) out[out.length - 1].end = end;
    else out.push({ ...s, end });
  });
  if (out.length && out[0].start > 0) out[0].start = 0;
  // shots longer than one clip are cut in equal parts (the same set-up continues)
  const split: ShotSpec[] = [];
  for (const s of out) {
    const len = (s.end ?? D) - s.start;
    const n = Math.max(1, Math.ceil(len / MAX_SHOT_S - 1e-6));
    for (let j = 0; j < n; j++) split.push({ ...s, start: s.start + (len * j) / n, end: s.start + (len * (j + 1)) / n });
  }
  return split;
}

/** Coverage when the script has no shot list: open wide, then cut in on whoever starts doing something, wide again
 * for long journeys. */
export function autoShots(script: Script, plan: Plan): ShotSpec[] {
  const D = plan.duration;
  const events: { t: number; actor: string; type: string; travel: number }[] = [];
  for (const [id, segs] of plan.tracks) {
    for (const g of segs) {
      if (g.type === 'idle' || g.type === 'respond') continue;
      events.push({ t: g.t0, actor: id, type: g.type, travel: g.path?.len ?? Math.hypot(g.to[0] - g.from[0], g.to[1] - g.from[1]) });
    }
  }
  events.sort((a, b) => a.t - b.t);
  const shots: ShotSpec[] = [{ start: 0, size: 'wide', angle: 'high', move: 'static', subject: null, side: 'audience', beat: 'Where everyone is.' }];
  const sizes: ShotSize[] = ['full', 'medium', 'close_up'];
  let n = 0;
  const first = Math.min(3, D / 3);
  for (const e of events) {
    const last = shots[shots.length - 1];
    if (e.t < first || e.t - last.start < 2.5 || D - e.t < 1.5) continue;
    const name = script.actors.find((a) => a.id === e.actor)?.name || e.actor;
    const far = e.travel > 4;
    const vehicle = plan.vehicles.has(e.actor);
    shots.push(far
      ? { start: e.t, size: vehicle ? 'wide' : 'full', angle: 'eye', move: vehicle ? 'pan' : 'track', subject: e.actor, side: 'audience', beat: `${name} ${e.type.replace('_to', '').replace('_', ' ')}s.` }
      : { start: e.t, size: sizes[n++ % sizes.length], angle: 'eye', move: 'static', subject: e.actor, side: n % 2 ? 'audience' : 'front', beat: `${name} ${e.type.replace(/_/g, ' ')}.` });
  }
  // nothing longer than 8 s without a cut: a wide shot in the middle
  for (let i = 0; i < shots.length; i++) {
    const end = i + 1 < shots.length ? shots[i + 1].start : D;
    if (end - shots[i].start > 8) {
      shots.splice(i + 1, 0, { start: (shots[i].start + end) / 2, size: 'wide', angle: 'eye', move: 'static', subject: null, side: 'audience', beat: '' });
    }
  }
  return shots;
}

export const shotIndexAt = (shots: ShotSpec[], t: number) => {
  let i = 0;
  while (i + 1 < shots.length && t >= shots[i + 1].start - 1e-6) i++;
  return i;
};

export interface ShotContext {
  plan: Plan;
  /** Smoothed position of one actor (or all, id null) at time t: their middle at floor level. */
  where: (id: string | null, t: number) => THREE.Vector3;
  /** How tall the subject is, and for vehicles how long. */
  sizeOf: (id: string | null) => { h: number; len: number; vehicle: boolean };
  facing: (id: string, t: number) => number;
  /** A place a shot can be on (a scene object or a named spot such as an intersection): where and how big. */
  place: (id: string) => { pos: THREE.Vector3; h: number; len: number } | null;
  /** Distance from `from` towards `to` before the first solid thing (Infinity = clear). */
  clear: (from: THREE.Vector3, to: THREE.Vector3) => number;
  /** The scene camera (the audience's side of the stage). */
  base: { position: THREE.Vector3; target: THREE.Vector3; fov: number };
  aspect: number;
}

const smooth = (x: number) => (x <= 0 ? 0 : x >= 1 ? 1 : x * x * (3 - 2 * x));
const UP = new THREE.Vector3(0, 1, 0);

/** Vertical field of view for a lens (35 mm full frame is 36 mm wide), at this picture's aspect. */
export function fovFor(mm: number, aspect: number) {
  const h = 2 * Math.atan(18 / mm);
  return (2 * Math.atan(Math.tan(h / 2) / Math.max(0.5, aspect)) * 180) / Math.PI;
}

/** Fixed parts of a shot (worked out once per shot: the side, the azimuth clear of walls). */
interface Setup {
  dir: THREE.Vector3; // horizontal, from subject to camera
  frameH: number;
  lookY: number;
  fov: number;
  dist: number;
  elev: number;
  centre: THREE.Vector3; // middle of the action in this shot (floor level)
  travel: THREE.Vector3;
}

export class ShotCamera {
  private cache = new Map<number, Setup>();
  constructor(private shots: ShotSpec[], private ctx: ShotContext) {}

  private subjects = new Map<number, string | null>();

  /** Who the shot is on. A close shot with no subject (or a subject that isn't on the stage) is on whoever moves
   * the most during it, people first: a medium shot of "everyone" is a shot of empty road between them. */
  private subjectOf(i: number): string | null {
    if (this.subjects.has(i)) return this.subjects.get(i)!;
    const s = this.shots[i];
    const { plan } = this.ctx;
    let id: string | null = s.subject && plan.tracks.has(s.subject) ? s.subject : null;
    if (!id && !(s.subject && this.ctx.place(s.subject)) && !['extreme_wide', 'wide'].includes(s.size) && plan.tracks.size) {
      const t0 = s.start, t1 = s.end ?? plan.duration;
      let best = -1;
      for (const k of plan.tracks.keys()) {
        let d = 0;
        let prev = this.ctx.where(k, t0);
        for (let j = 1; j <= 6; j++) {
          const p = this.ctx.where(k, t0 + ((t1 - t0) * j) / 6);
          d += p.distanceTo(prev);
          prev = p;
        }
        const score = d + (plan.vehicles.has(k) ? 0 : 1000); // people first
        if (score > best) {
          best = score;
          id = k;
        }
      }
    }
    this.subjects.set(i, id);
    return id;
  }

  private setup(i: number): Setup {
    const hit = this.cache.get(i);
    if (hit) return hit;
    const s = this.shots[i];
    const { ctx } = this;
    const t0 = s.start, t1 = s.end ?? ctx.plan.duration;
    const subj = this.subjectOf(i);
    const place = !subj && s.subject ? ctx.place(s.subject) : null;
    const ids = subj ? [subj] : [...ctx.plan.tracks.keys()];
    // where the subject goes during the shot
    const box = new THREE.Box3();
    for (let k = 0; k <= 6; k++) {
      const t = t0 + ((t1 - t0) * k) / 6;
      for (const id of ids) box.expandByPoint(ctx.where(id, t));
    }
    let centre = box.isEmpty() ? new THREE.Vector3() : box.getCenter(new THREE.Vector3());
    const a = ctx.where(subj, t0), b = ctx.where(subj, t1);
    const travel = place ? new THREE.Vector3() : new THREE.Vector3(b.x - a.x, 0, b.z - a.z);
    const sz = place ? { h: place.h, len: place.len, vehicle: true } : ctx.sizeOf(subj);
    const big = sz.vehicle ? Math.max(sz.h, sz.len * 0.45) : sz.h;
    let spread = box.isEmpty() ? 0 : Math.max(box.max.x - box.min.x, box.max.z - box.min.z);
    if (place) {
      centre = place.pos.clone();
      spread = place.len;
    }
    const moving = s.move !== 'static';
    // the picture height the shot frames, in metres at the subject
    const frameH: Record<ShotSize, number> = {
      extreme_wide: Math.max(10, (moving ? 0 : spread) * 0.9 + big * 4),
      wide: Math.max(big * 2.2, (moving ? 0 : spread) * 0.65 + big * 1.4),
      full: big * 1.3,
      // a vehicle's "close-up" is the whole front of it, not a few square centimetres of paint
      medium: sz.vehicle ? big * 1.6 : big * 0.6,
      close_up: sz.vehicle ? big * 1.15 : big * 0.32,
      extreme_close_up: sz.vehicle ? big * 0.7 : big * 0.16,
    };
    const H = frameH[s.size] ?? big * 1.3;
    const lookY = sz.vehicle ? big * 0.5
      : s.size === 'close_up' || s.size === 'extreme_close_up' ? sz.h * 0.9 : s.size === 'medium' ? sz.h * 0.72 : Math.min(sz.h * 0.55, H * 0.45);
    const fov = fovFor(lensOf(s), ctx.aspect);
    const dist = Math.max(0.5, H / 2 / Math.tan(((fov / 2) * Math.PI) / 180));
    const elev = { eye: 0, high: 0.55, low: -0.22, overhead: 1.35, ground: -0.12 }[s.angle] ?? 0;
    // the camera's side: the audience's (towards the scene camera), or front / side / behind the subject
    const toAudience = ctx.base.position.clone().sub(centre).setY(0);
    if (toAudience.lengthSq() < 1e-4) toAudience.set(0, 0, 1);
    toAudience.normalize();
    let dir = toAudience.clone();
    if (subj && s.side && s.side !== 'audience') {
      const yaw = ctx.facing(subj, (t0 + t1) / 2);
      const face = new THREE.Vector3(Math.sin(yaw), 0, Math.cos(yaw));
      const turn = { front: 0, left: Math.PI / 2, right: -Math.PI / 2, behind: Math.PI }[s.side] ?? 0;
      dir = face.applyAxisAngle(UP, turn);
      // stay on the audience's half of the stage when the subject faces away (keeps screen direction: 180° rule)
      if (s.side !== 'behind' && dir.dot(toAudience) < -0.2) dir.lerp(toAudience, 0.6).normalize();
    } else if (subj) {
      dir.applyAxisAngle(UP, (i % 2 ? 1 : -1) * 0.3); // a little off the audience line, alternating, so cuts read
    }
    // a still camera: swing round until nothing solid stands between it and the subject
    const look = new THREE.Vector3(centre.x, lookY + centre.y, centre.z);
    if (s.move === 'static' || s.move === 'pan' || s.move === 'handheld') {
      // the clearest view: unblocked if there is one, else the one that sees furthest
      let best = -1;
      let bestDir = dir;
      for (const deg of [0, 20, -20, 40, -40, 65, -65, 90, -90, 120, -120]) {
        const d = dir.clone().applyAxisAngle(UP, (deg * Math.PI) / 180);
        const cam = this.place(look, d, dist, elev);
        const full = look.distanceTo(cam);
        const share = Math.min(1, ctx.clear(look, cam) / full);
        if (share > best + 0.02) {
          best = share;
          bestDir = d;
        }
        if (share >= 0.99) break;
      }
      dir = bestDir;
    }
    const st = { dir, frameH: H, lookY, fov, dist, elev, centre, travel };
    this.cache.set(i, st);
    return st;
  }

  private place(look: THREE.Vector3, dir: THREE.Vector3, dist: number, elev: number) {
    const p = look.clone().addScaledVector(dir, dist * Math.cos(elev)).addScaledVector(UP, dist * Math.sin(elev));
    p.y = Math.max(p.y, 0.15);
    return p;
  }

  /** The camera at time t: position, look-at point and field of view. */
  at(t: number): { position: THREE.Vector3; target: THREE.Vector3; fov: number; shot: number } {
    const i = shotIndexAt(this.shots, t);
    const s = this.shots[i];
    const st = this.setup(i);
    const { ctx } = this;
    const t0 = s.start, t1 = s.end ?? ctx.plan.duration;
    const k = Math.max(0, Math.min(1, (t - t0) / Math.max(0.01, t1 - t0)));
    const e = smooth(k);
    if (s.camera) {
      // placed by hand: exactly there; a turning camera keeps its subject in view
      const position = new THREE.Vector3(...s.camera.position);
      let target = new THREE.Vector3(...s.camera.target);
      const who = s.subject && ctx.plan.tracks.has(s.subject) ? s.subject : null;
      if (who && (s.move === 'pan' || s.move === 'handheld')) {
        const p = ctx.where(who, t);
        target = new THREE.Vector3(p.x, p.y + ctx.sizeOf(who).h * 0.6, p.z);
      }
      return { position, target, fov: s.camera.fov, shot: i };
    }
    const subj = this.subjectOf(i);
    const now = st.travel.lengthSq() === 0 && !subj ? st.centre.clone() : ctx.where(subj, t);
    const follow = new THREE.Vector3(now.x, now.y + st.lookY, now.z);
    const fixed = new THREE.Vector3(st.centre.x, st.centre.y + st.lookY, st.centre.z);
    let dist = st.dist, elev = st.elev, dir = st.dir.clone();
    let target = fixed, anchor = fixed;
    switch (s.move) {
      case 'static':
        // a still camera turns to keep someone in frame who walks out of a tight shot
        if (subj && st.travel.length() > st.frameH * ctx.aspect * 0.5) target = follow;
        break;
      case 'pan':
      case 'handheld':
        target = follow;
        break;
      case 'track': {
        // alongside the travel, on the audience's side, moving with the subject
        const side = st.travel.lengthSq() > 0.04 ? new THREE.Vector3(-st.travel.z, 0, st.travel.x).normalize() : dir.clone();
        if (side.dot(st.dir) < 0) side.negate();
        dir = side;
        target = anchor = follow;
        break;
      }
      case 'follow': {
        const ahead = ctx.where(subj, Math.min(ctx.plan.duration, t + 0.6)).sub(ctx.where(subj, Math.max(0, t - 0.6))).setY(0);
        const fwd = ahead.lengthSq() > 0.01 ? ahead.normalize() : st.dir.clone().negate();
        dir = fwd.negate();
        elev = Math.max(elev, 0.15);
        target = anchor = follow;
        break;
      }
      case 'dolly_in':
        dist = st.dist * (1.7 - 0.8 * e);
        target = anchor = follow;
        break;
      case 'dolly_out':
        dist = st.dist * (0.9 + 0.8 * e);
        target = anchor = follow;
        break;
      case 'crane_up':
        elev = st.elev + 0.7 * e;
        target = anchor = follow;
        break;
      case 'crane_down':
        elev = st.elev + 0.7 * (1 - e);
        target = anchor = follow;
        break;
      case 'orbit':
        dir.applyAxisAngle(UP, 1.2 * e);
        target = anchor = follow;
        break;
    }
    let position = this.place(anchor, dir, dist, elev);
    {
      // a camera that would stand behind something solid comes in front of it
      const free = ctx.clear(anchor, position);
      const full = anchor.distanceTo(position);
      if (free < full - 0.2) position = anchor.clone().lerp(position, Math.max(0.6, free - 0.3) / full);
    }
    if (s.move === 'handheld') {
      position = position.clone().add(new THREE.Vector3(Math.sin(t * 2.1) * 0.025 + Math.sin(t * 5.3) * 0.01, Math.sin(t * 1.7) * 0.02, Math.cos(t * 2.6) * 0.02));
      target = target.clone().add(new THREE.Vector3(Math.sin(t * 1.3) * 0.04, Math.cos(t * 1.9) * 0.03, 0));
    }
    return { position, target, fov: st.fov, shot: i };
  }
}
