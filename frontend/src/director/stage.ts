import * as THREE from 'three';
import type { SceneObject } from '../types/scene';
import { makeMannequin, type Mannequin } from './mannequin';
import { compile, evaluate, type Plan } from './motion';
import type { Prop, Shot } from './types';
import { buildNav, type NavGrid } from './nav';
import type { Script } from './types';

/** Actor colours in the grey guide video (same order as GUIDE_COLOURS in backend/app/models/director.py). */
export const GUIDE_COLOURS = ['#2f6bff', '#e53935', '#2e9d43', '#f2c200', '#8e44ad', '#ff8a00', '#00bcd4', '#ff5fa2'];

export interface CameraPose {
  position: THREE.Vector3;
  target: THREE.Vector3;
  fov: number;
}

const TINTS = ['#d9d4cc', '#c9d3dc', '#dccbc4', '#cfd8c8', '#d8cfe0', '#e0dac0', '#c4d9d6', '#dcc8d4'];

/** The actors on the stage: builds mannequins for a script, plays it, and moves anything they pick up. */
export class Stage {
  readonly group = new THREE.Group();
  plan: Plan | null = null;
  nav: NavGrid | null = null;
  time = 0;
  playing = false;
  onTime?: (t: number) => void;
  private actors = new Map<string, Mannequin>();
  private moved = new Map<string, { obj: THREE.Object3D; pos: THREE.Vector3; parent: THREE.Object3D | null }>();
  private scene: THREE.Scene | null = null;
  private shot: Shot = { move: 'static' };
  private actorOrder: string[] = [];
  /** Drive the view camera with the script's camera move while playing. */
  previewShot = false;

  constructor() {
    this.group.name = 'director:actors';
  }

  /** Attach to a scene (SceneView calls this once its scene exists). */
  attach(scene: THREE.Scene) {
    if (this.scene === scene) return;
    this.group.removeFromParent();
    this.scene = scene;
    this.groundCache.clear();
    scene.add(this.group);
  }

  async load(script: Script, objects: SceneObject[], camera?: { position: number[]; target: number[] } | null) {
    this.groundCache.clear();
    this.restoreObjects();
    this.nav = await buildNav(objects);
    const heights = new Map(objects.map((o) => [o.id, { y: o.position[1], h: o.size[1] }]));
    this.group.clear();
    this.actors.clear();
    this.shot = script.camera ?? { move: 'static' };
    this.actorOrder = script.actors.map((a) => a.id);
    this.plan = compile(script, this.nav, heights, { camera, labels: new Map(objects.map((o) => [o.id, o.label ?? o.kind])), surfaceAt: (x, z, maxY) => this.surfaceAt(x, z, maxY) });
    for (const p of script.props ?? []) if (!this.nav.footprints.has(p.id)) this.group.add(makeProp(p));
    script.actors.forEach((a, i) => {
      const m = makeMannequin(a.height ?? 1.72, TINTS[i % TINTS.length]);
      m.root.name = `actor:${a.id}`;
      m.root.userData = { actor: a.id, name: a.name || a.id };
      this.group.add(m.root);
      this.actors.set(a.id, m);
    });
    this.setTime(0);
    return this.plan;
  }

  get duration() {
    return this.plan?.duration ?? 0;
  }

  tick(dt: number) {
    if (!this.playing || !this.plan) return;
    let t = this.time + dt;
    if (t >= this.plan.duration) {
      t = this.plan.duration;
      this.playing = false;
    }
    this.setTime(t);
  }

  setTime(t: number) {
    this.time = t;
    const plan = this.plan;
    if (!plan) return;
    for (const [id, m] of this.actors) {
      const f = evaluate(plan, id, t);
      // walking: follow the ground's own height (a kerb, a step, a raised stage measured from a photo)
      const y = f.grounded ? this.groundAt(f.x, f.z, f.y) : f.y;
      m.root.position.set(f.x, y, f.z);
      m.root.rotation.set(0, f.yaw, 0);
      m.setPose(f.pose);
      if (f.grounded) m.ground();
      m.root.updateMatrixWorld(true);
      if (f.handR && f.handW > 0) aimArm(m, 'R', f.handR, f.handW);
      if (f.handL && f.handW > 0) aimArm(m, 'L', f.handL, f.handW);
      if (f.look) lookAt(m, f.look);
    }
    this.placeHeld(t);
    this.onTime?.(t);
  }

  /** Top of the real geometry under (x, z), looking down from maxY (the actors and props don't count). */
  private groundCache = new Map<string, number | null>();

  /** Height of the walkable surface under (x, z) within half a metre of y (cached on a 10 cm grid). */
  groundAt(x: number, z: number, y: number): number {
    const key = `${Math.round(x * 10)},${Math.round(z * 10)},${Math.round(y * 4)}`;
    let g = this.groundCache.get(key);
    if (g === undefined) {
      g = this.surfaceAt(x, z, y + 0.45);
      if (this.groundCache.size > 50000) this.groundCache.clear();
      this.groundCache.set(key, g);
    }
    return g != null && Math.abs(g - y) < 0.45 ? g : y;
  }

  surfaceAt(x: number, z: number, maxY: number): number | null {
    if (!this.scene) return null;
    const ray = new THREE.Raycaster(new THREE.Vector3(x, maxY, z), new THREE.Vector3(0, -1, 0), 0, maxY + 0.01);
    const targets: THREE.Object3D[] = [];
    this.scene.traverse((o) => {
      if ((o as THREE.Mesh).isMesh && o.visible && !isUnder(o, this.group)) targets.push(o);
    });
    this.scene.updateMatrixWorld(true);
    const hit = ray.intersectObjects(targets, false).find((h) => !h.face || h.face.normal.clone().transformDirection(h.object.matrixWorld).y > 0.5);
    return hit ? hit.point.y : null;
  }

  get cameraMove() {
    return this.shot.move;
  }

  /** Where the subject (one actor, or the middle of all of them) is at time t: chest height. */
  private subjectAt(t: number): THREE.Vector3 {
    const plan = this.plan!;
    const ids = this.shot.subject && plan.tracks.has(this.shot.subject) ? [this.shot.subject] : [...plan.tracks.keys()];
    const p = new THREE.Vector3();
    for (const id of ids) {
      const f = evaluate(plan, id, t);
      p.add(new THREE.Vector3(f.x, f.y + 0.7 * (plan.heights.get(id) ?? 1.72), f.z));
    }
    return ids.length ? p.divideScalar(ids.length) : p;
  }

  /** Smoothed subject position (averaged over a second) so the camera doesn't jitter with every step. */
  private subjectSmooth(t: number) {
    const p = new THREE.Vector3();
    for (let i = -4; i <= 4; i++) p.add(this.subjectAt(Math.max(0, Math.min(this.duration, t + i * 0.12))));
    return p.divideScalar(9);
  }

  /** The camera at time t for the script's camera move, starting from the scene camera `base`. */
  cameraAt(t: number, base: CameraPose): CameraPose {
    if (!this.plan || this.shot.move === 'static') return base;
    const D = Math.max(0.1, this.duration);
    const k = Math.max(0, Math.min(1, t / D));
    const e = k * k * (3 - 2 * k);
    const subj = this.subjectSmooth(t);
    const s0 = this.subjectSmooth(0);
    const pivot = new THREE.Vector3(s0.x, 0, s0.z);
    const off = base.position.clone().sub(pivot);
    const flat = new THREE.Vector3(off.x, 0, off.z);
    const dist = Math.max(1.2, flat.length());
    const dir = flat.clone().normalize();
    const amt = this.shot.amount ?? null;
    const out: CameraPose = { position: base.position.clone(), target: subj.clone(), fov: base.fov };
    switch (this.shot.move) {
      case 'orbit': {
        const ang = (((amt ?? 75) * Math.PI) / 180) * e;
        const d = dir.clone().applyAxisAngle(new THREE.Vector3(0, 1, 0), ang);
        out.position = pivot.clone().addScaledVector(d, dist).setY(base.position.y);
        break;
      }
      case 'dolly_in':
      case 'dolly_out': {
        const m = Math.min(dist - 0.8, amt ?? dist * 0.5);
        const w = this.shot.move === 'dolly_in' ? e : 1 - e;
        out.position = base.position.clone().addScaledVector(dir, -m * w);
        break;
      }
      case 'dolly_zoom': {
        // pull back while narrowing the lens so the subject keeps its size: the background swells (vertigo)
        const near = Math.max(1.0, dist * 0.45), far = near + (amt ?? 2.8);
        const d = near + (far - near) * e;
        out.position = pivot.clone().addScaledVector(dir, d).setY(Math.min(base.position.y, subj.y + 0.2));
        const fov0 = 60;
        out.fov = (2 * Math.atan((Math.tan(((fov0 / 2) * Math.PI) / 180) * near) / d) * 180) / Math.PI;
        out.target = subj.clone();
        break;
      }
      case 'crane_up':
      case 'crane_down': {
        const rise = amt ?? 2.5;
        const w = this.shot.move === 'crane_up' ? e : 1 - e;
        out.position = base.position.clone().setY(0.6 + rise * w).addScaledVector(dir, 0.8 * w);
        break;
      }
      case 'track': {
        // alongside the subject, at its side of its overall travel, moving with it
        const a = this.subjectSmooth(0), b = this.subjectSmooth(D);
        const travel = new THREE.Vector3(b.x - a.x, 0, b.z - a.z);
        let side = travel.lengthSq() > 0.04 ? new THREE.Vector3(-travel.z, 0, travel.x).normalize() : dir.clone();
        if (side.dot(dir) < 0) side = side.negate(); // stay on the camera's side of the action
        out.position = new THREE.Vector3(subj.x, 1.5, subj.z).addScaledVector(side, amt ?? 3.5);
        break;
      }
      case 'follow': {
        const ahead = this.subjectSmooth(Math.min(D, t + 0.6)).sub(this.subjectSmooth(Math.max(0, t - 0.6))).setY(0);
        const fwd = ahead.lengthSq() > 0.01 ? ahead.normalize() : dir.clone().negate();
        out.position = new THREE.Vector3(subj.x, subj.y + 0.6, subj.z).addScaledVector(fwd, -(amt ?? 2.4));
        out.target = subj.clone().addScaledVector(fwd, 1.5).setY(subj.y - 0.2);
        break;
      }
      case 'low_angle':
        out.position = base.position.clone().setY(0.6).addScaledVector(dir, -Math.min(dist * 0.3, 1.5));
        out.target = subj.clone().setY(subj.y + 0.3);
        out.fov = Math.max(base.fov, 60);
        break;
      case 'overhead':
        out.position = new THREE.Vector3(subj.x, (amt ?? 6) * (1 - 0.25 * e) + subj.y, subj.z).addScaledVector(dir, 0.3);
        break;
    }
    return out;
  }

  /** Guide-video look: every mesh grey except the actors, each in its own colour. Returns a function that undoes it. */
  guideLook(scene: THREE.Scene): () => void {
    const grey = new THREE.MeshLambertMaterial({ color: '#c8c8c8', side: THREE.DoubleSide });
    const propMat = new THREE.MeshLambertMaterial({ color: '#8f8f8f' });
    const colours = GUIDE_COLOURS.map((c) => new THREE.MeshLambertMaterial({ color: c }));
    const saved: [THREE.Mesh, THREE.Material | THREE.Material[]][] = [];
    scene.traverse((o) => {
      const m = o as THREE.Mesh;
      if (!m.isMesh || !m.visible) return;
      let mat: THREE.Material = grey;
      for (let p: THREE.Object3D | null = m; p; p = p.parent) {
        if (p.name.startsWith('actor:')) {
          const i = this.actorOrder.indexOf(p.name.slice(6));
          mat = colours[Math.max(0, i) % colours.length];
          break;
        }
        if (p.userData?.prop) {
          mat = propMat;
          break;
        }
        if (p === this.group) break;
      }
      saved.push([m, m.material]);
      m.material = mat;
    });
    return () => {
      for (const [m, mat] of saved) m.material = mat;
      grey.dispose();
      propMat.dispose();
      colours.forEach((c) => c.dispose());
    };
  }

  /** The space the actors use over the whole scene (for framing the recording). */
  actionBounds(): THREE.Box3 {
    const box = new THREE.Box3();
    if (!this.plan) return box;
    const t0 = this.time;
    for (let t = 0; t <= this.plan.duration; t += 0.25) {
      this.setTime(t);
      for (const m of this.actors.values()) box.expandByObject(m.root);
    }
    this.setTime(t0);
    return box;
  }

  /** OpenPose body points of every actor (world space). */
  keypoints(): THREE.Vector3[][] {
    return [...this.actors.values()].map((m) => m.keypoints());
  }

  private placeHeld(t: number) {
    const plan = this.plan;
    if (!plan || !this.scene) return;
    const last = new Map<string, (typeof plan.holds)[number]>();
    for (const e of plan.holds) if (e.t <= t) last.set(e.object, e);
    for (const e of plan.holds) {
      const obj = this.scene.getObjectByName(e.object);
      if (!obj || this.moved.has(e.object)) continue;
      this.moved.set(e.object, { obj, pos: obj.position.clone(), parent: obj.parent });
    }
    for (const [id, rec] of this.moved) {
      const e = last.get(id);
      const parent = rec.parent ?? this.scene;
      if (!e) {
        rec.obj.position.copy(rec.pos);
        continue;
      }
      let world: THREE.Vector3;
      if (e.holder) {
        const m = this.actors.get(e.holder);
        if (!m) continue;
        const box = new THREE.Box3().setFromObject(rec.obj);
        const hgt = box.isEmpty() ? 0.2 : box.max.y - box.min.y;
        world = m.hand('R').sub(new THREE.Vector3(0, hgt * 0.45, 0));
      } else world = e.place!.clone();
      rec.obj.position.copy(parent.worldToLocal(world));
    }
  }

  restoreObjects() {
    for (const rec of this.moved.values()) rec.obj.position.copy(rec.pos);
    this.moved.clear();
  }

  dispose() {
    this.restoreObjects();
    this.group.removeFromParent();
    this.group.traverse((o) => {
      const m = o as THREE.Mesh;
      if (m.isMesh) {
        m.geometry.dispose();
        (Array.isArray(m.material) ? m.material : [m.material]).forEach((x) => x.dispose());
      }
    });
    this.actors.clear();
  }
}


function isUnder(o: THREE.Object3D, root: THREE.Object3D) {
  for (let p: THREE.Object3D | null = o; p; p = p.parent) if (p === root) return true;
  return false;
}

/** A prop the script adds: a simple rounded block of its size and colour (the video model paints the real thing). */
function makeProp(p: Prop): THREE.Object3D {
  const [w, h, d] = p.size ?? [0.3, 0.25, 0.12];
  const g = new THREE.Group();
  g.name = p.id;
  g.userData = { prop: p.id, label: p.label || p.id };
  const r = Math.min(w, h, d) * 0.2;
  const shape = new THREE.Shape();
  shape.moveTo(-w / 2 + r, 0);
  shape.lineTo(w / 2 - r, 0);
  shape.quadraticCurveTo(w / 2, 0, w / 2, r);
  shape.lineTo(w / 2, h - r);
  shape.quadraticCurveTo(w / 2, h, w / 2 - r, h);
  shape.lineTo(-w / 2 + r, h);
  shape.quadraticCurveTo(-w / 2, h, -w / 2, h - r);
  shape.lineTo(-w / 2, r);
  shape.quadraticCurveTo(-w / 2, 0, -w / 2 + r, 0);
  const geo = new THREE.ExtrudeGeometry(shape, { depth: d, bevelEnabled: false, curveSegments: 4 });
  geo.translate(0, 0, -d / 2);
  const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color: p.color || '#8a7a6a', roughness: 0.7 }));
  mesh.castShadow = true;
  g.add(mesh);
  return g;
}

/** Two-bone arm IK: the hand goes to a world target (w = how far along the move). The elbow points down, back and
 * out like a real arm, so the arm never swings through the body. */
function aimArm(m: Mannequin, side: 'L' | 'R', target: THREE.Vector3, w: number) {
  const sh = m.joints[`shoulder${side}`];
  const el = m.joints[`elbow${side}`];
  const chest = sh.parent!;
  chest.updateMatrixWorld(true);
  const S = sh.position.clone();
  let T = chest.worldToLocal(target.clone());
  const out = side === 'L' ? 1 : -1; // the left arm is on +x
  // keep the hand out of the chest: nothing behind the shoulder line or across the body's middle
  T = new THREE.Vector3(out > 0 ? Math.max(T.x, -0.02 * m.height) : Math.min(T.x, 0.02 * m.height), T.y, Math.max(T.z, 0.06 * m.height));
  const L1 = 0.17 * m.height, L2 = 0.2 * m.height;
  let d = T.clone().sub(S);
  const len = Math.max(0.15 * (L1 + L2), Math.min(d.length(), L1 + L2 - 1e-3));
  const u = d.normalize();
  T = S.clone().addScaledVector(u, len);
  // elbow: in the plane of shoulder, hand and a pole down-back-out
  const pole = new THREE.Vector3(out * 0.5, -0.7, -0.5).normalize();
  const v = pole.sub(u.clone().multiplyScalar(pole.dot(u)));
  if (v.lengthSq() < 1e-6) v.set(0, -1, 0);
  v.normalize();
  const a = (L1 * L1 - L2 * L2 + len * len) / (2 * len);
  const hgt = Math.sqrt(Math.max(0, L1 * L1 - a * a));
  const E = S.clone().addScaledVector(u, a).addScaledVector(v, hgt);
  // upper-arm frame: local -y along the bone, local +z towards the forearm's side (the elbow bends about x)
  const yAxis = S.clone().sub(E).normalize();
  const f = T.clone().sub(E);
  const zAxis = f.sub(yAxis.clone().multiplyScalar(f.dot(yAxis)));
  if (zAxis.lengthSq() < 1e-8) zAxis.set(0, 0, 1).sub(yAxis.clone().multiplyScalar(yAxis.z));
  zAxis.normalize();
  const xAxis = new THREE.Vector3().crossVectors(yAxis, zAxis).normalize();
  const q = new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(xAxis, yAxis, zAxis));
  sh.quaternion.slerp(q, w);
  const fore = T.clone().sub(E).normalize();
  const bend = Math.acos(Math.max(-1, Math.min(1, fore.dot(yAxis.clone().negate()))));
  el.rotation.set(el.rotation.x * (1 - w) - Math.min(2.6, bend) * w, 0, 0);
}

function lookAt(m: Mannequin, target: THREE.Vector3) {
  const neck = m.joints.neck;
  const head = m.joints.head;
  neck.updateMatrixWorld(true);
  const p = neck.worldToLocal(target.clone());
  const yaw = Math.max(-1.1, Math.min(1.1, Math.atan2(p.x, p.z)));
  const pitch = Math.max(-0.5, Math.min(0.6, -Math.atan2(p.y - 0.08 * m.height, Math.hypot(p.x, p.z))));
  head.rotation.y += yaw * 0.7;
  neck.rotation.y += yaw * 0.3;
  head.rotation.x += pitch;
}
