import * as THREE from 'three';
import type { SceneObject } from '../types/scene';
import { makeMannequin, type Mannequin } from './mannequin';
import { compile, evaluate, type Plan } from './motion';
import type { Prop } from './types';
import { buildNav, type NavGrid } from './nav';
import type { Script } from './types';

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

  constructor() {
    this.group.name = 'director:actors';
  }

  /** Attach to a scene (SceneView calls this once its scene exists). */
  attach(scene: THREE.Scene) {
    if (this.scene === scene) return;
    this.group.removeFromParent();
    this.scene = scene;
    scene.add(this.group);
  }

  async load(script: Script, objects: SceneObject[], camera?: { position: number[]; target: number[] } | null) {
    this.restoreObjects();
    this.nav = await buildNav(objects);
    const heights = new Map(objects.map((o) => [o.id, { y: o.position[1], h: o.size[1] }]));
    this.group.clear();
    this.actors.clear();
    this.plan = compile(script, this.nav, heights, { camera, surfaceAt: (x, z, maxY) => this.surfaceAt(x, z, maxY) });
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
      m.root.position.set(f.x, 0, f.z);
      m.root.rotation.set(0, f.yaw, 0);
      m.setPose(f.pose);
      m.root.updateMatrixWorld(true);
      if (f.handR && f.handW > 0) aimArm(m, 'R', f.handR, f.handW);
      if (f.handL && f.handW > 0) aimArm(m, 'L', f.handL, f.handW);
      if (f.look) lookAt(m, f.look);
    }
    this.placeHeld(t);
    this.onTime?.(t);
  }

  /** Top of the real geometry under (x, z), looking down from maxY (the actors and props don't count). */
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

const DOWN = new THREE.Vector3(0, -1, 0);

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

/** Point an arm at a world target (w = how far along the move), bending the elbow if the target is close. */
function aimArm(m: Mannequin, side: 'L' | 'R', target: THREE.Vector3, w: number) {
  const sh = m.joints[`shoulder${side}`];
  const el = m.joints[`elbow${side}`];
  const chest = sh.parent!;
  chest.updateMatrixWorld(true);
  const local = chest.worldToLocal(target.clone()).sub(sh.position);
  const d = local.length();
  if (d < 1e-4) return;
  const L1 = 0.17 * m.height, L2 = 0.2 * m.height;
  const reach = Math.min(d, L1 + L2 - 1e-3);
  // elbow angle from the triangle shoulder-elbow-hand
  const cosE = (L1 * L1 + L2 * L2 - reach * reach) / (2 * L1 * L2);
  const bend = Math.PI - Math.acos(Math.max(-1, Math.min(1, cosE)));
  const cosA = (L1 * L1 + reach * reach - L2 * L2) / (2 * L1 * reach);
  const lift = Math.acos(Math.max(-1, Math.min(1, cosA)));
  const dir = local.normalize();
  const q = new THREE.Quaternion().setFromUnitVectors(DOWN, dir);
  // raise the upper arm by `lift` (towards the body's up) so the forearm can bend forward onto the target
  const axis = new THREE.Vector3().crossVectors(dir, new THREE.Vector3(0, 1, 0));
  if (axis.lengthSq() > 1e-6) q.premultiply(new THREE.Quaternion().setFromAxisAngle(axis.normalize(), -lift));
  sh.quaternion.slerp(q, w);
  el.rotation.set(el.rotation.x * (1 - w) - bend * w, 0, 0);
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
