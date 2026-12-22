import * as THREE from 'three';

/** A jointed artist's mannequin, built in code (no model files, no licences), scaled to any height.
 * Local frame: feet at y = 0, facing +z, the person's right hand on -x. Joints are plain groups, so poses are
 * just rotations; keypoints() gives the 18 OpenPose body points for the pose guide video. */

export const JOINTS = [
  'hips', 'spine', 'chest', 'neck', 'head',
  'shoulderL', 'elbowL', 'wristL', 'shoulderR', 'elbowR', 'wristR',
  'hipL', 'kneeL', 'ankleL', 'hipR', 'kneeR', 'ankleR',
] as const;
export type Joint = (typeof JOINTS)[number];
export type Pose = Partial<Record<Joint, [number, number, number]>> & { drop?: number; lean?: number };

export interface Mannequin {
  root: THREE.Group;
  joints: Record<Joint, THREE.Group>;
  height: number;
  /** Hand (end of right / left forearm) world positions. */
  hand: (side: 'L' | 'R') => THREE.Vector3;
  setPose: (p: Pose) => void;
  /** Put the lower foot back on the floor after posing (for standing / walking / crouching poses). */
  ground: () => void;
  keypoints: () => THREE.Vector3[];
}

export function makeMannequin(height = 1.72, tint = '#d9d4cc'): Mannequin {
  const h = height;
  const mat = new THREE.MeshStandardMaterial({ color: tint, roughness: 0.55, metalness: 0.0 });
  const jointMat = new THREE.MeshStandardMaterial({ color: new THREE.Color(tint).multiplyScalar(0.8), roughness: 0.6 });
  const root = new THREE.Group();
  root.name = 'mannequin';
  const J = {} as Record<Joint, THREE.Group>;
  const joint = (name: Joint, parent: THREE.Object3D, x: number, y: number, z: number) => {
    const g = new THREE.Group();
    g.name = name;
    g.position.set(x, y, z);
    parent.add(g);
    J[name] = g;
    return g;
  };
  const limb = (parent: THREE.Object3D, len: number, r: number, dir = -1, m = mat) => {
    const geo = new THREE.CapsuleGeometry(r, Math.max(0.001, len - 2 * r), 6, 12);
    const mesh = new THREE.Mesh(geo, m);
    mesh.position.y = (dir * len) / 2;
    mesh.castShadow = true;
    parent.add(mesh);
    return mesh;
  };
  const ball = (parent: THREE.Object3D, r: number) => {
    const s = new THREE.Mesh(new THREE.SphereGeometry(r, 12, 10), jointMat);
    s.castShadow = true;
    parent.add(s);
  };

  const legLen = 0.245 * h;
  const hipY = 0.53 * h;
  const hips = joint('hips', root, 0, hipY, 0);
  const pelvis = new THREE.Mesh(new THREE.CapsuleGeometry(0.075 * h, 0.06 * h, 6, 12), mat);
  pelvis.rotation.z = Math.PI / 2;
  pelvis.scale.set(1, 1, 0.8);
  pelvis.castShadow = true;
  hips.add(pelvis);
  const spine = joint('spine', hips, 0, 0.06 * h, 0);
  limb(spine, 0.12 * h, 0.07 * h, 1);
  const chest = joint('chest', spine, 0, 0.12 * h, 0);
  const torso = new THREE.Mesh(new THREE.CapsuleGeometry(0.085 * h, 0.07 * h, 6, 12), mat);
  torso.rotation.z = Math.PI / 2;
  torso.position.y = 0.07 * h;
  torso.scale.set(1, 1, 0.75);
  torso.castShadow = true;
  chest.add(torso);
  const neck = joint('neck', chest, 0, 0.15 * h, 0);
  limb(neck, 0.06 * h, 0.025 * h, 1);
  const head = joint('head', neck, 0, 0.06 * h, 0);
  const skull = new THREE.Mesh(new THREE.SphereGeometry(0.062 * h, 20, 16), mat);
  skull.scale.set(0.85, 1.1, 0.95);
  skull.position.y = 0.06 * h;
  skull.castShadow = true;
  head.add(skull);
  const nose = new THREE.Mesh(new THREE.ConeGeometry(0.012 * h, 0.03 * h, 8), mat);
  nose.rotation.x = Math.PI / 2;
  nose.position.set(0, 0.055 * h, 0.06 * h);
  head.add(nose);

  for (const [side, sx] of [['L', 1], ['R', -1]] as const) {
    const sh = joint(`shoulder${side}`, chest, sx * 0.115 * h, 0.13 * h, 0);
    ball(sh, 0.032 * h);
    limb(sh, 0.17 * h, 0.03 * h);
    const el = joint(`elbow${side}`, sh, 0, -0.17 * h, 0);
    ball(el, 0.026 * h);
    limb(el, 0.15 * h, 0.025 * h);
    const wr = joint(`wrist${side}`, el, 0, -0.15 * h, 0);
    const palm = new THREE.Mesh(new THREE.BoxGeometry(0.02 * h, 0.07 * h, 0.045 * h), mat);
    palm.position.y = -0.035 * h;
    palm.castShadow = true;
    wr.add(palm);

    const hp = joint(`hip${side}`, hips, sx * 0.055 * h, -0.02 * h, 0);
    ball(hp, 0.045 * h);
    limb(hp, legLen, 0.045 * h);
    const kn = joint(`knee${side}`, hp, 0, -legLen, 0);
    ball(kn, 0.036 * h);
    limb(kn, legLen, 0.035 * h);
    const an = joint(`ankle${side}`, kn, 0, -legLen, 0);
    const foot = new THREE.Mesh(new THREE.BoxGeometry(0.055 * h, 0.035 * h, 0.15 * h), mat);
    foot.position.set(0, -0.0, 0.04 * h);
    foot.castShadow = true;
    an.add(foot);
  }
  // feet on the floor: ankle height above the sole
  hips.position.y = hipY;

  const tmp = new THREE.Vector3();
  const world = (o: THREE.Object3D, x = 0, y = 0, z = 0) => o.localToWorld(tmp.set(x, y, z)).clone();
  return {
    root,
    joints: J,
    height: h,
    hand: (side) => {
      root.updateMatrixWorld(true);
      return world(J[`wrist${side}`], 0, -0.05 * h, 0);
    },
    setPose: (p) => {
      for (const j of JOINTS) {
        const r = p[j] ?? [0, 0, 0];
        J[j].rotation.set(r[0], r[1], r[2]);
      }
      J.hips.position.y = hipY - (p.drop ?? 0);
      // Bending forward is shared like a real body: most from the hips (pelvis tips, legs stay put), the rest
      // from the lower and upper back. Never more than about 80 degrees in all.
      const lean = Math.max(-0.35, Math.min(1.4, p.lean ?? 0));
      const pelvis = lean * 0.6;
      J.hips.rotation.x += pelvis;
      J.hipL.rotation.x -= pelvis;
      J.hipR.rotation.x -= pelvis;
      J.spine.rotation.x += lean * 0.25;
      J.chest.rotation.x += lean * 0.15;
    },
    ground: () => {
      // keep the lower foot on the floor (the pose may have bent the legs): move the hips, not the feet
      root.updateMatrixWorld(true);
      const yl = world(J.ankleL).y, yr = world(J.ankleR).y;
      const low = Math.min(yl, yr) - root.position.y;
      const want = 0.02 * h; // ankle height when standing straight
      J.hips.position.y += want - low;
    },
    keypoints: () => {
      root.updateMatrixWorld(true);
      // OpenPose COCO-18 order: nose, neck, R shoulder/elbow/wrist, L shoulder/elbow/wrist, R hip/knee/ankle,
      // L hip/knee/ankle, R eye, L eye, R ear, L ear
      return [
        world(J.head, 0, 0.06 * h, 0.06 * h),
        world(J.neck),
        world(J.shoulderR), world(J.elbowR), world(J.wristR),
        world(J.shoulderL), world(J.elbowL), world(J.wristL),
        world(J.hipR), world(J.kneeR), world(J.ankleR),
        world(J.hipL), world(J.kneeL), world(J.ankleL),
        world(J.head, -0.022 * h, 0.075 * h, 0.05 * h), world(J.head, 0.022 * h, 0.075 * h, 0.05 * h),
        world(J.head, -0.05 * h, 0.065 * h, 0), world(J.head, 0.05 * h, 0.065 * h, 0),
      ];
    },
  };
}
