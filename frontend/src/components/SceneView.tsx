import { useEffect, useMemo, useRef, type ComponentRef, type RefObject } from 'react';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import * as THREE from 'three';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { buildObject, makeWorld, meshesReady, settle } from '../three/builders';
import { isIndoor } from '../three/world';
import type { SceneSpec } from '../types/scene';
import type { Stage } from '../director/stage';

export type RecordKind = 'beauty' | 'grey' | 'depth' | 'pose';
export interface RecordOptions {
  stage: Stage;
  width: number;
  height: number;
  fps: number;
  frames: number;
  /** true: the scene's own camera (the photo's viewpoint); false: the view as it is now. */
  sceneCamera: boolean;
  /** Zoom in from the same camera spot so the actors fill the picture. */
  frameActors?: boolean;
  kinds: RecordKind[];
  /** Frames of the recorded passes, plus 'set' / 'setdepth': one picture of the set with the actors hidden. */
  onFrame: (kind: RecordKind | 'set' | 'setdepth', index: number, jpeg: Blob) => Promise<void>;
  cancelled?: () => boolean;
}

export interface SceneHandle {
  /** Current view as a PNG blob. */
  snapshot: () => Promise<Blob>;
  /** Same view as a depth map (near = white, far = black), for a depth ControlNet. */
  depthPass: () => Promise<Blob>;
  /** Back to the scene's own camera (for a measured photo: exactly where the photo was taken), no orbiting. */
  photoView: () => void;
  /** Where the view's camera is now and what it looks at (to keep a view the user found by looking around). */
  viewPose: () => { position: [number, number, number]; target: [number, number, number]; fov: number };
  /** Put the view's camera here (look around from a shot's own camera). */
  setView: (pose: { position: THREE.Vector3; target: THREE.Vector3; fov?: number }) => void;
  /** Move the camera inside the room at eye level (and close the top with a ceiling) so captures read as a real interior. */
  eyeLevel: () => void;
  /** Orbit the camera once around the target and return JPEG frames. */
  captureTurntable: (frames: number, onProgress?: (i: number) => void) => Promise<Blob[]>;
  /** Render the finished scene from the scene's own camera at w x h: colour image and depth map (for comparing with a target). */
  renderView: (w: number, h: number) => Promise<{ image: Blob; depth: Blob }>;
  /** Step the director's stage frame by frame and render each pass (what you see, depth, pose skeletons). */
  recordStage: (o: RecordOptions) => Promise<void>;
}

interface Props {
  spec: SceneSpec;
  /** Changes every time a new scene should be built (so the same spec can be rebuilt). */
  buildKey: number;
  imageUrls: string[];
  handleRef: RefObject<SceneHandle | null>;
  onBuilt: () => void;
  /** Skip the one-by-one build animation (used between refinement rounds). */
  instant?: boolean;
  /** The director's actors, if any. */
  stage?: Stage | null;
}

export default function SceneView({ spec, buildKey, imageUrls, handleRef, onBuilt, instant, stage }: Props) {
  return (
    <Canvas shadows camera={{ fov: 50, near: 0.05, far: 2000 }} gl={{ preserveDrawingBuffer: true, antialias: true }} dpr={[1, 2]}>
      <SceneContent spec={spec} buildKey={buildKey} imageUrls={imageUrls} handleRef={handleRef} onBuilt={onBuilt} instant={instant} stage={stage} />
    </Canvas>
  );
}

/** Keep the sun's direction but move it far enough out that its shadow box covers the whole scene. */
function sunPos(p: [number, number, number], r: number): [number, number, number] {
  const v = new THREE.Vector3(...p);
  if (v.lengthSq() < 1e-6) v.set(4, 8, 6);
  v.normalize();
  if (v.y < 0.6) {
    // a sun skimming the horizon leaves rooms black; lift it to at least ~37 degrees
    const flat = Math.hypot(v.x, v.z) || 1;
    v.set((v.x / flat) * 0.8, 0.6, (v.z / flat) * 0.8);
  }
  v.normalize().multiplyScalar(Math.max(r * 2, 15));
  return [v.x, v.y, v.z];
}

const easeOutBack = (t: number) => {
  const c1 = 1.70158;
  const c3 = c1 + 1;
  return 1 + c3 * Math.pow(t - 1, 3) + c1 * Math.pow(t - 1, 2);
};

function SceneContent({ spec, buildKey, imageUrls, handleRef, onBuilt, instant, stage }: Props) {
  const { gl, scene, camera } = useThree();
  useEffect(() => {
    if (stage) stage.attach(scene);
  }, [stage, scene]);
  const instantRef = useRef(instant);
  instantRef.current = instant;

  // A soft studio environment so metal, glass and glossy surfaces have something to reflect.
  useEffect(() => {
    const pm = new THREE.PMREMGenerator(gl);
    const env = pm.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environment = env;
    scene.environmentIntensity = 0.3;
    return () => {
      scene.environment = null;
      env.dispose();
      pm.dispose();
    };
  }, [gl, scene]);
  const controls = useRef<ComponentRef<typeof OrbitControls>>(null);
  const root = useRef<THREE.Group>(null);
  const anim = useRef({ start: 0, step: 0.2, dur: 0.45, done: true, presenting: false });
  const capturing = useRef(false);

  // Textures for uploaded images, referenced by image_index.
  const textures = useMemo(() => {
    const loader = new THREE.TextureLoader();
    return imageUrls.map((u) => {
      const t = loader.load(u);
      t.colorSpace = THREE.SRGBColorSpace;
      return t;
    });
  }, [imageUrls]);

  // "Draw": build every object, hidden, then reveal one by one in useFrame.
  const world = useMemo(() => makeWorld(spec.objects, spec.camera.position), [spec]);
  const built = useMemo(() => {
    const tex = (i: number | null | undefined) => (i == null ? null : textures[i] ?? null);
    // Draw order: ground first, then structures, then vegetation.
    const order = (k: string) => (k === 'terrain' ? 0 : k === 'water' || k === 'path' ? 1 : k === 'forest' ? 3 : 2);
    const objs = [...spec.objects].sort((a, b) => order(a.kind) - order(b.kind));
    const ys = settle(spec.objects, world);
    return objs.map((o) => {
      const g = buildObject(o, tex, world, ys.get(o.id) ?? o.position[1]);
      g.userData.finalY = g.position.y;
      g.scale.setScalar(o.kind === 'terrain' ? 1 : 0.001);
      g.visible = false;
      return g;
    });
    // buildKey forces a rebuild even if the spec object is unchanged
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [spec, textures, buildKey, world]);

  // Indoors: walls that stand between the camera and the room are hidden (a "cutaway"), together with the
  // windows, doors and pictures on them, so you can always see inside while orbiting.
  const indoor = useMemo(() => isIndoor(spec.objects), [spec]);
  // Measured from a photo: keep the photo's viewpoint (no auto-orbit) and no helper grid.
  const photo = useMemo(() => spec.objects.some((o) => o.kind === 'mesh'), [spec]);
  const cutaway = useMemo(() => {
    if (!indoor) return [];
    const floors = spec.objects.filter((o) => o.kind === 'floor' || o.kind === 'wall');
    const cx = floors.reduce((a, o) => a + o.position[0], 0) / Math.max(1, floors.length);
    const cz = floors.reduce((a, o) => a + o.position[2], 0) / Math.max(1, floors.length);
    const byId = new Map(built.map((g) => [g.name, g]));
    const walls = spec.objects.filter((o) => o.kind === 'wall').map((w) => {
      const a = (w.rotation[1] ?? 0) * (Math.PI / 180);
      // the wall's thin axis is its normal
      let nx = w.size[0] < w.size[2] ? Math.cos(a) : Math.sin(a);
      let nz = w.size[0] < w.size[2] ? -Math.sin(a) : Math.cos(a);
      if (nx * (w.position[0] - cx) + nz * (w.position[2] - cz) < 0) {
        nx = -nx;
        nz = -nz;
      }
      const span = Math.max(w.size[0], w.size[2]) / 2;
      const groups = [byId.get(w.id)].filter(Boolean) as THREE.Object3D[];
      for (const m of spec.objects) {
        if (!['window', 'door', 'picture', 'tv'].includes(m.kind)) continue;
        const dx = m.position[0] - w.position[0], dz = m.position[2] - w.position[2];
        const off = Math.abs(dx * nx + dz * nz);
        const along = Math.abs(dx * -nz + dz * nx);
        const g = byId.get(m.id);
        if (g && off < 0.6 && along <= span + 0.2) groups.push(g);
      }
      return { x: w.position[0], z: w.position[2], nx, nz, groups };
    });
    return walls;
  }, [indoor, spec, built]);

  // Indoors, if the model put the camera behind a wall, look in from the open side(s) instead.
  const roomView = useMemo(() => {
    if (!cutaway.length) return null;
    const cam = spec.camera.position;
    const blocked = cutaway.some((w) => (cam[0] - w.x) * w.nx + (cam[2] - w.z) * w.nz > 0.3);
    if (!blocked) return null;
    const pts = spec.objects.filter((o) => o.kind === 'floor' || o.kind === 'wall');
    const box = new THREE.Box3();
    pts.forEach((o) => {
      box.expandByPoint(new THREE.Vector3(o.position[0] - o.size[0] / 2, 0, o.position[2] - o.size[2] / 2));
      box.expandByPoint(new THREE.Vector3(o.position[0] + o.size[0] / 2, 0, o.position[2] + o.size[2] / 2));
    });
    const c = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3());
    let dx = 0, dz = 0;
    cutaway.forEach((w) => {
      dx -= w.nx;
      dz -= w.nz;
    });
    if (Math.hypot(dx, dz) < 0.3) {
      dx = 0.6;
      dz = 1;
    }
    const n = Math.hypot(dx, dz);
    const dist = Math.max(size.x, size.z) * 0.75 + 2.5;
    const wallH = Math.max(2.4, ...spec.objects.filter((o) => o.kind === 'wall').map((w) => w.size[1]));
    return {
      position: [c.x + (dx / n) * dist, wallH + 1.2, c.z + (dz / n) * dist] as [number, number, number],
      target: [c.x, 0.9, c.z] as [number, number, number],
    };
  }, [cutaway, spec]);

  const applyCutaway = useRef(() => {});
  applyCutaway.current = () => {
    if (cutaway.length) {
      const cam = camera.position;
      for (const w of cutaway) {
        const outside = (cam.x - w.x) * w.nx + (cam.z - w.z) * w.nz > 0.3;
        for (const g of w.groups) g.userData.cutaway = outside;
      }
    }
    built.forEach((g) => {
      if (g.userData.revealed) g.visible = !g.userData.cutaway && !g.userData.castHidden;
    });
  };


  useEffect(() => {
    const group = root.current;
    if (!group) return;
    group.clear();
    // Hierarchy: root > group (e.g. "castle", "jungle") > object > named parts. Actors can address any level by name.
    const groups = new Map<string, THREE.Group>();
    built.forEach((g) => {
      const name = (g.userData.group as string | null) || 'scene';
      let parent = groups.get(name);
      if (!parent) {
        parent = new THREE.Group();
        parent.name = `group:${name}`;
        parent.userData = { group: name };
        groups.set(name, parent);
        group.add(parent);
      }
      parent.add(g);
    });
    scene.background = new THREE.Color(spec.background || '#1b1d22');
    scene.fog = spec.fog && spec.fog > 0 ? new THREE.FogExp2(spec.background || '#9fc3e0', spec.fog) : null;
    const view = roomView ?? { position: spec.camera.position, target: spec.camera.target };
    if ((camera as THREE.PerspectiveCamera).isPerspectiveCamera) {
      (camera as THREE.PerspectiveCamera).fov = roomView ? 50 : spec.camera.fov ?? 50;
      camera.updateProjectionMatrix();
    }
    camera.position.set(...view.position);
    controls.current?.target.set(...view.target);
    camera.lookAt(...view.target);
    controls.current?.update();
    const n = Math.max(1, built.length);
    anim.current = instantRef.current
      ? { start: performance.now() / 1000 - 1, step: 0, dur: 0.01, done: false, presenting: false }
      : { start: performance.now() / 1000, step: Math.min(0.3, 5 / n), dur: 0.45, done: false, presenting: false };
    if (controls.current) controls.current.autoRotate = false;
    return () => {
      built.forEach((g) => g.traverse((c) => {
        const m = c as THREE.Mesh;
        if (m.isMesh) {
          m.geometry.dispose();
          (Array.isArray(m.material) ? m.material : [m.material]).forEach((mm) => mm.dispose());
        }
      }));
    };
  }, [built, spec, scene, camera, roomView]);

  useFrame((_, delta) => {
    if (!capturing.current) {
      applyCutaway.current();
      stage?.tick(Math.min(delta, 0.1));
      // preview the script's camera move in the view
      if (stage?.previewShot && stage.plan && stage.cameraMove !== 'static') {
        const cam = camera as THREE.PerspectiveCamera;
        const base = { position: new THREE.Vector3(...spec.camera.position), target: new THREE.Vector3(...spec.camera.target), fov: spec.camera.fov ?? 50 };
        const c = stage.cameraAt(stage.time, base, cam.aspect);
        cam.position.copy(c.position);
        cam.fov = c.fov;
        cam.lookAt(c.target);
        cam.updateProjectionMatrix();
        if (controls.current) {
          controls.current.autoRotate = false;
          controls.current.target.copy(c.target);
        }
      }
    }
    const a = anim.current;
    if (a.done || capturing.current) return;
    const t = performance.now() / 1000 - a.start;
    let finished = true;
    built.forEach((g, i) => {
      const local = (t - i * a.step) / a.dur;
      if (local <= 0) {
        finished = false;
        return;
      }
      const k = Math.min(1, local);
      if (k < 1) finished = false;
      g.visible = !g.userData.cutaway && !g.userData.castHidden;
      g.userData.revealed = true;
      if (g.userData.kind === 'terrain') return;
      g.scale.setScalar(Math.max(0.001, easeOutBack(k)));
      g.position.y = g.userData.finalY + (1 - Math.min(1, k * 1.4)) * 0.8;
    });
    if (finished) {
      a.done = true;
      a.presenting = true;
      if (controls.current) controls.current.autoRotate = !photo; // "Present": slow orbit until the user drags
      onBuilt();
    }
  });

  // Expose capture functions to the parent.
  useEffect(() => {
    const toBlob = (type: string, q?: number) =>
      new Promise<Blob>((res, rej) => gl.domElement.toBlob((b) => (b ? res(b) : rej(new Error('Canvas capture failed'))), type, q));

    handleRef.current = {
      snapshot: async () => {
        // Hide the helper grid so it doesn't end up in the image (it makes renders read as a miniature).
        const hidden: THREE.Object3D[] = [];
        scene.traverse((o) => {
          if ((o as THREE.GridHelper).isLineSegments && o.visible) {
            o.visible = false;
            hidden.push(o);
          }
        });
        try {
          gl.render(scene, camera);
          return await toBlob('image/png');
        } finally {
          hidden.forEach((o) => (o.visible = true));
        }
      },
      viewPose: () => {
        const cam = camera as THREE.PerspectiveCamera;
        const target = controls.current ? controls.current.target.clone() : new THREE.Vector3(...spec.camera.target);
        const r = (v: THREE.Vector3) => v.toArray().map((x) => Math.round(x * 1000) / 1000) as [number, number, number];
        return { position: r(cam.position), target: r(target), fov: Math.round((cam.fov ?? 50) * 10) / 10 };
      },
      setView: (pose) => {
        const cam = camera as THREE.PerspectiveCamera;
        cam.position.copy(pose.position);
        if (pose.fov) cam.fov = pose.fov;
        cam.lookAt(pose.target);
        cam.updateProjectionMatrix();
        if (controls.current) {
          controls.current.autoRotate = false;
          controls.current.target.copy(pose.target);
          controls.current.update();
        }
      },
      photoView: () => {
        const c = controls.current;
        if (c) {
          c.autoRotate = false;
          c.target.set(...spec.camera.target);
        }
        if ((camera as THREE.PerspectiveCamera).isPerspectiveCamera) {
          (camera as THREE.PerspectiveCamera).fov = spec.camera.fov ?? 50;
          camera.updateProjectionMatrix();
        }
        camera.position.set(...spec.camera.position);
        camera.lookAt(...spec.camera.target);
        c?.update();
      },
      eyeLevel: () => {
        const group = root.current;
        if (!group) return;
        if (world.hasTerrain) {
          // Outdoors: stand on the ground at eye height (1.7 m), same bearing as now, looking at the subject.
          const target = controls.current ? controls.current.target.clone() : new THREE.Vector3(...spec.camera.target);
          const flat = camera.position.clone().sub(target).setY(0);
          if (flat.lengthSq() < 1) flat.set(0, 0, 1);
          const dist = Math.max(8, flat.length());
          const p = target.clone().add(flat.normalize().multiplyScalar(dist));
          p.y = world.heightAt(p.x, p.z) + 1.7;
          if (controls.current) {
            controls.current.autoRotate = false;
          }
          if ((camera as THREE.PerspectiveCamera).isPerspectiveCamera) {
            (camera as THREE.PerspectiveCamera).fov = 60;
            camera.updateProjectionMatrix();
          }
          camera.position.copy(p);
          camera.lookAt(target);
          controls.current?.update();
          gl.render(scene, camera);
          return;
        }
        // Use walls/floor to find the room; fall back to everything.
        const roomBox = new THREE.Box3();
        built.forEach((g) => {
          if (['wall', 'floor'].includes(g.userData.kind)) roomBox.expandByObject(g);
        });
        const box = roomBox.isEmpty() ? new THREE.Box3().setFromObject(group) : roomBox;
        if (box.isEmpty()) return;
        const height = Math.max(2.4, box.max.y);
        if (!group.getObjectByName('__auto_ceiling') && !built.some((g) => g.userData.kind === 'ceiling')) {
          const size = box.getSize(new THREE.Vector3());
          const ceil = new THREE.Mesh(
            new THREE.BoxGeometry(size.x, 0.05, size.z),
            new THREE.MeshStandardMaterial({ color: '#f2efe9', roughness: 0.95 }),
          );
          ceil.name = '__auto_ceiling';
          ceil.userData.kind = 'ceiling';
          ceil.position.set((box.min.x + box.max.x) / 2, height + 0.025, (box.min.z + box.max.z) / 2);
          ceil.receiveShadow = true;
          group.add(ceil);
        }
        // Stand just inside the open (front, +z) side at eye level, looking at the back wall.
        const cx = (box.min.x + box.max.x) / 2;
        const cam = new THREE.Vector3(cx, 1.5, box.max.z + 0.05);
        const target = new THREE.Vector3(cx, 1.25, box.min.z);
        const c = controls.current;
        if (c) {
          c.autoRotate = false;
          c.target.copy(target);
        }
        if ((camera as THREE.PerspectiveCamera).isPerspectiveCamera) {
          (camera as THREE.PerspectiveCamera).fov = 72; // roughly a 24 mm lens: what a real-estate photographer uses
          camera.updateProjectionMatrix();
        }
        camera.position.copy(cam);
        camera.lookAt(target);
        c?.update();
        applyCutaway.current();
        gl.render(scene, camera);
      },
      depthPass: async () => {
        const group = root.current;
        const box = group ? new THREE.Box3().setFromObject(group) : new THREE.Box3();
        // Tight near/far around the scene gives the depth map its full contrast.
        let near = Infinity;
        let far = 0;
        const view = camera.matrixWorldInverse;
        camera.updateMatrixWorld();
        for (const x of [box.min.x, box.max.x]) for (const y of [box.min.y, box.max.y]) for (const z of [box.min.z, box.max.z]) {
          const d = -new THREE.Vector3(x, y, z).applyMatrix4(view).z;
          near = Math.min(near, d);
          far = Math.max(far, d);
        }
        near = Math.max(0.01, near);
        if (!(far > near)) far = near + 10;
        const material = new THREE.ShaderMaterial({
          uniforms: { uNear: { value: near }, uFar: { value: far } },
          vertexShader: 'varying float vZ; void main(){ vec4 mv = modelViewMatrix * vec4(position,1.0); vZ = -mv.z; gl_Position = projectionMatrix * mv; }',
          fragmentShader: 'uniform float uNear; uniform float uFar; varying float vZ; void main(){ float d = clamp((vZ-uNear)/(uFar-uNear),0.0,1.0); gl_FragColor = vec4(vec3(1.0-d),1.0); }',
        });
        const hidden: THREE.Object3D[] = [];
        scene.traverse((o) => {
          if ((o as THREE.GridHelper).isLineSegments && o.visible) {
            o.visible = false;
            hidden.push(o);
          }
        });
        const bg = scene.background;
        scene.background = new THREE.Color('#000000');
        scene.overrideMaterial = material;
        try {
          gl.render(scene, camera);
          return await toBlob('image/png');
        } finally {
          scene.overrideMaterial = null;
          scene.background = bg;
          hidden.forEach((o) => (o.visible = true));
          material.dispose();
          gl.render(scene, camera);
        }
      },
      renderView: async (w, h) => {
        const cam = camera as THREE.PerspectiveCamera;
        capturing.current = true;
        const c = controls.current;
        const wasAuto = c?.autoRotate ?? false;
        if (c) c.autoRotate = false;
        // Finish the build animation so every object is at full size and in place.
        built.forEach((g) => {
          g.userData.revealed = true;
          if (g.userData.kind !== 'terrain') {
            g.scale.setScalar(1);
            g.position.y = g.userData.finalY;
          }
        });
        // let the next frame finish the animation normally (that also reports "built")
        if (!anim.current.done) anim.current.start = -1e6;
        const saved = { pos: cam.position.clone(), fov: cam.fov, aspect: cam.aspect, target: c ? c.target.clone() : null };
        const savedSize = gl.getSize(new THREE.Vector2());
        const savedRatio = gl.getPixelRatio();
        try {
          cam.position.set(...spec.camera.position);
          cam.fov = spec.camera.fov ?? 50;
          cam.aspect = w / h;
          cam.updateProjectionMatrix();
          cam.lookAt(...spec.camera.target);
          cam.updateMatrixWorld();
          applyCutaway.current();
          gl.setPixelRatio(1);
          gl.setSize(w, h, false);
          await meshesReady();
          const image = await handleRef.current!.snapshot();
          const depth = await handleRef.current!.depthPass();
          return { image, depth };
        } finally {
          gl.setPixelRatio(savedRatio);
          gl.setSize(savedSize.x, savedSize.y, false);
          cam.position.copy(saved.pos);
          cam.fov = saved.fov;
          cam.aspect = saved.aspect;
          cam.updateProjectionMatrix();
          if (c && saved.target) {
            c.target.copy(saved.target);
            c.autoRotate = wasAuto;
            c.update();
          } else if (saved.target) cam.lookAt(saved.target);
          capturing.current = false;
          applyCutaway.current();
        }
      },
      recordStage: async (o) => {
        const cam = camera as THREE.PerspectiveCamera;
        capturing.current = true;
        const c = controls.current;
        const wasAuto = c?.autoRotate ?? false;
        if (c) c.autoRotate = false;
        o.stage.playing = false;
        const saved = { pos: cam.position.clone(), quat: cam.quaternion.clone(), fov: cam.fov, aspect: cam.aspect };
        const savedSize = gl.getSize(new THREE.Vector2());
        const savedRatio = gl.getPixelRatio();
        const bg = scene.background;
        const hidden: THREE.Object3D[] = [];
        scene.traverse((x) => {
          if ((x as THREE.GridHelper).isLineSegments && x.visible) {
            x.visible = false;
            hidden.push(x);
          }
        });
        const pose = document.createElement('canvas');
        pose.width = o.width;
        pose.height = o.height;
        const ctx = pose.getContext('2d')!;
        const blobOf = (cv: HTMLCanvasElement) =>
          new Promise<Blob>((res, rej) => cv.toBlob((b) => (b ? res(b) : rej(new Error('Capture failed'))), 'image/jpeg', 0.92));
        try {
          if (o.sceneCamera) {
            cam.position.set(...spec.camera.position);
            cam.fov = spec.camera.fov ?? 50;
            cam.lookAt(...spec.camera.target);
          }
          cam.aspect = o.width / o.height;
          cam.updateProjectionMatrix();
          cam.updateMatrixWorld();
          const moving = o.stage.cameraMove !== 'static';
          const base = {
            position: cam.position.clone(),
            target: o.sceneCamera ? new THREE.Vector3(...spec.camera.target) : cam.getWorldDirection(new THREE.Vector3()).multiplyScalar(5).add(cam.position),
            fov: cam.fov,
          };
          const placeCamera = (t: number) => {
            if (!moving) return;
            const c = o.stage.cameraAt(t, base, o.width / o.height);
            cam.position.copy(c.position);
            cam.fov = c.fov;
            cam.lookAt(c.target);
            cam.updateProjectionMatrix();
            cam.updateMatrixWorld();
          };
          if (o.frameActors && !moving) {
            // same spot, narrower lens: everything the actors do (whole clip) fills about 3/4 of the picture height
            const ab = o.stage.actionBounds();
            if (!ab.isEmpty()) {
              const centre = ab.getCenter(new THREE.Vector3());
              cam.lookAt(centre);
              cam.updateMatrixWorld();
              const inv = cam.matrixWorldInverse;
              let ty = 0, tx = 0;
              for (const x of [ab.min.x, ab.max.x]) for (const y of [ab.min.y, ab.max.y]) for (const z of [ab.min.z, ab.max.z]) {
                const v = new THREE.Vector3(x, y, z).applyMatrix4(inv);
                const d = Math.max(0.1, -v.z);
                ty = Math.max(ty, Math.abs(v.y) / d);
                tx = Math.max(tx, Math.abs(v.x) / d);
              }
              const need = Math.max(ty, tx / cam.aspect) * 1.25;
              const fov = (2 * Math.atan(need) * 180) / Math.PI;
              cam.fov = Math.max(18, Math.min(cam.fov, fov));
              cam.updateProjectionMatrix();
              cam.updateMatrixWorld();
            }
          }
          applyCutaway.current();
          gl.setPixelRatio(1);
          gl.setSize(o.width, o.height, false);
          await meshesReady();
          // one depth range for the whole clip (no flicker): the scene's extent seen from this camera
          const box = new THREE.Box3().setFromObject(root.current ?? scene);
          box.union(new THREE.Box3().setFromObject(o.stage.group));
          // one depth range per shot (no flicker within a shot; a cut may change it): the scene's extent as seen
          const shotOf = (t: number) => (o.stage.shots.length ? o.stage.shotAt(t) : 0);
          const ranges = new Map<number, [number, number]>();
          const times = moving ? Array.from({ length: 41 }, (_, k) => (k / 40) * (o.frames - 1) / o.fps) : [0];
          for (const tt of times) {
            placeCamera(tt);
            const r = ranges.get(shotOf(tt)) ?? [Infinity, 0];
            for (const x of [box.min.x, box.max.x]) for (const y of [box.min.y, box.max.y]) for (const z of [box.min.z, box.max.z]) {
              const d = -new THREE.Vector3(x, y, z).applyMatrix4(cam.matrixWorldInverse).z;
              r[0] = Math.min(r[0], d);
              r[1] = Math.max(r[1], d);
            }
            ranges.set(shotOf(tt), r);
          }
          for (const [k, r] of ranges) {
            const n = Math.max(0.05, r[0]);
            ranges.set(k, [n, Math.min(Math.max(r[1], n + 1), n + 40)]);
          }
          const [near, far] = ranges.get(0) ?? [0.05, 40];
          const depthMat = new THREE.ShaderMaterial({
            uniforms: { uNear: { value: near }, uFar: { value: far } },
            vertexShader: 'varying float vZ; void main(){ vec4 mv = modelViewMatrix * vec4(position,1.0); vZ = -mv.z; gl_Position = projectionMatrix * mv; }',
            fragmentShader: 'uniform float uNear; uniform float uFar; varying float vZ; void main(){ float d = clamp((vZ-uNear)/(uFar-uNear),0.0,1.0); gl_FragColor = vec4(vec3(pow(1.0-d,1.4)),1.0); }',
            side: THREE.DoubleSide,
          });
          if (o.kinds.includes('beauty') || o.kinds.includes('grey')) {
            // the empty set (actors hidden, props kept) from the opening camera: the source of the "place" picture,
            // so the photo of the place has no people in it to compete with the character sheets
            o.stage.setTime(0);
            placeCamera(0);
            applyCutaway.current();
            const actors = o.stage.group.children.filter((c) => c.userData.actor && c.visible);
            actors.forEach((c) => (c.visible = false));
            try {
              scene.background = bg;
              gl.render(scene, cam);
              await o.onFrame('set', 0, await toBlob('image/jpeg', 0.92));
              scene.background = new THREE.Color('#000000');
              scene.overrideMaterial = depthMat;
              gl.render(scene, cam);
              await o.onFrame('setdepth', 0, await toBlob('image/jpeg', 0.92));
            } finally {
              scene.overrideMaterial = null;
              scene.background = bg;
              actors.forEach((c) => (c.visible = true));
            }
          }
          for (let i = 0; i < o.frames; i++) {
            if (o.cancelled?.()) throw new Error('Stopped');
            o.stage.setTime(i / o.fps);
            placeCamera(i / o.fps);
            const rg = ranges.get(shotOf(i / o.fps));
            if (rg) {
              depthMat.uniforms.uNear.value = rg[0];
              depthMat.uniforms.uFar.value = rg[1];
            }
            applyCutaway.current();
            if (o.kinds.includes('beauty')) {
              scene.background = bg;
              gl.render(scene, cam);
              await o.onFrame('beauty', i, await toBlob('image/jpeg', 0.92));
            }
            if (o.kinds.includes('grey')) {
              // the "workbench" guide: flat grey set, each actor in its own colour
              scene.background = new THREE.Color('#9e9e9e');
              const undo = o.stage.guideLook(scene);
              gl.render(scene, cam);
              undo();
              scene.background = bg;
              await o.onFrame('grey', i, await toBlob('image/jpeg', 0.92));
            }
            if (o.kinds.includes('depth')) {
              scene.background = new THREE.Color('#000000');
              scene.overrideMaterial = depthMat;
              gl.render(scene, cam);
              scene.overrideMaterial = null;
              scene.background = bg;
              await o.onFrame('depth', i, await toBlob('image/jpeg', 0.92));
            }
            if (o.kinds.includes('pose')) {
              drawPose(ctx, o.stage.keypoints(), cam, o.width, o.height);
              await o.onFrame('pose', i, await blobOf(pose));
            }
          }
          depthMat.dispose();
        } finally {
          scene.overrideMaterial = null;
          scene.background = bg;
          hidden.forEach((x) => (x.visible = true));
          gl.setPixelRatio(savedRatio);
          gl.setSize(savedSize.x, savedSize.y, false);
          cam.position.copy(saved.pos);
          cam.quaternion.copy(saved.quat);
          cam.fov = saved.fov;
          cam.aspect = saved.aspect;
          cam.updateProjectionMatrix();
          if (c) {
            c.autoRotate = wasAuto;
            c.update();
          }
          capturing.current = false;
          applyCutaway.current();
        }
      },
      captureTurntable: async (frames, onProgress) => {
        capturing.current = true;
        const c = controls.current;
        const wasAuto = c?.autoRotate ?? false;
        if (c) c.autoRotate = false;
        const target = c ? c.target.clone() : new THREE.Vector3(...spec.camera.target);
        const saved = camera.position.clone();
        const offset = saved.clone().sub(target);
        const radius = Math.hypot(offset.x, offset.z);
        const startAngle = Math.atan2(offset.z, offset.x);
        const out: Blob[] = [];
        try {
          for (let i = 0; i < frames; i++) {
            const a = startAngle + (i / frames) * Math.PI * 2;
            camera.position.set(target.x + radius * Math.cos(a), saved.y, target.z + radius * Math.sin(a));
            camera.lookAt(target);
            gl.render(scene, camera);
            out.push(await toBlob('image/jpeg', 0.9));
            onProgress?.(i + 1);
          }
        } finally {
          camera.position.copy(saved);
          camera.lookAt(target);
          if (c) {
            c.autoRotate = wasAuto;
            c.update();
          }
          capturing.current = false;
        }
        return out;
      },
    };
  }, [gl, scene, camera, handleRef, spec, world, built]);

  const shadowR = Math.max(12, world.extent * 1.1);
  // Indoor rooms: a soft sky/bounce fill and a ceiling light so walls don't block all the light.
  const room = useMemo(() => {
    if (!indoor) return null;
    const box = new THREE.Box3();
    spec.objects.filter((o) => o.kind === 'floor' || o.kind === 'wall').forEach((o) => {
      box.expandByPoint(new THREE.Vector3(o.position[0] - o.size[0] / 2, 0, o.position[2] - o.size[2] / 2));
      box.expandByPoint(new THREE.Vector3(o.position[0] + o.size[0] / 2, 0, o.position[2] + o.size[2] / 2));
    });
    const top = Math.max(2.4, ...spec.objects.filter((o) => o.kind === 'wall').map((w) => w.size[1]));
    const c = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3());
    return { c, top, area: Math.max(4, size.x * size.z) };
  }, [indoor, spec]);
  const hasFill = spec.lights.some((l) => l.type === 'hemisphere');
  return (
    <>
      {spec.lights.map((l, i) => {
        switch (l.type) {
          case 'ambient':
            return <ambientLight key={i} color={l.color} intensity={Math.max(l.intensity, indoor ? 0.5 : 0.3)} />;
          case 'hemisphere':
            return <hemisphereLight key={i} color={l.color} groundColor="#444444" intensity={l.intensity} />;
          case 'point':
            return <pointLight key={i} color={l.color} intensity={l.intensity * 5} position={l.position} distance={20} decay={2} />;
          default:
            return (
              <directionalLight
                key={i}
                color={l.color}
                intensity={l.intensity * 2}
                castShadow
                shadow-mapSize={[4096, 4096]}
                shadow-camera-left={-shadowR}
                shadow-camera-right={shadowR}
                shadow-camera-top={shadowR}
                shadow-camera-bottom={-shadowR}
                shadow-camera-far={shadowR * 6}
                position={sunPos(l.position, shadowR)}
                shadow-bias={-0.0005}
              />
            );
        }
      })}
      {room && !hasFill && <hemisphereLight color="#ffffff" groundColor="#b9a58c" intensity={0.9} />}
      {room && (
        <pointLight
          position={[room.c.x, room.top - 0.25, room.c.z]}
          color="#fff3e0"
          intensity={Math.min(60, 6 + room.area * 0.6)}
          distance={0}
          decay={2}
          castShadow
          shadow-mapSize={[1024, 1024]}
          shadow-bias={-0.002}
        />
      )}
      <group ref={root} />
      {!world.hasTerrain && !photo && <gridHelper args={[40, 40, '#3a3d45', '#2a2c33']} position={[0, -0.002, 0]} />}
      <OrbitControls
        ref={controls}
        makeDefault
        enableDamping
        autoRotateSpeed={1.2}
        onStart={() => {
          if (controls.current) controls.current.autoRotate = false;
        }}
      />
    </>
  );
}

// OpenPose body (COCO-18) colours and limbs, as ControlNet pose models expect them.
const POSE_COLORS = [[255, 0, 0], [255, 85, 0], [255, 170, 0], [255, 255, 0], [170, 255, 0], [85, 255, 0], [0, 255, 0],
  [0, 255, 85], [0, 255, 170], [0, 255, 255], [0, 170, 255], [0, 85, 255], [0, 0, 255], [85, 0, 255], [170, 0, 255],
  [255, 0, 255], [255, 0, 170], [255, 0, 85]];
const LIMBS = [[1, 2], [1, 5], [2, 3], [3, 4], [5, 6], [6, 7], [1, 8], [8, 9], [9, 10], [1, 11], [11, 12], [12, 13],
  [1, 0], [0, 14], [14, 16], [0, 15], [15, 17]];

function drawPose(ctx: CanvasRenderingContext2D, people: THREE.Vector3[][], cam: THREE.Camera, w: number, h: number) {
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, w, h);
  const stick = Math.max(2, Math.round(Math.min(w, h) / 130));
  // far people first so near ones draw on top
  const proj = people.map((pts) => pts.map((p) => {
    const v = p.clone().project(cam);
    return { x: (v.x * 0.5 + 0.5) * w, y: (1 - (v.y * 0.5 + 0.5)) * h, ok: v.z > -1 && v.z < 1, z: v.z };
  }));
  proj.sort((a, b) => b[1].z - a[1].z);
  for (const pts of proj) {
    ctx.globalAlpha = 0.6;
    LIMBS.forEach(([a, b], i) => {
      const p = pts[a], q = pts[b];
      if (!p.ok || !q.ok) return;
      const [r, g, bl] = POSE_COLORS[i];
      ctx.strokeStyle = `rgb(${r},${g},${bl})`;
      ctx.lineWidth = stick * 2;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(p.x, p.y);
      ctx.lineTo(q.x, q.y);
      ctx.stroke();
    });
    ctx.globalAlpha = 1;
    pts.forEach((p, i) => {
      if (!p.ok) return;
      const [r, g, bl] = POSE_COLORS[i];
      ctx.fillStyle = `rgb(${r},${g},${bl})`;
      ctx.beginPath();
      ctx.arc(p.x, p.y, stick, 0, Math.PI * 2);
      ctx.fill();
    });
  }
}
