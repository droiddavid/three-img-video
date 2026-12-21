import { useEffect, useMemo, useRef, type ComponentRef, type RefObject } from 'react';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import * as THREE from 'three';
import { buildObject, makeWorld } from '../three/builders';
import type { SceneSpec } from '../types/scene';

export interface SceneHandle {
  /** Current view as a PNG blob. */
  snapshot: () => Promise<Blob>;
  /** Same view as a depth map (near = white, far = black), for a depth ControlNet. */
  depthPass: () => Promise<Blob>;
  /** Move the camera inside the room at eye level (and close the top with a ceiling) so captures read as a real interior. */
  eyeLevel: () => void;
  /** Orbit the camera once around the target and return JPEG frames. */
  captureTurntable: (frames: number, onProgress?: (i: number) => void) => Promise<Blob[]>;
}

interface Props {
  spec: SceneSpec;
  /** Changes every time a new scene should be built (so the same spec can be rebuilt). */
  buildKey: number;
  imageUrls: string[];
  handleRef: RefObject<SceneHandle | null>;
  onBuilt: () => void;
}

export default function SceneView({ spec, buildKey, imageUrls, handleRef, onBuilt }: Props) {
  return (
    <Canvas shadows camera={{ fov: 50, near: 0.05, far: 2000 }} gl={{ preserveDrawingBuffer: true, antialias: true }} dpr={[1, 2]}>
      <SceneContent spec={spec} buildKey={buildKey} imageUrls={imageUrls} handleRef={handleRef} onBuilt={onBuilt} />
    </Canvas>
  );
}

/** Keep the sun's direction but move it far enough out that its shadow box covers the whole scene. */
function sunPos(p: [number, number, number], r: number): [number, number, number] {
  const v = new THREE.Vector3(...p);
  if (v.lengthSq() < 1e-6) v.set(4, 8, 6);
  v.normalize().multiplyScalar(Math.max(r * 2, 15));
  return [v.x, v.y, v.z];
}

const easeOutBack = (t: number) => {
  const c1 = 1.70158;
  const c3 = c1 + 1;
  return 1 + c3 * Math.pow(t - 1, 3) + c1 * Math.pow(t - 1, 2);
};

function SceneContent({ spec, buildKey, imageUrls, handleRef, onBuilt }: Props) {
  const { gl, scene, camera } = useThree();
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
    return objs.map((o) => {
      const g = buildObject(o, tex, world, spec.objects);
      g.userData.finalY = g.position.y;
      g.scale.setScalar(o.kind === 'terrain' ? 1 : 0.001);
      g.visible = false;
      return g;
    });
    // buildKey forces a rebuild even if the spec object is unchanged
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [spec, textures, buildKey, world]);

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
    camera.position.set(...spec.camera.position);
    controls.current?.target.set(...spec.camera.target);
    camera.lookAt(...spec.camera.target);
    controls.current?.update();
    const n = Math.max(1, built.length);
    anim.current = { start: performance.now() / 1000, step: Math.min(0.3, 5 / n), dur: 0.45, done: false, presenting: false };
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
  }, [built, spec, scene, camera]);

  useFrame(() => {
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
      g.visible = true;
      if (g.userData.kind === 'terrain') return;
      g.scale.setScalar(Math.max(0.001, easeOutBack(k)));
      g.position.y = g.userData.finalY + (1 - Math.min(1, k * 1.4)) * 0.8;
    });
    if (finished) {
      a.done = true;
      a.presenting = true;
      if (controls.current) controls.current.autoRotate = true; // "Present": slow orbit until the user drags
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
  return (
    <>
      {spec.lights.map((l, i) => {
        switch (l.type) {
          case 'ambient':
            return <ambientLight key={i} color={l.color} intensity={l.intensity} />;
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
      <group ref={root} />
      {!world.hasTerrain && <gridHelper args={[40, 40, '#3a3d45', '#2a2c33']} position={[0, -0.002, 0]} />}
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
