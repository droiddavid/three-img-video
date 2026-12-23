import * as THREE from 'three';

/** A vehicle of the cast: a grey body, a cabin and four wheels, its front towards +z (the way it drives). Size is
 * width, height, length. Long ones (buses, trucks) get a full-height box; two-wheelers a thin one. */
export function makeVehicle(size: [number, number, number], tint: string): THREE.Group {
  const [w, h, l] = size;
  const g = new THREE.Group();
  const mat = new THREE.MeshStandardMaterial({ color: tint, roughness: 0.6 });
  const dark = new THREE.MeshStandardMaterial({ color: '#3a3a3a', roughness: 0.9 });
  const wheelR = Math.min(0.55, Math.max(0.12, h * 0.22));
  const add = (geo: THREE.BufferGeometry, m: THREE.Material, x: number, y: number, z: number) => {
    const mesh = new THREE.Mesh(geo, m);
    mesh.position.set(x, y, z);
    mesh.castShadow = true;
    g.add(mesh);
    return mesh;
  };
  if (w < 1.0) {
    // bike / motorbike: a thin body between two wheels
    add(new THREE.BoxGeometry(w * 0.4, h * 0.45, l * 0.7), mat, 0, wheelR + h * 0.2, 0);
    for (const z of [-l * 0.36, l * 0.36]) add(new THREE.CylinderGeometry(wheelR, wheelR, 0.1, 18).rotateZ(Math.PI / 2), dark, 0, wheelR, z);
    return g;
  }
  const tall = l > 6.5 || h > 2.3; // bus, truck, van: one box
  const bodyH = tall ? h - wheelR * 0.6 : h * 0.5;
  add(new THREE.BoxGeometry(w, bodyH, l), mat, 0, wheelR * 0.6 + bodyH / 2, 0);
  if (!tall) add(new THREE.BoxGeometry(w * 0.9, h - wheelR * 0.6 - bodyH, l * 0.5), mat, 0, wheelR * 0.6 + bodyH + (h - wheelR * 0.6 - bodyH) / 2, -l * 0.05);
  const axles = l > 8 ? [-l * 0.32, l * 0.3] : [-l * 0.33, l * 0.33];
  for (const z of axles) for (const x of [-w / 2 + 0.05, w / 2 - 0.05]) {
    add(new THREE.CylinderGeometry(wheelR, wheelR, 0.25, 20).rotateZ(Math.PI / 2), dark, x, wheelR, z);
  }
  return g;
}
