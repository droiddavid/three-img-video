export type Vec3 = [number, number, number];

export type ObjectKind =
  | 'floor' | 'wall' | 'window' | 'door' | 'ceiling'
  | 'sofa' | 'chair' | 'table' | 'bed' | 'shelf' | 'cabinet' | 'lamp' | 'plant' | 'rug' | 'picture' | 'tv'
  | 'box' | 'sphere' | 'cylinder' | 'cone' | 'torus' | 'plane';

/** position = centre of the object's bottom face (metres, Y up). rotation in degrees. size = [w, h, d]. */
export interface SceneObject {
  id: string;
  kind: ObjectKind;
  label: string;
  position: Vec3;
  rotation: Vec3;
  size: Vec3;
  color: string;
  secondary_color?: string | null;
  image_index?: number | null;
}

export interface SceneLight {
  type: 'ambient' | 'directional' | 'point' | 'hemisphere';
  color: string;
  intensity: number;
  position: Vec3;
}

export interface SceneSpec {
  title: string;
  plan: string[];
  background: string;
  camera: { position: Vec3; target: Vec3 };
  lights: SceneLight[];
  objects: SceneObject[];
}

export interface SceneRecord {
  id: string;
  prompt: string;
  instructions: string;
  model: string;
  image_count: number;
  elapsed_s: number;
  scene: SceneSpec;
}

export type Stage = 'idle' | 'conceiving' | 'drawing' | 'presenting' | 'error';
