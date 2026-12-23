export type Vec3 = [number, number, number];

export type ObjectKind =
  | 'floor' | 'wall' | 'window' | 'door' | 'ceiling'
  | 'sofa' | 'chair' | 'table' | 'bed' | 'shelf' | 'cabinet' | 'lamp' | 'plant' | 'rug' | 'picture' | 'tv'
  | 'terrain' | 'water' | 'rock' | 'tree' | 'bush' | 'forest' | 'path'
  | 'castle' | 'keep' | 'tower' | 'castle_wall' | 'gatehouse' | 'house'
  | 'road' | 'shelter' | 'vehicle'
  | 'box' | 'sphere' | 'cylinder' | 'cone' | 'torus' | 'plane'
  | 'mesh';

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
  /** Logical group ("castle", "jungle"); the scene graph is root > group > object > parts. */
  group?: string | null;
  /** Id of a terrain: y is then height above its surface. */
  on?: string | null;
  /** "wall" or "ceiling" to hang it there; otherwise it rests on whatever is beneath it. */
  attach?: string | null;
  count?: number | null;
  style?: string | null;
  seed?: number | null;
  /** Surface look: matte, glossy, metal, glass, emissive, fabric, wood, stone, plastic, water. */
  material?: string | null;
  /** Repeat the object in a row: repeat_count copies, each repeat_step further (local axes, metres). */
  repeat_count?: number | null;
  repeat_step?: Vec3 | null;
  /** kind "mesh" (measured from a photo): binary mesh file, photo crop texture, and what the file holds. */
  mesh_url?: string | null;
  texture_url?: string | null;
  mesh_info?: { vertices: number; indices: number; uv: boolean; color: boolean; alpha?: boolean } | null;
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
  fog?: number;
  camera: { position: Vec3; target: Vec3; fov?: number };
  lights: SceneLight[];
  objects: SceneObject[];
}

export interface SceneRecord {
  id: string;
  prompt: string;
  instructions: string;
  model: string;
  image_count: number;
  /** Pass 1 of the image flow: what the model saw in the reference image(s). */
  image_description?: string;
  elapsed_s: number;
  scene: SceneSpec;
  /** "photo3d" when the scene was measured from a photo instead of designed by the language model. */
  source?: string;
  photo3d?: { found: { id: string; label: string; score: number }[]; structure: string[]; notes: string[]; full3d: { id: string }[] };
}

export type Stage = 'idle' | 'conceiving' | 'drawing' | 'presenting' | 'error';

/** One round of check-and-correct: the render, how it scored against the target, and what the model changed. */
export interface RefineRound {
  round: number;
  score: number;
  critique: { score: number; matches: string[]; differences: string[]; actions: string[] };
  measured: { layout: number; edges: number; colour: number; overall: number; depth: number | null };
  depth_notes: string;
  depth_used: boolean;
  scene: SceneSpec | null;
  elapsed_s: number;
}
