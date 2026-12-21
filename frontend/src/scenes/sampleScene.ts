import type { SceneSpec } from '../types/scene';

/** Shown on first load so the viewer works before Ollama is involved. */
export const sampleScene: SceneSpec = {
  title: 'Sample: three-wall living room',
  plan: [
    'Room 5 m wide by 4 m deep, walls 2.8 m high',
    'Back wall at z = -2, side walls at x = ±2.5, front left open',
    'Sofa against the back wall facing the open side',
    'One window centred on the left wall',
    'Rug, coffee table, lamp and plant to finish',
  ],
  background: '#1b1d22',
  camera: { position: [0, 2.6, 7], target: [0, 1, 0] },
  lights: [
    { type: 'ambient', color: '#ffffff', intensity: 0.45, position: [0, 0, 0] },
    { type: 'directional', color: '#fff4e0', intensity: 1.3, position: [4, 8, 6] },
  ],
  objects: [
    { id: 'floor', kind: 'floor', label: 'Floor', position: [0, 0, 0], rotation: [0, 0, 0], size: [5, 0.05, 4], color: '#9c7550' },
    { id: 'wall_back', kind: 'wall', label: 'Back wall', position: [0, 0, -2], rotation: [0, 0, 0], size: [5, 2.8, 0.15], color: '#e6dfd2' },
    { id: 'wall_left', kind: 'wall', label: 'Left wall', position: [-2.5, 0, 0], rotation: [0, 90, 0], size: [4, 2.8, 0.15], color: '#e6dfd2' },
    { id: 'wall_right', kind: 'wall', label: 'Right wall', position: [2.5, 0, 0], rotation: [0, 90, 0], size: [4, 2.8, 0.15], color: '#e6dfd2' },
    { id: 'window', kind: 'window', label: 'Window', position: [-2.4, 0.9, 0], rotation: [0, 90, 0], size: [1.4, 1.2, 0.1], color: '#f4f4f4' },
    { id: 'rug', kind: 'rug', label: 'Rug', position: [0, 0.03, -0.3], rotation: [0, 0, 0], size: [2.6, 0.02, 1.8], color: '#7a3b3b' },
    { id: 'sofa', kind: 'sofa', label: 'Sofa', position: [0, 0.03, -1.4], rotation: [0, 0, 0], size: [2.2, 0.85, 0.95], color: '#3f5a7a', secondary_color: '#56769c' },
    { id: 'table', kind: 'table', label: 'Coffee table', position: [0, 0.03, 0], rotation: [0, 0, 0], size: [1.1, 0.42, 0.6], color: '#5b3d26' },
    { id: 'lamp', kind: 'lamp', label: 'Floor lamp', position: [1.8, 0.03, -1.5], rotation: [0, 0, 0], size: [0.45, 1.6, 0.45], color: '#2b2b2b', secondary_color: '#f5e6c8' },
    { id: 'plant', kind: 'plant', label: 'Plant', position: [-1.9, 0.03, -1.5], rotation: [0, 0, 0], size: [0.5, 1.1, 0.5], color: '#b5651d' },
  ],
};
