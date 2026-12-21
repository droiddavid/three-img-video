import axios, { AxiosError } from 'axios';
import type { SceneRecord, SceneSpec } from '../types/scene';

const http = axios.create({ baseURL: '/api' });

export interface Status {
  ollama: { online: boolean; models: string[]; default_model: string; error?: string };
  comfyui: { online: boolean; url: string };
  minimax: { configured: boolean; model: string };
  ffmpeg: { available: boolean };
}

export interface MediaFile {
  name: string;
  url: string;
}

/** Pull FastAPI's {"detail": "..."} out of an error. */
export function errorText(e: unknown): string {
  const ax = e as AxiosError<{ detail?: unknown }>;
  const detail = ax?.response?.data?.detail;
  if (typeof detail === 'string') return detail;
  if (detail) return JSON.stringify(detail);
  if (ax?.response?.status === 500 || ax?.code === 'ERR_BAD_RESPONSE') return 'Backend error (is it running on :8002?)';
  return ax?.message ?? String(e);
}

export const api = {
  health: () => http.get<{ status: string }>('/health').then((r) => r.data),
  status: () => http.get<Status>('/status').then((r) => r.data),

  generateScene: (args: { prompt: string; instructions: string; model: string; images: File[]; currentScene?: SceneSpec | null }) => {
    const form = new FormData();
    form.append('prompt', args.prompt);
    form.append('instructions', args.instructions);
    form.append('model', args.model);
    if (args.currentScene) form.append('current_scene', JSON.stringify(args.currentScene));
    args.images.forEach((f) => form.append('images', f, f.name));
    return http.post<SceneRecord>('/scenes/generate', form, { timeout: 15 * 60_000 }).then((r) => r.data);
  },

  validate: (scene: SceneSpec) => http.post<SceneSpec>('/scenes/validate', scene).then((r) => r.data),

  saveSnapshot: (png: Blob) => {
    const form = new FormData();
    form.append('image', png, 'snapshot.png');
    return http.post<MediaFile>('/media/snapshot', form).then((r) => r.data);
  },

  turntable: (frames: Blob[], fps: number) => {
    const form = new FormData();
    frames.forEach((b, i) => form.append('frames', b, `${String(i + 1).padStart(5, '0')}.jpg`));
    form.append('fps', String(fps));
    return http.post<MediaFile & { frames: number }>('/video/turntable', form, { timeout: 10 * 60_000 }).then((r) => r.data);
  },

  minimaxCreate: (prompt: string, imageName: string | null, duration = 6, resolution = '768P') =>
    http.post<{ task_id: string }>('/minimax/video', { prompt, image_name: imageName, duration, resolution }).then((r) => r.data),

  minimaxStatus: (taskId: string) => http.get<{ status: string; url?: string }>(`/minimax/video/${taskId}`).then((r) => r.data),

  comfyuiRun: (workflow: unknown, imageName: string | null, prompt: string) =>
    http.post<{ outputs: MediaFile[] }>('/comfyui/run', { workflow, image_name: imageName, prompt }, { timeout: 20 * 60_000 }).then((r) => r.data),
};
