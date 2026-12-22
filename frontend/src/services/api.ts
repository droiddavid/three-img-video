import axios, { AxiosError } from 'axios';
import type { RefineRound, SceneRecord, SceneSpec } from '../types/scene';

const http = axios.create({ baseURL: '/api' });

export interface Status {
  ollama: { online: boolean; models: string[]; default_model: string; error?: string };
  comfyui: { online: boolean; url: string; configured_url?: string; error?: string | null };
  minimax: { configured: boolean; model: string };
  ffmpeg: { available: boolean };
}

export interface MediaFile {
  name: string;
  url: string;
}

export interface ComfyOptions {
  online: boolean;
  checkpoints: ModelInfo[];
  controlnets: ModelInfo[];
  error?: string;
}

export interface H3Options {
  available: boolean;
  unets: string[];
  unet: string | null;
  clip: string | null;
  video_vae: string | null;
  audio_vae: string | null;
  turbo_lora: string | null;
  prompt: string;
}

export interface H3StillRequest {
  image_name: string;
  layout_image_name?: string | null;
  labels: string[];
  extra: string;
  prompt?: string | null;
  unet?: string | null;
  turbo: boolean;
  megapixels: number;
}

/** family is guessed from the file name: sdxl, sd15, flux, sd3 or unknown. */
export interface GenerateImagesRequest {
  prompt: string;
  instructions?: string;
  count?: number;
  checkpoint?: string | null;
  aspect?: 'landscape' | 'square' | 'portrait';
  ai_prompt?: boolean;
  model?: string | null;
}

export interface GenerateImagesResult {
  prompt: string;
  checkpoint: string;
  checkpoints: string[];
  width: number;
  height: number;
  seed: number;
  notes: string[];
  outputs: MediaFile[];
}

export interface ModelInfo {
  name: string;
  family: string;
}

export interface PhotorealRequest {
  image_name: string;
  depth_name?: string | null;
  checkpoint: string;
  controlnet?: string | null;
  style: string;
  title: string;
  labels: string[];
  prompt?: string | null;
  negative?: string;
  denoise: number;
  control_strength: number;
  steps: number;
  cfg: number;
  seed?: number | null;
}

export interface JobProgress {
  phase: string;
  step?: string;
  detail?: string;
  pct?: number | null;
  tokens?: number;
  thinking_tokens?: number;
  elapsed_s?: number;
  tok_per_s?: number;
  gpu_pct?: number | null;
}

/** True when the request ended because the user pressed Stop. */
export function wasStopped(e: unknown): boolean {
  const ax = e as AxiosError;
  return ax?.code === 'ERR_CANCELED' || ax?.response?.status === 409;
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

  generateScene: (args: { prompt: string; instructions: string; model: string; images: File[]; currentScene?: SceneSpec | null; jobId?: string; signal?: AbortSignal }) => {
    const form = new FormData();
    form.append('prompt', args.prompt);
    form.append('instructions', args.instructions);
    form.append('model', args.model);
    if (args.currentScene) form.append('current_scene', JSON.stringify(args.currentScene));
    if (args.jobId) form.append('job_id', args.jobId);
    args.images.forEach((f) => form.append('images', f, f.name));
    return http.post<SceneRecord>('/scenes/generate', form, { timeout: 65 * 60_000, signal: args.signal }).then((r) => r.data);
  },

  sceneProgress: (jobId: string) => http.get<JobProgress>(`/jobs/${jobId}`).then((r) => r.data),

  /** Stop a running job (scene build, check & correct round, photo to 3D) right away. */
  cancelJob: (jobId: string) => http.post<{ stopped: boolean }>(`/jobs/${jobId}/cancel`).then((r) => r.data),

  /** Photo -> 3D measured from the photo (MoGe-2 + Grounding DINO + SAM 2, optional Hunyuan3D objects). */
  photo3d: (args: { image: File; prompt: string; model: string; full3d: boolean; full3dMax?: number; jobId: string; signal?: AbortSignal }) => {
    const form = new FormData();
    form.append('image', args.image, args.image.name);
    form.append('prompt', args.prompt);
    form.append('model', args.model);
    form.append('full3d', String(args.full3d));
    form.append('full3d_max', String(args.full3dMax ?? 6));
    form.append('job_id', args.jobId);
    return http.post<SceneRecord>('/photo3d', form, { timeout: 90 * 60_000, signal: args.signal }).then((r) => r.data);
  },

  photo3dCheck: () => http.get<Record<string, unknown>>('/photo3d/check', { timeout: 120_000 }).then((r) => r.data),

  /** One check-and-correct round: compare a render with the target image; with edit, also get the corrected scene. */
  refine: (args: {
    scene: SceneSpec; target: File; render: Blob; renderDepth?: Blob | null; prompt: string; instructions: string;
    imageDescription: string; model: string; round: number; edit: boolean; targetScore?: number; jobId?: string; signal?: AbortSignal;
  }) => {
    const form = new FormData();
    form.append('scene', JSON.stringify(args.scene));
    form.append('target', args.target, args.target.name);
    form.append('render', args.render, 'render.png');
    if (args.renderDepth) form.append('render_depth', args.renderDepth, 'render_depth.png');
    form.append('prompt', args.prompt);
    form.append('instructions', args.instructions);
    form.append('image_description', args.imageDescription);
    form.append('model', args.model);
    form.append('round_no', String(args.round));
    form.append('edit', String(args.edit));
    if (args.targetScore != null) form.append('target_score', String(args.targetScore));
    if (args.jobId) form.append('job_id', args.jobId);
    return http.post<RefineRound>('/scenes/refine', form, { timeout: 65 * 60_000, signal: args.signal }).then((r) => r.data);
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

  generateImages: (req: GenerateImagesRequest) =>
    http.post<GenerateImagesResult>('/comfyui/generate-images', req, { timeout: 40 * 60_000 }).then((r) => r.data),

  comfyuiOptions: () =>
    http.get<ComfyOptions>('/comfyui/options').then((r) => r.data),

  photoreal: (req: PhotorealRequest) =>
    http.post<{ prompt: string; seed: number; used_controlnet: boolean; notes: string[]; outputs: MediaFile[] }>('/comfyui/photoreal', req, { timeout: 20 * 60_000 }).then((r) => r.data),

  h3Options: () => http.get<H3Options>('/comfyui/h3-still/options').then((r) => r.data),

  h3Still: (req: H3StillRequest) =>
    http.post<{ prompt: string; width: number; height: number; unet: string; turbo: boolean; seed: number; outputs: MediaFile[] }>(
      '/comfyui/h3-still', req, { timeout: 40 * 60_000 }).then((r) => r.data),

  h3StillWorkflow: (req: H3StillRequest) => http.post<Record<string, unknown>>('/comfyui/h3-still/workflow', req).then((r) => r.data),

  comfyuiRun: (workflow: unknown, imageName: string | null, prompt: string) =>
    http.post<{ outputs: MediaFile[] }>('/comfyui/run', { workflow, image_name: imageName, prompt }, { timeout: 20 * 60_000 }).then((r) => r.data),
};
