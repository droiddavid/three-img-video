import type { Script } from '../director/types';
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
  const where = ax?.config?.url ? ` (${ax.config.method?.toUpperCase() ?? ''} ${ax.config.url})` : '';
  if (!ax?.response && ax?.code === 'ERR_NETWORK') return `Could not reach the app's server${where}. Is the backend running on :8002?`;
  if (ax?.response && ax.response.status >= 500) {
    const data: unknown = ax.response.data;
    const body = typeof data === 'string' ? data.slice(0, 200) : '';
    return `The app's server had a problem${where}: ${ax.response.status} ${body || ax.response.statusText || ''}`.trim();
  }
  return ax?.message ?? String(e);
}

/** Lost connections between the page and the server (not errors the server reports) are tried again. Only for
 * requests that are safe to repeat. */
async function retrying<T>(run: () => Promise<T>, tries = 3): Promise<T> {
  for (let i = 1; ; i++) {
    try {
      return await run();
    } catch (e) {
      const ax = e as AxiosError<{ detail?: unknown }>;
      const lost = !ax?.response ? ax?.code !== 'ERR_CANCELED' && ax?.code !== 'ECONNABORTED'
        : ax.response.status >= 500 && !(ax.response.data && typeof ax.response.data === 'object' && 'detail' in ax.response.data);
      if (!lost || i >= tries) throw e;
      await new Promise((r) => setTimeout(r, 1000 * i));
    }
  }
}

export interface DirectorVideoOptions {
  online: boolean;
  available?: boolean;
  unet?: string | null;
  controlnet_patch?: string | null;
  controlnet_node?: boolean;
  load_video_node?: boolean;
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

  // ------------------------------------------------------------------ director
  directorPlan: (args: { instructions: string; objects: unknown[]; floor: unknown; camera: unknown; current?: Script | null; model?: string; maxSeconds?: number; focus?: { time: number; shot: number | null } | null; place?: string; jobId: string; signal?: AbortSignal }) =>
    http.post<{ script: Script; elapsed_s: number }>('/director/plan', {
      instructions: args.instructions, objects: args.objects, floor: args.floor, camera: args.camera,
      current: args.current ?? null, model: args.model || null, max_seconds: args.maxSeconds ?? 30, focus: args.focus ?? null, place: args.place ?? '', job_id: args.jobId,
    }, { timeout: 30 * 60_000, signal: args.signal }).then((r) => r.data),
  directorSaveScript: (sceneId: string, script: Script) => http.put(`/director/scripts/${sceneId}`, script).then((r) => r.data),
  directorLoadScript: (sceneId: string) => http.get<Script>(`/director/scripts/${sceneId}`).then((r) => r.data),
  directorNewRecording: (script: Script, fps: number, width: number, height: number) => {
    const form = new FormData();
    form.append('script', JSON.stringify(script));
    form.append('fps', String(fps));
    form.append('width', String(width));
    form.append('height', String(height));
    return http.post<{ id: string }>('/director/recordings', form).then((r) => r.data);
  },
  directorAddFrames: (id: string, kind: string, first: number, frames: Blob[]) => {
    const form = new FormData();
    form.append('kind', kind);
    form.append('first', String(first));
    frames.forEach((f, i) => form.append('frames', f, `${first + i}.jpg`));
    return retrying(() => http.post(`/director/recordings/${id}/frames`, form, { timeout: 120_000 }).then((r) => r.data));
  },
  directorFinish: (id: string) =>
    retrying(() => http.post<{ id: string; videos: Record<string, string>; frames: number; fps: number }>(`/director/recordings/${id}/finish`, null, { timeout: 10 * 60_000 }).then((r) => r.data)),
  directorVideoOptions: () => http.get<DirectorVideoOptions>('/director/video/options', { timeout: 60_000 }).then((r) => r.data),
  directorVideo: (args: {
    recordingId: string; refs: { file: Blob; for: string; label: string }[]; prompt: string; control: 'grey' | 'depth' | 'pose';
    strength: number; endPercent: number; quality: 'fast' | 'better'; autoRefs: boolean; blockoutRef?: boolean; jobId: string; signal?: AbortSignal;
  }) => {
    const form = new FormData();
    form.append('recording_id', args.recordingId);
    args.refs.forEach((r, i) => form.append('refs', r.file, `ref${i}.${r.file.type.includes('png') ? 'png' : 'jpg'}`));
    form.append('roles', JSON.stringify(args.refs.map((r) => ({ for: r.for, label: r.label }))));
    form.append('prompt', args.prompt);
    form.append('control', args.control);
    form.append('strength', String(args.strength));
    form.append('end_percent', String(args.endPercent));
    form.append('quality', args.quality);
    form.append('auto_refs', String(args.autoRefs));
    form.append('blockout_ref', String(args.blockoutRef ?? true));
    form.append('job_id', args.jobId);
    return http.post<{ url: string; frames: number; width: number; height: number; control: string; prompt: string; elapsed_s: number;
      auto_pictures: { for: string; label: string; url: string }[]; clips?: number; shot_list?: string[]; blockout_reference?: boolean; lighter?: string[] }>(
      '/director/video', form, { timeout: 6 * 60 * 60_000, signal: args.signal }).then((r) => r.data);
  },
};
