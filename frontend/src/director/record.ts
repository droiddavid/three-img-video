import type { RecordKind, SceneHandle } from '../components/SceneView';
import { api } from '../services/api';
import type { Stage } from './stage';
import type { Script } from './types';

export interface Recording {
  id: string;
  videos: Record<string, string>;
  frames: number;
  fps: number;
}

/** Picture size for MiniMax H3 at the given aspect: about 864×480 worth of pixels (what runs on an 8 GB card),
 * both sides a multiple of 32. */
export function videoSize(aspect: number | null) {
  const a = aspect && aspect > 0 ? aspect : 16 / 9;
  const px = 864 * 480;
  const w = Math.round(Math.sqrt(px * a) / 32) * 32;
  const h = Math.round(w / a / 32) * 32;
  return { w, h };
}

/** Films the stage frame by frame through the shot list (every cut and lens) and uploads the passes: the grey
 * blockout (the video model's reference video), depth, and the empty set for the place picture. The script sent
 * along carries the shot times as filmed, so the server's clips and shot prompts match the video exactly. */
export async function recordFilm(opts: {
  handle: SceneHandle;
  stage: Stage;
  script: Script;
  aspect: number | null;
  kinds?: RecordKind[];
  fps?: number;
  cancelled?: () => boolean;
  onProgress?: (text: string, pct: number) => void;
}): Promise<Recording> {
  const { handle, stage } = opts;
  const fps = opts.fps ?? 24;
  const kinds = opts.kinds ?? ['grey', 'depth'];
  const frames = Math.max(5, Math.ceil(stage.duration * fps));
  const { w, h } = videoSize(opts.aspect);
  const script: Script = { ...opts.script, shots: stage.shots.length ? stage.shots : opts.script.shots };
  const rec = await api.directorNewRecording(script, fps, w, h);
  const pending: Record<string, Blob[]> = {};
  const firsts: Record<string, number> = {};
  const flush = async (kind: string) => {
    if (!pending[kind]?.length) return;
    await api.directorAddFrames(rec.id, kind, firsts[kind] ?? 0, pending[kind]);
    firsts[kind] = (firsts[kind] ?? 0) + pending[kind].length;
    pending[kind] = [];
  };
  await handle.recordStage({
    stage, width: w, height: h, fps, frames, sceneCamera: true, frameActors: false, kinds,
    cancelled: opts.cancelled,
    onFrame: async (kind, i, blob) => {
      (pending[kind] ??= []).push(blob);
      if (kind === kinds[0]) opts.onProgress?.(`Filming frame ${i + 1} of ${frames}`, (i + 1) / frames);
      if (pending[kind].length >= 24 || kind === 'set' || kind === 'setdepth') await flush(kind);
    },
  });
  for (const k of Object.keys(pending)) await flush(k);
  opts.onProgress?.('Making the videos…', 1);
  const done = await api.directorFinish(rec.id);
  stage.setTime(0);
  return { id: rec.id, videos: done.videos, frames: done.frames, fps: done.fps ?? fps };
}
