import { useEffect, useMemo, useRef, useState, type RefObject } from 'react';
import type { SceneHandle, RecordKind } from './SceneView';
import type { SceneRecord, SceneSpec } from '../types/scene';
import type { CameraMove, Script } from '../director/types';

const MOVES: [CameraMove, string][] = [
  ['static', 'locked off'], ['orbit', 'orbit'], ['dolly_in', 'dolly in'], ['dolly_out', 'dolly out'], ['dolly_zoom', 'dolly zoom (vertigo)'],
  ['crane_up', 'crane up'], ['crane_down', 'crane down'], ['track', 'tracking (side)'], ['follow', 'steadicam follow'],
  ['low_angle', 'low angle'], ['overhead', 'overhead'],
];
import type { Stage } from '../director/stage';
import { api, errorText, wasStopped, type JobProgress, type Status } from '../services/api';

/** MiniMax H3 makes 5 + 17k frames; the smallest such count that covers n frames (at most ~15 s at 24 fps). */
const h3Frames = (n: number) => Math.min(362, 5 + 17 * Math.max(0, Math.ceil((n - 5) / 17)));

interface Props {
  spec: SceneSpec;
  record: SceneRecord | null;
  status: Status | null;
  stage: Stage;
  sceneRef: RefObject<SceneHandle | null>;
  /** The picture the scene was made from (the video model takes its look from it). */
  reference: () => Promise<Blob | null>;
  aspect: number | null;
}

type Busy = null | 'plan' | 'record' | 'video';

export default function DirectorPanel({ spec, record, status, stage, sceneRef, reference, aspect }: Props) {
  const [directions, setDirections] = useState('');
  const [model, setModel] = useState('');
  const [script, setScript] = useState<Script | null>(null);
  const [revise, setRevise] = useState(true);
  const [json, setJson] = useState<string | null>(null);
  const [busy, setBusy] = useState<Busy>(null);
  const [progress, setProgress] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [time, setTime] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [warnings, setWarnings] = useState<string[]>([]);
  const [captions, setCaptions] = useState<{ actor: string; t0: number; t1: number; text: string }[]>([]);
  const [guide, setGuide] = useState<'grey' | 'depth' | 'pose'>('grey');
  const [previewShot, setPreviewShot] = useState(true);
  const [sceneCam, setSceneCam] = useState(true);
  const [frame, setFrame] = useState(true);
  const [recording, setRecording] = useState<{ id: string; videos: Record<string, string>; frames: number } | null>(null);
  const [videoPrompt, setVideoPrompt] = useState('');
  const [strength, setStrength] = useState(0.8);
  const [guideUntil, setGuideUntil] = useState(0.75);
  const [quality, setQuality] = useState<'fast' | 'better'>('better');
  const [usePhoto, setUsePhoto] = useState(true);
  const [autoRefs, setAutoRefs] = useState(true);
  const [hasPhoto, setHasPhoto] = useState(false);
  /** Reference pictures: character sheets for actors, pictures of objects / props, or the look of the place. */
  const [pics, setPics] = useState<{ id: string; file: File; url: string; for: string }[]>([]);
  const [video, setVideo] = useState<{ url: string; elapsed_s: number; made: { for: string; label: string; url: string }[] } | null>(null);
  const running = useRef<{ id: string; abort: AbortController; stop: boolean } | null>(null);

  const sceneId = record?.id ?? null;
  const models = status?.ollama.models ?? [];
  const duration = stage.duration;

  useEffect(() => {
    stage.previewShot = previewShot;
  }, [stage, previewShot]);

  // Load a saved script for this scene, if there is one.
  useEffect(() => {
    setRecording(null);
    setVideo(null);
    if (!sceneId) return;
    api.directorLoadScript(sceneId).then((s) => void use(s, false)).catch(() => undefined);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sceneId]);

  // Rebuild the actors when the stage (scene) changes.
  useEffect(() => {
    if (script) void use(script, false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [spec]);

  useEffect(() => {
    stage.onTime = (t) => {
      setTime(t);
      if (!stage.playing) setPlaying(false);
    };
    return () => {
      stage.onTime = undefined;
    };
  }, [stage]);

  const use = async (s: Script, save = true) => {
    setScript(s);
    setVideoPrompt(s.video_prompt ?? '');
    const plan = await stage.load(s, spec.objects, spec.camera);
    setWarnings([...(s.notes ?? []), ...plan.warnings]);
    setCaptions(plan.captions);
    setTime(0);
    if (save && sceneId) api.directorSaveScript(sceneId, s).catch(() => undefined);
  };

  const floor = useMemo(() => {
    const fl = spec.objects.filter((o) => o.kind === 'floor' || /\bfloor\b/i.test(o.label));
    const src = fl.length ? fl : spec.objects;
    const xs = src.flatMap((o) => [o.position[0] - o.size[0] / 2, o.position[0] + o.size[0] / 2]);
    const zs = src.flatMap((o) => [o.position[2] - o.size[2] / 2, o.position[2] + o.size[2] / 2]);
    return xs.length ? { min: [Math.min(...xs), Math.min(...zs)], max: [Math.max(...xs), Math.max(...zs)] } : {};
  }, [spec]);

  const start = () => {
    const r = { id: crypto.randomUUID().replace(/-/g, ''), abort: new AbortController(), stop: false };
    running.current = r;
    setError(null);
    return r;
  };
  const stop = () => {
    const r = running.current;
    if (!r) return;
    r.stop = true;
    api.cancelJob(r.id).catch(() => undefined);
    r.abort.abort();
    setProgress('Stopping…');
  };
  const poll = (id: string, show: (p: JobProgress) => string) => {
    const t = setInterval(() => api.sceneProgress(id).then((p) => p.phase !== 'unknown' && setProgress(show(p))).catch(() => undefined), 1500);
    return () => clearInterval(t);
  };

  const writeScript = async () => {
    if (!directions.trim()) return;
    const r = start();
    setBusy('plan');
    setProgress('The director is reading the stage…');
    const unpoll = poll(r.id, (p) => `${p.step || 'writing the script'}${p.tokens ? ` · ${p.tokens} tokens` : ''}${p.tok_per_s ? ` · ${p.tok_per_s} tok/s` : ''}`);
    try {
      const res = await api.directorPlan({
        instructions: directions,
        objects: spec.objects.map((o) => ({ id: o.id, label: o.label, kind: o.kind, position: o.position, size: o.size })),
        floor, camera: spec.camera, current: revise ? script : null, model: model || undefined, jobId: r.id, signal: r.abort.signal,
      });
      await use(res.script);
      setRecording(null);
      setVideo(null);
    } catch (e) {
      if (!wasStopped(e)) setError(errorText(e));
    } finally {
      unpoll();
      setBusy(null);
      setProgress('');
    }
  };

  const togglePlay = () => {
    if (!script) return;
    if (stage.playing) {
      stage.playing = false;
      setPlaying(false);
    } else {
      if (stage.time >= stage.duration - 0.01) stage.setTime(0);
      stage.playing = true;
      setPlaying(true);
    }
  };

  const dims = () => {
    const a = aspect && aspect > 0 ? aspect : 16 / 9;
    const px = 864 * 480; // what MiniMax H3 runs comfortably on 8 GB
    const w = Math.round(Math.sqrt(px * a) / 32) * 32;
    const h = Math.round(w / a / 32) * 32;
    return { w, h };
  };

  const recordIt = async () => {
    const handle = sceneRef.current;
    if (!handle || !script) return;
    const r = start();
    setBusy('record');
    const fps = 24;
    const frames = h3Frames(Math.ceil(stage.duration * fps));
    const { w, h } = dims();
    try {
      const rec = await api.directorNewRecording(script, fps, w, h);
      const pending: Record<string, Blob[]> = { beauty: [], grey: [], depth: [], pose: [], set: [], setdepth: [] };
      const firsts: Record<string, number> = { beauty: 0, grey: 0, depth: 0, pose: 0, set: 0, setdepth: 0 };
      const flush = async (kind: string) => {
        if (!pending[kind].length) return;
        await api.directorAddFrames(rec.id, kind, firsts[kind], pending[kind]);
        firsts[kind] += pending[kind].length;
        pending[kind] = [];
      };
      const kinds: RecordKind[] = ['beauty', 'grey', 'depth', 'pose'];
      await handle.recordStage({
        stage, width: w, height: h, fps, frames, sceneCamera: sceneCam, frameActors: frame, kinds,
        cancelled: () => r.stop,
        onFrame: async (kind, i, blob) => {
          pending[kind].push(blob);
          if (kind === 'beauty') setProgress(`Recording frame ${i + 1} of ${frames} (${w}×${h})`);
          if (pending[kind].length >= 24 || kind === 'set' || kind === 'setdepth') await flush(kind);
        },
      });
      for (const k of [...kinds, 'set', 'setdepth']) await flush(k);
      setProgress('Making the videos (ffmpeg)…');
      const done = await api.directorFinish(rec.id);
      setRecording({ id: rec.id, videos: done.videos, frames: done.frames });
      stage.setTime(0);
    } catch (e) {
      if (!r.stop) setError(errorText(e));
    } finally {
      setBusy(null);
      setProgress('');
    }
  };

  useEffect(() => {
    void reference().then((b) => setHasPhoto(!!b));
  }, [reference, spec]);
  useEffect(() => () => pics.forEach((p) => URL.revokeObjectURL(p.url)), []); // eslint-disable-line react-hooks/exhaustive-deps

  /** What a picture can be for: each actor, the place, and every scene object / prop. */
  const targets = useMemo(() => {
    const t: { value: string; label: string }[] = [];
    (script?.actors ?? []).forEach((a) => t.push({ value: a.id, label: `${a.name || a.id} (character sheet)` }));
    t.push({ value: 'setting', label: 'the place (look, light)' });
    (script?.props ?? []).forEach((p) => t.push({ value: p.id, label: p.label || p.id }));
    spec.objects
      .filter((o) => o.kind !== 'floor' && o.kind !== 'wall' && o.kind !== 'ceiling')
      .forEach((o) => t.push({ value: o.id, label: o.label || o.id }));
    return t;
  }, [script, spec]);
  const labelOf = (v: string) => targets.find((t) => t.value === v)?.label.replace(' (character sheet)', '') ?? v;

  const addPics = (files: FileList | null) => {
    if (!files) return;
    setPics((old) => {
      const next = [...old];
      for (const f of Array.from(files)) {
        if (next.length >= 9) break;
        // default: the next actor without a picture, else the place
        const free = (script?.actors ?? []).find((a) => !next.some((p) => p.for === a.id));
        next.push({ id: crypto.randomUUID(), file: f, url: URL.createObjectURL(f), for: free?.id ?? 'setting' });
      }
      return next;
    });
  };

  /** Turn the automatically made pictures into the user's own, so the next take reuses the same faces and place. */
  const keepMade = async () => {
    if (!video) return;
    const kept = await Promise.all(video.made.map(async (m) => {
      const blob = await (await fetch(m.url)).blob();
      const file = new File([blob], m.url.split('/').pop() || 'ref.png', { type: blob.type });
      return { id: crypto.randomUUID(), file, url: URL.createObjectURL(file), for: m.for };
    }));
    setPics((old) => [...old.filter((p) => !kept.some((k) => k.for === p.for)), ...kept].slice(0, 9));
    setVideo({ ...video, made: [] });
  };

  const makeVideo = async () => {
    if (!recording) return;
    const refs = pics.map((p) => ({ file: p.file as Blob, for: p.for, label: labelOf(p.for) }));
    const photo = usePhoto && !pics.some((p) => p.for === 'setting') ? await reference() : null;
    if (photo && refs.length < 9) refs.push({ file: photo, for: 'setting', label: 'the place' });
    const r = start();
    setBusy('video');
    const t0 = Date.now();
    const unpoll = poll(r.id, (p) => {
      const s = Math.round((Date.now() - t0) / 1000);
      return `${p.step || 'working'} · ${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}${p.detail ? ` · ${p.detail}` : ''}`;
    });
    try {
      const res = await api.directorVideo({
        recordingId: recording.id, refs, prompt: videoPrompt, control: guide, strength, endPercent: guideUntil, quality, autoRefs,
        jobId: r.id, signal: r.abort.signal,
      });
      setVideo({ url: res.url, elapsed_s: res.elapsed_s, made: res.auto_pictures ?? [] });
    } catch (e) {
      if (!wasStopped(e)) setError(errorText(e));
    } finally {
      unpoll();
      setBusy(null);
      setProgress('');
    }
  };

  const caption = captions.find((c) => time >= c.t0 && time < c.t1);
  const fmt = (t: number) => `${t.toFixed(1)} s`;
  const actorName = (id: string) => script?.actors.find((a) => a.id === id)?.name || id;

  return (
    <section className="panel director">
      <h2>Director</h2>
      <p className="hint">
        Tell the director what should happen. Mannequins act it out on this stage; the recording then guides MiniMax H3,
        which paints real people over them, so nobody extra appears and nothing morphs.
      </p>
      <textarea
        rows={4}
        value={directions}
        placeholder="e.g. A woman walks in from the left and puts her bag on the table. A man sitting nearby stands up, waves, and they shake hands."
        onChange={(e) => setDirections(e.target.value)}
        disabled={!!busy}
      />
      <div className="row">
        <select value={model} onChange={(e) => setModel(e.target.value)} disabled={!!busy} title="Ollama model">
          <option value="">{status?.ollama.default_model ?? 'default model'}</option>
          {models.map((m) => <option key={m} value={m}>{m}</option>)}
        </select>
        {script && (
          <label className="check" style={{ marginTop: 0 }}>
            <input type="checkbox" checked={revise} onChange={(e) => setRevise(e.target.checked)} /> change the current script
          </label>
        )}
      </div>
      <div className="row">
        <button className="primary" disabled={!!busy || !directions.trim()} onClick={writeScript}>
          {busy === 'plan' ? 'Writing…' : script && revise ? 'Update script' : 'Write script'}
        </button>
        {busy && <button className="danger" onClick={stop}>Stop now</button>}
      </div>
      {progress && <div className="progress-line">{progress}</div>}
      {error && <div className="error">{error}</div>}

      {script && (
        <>
          <h3>{script.title}</h3>
          <ul className="cast">
            {script.actors.map((a) => (
              <li key={a.id}><b>{a.name || a.id}</b> <span className="muted">({a.id})</span> {a.description}</li>
            ))}
            {(script.props ?? []).map((p) => (
              <li key={p.id}><b>{p.label || p.id}</b> <span className="muted">(prop{p.held_by ? `, carried by ${actorName(p.held_by)}` : p.on ? `, on ${p.on}` : ''})</span></li>
            ))}
          </ul>
          <ol className="actions">
            {script.actions.map((a, i) => (
              <li key={i}>
                <b>{actorName(a.actor)}</b> {a.type.replace(/_/g, ' ')}
                {a.target ? ` ${a.target}` : a.at ? ` [${a.at.map((v) => v.toFixed(1)).join(', ')}]` : ''}
                {a.say ? `: “${a.say}”` : ''}
                {a.start != null ? <span className="muted"> @ {a.start}s</span> : null}
              </li>
            ))}
          </ol>
          {warnings.length > 0 && <div className="note">{warnings.join(' ')}</div>}
          <div className="row player">
            <button onClick={togglePlay} disabled={busy === 'record'}>{playing ? 'Pause' : 'Play'}</button>
            <input
              type="range" min={0} max={duration || 1} step={0.04} value={time}
              onChange={(e) => {
                stage.playing = false;
                setPlaying(false);
                stage.setTime(Number(e.target.value));
              }}
              disabled={busy === 'record'}
            />
            <span className="muted">{fmt(time)} / {fmt(duration)}</span>
          </div>
          <div className="row">
            <label>Camera{' '}
              <select value={script.camera?.move ?? 'static'} disabled={!!busy}
                onChange={(e) => void use({ ...script, camera: { ...(script.camera ?? {}), move: e.target.value as CameraMove } })}>
                {MOVES.map(([m, l]) => <option key={m} value={m}>{l}</option>)}
              </select>
            </label>
            <select value={script.camera?.subject ?? ''} disabled={!!busy} title="Who the camera is about"
              onChange={(e) => void use({ ...script, camera: { ...(script.camera ?? { move: 'static' }), subject: e.target.value || null } })}>
              <option value="">everyone</option>
              {script.actors.map((a) => <option key={a.id} value={a.id}>{a.name || a.id}</option>)}
            </select>
            <label className="check" style={{ marginTop: 0 }}>
              <input type="checkbox" checked={previewShot} onChange={(e) => setPreviewShot(e.target.checked)} /> preview in the view
            </label>
          </div>
          {caption && <div className="caption"><b>{actorName(caption.actor)}:</b> {caption.text}</div>}
          <details>
            <summary>Edit the script (JSON)</summary>
            <textarea rows={10} className="mono" value={json ?? JSON.stringify(script, null, 2)} onChange={(e) => setJson(e.target.value)} />
            <button
              disabled={json == null}
              onClick={() => {
                try {
                  void use(JSON.parse(json!));
                  setJson(null);
                } catch (e) {
                  setError(`Not valid JSON: ${(e as Error).message}`);
                }
              }}
            >
              Apply
            </button>
          </details>

          <h3>Record</h3>
          <div className="row">
            <label className="check" style={{ marginTop: 0 }}>
              <input type="checkbox" checked={sceneCam} onChange={(e) => setSceneCam(e.target.checked)} /> from the scene's camera (the photo's view)
            </label>
            <label className="check" style={{ marginTop: 0 }} title="Zooms in from the same spot so the people fill more of the picture (better faces in the video)">
              <input type="checkbox" checked={frame} onChange={(e) => setFrame(e.target.checked)} /> frame the actors
            </label>
          </div>
          <button disabled={!!busy || !duration} onClick={recordIt}>
            {busy === 'record' ? 'Recording…' : `Record animation (${Math.min(15, duration).toFixed(1)} s, 24 fps)`}
          </button>
          {duration > 15.1 && <div className="note">MiniMax H3 makes up to about 15 s per clip; the recording stops at 15 s.</div>}
          {recording && (
            <div className="recorded">
              <video src={recording.videos.beauty} controls muted loop style={{ width: '100%' }} />
              <div className="muted">
                {recording.frames} frames ·{' '}
                {Object.entries(recording.videos).map(([k, u]) => <a key={k} href={u} target="_blank" rel="noreferrer">{k}.mp4 </a>)}
              </div>
            </div>
          )}

          <h3>Photoreal video (MiniMax H3)</h3>
          <textarea rows={4} value={videoPrompt} onChange={(e) => setVideoPrompt(e.target.value)} placeholder="Who the people are and how they look" />
          <div className="row">
            <label>Guide{' '}
              <select value={guide} onChange={(e) => setGuide(e.target.value as 'grey' | 'depth' | 'pose')}>
                <option value="grey">grey set + coloured actors (like a Blender guide)</option>
                <option value="depth">depth (locks people and room)</option>
                <option value="pose">pose (locks the people's movement)</option>
              </select>
            </label>
            <label title="How hard the guide holds the motion">Strength {strength.toFixed(2)}{' '}
              <input type="range" min={0.3} max={1.5} step={0.05} value={strength} onChange={(e) => setStrength(Number(e.target.value))} />
            </label>
            <label title="The guide steers the first part of the steps (layout, motion); the rest is left to the pictures and the prompt (the look). Lower = more photoreal, less exact.">
              Guide for {Math.round(guideUntil * 100)}% of steps{' '}
              <input type="range" min={0.3} max={1} step={0.05} value={guideUntil} onChange={(e) => setGuideUntil(Number(e.target.value))} />
            </label>
          </div>
          <div className="refs">
            <div className="hint">
              Reference pictures (optional, up to 9): a character sheet for each actor (face, front, back), and pictures of
              anything that must look a certain way. Whatever you leave out is made automatically as a real photo from the
              descriptions, so the video is photoreal either way.
            </div>
            {pics.map((p, i) => (
              <div className="ref-row" key={p.id}>
                <img src={p.url} alt="" />
                <span className="muted">Picture {i + 1} is</span>
                <select value={p.for} onChange={(e) => setPics((old) => old.map((q) => (q.id === p.id ? { ...q, for: e.target.value } : q)))}>
                  {targets.map((t) => <option key={t.value} value={t.value}>{t.label}</option>)}
                </select>
                <button title="Remove" onClick={() => { URL.revokeObjectURL(p.url); setPics((old) => old.filter((q) => q.id !== p.id)); }}>×</button>
              </div>
            ))}
            {pics.length < 9 && (
              <label className="button-like">
                + Add pictures
                <input type="file" accept="image/*" multiple hidden onChange={(e) => { addPics(e.target.files); e.target.value = ''; }} />
              </label>
            )}
            {hasPhoto && (
              <label className="check">
                <input type="checkbox" checked={usePhoto} onChange={(e) => setUsePhoto(e.target.checked)} /> also use the scene's photo for the look of the place
              </label>
            )}
            <label className="check">
              <input type="checkbox" checked={autoRefs} onChange={(e) => setAutoRefs(e.target.checked)} /> make photo pictures for whatever is missing (character sheets, the place)
            </label>
            <label className="check">
              Quality{' '}
              <select value={quality} onChange={(e) => setQuality(e.target.value as 'fast' | 'better')}>
                <option value="better">better: 8 steps (about 20 min on an 8 GB card)</option>
                <option value="fast">fast: 4 steps (about 10 min, weaker likeness)</option>
              </select>
            </label>
          </div>
          <button className="primary" disabled={!!busy || !recording || !status?.comfyui.online} onClick={makeVideo}
            title={!recording ? 'Record the animation first' : !status?.comfyui.online ? 'ComfyUI is not running' : ''}>
            {busy === 'video' ? 'MiniMax H3 is working…' : 'Make the photoreal video'}
          </button>
          {video && (
            <div className="recorded">
              <video src={video.url} controls loop style={{ width: '100%' }} />
              <div className="muted">took {Math.round(video.elapsed_s / 60)} min · <a href={video.url} download>download</a></div>
              {video.made.length > 0 && (
                <div className="refs">
                  <div className="hint">Made automatically for this video. Keep them so the people look the same in the next take:</div>
                  {video.made.map((m) => (
                    <div className="ref-row" key={m.url}>
                      <img src={m.url} alt="" />
                      <span className="muted">{m.for === 'setting' ? 'the place' : `${m.label} (character sheet)`}</span>
                    </div>
                  ))}
                  <button onClick={keepMade} disabled={!!busy}>Keep these pictures</button>
                </div>
              )}
            </div>
          )}
        </>
      )}
    </section>
  );
}
