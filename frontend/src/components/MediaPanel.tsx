import { useState, type RefObject } from 'react';
import { api, errorText, type MediaFile, type Status } from '../services/api';
import type { SceneHandle } from './SceneView';
import PhotorealPanel from './PhotorealPanel';
import H3StillPanel from './H3StillPanel';
import type { SceneSpec } from '../types/scene';

interface Props {
  status: Status | null;
  sceneRef: RefObject<SceneHandle | null>;
  defaultPrompt: string;
  spec: SceneSpec;
}

interface Output extends MediaFile {
  kind: 'image' | 'video';
  source: string;
}

export default function MediaPanel({ status, sceneRef, defaultPrompt, spec }: Props) {
  const [outputs, setOutputs] = useState<Output[]>([]);
  const [busy, setBusy] = useState<string | null>(null);
  const [msg, setMsg] = useState<string | null>(null);
  const [lastSnapshot, setLastSnapshot] = useState<string | null>(null);
  const [photoreal, setPhotoreal] = useState<{ result: MediaFile; snapshot: MediaFile } | null>(null);
  const [videoPrompt, setVideoPrompt] = useState('');
  const [workflow, setWorkflow] = useState('');

  const add = (o: Output) => setOutputs((prev) => [o, ...prev]);

  const run = async (label: string, fn: () => Promise<void>) => {
    setBusy(label);
    setMsg(null);
    try {
      await fn();
    } catch (e) {
      setMsg(errorText(e));
    } finally {
      setBusy(null);
    }
  };

  const snapshot = async () => {
    const blob = await sceneRef.current!.snapshot();
    const saved = await api.saveSnapshot(blob);
    setLastSnapshot(saved.name);
    add({ ...saved, kind: 'image', source: 'Snapshot' });
    return saved.name;
  };

  const turntable = () =>
    run('turntable', async () => {
      const frames = await sceneRef.current!.captureTurntable(150, (i) => setBusy(`Capturing frame ${i}/150`));
      setBusy('Encoding with ffmpeg…');
      const v = await api.turntable(frames, 30);
      add({ ...v, kind: 'video', source: 'Turntable (ffmpeg)' });
    });

  const minimax = () =>
    run('minimax', async () => {
      const image = lastSnapshot ?? (await snapshot());
      const { task_id } = await api.minimaxCreate(videoPrompt || defaultPrompt, image);
      for (let i = 0; i < 240; i++) {
        setBusy(`MiniMax rendering… (${i * 5}s)`);
        await new Promise((r) => setTimeout(r, 5000));
        const s = await api.minimaxStatus(task_id);
        if (s.status === 'Success' && s.url) {
          add({ name: `minimax_${task_id}.mp4`, url: s.url, kind: 'video', source: 'MiniMax' });
          return;
        }
        if (s.status === 'Fail') throw new Error('MiniMax reported the task failed');
      }
      throw new Error('Gave up waiting for MiniMax after 20 minutes');
    });

  const comfy = () =>
    run('comfyui', async () => {
      let wf: unknown;
      try {
        wf = JSON.parse(workflow);
      } catch {
        throw new Error('Paste a ComfyUI workflow exported with "Save (API Format)"');
      }
      const image = lastSnapshot ?? (await snapshot());
      setBusy('ComfyUI running…');
      const res = await api.comfyuiRun(wf, image, videoPrompt || defaultPrompt);
      res.outputs.forEach((o) => add({ ...o, kind: /\.(mp4|webm|gif)$/i.test(o.name) ? 'video' : 'image', source: 'ComfyUI' }));
      if (!res.outputs.length) setMsg('ComfyUI finished but returned no files');
    });

  const dot = (ok: boolean | undefined) => <span className={`dot ${ok ? 'on' : 'off'}`} />;

  return (
    <section className="panel media-panel">
      <h2>Images &amp; video</h2>
      <ul className="services">
        <li>{dot(status?.ollama.online)} Ollama</li>
        <li>{dot(status?.ffmpeg.available)} ffmpeg</li>
        <li>{dot(status?.comfyui.online)} ComfyUI</li>
        <li>{dot(status?.minimax.configured)} MiniMax {status?.minimax.model ? `(${status.minimax.model})` : ''}</li>
      </ul>

      <PhotorealPanel
        online={!!status?.comfyui.online}
        spec={spec}
        sceneRef={sceneRef}
        busy={!!busy}
        setBusy={setBusy}
        onOutput={(o, source) => add({ ...o, kind: 'image', source })}
        onResult={(result, snapshot) => setPhotoreal({ result, snapshot })}
      />

      <H3StillPanel
        online={!!status?.comfyui.online}
        source={photoreal?.result ?? null}
        layout={photoreal?.snapshot ?? null}
        labels={spec.objects.filter((o) => !['floor', 'wall', 'ceiling'].includes(o.kind)).map((o) => o.label || o.kind)}
        busy={!!busy}
        setBusy={setBusy}
        onOutput={(o, source) => add({ ...o, kind: 'image', source })}
      />

      <div className="row">
        <button type="button" disabled={!!busy} onClick={() => run('snapshot', async () => void (await snapshot()))}>Snapshot (PNG)</button>
        <button type="button" disabled={!!busy || !status?.ffmpeg.available} onClick={turntable}>Turntable video</button>
      </div>

      <label>Motion / style prompt for MiniMax and ComfyUI</label>
      <textarea rows={3} value={videoPrompt} onChange={(e) => setVideoPrompt(e.target.value)} placeholder="[Push in] slow dolly into the room, warm evening light" />
      <button type="button" disabled={!!busy || !status?.minimax.configured} onClick={minimax}>Animate snapshot with MiniMax</button>

      <details>
        <summary>Custom ComfyUI workflow</summary>
        <p className="hint">Paste an API-format workflow. Put <code>{'{{input_image}}'}</code> as the LoadImage image and <code>{'{{prompt}}'}</code> as the prompt text.</p>
        <textarea className="json" rows={6} value={workflow} onChange={(e) => setWorkflow(e.target.value)} spellCheck={false} />
        <button type="button" disabled={!!busy || !status?.comfyui.online} onClick={comfy}>Run on snapshot</button>
      </details>

      {busy && <p className="hint">{busy}</p>}
      {msg && <p className="error">{msg}</p>}

      <div className="outputs">
        {outputs.map((o) => (
          <figure key={o.url}>
            {o.kind === 'video' ? <video src={o.url} controls loop muted autoPlay /> : <img src={o.url} alt={o.name} />}
            <figcaption>
              {o.source} · <a href={o.url} target="_blank" rel="noreferrer" download>{o.name}</a>
            </figcaption>
          </figure>
        ))}
      </div>
    </section>
  );
}
