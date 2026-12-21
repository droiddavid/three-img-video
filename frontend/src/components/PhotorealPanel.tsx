import { useEffect, useState, type RefObject } from 'react';
import { api, errorText, type MediaFile, type ModelInfo } from '../services/api';
import type { SceneSpec } from '../types/scene';
import type { SceneHandle } from './SceneView';

interface Props {
  online: boolean;
  spec: SceneSpec;
  sceneRef: RefObject<SceneHandle | null>;
  busy: boolean;
  setBusy: (label: string | null) => void;
  onOutput: (file: MediaFile, source: string) => void;
  onResult?: (photoreal: MediaFile, snapshot: MediaFile) => void;
}

const LS = 'photoreal-settings';

/** ControlNets that can work with this checkpoint (same family, or unknown on either side). */
function compatible(list: ModelInfo[], ckptFamily: string) {
  return list.filter((c) => ckptFamily === 'unknown' || c.family === 'unknown' || c.family === ckptFamily);
}

/** Default: a depth ControlNet of the same family, else 'none'. */
function guessControlnet(list: ModelInfo[], ckptFamily: string) {
  const ok = compatible(list, ckptFamily);
  const exact = ok.filter((c) => c.family === ckptFamily);
  return (exact.find((c) => /depth/i.test(c.name)) ?? ok.find((c) => /depth/i.test(c.name)))?.name ?? 'none';
}

const FAMILY_LABEL: Record<string, string> = { sdxl: 'SDXL', sd15: 'SD 1.5', flux: 'Flux', sd3: 'SD3', unknown: '?' };

export default function PhotorealPanel({ online, spec, sceneRef, busy, setBusy, onOutput, onResult }: Props) {
  const saved = JSON.parse(localStorage.getItem(LS) ?? '{}');
  const [checkpoints, setCheckpoints] = useState<ModelInfo[]>([]);
  const [controlnets, setControlnets] = useState<ModelInfo[]>([]);
  const [notes, setNotes] = useState<string[]>([]);
  const [checkpoint, setCheckpoint] = useState<string>(saved.checkpoint ?? '');
  const [controlnet, setControlnet] = useState<string>(saved.controlnet ?? '');
  const [style, setStyle] = useState<string>(saved.style ?? 'warm afternoon sunlight, cozy, wooden floor');
  const [denoise, setDenoise] = useState<number>(saved.denoise ?? 0.6);
  const [strength, setStrength] = useState<number>(saved.strength ?? 0.7);
  const [steps, setSteps] = useState<number>(saved.steps ?? 30);
  const [cfg, setCfg] = useState<number>(saved.cfg ?? 6);
  const [eyeLevel, setEyeLevel] = useState<boolean>(saved.eyeLevel ?? true);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<{ before: string; depth?: string; after: string; prompt: string; seed: number } | null>(null);

  useEffect(() => {
    localStorage.setItem(LS, JSON.stringify({ checkpoint, controlnet, style, denoise, strength, steps, cfg, eyeLevel }));
  }, [checkpoint, controlnet, style, denoise, strength, steps, cfg, eyeLevel]);

  useEffect(() => {
    if (!online) return;
    api.comfyuiOptions().then((o) => {
      setCheckpoints(o.checkpoints);
      setControlnets(o.controlnets);
      setCheckpoint((c) =>
        c && o.checkpoints.some((m) => m.name === c) ? c : (o.checkpoints.find((m) => m.family === 'sdxl') ?? o.checkpoints[0])?.name ?? '');
    }).catch((e) => setError(errorText(e)));
  }, [online]);

  const ckptFamily = checkpoints.find((c) => c.name === checkpoint)?.family ?? 'unknown';
  const usableCns = compatible(controlnets, ckptFamily);

  // Keep the ControlNet compatible with the chosen checkpoint.
  useEffect(() => {
    if (!controlnets.length) return;
    setControlnet((c) => (c === 'none' || usableCns.some((m) => m.name === c) ? c : guessControlnet(controlnets, ckptFamily)));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [checkpoint, controlnets]);

  const go = async () => {
    setError(null);
    setNotes([]);
    try {
      setBusy('Capturing snapshot…');
      if (eyeLevel) {
        sceneRef.current!.eyeLevel();
        await new Promise((r) => requestAnimationFrame(() => r(null)));
      }
      const snap = await api.saveSnapshot(await sceneRef.current!.snapshot());
      let depth: MediaFile | null = null;
      const useCn = controlnet && controlnet !== 'none';
      if (useCn) depth = await api.saveSnapshot(await sceneRef.current!.depthPass());
      setBusy('ComfyUI is rendering… (first run loads the model and can take a minute)');
      const res = await api.photoreal({
        image_name: snap.name,
        depth_name: depth?.name ?? null,
        checkpoint,
        controlnet: useCn ? controlnet : null,
        style,
        title: spec.title,
        labels: spec.objects.filter((o) => !['floor', 'wall', 'ceiling'].includes(o.kind)).map((o) => o.label || o.kind),
        denoise,
        control_strength: strength,
        steps,
        cfg,
      });
      const out = res.outputs[0];
      setResult({ before: snap.url, depth: depth?.url, after: out.url, prompt: res.prompt, seed: res.seed });
      setNotes(res.notes ?? []);
      onResult?.(out, snap);
      res.outputs.forEach((o) => onOutput(o, 'Photoreal (ComfyUI)'));
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(null);
    }
  };

  return (
    <details className="photoreal" open>
      <summary>Photoreal image (ComfyUI)</summary>
      {!online && <p className="hint">ComfyUI isn't reachable. Start it and check COMFYUI_URL in backend\.env.</p>}

      <label>Checkpoint</label>
      <select value={checkpoint} onChange={(e) => setCheckpoint(e.target.value)} disabled={!checkpoints.length}>
        {checkpoints.length === 0 && <option value="">(none found)</option>}
        {checkpoints.map((c) => <option key={c.name} value={c.name}>[{FAMILY_LABEL[c.family] ?? c.family}] {c.name}</option>)}
      </select>

      <label>ControlNet (a depth model keeps the layout)</label>
      <select value={controlnet} onChange={(e) => setControlnet(e.target.value)}>
        <option value="none">None (img2img only)</option>
        {usableCns.map((c) => <option key={c.name} value={c.name}>[{FAMILY_LABEL[c.family] ?? c.family}] {c.name}</option>)}
      </select>
      {controlnets.length > 0 && usableCns.length < controlnets.length && (
        <p className="hint">Showing ControlNets that match a {FAMILY_LABEL[ckptFamily]} checkpoint ({controlnets.length - usableCns.length} hidden).</p>
      )}
      {controlnets.length > 0 && !usableCns.some((c) => /depth/i.test(c.name)) && (
        <p className="hint">No {FAMILY_LABEL[ckptFamily]} depth ControlNet found. Without one, keep denoise around 0.45 to hold the layout.</p>
      )}

      <label className="check">
        <input type="checkbox" checked={eyeLevel} onChange={(e) => setEyeLevel(e.target.checked)} />
        Shoot from inside the room at eye level (adds a ceiling; avoids the dollhouse look)
      </label>

      <label>Style</label>
      <textarea rows={2} value={style} onChange={(e) => setStyle(e.target.value)} />

      <label>Denoise {denoise.toFixed(2)} <span className="hint">(higher = more realistic, less like the 3D)</span></label>
      <input type="range" min={0.2} max={1} step={0.05} value={denoise} onChange={(e) => setDenoise(+e.target.value)} />
      {controlnet && controlnet !== 'none' && (
        <>
          <label>ControlNet strength {strength.toFixed(2)}</label>
          <input type="range" min={0.2} max={1.5} step={0.05} value={strength} onChange={(e) => setStrength(+e.target.value)} />
        </>
      )}
      <div className="row">
        <label style={{ flex: 1 }}>Steps <input type="number" min={5} max={80} value={steps} onChange={(e) => setSteps(+e.target.value)} /></label>
        <label style={{ flex: 1 }}>CFG <input type="number" min={1} max={15} step={0.5} value={cfg} onChange={(e) => setCfg(+e.target.value)} /></label>
      </div>

      <button type="button" className="primary" disabled={busy || !online || !checkpoint} onClick={go}>Make photoreal</button>
      {error && <p className="error">{error}</p>}
      {notes.map((n) => <p key={n} className="warn">{n}</p>)}

      {result && (
        <div className="before-after">
          <figure><img src={result.before} alt="3D snapshot" /><figcaption>three.js</figcaption></figure>
          <figure><img src={result.after} alt="Photoreal result" /><figcaption>ComfyUI · seed {result.seed}</figcaption></figure>
          {result.depth && <figure><img src={result.depth} alt="Depth pass" /><figcaption>depth pass</figcaption></figure>}
          <p className="hint">{result.prompt}</p>
        </div>
      )}
    </details>
  );
}
