import { useEffect, useState } from 'react';
import { api, errorText, type ComfyOptions, type MediaFile } from '../services/api';

interface Props {
  online: boolean;
  source: MediaFile | null; // latest photoreal result
  layout: MediaFile | null; // the three.js snapshot it came from
  busy: boolean;
  setBusy: (label: string | null) => void;
  onOutput: (file: MediaFile, source: string) => void;
}

const LS = 'realphoto-settings';

export default function RealPhotoPanel({ online, source, layout, busy, setBusy, onOutput }: Props) {
  const saved = JSON.parse(localStorage.getItem(LS) ?? '{}');
  const [opts, setOpts] = useState<ComfyOptions | null>(null);
  const [models, setModels] = useState<string[]>(['MiniMax-H3-Image', 'MiniMax-H3-Image-Highspeed']);
  const [model, setModel] = useState<string>(saved.model ?? 'MiniMax-H3-Image');
  const [size, setSize] = useState<string>(saved.size ?? '2K');
  const [useLayout, setUseLayout] = useState<boolean>(saved.useLayout ?? false);
  const [style, setStyle] = useState<string>(saved.style ?? '');
  const [prompt, setPrompt] = useState<string>(saved.prompt ?? '');
  const [defaultPrompt, setDefaultPrompt] = useState('');
  const [showPrompt, setShowPrompt] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<{ before: string; after: string; name: string } | null>(null);

  useEffect(() => {
    localStorage.setItem(LS, JSON.stringify({ model, size, useLayout, style, prompt }));
  }, [model, size, useLayout, style, prompt]);

  useEffect(() => {
    if (!online) return;
    api.comfyuiOptions().then(setOpts).catch(() => setOpts(null));
    api.realPhotoDefaults().then((d) => {
      setModels(d.models);
      setDefaultPrompt(d.prompt);
    }).catch(() => undefined);
  }, [online]);

  const problem = !online
    ? "ComfyUI isn't reachable."
    : opts && opts.minimax_h3_image === false
      ? "Your ComfyUI doesn't have the MiniMax H3 Image node yet. Update ComfyUI, then restart it."
      : opts && opts.comfy_api_key_set === false
        ? 'Add COMFY_API_KEY to backend\\.env (from platform.comfy.org) and restart the backend. Runs use your Comfy credits.'
        : !source
          ? 'Make a photoreal image first. This step turns it into a real-camera photo.'
          : null;

  const go = async () => {
    if (!source) return;
    setError(null);
    setBusy('MiniMax H3 Image is developing the photo… (usually 20–60 s)');
    try {
      const res = await api.realPhoto({
        image_name: source.name,
        layout_image_name: useLayout ? layout?.name ?? null : null,
        prompt: prompt.trim() || null,
        style,
        model,
        size,
      });
      const out = res.outputs[0];
      setResult({ before: source.url, after: out.url, name: out.name });
      res.outputs.forEach((o) => onOutput(o, `Real photo (${res.model})`));
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(null);
    }
  };

  return (
    <details className="photoreal" open>
      <summary>Real-camera photo (MiniMax H3 Image)</summary>
      <p className="hint">Takes the photoreal image and re-shoots it as a real photograph, through ComfyUI's MiniMax H3 Image node.</p>

      <div className="row">
        <label style={{ flex: 1 }}>Model
          <select value={model} onChange={(e) => setModel(e.target.value)}>
            {models.map((m) => <option key={m} value={m}>{m}</option>)}
          </select>
        </label>
        <label style={{ width: 80 }}>Size
          <select value={size} onChange={(e) => setSize(e.target.value)}>
            <option>2K</option>
            <option>4K</option>
          </select>
        </label>
      </div>

      <label>Extra direction (optional)</label>
      <textarea rows={2} value={style} onChange={(e) => setStyle(e.target.value)} placeholder="e.g. overcast morning light, shot on a phone, lived-in and slightly messy" />

      <label className="check">
        <input type="checkbox" checked={useLayout} onChange={(e) => setUseLayout(e.target.checked)} />
        Also send the 3D snapshot as a layout guide
      </label>

      <button type="button" className="linklike" onClick={() => {
        if (!prompt) setPrompt(defaultPrompt);
        setShowPrompt((v) => !v);
      }}>{showPrompt ? 'Hide prompt' : 'Edit full prompt'}</button>
      {showPrompt && (
        <>
          <textarea rows={7} value={prompt} onChange={(e) => setPrompt(e.target.value)} />
          <button type="button" className="linklike" onClick={() => setPrompt(defaultPrompt)}>Reset to default</button>
        </>
      )}

      {problem && <p className="warn">{problem}</p>}
      <button type="button" className="primary" disabled={busy || !!problem} onClick={go}>Make real photo</button>
      {error && <p className="error">{error}</p>}

      {result && (
        <div className="before-after">
          <figure><img src={result.before} alt="Photoreal" /><figcaption>photoreal (ComfyUI)</figcaption></figure>
          <figure><a href={result.after} target="_blank" rel="noreferrer"><img src={result.after} alt="Real photo" /></a><figcaption>real photo · {model}</figcaption></figure>
        </div>
      )}
    </details>
  );
}
