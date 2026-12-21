import { useEffect, useState } from 'react';
import { api, errorText, type H3Options, type H3StillRequest, type MediaFile } from '../services/api';

interface Props {
  online: boolean;
  source: MediaFile | null; // latest photoreal result
  layout: MediaFile | null; // the three.js snapshot it came from
  labels: string[];
  busy: boolean;
  setBusy: (label: string | null) => void;
  onOutput: (file: MediaFile, source: string) => void;
}

const LS = 'h3still-settings';

/**
 * Real-camera still with the local MiniMax H3 model in ComfyUI (no account, no API key):
 * a short ref2v clip conditioned on the photoreal image, one frame kept.
 */
export default function H3StillPanel({ online, source, layout, labels, busy, setBusy, onOutput }: Props) {
  const saved = JSON.parse(localStorage.getItem(LS) ?? '{}');
  const [opts, setOpts] = useState<H3Options | null>(null);
  const [unet, setUnet] = useState<string>(saved.unet ?? '');
  const [turbo, setTurbo] = useState<boolean>(saved.turbo ?? true);
  const [megapixels, setMegapixels] = useState<number>(saved.megapixels ?? 1);
  const [useLayout, setUseLayout] = useState<boolean>(saved.useLayout ?? false);
  const [extra, setExtra] = useState<string>(saved.extra ?? '');
  const [prompt, setPrompt] = useState<string>('');
  const [showPrompt, setShowPrompt] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [info, setInfo] = useState<string | null>(null);
  const [result, setResult] = useState<{ before: string; after: string; meta: string } | null>(null);

  useEffect(() => {
    localStorage.setItem(LS, JSON.stringify({ unet, turbo, megapixels, useLayout, extra }));
  }, [unet, turbo, megapixels, useLayout, extra]);

  useEffect(() => {
    if (!online) return;
    api.h3Options().then((o) => {
      setOpts(o);
      setUnet((u) => (u && o.unets.includes(u) ? u : o.unet ?? ''));
    }).catch((e) => setError(errorText(e)));
  }, [online]);

  const problem = !online
    ? "ComfyUI isn't reachable."
    : opts && !opts.available
      ? 'This ComfyUI has no MiniMax H3 nodes.'
      : opts && (!opts.clip || !opts.video_vae || !opts.unet)
        ? 'MiniMax H3 model files not found in ComfyUI (needs the ref2va UNET, the minimax CLIP and the H3 video VAE).'
        : !source
          ? 'Make a photoreal image first. This step re-shoots it as a real photo.'
          : null;

  const request = (): H3StillRequest => ({
    image_name: source!.name,
    layout_image_name: useLayout ? layout?.name ?? null : null,
    labels,
    extra,
    prompt: showPrompt && prompt.trim() ? prompt : null,
    unet: unet || null,
    turbo,
    megapixels,
  });

  const go = async () => {
    setError(null);
    setInfo(null);
    setBusy('MiniMax H3 is shooting the photo in ComfyUI… (the first run loads the models and takes a few minutes)');
    try {
      const res = await api.h3Still(request());
      const out = res.outputs[0];
      setResult({ before: source!.url, after: out.url, meta: `${res.width}×${res.height} · ${res.turbo ? 'turbo 4 steps' : 'full steps'} · seed ${res.seed}` });
      res.outputs.forEach((o) => onOutput(o, 'Real photo (MiniMax H3)'));
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(null);
    }
  };

  const openInComfy = async () => {
    setError(null);
    try {
      const wf = await api.h3StillWorkflow(request());
      const a = document.createElement('a');
      a.href = URL.createObjectURL(new Blob([JSON.stringify(wf, null, 2)], { type: 'application/json' }));
      a.download = 'real_photo_minimax_h3.json';
      a.click();
      URL.revokeObjectURL(a.href);
      setInfo('Saved real_photo_minimax_h3.json. Drag it into ComfyUI to inspect or tweak it; the image is already in ComfyUI\'s input folder.');
    } catch (e) {
      setError(errorText(e));
    }
  };

  return (
    <details className="photoreal" open>
      <summary>Real-camera photo (MiniMax H3, local)</summary>
      <p className="hint">Re-shoots the photoreal image with your local MiniMax H3 model: a short static clip guided by the image, one frame kept.</p>

      {opts && opts.unets.length > 0 && (
        <label>H3 model
          <select value={unet} onChange={(e) => setUnet(e.target.value)}>
            {opts.unets.map((u) => <option key={u} value={u}>{u}</option>)}
          </select>
        </label>
      )}
      <div className="row">
        <label className="check" style={{ flex: 1 }}>
          <input type="checkbox" checked={turbo} disabled={!opts?.turbo_lora} onChange={(e) => setTurbo(e.target.checked)} />
          Turbo LoRA (4 steps)
        </label>
        <label style={{ width: 110 }}>Size
          <select value={megapixels} onChange={(e) => setMegapixels(+e.target.value)}>
            <option value={0.6}>0.6 MP</option>
            <option value={1}>1 MP</option>
            <option value={1.5}>1.5 MP</option>
          </select>
        </label>
      </div>

      <label>Extra direction (optional)</label>
      <textarea rows={2} value={extra} onChange={(e) => setExtra(e.target.value)} placeholder="e.g. overcast morning light, shot at eye level from the doorway, lived-in" />

      <label className="check">
        <input type="checkbox" checked={useLayout} onChange={(e) => setUseLayout(e.target.checked)} />
        Also send the 3D snapshot as a second reference
      </label>

      <button type="button" className="linklike" onClick={() => {
        if (!prompt && opts) setPrompt(opts.prompt + (extra ? ' ' + extra : ''));
        setShowPrompt((v) => !v);
      }}>{showPrompt ? 'Use the automatic prompt' : 'Edit full prompt'}</button>
      {showPrompt && <textarea rows={7} value={prompt} onChange={(e) => setPrompt(e.target.value)} />}

      {problem && <p className="warn">{problem}</p>}
      <button type="button" className="primary" disabled={busy || !!problem} onClick={go}>Make real photo</button>
      <button type="button" disabled={busy || !!problem} onClick={openInComfy}>Open in ComfyUI</button>
      {error && <p className="error">{error}</p>}
      {info && <p className="hint">{info}</p>}

      {result && (
        <div className="before-after">
          <figure><img src={result.before} alt="Photoreal" /><figcaption>photoreal</figcaption></figure>
          <figure><a href={result.after} target="_blank" rel="noreferrer"><img src={result.after} alt="Real photo" /></a><figcaption>MiniMax H3 · {result.meta}</figcaption></figure>
        </div>
      )}
    </details>
  );
}
