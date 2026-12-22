import { useEffect, useRef, useState } from 'react';
import type { Status } from '../services/api';
import type { Stage } from '../types/scene';

export interface ImageGenInput {
  prompt: string;
  instructions: string;
  model: string;
  count: number;
}

export interface PhotoInput {
  image: File;
  prompt: string;
  model: string;
  full3d: boolean;
}

export interface PromptInput {
  prompt: string;
  instructions: string;
  model: string;
  images: File[];
  refine: boolean;
}

interface Props {
  status: Status | null;
  stage: Stage;
  hasScene: boolean;
  images: File[];
  onImagesChange: (files: File[]) => void;
  onSubmit: (input: PromptInput) => void;
  onGenerateImages: (input: ImageGenInput) => void;
  generatingImages: boolean;
  comfyOnline: boolean;
  onPhoto3D: (input: PhotoInput) => void;
  busy3d: boolean;
  full3d: boolean;
  onFull3d: (v: boolean) => void;
}

/** Why image generation may not work right now (shown under the button; the button itself stays usable). */
function comfyHint(status: Status | null, prompt: string): string | null {
  if (!prompt.trim()) return 'Type a prompt first.';
  if (!status) return 'The backend is not answering on port 8002. Start it with python run.py.';
  const c = status.comfyui;
  if (c.online) {
    return c.configured_url && c.url !== c.configured_url
      ? `Using ComfyUI at ${c.url} (backend\\.env says ${c.configured_url}; update COMFYUI_URL to match).`
      : null;
  }
  return `ComfyUI is not answering at ${c.url}. Is ComfyUI Desktop open (and finished starting)? The button still works and will retry.`;
}

const EXAMPLE_PROMPT = 'Build a room with three walls leaving one open. Place a sofa in the room and 1 window.';

export default function PromptPanel({
  status, stage, hasScene, images, onImagesChange, onSubmit, onGenerateImages, generatingImages, comfyOnline,
  onPhoto3D, busy3d, full3d, onFull3d,
}: Props) {
  const [count, setCount] = useState(4);
  const [prompt, setPrompt] = useState(EXAMPLE_PROMPT);
  const [instructions, setInstructions] = useState('');
  const [model, setModel] = useState('');
  const [refine, setRefine] = useState(false);
  const [dragging, setDragging] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);
  const [thumbs, setThumbs] = useState<string[]>([]);

  useEffect(() => {
    const urls = images.map((f) => URL.createObjectURL(f));
    setThumbs(urls);
    return () => urls.forEach((u) => URL.revokeObjectURL(u));
  }, [images]);

  useEffect(() => {
    if (!model && status?.ollama) {
      const { models, default_model } = status.ollama;
      const match = models.find((m) => m === default_model || m.startsWith(default_model + ':'));
      setModel(match ?? models[0] ?? default_model);
    }
  }, [status, model]);

  const addFiles = (list: FileList | null) => {
    if (!list) return;
    const picked = Array.from(list).filter((f) => f.type.startsWith('image/'));
    onImagesChange([...images, ...picked]);
  };

  const busy = stage === 'conceiving';
  const models = status?.ollama.models ?? [];

  return (
    <form
      className="panel prompt-panel"
      onSubmit={(e) => {
        e.preventDefault();
        if (!busy && prompt.trim()) onSubmit({ prompt, instructions, model, images, refine: refine && hasScene });
      }}
    >
      <h2>Describe a scene</h2>

      <label>Prompt</label>
      <textarea rows={5} value={prompt} onChange={(e) => setPrompt(e.target.value)} placeholder={EXAMPLE_PROMPT} />

      <label>Instructions for the AI (optional)</label>
      <textarea
        rows={4}
        value={instructions}
        onChange={(e) => setInstructions(e.target.value)}
        placeholder="e.g. Room is 6 x 4 m. Modern style, warm colours. Window on the left wall. Camera low, looking in."
      />

      <div className="gen-row">
        <button
          type="button"
          disabled={generatingImages || !prompt.trim()}
          title={comfyHint(status, prompt) ?? 'Generate images from the prompt and instructions with ComfyUI'}
          onClick={() => onGenerateImages({ prompt, instructions, model, count })}
        >
          {generatingImages ? 'Generating images…' : 'Generate images'}
        </button>
        <select value={count} onChange={(e) => setCount(Number(e.target.value))} title="How many images">
          {[4, 6, 8].map((n) => <option key={n} value={n}>{n}</option>)}
        </select>
      </div>
      {comfyHint(status, prompt) && <p className={comfyOnline || !prompt.trim() ? 'hint' : 'error'}>{comfyHint(status, prompt)}</p>}

      <label>Reference images (optional)</label>
      <div
        className={`dropzone ${dragging ? 'dragging' : ''}`}
        onClick={() => fileInput.current?.click()}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          addFiles(e.dataTransfer.files);
        }}
      >
        Drop images here or click to choose
        <input ref={fileInput} type="file" accept="image/*" multiple hidden onChange={(e) => { addFiles(e.target.files); e.target.value = ''; }} />
      </div>
      {thumbs.length > 0 && (
        <div className="thumbs">
          {thumbs.map((u, i) => (
            <div key={u} className="thumb">
              <img src={u} alt={images[i]?.name} />
              <span className="thumb-index">#{i}</span>
              <button type="button" title="Remove" onClick={() => onImagesChange(images.filter((_, j) => j !== i))}>×</button>
            </div>
          ))}
        </div>
      )}
      {images.length > 0 && (
        <div className="photo3d-box">
          <button
            type="button"
            disabled={busy3d || busy}
            title="Measures the photo itself (MoGe-2), cuts out each object (SAM 2) and builds the 3D scene from it"
            onClick={() => onPhoto3D({ image: images[0], prompt, model, full3d })}
          >
            {busy3d ? 'Building 3D from photo…' : `Build 3D from photo #0 (measured)`}
          </button>
          <label className="check">
            <input type="checkbox" checked={full3d} onChange={(e) => onFull3d(e.target.checked)} />
            Full 3D objects, seen from all sides (Hunyuan3D in ComfyUI, about 1 min per object)
          </label>
        </div>
      )}

      <label>Ollama model</label>
      {models.length > 0 ? (
        <select value={model} onChange={(e) => setModel(e.target.value)}>
          {models.map((m) => (
            <option key={m} value={m}>{m}</option>
          ))}
        </select>
      ) : (
        <input value={model} onChange={(e) => setModel(e.target.value)} placeholder="gemma4:e4b" />
      )}
      {images.length > 0 && <p className="hint">Images need a vision model, such as gemma4 or qwen3.5.</p>}

      <label className="check">
        <input type="checkbox" checked={refine} disabled={!hasScene} onChange={(e) => setRefine(e.target.checked)} />
        Change the current scene instead of starting over
      </label>

      <button type="submit" className="primary" disabled={busy || !prompt.trim()}>
        {busy ? 'Conceiving…' : refine && hasScene ? 'Update scene' : 'Build scene'}
      </button>
    </form>
  );
}
