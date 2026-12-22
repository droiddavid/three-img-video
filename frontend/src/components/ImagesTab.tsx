import type { GenerateImagesResult, MediaFile } from '../services/api';

export interface ImageBatch extends GenerateImagesResult {
  id: string;
  /** What the user typed when this batch was made (used when converting to 3D). */
  request: { prompt: string; instructions: string; model: string };
}

interface Props {
  batches: ImageBatch[];
  generating: boolean;
  progress: string;
  error: string | null;
  checkpoints: string[];
  checkpoint: string;
  onCheckpoint: (name: string) => void;
  aspect: 'landscape' | 'square' | 'portrait';
  onAspect: (a: 'landscape' | 'square' | 'portrait') => void;
  aiPrompt: boolean;
  onAiPrompt: (v: boolean) => void;
  selected: MediaFile | null;
  onSelect: (img: MediaFile, batch: ImageBatch) => void;
  onConvert: () => void;
  /** Measured photo-to-3D (MoGe-2 + SAM 2) instead of the language model designing the scene. */
  onConvertPhoto: () => void;
  /** Photo → 3D also makes full 3D models of the objects (Hunyuan3D in ComfyUI). */
  full3d: boolean;
  onFull3d: (v: boolean) => void;
  converting: boolean;
}

export default function ImagesTab(p: Props) {
  return (
    <div className="images-tab">
      <div className="toolbar">
        <button className="primary" disabled={!p.selected || p.converting} onClick={p.onConvert}>
          {p.converting ? 'Converting…' : 'Convert selected image to 3D'}
        </button>
        <button disabled={!p.selected || p.converting} onClick={p.onConvertPhoto}
          title="Measures the picture itself (MoGe-2) and cuts out each object (SAM 2): the 3D view matches the image">
          Photo → 3D (measured)
        </button>
        <label className="check" style={{ marginTop: 0 }}
          title="Hunyuan3D in ComfyUI makes each object a full 3D model, seen from all sides (about 1 min per object)">
          <input type="checkbox" checked={p.full3d} onChange={(e) => p.onFull3d(e.target.checked)} />
          Full 3D objects
        </label>
        <label className="check" style={{ marginTop: 0 }}>
          Checkpoint
          <select value={p.checkpoint} onChange={(e) => p.onCheckpoint(e.target.value)}>
            <option value="">Auto (first SDXL)</option>
            {p.checkpoints.map((c) => <option key={c} value={c}>{c}</option>)}
          </select>
        </label>
        <label className="check" style={{ marginTop: 0 }}>
          Shape
          <select value={p.aspect} onChange={(e) => p.onAspect(e.target.value as Props['aspect'])}>
            <option value="landscape">Landscape</option>
            <option value="square">Square</option>
            <option value="portrait">Portrait</option>
          </select>
        </label>
        <label className="check" style={{ marginTop: 0 }} title="The Ollama model turns your prompt and instructions into a detailed image prompt first">
          <input type="checkbox" checked={p.aiPrompt} onChange={(e) => p.onAiPrompt(e.target.checked)} />
          AI writes the image prompt
        </label>
      </div>
      {p.generating && <p className="hint">{p.progress || 'Generating…'}</p>}
      {p.error && <p className="error">{p.error}</p>}
      {!p.generating && p.batches.length === 0 && !p.error && (
        <p className="hint">Write a prompt on the left and press "Generate images". Pick the one you like, then convert it to 3D.</p>
      )}
      {p.batches.map((b) => (
        <section key={b.id} className="gen-batch">
          <h4>
            {b.checkpoint} · {b.width}×{b.height} · <em>{b.prompt}</em>
          </h4>
          {b.notes.map((n) => <p key={n} className="hint">{n}</p>)}
          <div className="gallery">
            {b.outputs.map((img, i) => (
              <figure
                key={img.url}
                className={p.selected?.url === img.url ? 'selected' : ''}
                onClick={() => p.onSelect(img, b)}
                title="Select this image"
              >
                <img src={img.url} alt={`Rendition ${i + 1}`} loading="lazy" />
                <figcaption>
                  #{i + 1}
                  {p.selected?.url === img.url ? ' · selected' : ''} · <a href={img.url} target="_blank" rel="noreferrer" onClick={(e) => e.stopPropagation()}>open</a>
                </figcaption>
              </figure>
            ))}
          </div>
        </section>
      ))}
    </div>
  );
}
