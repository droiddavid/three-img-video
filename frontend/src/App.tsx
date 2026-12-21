import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import SceneView, { type SceneHandle } from './components/SceneView';
import PromptPanel, { type ImageGenInput, type PromptInput } from './components/PromptPanel';
import ImagesTab, { type ImageBatch } from './components/ImagesTab';
import PlanPanel from './components/PlanPanel';
import MediaPanel from './components/MediaPanel';
import { api, errorText, type MediaFile, type Status } from './services/api';
import { sampleScene } from './scenes/sampleScene';
import type { SceneRecord, SceneSpec, Stage } from './types/scene';

export default function App() {
  const [status, setStatus] = useState<Status | null>(null);
  const [spec, setSpec] = useState<SceneSpec>(sampleScene);
  const [record, setRecord] = useState<SceneRecord | null>(null);
  const [stage, setStage] = useState<Stage>('drawing');
  const [error, setError] = useState<string | null>(null);
  const [buildKey, setBuildKey] = useState(0);
  const [images, setImages] = useState<File[]>([]);
  const [lastPrompt, setLastPrompt] = useState('');
  const [progress, setProgress] = useState<string>('');
  const sceneRef = useRef<SceneHandle | null>(null);
  // Image generation (tab 2)
  const [tab, setTab] = useState<'stage' | 'images'>('stage');
  const [batches, setBatches] = useState<ImageBatch[]>([]);
  const [genBusy, setGenBusy] = useState(false);
  const [genProgress, setGenProgress] = useState('');
  const [genError, setGenError] = useState<string | null>(null);
  const [checkpoints, setCheckpoints] = useState<string[]>([]);
  const [checkpoint, setCheckpoint] = useState('');
  const [aspect, setAspect] = useState<'landscape' | 'square' | 'portrait'>('landscape');
  const [aiPrompt, setAiPrompt] = useState(true);
  const [selected, setSelected] = useState<{ img: MediaFile; batch: ImageBatch } | null>(null);
  const [converting, setConverting] = useState(false);

  const imageUrls = useMemo(() => images.map((f) => URL.createObjectURL(f)), [images]);
  useEffect(() => () => imageUrls.forEach((u) => URL.revokeObjectURL(u)), [imageUrls]);

  const refreshStatus = useCallback(() => {
    api.status().then(setStatus).catch(() => setStatus(null));
  }, []);

  useEffect(() => {
    refreshStatus();
    const t = setInterval(refreshStatus, 15000);
    return () => clearInterval(t);
  }, [refreshStatus]);

  const show = (next: SceneSpec) => {
    setSpec(next);
    setBuildKey((k) => k + 1);
    setStage('drawing');
  };

  useEffect(() => {
    if (status?.comfyui.online && checkpoints.length === 0) {
      api.comfyuiOptions().then((o) => setCheckpoints(o.checkpoints.map((c) => c.name))).catch(() => undefined);
    }
  }, [status, checkpoints.length]);

  const generateImages = async (input: ImageGenInput) => {
    setTab('images');
    setGenBusy(true);
    setGenError(null);
    const started = Date.now();
    const tick = setInterval(() => {
      const s = Math.round((Date.now() - started) / 1000);
      const what = aiPrompt && s < 20 ? 'writing the image prompt, then rendering' : 'rendering with ComfyUI';
      setGenProgress(`${input.count} images · ${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')} · ${what}…`);
    }, 1000);
    try {
      const res = await api.generateImages({
        prompt: input.prompt, instructions: input.instructions, count: input.count,
        checkpoint: checkpoint || null, aspect, ai_prompt: aiPrompt, model: input.model || null,
      });
      if (res.checkpoints?.length) setCheckpoints(res.checkpoints);
      const batch: ImageBatch = { ...res, id: crypto.randomUUID(), request: { prompt: input.prompt, instructions: input.instructions, model: input.model } };
      setBatches((b) => [batch, ...b]);
      setSelected({ img: res.outputs[0], batch });
    } catch (e) {
      setGenError(errorText(e));
    } finally {
      clearInterval(tick);
      setGenBusy(false);
      setGenProgress('');
    }
  };

  /** Convert = the image flow: the model describes the selected image, then builds the scene from it + the prompt. */
  const convertSelected = async () => {
    if (!selected) return;
    setConverting(true);
    try {
      const blob = await fetch(selected.img.url).then((r) => {
        if (!r.ok) throw new Error(`Could not load ${selected.img.name}`);
        return r.blob();
      });
      const file = new File([blob], selected.img.name, { type: blob.type || 'image/png' });
      setImages([file]);
      setTab('stage');
      const { prompt, instructions, model } = selected.batch.request;
      await submit({ prompt, instructions, model, images: [file], refine: false });
    } catch (e) {
      setError(errorText(e));
      setStage('error');
    } finally {
      setConverting(false);
    }
  };

  const submit = async (input: PromptInput) => {
    setStage('conceiving');
    setError(null);
    setLastPrompt(input.prompt);
    const jobId = crypto.randomUUID().replace(/-/g, '');
    const started = Date.now();
    const fmt = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
    setProgress(`${input.model} · 0:00`);
    const poll = setInterval(() => {
      api.sceneProgress(jobId).then((p) => {
        const t = fmt((Date.now() - started) / 1000);
        const what =
          p.phase === 'writing' ? `writing the scene (${p.tokens} tokens)`
          : p.phase === 'thinking' ? `thinking (${p.thinking_tokens} tokens)`
          : p.phase === 'loading' ? 'loading the model / reading the prompt'
          : 'working';
        const speed = p.tok_per_s ? ` · ${p.tok_per_s} tok/s` : '';
        const gpu =
          p.gpu_pct == null ? ''
          : p.gpu_pct >= 100 ? ' · 100% GPU'
          : ` · only ${p.gpu_pct}% on GPU, rest on CPU (slow)`;
        const step = p.step ? `${p.step}: ` : '';
        setProgress(`${input.model} · ${t} · ${step}${what}${speed}${gpu}`);
      }).catch(() => undefined);
    }, 2000);
    try {
      const rec = await api.generateScene({ ...input, currentScene: input.refine ? spec : null, jobId });
      setRecord(rec);
      show(rec.scene);
    } catch (e) {
      setError(errorText(e));
      setStage('error');
    } finally {
      clearInterval(poll);
      setProgress('');
    }
  };

  return (
    <div className="layout">
      <aside className="left">
        <PromptPanel
          status={status}
          stage={stage}
          hasScene={!!record}
          images={images}
          onImagesChange={setImages}
          onSubmit={(input) => {
            setTab('stage');
            submit(input);
          }}
          onGenerateImages={generateImages}
          generatingImages={genBusy}
          comfyOnline={!!status?.comfyui.online}
        />
      </aside>
      <main className="viewport">
        <div className="tabs">
          <button className={tab === 'stage' ? 'active' : ''} onClick={() => setTab('stage')}>1 · 3D stage</button>
          <button className={tab === 'images' ? 'active' : ''} onClick={() => setTab('images')}>
            2 · Images
            {genBusy ? <span className="badge">…</span> : batches.length > 0 && <span className="badge">{batches.reduce((n, b) => n + b.outputs.length, 0)}</span>}
          </button>
        </div>
        <div className="viewport-body">
        <SceneView spec={spec} buildKey={buildKey} imageUrls={imageUrls} handleRef={sceneRef} onBuilt={() => setStage('presenting')} />
        {tab === 'images' && (
          <ImagesTab
            batches={batches}
            generating={genBusy}
            progress={genProgress}
            error={genError}
            checkpoints={checkpoints}
            checkpoint={checkpoint}
            onCheckpoint={setCheckpoint}
            aspect={aspect}
            onAspect={setAspect}
            aiPrompt={aiPrompt}
            onAiPrompt={setAiPrompt}
            selected={selected?.img ?? null}
            onSelect={(img, batch) => setSelected({ img, batch })}
            onConvert={convertSelected}
            converting={converting || stage === 'conceiving'}
          />
        )}
        {stage === 'conceiving' && (
          <div className="overlay">
            <div>
              Conceiving the scene with Ollama…
              {progress && <div className="hint" style={{ textAlign: 'center', marginTop: 6 }}>{progress}</div>}
            </div>
          </div>
        )}
        {!status && <div className="banner">Backend offline. Start it on :8002 (see README).</div>}
        </div>
      </main>
      <aside className="right">
        <PlanPanel
          spec={spec}
          record={record}
          stage={stage}
          error={error}
          onRebuild={() => show(spec)}
          onApplyJson={(s) =>
            api.validate(s).then(show).catch((e) => setError(errorText(e)))
          }
        />
        <MediaPanel status={status} sceneRef={sceneRef} defaultPrompt={lastPrompt || spec.title} spec={spec} />
      </aside>
    </div>
  );
}
