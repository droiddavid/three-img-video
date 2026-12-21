import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import SceneView, { type SceneHandle } from './components/SceneView';
import PromptPanel, { type PromptInput } from './components/PromptPanel';
import PlanPanel from './components/PlanPanel';
import MediaPanel from './components/MediaPanel';
import { api, errorText, type Status } from './services/api';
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
        <PromptPanel status={status} stage={stage} hasScene={!!record} images={images} onImagesChange={setImages} onSubmit={submit} />
      </aside>
      <main className="viewport">
        <SceneView spec={spec} buildKey={buildKey} imageUrls={imageUrls} handleRef={sceneRef} onBuilt={() => setStage('presenting')} />
        {stage === 'conceiving' && (
          <div className="overlay">
            <div>
              Conceiving the scene with Ollama…
              {progress && <div className="hint" style={{ textAlign: 'center', marginTop: 6 }}>{progress}</div>}
            </div>
          </div>
        )}
        {!status && <div className="banner">Backend offline. Start it on :8002 (see README).</div>}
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
