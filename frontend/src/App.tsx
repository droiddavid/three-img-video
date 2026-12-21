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
    try {
      const rec = await api.generateScene({ ...input, currentScene: input.refine ? spec : null });
      setRecord(rec);
      show(rec.scene);
    } catch (e) {
      setError(errorText(e));
      setStage('error');
    }
  };

  return (
    <div className="layout">
      <aside className="left">
        <PromptPanel status={status} stage={stage} hasScene={!!record} images={images} onImagesChange={setImages} onSubmit={submit} />
      </aside>
      <main className="viewport">
        <SceneView spec={spec} buildKey={buildKey} imageUrls={imageUrls} handleRef={sceneRef} onBuilt={() => setStage('presenting')} />
        {stage === 'conceiving' && <div className="overlay">Conceiving the scene with Ollama…</div>}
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
