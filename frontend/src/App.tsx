import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import SceneView, { type SceneHandle } from './components/SceneView';
import PromptPanel, { type ImageGenInput, type PhotoInput, type PromptInput } from './components/PromptPanel';
import JobCard, { type JobStep } from './components/JobCard';
import ImagesTab, { type ImageBatch } from './components/ImagesTab';
import PlanPanel from './components/PlanPanel';
import MediaPanel from './components/MediaPanel';
import DirectorPanel from './components/DirectorPanel';
import MovieMaker from './components/MovieMaker';
import { Stage as DirectorStage } from './director/stage';
import RefinePanel, { type RefineSettings, type RoundView } from './components/RefinePanel';
import { api, errorText, wasStopped, type JobProgress, type MediaFile, type Status } from './services/api';
import { sampleScene } from './scenes/sampleScene';
import type { SceneRecord, SceneSpec, Stage } from './types/scene';

interface RefineTarget {
  file: File;
  prompt: string;
  instructions: string;
  description: string;
  model: string;
}

interface ActiveJob {
  kind: 'build' | 'photo' | 'refine';
  title: string;
  startedAt: number;
  steps?: JobStep[];
  detail?: string;
  pct?: number | null;
  note?: string;
  stopping?: boolean;
}

/** One line on what the model is doing: step, tokens, speed, GPU share. */
function describe(p: JobProgress): string {
  const what =
    p.phase === 'writing' ? `writing (${p.tokens} tokens)`
    : p.phase === 'thinking' ? `thinking (${p.thinking_tokens} tokens)`
    : p.phase === 'loading' ? 'loading the model / reading the input'
    : p.detail || '';
  const speed = p.tok_per_s ? ` · ${p.tok_per_s} tok/s` : '';
  const gpu = p.gpu_pct == null ? '' : p.gpu_pct >= 100 ? ' · 100% GPU' : ` · only ${p.gpu_pct}% on GPU, rest on CPU (slow)`;
  return [p.step, what].filter(Boolean).join(': ') + speed + gpu;
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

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
  // Check & correct (iterative refinement against the reference image)
  const [refineSettings, setRefineSettings] = useState<RefineSettings>({ maxRounds: 4, targetScore: 8, auto: true });
  const [refining, setRefining] = useState(false);
  const [job, setJob] = useState<ActiveJob | null>(null);
  const [paused, setPaused] = useState(false);
  const pausedRef = useRef(false);
  const [photoBusy, setPhotoBusy] = useState(false);
  const [overlay, setOverlay] = useState(false);
  const [overlayOpacity, setOverlayOpacity] = useState(0.5);
  const [full3d, setFull3d] = useState(false);
  const [rounds, setRounds] = useState<RoundView[]>([]);
  // Simple (the step-by-step movie maker) or Advanced (every tool, as before). Remembered.
  const [advancedUI, setAdvancedUI] = useState(() => localStorage.getItem('ui') === 'advanced');
  useEffect(() => localStorage.setItem('ui', advancedUI ? 'advanced' : 'simple'), [advancedUI]);
  const [bestRound, setBestRound] = useState<number | null>(null);
  const [refineMsg, setRefineMsg] = useState<string | null>(null);
  const [instant, setInstant] = useState(false);
  const target = useRef<RefineTarget | null>(null);
  const stopRefine = useRef(false);
  const builtResolve = useRef<(() => void) | null>(null);
  const roundsRef = useRef<RoundView[]>([]);
  roundsRef.current = rounds;

  // Director: the mannequins live in one Stage that the 3D view draws every frame.
  const director = useMemo(() => new DirectorStage(), []);
  if (import.meta.env.DEV) (window as unknown as { __stage: DirectorStage }).__stage = director; // for browser tests
  const [refAspect, setRefAspect] = useState<number | null>(null);
  useEffect(() => {
    if (!images[0]) return setRefAspect(null);
    let gone = false;
    createImageBitmap(images[0]).then((b) => { if (!gone) setRefAspect(b.width / b.height); b.close(); }).catch(() => undefined);
    return () => { gone = true; };
  }, [images]);

  const imageUrls = useMemo(() => images.map((f) => URL.createObjectURL(f)), [images]);
  /** The photo a measured stage was built from (its first image), for the overlay check. */
  const measuredPhoto = record?.source === 'photo3d' ? imageUrls[0] ?? null : null;
  useEffect(() => () => imageUrls.forEach((u) => URL.revokeObjectURL(u)), [imageUrls]);

  const refreshStatus = useCallback(() => {
    api.status().then(setStatus).catch(() => setStatus(null));
  }, []);

  useEffect(() => {
    refreshStatus();
    const t = setInterval(refreshStatus, 15000);
    return () => clearInterval(t);
  }, [refreshStatus]);

  const show = (next: SceneSpec, fast = false) => {
    setInstant(fast);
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

  /** Resolves when the scene that is being built has finished (or after a safety timeout). */
  const expectBuild = () =>
    new Promise<void>((res) => {
      builtResolve.current = res;
      setTimeout(res, 30_000);
    });

  // ---------------------------------------------------------------- running jobs: status, Stop, Pause
  /** The request that is running now: its job id (for /api/jobs/{id}/cancel) and a way to abort the HTTP call. */
  const running = useRef<{ id: string; abort: AbortController } | null>(null);
  const startRequest = () => {
    const ctl = { id: crypto.randomUUID().replace(/-/g, ''), abort: new AbortController() };
    running.current = ctl;
    return ctl;
  };
  const stopNow = () => {
    stopRefine.current = true;
    pausedRef.current = false;
    setPaused(false);
    setJob((j) => (j ? { ...j, stopping: true } : j));
    const r = running.current;
    if (r) {
      api.cancelJob(r.id).catch(() => undefined);
      r.abort.abort();
    }
  };
  const waitIfPaused = async () => {
    while (pausedRef.current && !stopRefine.current) await sleep(250);
  };
  /** Polls the job's progress every 1.5 s and hands it to onUpdate. Returns a function that stops polling. */
  const watch = (id: string, onUpdate: (p: JobProgress) => void) => {
    const t = setInterval(() => api.sceneProgress(id).then((p) => p.phase !== 'unknown' && onUpdate(p)).catch(() => undefined), 1500);
    return () => clearInterval(t);
  };

  /**
   * Check & correct: render the scene from its own camera, let the backend compare it with the reference image
   * (vision critique + measured layout/colour/depth), apply the model's corrections, rebuild, and repeat.
   * Stops at the target score, after 2 rounds without real gain, at the round limit, or when the user stops it.
   * Pause holds the loop at the next step boundary. The best-scoring version is shown at the end.
   */
  const refineLoop = async (startSpec: SceneSpec) => {
    const t = target.current;
    if (!t || refining) return;
    const { maxRounds, targetScore } = refineSettings;
    stopRefine.current = false;
    pausedRef.current = false;
    setPaused(false);
    setRefining(true);
    setRefineMsg(null);
    const prior = roundsRef.current;
    const first = prior.length ? prior[prior.length - 1].round + 1 : 1;
    let best = prior.reduce<RoundView | null>((b, r) => (!b || r.score > b.score ? r : b), null);
    let noGain = 0;
    let current = startSpec;
    let why = '';
    const loopStarted = Date.now();
    const STEPS = ['Render the scene', 'Compare with your image', 'Improve the scene', 'Rebuild'];
    const status = (i: number, active: number, detail = '', pct: number | null = null) => {
      const b = best ? `Best so far: ${best.score.toFixed(1)}/10 (round ${best.round}). ` : '';
      setJob({
        kind: 'refine', title: `Check & correct · round ${first + i} of ${first + maxRounds - 1}`, startedAt: loopStarted,
        steps: STEPS.map((label, k) => ({ label, state: k < active ? 'done' : k === active ? 'active' : 'todo' })),
        detail: b + detail, pct,
      });
    };
    // Render at the reference image's aspect so the two pictures line up region by region.
    let w = 768, h = 512;
    try {
      const bmp = await createImageBitmap(t.file);
      h = Math.max(256, Math.min(1024, Math.round((768 * bmp.height) / bmp.width / 8) * 8));
      bmp.close();
    } catch {
      /* keep 3:2 */
    }
    await sleep(400); // let the scene that was just shown mount
    try {
      for (let i = 0; i < maxRounds; i++) {
        const round = first + i;
        await waitIfPaused();
        if (stopRefine.current) {
          why = 'Stopped.';
          break;
        }
        const handle = sceneRef.current;
        if (!handle) throw new Error('3D view is not ready');
        status(i, 0, 'Rendering from the scene camera…');
        const shot = await handle.renderView(w, h);
        await waitIfPaused();
        if (stopRefine.current) {
          why = 'Stopped.';
          break;
        }
        const edit = i < maxRounds - 1;
        const req = startRequest();
        status(i, 1, 'Waiting for the vision model…');
        const unwatch = watch(req.id, (p) => {
          const improving = /improv|fixing/.test(p.step ?? '');
          status(i, improving ? 2 : 1, describe(p));
        });
        let res;
        try {
          res = await api.refine({
            scene: current, target: t.file, render: shot.image, renderDepth: shot.depth, prompt: t.prompt,
            instructions: t.instructions, imageDescription: t.description, model: t.model, round, edit, targetScore,
            jobId: req.id, signal: req.abort.signal,
          });
        } finally {
          unwatch();
          running.current = null;
        }
        const view: RoundView = { ...res, round, renderUrl: URL.createObjectURL(shot.image), scored: current };
        setRounds((rs) => [...rs, view]);
        if (!best || view.score > best.score + 0.25) {
          noGain = 0;
        } else {
          noGain += 1;
        }
        if (!best || view.score > best.score) best = view;
        setBestRound(best.round);
        if (view.score >= targetScore) {
          why = `Reached ${view.score.toFixed(1)}/10 (target ${targetScore}).`;
          break;
        }
        if (noGain >= 2) {
          why = 'Stopped: two rounds in a row without a real improvement.';
          break;
        }
        if (!res.scene) {
          why = `Used all ${maxRounds} rounds.`;
          break;
        }
        await waitIfPaused();
        if (stopRefine.current) {
          why = 'Stopped before applying the last corrections.';
          break;
        }
        current = res.scene;
        status(i, 3, `Round ${round} scored ${view.score.toFixed(1)}/10. Rebuilding with the corrections…`);
        const done = expectBuild();
        show(current, true);
        await done;
      }
    } catch (e) {
      why = wasStopped(e) || stopRefine.current ? 'Stopped.' : `Check & correct failed: ${errorText(e)}`;
    } finally {
      setRefining(false);
      setJob(null);
      pausedRef.current = false;
      setPaused(false);
    }
    if (best && best.scored !== current) {
      show(best.scored);
      why += ` Showing round ${best.round} (best, ${best.score.toFixed(1)}/10).`;
    } else if (best) {
      why += ` Showing round ${best.round} (${best.score.toFixed(1)}/10).`;
    }
    setRefineMsg(why.trim() || null);
  };

  const resetRounds = () => {
    roundsRef.current = [];
    setRounds([]);
    setBestRound(null);
    setRefineMsg(null);
  };

  const submit = async (input: PromptInput) => {
    if (input.images.length && !input.refine) {
      // A picture is measured, never guessed: depth, camera and every object come from the photo itself.
      await buildFromPhoto({ image: input.images[0], prompt: input.prompt, model: input.model, full3d });
      return;
    }
    setStage('conceiving');
    setError(null);
    setLastPrompt(input.prompt);
    const req = startRequest();
    const started = Date.now();
    setJob({ kind: 'build', title: `Designing the scene with ${input.model || 'Ollama'}`, startedAt: started, detail: 'Loading the model…' });
    const unwatch = watch(req.id, (p) => setJob((j) => (j && j.kind === 'build' ? { ...j, detail: describe(p) } : j)));
    try {
      const rec = await api.generateScene({ ...input, currentScene: input.refine ? spec : null, jobId: req.id, signal: req.abort.signal });
      setRecord(rec);
      show(rec.scene);
      resetRounds();
      target.current = input.images.length
        ? { file: input.images[0], prompt: input.prompt, instructions: input.instructions, description: rec.image_description ?? '', model: input.model }
        : null;
      if (target.current && refineSettings.auto) {
        unwatch();
        setJob(null);
        void refineLoop(rec.scene);
      }
    } catch (e) {
      if (wasStopped(e)) {
        setStage(record ? 'presenting' : 'drawing');
        setError('Stopped.');
      } else {
        setError(errorText(e));
        setStage('error');
      }
    } finally {
      unwatch();
      running.current = null;
      setJob((j) => (j && j.kind === 'build' ? null : j));
    }
  };

  /** Photo -> 3D measured from the photo itself (MoGe-2 + SAM 2, optional Hunyuan3D objects). */
  const buildFromPhoto = async (input: PhotoInput) => {
    setTab('stage');
    setError(null);
    setPhotoBusy(true);
    setLastPrompt(input.prompt);
    const req = startRequest();
    const started = Date.now();
    const steps = ['Name the objects', 'Measure the photo', 'Cut out objects', 'Floor & walls', 'Meshes', ...(input.full3d ? ['Full 3D objects'] : [])];
    const stepIndex = (s: string) =>
      /naming/.test(s) ? 0 : /measur/.test(s) ? 1 : /finding the objects|cutting/.test(s) ? 2 : /floor|wall/.test(s) ? 3
        : /full 3D/.test(s) ? 5 : /mesh|filling|done/.test(s) ? 4 : 0;
    const set = (stepText: string, detail: string, pct: number | null) => {
      const k = stepIndex(stepText);
      setJob({
        kind: 'photo', title: 'Building 3D from your photo', startedAt: started, pct,
        steps: steps.map((label, i) => ({ label, state: i < k ? 'done' : i === k ? 'active' : 'todo' })),
        detail: [stepText, detail].filter(Boolean).join(' · '),
        note: Date.now() - started < 120_000 ? 'The first run downloads the models (about 2.5 GB), so it takes longer.' : undefined,
      });
    };
    set('naming the objects in your photo', '', 1);
    const unwatch = watch(req.id, (p) => {
      const step = p.step ?? '';
      // while Ollama names the objects show its token stats; afterwards the worker's own detail line
      const detail = /naming/.test(step) ? describe(p).replace(`${step}: `, '') : p.detail ?? '';
      set(step, detail, p.pct ?? null);
    });
    try {
      const rec = await api.photo3d({ ...input, jobId: req.id, signal: req.abort.signal });
      setRecord(rec);
      target.current = null; // the scene is measured from the photo, nothing to correct
      resetRounds();
      show(rec.scene);
    } catch (e) {
      setError(wasStopped(e) ? 'Stopped.' : errorText(e));
    } finally {
      unwatch();
      running.current = null;
      setJob(null);
      setPhotoBusy(false);
    }
  };

  /** Images tab: measured photo-to-3D of the selected picture. */
  const convertSelectedPhoto = async () => {
    if (!selected) return;
    try {
      const blob = await fetch(selected.img.url).then((r) => {
        if (!r.ok) throw new Error(`Could not load ${selected.img.name}`);
        return r.blob();
      });
      const file = new File([blob], selected.img.name, { type: blob.type || 'image/png' });
      setImages([file]);
      const { prompt, model } = selected.batch.request;
      await buildFromPhoto({ image: file, prompt, model, full3d });
    } catch (e) {
      setError(errorText(e));
    }
  };

  /** Movie maker step 1: a picture is measured into a grey-box stage; words alone are designed by the AI. */
  const buildPlace = async (text: string, picture: File | null) => {
    const model = status?.ollama.default_model ?? '';
    if (picture) {
      setImages([picture]);
      await buildFromPhoto({ image: picture, prompt: text, model, full3d: false });
    } else {
      setImages([]);
      await submit({ prompt: text, instructions: '', model, images: [], refine: false });
    }
  };

  const modeSwitch = (
    <button className="mode-switch" onClick={() => setAdvancedUI(!advancedUI)}
      title={advancedUI ? 'Back to the step-by-step movie maker' : 'Show every tool (for experts)'}>
      {advancedUI ? 'Simple' : 'Advanced'}
    </button>
  );

  if (!advancedUI) {
    return (
      <div className="layout simple">
        <main className="viewport">
          <div className="viewport-body">
            <SceneView spec={spec} buildKey={buildKey} imageUrls={imageUrls} handleRef={sceneRef} instant={instant} stage={director}
              onBuilt={() => {
                setStage('presenting');
                builtResolve.current?.();
                builtResolve.current = null;
              }} />
            {job && (
              <JobCard title={job.title} startedAt={job.startedAt} steps={job.steps} detail={job.detail} pct={job.pct}
                note={job.note} stopping={job.stopping} onStop={stopNow} />
            )}
            {error && <div className="banner error-banner">{error}</div>}
            {!status && <div className="banner">Backend offline. Start it on :8002 (see README).</div>}
          </div>
        </main>
        <aside className="right">
          <MovieMaker status={status} spec={spec} record={record} stage={director} sceneRef={sceneRef}
            placePicture={images[0] ?? null} onPlacePicture={(f) => setImages(f ? [f] : [])}
            onBuildPlace={buildPlace} buildingPlace={stage === 'conceiving' || photoBusy} aspect={refAspect} />
          {modeSwitch}
        </aside>
      </div>
    );
  }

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
          onPhoto3D={buildFromPhoto}
          busy3d={photoBusy}
          full3d={full3d}
          onFull3d={setFull3d}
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
        <SceneView
          spec={spec}
          buildKey={buildKey}
          imageUrls={imageUrls}
          handleRef={sceneRef}
          instant={instant}
          stage={director}
          onBuilt={() => {
            setStage('presenting');
            builtResolve.current?.();
            builtResolve.current = null;
          }}
        />
        {tab === 'stage' && measuredPhoto && (
          <div className="photo-compare">
            <button
              className={overlay ? 'active' : ''}
              title="Go to the photo's camera and lay the photo over the stage to check they line up"
              onClick={() => {
                if (!overlay) sceneRef.current?.photoView();
                setOverlay(!overlay);
              }}
            >
              {overlay ? 'Hide photo' : 'Compare with photo'}
            </button>
            {overlay && (
              <input type="range" min={0} max={1} step={0.05} value={overlayOpacity} title="Photo opacity"
                onChange={(e) => setOverlayOpacity(Number(e.target.value))} />
            )}
          </div>
        )}
        {tab === 'stage' && measuredPhoto && overlay && (
          <div className="photo-overlay" style={{ opacity: overlayOpacity }}>
            <img src={measuredPhoto} alt="" />
          </div>
        )}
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
            onConvertPhoto={convertSelectedPhoto}
            full3d={full3d}
            onFull3d={setFull3d}
            converting={converting || stage === 'conceiving' || photoBusy}
          />
        )}
        {job && (
          <JobCard
            title={job.title}
            startedAt={job.startedAt}
            steps={job.steps}
            detail={job.detail}
            pct={job.pct}
            note={paused ? 'Paused. The current step finishes first; nothing new starts until you press Resume.' : job.note}
            stopping={job.stopping}
            paused={job.kind === 'refine' ? paused : undefined}
            onPause={job.kind === 'refine' ? () => { pausedRef.current = true; setPaused(true); } : undefined}
            onResume={job.kind === 'refine' ? () => { pausedRef.current = false; setPaused(false); } : undefined}
            onStop={stopNow}
          />
        )}
        {!status && <div className="banner">Backend offline. Start it on :8002 (see README).</div>}
        </div>
      </main>
      <aside className="right">
        {modeSwitch}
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
        <RefinePanel
          settings={refineSettings}
          onSettings={setRefineSettings}
          canStart={!!target.current && stage !== 'conceiving' && !refining}
          running={refining}
          progress={refining && job?.kind === 'refine' ? `${job.title}${paused ? ' (paused)' : ''}` : ''}
          rounds={rounds}
          bestRound={bestRound}
          message={refineMsg}
          onStart={() => void refineLoop(spec)}
          onStop={stopNow}
          onUse={(r) => show(r.scored)}
        />
        <DirectorPanel
          spec={spec}
          record={record}
          status={status}
          stage={director}
          sceneRef={sceneRef}
          reference={async () => images[0] ?? null}
          aspect={refAspect}
        />
        <MediaPanel status={status} sceneRef={sceneRef} defaultPrompt={lastPrompt || spec.title} spec={spec} />
      </aside>
    </div>
  );
}
