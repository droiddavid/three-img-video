import { useEffect, useMemo, useRef, useState, type RefObject } from 'react';
import type { SceneHandle } from './SceneView';
import type { SceneRecord, SceneSpec } from '../types/scene';
import type { Script, ShotSpec } from '../director/types';
import type { Stage } from '../director/stage';
import { recordFilm, type Recording } from '../director/record';
import { parseShotLine, shotWords, span } from '../director/shots';
import { namedSpots } from '../three/street';
import { api, errorText, wasStopped, type JobProgress, type Status } from '../services/api';

/** Make a movie in four steps, one main button each (progressive disclosure: the expert settings stay folded away).
 * 1 Place (words, a picture, or both) -> 2 Story (plain words; the AI writes the cast, timing and shot list) ->
 * 3 Blockout (the grey film with real cuts and lenses; pause anywhere and type what to change) ->
 * 4 Movie (numbered reference pictures, made by the AI when missing; MiniMax H3 paints it photoreal). */

interface Props {
  status: Status | null;
  spec: SceneSpec;
  record: SceneRecord | null;
  stage: Stage;
  sceneRef: RefObject<SceneHandle | null>;
  /** The picture of the place (also the place reference for the video model). */
  placePicture: File | null;
  onPlacePicture: (f: File | null) => void;
  onBuildPlace: (text: string, picture: File | null) => Promise<void>;
  buildingPlace: boolean;
  aspect: number | null;
}

type Step = 1 | 2 | 3 | 4;
type Busy = null | 'story' | 'film' | 'fix' | 'movie';
interface Pic { id: string; file: File; url: string; for: string }

const LENGTHS = [10, 20, 30, 60];
const VEHICLE_WORDS = /\b(car|bus|coach|truck|lorry|van|taxi|cab|tram|train|bike|bicycle|motorbike|motorcycle|scooter|boat|ship|tractor|ambulance|jeep|suv|pickup|minibus|trolley)\b/g;

const STEP_NAMES = ['Place', 'Story', 'Blockout', 'Movie'];
const clock = (t: number) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, '0')}`;

export default function MovieMaker({ status, spec, record, stage, sceneRef, placePicture, onPlacePicture, onBuildPlace, buildingPlace, aspect }: Props) {
  const [step, setStep] = useState<Step>(1);
  const [placeText, setPlaceText] = useState('');
  const [story, setStory] = useState('');
  const [length, setLength] = useState(20);
  const [script, setScript] = useState<Script | null>(null);
  const [shots, setShots] = useState<ShotSpec[]>([]);
  const [film, setFilm] = useState<Recording | null>(null);
  const [busy, setBusy] = useState<Busy>(null);
  const [progress, setProgress] = useState('');
  const [pct, setPct] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notes, setNotes] = useState<string[]>([]);
  const [fix, setFix] = useState('');
  const [look, setLook] = useState(false);
  const [editing, setEditing] = useState<number | null>(null);
  const [editText, setEditText] = useState('');
  const [time, setTime] = useState(0);
  const [pics, setPics] = useState<Pic[]>([]);
  const [quality, setQuality] = useState<'fast' | 'better'>('better');
  const [advanced, setAdvanced] = useState(false);
  const [guide, setGuide] = useState<'grey' | 'depth'>('grey');
  const [strength, setStrength] = useState(0.8);
  const [movie, setMovie] = useState<{ url: string; minutes: number; clips: number; lighter: string[]; made: { for: string; label: string; url: string }[] } | null>(null);
  const video = useRef<HTMLVideoElement | null>(null);
  const running = useRef<{ id: string; abort: AbortController; stop: boolean } | null>(null);
  const hasPlace = !!record;
  const placeUrl = useMemo(() => (placePicture ? URL.createObjectURL(placePicture) : null), [placePicture]);
  useEffect(() => () => { if (placeUrl) URL.revokeObjectURL(placeUrl); }, [placeUrl]);
  const models = status?.ollama.models ?? [];
  const spots = useMemo(() => namedSpots(spec.objects), [spec]);
  // what a shot can be on: the cast, named spots (an intersection) and the place's own things
  const names = useMemo(() => new Map<string, string>([
    ...spec.objects.map((o) => [o.id, o.label || o.id] as [string, string]),
    ...spots.map((p) => [p.id, p.id.replace(/_/g, ' ')] as [string, string]),
    ...(script?.actors ?? []).map((a) => [a.id, a.name || a.id] as [string, string]),
  ]), [script, spots, spec]);
  const subjects = useMemo(() => [
    ...(script?.actors ?? []).map((a) => ({
      id: a.id,
      words: [a.id.toLowerCase().replace(/_/g, ' '), (a.name || '').toLowerCase(),
        ...(a.kind === 'vehicle' ? (`${a.description} ${a.id}`.toLowerCase().match(VEHICLE_WORDS) ?? []) : [])].filter(Boolean),
    })),
    ...spots.map((p) => ({ id: p.id, words: [p.id.replace(/_/g, ' '), 'intersection', 'junction', 'crossroads', 'crossing', 'corner'] })),
    ...spec.objects.map((o) => ({ id: o.id, words: [o.id.toLowerCase().replace(/_/g, ' '), (o.label || '').toLowerCase()].filter(Boolean) })),
  ], [script, spots, spec]);
  useEffect(() => {
    stage.previewShot = !look;
  }, [stage, look]);

  // a new place: start the film again from the story
  useEffect(() => {
    setFilm(null);
    setMovie(null);
    if (script) void use(script);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [spec]);

  useEffect(() => {
    stage.previewShot = true;
    stage.onTime = (t) => setTime(t);
    return () => {
      stage.onTime = undefined;
    };
  }, [stage]);

  useEffect(() => () => pics.forEach((p) => URL.revokeObjectURL(p.url)), []); // eslint-disable-line react-hooks/exhaustive-deps

  const start = () => {
    const r = { id: crypto.randomUUID().replace(/-/g, ''), abort: new AbortController(), stop: false };
    running.current = r;
    setError(null);
    return r;
  };
  const stop = () => {
    const r = running.current;
    if (!r) return;
    r.stop = true;
    api.cancelJob(r.id).catch(() => undefined);
    r.abort.abort();
    setProgress('Stopping…');
  };
  const poll = (id: string, show: (p: JobProgress) => string) => {
    const t = setInterval(() => api.sceneProgress(id).then((p) => {
      if (p.phase === 'unknown') return;
      setProgress(show(p));
      if (p.pct != null) setPct(p.pct / 100);
    }).catch(() => undefined), 1500);
    return () => clearInterval(t);
  };

  const use = async (s: Script) => {
    setScript(s);
    const plan = await stage.load(s, spec.objects, spec.camera);
    setShots(stage.shots);
    setNotes([...(s.notes ?? []), ...plan.warnings]);
    return plan;
  };

  const floor = useMemo(() => {
    const fl = spec.objects.filter((o) => o.kind === 'floor' || /\bfloor\b/i.test(o.label));
    const src = fl.length ? fl : spec.objects;
    const xs = src.flatMap((o) => [o.position[0] - o.size[0] / 2, o.position[0] + o.size[0] / 2]);
    const zs = src.flatMap((o) => [o.position[2] - o.size[2] / 2, o.position[2] + o.size[2] / 2]);
    return xs.length ? { min: [Math.min(...xs), Math.min(...zs)], max: [Math.max(...xs), Math.max(...zs)] } : {};
  }, [spec]);

  /** Films the grey blockout with every cut and lens (the reference video for the movie). */
  const filmIt = async (s: Script, r = running.current ?? start()) => {
    const handle = sceneRef.current;
    if (!handle) return;
    setBusy('film');
    setPct(0);
    try {
      const rec = await recordFilm({
        handle, stage, script: s, aspect, cancelled: () => r.stop,
        onProgress: (text, k) => {
          setProgress(text);
          setPct(k);
        },
      });
      setFilm(rec);
      setMovie(null);
    } catch (e) {
      if (!r.stop) setError(errorText(e));
    } finally {
      setBusy(null);
      setProgress('');
      setPct(null);
    }
  };

  /** A shot changed by hand: used at once in the 3D view (no AI); the grey film is made again when asked. A shot
   * the stage cut in parts (too long for one clip) changes in all its parts. */
  const changeShot = (i: number, change: (s: ShotSpec) => ShotSpec, why: string) => {
    const was = shots[i];
    const same = (x: ShotSpec) => x.beat === was.beat && x.size === was.size && x.angle === was.angle && x.move === was.move && x.subject === was.subject;
    let a = i, b = i;
    while (a > 0 && same(shots[a - 1])) a--;
    while (b + 1 < shots.length && same(shots[b + 1])) b++;
    const list = shots.map((x, k) => (k >= a && k <= b ? { ...change(x), start: x.start, end: x.end } : x));
    stage.setShots(list);
    setShots(list);
    const next = { ...script!, shots: list };
    setScript(next);
    if (record?.id) api.directorSaveScript(record.id, next).catch(() => undefined);
    setFilm(null);
    setNotes((n) => [`${why} Press "Film the blockout again" when you are happy with it.`, ...n.filter((x) => !x.includes('Film the blockout again'))]);
  };

  /** Keep the view found by looking around as this shot's camera. */
  const keepView = () => {
    const pose = sceneRef.current?.viewPose();
    if (!pose || shotNow < 0) return;
    changeShot(shotNow, (x) => ({ ...x, camera: pose, move: x.move === 'static' || x.move === 'pan' ? x.move : 'static' }),
      `Shot ${shotNow + 1} now uses the view you chose.`);
    setLook(false);
  };

  /** A typed shot line ("0–4 s extreme wide shot, high angle, 18 mm, still camera, on the intersection") is applied
   * exactly as written. Returns false when the words are not a shot line (then the AI reads them). */
  const typedShot = (words: string, at: number | null) => {
    if (!shots.length) return false;
    const n = words.match(/\bshot\s*(\d+)/i);
    const i = n ? Math.min(shots.length - 1, Math.max(0, Number(n[1]) - 1)) : at != null ? stage.shotAt(at) : shotNow;
    if (i < 0) return false;
    const parsed = parseShotLine(words, shots[i], subjects);
    if (!parsed) return false;
    changeShot(i, (x) => ({ ...parsed, start: x.start, end: x.end }), `Shot ${i + 1} changed as you typed it.`);
    return true;
  };

  /** Story in plain words (or a typed correction, at the paused moment) -> the AI's script and shot list. */
  const direct = async (words: string, correction: boolean) => {
    if (!words.trim()) return;
    if (correction && typedShot(words, video.current && film ? video.current.currentTime : stage.time)) {
      setFix('');
      return;
    }
    const r = start();
    setBusy(correction ? 'fix' : 'story');
    setPct(null);
    setProgress(correction ? 'The director is making your change…' : 'The director is writing the film…');
    const unpoll = poll(r.id, (p) => `${p.step || 'writing'}${p.tokens ? ` · ${p.tokens} words so far` : ''}`);
    const at = correction ? (video.current && film ? video.current.currentTime : stage.time) : null;
    try {
      const res = await api.directorPlan({
        instructions: words,
        objects: spec.objects.map((o) => ({ id: o.id, label: o.label, kind: o.kind, position: o.position, size: o.size, rotation: o.rotation, count: o.count, style: o.style })),
        floor, camera: spec.camera, current: correction ? { ...script!, shots } : null, model: undefined,
        maxSeconds: length, focus: at != null ? { time: at, shot: stage.shotAt(at) } : null, place: placeText,
        jobId: r.id, signal: r.abort.signal,
      });
      unpoll();
      const plan = await use(res.script);
      if (record?.id) api.directorSaveScript(record.id, res.script).catch(() => undefined);
      setStep(3);
      if (correction) setFix('');
      if (plan && !r.stop) await filmIt(res.script, r);
    } catch (e) {
      if (!wasStopped(e)) setError(errorText(e));
    } finally {
      unpoll();
      setBusy(null);
      setProgress('');
      setPct(null);
    }
  };

  // ------------------------------------------------------------------ pictures, numbered as the video model sees them
  const placeSlot = placePicture && !pics.some((p) => p.for === 'setting');
  const slots = useMemo(() => {
    const out: { for: string; label: string; pic: Pic | null; place?: boolean }[] = [];
    for (const a of script?.actors ?? []) out.push({ for: a.id, label: a.name || a.id, pic: pics.find((p) => p.for === a.id) ?? null });
    out.push({ for: 'setting', label: 'The place', pic: pics.find((p) => p.for === 'setting') ?? null, place: true });
    for (const p of pics) if (!out.some((o) => o.for === p.for)) out.push({ for: p.for, label: labelFor(p.for), pic: p });
    return out;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [script, pics]);
  function labelFor(id: string) {
    return names.get(id) ?? script?.props?.find((p) => p.id === id)?.label ?? spec.objects.find((o) => o.id === id)?.label ?? id;
  }
  const setPic = (target: string, file: File | null) => {
    setPics((old) => {
      const rest = old.filter((p) => p.for !== target);
      if (!file) return rest;
      return [...rest, { id: crypto.randomUUID(), file, url: URL.createObjectURL(file), for: target }].slice(0, 9);
    });
  };
  const propTargets = useMemo(() => [
    ...(script?.props ?? []).map((p) => ({ value: p.id, label: p.label || p.id })),
    ...spec.objects.filter((o) => !['floor', 'wall', 'ceiling', 'terrain'].includes(o.kind)).map((o) => ({ value: o.id, label: o.label || o.id })),
  ].filter((t) => !pics.some((p) => p.for === t.value)), [script, spec, pics]);
  const [propFor, setPropFor] = useState('');

  const makeMovie = async () => {
    if (!film || !script) return;
    const refs = pics.map((p) => ({ file: p.file as Blob, for: p.for, label: labelFor(p.for) }));
    if (placeSlot && refs.length < 9) refs.push({ file: placePicture!, for: 'setting', label: 'the place' });
    const r = start();
    setBusy('movie');
    setPct(0);
    const t0 = Date.now();
    const unpoll = poll(r.id, (p) => `${p.step || 'working'} · ${clock((Date.now() - t0) / 1000)} so far`);
    try {
      const res = await api.directorVideo({
        recordingId: film.id, refs, prompt: '', control: guide, strength, endPercent: 0.75, quality, autoRefs: true,
        jobId: r.id, signal: r.abort.signal,
      });
      setMovie({ url: res.url, minutes: res.elapsed_s / 60, clips: res.clips ?? 1, lighter: res.lighter ?? [], made: res.auto_pictures ?? [] });
    } catch (e) {
      if (!wasStopped(e)) setError(errorText(e));
    } finally {
      unpoll();
      setBusy(null);
      setProgress('');
      setPct(null);
    }
  };

  /** The pictures the AI made become the user's own, so the next take has the same faces and place. */
  const keepMade = async () => {
    if (!movie) return;
    for (const m of movie.made) {
      const blob = await (await fetch(m.url)).blob();
      setPic(m.for, new File([blob], m.url.split('/').pop() || 'ref.png', { type: blob.type }));
    }
    setMovie({ ...movie, made: [] });
  };

  const duration = film ? film.frames / film.fps : stage.duration;
  // clips of up to 8 s, cut where the film cuts; per clip about 3 min to load H3, then each step (rough, 8 GB card)
  const clips = Math.max(1, Math.ceil(duration / 7));
  const estimate = clips * (3 + (quality === 'fast' ? 4 * 1.5 : 8 * 3));
  const shotNow = shots.length ? stage.shotAt(time) : -1;
  const canGo = (s: Step) => s === 1 || (s === 2 && hasPlace) || (s === 3 && !!script) || (s === 4 && !!film);
  const seek = (t: number) => {
    if (video.current && film) video.current.currentTime = t;
    stage.setTime(t);
  };

  return (
    <section className="panel maker">
      <ol className="steps" aria-label="Steps">
        {STEP_NAMES.map((n, i) => {
          const s = (i + 1) as Step;
          return (
            <li key={n}>
              <button className={step === s ? 'active' : canGo(s) && s < step ? 'done' : ''} disabled={!canGo(s) || !!busy} onClick={() => setStep(s)}>
                <span className="num">{s}</span> {n}
              </button>
            </li>
          );
        })}
      </ol>

      {step === 1 && (
        <div className="step">
          <h2>Where does your film happen?</h2>
          <p className="hint">Describe the place, add a picture of it, or both. A picture is best for places that are hard to describe.</p>
          <textarea rows={3} value={placeText} placeholder="e.g. A busy city street on a sunny morning, shops on both sides" onChange={(e) => setPlaceText(e.target.value)} />
          <label className="picture-pick">
            {placeUrl ? <img src={placeUrl} alt="The place" /> : <span>+ Add a picture of the place (optional)</span>}
            <input type="file" accept="image/*" hidden onChange={(e) => onPlacePicture(e.target.files?.[0] ?? null)} />
          </label>
          {placePicture && <button className="linklike" onClick={() => onPlacePicture(null)}>Remove picture</button>}
          <button className="primary" disabled={buildingPlace || (!placeText.trim() && !placePicture)} onClick={() => void onBuildPlace(placeText, placePicture)}>
            {buildingPlace ? 'Building the place…' : hasPlace ? 'Build it again' : 'Build the place'}
          </button>
          {hasPlace && !buildingPlace && <button className="primary next" onClick={() => setStep(2)}>Next: the story →</button>}
        </div>
      )}

      {step === 2 && (
        <div className="step">
          <h2>What happens?</h2>
          <p className="hint">Say it in your own words. One line is enough: the AI picks the people, cars, timing and camera shots. You can also write a lot.</p>
          <textarea rows={5} value={story} placeholder="e.g. Two friends race each other down the street and the bus nearly catches them." onChange={(e) => setStory(e.target.value)} />
          <div className="row">
            <span>About how long?</span>
            {LENGTHS.map((l) => (
              <button key={l} className={`chip ${length === l ? 'active' : ''}`} onClick={() => setLength(l)}>{l} s</button>
            ))}
          </div>
          {!models.length && <p className="warn">The writing AI (Ollama) is not running.</p>}
          <button className="primary" disabled={!!busy || !story.trim()} onClick={() => void direct(story, false)}>
            {busy === 'story' ? 'Writing…' : script ? 'Write it again' : 'Make the blockout'}
          </button>
        </div>
      )}

      {step === 3 && (
        <div className="step">
          <h2>Your blockout</h2>
          <p className="hint">A grey test film with the real cuts and lenses. Pause where something is wrong and type what to change.</p>
          {film?.videos.grey ? (
            <video ref={video} className="blockout" src={film.videos.grey} controls
              onTimeUpdate={(e) => {
                const t = e.currentTarget.currentTime;
                setTime(t);
                stage.setTime(t);
              }} />
          ) : (
            <div className="row">
              <button onClick={() => { if (stage.time >= stage.duration - 0.01) stage.setTime(0); stage.playing = !stage.playing; }}>
                {stage.playing ? 'Pause' : 'Play in the 3D view'}
              </button>
              <span className="muted">{clock(time)} / {clock(stage.duration)}</span>
            </div>
          )}
          <div className="viewmode" role="group" aria-label="What the big view shows">
            <button className={!look ? 'on' : ''} onClick={() => setLook(false)}>Camera view</button>
            <button className={look ? 'on' : ''} onClick={() => { video.current?.pause(); setLook(true); }}>Look around the stage</button>
          </div>
          {look && (
            <p className="hint">
              Drag to turn, scroll to zoom, right-drag to slide.{' '}
              {shotNow >= 0 && <button className="primary small" onClick={keepView}>Use this view for shot {shotNow + 1}</button>}
            </p>
          )}
          {shots.length > 0 && (
            <div className="shot-strip" title="The shots: click one to jump to it">
              {shots.map((s, i) => (
                <button key={i} className={i === shotNow ? 'on' : ''} style={{ flexGrow: Math.max(0.5, (s.end ?? s.start) - s.start) }}
                  title={`${span(s)}: ${shotWords(s, names)}`} onClick={() => seek(s.start + 0.01)}>
                  {i + 1}
                </button>
              ))}
            </div>
          )}
          {shotNow >= 0 && shots[shotNow] && (
            <p className="shot-now"><b>Shot {shotNow + 1}</b> · {span(shots[shotNow])} · {shots[shotNow].camera ? 'your own camera view' : shotWords(shots[shotNow], names)}{shots[shotNow].beat ? `. ${shots[shotNow].beat}` : ''}</p>
          )}
          <div className="fix">
            <label htmlFor="fix">Change something at {clock(time)}{shotNow >= 0 ? ` (shot ${shotNow + 1})` : ''}:</label>
            <textarea id="fix" rows={2} value={fix} placeholder="e.g. The bus should come sooner. Show the runner's face here."
              onChange={(e) => setFix(e.target.value)}
              onFocus={() => video.current?.pause()}
              onKeyDown={(e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); void direct(fix, true); } }} />
            <button disabled={!!busy || !fix.trim()} onClick={() => void direct(fix, true)}>{busy === 'fix' ? 'Changing…' : 'Change it'}</button>
          </div>
          <details>
            <summary>Shot list ({shots.length} shots, written by the AI)</summary>
            <ol className="shot-list">
              {shots.map((s, i) => (
                <li key={i}>
                  <button className="linklike" onClick={() => seek(s.start + 0.01)}>{span(s)}</button>{' '}
                  {editing === i ? (
                    <span className="shot-edit">
                      <textarea rows={2} value={editText} onChange={(e) => setEditText(e.target.value)} />
                      <button className="primary small" onClick={() => {
                        const words = editText;
                        setEditing(null);
                        if (!typedShot(`shot ${i + 1}: ${words}`, null)) void direct(`Shot ${i + 1}: ${words}`, true);
                      }}>Use it</button>
                      <button className="small" onClick={() => setEditing(null)}>Cancel</button>
                    </span>
                  ) : (
                    <>
                      {s.camera ? 'your own camera view' : shotWords(s, names)}.{s.beat ? ` ${s.beat}` : ''}{' '}
                      <button className="linklike" disabled={!!busy} onClick={() => { setEditing(i); setEditText(`${shotWords(s, names)}.${s.beat ? ` ${s.beat}` : ''}`); }}>edit</button>
                    </>
                  )}
                </li>
              ))}
            </ol>
          </details>
          {notes.length > 0 && (
            <details>
              <summary>Notes from the stage ({notes.length})</summary>
              <ul className="notes">{notes.map((n, i) => <li key={i}>{n}</li>)}</ul>
            </details>
          )}
          {!film && !busy && script && <button onClick={() => void filmIt(script)}>Film the blockout again</button>}
          <button className="primary next" disabled={!film || !!busy} onClick={() => setStep(4)}>Looks good: make it real →</button>
        </div>
      )}

      {step === 4 && (
        <div className="step">
          <h2>Make it real</h2>
          <p className="hint">These numbered pictures tell the video model how everyone and everything looks. Empty ones are made for you.</p>
          <div className="ref-grid">
            {slots.map((s, i) => (
              <label key={s.for} className="ref-slot" title={s.pic ? 'Click to change the picture' : 'Click to add your own picture'}>
                <span className="ref-num">{i + 1}</span>
                {s.pic ? <img src={s.pic.url} alt={s.label} />
                  : s.place && placeUrl ? <img src={placeUrl} alt="The place" />
                  : <span className="ref-empty">AI makes this</span>}
                <span className="ref-label">{s.label}</span>
                <input type="file" accept="image/*" hidden onChange={(e) => setPic(s.for, e.target.files?.[0] ?? null)} />
              </label>
            ))}
          </div>
          {propTargets.length > 0 && slots.length < 9 && (
            <div className="row">
              <select value={propFor} onChange={(e) => setPropFor(e.target.value)} aria-label="Add a picture of">
                <option value="">+ Add a picture of a thing…</option>
                {propTargets.map((t) => <option key={t.value} value={t.value}>{t.label}</option>)}
              </select>
              {propFor && (
                <label className="button">Choose picture
                  <input type="file" accept="image/*" hidden onChange={(e) => { setPic(propFor, e.target.files?.[0] ?? null); setPropFor(''); }} />
                </label>
              )}
            </div>
          )}
          <div className="row">
            <span>Quality</span>
            <button className={`chip ${quality === 'fast' ? 'active' : ''}`} onClick={() => setQuality('fast')}>Quick test</button>
            <button className={`chip ${quality === 'better' ? 'active' : ''}`} onClick={() => setQuality('better')}>Best</button>
          </div>
          <p className="muted">{clock(duration)} of film in {clips} {clips === 1 ? 'part' : 'parts'}: roughly {Math.round(estimate)} minutes on this computer.</p>
          <details open={advanced} onToggle={(e) => setAdvanced((e.target as HTMLDetailsElement).open)}>
            <summary>Advanced</summary>
            <label className="row">Guide
              <select value={guide} onChange={(e) => setGuide(e.target.value as 'grey' | 'depth')}>
                <option value="grey">grey blockout</option>
                <option value="depth">depth</option>
              </select>
            </label>
            <label className="row">Guide strength {strength.toFixed(2)}
              <input type="range" min={0.3} max={1} step={0.05} value={strength} onChange={(e) => setStrength(Number(e.target.value))} />
            </label>
          </details>
          <button className="primary" disabled={!!busy || !film || !status?.comfyui.online} onClick={() => void makeMovie()}>
            {busy === 'movie' ? 'Making the movie…' : movie ? 'Make it again' : 'Make the movie'}
          </button>
          {!status?.comfyui.online && <p className="warn">ComfyUI is not running.</p>}
          {movie && (
            <div className="result">
              <video src={movie.url} controls />
              <p className="muted">Made in {Math.round(movie.minutes)} min ({movie.clips} {movie.clips === 1 ? 'part' : 'parts'}). <a href={movie.url} download>Download</a></p>
              {movie.lighter.length > 0 && <ul className="notes">{movie.lighter.map((n, i) => <li key={i}>{n}</li>)}</ul>}
              {movie.made.length > 0 && <button onClick={() => void keepMade()}>Keep these faces and places for the next take</button>}
              <p className="hint">Something wrong? Go back to <button className="linklike" onClick={() => setStep(3)}>the blockout</button>, pause there and type the change.</p>
            </div>
          )}
        </div>
      )}

      {busy && (
        <div className="working">
          <div className="bar"><div style={{ width: `${Math.round((pct ?? 0) * 100)}%` }} className={pct == null ? 'indeterminate' : ''} /></div>
          <p>{progress || 'Working…'}</p>
          <button className="linklike" onClick={stop}>Stop</button>
        </div>
      )}
      {error && <p className="error">{error}</p>}
    </section>
  );
}
