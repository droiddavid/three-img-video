import type { RefineRound } from '../types/scene';

export interface RefineSettings {
  maxRounds: number;
  targetScore: number;
  auto: boolean;
}

export interface RoundView extends RefineRound {
  /** Object URL of the render that was scored. */
  renderUrl: string;
  /** The scene that was rendered and scored in this round. */
  scored: import('../types/scene').SceneSpec;
}

interface Props {
  settings: RefineSettings;
  onSettings: (s: RefineSettings) => void;
  canStart: boolean;
  running: boolean;
  progress: string;
  rounds: RoundView[];
  bestRound: number | null;
  message: string | null;
  onStart: () => void;
  onStop: () => void;
  onUse: (r: RoundView) => void;
}

const pct = (v: number | null | undefined) => (v == null ? '–' : `${Math.round(v)}%`);

/** Check and correct: render the scene from its camera, compare it with the reference image, let the model fix it, repeat. */
export default function RefinePanel({ settings, onSettings, canStart, running, progress, rounds, bestRound, message, onStart, onStop, onUse }: Props) {
  return (
    <section className="panel refine-panel">
      <h3>Check &amp; correct against the image</h3>
      <p className="hint">
        Each round renders the scene from its camera, compares it with the reference image (vision model, layout/colour
        measurements and, when available, a depth map), then edits the scene to close the gap. The best round is kept.
      </p>
      <div className="refine-settings">
        <label>
          Rounds
          <select value={settings.maxRounds} disabled={running} onChange={(e) => onSettings({ ...settings, maxRounds: Number(e.target.value) })}>
            {[1, 2, 3, 4, 5, 6, 8].map((n) => <option key={n} value={n}>{n}</option>)}
          </select>
        </label>
        <label>
          Stop at score
          <select value={settings.targetScore} disabled={running} onChange={(e) => onSettings({ ...settings, targetScore: Number(e.target.value) })}>
            {[6, 7, 8, 9].map((n) => <option key={n} value={n}>{n}/10</option>)}
          </select>
        </label>
      </div>
      <label className="check">
        <input type="checkbox" checked={settings.auto} onChange={(e) => onSettings({ ...settings, auto: e.target.checked })} />
        Run automatically after building from an image
      </label>
      {running ? (
        <button className="danger" onClick={onStop}>Stop now</button>
      ) : (
        <button onClick={onStart} disabled={!canStart} title={canStart ? '' : 'Build a scene from a reference image first'}>
          {rounds.length ? 'Run more rounds' : 'Start check & correct'}
        </button>
      )}
      {progress && <p className="hint">{progress}</p>}
      {message && <p className="hint">{message}</p>}
      <div className="rounds">
        {rounds.map((r) => (
          <div key={r.round} className={`round${r.round === bestRound ? ' best' : ''}`}>
            <img src={r.renderUrl} alt={`Round ${r.round} render`} />
            <div className="round-body">
              <div className="round-head">
                <strong>Round {r.round}</strong>
                <span className="score">{r.score.toFixed(1)}/10</span>
                {r.round === bestRound && <span className="badge">best</span>}
              </div>
              <div className="hint">
                match {pct(r.measured.overall)} · layout {pct(r.measured.layout)} · colour {pct(r.measured.colour)} · depth {r.depth_used ? pct(r.measured.depth) : 'n/a'}
              </div>
              {r.critique.differences.length > 0 && (
                <details>
                  <summary>{r.critique.differences.length} differences · {r.critique.actions.length} fixes</summary>
                  <ul>{r.critique.differences.map((d, i) => <li key={i}>{d}</li>)}</ul>
                  {r.critique.actions.length > 0 && (
                    <>
                      <div className="hint">Fixes applied for the next round:</div>
                      <ul>{r.critique.actions.map((d, i) => <li key={i}>{d}</li>)}</ul>
                    </>
                  )}
                </details>
              )}
              {!running && <button className="small" onClick={() => onUse(r)}>Use this version</button>}
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}
