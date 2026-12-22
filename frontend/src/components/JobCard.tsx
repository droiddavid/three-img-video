import { useEffect, useState } from 'react';

export interface JobStep {
  label: string;
  state: 'done' | 'active' | 'todo';
}

interface Props {
  title: string;
  /** When the job started (Date.now()), for the running clock. */
  startedAt: number;
  steps?: JobStep[];
  /** What is happening right now (model, tokens, speed...). */
  detail?: string;
  /** 0-100 when known. */
  pct?: number | null;
  note?: string;
  stopping?: boolean;
  paused?: boolean;
  onStop: () => void;
  onPause?: () => void;
  onResume?: () => void;
}

const clock = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;

/** Live status of a long job, always on screen, with Stop (and Pause/Resume where the job supports it). */
export default function JobCard({ title, startedAt, steps, detail, pct, note, stopping, paused, onStop, onPause, onResume }: Props) {
  const [, tick] = useState(0);
  useEffect(() => {
    const t = setInterval(() => tick((n) => n + 1), 1000);
    return () => clearInterval(t);
  }, []);
  return (
    <div className="job-card" role="status">
      <div className="job-head">
        <strong>{title}</strong>
        <span className="job-clock">{clock((Date.now() - startedAt) / 1000)}</span>
      </div>
      {steps && (
        <ol className="job-steps">
          {steps.map((s) => (
            <li key={s.label} className={s.state}>
              <span className="dot">{s.state === 'done' ? '✓' : s.state === 'active' ? '●' : '○'}</span>
              {s.label}
            </li>
          ))}
        </ol>
      )}
      {pct != null && (
        <div className="job-bar">
          <div style={{ width: `${Math.max(2, Math.min(100, pct))}%` }} />
        </div>
      )}
      {detail && <div className="job-detail">{detail}</div>}
      {note && <div className="job-note">{note}</div>}
      <div className="job-buttons">
        {onPause && !paused && <button onClick={onPause} disabled={stopping}>Pause</button>}
        {onResume && paused && <button onClick={onResume} disabled={stopping}>Resume</button>}
        <button className="danger" onClick={onStop} disabled={stopping}>{stopping ? 'Stopping…' : 'Stop now'}</button>
      </div>
    </div>
  );
}
