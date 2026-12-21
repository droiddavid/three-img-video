import { useState } from 'react';
import type { SceneRecord, SceneSpec, Stage } from '../types/scene';

interface Props {
  spec: SceneSpec;
  record: SceneRecord | null;
  stage: Stage;
  error: string | null;
  onRebuild: () => void;
  onApplyJson: (spec: SceneSpec) => void;
}

const STAGES: { key: Stage; label: string }[] = [
  { key: 'conceiving', label: 'Conceive' },
  { key: 'drawing', label: 'Draw' },
  { key: 'presenting', label: 'Present' },
];

export default function PlanPanel({ spec, record, stage, error, onRebuild, onApplyJson }: Props) {
  const [showJson, setShowJson] = useState(false);
  const [draft, setDraft] = useState('');
  const [jsonError, setJsonError] = useState<string | null>(null);
  const activeIdx = STAGES.findIndex((s) => s.key === stage);

  return (
    <section className="panel plan-panel">
      <ol className="stages">
        {STAGES.map((s, i) => (
          <li key={s.key} className={i < activeIdx ? 'done' : i === activeIdx ? 'active' : ''}>{s.label}</li>
        ))}
      </ol>
      {error && <p className="error">{error}</p>}

      <h2>{spec.title}</h2>
      {record && (
        <p className="hint">
          {record.model} · {record.elapsed_s}s · {spec.objects.length} objects
          {record.image_count ? ` · ${record.image_count} image(s)` : ''}
        </p>
      )}

      {record?.image_description && (
        <details className="image-description">
          <summary>What I saw in your image</summary>
          <pre style={{ whiteSpace: 'pre-wrap', fontFamily: 'inherit', fontSize: 13, margin: '6px 0' }}>{record.image_description}</pre>
        </details>
      )}

      {spec.plan.length > 0 && (
        <>
          <h3>Plan</h3>
          <ol className="plan">{spec.plan.map((p, i) => <li key={i}>{p}</li>)}</ol>
        </>
      )}

      <h3>Objects</h3>
      <ul className="objects">
        {spec.objects.map((o) => (
          <li key={o.id}>
            <span className="swatch" style={{ background: o.color }} />
            <strong>{o.label || o.id}</strong> <em>{o.kind}{o.style ? ` · ${o.style}` : ''}{o.count ? ` × ${o.count}` : ''}{o.group ? ` · ${o.group}` : ''}</em>
            <span className="dims">{o.size.map((n) => n.toFixed(2)).join(' × ')} m</span>
          </li>
        ))}
      </ul>

      <div className="row">
        <button type="button" onClick={onRebuild}>Replay build</button>
        <button
          type="button"
          onClick={() => {
            setDraft(JSON.stringify(spec, null, 2));
            setJsonError(null);
            setShowJson((v) => !v);
          }}
        >
          {showJson ? 'Hide JSON' : 'Edit JSON'}
        </button>
      </div>
      {showJson && (
        <>
          <textarea className="json" rows={16} value={draft} onChange={(e) => setDraft(e.target.value)} spellCheck={false} />
          {jsonError && <p className="error">{jsonError}</p>}
          <button
            type="button"
            onClick={() => {
              try {
                onApplyJson(JSON.parse(draft));
                setJsonError(null);
              } catch (e) {
                setJsonError(String(e));
              }
            }}
          >
            Apply JSON
          </button>
        </>
      )}
    </section>
  );
}
