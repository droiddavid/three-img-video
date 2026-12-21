import { useEffect, useState } from 'react';
import SceneCanvas from './components/SceneCanvas';
import { api } from './services/api';

export default function App() {
  const [health, setHealth] = useState<string>('checking...');

  useEffect(() => {
    api.health()
      .then((h) => setHealth(h.status))
      .catch(() => setHealth('backend offline'));
  }, []);

  return (
    <div className="layout">
      <SceneCanvas />
      <aside className="panel">
        <h3>Three JS 2 Img 2 Video</h3>
        <p>Backend: {health}</p>
        {/* Controls for Ollama, ComfyUI, MiniMax and ffmpeg go here. */}
      </aside>
    </div>
  );
}
