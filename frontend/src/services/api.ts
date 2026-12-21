import axios from 'axios';

const http = axios.create({ baseURL: '/api' });

export const api = {
  health: () => http.get<{ status: string }>('/health').then((r) => r.data),
  // Placeholders, wired to backend stubs:
  ollamaGenerate: (prompt: string) => http.post('/ollama/generate', { prompt }).then((r) => r.data),
  comfyuiQueue: (workflow: unknown) => http.post('/comfyui/queue', { workflow }).then((r) => r.data),
  minimaxVideo: (prompt: string, imageUrl?: string) =>
    http.post('/minimax/video', { prompt, image_url: imageUrl }).then((r) => r.data),
  ffmpegStitch: (frameDir: string, fps = 30) => http.post('/ffmpeg/stitch', { frame_dir: frameDir, fps }).then((r) => r.data),
};
