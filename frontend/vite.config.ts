import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// /api and /media are forwarded to the Python backend during development.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': 'http://127.0.0.1:8002',
      '/media': 'http://127.0.0.1:8002',
    },
  },
});
