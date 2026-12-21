# Three JS 2 Img 2 Video

Scaffold for a Three.js app that renders scenes to images and turns them into video,
with integrations for Ollama, ComfyUI, MiniMax and ffmpeg (more to come).

```
frontend/   React 19 + Vite + TypeScript + three / @react-three/fiber / drei
backend/    Python FastAPI, one route + service stub per integration
storage/    generated frames, images and videos (git-ignored)
```

## Run the backend (Windows PowerShell)
```
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
uvicorn app.main:app --reload --port 8000
```
API docs: http://localhost:8000/docs

## Run the frontend
```
cd frontend
npm install
npm run dev
```
Open http://localhost:5173. Requests to `/api` are proxied to the backend.

## Tests
```
cd backend && pytest
```
