# Three JS 2 Img 2 Video

Type a prompt, attach reference images, add build instructions, and a local Ollama model
**conceives** a scene plan. three.js then **draws** it piece by piece and **presents** it with a slow orbit.
From there you can grab a PNG snapshot, record a turntable MP4 with ffmpeg, animate the
snapshot with MiniMax, or push it through a ComfyUI workflow.

```
frontend/   React 19 + Vite + TypeScript + three / @react-three/fiber / drei   (http://localhost:5173)
backend/    Python FastAPI                                                      (http://localhost:8002)
storage/    generated scenes, images and videos (git-ignored, served at /media)
```

## How it works
1. `POST /api/scenes/generate` sends prompt + instructions + images (base64) to Ollama `/api/chat`
   with a JSON schema in `format` (structured output). The system prompt is in
   `backend/app/services/scene_prompt.py`.
2. The reply is validated and cleaned up (`backend/app/models/scene.py`), retried once if it isn't valid JSON,
   and saved to `storage/scenes/`.
3. The frontend turns each object into three.js meshes (`frontend/src/three/builders.ts`).
   Kinds: floor, wall, window, door, ceiling, sofa, chair, table, bed, shelf, cabinet, lamp, plant,
   rug, picture, tv, plus primitives box, sphere, cylinder, cone, torus, plane.
   `image_index` lets the model put one of your uploaded images on a picture, tv, rug or wall.
4. "Change the current scene" sends the current scene back so you can say things like "make the sofa green".
5. "Edit JSON" lets you tweak the scene by hand and rebuild it.

## Requirements
- Node 20+ and Python 3.11+
- [Ollama](https://ollama.com) running, with a model pulled. Use a vision model (gemma4, qwen3.5) when attaching images.
- ffmpeg on PATH for turntable videos (optional)
- ComfyUI on :8188 (optional), MiniMax API key (optional)

## First-time setup (Windows Command Prompt)

### Backend (FastAPI on port 8002)
```
cd %USERPROFILE%\develop\three-img-video\backend
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env
```
Your prompt now starts with `(.venv)`. Open `backend\.env` in an editor to set the Ollama model, MiniMax key, etc.
(In PowerShell instead of cmd, activate with `.venv\Scripts\Activate.ps1`.)

### Frontend (Vite on port 5173), in a second Command Prompt window
```
cd %USERPROFILE%\develop\three-img-video\frontend
npm install
```

## Every time you run it
Make sure Ollama is running (`ollama list` should show your models).

Window 1, backend:
```
cd %USERPROFILE%\develop\three-img-video\backend
.venv\Scripts\activate.bat
python run.py
```
(`python run.py` is the same as `uvicorn app.main:app --reload --port 8002`.)
Check http://localhost:8002/api/health shows `{"status":"ok"}`. API docs: http://localhost:8002/docs.

Window 2, frontend:
```
cd %USERPROFILE%\develop\three-img-video\frontend
npm run dev
```
Open http://localhost:5173. `/api` and `/media` are proxied to the backend on 8002.
Stop either one with Ctrl+C. Leave the venv with `deactivate`.

To change the backend port, edit `PORT` in `backend\.env` and the two URLs in `frontend\vite.config.ts`.

## Integrations
| Service | Endpoint | Notes |
|---|---|---|
| Ollama | `POST /api/scenes/generate`, `GET /api/ollama/models` | `OLLAMA_URL`, `OLLAMA_MODEL`, `OLLAMA_NUM_CTX` |
| ffmpeg | `POST /api/video/turntable` | 150 frames captured in the browser, encoded to H.264 MP4 at 30 fps |
| MiniMax | `POST /api/minimax/video`, `GET /api/minimax/video/{task_id}` | image-to-video from the latest snapshot. `MINIMAX_VIDEO_MODEL` defaults to `MiniMax-Hailuo-2.3`; set it to the H3 model id when your account has it |
| ComfyUI | `POST /api/comfyui/photoreal`, `GET /api/comfyui/options` | built-in photoreal workflow: the three.js snapshot is run through img2img with your checkpoint, and a depth pass rendered by three.js drives a depth ControlNet if you pick one. `COMFYUI_URL` defaults to 8000 (ComfyUI Desktop); portable installs use 8188 |
| MiniMax H3 (local, in ComfyUI) | `POST /api/comfyui/h3-still`, `GET /api/comfyui/h3-still/options` | re-shoots the photoreal image as a real-camera photo with your local MiniMax H3 weights: a short static ref2v clip (ref2va UNET + turbo LoRA, like the "Minimax H3 Ref 2 Img 2 Video" workflow) with one frame kept. Model files are found automatically. No account or API key |
| ComfyUI (custom) | `POST /api/comfyui/run` | paste an API-format workflow; `{{input_image}}` and `{{prompt}}` are filled in |

`GET /api/status` reports what is reachable; the UI shows it as dots.

## Photo to 3D (measured)

"Build 3D from photo" (left panel, once a reference image is added) and "Photo → 3D (measured)" (Images tab)
build the scene from the photo itself instead of asking the language model to design it:

1. Ollama names the things in the photo (chair, table, bookshelf...), then is unloaded to free the GPU.
2. **MoGe-2** (Microsoft; code MIT, model weights CC BY-NC-SA 4.0 = non-commercial) measures the photo: a 3D point in metres for every pixel and the camera's field of view.
3. **Grounding DINO** finds each named thing and **SAM 2** cuts it out exactly.
4. The floor, walls and ceiling are found as flat planes; the scene is turned upright (floor at y = 0).
   Every object becomes a mesh textured with its piece of the photo; its exact outline is the texture's alpha,
   and points blended across outlines (which turn into streaks from the side) are dropped.
   ComfyUI then paints the objects out of the photo (inpainting with one of your checkpoints; a quick OpenCV fill
   if ComfyUI is off). Floor, walls and ceiling are flat sheets exactly on their planes, trimmed where they meet,
   textured with that painted photo, with holes wherever the photo looks through them (windows, doorways). What
   is seen outside gets a backdrop, so turning the camera shows no black holes behind furniture.
5. Optional **Full 3D objects**: each object's cut-out goes through **Hunyuan3D-2** in ComfyUI, is fitted to
   the measured points and coloured from the photo, so it can be seen from all sides.

It runs in a separate process with ComfyUI Desktop's own Python (`Documents\ComfyUI\.venv`), which already has
PyTorch with CUDA, transformers and SAM 2, so nothing has to be installed in the backend's venv. If your ComfyUI
lives elsewhere, set `VISION_PYTHON` in `backend\.env` to its `python.exe`.

First run downloads the models from Hugging Face (about 2.5 GB, once): MoGe-2 ViT-L, Grounding DINO tiny,
SAM 2.1 small. To download them ahead of time, or to check what your PC has:

```
"%USERPROFILE%\Documents\ComfyUI\.venv\Scripts\python.exe" backend\app\workers\photo3d_worker.py check --download
```

Full 3D objects need `hunyuan3d-dit-v2_fp16.safetensors` (4.6 GB) in `Documents\ComfyUI\models\checkpoints`
(from huggingface.co/Comfy-Org/hunyuan3D_2.0_repackaged, folder split_files). About 6 GB of VRAM, roughly a
minute per object.

Every long job (Build scene, Check & correct, Photo to 3D) shows a status card with **Stop now**;
Check & correct also has **Pause / Resume** (it holds at the next step).

## Tests
```
cd %USERPROFILE%\develop\three-img-video\backend
.venv\Scripts\activate.bat
pytest
```
