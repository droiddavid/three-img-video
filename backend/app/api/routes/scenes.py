import base64
import json
import time

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.core.config import settings
from app.core.files import new_name
from app.models.scene import SceneSpec
from app.services.ollama_service import OllamaError, OllamaService

router = APIRouter(prefix="/scenes", tags=["scenes"])

# Live progress of running generations, keyed by a client-chosen id (polled by the UI).
PROGRESS: dict[str, dict] = {}

MAX_IMAGE_BYTES = 15 * 1024 * 1024


@router.post("/generate")
async def generate_scene(
    prompt: str = Form(...),
    instructions: str = Form(""),
    model: str = Form(""),
    current_scene: str = Form(""),
    job_id: str = Form(""),
    images: list[UploadFile] = File(default=[]),
):
    """Prompt + optional images + build instructions -> scene spec (JSON) for three.js."""
    if not prompt.strip():
        raise HTTPException(400, "Prompt is empty")

    images_b64: list[str] = []
    for img in images:
        data = await img.read()
        if not data:
            continue
        if len(data) > MAX_IMAGE_BYTES:
            raise HTTPException(413, f"{img.filename} is larger than 15 MB")
        images_b64.append(base64.b64encode(data).decode())

    current = None
    if current_scene.strip():
        try:
            current = json.loads(current_scene)
        except json.JSONDecodeError as e:
            raise HTTPException(400, f"current_scene is not JSON: {e}") from e

    started = time.perf_counter()
    job = job_id[:64] if job_id.replace("-", "").isalnum() else ""

    def progress(stats: dict) -> None:
        if job:
            PROGRESS[job] = {**stats, "elapsed_s": round(time.perf_counter() - started, 1)}

    if job:
        PROGRESS[job] = {"phase": "loading", "tokens": 0, "thinking_tokens": 0, "elapsed_s": 0}
    try:
        svc = OllamaService()
        spec = await svc.design_scene(prompt, instructions, images_b64, current, model or None, on_progress=progress)
    except OllamaError as e:
        raise HTTPException(502, str(e)) from e
    finally:
        PROGRESS.pop(job, None)
    elapsed = round(time.perf_counter() - started, 1)

    scene_id = new_name("scene", "")
    record = {"id": scene_id, "prompt": prompt, "instructions": instructions, "model": model or settings.ollama_model,
              "image_count": len(images_b64), "image_description": svc.last_image_description,
              "elapsed_s": elapsed, "scene": spec.model_dump()}
    (settings.scenes_dir / f"{scene_id}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


@router.get("/progress/{job_id}")
def scene_progress(job_id: str):
    return PROGRESS.get(job_id, {"phase": "unknown"})


@router.get("/{scene_id}")
def get_scene(scene_id: str):
    p = settings.scenes_dir / f"{scene_id}.json"
    if not scene_id.replace("_", "").isalnum() or not p.is_file():
        raise HTTPException(404, "Scene not found")
    return json.loads(p.read_text(encoding="utf-8"))


@router.post("/validate")
def validate_scene(scene: dict):
    """Normalise a hand-edited scene the same way model output is normalised."""
    return SceneSpec.model_validate(scene).model_dump()
