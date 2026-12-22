import base64
import hashlib
import json
import time

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.core import jobs
from app.core.config import settings
from app.core.files import new_name
from app.models.scene import SceneSpec
from app.services.comfyui_service import ComfyUIService
from app.services.compare import depth_notes, similarity
from app.services.ollama_service import OllamaError, OllamaService

router = APIRouter(prefix="/scenes", tags=["scenes"])

# Live progress of running jobs, keyed by a client-chosen id (polled by the UI). Shared with /api/jobs.
PROGRESS = jobs.PROGRESS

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
    job = jobs.clean_id(job_id)
    progress = jobs.progress_hook(job, started)
    jobs.set_progress(job, started, phase="loading", tokens=0, thinking_tokens=0)
    svc = OllamaService()
    try:
        spec = await jobs.run_job(job, svc.design_scene(prompt, instructions, images_b64, current, model or None,
                                                         on_progress=progress))
    except OllamaError as e:
        raise HTTPException(502, str(e)) from e
    elapsed = round(time.perf_counter() - started, 1)

    scene_id = new_name("scene", "")
    record = {"id": scene_id, "prompt": prompt, "instructions": instructions, "model": model or settings.ollama_model,
              "image_count": len(images_b64), "image_description": svc.last_image_description,
              "elapsed_s": elapsed, "scene": spec.model_dump()}
    (settings.scenes_dir / f"{scene_id}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


# Depth maps of reference images, by content hash, so each target is measured once per session.
_TARGET_DEPTH: dict[str, bytes | None] = {}


async def _target_depth(data: bytes) -> bytes | None:
    key = hashlib.sha1(data).hexdigest()
    if key not in _TARGET_DEPTH:
        src = settings.images_dir / f"target_{key[:12]}.png"
        src.write_bytes(data)
        try:
            out = await ComfyUIService().depth_map(src, settings.images_dir)
            _TARGET_DEPTH[key] = out.read_bytes() if out else None
        except Exception:  # depth is an extra; never fail the round over it
            _TARGET_DEPTH[key] = None
    return _TARGET_DEPTH[key]


@router.post("/refine")
async def refine_scene(
    scene: str = Form(...),
    target: UploadFile = File(...),
    render: UploadFile = File(...),
    render_depth: UploadFile | None = File(None),
    prompt: str = Form(""),
    instructions: str = Form(""),
    image_description: str = Form(""),
    model: str = Form(""),
    round_no: int = Form(1),
    edit: bool = Form(True),
    target_score: float = Form(11.0),
    job_id: str = Form(""),
):
    """One iteration: compare a render of the scene with the target image (vision model + measurements),
    then let the model edit the scene to close the gap. The client renders, calls this, rebuilds, repeats."""
    try:
        current = json.loads(scene)
    except json.JSONDecodeError as e:
        raise HTTPException(400, f"scene is not JSON: {e}") from e
    target_bytes, render_bytes = await target.read(), await render.read()
    if not target_bytes or not render_bytes:
        raise HTTPException(400, "target and render images are required")
    started = time.perf_counter()
    job = jobs.clean_id(job_id)
    progress = jobs.progress_hook(job, started)
    jobs.set_progress(job, started, phase="loading", step="measuring the render")

    measured = similarity(target_bytes, render_bytes)
    notes, depth_agreement = "", None
    if render_depth is not None:
        rd = await render_depth.read()
        td = await _target_depth(target_bytes) if rd else None
        if td and rd:
            notes, depth_agreement = depth_notes(td, rd)

    svc = OllamaService()
    t64, r64 = base64.b64encode(target_bytes).decode(), base64.b64encode(render_bytes).decode()

    async def work():
        critique = await svc.critique(t64, r64, prompt, image_description, notes, model or None, on_progress=progress)
        new_scene = None
        if edit and critique["score"] < target_score:  # good enough: no edit needed
            new_scene = (await svc.refine_scene(current, critique, t64, prompt, instructions, image_description,
                                                model or None, on_progress=progress)).model_dump()
        return critique, new_scene

    try:
        critique, new_scene = await jobs.run_job(job, work())
    except OllamaError as e:
        raise HTTPException(502, str(e)) from e
    return {
        "round": round_no,
        "score": critique["score"],
        "critique": critique,
        "measured": {**measured, "depth": depth_agreement},
        "depth_notes": notes,
        "depth_used": depth_agreement is not None,
        "scene": new_scene,
        "elapsed_s": round(time.perf_counter() - started, 1),
    }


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
