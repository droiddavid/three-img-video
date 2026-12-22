"""The director: AI script from the user's directions, recording the mannequin animation, and the final
photoreal video, where local MiniMax H3 paints people over the recorded animation (Fun ControlNet)."""
from __future__ import annotations

import asyncio
import json
import re
import time

import httpx
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field, ValidationError

from app.core import jobs
from app.core.config import settings
from app.core.files import media_url, new_name
from app.models.director import Script, script_schema
from app.services.comfyui_service import ComfyUIError, ComfyUIService
from app.services.comfyui_workflows import h3_control_length, h3_control_video_workflow
from app.services.director_prompt import director_messages
from app.services.ffmpeg_service import FFmpegError, FFmpegService
from app.services.ollama_service import OllamaError, OllamaService, _extract_json

router = APIRouter(prefix="/director", tags=["director"])

_ID = re.compile(r"^[a-z0-9_]{4,40}$")
KINDS = ("beauty", "depth", "pose")


class PlanRequest(BaseModel):
    instructions: str = Field(min_length=1, max_length=4000)
    objects: list[dict] = Field(default_factory=list)  # id, label/kind, position, size (from the current scene)
    floor: dict = Field(default_factory=dict)  # {"min": [x, z], "max": [x, z]}
    camera: dict = Field(default_factory=dict)
    current: Script | None = None
    model: str | None = None
    max_seconds: float = Field(15, ge=3, le=120)
    job_id: str = ""


@router.post("/plan")
async def plan(req: PlanRequest):
    """Directions in plain words -> a timed script for the mannequins on the current stage."""
    job = jobs.clean_id(req.job_id)
    started = time.perf_counter()
    objects = [o for o in req.objects if isinstance(o.get("position"), list) and isinstance(o.get("size"), list)][:120]
    ids = {str(o.get("id")) for o in objects}
    ollama = OllamaService()

    async def work() -> dict:
        msgs = director_messages(req.instructions, objects, req.floor, req.camera,
                                 req.current.model_dump() if req.current else None, req.max_seconds)
        last = ""
        for attempt in range(2):
            raw = await ollama.chat(msgs, model=req.model, fmt=script_schema(),
                                    on_progress=jobs.progress_hook(job, started), step="writing the script")
            try:
                script = Script.model_validate(_extract_json(raw))
            except (ValidationError, ValueError) as e:
                last = str(e)[:400]
                msgs = msgs + [{"role": "assistant", "content": raw[:4000]},
                               {"role": "user", "content": f"That was not valid: {last}. Reply with the corrected JSON."}]
                continue
            if not script.actors:
                last = "no actors"
                msgs = msgs + [{"role": "assistant", "content": raw[:4000]},
                               {"role": "user", "content": "The script has no actors. Add the people the directions ask for."}]
                continue
            return script.validated(ids).model_dump()
        raise OllamaError(f"The model did not return a usable script: {last}")

    try:
        script = await jobs.run_job(job, work())
    except OllamaError as e:
        raise HTTPException(502, str(e)) from e
    return {"script": script, "elapsed_s": round(time.perf_counter() - started, 1)}


# --------------------------------------------------------------------------------------------- scripts

@router.put("/scripts/{scene_id}")
async def save_script(scene_id: str, script: Script):
    if not _ID.match(scene_id):
        raise HTTPException(400, "Bad scene id")
    (settings.director_dir / "scripts").mkdir(parents=True, exist_ok=True)
    (settings.director_dir / "scripts" / f"{scene_id}.json").write_text(script.model_dump_json(indent=2), encoding="utf-8")
    return {"saved": True}


@router.get("/scripts/{scene_id}")
async def load_script(scene_id: str):
    p = settings.director_dir / "scripts" / f"{scene_id}.json"
    if not _ID.match(scene_id) or not p.is_file():
        raise HTTPException(404, "No script saved for this scene")
    return json.loads(p.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------------------------- recording

def _rec_dir(rec_id: str):
    if not _ID.match(rec_id):
        raise HTTPException(400, "Bad recording id")
    d = settings.director_dir / rec_id
    if not d.is_dir():
        raise HTTPException(404, "No such recording")
    return d


@router.post("/recordings")
async def new_recording(script: str = Form("{}"), fps: int = Form(24), width: int = Form(0), height: int = Form(0)):
    rec_id = new_name("rec", "").lower()
    d = settings.director_dir / rec_id
    for k in KINDS:
        (d / "frames" / k).mkdir(parents=True, exist_ok=True)
    (d / "meta.json").write_text(json.dumps({"fps": fps, "width": width, "height": height, "script": json.loads(script or "{}")}))
    return {"id": rec_id}


@router.post("/recordings/{rec_id}/frames")
async def add_frames(rec_id: str, kind: str = Form(...), first: int = Form(...), frames: list[UploadFile] = File(...)):
    d = _rec_dir(rec_id)
    if kind not in KINDS:
        raise HTTPException(400, f"kind must be one of {KINDS}")
    for i, f in enumerate(frames):
        (d / "frames" / kind / f"{first + i + 1:05d}.jpg").write_bytes(await f.read())
    return {"stored": len(frames)}


@router.post("/recordings/{rec_id}/finish")
async def finish_recording(rec_id: str):
    """Frames -> one MP4 per pass: beauty (what you saw), depth and pose (guides for the video model)."""
    d = _rec_dir(rec_id)
    meta = json.loads((d / "meta.json").read_text())
    out = {}
    try:
        for k in KINDS:
            fdir = d / "frames" / k
            if any(fdir.glob("*.jpg")):
                mp4 = d / f"{k}.mp4"
                await FFmpegService().stitch_frames(fdir, mp4, fps=int(meta.get("fps") or 24))
                out[k] = media_url(mp4)
    except FFmpegError as e:
        raise HTTPException(500, str(e)) from e
    meta["videos"] = out
    meta["frames"] = len(list((d / "frames" / "beauty").glob("*.jpg")))
    (d / "meta.json").write_text(json.dumps(meta))
    return {"id": rec_id, "videos": out, "frames": meta["frames"], "fps": meta.get("fps")}


# --------------------------------------------------------------------------------------------- final video

async def _h3_files(svc: ComfyUIService) -> dict:
    from app.api.routes.comfyui import _h3_models, _pick

    m = await _h3_models(svc)
    patches = await svc.combo("ModelPatchLoader", "name")
    m["controlnet_patch"] = _pick(patches, "minimax_h3_fun_controlnet", "minimax_h3")
    m["controlnet_node"] = await svc.has_node("MiniMaxH3FunControlNetApply")
    m["load_video_node"] = await svc.has_node("VHS_LoadVideo")
    return m


@router.get("/video/options")
async def video_options():
    svc = ComfyUIService()
    if not (await svc.status())["online"]:
        return {"online": False}
    return {"online": True, **await _h3_files(svc)}


@router.post("/video")
async def make_video(
    recording_id: str = Form(...),
    reference: UploadFile = File(...),
    prompt: str = Form(""),
    control: str = Form("depth"),
    strength: float = Form(1.0),
    steps: int = Form(0),
    seed: int = Form(-1),
    job_id: str = Form(""),
):
    """Local MiniMax H3 (ComfyUI) paints the people and the room over the recorded animation, so nothing is added
    and nothing morphs where the mannequins weren't."""
    d = _rec_dir(recording_id)
    meta = json.loads((d / "meta.json").read_text())
    if control not in ("depth", "pose"):
        raise HTTPException(400, "control must be depth or pose")
    guide = d / f"{control}.mp4"
    if not guide.is_file():
        raise HTTPException(400, f"The recording has no {control} pass; record again.")
    ref_bytes = await reference.read()
    if not ref_bytes:
        raise HTTPException(400, "No reference image")
    job = jobs.clean_id(job_id)
    started = time.perf_counter()
    svc = ComfyUIService()

    async def work() -> dict:
        jobs.set_progress(job, started, phase="working", step="checking MiniMax H3 in ComfyUI", pct=2)
        if not (await svc.status())["online"]:
            raise ComfyUIError("ComfyUI is not running.")
        m = await _h3_files(svc)
        missing = [k for k in ("unet", "clip", "video_vae", "controlnet_patch") if not m.get(k)]
        if missing or not m["controlnet_node"] or not m["load_video_node"] or not m["available"]:
            raise ComfyUIError("MiniMax H3 Fun ControlNet is not fully installed in ComfyUI (missing: "
                               + ", ".join(missing + [n for n, ok in (("MiniMaxH3FunControlNetApply", m["controlnet_node"]),
                                                                      ("VHS_LoadVideo", m["load_video_node"])) if not ok]) + ").")
        ref = d / ("reference" + (".png" if ref_bytes[:4] == b"\x89PNG" else ".jpg"))
        ref.write_bytes(ref_bytes)
        jobs.set_progress(job, started, phase="working", step="sending the guide video and the scene picture", pct=5)
        ref_name = await svc.upload_image(ref)
        guide_copy = d / f"{recording_id}_{control}.mp4"
        guide_copy.write_bytes(guide.read_bytes())
        guide_name = await svc.upload_image(guide_copy)
        w, h = int(meta.get("width") or 864), int(meta.get("height") or 480)
        frames = h3_control_length(int(meta.get("frames") or 124))
        text = prompt.strip() or (meta.get("script") or {}).get("video_prompt", "") or "Realistic people acting in the scene."
        text += " Photorealistic, natural skin and clothing, the people move exactly as in the guide video, no extra people."
        wf = h3_control_video_workflow(
            reference_name=ref_name, control_video_name=guide_name, prompt=text, width=w, height=h, length=frames,
            unet=m["unet"], clip=m["clip"], video_vae=m["video_vae"], audio_vae=m.get("audio_vae"),
            turbo_lora=m.get("turbo_lora"), controlnet_patch=m["controlnet_patch"], strength=strength,
            steps=steps or None, seed=None if seed < 0 else seed, fps=float(meta.get("fps") or 24))
        pid = await svc.queue_prompt(wf)
        jobs.set_progress(job, started, phase="working", step="MiniMax H3 is painting the video (this is slow)", pct=10,
                          detail=f"{frames} frames at {w}x{h}")
        try:
            hist = await svc.wait_for(pid)
        except asyncio.CancelledError:
            await svc.interrupt()
            raise
        files = [f for f in await svc.download_outputs(hist, d) if f.suffix.lower() in (".mp4", ".webm", ".mov")]
        if not files:
            raise ComfyUIError("ComfyUI finished but gave no video.")
        out = settings.videos_dir / new_name("director", files[0].suffix.lower())
        files[0].replace(out)
        return {"url": media_url(out), "frames": frames, "width": w, "height": h, "control": control, "prompt": text}

    try:
        res = await jobs.run_job(job, work())
    except (ComfyUIError, httpx.HTTPError) as e:
        raise HTTPException(502, str(e)) from e
    res["elapsed_s"] = round(time.perf_counter() - started, 1)
    return res
