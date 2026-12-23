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
from app.models.director import GUIDE_COLOURS, Script, missing_actions, script_schema
from app.services.comfyui_service import ComfyUIError, ComfyUIService
from app.services import auto_refs
from app.services.comfyui_workflows import (
    TXT2IMG_NEGATIVE,
    h3_control_length,
    h3_control_video_workflow,
    photoreal_workflow,
    txt2img_workflow,
)
from app.services.director_prompt import director_messages
from app.services.ffmpeg_service import FFmpegError, FFmpegService
from app.services.model_family import model_family
from app.services.ollama_service import OllamaError, OllamaService, _extract_json

router = APIRouter(prefix="/director", tags=["director"])

_ID = re.compile(r"^[a-z0-9_]{4,40}$")
KINDS = ("beauty", "grey", "depth", "pose")
STILLS = ("set", "setdepth")  # one frame of the set with the actors hidden: the source of the "place" picture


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
        asked_missing = False
        best: Script | None = None
        for attempt in range(3):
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
            missing = missing_actions(req.instructions, script)
            if missing and not asked_missing:
                asked_missing = True
                best = script
                msgs = msgs + [{"role": "assistant", "content": raw[:6000]},
                               {"role": "user", "content": "The directions also ask for: " + ", ".join(missing)
                                + ". Add those actions (in the order the directions give) and reply with the whole corrected JSON."}]
                continue
            if missing and best is not None and len(missing_actions(req.instructions, best)) < len(missing):
                script = best
            out = script.validated(ids)
            left = missing_actions(req.instructions, out)
            if left:
                out = out.model_copy(update={"notes": out.notes + ["The directions mention " + ", ".join(left)
                                                                     + " but the script has no such action; add it in the editor."]})
            return out.model_dump()
        if best is not None:
            return best.validated(ids).model_dump()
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
    for k in KINDS + STILLS:
        (d / "frames" / k).mkdir(parents=True, exist_ok=True)
    (d / "meta.json").write_text(json.dumps({"fps": fps, "width": width, "height": height, "script": json.loads(script or "{}")}))
    return {"id": rec_id}


@router.post("/recordings/{rec_id}/frames")
async def add_frames(rec_id: str, kind: str = Form(...), first: int = Form(...), frames: list[UploadFile] = File(...)):
    d = _rec_dir(rec_id)
    if kind not in KINDS + STILLS:
        raise HTTPException(400, f"kind must be one of {KINDS + STILLS}")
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

def guide_prompt(scene: str, script: dict, control: str, pictures: list[dict] | None = None,
                 looks: dict[str, str] | None = None) -> str:
    """The video prompt in sections, as the guide workflow wants it: who is who in the guide (and which reference
    picture shows them), follow its motion, camera and timing but not its look, then the scene.
    pictures[i] = {"for": actor id | object/prop id | "setting", "label": ...} is <Picture i+1>.
    looks[actor id] = how the person in that actor's picture looks (read from the picture), so text and picture agree."""
    looks = looks or {}
    actors = script.get("actors") or []
    pictures = pictures or []
    pic_of: dict[str, list[int]] = {}
    for i, r in enumerate(pictures):
        pic_of.setdefault(str(r.get("for") or ""), []).append(i + 1)

    def tags(key: str) -> str:
        return " and ".join(f"<Picture {n}>" for n in pic_of.get(key, []))

    who = []
    for i, a in enumerate(actors):
        desc = (a.get("description") or "a person").strip().rstrip(".")
        name = a.get("name") or a.get("id") or f"person {i + 1}"
        seen = tags(str(a.get("id")))
        look = looks.get(str(a.get("id")), "").strip().rstrip(".")
        looks_txt = (f" {seen} is {name}'s character sheet" + (f": {look}" if look else "")
                     + f". {name} must have exactly the face, skin tone, hair, body and clothes of {seen}"
                     if seen else f" {desc}")
        if control == "grey":
            who.append(f"The {GUIDE_COLOURS[i % len(GUIDE_COLOURS)]} figure in the guide video is {name}.{looks_txt}.")
        else:
            who.append(f"{name}:{looks_txt}.")
    actor_ids = {str(a.get("id")) for a in actors}
    things = []
    for key, nums in pic_of.items():
        if key in actor_ids or not key:
            continue
        label = next((r.get("label") for r in pictures if str(r.get("for")) == key and r.get("label")), key)
        t = " and ".join(f"<Picture {n}>" for n in nums)
        if key == "setting":
            things.append(f"{t} shows the empty place: use its look, materials, colours and light for the whole scene "
                          "(the people come only from the character sheets).")
        else:
            things.append(f"{t} shows the {str(label).replace('_', ' ')}: it must look exactly like that.")
    n = len(actors)
    look = {"grey": "flat grey boxes and coloured mannequins", "depth": "depth map", "pose": "stick-figure pose"}[control]
    parts = [
        " ".join(who),
        " ".join(things),
        f"Follow the guide video exactly: the same people's paths, poses, timing and the camera move, but not its "
        f"{look} look. Exactly {n} {'person' if n == 1 else 'people'} in the whole video, nobody else."
        if n else "Follow the guide video exactly: the same layout, timing and camera move.",
        scene or "Realistic people acting in the scene.",
        "Photorealistic live-action film footage, real people with natural skin and real clothing, real materials, "
        "natural light. Not 3D, not CGI, not a render, no mannequins, no plain coloured surfaces.",
    ]
    return "\n\n".join(p for p in parts if p)

def _first_frame(d, kind: str):
    files = sorted((d / "frames" / kind).glob("*.jpg"))
    return files[0] if files else None


async def _run_image(svc: ComfyUIService, wf: dict, d) -> tuple[bytes, str] | None:
    out = d / "auto"
    out.mkdir(exist_ok=True)
    files = [f for f in await svc.run_workflow(wf, out) if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")]
    if not files:
        return None
    final = settings.images_dir / new_name("ref", files[0].suffix.lower())
    final.write_bytes(files[0].read_bytes())
    return final.read_bytes(), media_url(final)


async def _auto_pictures(svc: ComfyUIService, d, meta: dict, scene: str, pictures: list[tuple[bytes, dict]],
                         job: str, started: float) -> list[tuple[bytes, dict, str]]:
    """Make the reference pictures the user didn't give: a character sheet per actor without one, and a photo of
    the place (the first recorded frame repainted as a real photograph). Up to 9 pictures in all."""
    script = meta.get("script") or {}
    have = {str(r.get("for") or "") for _, r in pictures}
    room = 9 - len(pictures)
    todo: list[tuple[str, dict]] = []
    for a in script.get("actors") or []:
        if str(a.get("id")) not in have:
            todo.append(("actor", a))
    if "setting" not in have and (_first_frame(d, "set") or _first_frame(d, "beauty")):
        todo.append(("setting", {}))
    todo = todo[:max(0, room)]
    if not todo:
        return []
    checkpoints = await svc.combo("CheckpointLoaderSimple", "ckpt_name")
    if not checkpoints:
        return []
    made: list[tuple[bytes, dict, str]] = []
    for n, (kind, a) in enumerate(todo, 1):
        pct = 2 + round(6 * n / len(todo))
        if kind == "actor":
            name = a.get("name") or a.get("id")
            jobs.set_progress(job, started, phase="working", pct=pct,
                              step=f"making a photo character sheet for {name} ({n}/{len(todo)})")
            ck = auto_refs.pick_checkpoint(checkpoints)
            fam = model_family(ck)
            wf = txt2img_workflow(checkpoint=ck, prompt=auto_refs.character_sheet_prompt(a.get("description") or ""),
                                  negative=auto_refs.SHEET_NEGATIVE + ", " + TXT2IMG_NEGATIVE, count=1,
                                  width=1216 if fam != "sd15" else 768, height=832 if fam != "sd15" else 512,
                                  steps=28 if fam != "sd15" else 30, cfg=5.5 if fam != "sd15" else 7.0)
            role = {"for": str(a.get("id")), "label": name, "auto": True}
        else:
            jobs.set_progress(job, started, phase="working", pct=pct,
                              step=f"making a photo of the place ({n}/{len(todo)})")
            empty = _first_frame(d, "set")  # the set with the actors hidden (older recordings: first frame)
            frame = empty or _first_frame(d, "beauty")
            depth = _first_frame(d, "setdepth") if empty else _first_frame(d, "depth")
            controlnets = await svc.combo("ControlNetLoader", "control_net_name") if depth else []
            pair = auto_refs.pick_depth_controlnet(controlnets, checkpoints)
            ck = pair[1] if pair else auto_refs.pick_checkpoint(checkpoints)
            image = await svc.upload_image(frame)
            depth_name = await svc.upload_image(depth) if pair else None
            fam = model_family(ck)
            wf = photoreal_workflow(
                checkpoint=ck, image_name=image, prompt=auto_refs.place_prompt(scene),
                negative=auto_refs.PLACE_NEGATIVE, denoise=0.75 if pair else 0.55, steps=30,
                cfg=6.0 if fam != "sd15" else 7.0, megapixels=0.5 if fam == "sd15" else 1.0,
                controlnet=pair[0] if pair else None, control_image_name=depth_name, control_strength=0.8)
            role = {"for": "setting", "label": "the place", "auto": True}
        try:
            got = await _run_image(svc, wf, d)
        except ComfyUIError:
            got = None  # a missing picture only weakens the likeness; the video still gets made
        if got:
            made.append((got[0], role, got[1]))
    return made


async def _match_text_to_pictures(script: dict, pictures: list[tuple[bytes, dict]], scene: str, auto_refs_on: bool,
                                  job: str, started: float) -> tuple[dict[str, str], str]:
    """Make the words agree with the pictures. The text encoder weighs the prompt heavily, so a scene text that says
    "a woman with brown hair in a blue dress" beats a character sheet of someone else. Returns how each actor with a
    user picture looks (read from that picture) and the scene text without the people's looks (every actor will
    have a picture: the user's or one made from their description)."""
    actors = script.get("actors") or []
    actor_ids = {str(a.get("id")) for a in actors}
    sheets = [(str(r.get("for")), data) for data, r in pictures if str(r.get("for")) in actor_ids]
    if not sheets and not (auto_refs_on and actors):
        return {}, scene
    import base64

    ollama = OllamaService()
    looks: dict[str, str] = {}
    try:
        for n, (aid, data) in enumerate(sheets, 1):
            jobs.set_progress(job, started, phase="working", pct=2, step=f"reading character sheet {n} of {len(sheets)}")
            if aid not in looks:
                looks[aid] = await ollama.describe_person(base64.b64encode(data).decode())
        if scene.strip():
            jobs.set_progress(job, started, phase="working", pct=3, step="matching the prompt to the pictures")
            scene = await ollama.scene_without_looks(scene) or scene
    except (OllamaError, httpx.HTTPError):
        scene = ""  # can't rewrite it: drop the scene text rather than let it contradict the pictures
    finally:
        try:
            await ollama.unload()  # free the GPU for ComfyUI
        except Exception:
            pass
    return {k: v for k, v in looks.items() if v}, scene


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
    refs: list[UploadFile] = File(default=[]),
    roles: str = Form("[]"),
    prompt: str = Form(""),
    control: str = Form("grey"),
    strength: float = Form(0.8),
    end_percent: float = Form(0.75),
    fast: bool = Form(False),
    quality: str = Form("better"),
    auto_refs: bool = Form(True),
    steps: int = Form(0),
    seed: int = Form(-1),
    job_id: str = Form(""),
):
    """Local MiniMax H3 (ComfyUI) paints the people and the room over the recorded animation, so nothing is added
    and nothing morphs where the mannequins weren't."""
    d = _rec_dir(recording_id)
    meta = json.loads((d / "meta.json").read_text())
    if control not in ("grey", "depth", "pose"):
        raise HTTPException(400, "control must be grey, depth or pose")
    guide = d / f"{control}.mp4"
    if not guide.is_file():
        raise HTTPException(400, f"The recording has no {control} pass; record again.")
    # reference pictures: what each one is for (an actor's character sheet, a scene object, a prop, the place)
    try:
        role_list = [r if isinstance(r, dict) else {} for r in json.loads(roles or "[]")]
    except ValueError:
        role_list = []
    pictures: list[tuple[bytes, dict]] = []
    for i, f in enumerate(refs[:9]):
        data = await f.read()
        if data:
            pictures.append((data, role_list[i] if i < len(role_list) else {}))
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
        # Always the turbo LoRA: this graph has no CFG, and without it the base model gives soft, washed-out video.
        # More steps = better faces and likeness: "fast" 4 (~10 min on an 8 GB card), "better" 8 (~20 min).
        n_steps = steps or (4 if (fast or quality == "fast") else 8)
        if not m.get("turbo_lora"):
            raise ComfyUIError("The MiniMax H3 turbo LoRA (minimax_h3_ref2v_turbo_4step) is missing in ComfyUI/models/loras.")
        scene_text = prompt.strip() or (meta.get("script") or {}).get("video_prompt", "")
        script = meta.get("script") or {}
        looks, scene_text = await _match_text_to_pictures(script, pictures, scene_text, auto_refs, job, started)
        made: list[dict] = []
        if auto_refs:
            for data, role, url in await _auto_pictures(svc, d, meta, scene_text, pictures, job, started):
                pictures.append((data, role))
                made.append({**role, "url": url})
        for _, r in pictures:  # a sheet we made from an actor's description looks like that description
            if r.get("auto") and r.get("for") != "setting":
                a = next((a for a in script.get("actors") or [] if str(a.get("id")) == r["for"]), {})
                looks.setdefault(r["for"], (a.get("description") or "").strip())
        jobs.set_progress(job, started, phase="working", step="sending the guide video and the reference pictures", pct=8)
        ref_names = []
        for i, (data, _) in enumerate(pictures):
            ref = d / (f"{recording_id}_ref{i}" + (".png" if data[:4] == b"\x89PNG" else ".jpg"))
            ref.write_bytes(data)
            ref_names.append(await svc.upload_image(ref))
        guide_copy = d / f"{recording_id}_{control}.mp4"
        guide_copy.write_bytes(guide.read_bytes())
        guide_name = await svc.upload_image(guide_copy)
        w, h = int(meta.get("width") or 864), int(meta.get("height") or 480)
        frames = h3_control_length(int(meta.get("frames") or 124))
        text = guide_prompt(scene_text, meta.get("script") or {}, control, [r for _, r in pictures], looks)
        wf = h3_control_video_workflow(
            reference_names=ref_names, control_video_name=guide_name, prompt=text, width=w, height=h, length=frames,
            unet=m["unet"], clip=m["clip"], video_vae=m["video_vae"], audio_vae=m.get("audio_vae"),
            turbo_lora=m.get("turbo_lora"), controlnet_patch=m["controlnet_patch"], strength=strength,
            end_percent=max(0.2, min(1.0, end_percent)),
            steps=n_steps, seed=None if seed < 0 else seed, fps=float(meta.get("fps") or 24))
        pid = await svc.queue_prompt(wf)
        jobs.set_progress(job, started, phase="working", pct=10,
                          step=f"MiniMax H3 is painting the video: {n_steps} steps, about 2-3 min each on an 8 GB card",
                          detail=f"{frames} frames at {w}x{h}")
        try:
            hist = await svc.wait_for(pid, timeout_s=settings.comfyui_video_timeout_s)
        except (asyncio.CancelledError, ComfyUIError):
            await svc.interrupt()  # don't leave the GPU busy with a job nobody is waiting for
            raise
        files = [f for f in await svc.download_outputs(hist, d) if f.suffix.lower() in (".mp4", ".webm", ".mov")]
        if not files:
            raise ComfyUIError("ComfyUI finished but gave no video.")
        out = settings.videos_dir / new_name("director", files[0].suffix.lower())
        files[0].replace(out)
        return {"url": media_url(out), "frames": frames, "width": w, "height": h, "control": control, "prompt": text,
                "auto_pictures": made}

    try:
        res = await jobs.run_job(job, work())
    except (ComfyUIError, httpx.HTTPError) as e:
        raise HTTPException(502, str(e)) from e
    res["elapsed_s"] = round(time.perf_counter() - started, 1)
    return res
