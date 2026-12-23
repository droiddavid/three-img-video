import asyncio
import base64
import json
import re
import shutil
import time

import httpx

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.core import jobs
from app.core.config import settings
from app.core.files import media_url, new_name
from app.models.scene import SceneSpec
from app.services import photo3d_service as p3d
from app.services import stage_fill
from app.services.comfyui_service import ComfyUIError, ComfyUIService
from app.services.ollama_service import OllamaError, OllamaService

router = APIRouter(prefix="/photo3d", tags=["photo3d"])

MAX_IMAGE_BYTES = 25 * 1024 * 1024


@router.get("/check")
async def photo3d_check():
    """Which Python runs photo-to-3D and what it has (torch, CUDA, GPU, SAM 2), plus the Hunyuan3D checkpoint."""
    py = p3d.vision_python()
    out: dict = {"python": str(py) if py else None, "ready": False}
    if py:
        try:
            out.update(await p3d.check())
            out["ready"] = bool(out.get("torch"))
        except p3d.Photo3DError as e:
            out["error"] = str(e)
    comfy = ComfyUIService()
    out["hunyuan3d_checkpoint"] = await p3d.hunyuan_checkpoint(comfy) if (await comfy.status())["online"] else None
    return out


@router.post("/setup")
async def photo3d_setup(job_id: str = Form("")):
    """Download the MoGe-2, Grounding DINO and SAM 2 weights (about 2.5 GB, first time only)."""
    job = jobs.clean_id(job_id)
    started = time.perf_counter()
    try:
        return await jobs.run_job(job, p3d.check(True, job, lambda e: jobs.set_progress(job, started, **_ev(e))))
    except p3d.Photo3DError as e:
        raise HTTPException(502, str(e)) from e


def _ev(e: dict) -> dict:
    return {"phase": "working", "step": e.get("step", ""), "detail": e.get("detail", ""), "pct": e.get("pct")}


PEOPLE = re.compile(r"\b(person|people|man|men|woman|women|child|children|kid|kids|boy|girl|baby|pedestrians?|"
                    r"runners?|jogger|crowd|human|figure|player|worker|shopper|cyclist|rider|driver|passenger|"
                    r"tourists?|couple|family|lady|gentleman|guy)\b", re.I)


@router.post("")
async def photo_to_3d(
    image: UploadFile = File(...),
    prompt: str = Form(""),
    model: str = Form(""),
    labels: str = Form(""),
    full3d: bool = Form(False),
    full3d_max: int = Form(6),
    keep_people: bool = Form(False),
    job_id: str = Form(""),
):
    """Photo -> 3D scene measured from the photo itself (see app/services/photo3d_service.py).
    People in the photo are left out of the stage unless keep_people: the film's people are its cast, acted by the
    mannequins, and a frozen photo cut-out of a passer-by would turn into an extra person in the video."""
    data = await image.read()
    if not data:
        raise HTTPException(400, "No image")
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "Image is larger than 25 MB")
    job = jobs.clean_id(job_id)
    started = time.perf_counter()
    scene_id = new_name("photo", "")
    work = settings.photo3d_dir / scene_id
    (work / "work").mkdir(parents=True, exist_ok=True)
    suffix = "." + (image.filename or "x.png").rsplit(".", 1)[-1].lower()[:5]
    src = work / f"input{suffix if suffix in ('.png', '.jpg', '.jpeg', '.webp') else '.png'}"
    src.write_bytes(data)

    def prog(step: str, pct: float, detail: str = "", **extra) -> None:
        jobs.set_progress(job, started, phase="working", step=step, pct=round(pct, 1), detail=detail, **extra)

    async def work_fn() -> dict:
        notes: list[str] = []
        ollama = OllamaService()
        names = [x.strip().lower() for x in labels.split(",") if x.strip()]
        if not names:
            prog("naming the objects in your photo (Ollama)", 2)
            try:
                names = await ollama.list_objects(base64.b64encode(data).decode(), prompt, model or None,
                                                  on_progress=jobs.progress_hook(job, started, pct=3))
            except OllamaError as e:
                notes.append(f"Could not name the objects ({e}); only the room was measured.")
        if not keep_people:
            people = [n for n in names if PEOPLE.search(n)]
            if people:
                names = [n for n in names if not PEOPLE.search(n)]
                notes.append("Left the people in the photo out of the stage (" + ", ".join(people[:6])
                             + "): the people in your film are its cast.")
        proxies: dict = {}
        if names:
            prog("looking up the real sizes of the objects (Ollama)", 4)
            try:
                proxies = await ollama.object_proxies(names, model or None)
            except (OllamaError, httpx.HTTPError) as e:
                notes.append(f"Could not look up real object sizes ({e}); hidden sides are estimated from the photo.")
        await ollama.unload(model or None)
        comfy = ComfyUIService()
        await comfy.free_memory()

        def on_scene(ev: dict) -> None:  # worker pct 0-100 -> 5-70 (or 5-95 without full 3D)
            span = 65 if full3d else 90
            prog(ev.get("step", ""), 5 + span * float(ev.get("pct") or 0) / 100, ev.get("detail", ""))

        def scene_args(out_dir, extra: list[str]) -> list[str]:
            return [
                "scene", "--image", str(src), "--out", str(out_dir), "--labels", json.dumps(names),
                "--moge", settings.photo3d_moge_model, "--detector", settings.photo3d_detector,
                "--segmenter", settings.photo3d_segmenter, "--max-side", str(settings.photo3d_max_side),
                "--mesh-side", str(settings.photo3d_mesh_side), "--proxies", json.dumps(proxies), *extra,
            ]

        res = await p3d.run_worker(scene_args(work, []), job, on_scene)
        # check the stage against the photo; if things the photo shows were missed, look again more eagerly
        q = res.get("quality") or {}
        if q and q.get("score", 10) < 8 and q.get("missing"):
            prog(f"checking against the photo: {q.get('score')}/10, looking again for " + ", ".join(q["missing"][:6]), 5)
            retry_dir = work / "retry"
            try:
                res2 = await p3d.run_worker(scene_args(retry_dir, ["--box-threshold", "0.2", "--text-threshold", "0.18"]),
                                            job, on_scene)
            except p3d.Photo3DError as e:
                notes.append(f"A second, more eager look failed ({e}).")
                res2 = None
            if res2 and (res2.get("quality") or {}).get("score", 0) > q.get("score", 0):
                for sub in ("mesh", "work"):  # the better pass becomes the scene
                    shutil.rmtree(work / sub, ignore_errors=True)
                    shutil.move(str(retry_dir / sub), str(work / sub))
                res = res2
            shutil.rmtree(retry_dir, ignore_errors=True)

        # paint the objects out of the photo for the floor/wall/ceiling texture (keeps the quick fill if this fails)
        if (await comfy.status())["online"]:
            prog("painting the room behind the furniture (ComfyUI)", 5 + (65 if full3d else 90) - 4)
            try:
                if not await p3d.inpaint_room(comfy, work, prompt):
                    notes.append("No checkpoint for painting the room behind the furniture; used a quick fill.")
            except (p3d.Photo3DError, ComfyUIError, httpx.HTTPError, OSError) as e:
                notes.append(f"Painting the room behind the furniture failed ({e}); used a quick fill.")
            await comfy.free_memory()
        else:
            notes.append("ComfyUI is not running, so the floor and walls behind furniture use a quick fill.")

        upgraded: list[dict] = []
        if full3d:
            ckpt = await p3d.hunyuan_checkpoint(comfy)
            things = sorted((o for o in res["objects"] if p3d.full3d_candidate(o)), key=lambda o: -o.get("pixels", 0))
            things = things[:max(0, min(20, full3d_max))]
            if not ckpt:
                notes.append("Full 3D objects need the Hunyuan3D-2 model in ComfyUI (models/checkpoints/"
                             "hunyuan3d-dit-v2_fp16.safetensors); the photo meshes were kept.")
            for i, o in enumerate(things if ckpt else []):
                prog(f"full 3D: {o['label']} ({i + 1} of {len(things)}, Hunyuan3D in ComfyUI)", 70 + 28 * i / max(1, len(things)))
                try:
                    fit = await p3d.full3d_object(comfy, work, o["id"], ckpt, job, lambda ev: None)
                except (p3d.Photo3DError, ComfyUIError) as e:
                    notes.append(f"Full 3D for {o['id']} failed: {e}")
                    continue
                bad = p3d.bad_fit(fit, o)
                if bad:
                    notes.append(f"Kept the photo mesh for {o['id']}: the full 3D model {bad}.")
                    continue
                o["photo_mesh_url"], o["photo_texture_url"] = o["mesh_url"], o["texture_url"]
                o.update(mesh_url=fit["mesh_url"], mesh_info=fit["mesh_info"], texture_url=None,
                         position=fit["position"], size=fit["size"])
                upgraded.append({"id": o["id"], "fit_error_m": fit["fit_error_m"]})
            await comfy.free_memory()
        # what the text says is there but the photo doesn't show, on the measured ground where the text says
        if prompt.strip():
            prog("adding what your text describes but the photo doesn't show (Ollama)", 97)
            try:
                found_now = sorted({o["label"] for o in res["objects"] if o.get("group") == "objects"})
                has_raised = any(o.get("label") == "floor" and o.get("id") != "floor" for o in res["objects"])
                adds = await ollama.stage_additions(prompt, found_now, has_raised, model or None)
                extra, fill_notes = stage_fill.place_additions(res["objects"], adds)
                res["objects"] += extra
                notes.extend(fill_notes)
                if extra:
                    notes.append("Added from your text: " + ", ".join(sorted({e["label"] for e in extra})) + ".")
            except (OllamaError, httpx.HTTPError) as e:
                notes.append(f"Could not read the text for missing things ({e}).")
            await ollama.unload(model or None)
        whole = {u["id"] for u in upgraded}  # a full 3D model is already the whole object: drop its stand-in body
        res["objects"] = [o for o in res["objects"] if o.get("body_of") not in whole]
        return {"res": res, "names": names, "notes": notes, "upgraded": upgraded}

    try:
        out = await jobs.run_job(job, work_fn())
    except p3d.Photo3DError as e:
        raise HTTPException(502, str(e)) from e
    except (ComfyUIError, OllamaError) as e:
        raise HTTPException(502, str(e)) from e
    except asyncio.CancelledError:
        raise HTTPException(409, "Stopped") from None

    res = out["res"]
    base = media_url(work) + "/"
    objects = []
    for o in res["objects"]:
        o = {**o}
        for k in ("mesh_url", "texture_url"):
            if o.get(k):
                o[k] = base + o[k]
        o.pop("pixels", None)
        o.pop("photo_mesh_url", None)
        o.pop("photo_texture_url", None)
        objects.append(o)
    found = res.get("found", [])
    q = res.get("quality") or {}
    plan = []
    if q:
        line = (f"Match with the photo: {q['score']}/10 (ground {'found' if q.get('floor') else 'NOT found'}"
                + (f", {q['levels']} raised level(s) such as sidewalks" if q.get("levels") else "")
                + f", {len(q.get('found', []))} of {len(q.get('found', [])) + len(q.get('missing', []))} named kinds of thing found).")
        if q["score"] < 6:
            line = "WARNING: poor match. " + line + " Try a clearer, less cluttered photo, or name the things in the prompt."
        plan.append(line)
        if q.get("missing"):
            plan.append("Not found in the photo: " + ", ".join(q["missing"]) + ".")
    plan += [
        f"Measured the photo with MoGe-2: camera {res['camera_height']} m above the floor, "
        f"field of view {res['camera']['fov']}° (vertical).",
        f"Found {len(found)} objects: " + (", ".join(sorted({f['label'] for f in found})) or "none") + ".",
        "Room surfaces: " + (", ".join(res.get("structure", [])) or "none found (the floor was guessed)") + ".",
    ]
    if out["upgraded"]:
        plan.append(f"Full 3D models for: {', '.join(u['id'] for u in out['upgraded'])}.")
    plan += out["notes"]
    spec = SceneSpec.model_validate({
        "title": (prompt.strip()[:80] or "Scene from your photo"),
        "plan": plan,
        "background": "#1b1d22",
        "camera": res["camera"],
        "lights": [
            {"type": "hemisphere", "color": "#ffffff", "intensity": 0.8, "position": [0, 10, 0]},
            {"type": "directional", "color": "#fff4e0", "intensity": 1.0, "position": [4, 8, 3]},
        ],
        "objects": objects,
    })
    elapsed = round(time.perf_counter() - started, 1)
    record = {
        "id": scene_id, "prompt": prompt, "instructions": "", "model": model or settings.ollama_model,
        "image_count": 1, "image_description": "Objects asked for: " + ", ".join(out["names"]),
        "elapsed_s": elapsed, "scene": spec.model_dump(), "source": "photo3d",
        "photo3d": {"found": found, "structure": res.get("structure", []), "fov_x": res.get("fov_x"),
                    "camera_height": res.get("camera_height"), "full3d": out["upgraded"], "notes": out["notes"],
                    "folder": media_url(work)},
    }
    (settings.scenes_dir / f"{scene_id}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record
