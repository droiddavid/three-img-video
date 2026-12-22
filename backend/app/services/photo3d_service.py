"""Photo -> measured 3D scene: orchestrates the worker process, Ollama and ComfyUI.

1. Ollama names the things in the photo (labels for the detector), then is unloaded to free the GPU.
2. The worker (ComfyUI's Python) measures the photo with MoGe-2, cuts out each object with Grounding DINO + SAM 2,
   finds floor/walls/ceiling and writes one textured mesh per object (see app/workers/photo3d_worker.py).
3. ComfyUI paints the objects out of the photo (inpainting), which becomes the texture of the floor, walls and
   ceiling, so there are no holes behind furniture. Without ComfyUI the worker's quick OpenCV fill is kept.
4. Optional "full 3D": each object's cut-out goes through Hunyuan3D-2 in ComfyUI, and the worker fits the
   resulting model to the measured points and colours it from the photo.
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

from app.core import jobs
from app.core.config import settings
from app.services.comfyui_service import ComfyUIError, ComfyUIService
from app.services.comfyui_workflows import hunyuan3d_workflow, inpaint_workflow
from app.services.model_family import model_family

WORKER = Path(__file__).resolve().parents[1] / "workers" / "photo3d_worker.py"


class Photo3DError(Exception):
    pass


def vision_python() -> Path | None:
    """The Python that runs the worker: VISION_PYTHON, else ComfyUI Desktop's own venv."""
    if settings.vision_python.strip():
        p = Path(os.path.expandvars(os.path.expanduser(settings.vision_python.strip().strip('"'))))
        return p if p.is_file() else None
    home = Path.home()
    for c in (
        home / "Documents" / "ComfyUI" / ".venv" / "Scripts" / "python.exe",
        home / "Documents" / "ComfyUI" / ".venv" / "bin" / "python",
        home / "ComfyUI" / ".venv" / "Scripts" / "python.exe",
        home / "ComfyUI" / ".venv" / "bin" / "python",
    ):
        if c.is_file():
            return c
    return None


def _run_worker_blocking(args: list[str], job: str, on_event: Callable[[dict], None]) -> dict:
    py = vision_python()
    if py is None:
        raise Photo3DError(
            "No Python with PyTorch found for photo-to-3D. It uses ComfyUI Desktop's own Python "
            "(Documents\\ComfyUI\\.venv). If yours is elsewhere, set VISION_PYTHON in backend\\.env to its python.exe."
        )
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
           "TOKENIZERS_PARALLELISM": "false"}
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    proc = subprocess.Popen([str(py), "-u", str(WORKER), *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", env=env, creationflags=flags)
    jobs.register_process(job, proc)
    tail: list[str] = []
    final: dict | None = None
    deadline = time.monotonic() + settings.photo3d_worker_minutes * 60
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip()
            if line.startswith("@@"):
                try:
                    ev = json.loads(line[2:])
                except json.JSONDecodeError:
                    continue
                if ev.get("done"):
                    final = ev
                else:
                    on_event(ev)
            elif line:
                tail = (tail + [line])[-25:]
            if time.monotonic() > deadline:
                proc.kill()
                raise Photo3DError(f"Photo-to-3D took longer than {settings.photo3d_worker_minutes:.0f} minutes; stopped.")
        proc.wait()
    finally:
        if proc.poll() is None:
            proc.kill()
        jobs.unregister_process(job)
    if jobs.stopped(job):
        raise asyncio.CancelledError()
    if final is None:
        raise Photo3DError("The photo-to-3D worker stopped without an answer:\n" + "\n".join(tail[-12:]))
    if not final.get("ok"):
        err = final.get("error", "unknown error")
        if "No module named" in err:
            err += (" (the Python used for photo-to-3D is missing a package; see the README section 'Photo to 3D')")
        raise Photo3DError(f"Photo-to-3D failed: {err}")
    return final.get("result") or {}


async def run_worker(args: list[str], job: str, on_event: Callable[[dict], None]) -> dict:
    return await asyncio.to_thread(_run_worker_blocking, args, job, on_event)


async def check(download: bool = False, job: str = "", on_event: Callable[[dict], None] = lambda e: None) -> dict:
    args = ["check", "--moge", settings.photo3d_moge_model, "--detector", settings.photo3d_detector,
            "--segmenter", settings.photo3d_segmenter]
    if download:
        args.append("--download")
    return await run_worker(args, job, on_event)


async def hunyuan_checkpoint(comfy: ComfyUIService) -> str | None:
    names = await comfy.combo("ImageOnlyCheckpointLoader", "ckpt_name")
    hy = [n for n in names if "hunyuan3d" in n.lower()]
    # prefer the full model, then mini; skip multi-view variants (they need 4 pictures)
    hy.sort(key=lambda n: ("mv" in n.lower() or "multiview" in n.lower(), "mini" in n.lower(), n))
    return hy[0] if hy else None


async def full3d_object(comfy: ComfyUIService, work: Path, obj_id: str, checkpoint: str, job: str,
                        on_event: Callable[[dict], None]) -> dict:
    cutout = work / "work" / f"{obj_id}_cutout.png"
    if not cutout.is_file():
        raise Photo3DError(f"No cut-out for {obj_id}")
    info = await comfy.node_info("ModelSamplingAuraFlow") or {}
    req = (info.get("input") or {}).get("required") or {}
    name = await comfy.upload_image(cutout)
    wf = hunyuan3d_workflow(name, checkpoint, seed=random.randint(0, 2**31 - 1), sampling_input="sampling" in req)
    pid = await comfy.queue_prompt(wf)
    try:
        hist = await comfy.wait_for(pid)
    except asyncio.CancelledError:
        await comfy.interrupt()
        raise
    files = [f for f in await comfy.download_outputs(hist, work / "work") if f.suffix.lower() == ".glb"]
    if not files:
        raise Photo3DError("Hunyuan3D gave no mesh")
    raw = files[0].rename(work / "work" / f"{obj_id}_raw.glb")
    return await run_worker(["fit", "--work", str(work), "--id", obj_id, "--raw", str(raw)], job, on_event)


_NOT_FOR_INPAINT = ("pose", "hunyuan", "svd", "video", "refiner", "turbo", "lightning", "wan", "ltx")


async def inpaint_checkpoint(comfy: ComfyUIService) -> str | None:
    """An inpainting checkpoint if there is one, else an SDXL one, else any SD 1.5 one."""
    names = [c for c in await comfy.combo("CheckpointLoaderSimple", "ckpt_name")
             if not any(x in c.lower() for x in _NOT_FOR_INPAINT)]
    for want in (lambda c: "inpaint" in c.lower(), lambda c: model_family(c) == "sdxl", lambda c: model_family(c) == "sd15"):
        hit = next((c for c in names if want(c)), None)
        if hit:
            return hit
    return None


def room_prompt(prompt: str) -> tuple[str, str]:
    scene = prompt.strip()[:200] or "a room"
    pos = (f"{scene}, empty, nothing in front of the floor and walls, bare floor, bare walls, continuous surfaces, "
           "photorealistic, natural light, same lighting and materials")
    neg = "furniture, sofa, chair, table, lamp, person, people, animal, object, clutter, text, watermark, blurry, distorted"
    return pos, neg


async def inpaint_room(comfy: ComfyUIService, work: Path, prompt: str, original: Path) -> str | None:
    """Replace mesh/room.jpg with ComfyUI's painting of the room without its objects. Returns the checkpoint used."""
    from PIL import Image, ImageFilter

    img_p, mask_p = work / "work" / "image.png", work / "work" / "inpaint_mask.png"
    if not (img_p.is_file() and mask_p.is_file()):
        return None
    ckpt = await inpaint_checkpoint(comfy)
    if not ckpt:
        return None
    image = Image.open(img_p).convert("RGB")
    mask = Image.open(mask_p).convert("L").resize(image.size)
    if not mask.getbbox():
        return None
    rgba = image.convert("RGBA")
    rgba.putalpha(mask.point(lambda v: 255 - v))  # transparent = paint here
    src = work / "work" / "inpaint_in.png"
    rgba.save(src)
    name = await comfy.upload_image(src)
    pos, neg = room_prompt(prompt)
    pid = await comfy.queue_prompt(inpaint_workflow(name, ckpt, pos, neg))
    try:
        hist = await comfy.wait_for(pid)
    except asyncio.CancelledError:
        await comfy.interrupt()
        raise
    files = [f for f in await comfy.download_outputs(hist, work / "work") if f.suffix.lower() in (".png", ".jpg", ".webp")]
    if not files:
        raise Photo3DError("ComfyUI gave no image")
    filled = Image.open(files[0]).convert("RGB")
    # full-resolution photo where it is visible, the painting where the objects were
    full = Image.open(original).convert("RGB")
    cs = min(1.0, 4096 / max(full.size))
    size = (max(1, round(full.size[0] * cs)), max(1, round(full.size[1] * cs)))
    base = full.resize(size, Image.LANCZOS) if cs < 1 else full
    m = mask.resize(size, Image.BILINEAR).filter(ImageFilter.GaussianBlur(max(1, size[0] / 600)))
    Image.composite(filled.resize(size, Image.LANCZOS), base, m).save(work / "mesh" / "room.jpg", quality=90)
    return ckpt
