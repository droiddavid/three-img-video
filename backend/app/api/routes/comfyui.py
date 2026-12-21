from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.core.config import settings
from app.core.files import media_url, stored_image
from app.services.comfyui_service import ComfyUIError, ComfyUIService
from app.services.model_family import is_shape_mismatch, model_family
from app.services.comfyui_workflows import (
    DEFAULT_NEGATIVE,
    TXT2IMG_NEGATIVE,
    h3_still_prompt,
    h3_still_workflow,
    photoreal_prompt,
    photoreal_workflow,
    snap_dims,
    txt2img_size,
    txt2img_workflow,
)
from app.services.ollama_service import OllamaError, OllamaService

router = APIRouter(prefix="/comfyui", tags=["comfyui"])


class RunRequest(BaseModel):
    workflow: dict[str, Any]
    image_name: str | None = None  # a snapshot saved by /api/media/snapshot
    prompt: str = ""


class PhotorealRequest(BaseModel):
    image_name: str  # snapshot saved by /api/media/snapshot
    depth_name: str | None = None  # depth pass saved the same way (used with a ControlNet)
    checkpoint: str
    controlnet: str | None = None
    style: str = ""
    title: str = ""
    labels: list[str] = Field(default_factory=list)
    prompt: str | None = None  # full prompt override; built from style/title/labels when empty
    negative: str = DEFAULT_NEGATIVE
    denoise: float = Field(0.6, ge=0.05, le=1.0)
    control_strength: float = Field(0.7, ge=0.0, le=2.0)
    steps: int = Field(30, ge=1, le=150)
    cfg: float = Field(6.0, ge=1.0, le=30.0)
    seed: int | None = None
    megapixels: float = Field(1.0, ge=0.25, le=4.0)


class GenerateImagesRequest(BaseModel):
    prompt: str
    instructions: str = ""
    count: int = Field(4, ge=1, le=8)
    checkpoint: str | None = None  # default: the first SDXL checkpoint, else the first one
    aspect: str = "landscape"  # landscape | square | portrait
    ai_prompt: bool = True  # let the Ollama model rewrite prompt + instructions into an image prompt
    model: str | None = None  # Ollama model for that
    image_prompt: str | None = None  # use this exact prompt (skips the rewrite)
    negative: str | None = None
    steps: int | None = Field(None, ge=1, le=100)
    seed: int | None = None


@router.post("/generate-images")
async def generate_images(req: GenerateImagesRequest):
    """Prompt + instructions -> several different images, generated locally with a ComfyUI checkpoint."""
    if not req.prompt.strip() and not (req.image_prompt or "").strip():
        raise HTTPException(400, "Prompt is empty")
    svc = ComfyUIService()
    checkpoints = await svc.combo("CheckpointLoaderSimple", "ckpt_name")
    if not checkpoints:
        raise HTTPException(502, f"ComfyUI at {svc.base_url} is not reachable or has no checkpoints.")
    checkpoint = req.checkpoint if req.checkpoint in checkpoints else (
        next((c for c in checkpoints if model_family(c) == "sdxl"), None) or checkpoints[0])
    family = model_family(checkpoint)

    notes: list[str] = []
    prompt = (req.image_prompt or "").strip()
    if not prompt:
        raw = ", ".join(x.strip() for x in (req.prompt, req.instructions) if x.strip())
        prompt = raw
        if req.ai_prompt:
            try:
                prompt = await OllamaService().image_prompt(req.prompt, req.instructions, req.model or None) or raw
            except OllamaError as e:
                notes.append(f"Used your text as-is: the image-prompt writer failed ({e}).")

    width, height = txt2img_size(family if family in ("sdxl", "sd15") else "sdxl", req.aspect)
    wf = txt2img_workflow(
        checkpoint=checkpoint, prompt=prompt, negative=req.negative or TXT2IMG_NEGATIVE, count=req.count,
        width=width, height=height, steps=req.steps or (28 if family != "sd15" else 30),
        cfg=5.5 if family != "sd15" else 7.0, seed=req.seed,
    )
    try:
        outputs = await svc.run_workflow(wf, settings.images_dir)
    except ComfyUIError as e:
        raise HTTPException(502, str(e)) from e
    except Exception as e:
        raise HTTPException(502, f"ComfyUI at {svc.base_url}: {e}") from e
    if not outputs:
        raise HTTPException(502, "ComfyUI finished without saving an image")
    outputs.sort(key=lambda p: p.name.split("_gen_")[-1])
    return {"prompt": prompt, "checkpoint": checkpoint, "checkpoints": checkpoints, "width": width, "height": height,
            "seed": wf["10"]["inputs"]["seed"], "notes": notes,
            "outputs": [{"name": p.name, "url": media_url(p)} for p in outputs]}


@router.get("/status")
async def status():
    return await ComfyUIService().status()


@router.get("/options")
async def options():
    return await ComfyUIService().options()


@router.post("/run")
async def run(req: RunRequest):
    image = stored_image(req.image_name) if req.image_name else None
    try:
        outputs = await ComfyUIService().run_workflow(req.workflow, settings.images_dir, image, req.prompt)
    except ComfyUIError as e:
        raise HTTPException(502, str(e)) from e
    return {"outputs": [{"name": p.name, "url": media_url(p)} for p in outputs]}


@router.post("/photoreal")
async def photoreal(req: PhotorealRequest):
    """Snapshot (+ optional depth pass) -> photoreal image using the built-in workflow."""
    snapshot = stored_image(req.image_name)
    depth = stored_image(req.depth_name) if (req.controlnet and req.depth_name) else None
    prompt = req.prompt or photoreal_prompt(req.style, req.title, req.labels)
    notes: list[str] = []
    controlnet = req.controlnet or None
    if controlnet:
        ck, cn = model_family(req.checkpoint), model_family(controlnet)
        if "unknown" not in (ck, cn) and ck != cn:
            notes.append(f"Skipped ControlNet {controlnet}: it is {cn.upper()} but the checkpoint is {ck.upper()}.")
            controlnet = None

    svc = ComfyUIService()

    async def attempt(cn: str | None):
        image_on_server = await svc.upload_image(snapshot)
        depth_on_server = await svc.upload_image(depth) if (cn and depth) else None
        wf = photoreal_workflow(
            checkpoint=req.checkpoint, image_name=image_on_server, prompt=prompt, negative=req.negative,
            denoise=req.denoise, steps=req.steps, cfg=req.cfg, seed=req.seed, megapixels=req.megapixels,
            controlnet=cn, control_image_name=depth_on_server or image_on_server, control_strength=req.control_strength,
        )
        return wf, await svc.run_workflow(wf, settings.images_dir)

    try:
        try:
            workflow, outputs = await attempt(controlnet)
        except ComfyUIError as e:
            if not (controlnet and is_shape_mismatch(str(e))):
                raise
            # The ControlNet doesn't match the checkpoint's architecture: retry without it.
            notes.append(f"ControlNet {controlnet} doesn't match checkpoint {req.checkpoint}, so it ran without ControlNet. "
                         "Pick a ControlNet made for the same model family (e.g. SDXL with SDXL).")
            workflow, outputs = await attempt(None)
    except ComfyUIError as e:
        raise HTTPException(502, str(e)) from e
    except Exception as e:  # network errors etc.
        raise HTTPException(502, f"ComfyUI at {svc.base_url}: {e}") from e
    if not outputs:
        raise HTTPException(502, "ComfyUI finished without saving an image")
    return {"prompt": prompt, "seed": workflow["7"]["inputs"]["seed"], "used_controlnet": "12" in workflow,
            "notes": notes, "outputs": [{"name": p.name, "url": media_url(p)} for p in outputs]}



class H3StillRequest(BaseModel):
    image_name: str  # usually the photoreal result
    layout_image_name: str | None = None  # optional second reference: the three.js snapshot
    labels: list[str] = Field(default_factory=list)
    extra: str = ""
    prompt: str | None = None  # full override
    unet: str | None = None
    turbo: bool = True
    megapixels: float = Field(1.0, ge=0.3, le=2.0)
    steps: int | None = Field(None, ge=1, le=60)
    seed: int | None = None


def _pick(options: list[str], *patterns: str) -> str | None:
    for pat in patterns:
        for o in options:
            if pat in o.lower():
                return o
    return None


async def _h3_models(svc: ComfyUIService) -> dict:
    """Find the local MiniMax H3 model files from ComfyUI's loader dropdowns."""
    unets = [u for u in await svc.combo("UNETLoader", "unet_name") if "minimax_h3" in u.lower()]
    clips = [c for c in await svc.combo("CLIPLoader", "clip_name") if "minimax" in c.lower()]
    vaes = await svc.combo("VAELoader", "vae_name")
    loras = await svc.combo("LoraLoaderModelOnly", "lora_name")
    return {
        "available": await svc.has_node("MiniMaxH3ReferenceToVideo"),
        "unets": unets,
        "unet": _pick(unets, "ref2va_pruned_int8", "ref2va"),
        "clip": _pick(clips, "minimax"),
        "video_vae": _pick(vaes, "minimax_h3_video_vae_int8", "minimax_h3_video_vae"),
        "audio_vae": _pick(vaes, "minimax_h3_audio_vae"),
        "turbo_lora": _pick(loras, "minimax_h3_ref2v_turbo"),
    }


@router.get("/h3-still/options")
async def h3_still_options():
    svc = ComfyUIService()
    m = await _h3_models(svc)
    m["prompt"] = h3_still_prompt([])
    return m


@router.post("/h3-still")
async def h3_still(req: H3StillRequest):
    """Photoreal image -> real-camera still with local MiniMax H3 (ref2v clip, one frame kept)."""
    svc = ComfyUIService()
    m = await _h3_models(svc)
    if not m["available"]:
        raise HTTPException(400, "Your ComfyUI has no MiniMaxH3ReferenceToVideo node. Update ComfyUI.")
    unet = req.unet if req.unet in m["unets"] else m["unet"]
    missing = [k for k in ("clip", "video_vae") if not m[k]] + ([] if unet else ["ref2va UNET"])
    if missing:
        raise HTTPException(400, f"Can't find MiniMax H3 model files in ComfyUI: {', '.join(missing)}")
    source = stored_image(req.image_name)
    layout = stored_image(req.layout_image_name) if req.layout_image_name else None
    prompt = (req.prompt or h3_still_prompt(req.labels, req.extra)).strip()
    if layout and "second reference" not in prompt:
        prompt += " Use the second reference only for where things sit; ignore its flat 3D look."

    from PIL import Image  # pillow is in requirements

    with Image.open(source) as im:
        width, height = snap_dims(*im.size, megapixels=req.megapixels)
    try:
        src_name = await svc.upload_image(source)
        layout_name = await svc.upload_image(layout) if layout else None
        workflow = h3_still_workflow(
            image_name=src_name, layout_image_name=layout_name, prompt=prompt, width=width, height=height,
            unet=unet, clip=m["clip"], video_vae=m["video_vae"], audio_vae=m["audio_vae"],
            turbo_lora=m["turbo_lora"] if req.turbo else None, steps=req.steps, seed=req.seed,
        )
        outputs = await svc.run_workflow(workflow, settings.images_dir)
    except ComfyUIError as e:
        raise HTTPException(502, str(e)) from e
    except Exception as e:
        raise HTTPException(502, f"ComfyUI at {svc.base_url}: {e}") from e
    if not outputs:
        raise HTTPException(502, "ComfyUI finished without saving an image")
    return {"prompt": prompt, "width": width, "height": height, "unet": unet,
            "turbo": bool(req.turbo and m["turbo_lora"]), "seed": workflow["9"]["inputs"]["noise_seed"],
            "outputs": [{"name": p.name, "url": media_url(p)} for p in outputs]}


@router.post("/h3-still/workflow")
async def h3_still_workflow_file(req: H3StillRequest):
    """The same workflow, images already uploaded, to open in ComfyUI and inspect or tweak."""
    svc = ComfyUIService()
    m = await _h3_models(svc)
    source = stored_image(req.image_name)
    from PIL import Image

    with Image.open(source) as im:
        width, height = snap_dims(*im.size, megapixels=req.megapixels)
    src_name = await svc.upload_image(source)
    return h3_still_workflow(
        image_name=src_name, prompt=(req.prompt or h3_still_prompt(req.labels, req.extra)), width=width, height=height,
        unet=req.unet if req.unet in m["unets"] else m["unet"], clip=m["clip"], video_vae=m["video_vae"],
        audio_vae=m["audio_vae"], turbo_lora=m["turbo_lora"] if req.turbo else None, steps=req.steps, seed=req.seed,
    )
