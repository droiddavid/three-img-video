from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.core.config import settings
from app.core.files import media_url, stored_image
from app.services.comfyui_service import ComfyUIError, ComfyUIService
from app.services.model_family import is_shape_mismatch, model_family
from app.services.comfyui_workflows import (
    DEFAULT_NEGATIVE,
    H3_IMAGE_MODELS,
    REAL_PHOTO_LAYOUT_HINT,
    REAL_PHOTO_PROMPT,
    photoreal_prompt,
    photoreal_workflow,
    real_photo_workflow,
)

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


class RealPhotoRequest(BaseModel):
    image_name: str  # usually the photoreal result
    layout_image_name: str | None = None  # optional: the three.js snapshot as a layout guide (@Image2)
    prompt: str | None = None
    style: str = ""
    model: str = H3_IMAGE_MODELS[0]
    size: str = Field("2K", pattern="^(2K|4K)$")
    aspect_ratio: str = "auto"
    seed: int | None = None


@router.get("/real-photo/defaults")
def real_photo_defaults():
    return {"prompt": REAL_PHOTO_PROMPT, "models": H3_IMAGE_MODELS}


@router.post("/real-photo")
async def real_photo(req: RealPhotoRequest):
    """Photoreal render -> real-camera photo with the MiniMax H3 Image partner node in ComfyUI."""
    if not settings.comfy_api_key:
        raise HTTPException(400, "COMFY_API_KEY is not set in backend\\.env. Create one at https://platform.comfy.org/login")
    if req.model not in H3_IMAGE_MODELS:
        raise HTTPException(400, f"model must be one of {H3_IMAGE_MODELS}")
    source = stored_image(req.image_name)
    layout = stored_image(req.layout_image_name) if req.layout_image_name else None
    prompt = (req.prompt or REAL_PHOTO_PROMPT).strip()
    if layout and "@Image2" not in prompt:
        prompt += REAL_PHOTO_LAYOUT_HINT
    if req.style.strip():
        prompt += " " + req.style.strip()

    svc = ComfyUIService()
    if not await svc.has_node("MinimaxH3ImageNode"):
        raise HTTPException(400, "Your ComfyUI doesn't have the MiniMax H3 Image node. Update ComfyUI (Desktop: Help > Check for updates) and try again.")
    try:
        src_name = await svc.upload_image(source)
        layout_name = await svc.upload_image(layout) if layout else None
        workflow = real_photo_workflow(image_name=src_name, prompt=prompt, layout_image_name=layout_name,
                                       model=req.model, size=req.size, aspect_ratio=req.aspect_ratio, seed=req.seed)
        outputs = await svc.run_workflow(workflow, settings.images_dir, extra_data={"api_key_comfy_org": settings.comfy_api_key})
    except ComfyUIError as e:
        raise HTTPException(502, str(e)) from e
    except Exception as e:
        raise HTTPException(502, f"ComfyUI at {svc.base_url}: {e}") from e
    if not outputs:
        raise HTTPException(502, "ComfyUI finished without saving an image")
    return {"prompt": prompt, "model": req.model, "outputs": [{"name": p.name, "url": media_url(p)} for p in outputs]}
