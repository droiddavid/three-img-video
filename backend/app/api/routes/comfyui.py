from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.core.config import settings
from app.core.files import media_url, stored_image
from app.services.comfyui_service import ComfyUIError, ComfyUIService

router = APIRouter(prefix="/comfyui", tags=["comfyui"])


class RunRequest(BaseModel):
    workflow: dict[str, Any]
    image_name: str | None = None  # a snapshot saved by /api/media/snapshot
    prompt: str = ""


@router.get("/status")
async def status():
    return await ComfyUIService().status()


@router.post("/run")
async def run(req: RunRequest):
    image = stored_image(req.image_name) if req.image_name else None
    try:
        outputs = await ComfyUIService().run_workflow(req.workflow, settings.images_dir, image, req.prompt)
    except ComfyUIError as e:
        raise HTTPException(502, str(e)) from e
    return {"outputs": [{"name": p.name, "url": media_url(p)} for p in outputs]}
