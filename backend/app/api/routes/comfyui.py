from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel

from app.services.comfyui_service import ComfyUIService

router = APIRouter(prefix="/comfyui", tags=["comfyui"])
service = ComfyUIService()


class QueueRequest(BaseModel):
    workflow: dict[str, Any]


@router.post("/queue")
async def queue(req: QueueRequest):
    return await service.queue_prompt(req.workflow)
