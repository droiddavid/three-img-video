from fastapi import APIRouter
from pydantic import BaseModel

from app.services.minimax_service import MiniMaxService

router = APIRouter(prefix="/minimax", tags=["minimax"])
service = MiniMaxService()


class VideoRequest(BaseModel):
    prompt: str
    image_url: str | None = None


@router.post("/video")
async def create_video(req: VideoRequest):
    return await service.create_video(req.prompt, req.image_url)
