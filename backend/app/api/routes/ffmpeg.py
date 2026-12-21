from fastapi import APIRouter
from pydantic import BaseModel

from app.services.ffmpeg_service import FFmpegService

router = APIRouter(prefix="/ffmpeg", tags=["ffmpeg"])
service = FFmpegService()


class StitchRequest(BaseModel):
    frame_dir: str
    fps: int = 30


@router.post("/stitch")
async def stitch(req: StitchRequest):
    return await service.stitch_frames(req.frame_dir, req.fps)
