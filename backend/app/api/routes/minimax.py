import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.core.config import settings
from app.core.files import media_url, stored_image
from app.services.minimax_service import MiniMaxError, MiniMaxService

router = APIRouter(prefix="/minimax", tags=["minimax"])


class VideoRequest(BaseModel):
    prompt: str
    image_name: str | None = None  # a snapshot saved by /api/media/snapshot
    duration: int = 6
    resolution: str = "768P"
    model: str | None = None


@router.post("/video")
async def create_video(req: VideoRequest):
    image = stored_image(req.image_name) if req.image_name else None
    try:
        task_id = await MiniMaxService().create_video(req.prompt, image, req.duration, req.resolution, req.model)
    except (MiniMaxError, httpx.HTTPError) as e:
        raise HTTPException(502, str(e)) from e
    return {"task_id": task_id}


@router.get("/video/{task_id}")
async def video_status(task_id: str):
    """Poll this. When the task succeeds the video is downloaded into storage/videos."""
    if not task_id.isalnum():
        raise HTTPException(400, "Invalid task id")
    out = settings.videos_dir / f"minimax_{task_id}.mp4"
    if out.is_file():
        return {"status": "Success", "url": media_url(out)}
    svc = MiniMaxService()
    try:
        data = await svc.query(task_id)
        if data.get("status") == "Success" and data.get("file_id"):
            await svc.download(data["file_id"], out)
            return {"status": "Success", "url": media_url(out)}
    except (MiniMaxError, httpx.HTTPError) as e:
        raise HTTPException(502, str(e)) from e
    return {"status": data.get("status", "Unknown")}
