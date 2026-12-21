import shutil

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.core.config import settings
from app.core.files import media_url, new_name
from app.services.ffmpeg_service import FFmpegError, FFmpegService

router = APIRouter(tags=["media"])


@router.post("/media/snapshot")
async def save_snapshot(image: UploadFile = File(...)):
    """Saves a PNG grabbed from the three.js canvas (scene -> image)."""
    data = await image.read()
    if not data:
        raise HTTPException(400, "Empty image")
    out = settings.images_dir / new_name("snapshot", ".png")
    out.write_bytes(data)
    return {"name": out.name, "url": media_url(out)}


@router.post("/video/turntable")
async def turntable(frames: list[UploadFile] = File(...), fps: int = Form(30)):
    """Frames captured while orbiting the camera -> MP4 via ffmpeg (scene -> video)."""
    if len(frames) < 2:
        raise HTTPException(400, "Need at least 2 frames")
    job = new_name("turntable", "")
    frame_dir = settings.frames_dir / job
    frame_dir.mkdir(parents=True)
    try:
        for i, f in enumerate(frames, start=1):
            (frame_dir / f"{i:05d}.jpg").write_bytes(await f.read())
        out = settings.videos_dir / f"{job}.mp4"
        await FFmpegService().stitch_frames(frame_dir, out, fps=max(1, min(fps, 60)))
    except FFmpegError as e:
        raise HTTPException(500, str(e)) from e
    finally:
        shutil.rmtree(frame_dir, ignore_errors=True)
    return {"name": out.name, "url": media_url(out), "frames": len(frames), "fps": fps}
