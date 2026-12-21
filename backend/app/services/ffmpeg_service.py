import shutil

from app.core.config import settings


class FFmpegService:
    """Wraps the ffmpeg CLI (frames -> video, concatenation, audio, etc.)."""

    def __init__(self, ffmpeg_path: str = settings.ffmpeg_path):
        self.ffmpeg_path = ffmpeg_path

    def available(self) -> bool:
        return shutil.which(self.ffmpeg_path) is not None

    async def stitch_frames(self, frame_dir: str, fps: int = 30) -> dict:
        # TODO: run ffmpeg -framerate {fps} -i {frame_dir}/%05d.png -c:v libx264 -pix_fmt yuv420p out.mp4
        return {"stub": True, "service": "ffmpeg", "frame_dir": frame_dir, "fps": fps, "ffmpeg_found": self.available()}
