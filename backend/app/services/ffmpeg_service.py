import asyncio
import shutil
import subprocess
from pathlib import Path

from app.core.config import settings


class FFmpegError(RuntimeError):
    pass


class FFmpegService:
    """Wraps the ffmpeg CLI."""

    def __init__(self, ffmpeg_path: str | None = None):
        self.ffmpeg_path = ffmpeg_path or settings.ffmpeg_path

    def available(self) -> bool:
        return shutil.which(self.ffmpeg_path) is not None

    async def run(self, args: list[str]) -> None:
        if not self.available():
            raise FFmpegError(f"ffmpeg not found ('{self.ffmpeg_path}'). Install it or set FFMPEG_PATH in backend/.env.")
        # asyncio subprocesses need the Proactor loop on Windows, and uvicorn --reload runs a
        # Selector loop there (NotImplementedError). A blocking run in a worker thread works everywhere.
        cmd = [self.ffmpeg_path, "-hide_banner", "-loglevel", "error", "-y", *args]
        proc = await asyncio.to_thread(subprocess.run, cmd, capture_output=True, stdin=subprocess.DEVNULL)
        if proc.returncode != 0:
            raise FFmpegError(proc.stderr.decode(errors="replace")[-1500:] or f"ffmpeg exited with {proc.returncode}")

    async def stitch_frames(self, frame_dir: Path, out_file: Path, fps: int = 30, pattern: str = "%05d.jpg") -> Path:
        """Numbered frames -> H.264 MP4 that plays in browsers."""
        out_file.parent.mkdir(parents=True, exist_ok=True)
        await self.run([
            "-framerate", str(fps), "-i", str(frame_dir / pattern),
            "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(out_file),
        ])
        return out_file
