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

    async def join_clips(self, parts: list[tuple[Path, int]], out_file: Path, fps: float = 24.0) -> Path:
        """Clips -> one MP4: each clip cut to its first n frames (MiniMax H3 makes a few extra), then joined end to
        end. Sound is kept when every clip has it."""
        out_file.parent.mkdir(parents=True, exist_ok=True)
        args: list[str] = []
        for p, _ in parts:
            args += ["-i", str(p)]
        audio = all([await asyncio.to_thread(self._has_audio, p) for p, _ in parts])
        chains, labels = [], []
        for i, (_, n) in enumerate(parts):
            secs = n / fps
            chains.append(f"[{i}:v]trim=end_frame={n},setpts=PTS-STARTPTS,fps={fps:g},"
                          f"scale=trunc(iw/2)*2:trunc(ih/2)*2,setsar=1[v{i}]")
            labels.append(f"[v{i}]")
            if audio:
                chains.append(f"[{i}:a]atrim=end={secs:.4f},asetpts=PTS-STARTPTS,aresample=48000[a{i}]")
                labels.append(f"[a{i}]")
        chains.append("".join(labels) + f"concat=n={len(parts)}:v=1:a={1 if audio else 0}[v]" + ("[a]" if audio else ""))
        args += ["-filter_complex", ";".join(chains), "-map", "[v]"]
        if audio:
            args += ["-map", "[a]", "-c:a", "aac"]
        args += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_file)]
        await self.run(args)
        return out_file

    def _has_audio(self, path: Path) -> bool:
        probe = shutil.which("ffprobe") or str(Path(self.ffmpeg_path).with_name("ffprobe"))
        try:
            r = subprocess.run([probe, "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
                                "-of", "csv=p=0", str(path)], capture_output=True, stdin=subprocess.DEVNULL, timeout=60)
        except (OSError, subprocess.SubprocessError):
            return False
        return bool(r.stdout.strip())

    async def pad_end(self, src: Path, out_file: Path, frames: int = 20) -> Path:
        """The video with its last frame held for `frames` more frames (H3 clips can run a few frames past the end)."""
        await self.run(["-i", str(src), "-vf", f"tpad=stop_mode=clone:stop={int(frames)}", "-an",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", str(out_file)])
        return out_file
