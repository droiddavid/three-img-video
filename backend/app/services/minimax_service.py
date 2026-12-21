import base64
import mimetypes
from pathlib import Path

import httpx

from app.core.config import settings


class MiniMaxError(RuntimeError):
    pass


class MiniMaxService:
    """MiniMax (Hailuo) image-to-video.

    Docs: https://platform.minimax.io/docs/api-reference/video-generation-i2v
    Flow: create task -> poll status -> retrieve file -> download.
    """

    def __init__(self, api_key: str | None = None, base_url: str | None = None, model: str | None = None):
        self.api_key = api_key if api_key is not None else settings.minimax_api_key
        self.base_url = (base_url or settings.minimax_base_url).rstrip("/")
        self.model = model or settings.minimax_video_model

    def _client(self) -> httpx.AsyncClient:
        if not self.api_key:
            raise MiniMaxError("MINIMAX_API_KEY is not set in backend/.env")
        return httpx.AsyncClient(base_url=self.base_url, timeout=60, headers={"Authorization": f"Bearer {self.api_key}"})

    @staticmethod
    def _check(data: dict) -> dict:
        base = data.get("base_resp") or {}
        if base.get("status_code", 0) != 0:
            raise MiniMaxError(f"MiniMax error {base.get('status_code')}: {base.get('status_msg')}")
        return data

    async def create_video(self, prompt: str, image: Path | None = None, duration: int = 6, resolution: str = "768P", model: str | None = None) -> str:
        body: dict = {"model": model or self.model, "prompt": prompt[:2000], "duration": duration, "resolution": resolution}
        if image is not None:
            mime = mimetypes.guess_type(image.name)[0] or "image/png"
            body["first_frame_image"] = f"data:{mime};base64,{base64.b64encode(image.read_bytes()).decode()}"
        async with self._client() as c:
            r = await c.post("/v1/video_generation", json=body)
            r.raise_for_status()
            return self._check(r.json())["task_id"]

    async def query(self, task_id: str) -> dict:
        """Returns {status: Preparing|Queueing|Processing|Success|Fail, file_id?}."""
        async with self._client() as c:
            r = await c.get("/v1/query/video_generation", params={"task_id": task_id})
            r.raise_for_status()
            return self._check(r.json())

    async def download(self, file_id: str, dest: Path) -> Path:
        async with self._client() as c:
            r = await c.get("/v1/files/retrieve", params={"file_id": file_id})
            r.raise_for_status()
            url = self._check(r.json())["file"]["download_url"]
        async with httpx.AsyncClient(timeout=300, follow_redirects=True) as c:
            r = await c.get(url)
            r.raise_for_status()
            dest.write_bytes(r.content)
        return dest
