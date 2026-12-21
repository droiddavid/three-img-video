import asyncio
import uuid
from pathlib import Path
from typing import Any

import httpx

from app.core.config import settings


class ComfyUIError(RuntimeError):
    pass


class ComfyUIService:
    """Runs API-format workflows on a ComfyUI server.

    Export a workflow from ComfyUI with "Save (API Format)". Any LoadImage node whose
    image is the text "{{input_image}}" gets the uploaded snapshot swapped in, and any
    string input that is exactly "{{prompt}}" gets the prompt.
    """

    def __init__(self, base_url: str | None = None):
        self.base_url = (base_url or settings.comfyui_url).rstrip("/")

    def _client(self, timeout: float = 30.0) -> httpx.AsyncClient:
        return httpx.AsyncClient(base_url=self.base_url, timeout=timeout)

    async def status(self) -> dict:
        try:
            async with self._client(5) as c:
                r = await c.get("/system_stats")
                r.raise_for_status()
                return {"online": True, **r.json()}
        except httpx.HTTPError as e:
            return {"online": False, "error": str(e)}

    async def upload_image(self, path: Path) -> str:
        async with self._client() as c:
            r = await c.post("/upload/image", files={"image": (path.name, path.read_bytes(), "image/png")}, data={"overwrite": "true"})
            r.raise_for_status()
            return r.json()["name"]

    async def queue_prompt(self, workflow: dict[str, Any]) -> str:
        async with self._client() as c:
            r = await c.post("/prompt", json={"prompt": workflow, "client_id": str(uuid.uuid4())})
            if r.status_code != 200:
                raise ComfyUIError(f"ComfyUI rejected the workflow: {r.text[:800]}")
            return r.json()["prompt_id"]

    async def wait_for(self, prompt_id: str, poll_s: float = 1.5) -> dict:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + settings.comfyui_timeout_s
        async with self._client() as c:
            while loop.time() < deadline:
                r = await c.get(f"/history/{prompt_id}")
                r.raise_for_status()
                hist = r.json().get(prompt_id)
                if hist and hist.get("status", {}).get("completed"):
                    return hist
                if hist and hist.get("status", {}).get("status_str") == "error":
                    raise ComfyUIError(f"Workflow failed: {hist['status']}")
                await asyncio.sleep(poll_s)
        raise ComfyUIError("Timed out waiting for ComfyUI")

    async def download_outputs(self, history: dict, dest_dir: Path) -> list[Path]:
        saved: list[Path] = []
        async with self._client(120) as c:
            for node_out in history.get("outputs", {}).values():
                for kind in ("images", "gifs", "videos"):
                    for f in node_out.get(kind, []):
                        r = await c.get("/view", params={"filename": f["filename"], "subfolder": f.get("subfolder", ""), "type": f.get("type", "output")})
                        r.raise_for_status()
                        out = dest_dir / f"comfy_{uuid.uuid4().hex[:8]}_{f['filename']}"
                        out.write_bytes(r.content)
                        saved.append(out)
        return saved

    async def run_workflow(self, workflow: dict[str, Any], dest_dir: Path, input_image: Path | None = None, prompt: str = "") -> list[Path]:
        if input_image is not None:
            name = await self.upload_image(input_image)
            workflow = _substitute(workflow, "{{input_image}}", name)
        if prompt:
            workflow = _substitute(workflow, "{{prompt}}", prompt)
        try:
            pid = await self.queue_prompt(workflow)
            hist = await self.wait_for(pid)
        except httpx.HTTPError as e:
            raise ComfyUIError(f"Cannot reach ComfyUI at {self.base_url}: {e}") from e
        return await self.download_outputs(hist, dest_dir)


def _substitute(obj: Any, token: str, value: str) -> Any:
    if isinstance(obj, dict):
        return {k: _substitute(v, token, value) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_substitute(v, token, value) for v in obj]
    if obj == token:
        return value
    return obj
