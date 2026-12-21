from typing import Any

from app.core.config import settings


class ComfyUIService:
    """Queues workflows on a ComfyUI server (e.g. img2img on rendered Three.js frames)."""

    def __init__(self, base_url: str = settings.comfyui_url):
        self.base_url = base_url

    async def queue_prompt(self, workflow: dict[str, Any]) -> dict:
        # TODO: POST {base_url}/prompt, then poll /history/{prompt_id}
        return {"stub": True, "service": "comfyui", "nodes": len(workflow)}
