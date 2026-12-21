from app.core.config import settings


class MiniMaxService:
    """Calls the MiniMax video API (text/image to video)."""

    def __init__(self, api_key: str = settings.minimax_api_key, base_url: str = settings.minimax_base_url):
        self.api_key = api_key
        self.base_url = base_url

    async def create_video(self, prompt: str, image_url: str | None = None) -> dict:
        # TODO: submit generation task, poll status, download result into storage
        return {"stub": True, "service": "minimax", "prompt": prompt, "image_url": image_url}
