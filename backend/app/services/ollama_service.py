from app.core.config import settings


class OllamaService:
    """Talks to a local Ollama server (e.g. to write prompts for image/video generation)."""

    def __init__(self, base_url: str = settings.ollama_url, model: str = settings.ollama_model):
        self.base_url = base_url
        self.model = model

    async def generate(self, prompt: str, model: str | None = None) -> dict:
        # TODO: POST {base_url}/api/generate with httpx
        return {"stub": True, "service": "ollama", "model": model or self.model, "prompt": prompt}
