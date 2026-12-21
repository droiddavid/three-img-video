from fastapi import APIRouter

from app.core.config import settings
from app.services.comfyui_service import ComfyUIService
from app.services.ffmpeg_service import FFmpegService
from app.services.ollama_service import OllamaError, OllamaService

router = APIRouter(tags=["health"])


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/status")
async def status() -> dict:
    """What is reachable right now, for the UI's status panel."""
    try:
        models = await OllamaService().list_models()
        ollama = {"online": True, "models": models, "default_model": settings.ollama_model}
    except OllamaError as e:
        ollama = {"online": False, "error": str(e), "models": [], "default_model": settings.ollama_model}
    comfy = await ComfyUIService().status()
    return {
        "ollama": ollama,
        "comfyui": {
            "online": comfy.get("online", False),
            "url": comfy.get("url", settings.comfyui_url),
            "configured_url": settings.comfyui_url,
            "error": comfy.get("error"),
        },
        "minimax": {"configured": bool(settings.minimax_api_key), "model": settings.minimax_video_model},
        "ffmpeg": {"available": FFmpegService().available()},
    }
