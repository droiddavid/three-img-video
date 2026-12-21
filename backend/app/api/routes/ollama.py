from fastapi import APIRouter
from pydantic import BaseModel

from app.services.ollama_service import OllamaService

router = APIRouter(prefix="/ollama", tags=["ollama"])
service = OllamaService()


class GenerateRequest(BaseModel):
    prompt: str
    model: str | None = None


@router.post("/generate")
async def generate(req: GenerateRequest):
    return await service.generate(req.prompt, req.model)
