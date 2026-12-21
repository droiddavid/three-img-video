from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.services.ollama_service import OllamaError, OllamaService

router = APIRouter(prefix="/ollama", tags=["ollama"])


class GenerateRequest(BaseModel):
    prompt: str
    model: str | None = None


@router.get("/models")
async def models():
    try:
        return {"models": await OllamaService().list_models()}
    except OllamaError as e:
        raise HTTPException(502, str(e)) from e


@router.post("/generate")
async def generate(req: GenerateRequest):
    try:
        return await OllamaService().generate(req.prompt, req.model)
    except OllamaError as e:
        raise HTTPException(502, str(e)) from e
