from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import comfyui, ffmpeg, health, minimax, ollama
from app.core.config import settings

app = FastAPI(title="Three JS 2 Img 2 Video API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

for router in (health.router, ollama.router, comfyui.router, minimax.router, ffmpeg.router):
    app.include_router(router, prefix="/api")
