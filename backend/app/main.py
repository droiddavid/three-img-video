import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.routes import comfyui, director, health, jobs, media, minimax, ollama, photo3d, scenes
from app.core.config import settings

logging.basicConfig(level=logging.INFO)

app = FastAPI(title="Three JS 2 Img 2 Video API", version="0.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

for router in (health.router, ollama.router, scenes.router, media.router, comfyui.router, minimax.router, jobs.router, photo3d.router, director.router):
    app.include_router(router, prefix="/api")

# Generated images and videos: /media/images/..., /media/videos/...
settings.storage_dir.mkdir(parents=True, exist_ok=True)
app.mount("/media", StaticFiles(directory=settings.storage_dir), name="media")
