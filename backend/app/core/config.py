from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"
    comfyui_url: str = "http://127.0.0.1:8188"
    minimax_api_key: str = ""
    minimax_base_url: str = "https://api.minimax.io"
    ffmpeg_path: str = "ffmpeg"
    storage_dir: Path = Path("../storage")
    cors_origins: list[str] = ["http://localhost:5173"]


settings = Settings()
