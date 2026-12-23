from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/app/core/config.py -> project root is three levels up from "app"
PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Ollama (local LLM that designs the scene)
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "gemma4:e4b"  # fits an 8 GB GPU; gemma4:31b (~21 GB) mostly runs on the CPU
    # Replies are streamed, so this is the longest Ollama may go silent (e.g. while loading a big model),
    # not a cap on total generation time. OLLAMA_MAX_MINUTES is the overall safety limit.
    ollama_idle_timeout_s: float = 600.0
    ollama_max_minutes: float = 60.0
    ollama_num_ctx: int = 16384
    # Thinking models (gemma4, qwen3.5, deepseek) can reason for thousands of tokens before writing the scene.
    # Off by default: the JSON schema already forces a structured answer.
    ollama_think: bool = False
    # Hard cap on reply length so a model that loops can't run for an hour. A big scene is ~4-6k tokens.
    ollama_num_predict: int = 8192
    # Asked of the model in the prompt; more objects = proportionally longer generation.
    ollama_max_objects: int = 60

    # ComfyUI (image workflows)
    comfyui_url: str = "http://127.0.0.1:8000"  # ComfyUI Desktop default; the portable/git install uses 8188
    comfyui_timeout_s: float = 1800.0  # first H3 run loads ~40 GB of models
    # H3 work grows much faster than a clip's length: short clips (split at the film's cuts) are far quicker
    h3_clip_frames: int = 192  # 8 s at 24 fps (5 + 17k frames: 192 -> H3 makes 192)
    comfyui_video_timeout_s: float = 4 * 3600.0  # an H3 video on an 8 GB laptop GPU takes ~2-3 min per step

    # Photo -> 3D (MoGe-2 + Grounding DINO + SAM 2, run by app/workers/photo3d_worker.py).
    # A Python with PyTorch + CUDA. Empty = ComfyUI Desktop's own (~/Documents/ComfyUI/.venv), which has everything.
    vision_python: str = ""
    photo3d_moge_model: str = "microsoft/moge-2-vitl-normal"
    photo3d_detector: str = "IDEA-Research/grounding-dino-tiny"
    photo3d_segmenter: str = "facebook/sam2.1-hiera-small"
    photo3d_max_side: int = 1024  # photo size MoGe measures (long side, pixels)
    photo3d_mesh_side: int = 400  # mesh grid resolution (long side); 400 = ~120k triangles
    photo3d_worker_minutes: float = 30.0

    # MiniMax (image -> video). Set MINIMAX_VIDEO_MODEL to the H3 model id once it is on your account.
    minimax_api_key: str = ""
    minimax_base_url: str = "https://api.minimax.io"
    minimax_video_model: str = "MiniMax-Hailuo-2.3"

    # ffmpeg
    ffmpeg_path: str = "ffmpeg"

    # Port the API listens on when started with `python run.py`. The Vite proxy (frontend/vite.config.ts) must match.
    port: int = 8002

    storage_dir: Path = PROJECT_ROOT / "storage"
    cors_origins: list[str] = ["http://localhost:5173"]

    @property
    def images_dir(self) -> Path:
        return self._sub("images")

    @property
    def videos_dir(self) -> Path:
        return self._sub("videos")

    @property
    def frames_dir(self) -> Path:
        return self._sub("frames")

    @property
    def scenes_dir(self) -> Path:
        return self._sub("scenes")

    @property
    def director_dir(self) -> Path:
        return self._sub("director")

    @property
    def photo3d_dir(self) -> Path:
        return self._sub("photo3d")

    def _sub(self, name: str) -> Path:
        p = Path(self.storage_dir).resolve() / name
        p.mkdir(parents=True, exist_ok=True)
        return p


settings = Settings()
