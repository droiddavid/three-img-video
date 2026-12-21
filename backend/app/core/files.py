import re
import uuid
from pathlib import Path

from fastapi import HTTPException

from app.core.config import settings

_SAFE = re.compile(r"^[A-Za-z0-9._-]+$")


def new_name(prefix: str, ext: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}{ext}"


def media_url(path: Path) -> str:
    rel = path.resolve().relative_to(Path(settings.storage_dir).resolve())
    return "/media/" + rel.as_posix()


def stored_image(name: str) -> Path:
    """Resolve a file name the client sent back to us, refusing anything outside storage/images."""
    if not _SAFE.match(name):
        raise HTTPException(400, "Invalid image name")
    p = settings.images_dir / name
    if not p.is_file():
        raise HTTPException(404, f"Image {name} not found")
    return p
