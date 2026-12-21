import io
import shutil

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def _jpeg(color: str) -> bytes:
    PIL = pytest.importorskip("PIL.Image")
    buf = io.BytesIO()
    PIL.new("RGB", (64, 48), color).save(buf, "JPEG")
    return buf.getvalue()


def test_snapshot_saved_and_served():
    r = client.post("/api/media/snapshot", files={"image": ("s.png", b"\x89PNG fake", "image/png")})
    assert r.status_code == 200
    url = r.json()["url"]
    assert client.get(url).content == b"\x89PNG fake"


def test_bad_image_name_rejected():
    r = client.post("/api/minimax/video", json={"prompt": "x", "image_name": "../secret.txt"})
    assert r.status_code == 400


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_turntable_makes_mp4():
    frames = [("frames", (f"{i}.jpg", _jpeg(c), "image/jpeg")) for i, c in enumerate(["red", "green", "blue", "white"])]
    r = client.post("/api/video/turntable", files=frames, data={"fps": "4"})
    assert r.status_code == 200, r.text
    video = client.get(r.json()["url"]).content
    assert video[4:8] == b"ftyp"
