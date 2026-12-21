from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_stub_routes():
    assert client.post("/api/ollama/generate", json={"prompt": "hi"}).json()["stub"] is True
    assert client.post("/api/ffmpeg/stitch", json={"frame_dir": "x"}).json()["stub"] is True
