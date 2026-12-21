from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_status_reports_offline_services():
    r = client.get("/api/status")
    assert r.status_code == 200
    body = r.json()
    assert body["ollama"]["online"] is False
    assert "available" in body["ffmpeg"]
