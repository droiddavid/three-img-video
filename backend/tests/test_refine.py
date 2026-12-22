import io
import json

from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.services import ollama_service


def _png(color: str) -> bytes:
    b = io.BytesIO()
    Image.new("RGB", (64, 48), color).save(b, "PNG")
    return b.getvalue()


SCENE = {"title": "t", "camera": {"position": [0, 1.6, 5], "target": [0, 1, 0], "fov": 60},
         "lights": [], "objects": [{"id": "a", "kind": "box", "position": [0, 0, 0], "rotation": [0, 0, 0], "size": [1, 1, 1], "color": "#ff0000"}]}


def test_refine_round_critiques_then_edits(monkeypatch):
    calls = []

    async def fake_critique(self, t64, r64, prompt="", description="", depth_notes="", model=None, on_progress=None):
        calls.append("critique")
        return {"score": 4.5, "matches": ["box"], "differences": ["box is red, target is green"], "actions": ["make the box green"]}

    async def fake_refine(self, scene, critique, t64, prompt="", instructions="", description="", model=None, on_progress=None):
        calls.append(("refine", critique["actions"][0]))
        scene = json.loads(json.dumps(scene))
        scene["objects"][0]["color"] = "#00ff00"
        return ollama_service.SceneSpec.model_validate(scene)

    monkeypatch.setattr(ollama_service.OllamaService, "critique", fake_critique)
    monkeypatch.setattr(ollama_service.OllamaService, "refine_scene", fake_refine)
    r = TestClient(app).post(
        "/api/scenes/refine",
        data={"scene": json.dumps(SCENE), "prompt": "a green box", "round_no": "2"},
        files={"target": ("t.png", _png("#00ff00"), "image/png"), "render": ("r.png", _png("#ff0000"), "image/png")},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["round"] == 2 and body["score"] == 4.5
    assert body["scene"]["objects"][0]["color"] == "#00ff00"
    assert body["scene"]["camera"]["fov"] == 60
    assert 0 <= body["measured"]["overall"] <= 100 and body["depth_used"] is False
    assert calls == ["critique", ("refine", "make the box green")]
