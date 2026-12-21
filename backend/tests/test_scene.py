import asyncio
import json

import httpx

from app.models.scene import SceneSpec
from app.services.ollama_service import OllamaError, OllamaService

GOOD = {
    "title": "Room",
    "plan": ["walls", "sofa"],
    "camera": {"position": [0, 2, 6], "target": [0, 1, 0]},
    "lights": [],
    "objects": [
        {"id": "w", "kind": "wall", "position": [0, 0, -2], "rotation": [0, 0, 0], "size": [5, 2.8, 0.15], "color": "#eee"},
        {"id": "w", "kind": "Sofa", "position": [0, 0], "rotation": [0, 0, 0], "size": [2, -0.8, 0.9], "color": "#345"},
        {"kind": "spaceship", "position": [1, 0, 1], "rotation": [0, 0, 0], "size": [1, 1, 1], "color": "#f00"},
    ],
}


def _service(replies: list[str], seen: list[dict]) -> OllamaService:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        text = replies.pop(0)
        # Ollama streams NDJSON: a thinking chunk, the content in pieces, then done.
        lines = [{"message": {"role": "assistant", "thinking": "hmm"}, "done": False}]
        lines += [{"message": {"role": "assistant", "content": text[i:i + 50]}, "done": False} for i in range(0, len(text), 50)]
        lines.append({"message": {"role": "assistant", "content": ""}, "done": True})
        return httpx.Response(200, content="\n".join(json.dumps(l) for l in lines).encode())

    return OllamaService(base_url="http://ollama.test", model="gemma4", transport=httpx.MockTransport(handler))


def test_design_scene_normalises_output():
    seen: list[dict] = []
    spec = asyncio.run(_service([json.dumps(GOOD)], seen).design_scene("a room", "three walls", images_b64=["aGVsbG8="]))
    assert isinstance(spec, SceneSpec)
    ids = [o.id for o in spec.objects]
    assert len(set(ids)) == 3  # duplicate / missing ids fixed
    assert spec.objects[1].kind == "sofa"  # case fixed
    assert spec.objects[1].position == [0, 0, 0]  # short vector padded
    assert spec.objects[1].size[1] > 0  # negative size fixed
    assert spec.objects[2].kind == "box"  # unknown kind falls back
    assert {l.type for l in spec.lights} >= {"ambient", "directional"}
    body = seen[0]
    assert body["format"]["type"] == "object"
    assert body["messages"][1]["images"] == ["aGVsbG8="]
    assert "three walls" in body["messages"][1]["content"]


def test_design_scene_retries_once_on_bad_json():
    seen: list[dict] = []
    reply = "```json\n" + json.dumps(GOOD) + "\n```"
    spec = asyncio.run(_service(["not json at all", reply], seen).design_scene("a room"))
    assert len(spec.objects) == 3
    assert len(seen) == 2


def test_design_scene_gives_up_after_two_failures():
    seen: list[dict] = []
    try:
        asyncio.run(_service(["nope", "{}"], seen).design_scene("a room"))
    except OllamaError as e:
        assert "usable scene" in str(e)
    else:
        raise AssertionError("expected OllamaError")


def test_streams_and_reports_progress():
    seen: list[dict] = []
    events: list[dict] = []
    spec = asyncio.run(_service([json.dumps(GOOD)], seen).design_scene("a room", on_progress=lambda s: events.append(dict(s))))
    assert seen[0]["stream"] is True
    assert spec.title == "Room"
    assert events[0]["phase"] == "thinking" and events[-1]["tokens"] > 1


def _failing(exc: Exception) -> OllamaService:
    def handler(request: httpx.Request) -> httpx.Response:
        raise exc

    return OllamaService(base_url="http://ollama.test", transport=httpx.MockTransport(handler))


def test_timeout_is_not_reported_as_unreachable():
    try:
        asyncio.run(_failing(httpx.ReadTimeout("")).design_scene("a castle"))
    except OllamaError as e:
        assert "went silent" in str(e) and "Cannot reach" not in str(e)
    else:
        raise AssertionError("expected OllamaError")


def test_connect_error_says_cannot_reach():
    try:
        asyncio.run(_failing(httpx.ConnectError("refused")).design_scene("a castle"))
    except OllamaError as e:
        assert str(e).startswith("Cannot reach Ollama")
    else:
        raise AssertionError("expected OllamaError")


def test_ollama_error_chunk_is_surfaced():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=json.dumps({"error": "model requires more system memory"}).encode())

    svc = OllamaService(base_url="http://ollama.test", transport=httpx.MockTransport(handler))
    try:
        asyncio.run(svc.design_scene("a castle"))
    except OllamaError as e:
        assert "more system memory" in str(e)
    else:
        raise AssertionError("expected OllamaError")
