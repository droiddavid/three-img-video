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
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": [{"name": "gemma4:latest", "size": 100, "size_vram": 40}]})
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
    svc = _service(["SUBJECT: a red sofa in a white room", json.dumps(GOOD)], seen)
    spec = asyncio.run(svc.design_scene("a room", "three walls", images_b64=["aGVsbG8="]))
    assert isinstance(spec, SceneSpec)
    ids = [o.id for o in spec.objects]
    assert len(set(ids)) == 3  # duplicate / missing ids fixed
    assert spec.objects[1].kind == "sofa"  # case fixed
    assert spec.objects[1].position == [0, 0, 0]  # short vector padded
    assert spec.objects[1].size[1] > 0  # negative size fixed
    assert spec.objects[2].kind == "box"  # unknown kind falls back
    assert {l.type for l in spec.lights} >= {"ambient", "directional"}
    # Pass 1 describes the image (plain text, image attached), pass 2 plans from description + prompt.
    describe, plan = seen
    assert "format" not in describe and describe["messages"][0]["images"] == ["aGVsbG8="]
    assert "Look very carefully" in describe["messages"][0]["content"]
    assert plan["format"]["type"] == "object"
    assert plan["messages"][1]["images"] == ["aGVsbG8="]
    assert "three walls" in plan["messages"][1]["content"]
    assert "a red sofa in a white room" in plan["messages"][1]["content"]
    assert svc.last_image_description.startswith("SUBJECT")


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


def test_thinking_off_reply_capped_and_gpu_share_reported():
    seen: list[dict] = []
    events: list[dict] = []
    asyncio.run(_service([json.dumps(GOOD)], seen).design_scene("a room", on_progress=lambda s: events.append(dict(s))))
    assert seen[0]["think"] is False
    assert seen[0]["options"]["num_predict"] > 0
    assert events[-1]["gpu_pct"] == 40
    assert "at most" in seen[0]["messages"][0]["content"]


def _raw(chunks: list[dict], status: int = 200, first_status_text: str | None = None) -> tuple[OllamaService, list[dict]]:
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": []})
        seen.append(json.loads(request.content))
        if first_status_text and len(seen) == 1:
            return httpx.Response(400, json={"error": first_status_text})
        return httpx.Response(status, content="\n".join(json.dumps(c) for c in chunks).encode())

    return OllamaService(base_url="http://ollama.test", model="m", transport=httpx.MockTransport(handler)), seen


def test_model_without_thinking_is_retried_without_the_flag():
    svc, seen = _raw([{"message": {"content": "hi"}, "done": True}], first_status_text='"m" does not support thinking')
    assert asyncio.run(svc.chat([])) == "hi"
    assert "think" in seen[0] and "think" not in seen[1]


def test_length_limit_gives_clear_error():
    svc, _ = _raw([{"message": {"content": "{"}, "done": False}, {"message": {"content": ""}, "done": True, "done_reason": "length"}])
    try:
        asyncio.run(svc.chat([], fmt={"type": "object"}))
    except OllamaError as e:
        assert "reply limit" in str(e)
    else:
        raise AssertionError("expected OllamaError")


def test_endless_whitespace_is_stopped():
    svc, _ = _raw([{"message": {"content": "{"}, "done": False}] + [{"message": {"content": "\n "}, "done": False}] * 300)
    try:
        asyncio.run(svc.chat([]))
    except OllamaError as e:
        assert "blank space" in str(e)
    else:
        raise AssertionError("expected OllamaError")


def test_no_image_means_single_pass():
    seen: list[dict] = []
    svc = _service([json.dumps(GOOD)], seen)
    asyncio.run(svc.design_scene("a room"))
    assert len(seen) == 1 and svc.last_image_description == ""


def test_example_in_prompt_is_a_valid_scene():
    from app.services.scene_prompt import _EXAMPLE

    spec = SceneSpec.model_validate(_EXAMPLE)
    kinds = {o.kind for o in spec.objects}
    assert {"terrain", "tower", "forest", "house"} <= kinds
    assert spec.objects[2].on == "hill" and spec.fog > 0
