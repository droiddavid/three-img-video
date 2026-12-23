import io
import json

from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.models.director import Script
from app.services import comfyui_service, ollama_service
from app.services.comfyui_workflows import h3_control_length, h3_control_video_workflow

client = TestClient(app)

SCRIPT = {
    "title": "Hello",
    "actors": [{"id": "a", "name": "Ann", "start": [0, 0]}, {"id": "b", "name": "Ben", "start": [2, 0]}],
    "actions": [
        {"actor": "a", "type": "walk_to", "target": "b"},
        {"actor": "a", "type": "handshake", "target": "b"},
        {"actor": "b", "type": "sit", "target": "chair_1"},
        {"actor": "ghost", "type": "wave"},
        {"actor": "b", "type": "pick_up", "target": "no_such_thing"},
    ],
    "video_prompt": "Two friends meet.",
}


def _jpeg(color="#777777", size=(64, 32)) -> bytes:
    b = io.BytesIO()
    Image.new("RGB", size, color).save(b, "JPEG")
    return b.getvalue()


def test_script_validation_keeps_what_is_playable():
    s = Script.model_validate(SCRIPT).validated({"chair_1", "table"})
    assert [a.type for a in s.actions] == ["walk_to", "handshake", "sit", "pick_up"]
    assert s.actions[-1].target is None
    assert any("ghost" in n for n in s.notes) and any("no_such_thing" in n for n in s.notes)


def test_plan_uses_the_model_and_returns_a_valid_script(monkeypatch):
    seen = {}

    async def chat(self, msgs, model=None, fmt=None, on_progress=None, step=""):
        seen["msgs"] = msgs
        seen["fmt"] = fmt
        return json.dumps(SCRIPT)

    monkeypatch.setattr(ollama_service.OllamaService, "chat", chat)
    r = client.post("/api/director/plan", json={
        "instructions": "Ann greets Ben, then Ben sits down.",
        "objects": [{"id": "chair_1", "label": "chair", "position": [1, 0, -2], "size": [0.5, 0.9, 0.5]}],
        "floor": {"min": [-3, -4], "max": [3, 2]}, "job_id": "t1",
    })
    assert r.status_code == 200, r.text
    script = r.json()["script"]
    assert [a["id"] for a in script["actors"]] == ["a", "b"]
    assert all(a["actor"] in ("a", "b") for a in script["actions"])
    text = json.dumps(seen["msgs"])
    assert "chair_1" in text and "Ann greets Ben" in text
    assert seen["fmt"]["type"] == "object"


def test_scripts_save_and_load():
    assert client.get("/api/director/scripts/scene_abcd").status_code == 404
    assert client.put("/api/director/scripts/scene_abcd", json=SCRIPT).status_code == 200
    assert client.get("/api/director/scripts/scene_abcd").json()["title"] == "Hello"
    assert client.put("/api/director/scripts/..%2Fx", json=SCRIPT).status_code in (400, 404)


def _record(frames=6):
    rid = client.post("/api/director/recordings", data={"script": json.dumps(SCRIPT), "fps": "24", "width": "64", "height": "32"}).json()["id"]
    for kind in ("set", "setdepth"):
        r = client.post(f"/api/director/recordings/{rid}/frames", data={"kind": kind, "first": "0"},
                        files=[("frames", ("0.jpg", _jpeg("#999999"), "image/jpeg"))])
        assert r.status_code == 200, r.text
    for kind in ("beauty", "grey", "depth", "pose"):
        files = [("frames", (f"{i}.jpg", _jpeg(), "image/jpeg")) for i in range(frames)]
        r = client.post(f"/api/director/recordings/{rid}/frames", data={"kind": kind, "first": "0"}, files=files)
        assert r.status_code == 200, r.text
    return rid


def test_recording_makes_one_video_per_pass():
    rid = _record()
    r = client.post(f"/api/director/recordings/{rid}/finish")
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["frames"] == 6 and set(out["videos"]) == {"beauty", "grey", "depth", "pose"}
    assert client.post("/api/director/recordings/nope_nope/finish").status_code == 404
    bad = client.post(f"/api/director/recordings/{rid}/frames", data={"kind": "x", "first": "0"},
                      files=[("frames", ("0.jpg", _jpeg(), "image/jpeg"))])
    assert bad.status_code == 400


def test_h3_length_and_workflow():
    assert h3_control_length(1) == 5 and h3_control_length(22) == 22 and h3_control_length(38) == 22 and h3_control_length(39) == 39
    assert h3_control_length(10_000) <= 362
    wf = h3_control_video_workflow(
        reference_names=["ref.png", "plant.png"], control_video_name="g.mp4", prompt="p", width=864, height=480, length=124,
        unet="u", clip="c", video_vae="v", audio_vae=None, turbo_lora=None, controlnet_patch="cn",
        strength=0.9, end_percent=1.0, steps=None, seed=1, fps=24.0)
    types = {n["class_type"] for n in wf.values()}
    assert {"VHS_LoadVideo", "MiniMaxH3FunControlNetApply", "MiniMaxH3ReferenceToVideo", "VHS_VideoCombine"} <= types
    cn = next(n for n in wf.values() if n["class_type"] == "MiniMaxH3FunControlNetApply")
    assert cn["inputs"]["strength"] == 0.9
    lv = next(n for n in wf.values() if n["class_type"] == "VHS_LoadVideo")
    assert lv["inputs"]["video"] == "g.mp4" and lv["inputs"]["frame_load_cap"] == 124
    r2v = next(n for n in wf.values() if n["class_type"] == "MiniMaxH3ReferenceToVideo")["inputs"]
    assert wf[r2v["ref_images.ref_image_1"][0]]["inputs"]["image"] == "plant.png" and "ref_images.ref_image_2" not in r2v
    r2v = next(n for n in wf.values() if n["class_type"] == "MiniMaxH3ReferenceToVideo")["inputs"]
    assert wf[r2v["ref_images.ref_image_1"][0]]["inputs"]["image"] == "plant.png" and "ref_images.ref_image_2" not in r2v


def _fake_join(monkeypatch, sent):
    from app.services import ffmpeg_service

    async def join(self, parts, out, fps=24.0):
        sent.setdefault("joined", []).append([n for _, n in parts])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"joined")
        return out

    monkeypatch.setattr(ffmpeg_service.FFmpegService, "join_clips", join)


def test_video_runs_the_workflow_in_comfyui(monkeypatch, tmp_path):
    rid = _record()
    client.post(f"/api/director/recordings/{rid}/finish")
    sent = {}

    async def status(self):
        return {"online": True}

    async def combo(self, node, field):
        return ["minimax_h3_fun_controlnet_union_pruned_int8_convrot.safetensors"]

    async def has_node(self, name):
        return True

    async def h3_models(svc):
        return {"available": True, "unet": "u.safetensors", "clip": "c.safetensors", "video_vae": "v.safetensors",
                "audio_vae": None, "turbo_lora": "turbo.safetensors"}

    async def upload(self, path):
        return path.name

    async def queue(self, wf):
        sent["wf"] = wf
        return "pid"

    async def wait_for(self, pid, **kw):
        return {"outputs": {}}

    async def download(self, hist, d):
        p = d / "out.mp4"
        p.write_bytes(b"fake")
        return [p]

    from app.api.routes import comfyui as comfy_route
    monkeypatch.setattr(comfy_route, "_h3_models", h3_models)
    _fake_join(monkeypatch, sent)
    for name, fn in (("status", status), ("combo", combo), ("has_node", has_node), ("upload_image", upload),
                     ("queue_prompt", queue), ("wait_for", wait_for), ("download_outputs", download)):
        monkeypatch.setattr(comfyui_service.ComfyUIService, name, fn)
    async def chat(self, msgs, model=None, fmt=None, on_progress=None, step="", num_predict=None):
        return "a tall woman in a white dress" if msgs[0].get("images") else "the woman and the man talk"

    async def unload(self, model=None):
        return None

    monkeypatch.setattr(ollama_service.OllamaService, "chat", chat)
    monkeypatch.setattr(ollama_service.OllamaService, "unload", unload)
    roles = [{"for": "a", "label": "Ann"}, {"for": "plant", "label": "potted plant"}]
    r = client.post("/api/director/video", data={"recording_id": rid, "prompt": "two friends", "control": "pose", "strength": "0.8",
                                                 "roles": json.dumps(roles), "auto_refs": "false"},
                    files=[("refs", ("r.jpg", _jpeg(), "image/jpeg")), ("refs", ("p.jpg", _jpeg("#228822"), "image/jpeg"))])
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["url"].endswith(".mp4") and body["control"] == "pose"
    lv = next(n for n in sent["wf"].values() if n["class_type"] == "VHS_LoadVideo")
    assert lv["inputs"]["video"].endswith("_pose.mp4")
    assert "Exactly 2 people" in body["prompt"] and "<Picture 1> is Ann's character sheet: a tall woman in a white dress" in body["prompt"]
    assert "the woman and the man talk" in body["prompt"] and "two friends" not in body["prompt"]
    assert "<Picture 2> shows the potted plant" in body["prompt"]
    r2v = next(n for n in sent["wf"].values() if n["class_type"] == "MiniMaxH3ReferenceToVideo")["inputs"]
    assert "ref_images.ref_image_1" in r2v
    assert any(n["class_type"] == "LoraLoaderModelOnly" for n in sent["wf"].values())  # always the turbo LoRA
    assert next(n for n in sent["wf"].values() if n["class_type"] == "BasicScheduler")["inputs"]["steps"] == 8  # "better" default


def test_video_makes_missing_pictures_automatically(monkeypatch):
    """No pictures from the user: a photo character sheet per actor and a photo of the place are made first."""
    rid = _record()
    client.post(f"/api/director/recordings/{rid}/finish")
    queued = []
    sent = {}

    async def status(self):
        return {"online": True}

    async def combo(self, node, field):
        return {"CheckpointLoaderSimple": ["v1-5.safetensors", "sd_xl_base.safetensors", "juggernautXL_v9.safetensors",
                                           "epicrealism_sd15.safetensors"],
                "ControlNetLoader": ["control_v11f1p_sd15_depth.pth"]}.get(node, ["minimax_h3_fun_controlnet.safetensors"])

    async def has_node(self, name):
        return True

    async def h3_models(svc):
        return {"available": True, "unet": "u", "clip": "c", "video_vae": "v", "audio_vae": None, "turbo_lora": "turbo.safetensors"}

    async def upload(self, path):
        return f"{path.parent.name}/{path.name}"

    async def queue(self, wf, extra=None):
        queued.append(wf)
        return str(len(queued))

    async def wait_for(self, pid, **kw):
        return {"pid": pid}

    async def download(self, hist, d):
        wf = queued[int(hist["pid"]) - 1]
        video = any(n["class_type"] == "VHS_VideoCombine" for n in wf.values())
        p = d / (f"out{hist['pid']}.mp4" if video else f"img{hist['pid']}.png")
        p.write_bytes(b"fake" if video else b"\x89PNG fake")
        return [p]

    from app.api.routes import comfyui as comfy_route
    monkeypatch.setattr(comfy_route, "_h3_models", h3_models)
    _fake_join(monkeypatch, sent)
    for name, fn in (("status", status), ("combo", combo), ("has_node", has_node), ("upload_image", upload),
                     ("queue_prompt", queue), ("wait_for", wait_for), ("download_outputs", download)):
        monkeypatch.setattr(comfyui_service.ComfyUIService, name, fn)
    async def chat(self, msgs, model=None, fmt=None, on_progress=None, step="", num_predict=None):
        return "the two people meet"

    async def unload(self, model=None):
        return None

    monkeypatch.setattr(ollama_service.OllamaService, "chat", chat)
    monkeypatch.setattr(ollama_service.OllamaService, "unload", unload)
    r = client.post("/api/director/video", data={"recording_id": rid, "prompt": "two friends meet", "control": "depth"})
    assert r.status_code == 200, r.text
    body = r.json()
    n_actors = len(SCRIPT["actors"])
    assert len(queued) == n_actors + 2  # sheets, the place, then the video
    sheet = queued[0]
    assert next(n for n in sheet.values() if n["class_type"] == "CheckpointLoaderSimple")["inputs"]["ckpt_name"] == "juggernautXL_v9.safetensors"
    assert "character reference sheet" in next(n for n in sheet.values() if n["class_type"] == "CLIPTextEncode")["inputs"]["text"]
    place = queued[n_actors]
    assert next(n for n in place.values() if n["class_type"] == "CheckpointLoaderSimple")["inputs"]["ckpt_name"] == "epicrealism_sd15.safetensors"
    assert any(n["class_type"] == "ControlNetApplyAdvanced" for n in place.values())
    loads = [n["inputs"]["image"] for n in place.values() if n["class_type"] == "LoadImage"]
    assert sorted(loads) == ["set/00001.jpg", "setdepth/00001.jpg"]  # the empty set, not the first frame with people
    assert "nobody in the frame" in next(n for n in place.values() if n["class_type"] == "CLIPTextEncode")["inputs"]["text"]
    r2v = next(n for n in queued[-1].values() if n["class_type"] == "MiniMaxH3ReferenceToVideo")["inputs"]
    assert f"ref_images.ref_image_{n_actors}" in r2v
    assert "<Picture 1> is" in body["prompt"] and f"<Picture {n_actors + 1}> shows the empty place" in body["prompt"]
    assert "the two people meet" in body["prompt"] and "two friends meet" not in body["prompt"]  # looks taken out
    assert len(body["auto_pictures"]) == n_actors + 1 and body["auto_pictures"][-1]["for"] == "setting"
    # turned off: nothing extra is made
    queued.clear()
    r = client.post("/api/director/video", data={"recording_id": rid, "control": "depth", "auto_refs": "false"})
    assert r.status_code == 200 and len(queued) == 1 and r.json()["auto_pictures"] == []


def test_grey_guide_prompt_names_the_colours():
    from app.api.routes.director import guide_prompt

    t = guide_prompt("A sunny street.", {"actors": [{"id": "a", "name": "Ann", "description": "woman in red"},
                                                    {"id": "b", "description": "tall man"}]}, "grey")
    assert "blue figure in the guide video is Ann. woman in red" in t and "red figure in the guide video is b" in t
    assert "not its flat grey" in t and t.strip().endswith("plain coloured surfaces.")


def test_props_start_states_and_camera_sides():
    from app.services.director_prompt import _view, where_seen

    s = Script.model_validate({
        "actors": [{"id": "a", "enters_from": "LEFT", "start_pose": "seated"}, {"id": "b", "enters_from": "", "start_pose": None}],
        "props": [{"id": "bag", "label": "bag", "size": [0.3, 5], "held_by": "a", "on": "nowhere"},
                  {"id": "table", "label": "dup"}],
        "actions": [{"actor": "a", "type": "put_down", "target": "bag"}],
    }).validated({"table"})
    assert s.actors[0].enters_from == "left" and s.actors[0].start_pose == "sitting"
    assert s.actors[1].enters_from is None and s.actors[1].start_pose == "standing"
    assert [p.id for p in s.props] == ["bag"] and s.props[0].on is None and s.props[0].size == [0.3, 1.2, 0.15]
    assert s.actions[0].target == "bag"
    view = _view({"position": [0, 1.6, 5], "target": [0, 1, 0]})
    assert where_seen(-2, 0, view).startswith("left") and where_seen(2, 0, view).startswith("right")
    assert where_seen(0, 0, view).startswith("centre")


def test_missing_actions_are_found_and_asked_for(monkeypatch):
    from app.models.director import missing_actions

    d = "A woman walks in from the left and puts her bag on the table. A man sitting nearby stands up, waves, and they hug, then both go sit on the sofa."
    first = {"actors": [{"id": "a"}, {"id": "b", "start_pose": "sitting"}],
             "actions": [{"actor": "a", "type": "walk_to", "target": "table"}, {"actor": "a", "type": "put_down", "target": "table"},
                         {"actor": "b", "type": "stand_up"}, {"actor": "b", "type": "wave"}, {"actor": "a", "type": "sit"}]}
    assert missing_actions(d, Script.model_validate(first)) == ["hug"]
    second = json.loads(json.dumps(first))
    second["actions"].insert(4, {"actor": "a", "type": "hug", "target": "b"})
    replies = [json.dumps(first), json.dumps(second)]
    seen = []

    async def chat(self, msgs, model=None, fmt=None, on_progress=None, step=""):
        seen.append(msgs[-1]["content"])
        return replies.pop(0)

    monkeypatch.setattr(ollama_service.OllamaService, "chat", chat)
    r = client.post("/api/director/plan", json={"instructions": d, "objects": [{"id": "table", "position": [0, 0, 0], "size": [1, 0.4, 0.6]}]})
    assert r.status_code == 200, r.text
    assert "hug" in seen[1] and any(a["type"] == "hug" for a in r.json()["script"]["actions"])


def test_wait_for_notices_a_dropped_job_and_allows_long_jobs(monkeypatch):
    import asyncio as aio

    import httpx

    calls = {"history": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/history/"):
            calls["history"] += 1
            return httpx.Response(200, json={})
        if request.url.path == "/queue":
            return httpx.Response(200, json={"queue_running": [], "queue_pending": []})
        return httpx.Response(404)

    svc = comfyui_service.ComfyUIService()
    svc._transport = httpx.MockTransport(handler)
    monkeypatch.setattr(aio, "sleep", _no_sleep)
    clock = {"t": 0.0}

    class Loop:
        def time(self):
            clock["t"] += 5
            return clock["t"]

    monkeypatch.setattr(aio, "get_running_loop", lambda: Loop())
    try:
        aio.run(svc.wait_for("pid", timeout_s=3600))
        raise AssertionError("should have failed")
    except comfyui_service.ComfyUIError as e:
        assert "dropped the job" in str(e)


async def _no_sleep(*a, **k):
    return None


def _h3_fakes(monkeypatch, fails: int, sent: dict):
    """ComfyUI stand-in whose first `fails` video runs run out of GPU memory."""
    async def status(self):
        return {"online": True}

    async def combo(self, node, field):
        return ["minimax_h3_fun_controlnet.safetensors"]

    async def has_node(self, name):
        return True

    async def h3_models(svc):
        return {"available": True, "unet": "u", "clip": "c", "video_vae": "v", "audio_vae": None, "turbo_lora": "t"}

    async def upload(self, path):
        return path.name

    async def queue(self, wf):
        sent.setdefault("wfs", []).append(wf)
        return str(len(sent["wfs"]))

    async def wait_for(self, pid, **kw):
        if int(pid) <= fails:
            raise comfyui_service.ComfyUIError("torch.OutOfMemoryError: CUDA out of memory")
        return {"pid": pid}

    async def interrupt(self):
        return None

    async def download(self, hist, d):
        p = d / f"out{hist['pid']}.mp4"
        p.write_bytes(b"fake")
        return [p]

    async def unload(self, model=None):
        return None

    from app.api.routes import comfyui as comfy_route
    monkeypatch.setattr(comfy_route, "_h3_models", h3_models)
    _fake_join(monkeypatch, sent)
    for name, fn in (("status", status), ("combo", combo), ("has_node", has_node), ("upload_image", upload),
                     ("queue_prompt", queue), ("wait_for", wait_for), ("download_outputs", download), ("interrupt", interrupt)):
        monkeypatch.setattr(comfyui_service.ComfyUIService, name, fn)
    monkeypatch.setattr(ollama_service.OllamaService, "unload", unload)


def test_out_of_memory_keeps_the_blockout_as_video_1(monkeypatch):
    rid = _record()
    client.post(f"/api/director/recordings/{rid}/finish")
    sent: dict = {}
    _h3_fakes(monkeypatch, 2, sent)
    r = client.post("/api/director/video", data={"recording_id": rid, "auto_refs": "false", "blockout_ref": "false"})
    assert r.status_code == 200, r.text
    assert len(sent["wfs"]) == 3
    for wf in sent["wfs"]:  # every try, even the lightest, has the blockout as <Video 1>
        r2v = next(n for n in wf.values() if n["class_type"] == "MiniMaxH3ReferenceToVideo")["inputs"]
        assert "ref_videos.ref_video_0" in r2v and "<Video 1> is the grey blockout" in r2v["prompt"]
    last = sent["wfs"][-1]
    assert last["24"]["inputs"]["custom_width"] == 64 and "22" not in last  # half size, no ControlNet
    assert "half size" in r.json()["lighter"][0]


def test_out_of_memory_everywhere_stops_and_says_so(monkeypatch):
    rid = _record()
    client.post(f"/api/director/recordings/{rid}/finish")
    sent: dict = {}
    _h3_fakes(monkeypatch, 99, sent)
    r = client.post("/api/director/video", data={"recording_id": rid, "auto_refs": "false"})
    assert r.status_code == 502 and "could not be made with the blockout" in r.text
