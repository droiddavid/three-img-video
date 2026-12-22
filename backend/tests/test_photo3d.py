import asyncio
import io
import threading
import time

from fastapi.testclient import TestClient
from PIL import Image

from app.core import jobs
from app.main import app
from app.services import comfyui_service, ollama_service, photo3d_service


def _png() -> bytes:
    b = io.BytesIO()
    Image.new("RGB", (64, 48), "#886644").save(b, "PNG")
    return b.getvalue()


FAKE = {
    "camera": {"position": [0, 1.5, 0], "target": [0, 1.2, -3], "fov": 55.0}, "fov_x": 70.0, "camera_height": 1.5,
    "found": [{"id": "chair", "label": "chair", "score": 0.8}], "structure": ["floor", "wall_1"],
    "objects": [
        {"id": "chair", "label": "chair", "group": "objects", "kind": "mesh", "position": [0.5, 0, -3],
         "rotation": [0, 0, 0], "size": [0.5, 0.9, 0.5], "color": "#aa5533", "mesh_url": "mesh/chair.bin",
         "texture_url": "mesh/chair.jpg", "mesh_info": {"vertices": 4, "indices": 6, "uv": True, "color": False},
         "pixels": 900},
        {"id": "floor_fill", "label": "floor (solid)", "group": "room", "kind": "mesh", "position": [0, 0, -3],
         "rotation": [0, 0, 0], "size": [6, 0.01, 6], "color": "#998877", "mesh_url": "mesh/floor_fill.bin",
         "texture_url": None, "mesh_info": {"vertices": 4, "indices": 6, "uv": False, "color": True}, "pixels": 0},
    ],
}


def _patch(monkeypatch, worker):
    async def names(self, image_b64, prompt="", model=None, on_progress=None):
        return ["chair"]

    async def nothing(*a, **k):
        return None

    monkeypatch.setattr(ollama_service.OllamaService, "list_objects", names)
    monkeypatch.setattr(ollama_service.OllamaService, "unload", nothing)
    monkeypatch.setattr(comfyui_service.ComfyUIService, "free_memory", nothing)
    monkeypatch.setattr(photo3d_service, "run_worker", worker)


def test_photo_to_3d_builds_a_mesh_scene(monkeypatch):
    seen = {}

    async def worker(args, job, on_event):
        seen["args"] = args
        on_event({"step": "measuring the photo (MoGe-2)", "pct": 50})
        return FAKE

    _patch(monkeypatch, worker)
    r = TestClient(app).post("/api/photo3d", data={"prompt": "a chair"}, files={"image": ("p.png", _png(), "image/png")})
    assert r.status_code == 200, r.text
    rec = r.json()
    assert rec["source"] == "photo3d"
    assert '"chair"' in seen["args"][seen["args"].index("--labels") + 1]
    objs = {o["id"]: o for o in rec["scene"]["objects"]}
    assert objs["chair"]["kind"] == "mesh"
    assert objs["chair"]["mesh_url"].startswith("/media/photo3d/") and objs["chair"]["mesh_url"].endswith("/mesh/chair.bin")
    assert objs["floor_fill"]["texture_url"] is None
    assert rec["scene"]["camera"]["fov"] == 55.0
    assert "pixels" not in objs["chair"]


def test_stopping_a_job_answers_409(monkeypatch):
    async def worker(args, job, on_event):
        await asyncio.sleep(30)

    _patch(monkeypatch, worker)
    client = TestClient(app)
    result = {}

    def call():
        result["r"] = client.post("/api/photo3d", data={"job_id": "stopme1"}, files={"image": ("p.png", _png(), "image/png")})

    t = threading.Thread(target=call)
    t.start()
    for _ in range(100):
        if jobs.cancel("stopme1"):
            break
        time.sleep(0.05)
    t.join(10)
    assert result["r"].status_code == 409
    assert client.post("/api/jobs/stopme1/cancel").json() == {"stopped": False}


def test_mesh_kind_is_not_offered_to_the_language_model():
    from app.models.scene import ollama_json_schema

    kinds = ollama_json_schema()["properties"]["objects"]["items"]["properties"]["kind"]["enum"]
    assert "mesh" not in kinds and "chair" in kinds


def test_inpaint_room_composites(tmp_path):
    """ComfyUI's painting replaces only the masked part; the rest of room.jpg stays as it was (the photo)."""
    import asyncio

    from PIL import Image

    from app.services import photo3d_service as p3d

    work = tmp_path
    (work / "work").mkdir()
    (work / "mesh").mkdir()
    Image.new("RGB", (128, 96), (200, 0, 0)).save(work / "work" / "room_in.png")
    mask = Image.new("L", (128, 96), 0)
    mask.paste(255, (40, 20, 80, 60))
    mask.save(work / "work" / "inpaint_mask.png")
    Image.new("RGB", (256, 192), (200, 0, 0)).save(work / "mesh" / "room.jpg")
    seen = {}

    class FakeComfy:
        async def combo(self, node, field):
            return ["sdpose_wholebody.safetensors", "v1-5-pruned.safetensors", "juggernautXL_v9.safetensors"]

        async def upload_image(self, path):
            im = Image.open(path)
            seen["alpha"] = im.getchannel("A").getpixel((im.size[0] // 2, im.size[1] // 2))
            return "x.png"

        async def queue_prompt(self, wf):
            seen["ckpt"] = wf["1"]["inputs"]["ckpt_name"]
            return "pid"

        async def wait_for(self, pid):
            return {}

        async def download_outputs(self, hist, dest):
            out = dest / "out.png"
            Image.new("RGB", (128, 96), (0, 0, 200)).save(out)
            return [out]

    ck = asyncio.run(p3d.inpaint_room(FakeComfy(), work, "a living room"))
    assert ck == seen["ckpt"] == "juggernautXL_v9.safetensors"
    assert seen["alpha"] == 0  # transparent = paint here
    room = Image.open(work / "mesh" / "room.jpg")
    assert room.size == (256, 192)
    assert room.getpixel((120, 80))[2] > 150 and room.getpixel((10, 10))[0] > 150


def test_full3d_choice_and_bad_fits():
    from app.services import photo3d_service as p3d

    sofa = {"group": "objects", "label": "sofa", "position": [0, 0, -3], "size": [2, 0.8, 0.9]}
    assert p3d.full3d_candidate(sofa)
    assert not p3d.full3d_candidate({**sofa, "label": "window"})
    assert not p3d.full3d_candidate({**sofa, "label": "pendant light"})
    assert not p3d.full3d_candidate({**sofa, "position": [0, 1.9, -3]})  # hangs from the ceiling
    assert not p3d.full3d_candidate({**sofa, "group": "room"})
    assert p3d.full3d_candidate({**sofa, "label": "cart"})
    assert p3d.bad_fit({"overlap": 0.3, "fit_error_m": 0.01}, sofa)
    assert p3d.bad_fit({"overlap": 0.0, "fit_error_m": 0.5}, sofa)
    assert not p3d.bad_fit({"overlap": 0.02, "fit_error_m": 0.03}, sofa)
