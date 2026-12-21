import asyncio
import json

import httpx

from app.services.comfyui_service import ComfyUIService
from app.services.comfyui_workflows import photoreal_prompt, photoreal_workflow


def test_workflow_img2img_only():
    wf = photoreal_workflow(checkpoint="sdxl.safetensors", image_name="a.png", prompt="p", seed=1)
    assert wf["1"]["inputs"]["ckpt_name"] == "sdxl.safetensors"
    assert wf["7"]["inputs"]["positive"] == ["4", 0]
    assert "12" not in wf
    _check_links(wf)


def test_workflow_with_controlnet_routes_conditioning():
    wf = photoreal_workflow(checkpoint="c", image_name="a.png", prompt="p", controlnet="depth.safetensors", control_image_name="d.png")
    assert wf["10"]["inputs"]["image"] == "d.png"
    assert wf["7"]["inputs"]["positive"] == ["13", 0]
    assert wf["7"]["inputs"]["negative"] == ["13", 1]
    _check_links(wf)


def _check_links(wf):
    for node in wf.values():
        for v in node["inputs"].values():
            if isinstance(v, list) and len(v) == 2 and isinstance(v[1], int):
                assert v[0] in wf, f"dangling link {v}"


def test_prompt_mentions_objects_once():
    p = photoreal_prompt("moody", "Lounge", ["Sofa", "Sofa", "Window"])
    assert p.count("Sofa") == 1 and "moody" in p and "Lounge" in p


def test_options_reads_both_combo_formats():
    def handler(req: httpx.Request):
        if req.url.path.endswith("CheckpointLoaderSimple"):
            body = {"CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [["a.safetensors", "b.safetensors"]]}}}}
        else:
            body = {"ControlNetLoader": {"input": {"required": {"control_net_name": ["COMBO", {"options": ["depth_xl.safetensors"]}]}}}}
        return httpx.Response(200, content=json.dumps(body))

    opts = asyncio.run(ComfyUIService("http://comfy.test", transport=httpx.MockTransport(handler)).options())
    assert [c["name"] for c in opts["checkpoints"]] == ["a.safetensors", "b.safetensors"]
    assert opts["controlnets"] == [{"name": "depth_xl.safetensors", "family": "sdxl"}]


def test_model_family_guesses():
    from app.services.model_family import model_family

    cases = {
        "realvisxlV50_v50LightningBakedvae.safetensors": "sdxl",
        "juggernautXL_v9.safetensors": "sdxl",
        "sd_xl_base_1.0.safetensors": "sdxl",
        "controlnet-depth-sdxl-1.0.safetensors": "sdxl",
        "xinsir/controlnet-union-sdxl-1.0_promax.safetensors": "sdxl",
        "control_v11f1p_sd15_depth.pth": "sd15",
        "v1-5-pruned-emaonly.safetensors": "sd15",
        "flux1-dev-fp8.safetensors": "flux",
        "mystery_model.safetensors": "unknown",
    }
    for name, fam in cases.items():
        assert model_family(name) == fam, name


def test_error_summary_is_short():
    from app.services.comfyui_service import summarise_error

    status = {"messages": [["execution_start", {}], ["execution_error", {
        "node_id": "7", "node_type": "KSampler", "traceback": ["x" * 5000],
        "exception_message": "mat1 and mat2 shapes cannot be multiplied (154x2048 and 768x320)\n\nTIPS: ..."}]]}
    msg = summarise_error(status)
    assert msg == "ComfyUI failed in KSampler (node 7): mat1 and mat2 shapes cannot be multiplied (154x2048 and 768x320)"


def test_photoreal_skips_mismatched_controlnet_and_retries_on_shape_error(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from app.api.routes import comfyui as route
    from app.core.config import settings
    from app.main import app
    from app.services.comfyui_service import ComfyUIError

    runs = []

    class FakeService:
        base_url = "http://comfy.test"

        async def upload_image(self, path):
            return path.name

        async def run_workflow(self, wf, dest, *a):
            runs.append("12" in wf)
            if "12" in wf:
                raise ComfyUIError("ComfyUI failed in KSampler (node 7): mat1 and mat2 shapes cannot be multiplied")
            out = settings.images_dir / "comfy_test.png"
            out.write_bytes(b"png")
            return [out]

    monkeypatch.setattr(route, "ComfyUIService", FakeService)
    (settings.images_dir / "snap.png").write_bytes(b"png")
    (settings.images_dir / "depth.png").write_bytes(b"png")
    client = TestClient(app)

    # Known mismatch by name: ControlNet is skipped up front.
    r = client.post("/api/comfyui/photoreal", json={"image_name": "snap.png", "depth_name": "depth.png",
        "checkpoint": "juggernautXL.safetensors", "controlnet": "control_v11f1p_sd15_depth.pth"})
    assert r.status_code == 200 and r.json()["used_controlnet"] is False and runs == [False]
    assert "SD15" in r.json()["notes"][0]

    # Unknown names: tries with ControlNet, hits the shape error, retries without.
    runs.clear()
    r = client.post("/api/comfyui/photoreal", json={"image_name": "snap.png", "depth_name": "depth.png",
        "checkpoint": "mymodel.safetensors", "controlnet": "mydepth.safetensors"})
    assert r.status_code == 200, r.text
    assert runs == [True, False] and r.json()["used_controlnet"] is False and r.json()["notes"]
