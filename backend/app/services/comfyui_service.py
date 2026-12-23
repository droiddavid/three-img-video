import asyncio
import uuid
from pathlib import Path
from typing import Any

import httpx

from app.core.config import settings
from app.services.model_family import model_family


class ComfyUIError(RuntimeError):
    pass


# ComfyUI Desktop listens on 8000 by default, the portable / git install on 8188. If COMFYUI_URL doesn't answer
# but one of these does, the app uses it (and the status panel says so) instead of silently doing nothing.
_FALLBACKS = ["http://127.0.0.1:8188", "http://127.0.0.1:8000", "http://localhost:8188", "http://localhost:8000"]
_detected: str | None = None


class ComfyUIService:
    """Runs API-format workflows on a ComfyUI server.

    Export a workflow from ComfyUI with "Save (API Format)". Any LoadImage node whose
    image is the text "{{input_image}}" gets the uploaded snapshot swapped in, and any
    string input that is exactly "{{prompt}}" gets the prompt.
    """

    def __init__(self, base_url: str | None = None, transport: httpx.AsyncBaseTransport | None = None):
        self.base_url = (base_url or _detected or settings.comfyui_url).rstrip("/")
        self._explicit = base_url is not None
        self._transport = transport  # injectable for tests

    def _client(self, timeout: float = 30.0) -> httpx.AsyncClient:
        return httpx.AsyncClient(base_url=self.base_url, timeout=timeout, transport=self._transport)

    async def status(self) -> dict:
        global _detected
        configured = settings.comfyui_url.rstrip("/")
        candidates = [self.base_url] if (self._explicit or self._transport) else list(dict.fromkeys([configured, *_FALLBACKS]))
        first_error = ""
        for url in candidates:
            try:
                async with httpx.AsyncClient(base_url=url, timeout=8, transport=self._transport) as c:
                    r = await c.get("/system_stats")
                    r.raise_for_status()
                    stats = r.json()
            except (httpx.HTTPError, ValueError) as e:
                first_error = first_error or f"{type(e).__name__}: {e}"
                continue
            if not (self._explicit or self._transport):
                _detected = None if url == configured else url
                self.base_url = url
            return {"online": True, "url": url, "configured_url": configured, **stats}
        return {"online": False, "url": self.base_url, "configured_url": configured, "error": first_error or "no answer"}

    async def options(self) -> dict:
        """Checkpoints and ControlNet models installed in ComfyUI."""
        async def names(c: httpx.AsyncClient, node: str, field: str) -> list[str]:
            r = await c.get(f"/object_info/{node}")
            if r.status_code != 200:
                return []
            spec = r.json().get(node, {}).get("input", {}).get("required", {}).get(field)
            if not spec:
                return []
            first = spec[0]
            # Older ComfyUI: [[names...]]; newer combo format: ["COMBO", {"options": [...]}]
            if isinstance(first, list):
                return first
            if len(spec) > 1 and isinstance(spec[1], dict):
                return spec[1].get("options", [])
            return []

        try:
            async with self._client(15) as c:
                ckpts = await names(c, "CheckpointLoaderSimple", "ckpt_name")
                cns = await names(c, "ControlNetLoader", "control_net_name")
                return {
                    "online": True,
                    "checkpoints": [{"name": n, "family": model_family(n)} for n in ckpts],
                    "controlnets": [{"name": n, "family": model_family(n)} for n in cns],
                }
        except httpx.HTTPError as e:
            return {"online": False, "error": str(e), "checkpoints": [], "controlnets": []}

    async def upload_image(self, path: Path) -> str:
        async with self._client() as c:
            r = await c.post("/upload/image", files={"image": (path.name, path.read_bytes(), "image/png")}, data={"overwrite": "true"})
            r.raise_for_status()
            return r.json()["name"]

    async def queue_prompt(self, workflow: dict[str, Any], extra_data: dict | None = None) -> str:
        body: dict = {"prompt": workflow, "client_id": str(uuid.uuid4())}
        if extra_data:
            body["extra_data"] = extra_data
        async with self._client() as c:
            r = await c.post("/prompt", json=body)
            if r.status_code != 200:
                raise ComfyUIError(summarise_rejection(r.text))
            return r.json()["prompt_id"]

    async def wait_for(self, prompt_id: str, poll_s: float = 1.5, timeout_s: float | None = None) -> dict:
        """Wait for a queued prompt. Long jobs (an H3 video on an 8 GB card can take an hour) are fine: the deadline
        only stops a job that runs past timeout_s. If ComfyUI drops the job (crash or restart) we say so at once."""
        loop = asyncio.get_running_loop()
        limit = timeout_s or settings.comfyui_timeout_s
        deadline = loop.time() + limit
        next_queue_check = loop.time() + 30
        async with self._client() as c:
            while loop.time() < deadline:
                r = await c.get(f"/history/{prompt_id}")
                r.raise_for_status()
                hist = r.json().get(prompt_id)
                if hist and hist.get("status", {}).get("completed"):
                    return hist
                if hist and hist.get("status", {}).get("status_str") == "error":
                    raise ComfyUIError(summarise_error(hist["status"]))
                if not hist and loop.time() >= next_queue_check:
                    next_queue_check = loop.time() + 30
                    if not await self._in_queue(c, prompt_id):
                        await asyncio.sleep(3)  # it may have just finished: look at the history once more
                        if not (await c.get(f"/history/{prompt_id}")).json().get(prompt_id):
                            raise ComfyUIError("ComfyUI dropped the job: it is neither queued, running nor finished. "
                                               "ComfyUI probably crashed or was restarted; see its log.")
                await asyncio.sleep(poll_s)
        raise ComfyUIError(f"ComfyUI was still working after {round(limit / 60)} minutes, so it was stopped. "
                           "Use fewer steps or a shorter clip, or raise COMFYUI_VIDEO_TIMEOUT_S in backend/.env.")

    @staticmethod
    async def _in_queue(c: httpx.AsyncClient, prompt_id: str) -> bool:
        try:
            q = (await c.get("/queue")).json()
        except (httpx.HTTPError, ValueError):
            return True  # can't tell: keep waiting
        return any(len(item) > 1 and item[1] == prompt_id
                   for item in (q.get("queue_running") or []) + (q.get("queue_pending") or []))

    async def download_outputs(self, history: dict, dest_dir: Path) -> list[Path]:
        saved: list[Path] = []
        async with self._client(120) as c:
            for node_out in history.get("outputs", {}).values():
                for kind in ("images", "gifs", "videos", "3d"):
                    for f in node_out.get(kind, []):
                        r = await c.get("/view", params={"filename": f["filename"], "subfolder": f.get("subfolder", ""), "type": f.get("type", "output")})
                        r.raise_for_status()
                        out = dest_dir / f"comfy_{uuid.uuid4().hex[:8]}_{f['filename']}"
                        out.write_bytes(r.content)
                        saved.append(out)
        return saved

    async def combo(self, node: str, field: str) -> list[str]:
        """Options of a dropdown input (e.g. model files), [] if the node or ComfyUI isn't there."""
        try:
            async with self._client(15) as c:
                r = await c.get(f"/object_info/{node}")
        except httpx.HTTPError:
            return []
        if r.status_code != 200:
            return []
        spec = r.json().get(node, {}).get("input", {})
        spec = spec.get("required", {}).get(field) or spec.get("optional", {}).get(field)
        if not spec:
            return []
        if isinstance(spec[0], list):
            return spec[0]
        if len(spec) > 1 and isinstance(spec[1], dict):
            return spec[1].get("options", [])
        return []

    async def node_info(self, class_type: str) -> dict | None:
        """The node's input spec from /object_info, or None if ComfyUI doesn't have it."""
        try:
            async with self._client(15) as c:
                r = await c.get(f"/object_info/{class_type}")
        except httpx.HTTPError:
            return None
        if r.status_code != 200:
            return None
        return r.json().get(class_type)

    async def depth_map(self, image: Path, dest_dir: Path) -> Path | None:
        """Monocular depth of an image (bright = near) using whatever depth preprocessor ComfyUI has, else None."""
        for node in ("DepthAnythingV2Preprocessor", "DepthAnythingPreprocessor", "Zoe-DepthMapPreprocessor",
                     "MiDaS-DepthMapPreprocessor"):
            info = await self.node_info(node)
            if not info:
                continue
            inputs: dict[str, Any] = {}
            for section in ("required", "optional"):
                for name, spec in (info.get("input", {}).get(section) or {}).items():
                    kind = spec[0] if spec else None
                    opts = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
                    if kind == "IMAGE":
                        inputs[name] = ["1", 0]
                    elif isinstance(kind, list) and kind:
                        small = [k for k in kind if "vits" in str(k) or "small" in str(k).lower()]
                        inputs[name] = (small or kind)[0]
                    elif kind == "COMBO" and opts.get("options"):
                        inputs[name] = opts["options"][0]
                    elif name == "resolution":
                        inputs[name] = 512
                    elif "default" in opts:
                        inputs[name] = opts["default"]
            name = await self.upload_image(image)
            wf = {
                "1": {"class_type": "LoadImage", "inputs": {"image": name}},
                "2": {"class_type": node, "inputs": inputs},
                "3": {"class_type": "SaveImage", "inputs": {"images": ["2", 0], "filename_prefix": "three_img_video/depth"}},
            }
            out = await self.run_workflow(wf, dest_dir)
            return out[0] if out else None
        return None

    async def free_memory(self) -> None:
        """Ask ComfyUI to unload its models so another GPU job has room. Errors are ignored."""
        try:
            async with self._client(30) as c:
                await c.post("/free", json={"unload_models": True, "free_memory": True})
        except httpx.HTTPError:
            pass

    async def interrupt(self) -> None:
        try:
            async with self._client(15) as c:
                await c.post("/interrupt")
        except httpx.HTTPError:
            pass

    async def has_node(self, class_type: str) -> bool:
        try:
            async with self._client(15) as c:
                r = await c.get(f"/object_info/{class_type}")
                return r.status_code == 200 and class_type in r.json()
        except httpx.HTTPError:
            return False

    async def run_workflow(
        self, workflow: dict[str, Any], dest_dir: Path, input_image: Path | None = None, prompt: str = "",
        extra_data: dict | None = None,
    ) -> list[Path]:
        try:
            if input_image is not None:
                name = await self.upload_image(input_image)
                workflow = _substitute(workflow, "{{input_image}}", name)
            if prompt:
                workflow = _substitute(workflow, "{{prompt}}", prompt)
            pid = await self.queue_prompt(workflow, extra_data)
            hist = await self.wait_for(pid)
        except httpx.HTTPError as e:
            raise ComfyUIError(f"Cannot reach ComfyUI at {self.base_url}: {e}") from e
        return await self.download_outputs(hist, dest_dir)


def _substitute(obj: Any, token: str, value: str) -> Any:
    if isinstance(obj, dict):
        return {k: _substitute(v, token, value) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_substitute(v, token, value) for v in obj]
    if obj == token:
        return value
    return obj


def summarise_error(status: dict) -> str:
    """Turn ComfyUI's execution_error payload (with tensors and tracebacks) into one readable line."""
    for kind, data in status.get("messages", []):
        if kind == "execution_error":
            msg = str(data.get("exception_message", "")).strip().split("\n")[0]
            return f"ComfyUI failed in {data.get('node_type', 'a node')} (node {data.get('node_id', '?')}): {msg}"
        if kind == "execution_interrupted":
            return "ComfyUI run was interrupted"
    return "ComfyUI reported an error"


def summarise_rejection(text: str) -> str:
    """ComfyUI /prompt validation errors -> short text."""
    import json

    try:
        data = json.loads(text)
    except ValueError:
        return f"ComfyUI rejected the workflow: {text[:300]}"
    parts = [data.get("error", {}).get("message", "Workflow rejected")]
    for node_id, node in (data.get("node_errors") or {}).items():
        for err in node.get("errors", [])[:2]:
            parts.append(f"{node.get('class_type', node_id)}: {err.get('message')} {err.get('details', '')}".strip())
    return "ComfyUI rejected the workflow: " + "; ".join(parts)[:600]
