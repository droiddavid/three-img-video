import asyncio
import json
import logging
import time
from collections.abc import Callable

import httpx
from pydantic import ValidationError

from app.core.config import settings
from app.models.scene import SceneLight, SceneSpec, ollama_json_schema
from app.services.scene_prompt import SYSTEM_PROMPT, build_user_message

log = logging.getLogger(__name__)


class OllamaError(RuntimeError):
    pass


class OllamaService:
    """Talks to a local Ollama server."""

    def __init__(self, base_url: str | None = None, model: str | None = None, transport: httpx.AsyncBaseTransport | None = None):
        self.base_url = (base_url or settings.ollama_url).rstrip("/")
        self.model = model or settings.ollama_model
        self._transport = transport  # injectable for tests

    def _client(self, read_timeout: float | None = None) -> httpx.AsyncClient:
        timeout = httpx.Timeout(read_timeout or 30.0, connect=10.0)
        return httpx.AsyncClient(base_url=self.base_url, timeout=timeout, transport=self._transport)

    def _explain(self, e: Exception) -> OllamaError:
        """Turn httpx errors into messages that say what actually happened."""
        if isinstance(e, httpx.ConnectError):
            return OllamaError(f"Cannot reach Ollama at {self.base_url}. Is it running? ({e})")
        if isinstance(e, httpx.ReadTimeout):
            return OllamaError(
                f"Ollama at {self.base_url} went silent for {settings.ollama_idle_timeout_s:.0f} s without sending any output. "
                "The model may be too big for your GPU and running mostly on the CPU, or still loading. "
                "Try a smaller model, or raise OLLAMA_IDLE_TIMEOUT_S in backend\\.env."
            )
        if isinstance(e, httpx.TimeoutException):
            return OllamaError(f"Timed out talking to Ollama at {self.base_url} ({type(e).__name__}).")
        return OllamaError(f"Error talking to Ollama at {self.base_url}: {type(e).__name__}: {e}")

    async def list_models(self) -> list[str]:
        try:
            async with self._client() as c:
                r = await c.get("/api/tags")
                r.raise_for_status()
        except httpx.HTTPError as e:
            raise self._explain(e) from e
        return sorted(m["name"] for m in r.json().get("models", []))

    async def chat(
        self,
        messages: list[dict],
        model: str | None = None,
        fmt: dict | str | None = None,
        on_progress: Callable[[dict], None] | None = None,
    ) -> str:
        """Streams the reply, so a slow model can take as long as it needs as long as it keeps producing tokens."""
        body: dict = {
            "model": model or self.model,
            "messages": messages,
            "stream": True,
            "options": {"temperature": 0.3, "num_ctx": settings.ollama_num_ctx},
        }
        if fmt is not None:
            body["format"] = fmt
        parts: list[str] = []
        stats = {"phase": "loading", "tokens": 0, "thinking_tokens": 0, "started": time.time()}

        async def run() -> None:
            async with self._client(settings.ollama_idle_timeout_s) as c:
                async with c.stream("POST", "/api/chat", json=body) as r:
                    if r.status_code != 200:
                        text = (await r.aread()).decode(errors="replace")
                        raise OllamaError(f"Ollama returned {r.status_code}: {text[:500]}")
                    async for line in r.aiter_lines():
                        if not line.strip():
                            continue
                        chunk = json.loads(line)
                        if chunk.get("error"):
                            raise OllamaError(f"Ollama error: {chunk['error']}")
                        msg = chunk.get("message") or {}
                        if msg.get("thinking"):
                            stats["thinking_tokens"] += 1
                            stats["phase"] = "thinking"
                        if msg.get("content"):
                            parts.append(msg["content"])
                            stats["tokens"] += 1
                            stats["phase"] = "writing"
                        if on_progress:
                            on_progress(stats)
                        if chunk.get("done"):
                            break

        try:
            await asyncio.wait_for(run(), timeout=settings.ollama_max_minutes * 60)
        except asyncio.TimeoutError as e:
            raise OllamaError(
                f"Ollama was still generating after {settings.ollama_max_minutes:.0f} minutes, so I stopped. "
                "Try a smaller model or raise OLLAMA_MAX_MINUTES in backend\\.env."
            ) from e
        except httpx.HTTPError as e:
            raise self._explain(e) from e
        return "".join(parts)

    async def generate(self, prompt: str, model: str | None = None) -> dict:
        text = await self.chat([{"role": "user", "content": prompt}], model=model)
        return {"model": model or self.model, "response": text}

    async def design_scene(
        self,
        prompt: str,
        instructions: str = "",
        images_b64: list[str] | None = None,
        current_scene: dict | None = None,
        model: str | None = None,
        on_progress: Callable[[dict], None] | None = None,
    ) -> SceneSpec:
        """Ask the model for a scene. Retries once, feeding back the parse error."""
        images_b64 = images_b64 or []
        user: dict = {"role": "user", "content": build_user_message(prompt, instructions, len(images_b64), current_scene)}
        if images_b64:
            user["images"] = images_b64
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, user]

        last_err = ""
        for attempt in range(2):
            raw = await self.chat(messages, model=model, fmt=ollama_json_schema(), on_progress=on_progress)
            try:
                spec = SceneSpec.model_validate(_extract_json(raw))
                if not spec.objects:
                    raise ValueError("the scene has no objects")
                return _finalise(spec)
            except (ValueError, ValidationError) as e:
                last_err = str(e)
                log.warning("Scene parse failed (attempt %d): %s", attempt + 1, last_err)
                messages += [
                    {"role": "assistant", "content": raw[:4000]},
                    {"role": "user", "content": f"That was not valid ({last_err[:300]}). Reply again with the full scene as valid JSON only."},
                ]
        raise OllamaError(f"The model did not return a usable scene: {last_err}")


def _extract_json(raw: str) -> dict:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw[raw.find("{"):]
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end < 0:
        raise ValueError("no JSON object in the reply")
    return json.loads(raw[start : end + 1])


def _finalise(spec: SceneSpec) -> SceneSpec:
    seen: set[str] = set()
    for i, o in enumerate(spec.objects):
        oid = o.id or f"{o.kind}_{i}"
        while oid in seen:
            oid = f"{oid}_{i}"
        seen.add(oid)
        o.id = oid
        o.label = o.label or o.kind
    if not any(l.type in ("ambient", "hemisphere") for l in spec.lights):
        spec.lights.insert(0, SceneLight(type="ambient", intensity=0.4))
    if not any(l.type == "directional" for l in spec.lights):
        spec.lights.append(SceneLight(type="directional", intensity=1.2, position=[4, 8, 6]))
    return spec
