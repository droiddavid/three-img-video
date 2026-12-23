import asyncio
import json
import logging
import time
from collections.abc import Callable

import httpx
from pydantic import ValidationError

from app.core.config import settings
from app.models.scene import SceneLight, SceneObject, SceneSpec, ollama_json_schema
from app.services.scene_prompt import CRITIC_PROMPT, DESCRIBE_PROMPT, EDITOR_RULES, SYSTEM_PROMPT, build_user_message
from app.services.street_layout import tidy_streets

CRITIC_SCHEMA = {
    "type": "object",
    "properties": {
        "score": {"type": "number"},
        "matches": {"type": "array", "items": {"type": "string"}},
        "differences": {"type": "array", "items": {"type": "string"}},
        "actions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["score", "differences", "actions"],
}

log = logging.getLogger(__name__)


class OllamaError(RuntimeError):
    pass


class _RetryWithoutThink(Exception):
    pass


class OllamaService:
    """Talks to a local Ollama server."""

    def __init__(self, base_url: str | None = None, model: str | None = None, transport: httpx.AsyncBaseTransport | None = None):
        self.base_url = (base_url or settings.ollama_url).rstrip("/")
        self.model = model or settings.ollama_model
        self._transport = transport  # injectable for tests
        self.last_image_description = ""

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
        step: str = "",
        num_predict: int | None = None,
    ) -> str:
        """Streams the reply, so a slow model can take as long as it needs as long as it keeps producing tokens."""
        name = model or self.model
        body: dict = {
            "model": name,
            "messages": messages,
            "stream": True,
            "think": settings.ollama_think,
            "options": {
                "temperature": 0.3,
                "num_ctx": settings.ollama_num_ctx,
                "num_predict": num_predict or settings.ollama_num_predict,
            },
        }
        if fmt is not None:
            body["format"] = fmt
        parts: list[str] = []
        stats: dict = {"phase": "loading", "step": step, "tokens": 0, "thinking_tokens": 0, "started": time.time()}

        async def run() -> None:
            async with self._client(settings.ollama_idle_timeout_s) as c:
                r_ctx = c.stream("POST", "/api/chat", json=body)
                async with r_ctx as r:
                    if r.status_code != 200:
                        text = (await r.aread()).decode(errors="replace")
                        if "think" in text.lower() and "think" in body:
                            # Model has no thinking mode; Ollama rejects the flag. Retry without it.
                            body.pop("think", None)
                            raise _RetryWithoutThink()
                        raise OllamaError(f"Ollama returned {r.status_code}: {text[:500]}")
                    first_token_at: float | None = None
                    blank_run = 0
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
                        content = msg.get("content") or ""
                        if content:
                            parts.append(content)
                            stats["tokens"] += 1
                            stats["phase"] = "writing"
                            # A known failure with JSON-constrained output: the model emits whitespace forever.
                            blank_run = blank_run + 1 if not content.strip() else 0
                            if blank_run > 200:
                                raise OllamaError(
                                    f"{name} got stuck writing blank space instead of the scene. "
                                    "Try again, or pick another model."
                                )
                        n = stats["tokens"] + stats["thinking_tokens"]
                        if n and first_token_at is None:
                            first_token_at = time.time()
                            stats["load_s"] = round(first_token_at - stats["started"], 1)
                            stats["gpu_pct"] = await self._gpu_share(c, name)
                        if first_token_at and n > 1:
                            stats["tok_per_s"] = round((n - 1) / max(time.time() - first_token_at, 1e-3), 1)
                        if on_progress:
                            on_progress(stats)
                        if chunk.get("done"):
                            if chunk.get("done_reason") == "length" and fmt is not None:
                                raise OllamaError(
                                    f"{name} hit the {body['options']['num_predict']}-token reply limit before finishing the scene. "
                                    "Ask for a simpler scene, or raise OLLAMA_NUM_PREDICT in backend\\.env."
                                )
                            break

        try:
            try:
                await asyncio.wait_for(run(), timeout=settings.ollama_max_minutes * 60)
            except _RetryWithoutThink:
                await asyncio.wait_for(run(), timeout=settings.ollama_max_minutes * 60)
        except asyncio.TimeoutError as e:
            speed = f" at {stats['tok_per_s']} tokens/s" if stats.get("tok_per_s") else ""
            gpu = f", only {stats['gpu_pct']}% of it on the GPU" if stats.get("gpu_pct") is not None and stats["gpu_pct"] < 100 else ""
            raise OllamaError(
                f"{name} was still generating after {settings.ollama_max_minutes:.0f} minutes{speed}{gpu}, so I stopped. "
                "Pick a model that fits in your GPU memory, or raise OLLAMA_MAX_MINUTES in backend\\.env."
            ) from e
        except httpx.HTTPError as e:
            raise self._explain(e) from e
        return "".join(parts)

    async def _gpu_share(self, c: httpx.AsyncClient, name: str) -> int | None:
        """Percent of the loaded model that sits in VRAM (from /api/ps). Below 100 means part runs on the CPU, which is slow."""
        try:
            r = await c.get("/api/ps", timeout=5.0)
            for m in r.json().get("models", []):
                if m.get("name") == name or m.get("model") == name or m.get("name", "").split(":")[0] == name:
                    size, vram = m.get("size") or 0, m.get("size_vram") or 0
                    return round(100 * vram / size) if size else None
        except Exception:  # progress info only; never fail the request over it
            pass
        return None

    async def generate(self, prompt: str, model: str | None = None) -> dict:
        text = await self.chat([{"role": "user", "content": prompt}], model=model)
        return {"model": model or self.model, "response": text}

    async def image_prompt(self, prompt: str, instructions: str = "", model: str | None = None) -> str:
        """Turn the user's idea into a prompt for a text-to-image model (Stable Diffusion style)."""
        ask = (
            "Write ONE prompt for a text-to-image model (Stable Diffusion) that shows the idea below as a single, "
            "detailed image. Use comma-separated descriptive phrases, at most 70 words: the main subject and its parts, "
            "the setting, composition and camera viewpoint, lighting, materials and colours, and the style. "
            "Use the style the user asks for; if they name none, make it a realistic photograph. "
            "Output only the prompt, no quotes, no explanation.\n\n"
            f"IDEA: {prompt.strip()}"
        )
        if instructions.strip():
            ask += f"\nDETAILS: {instructions.strip()}"
        text = await self.chat([{"role": "user", "content": ask}], model=model, step="writing the image prompt", num_predict=300)
        return text.strip().strip('"').strip()

    async def critique(self, target_b64: str, render_b64: str, prompt: str = "", description: str = "",
                       depth_notes: str = "", model: str | None = None,
                       on_progress: Callable[[dict], None] | None = None) -> dict:
        """Compare a render of the scene with the target image: score 0-10, differences, and fixes to make."""
        return await _critique(self, target_b64, render_b64, prompt, description, depth_notes, model, on_progress)

    async def refine_scene(
        self, scene: dict, critique: dict, target_b64: str, prompt: str = "", instructions: str = "",
        description: str = "", model: str | None = None, on_progress: Callable[[dict], None] | None = None,
    ) -> SceneSpec:
        """Apply the critic's fixes to the scene and return the complete updated scene."""
        parts = [EDITOR_RULES, f"USER REQUEST: {prompt.strip()}"]
        if instructions.strip():
            parts.append(f"BUILD INSTRUCTIONS: {instructions.strip()}")
        if description.strip():
            parts.append("TARGET IMAGE DESCRIPTION:\n" + description.strip()[:2500])
        parts.append("CRITIC (score %s/10)\nDifferences:\n- %s\nActions:\n- %s" % (
            critique.get("score"), "\n- ".join(critique.get("differences", [])) or "(none)",
            "\n- ".join(critique.get("actions", [])) or "(none)"))
        parts.append("CURRENT SCENE JSON:\n" + json.dumps(scene, separators=(",", ":")))
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "\n\n".join(parts), "images": [target_b64]},
        ]
        last_err = ""
        for attempt in range(2):
            raw = await self.chat(messages, model=model, fmt=ollama_json_schema(), on_progress=on_progress,
                                  step="improving the scene" if attempt == 0 else "fixing the scene")
            try:
                spec = SceneSpec.model_validate(_extract_json(raw))
                if not spec.objects:
                    raise ValueError("the scene has no objects")
                return _finalise(spec)
            except (ValueError, ValidationError) as e:
                last_err = str(e)
                messages += [
                    {"role": "assistant", "content": raw[:4000]},
                    {"role": "user", "content": f"That was not valid ({last_err[:300]}). Reply again with the full scene as valid JSON only."},
                ]
        raise OllamaError(f"The model did not return a usable scene: {last_err}")

    async def list_objects(self, image_b64: str, prompt: str = "", model: str | None = None,
                           on_progress: Callable[[dict], None] | None = None) -> list[str]:
        """Names of the kinds of things in a photo, for the object detector (photo -> 3D)."""
        text = (
            "List the distinct kinds of physical things visible in this photo, so an object detector can find "
            "and cut out each one. Use short, common English nouns (1-2 words, singular), for example 'chair', "
            "'table', 'bookshelf', 'armchair', 'window', 'lamp', 'tree', 'car', 'person'. Most prominent first, "
            "at most 20. Leave out walls, floor, ceiling, sky and ground. Reply as JSON: {\"objects\": [...]}."
        )
        if prompt.strip():
            text += f"\n\nThe user describes the scene as: {prompt.strip()}"
        raw = await self.chat(
            [{"role": "user", "content": text, "images": [image_b64]}], model=model,
            fmt={"type": "object", "properties": {"objects": {"type": "array", "items": {"type": "string"}}},
                 "required": ["objects"]},
            on_progress=on_progress, step="naming the objects in your photo", num_predict=600,
        )
        names = _extract_json(raw).get("objects") or []
        out: list[str] = []
        for n in names:
            n = " ".join(str(n).lower().replace("_", " ").split())[:30]
            if n and n not in out:
                out.append(n)
        return out[:20]

    async def unload(self, model: str | None = None) -> None:
        """Free the model's GPU memory now (keep_alive 0), so the next GPU job has room. Errors are ignored."""
        try:
            async with self._client(30) as c:
                await c.post("/api/generate", json={"model": model or self.model, "keep_alive": 0})
        except httpx.HTTPError:
            pass

    async def describe_images(
        self,
        images_b64: list[str],
        prompt: str = "",
        model: str | None = None,
        on_progress: Callable[[dict], None] | None = None,
    ) -> str:
        """Pass 1: a detailed, structured text description of the reference image(s)."""
        content = DESCRIBE_PROMPT
        if prompt.strip():
            content += f"\n\nThe user's request, for context (describe the image, not the request): {prompt.strip()}"
        text = await self.chat(
            [{"role": "user", "content": content, "images": images_b64}],
            model=model, on_progress=on_progress, step="studying your image", num_predict=2048,
        )
        return text.strip()

    async def object_proxies(self, names: list[str], model: str | None = None) -> dict[str, dict]:
        """For each kind of thing found in a photo: its typical real-world size and the closest simple 3D shape.
        A photo only shows an object's near side; this is how far it really reaches (a bus seen from behind is
        still 12 m long), so actors bump into the whole thing and the camera can move around it."""
        if not names:
            return {}
        kinds = ["box", "cylinder", "sphere", "cone", "tree", "bush", "rock", "plant", "chair", "table", "sofa",
                 "bed", "shelf", "cabinet", "lamp", "house", "tower", "wall"]
        ask = (
            "For each kind of object below give its typical real-world size in metres as [width, height, depth] "
            "(depth = front to back; for vehicles depth is the length) and the closest simple 3D shape from this "
            f"list: {', '.join(kinds)}. Use box for vehicles, buildings and machines, cylinder for people, posts "
            "and poles. Reply as JSON: {\"objects\": [{\"name\": ..., \"size\": [w, h, d], \"shape\": ...}]}.\n\n"
            "OBJECTS: " + ", ".join(names)
        )
        raw = await self.chat(
            [{"role": "user", "content": ask}], model=model, step="looking up real sizes", num_predict=1200,
            fmt={"type": "object", "properties": {"objects": {"type": "array", "items": {
                "type": "object", "properties": {
                    "name": {"type": "string"}, "shape": {"type": "string", "enum": kinds},
                    "size": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}},
                "required": ["name", "size", "shape"]}}}, "required": ["objects"]},
        )
        out: dict[str, dict] = {}
        for o in _extract_json(raw).get("objects") or []:
            try:
                name = " ".join(str(o["name"]).lower().replace("_", " ").split())
                size = [float(x) for x in o["size"]][:3]
            except (KeyError, TypeError, ValueError):
                continue
            if name in names and len(size) == 3 and all(0.02 <= x <= 200 for x in size):
                out[name] = {"size": size, "shape": o.get("shape") if o.get("shape") in kinds else "box"}
        return out

    async def stage_additions(self, prompt: str, found: list[str], has_raised: bool, model: str | None = None) -> list[dict]:
        """Physical things the user's text says are in the scene that the photo measurement did not find: what,
        how big, how many and where in words, so they can be placed on the measured ground."""
        if not prompt.strip():
            return []
        kinds = ["box", "cylinder", "sphere", "cone", "tree", "bush", "rock", "plant", "chair", "table", "sofa",
                 "bed", "shelf", "cabinet", "lamp", "house", "tower", "wall"]
        ask = (
            "A 3D set was measured from a photo. It already has: " + (", ".join(found) or "nothing but the ground")
            + ". The user's description of the scene is below. List the PHYSICAL, STATIC things the description "
            "says are in the scene that are NOT in that list (props and set pieces only: no people or characters, "
            "who are animated separately; nothing that is only painted on the ground, such as lane markings). "
            "For each give its typical real size in metres [width, height, depth], how many, the closest shape "
            f"from: {', '.join(kinds)}, and where as seen from the camera: side left/right/middle/any, distance "
            "near/middle/far/any, surface " + ("raised (a sidewalk, curb, stage or platform)/ground/any" if has_raised
                                               else "ground/any")
            + ". At most 8 entries. If nothing is missing reply with an empty list.\n\nDESCRIPTION: " + prompt.strip()
        )
        item = {"type": "object", "properties": {
            "label": {"type": "string"}, "shape": {"type": "string", "enum": kinds},
            "size": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
            "count": {"type": "integer"}, "side": {"type": "string", "enum": ["left", "right", "middle", "any"]},
            "distance": {"type": "string", "enum": ["near", "middle", "far", "any"]},
            "surface": {"type": "string", "enum": ["raised", "ground", "any"]}},
            "required": ["label", "shape", "size", "count", "side", "distance", "surface"]}
        raw = await self.chat([{"role": "user", "content": ask}], model=model, step="reading your text for missing things",
                              num_predict=1500, fmt={"type": "object", "properties": {"add": {"type": "array", "items": item}},
                                                     "required": ["add"]})
        found_set = {f.lower() for f in found}
        return [a for a in (_extract_json(raw).get("add") or []) if isinstance(a, dict)
                and str(a.get("label", "")).lower() not in found_set][:8]

    async def describe_person(self, image_b64: str, model: str | None = None) -> str:
        """One sentence on how the person in a character sheet looks, so the video prompt agrees with the picture."""
        ask = (
            "This is a character sheet of one person (several views of the same person). In ONE sentence of at most 40 "
            "words, describe only how they look, for a casting note: apparent age, skin tone, hair (colour, length, "
            "style), facial hair, build, and every item of clothing, shoes and accessories with colours. "
            "No names, no guesses about personality, no background. Output only the sentence."
        )
        text = await self.chat([{"role": "user", "content": ask, "images": [image_b64]}], model=model,
                               step="looking at the character sheets", num_predict=200)
        return text.strip().strip('"').strip()

    async def scene_without_looks(self, scene: str, model: str | None = None) -> str:
        """The scene text with every description of what the people look like removed (their looks come from
        reference pictures), keeping who does what, the setting and the camera."""
        ask = (
            "Rewrite the film scene description below. Remove EVERY detail about what the people look like: age, "
            "skin, hair, face, body, clothes, shoes, accessories worn. Refer to each person only by a plain role "
            "such as 'the woman', 'the man', 'the first person'. Keep everything else unchanged: the setting, "
            "objects, actions, order of events and the camera. Output only the rewritten text.\n\n"
            f"SCENE: {scene.strip()}"
        )
        text = await self.chat([{"role": "user", "content": ask}], model=model,
                               step="matching the prompt to your pictures", num_predict=600)
        return text.strip().strip('"').strip()

    async def design_scene(
        self,
        prompt: str,
        instructions: str = "",
        images_b64: list[str] | None = None,
        current_scene: dict | None = None,
        model: str | None = None,
        on_progress: Callable[[dict], None] | None = None,
    ) -> SceneSpec:
        """Ask the model for a scene. With images, first has it describe them in detail (pass 1), then plans the
        scene from that description plus the prompt (pass 2). Retries the scene once, feeding back the parse error."""
        images_b64 = images_b64 or []
        description = ""
        if images_b64:
            description = await self.describe_images(images_b64, prompt, model=model, on_progress=on_progress)
        self.last_image_description = description
        user: dict = {
            "role": "user",
            "content": build_user_message(prompt, instructions, len(images_b64), current_scene, description),
        }
        if images_b64:
            user["images"] = images_b64
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, user]

        last_err = ""
        for attempt in range(2):
            raw = await self.chat(
                messages, model=model, fmt=ollama_json_schema(), on_progress=on_progress,
                step="planning the scene" if attempt == 0 else "fixing the scene",
            )
            try:
                spec = SceneSpec.model_validate(_extract_json(raw))
                if not spec.objects:
                    raise ValueError("the scene has no objects")
                return _tidy(_finalise(spec), f"{prompt} {instructions}")
            except (ValueError, ValidationError) as e:
                last_err = str(e)
                log.warning("Scene parse failed (attempt %d): %s", attempt + 1, last_err)
                messages += [
                    {"role": "assistant", "content": raw[:4000]},
                    {"role": "user", "content": f"That was not valid ({last_err[:300]}). Reply again with the full scene as valid JSON only."},
                ]
        raise OllamaError(f"The model did not return a usable scene: {last_err}")


async def _critique(
    svc: "OllamaService", target_b64: str, render_b64: str, prompt: str, description: str, depth_notes: str,
    model: str | None, on_progress: Callable[[dict], None] | None,
) -> dict:
    extra = ""
    if prompt.strip():
        extra += f"\n\nWhat the user asked for: {prompt.strip()}"
    if description.strip():
        extra += f"\n\nA description of the TARGET written earlier:\n{description.strip()[:2500]}"
    if depth_notes:
        extra += f"\n\nMEASURED DEPTH (from depth maps of both pictures; use it, it is more reliable than your eyes):\n{depth_notes}"
    raw = await svc.chat(
        [{"role": "user", "content": CRITIC_PROMPT + extra, "images": [target_b64, render_b64]}],
        model=model, fmt=CRITIC_SCHEMA, on_progress=on_progress, step="comparing with your image", num_predict=1500,
    )
    data = _extract_json(raw)
    try:
        score = max(0.0, min(10.0, float(data.get("score", 0))))
    except (TypeError, ValueError):
        score = 0.0
    as_list = lambda v: [str(x) for x in v][:12] if isinstance(v, list) else []  # noqa: E731
    return {"score": round(score, 1), "matches": as_list(data.get("matches")),
            "differences": as_list(data.get("differences")), "actions": as_list(data.get("actions"))}


def _extract_json(raw: str) -> dict:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw[raw.find("{"):]
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end < 0:
        raise ValueError("no JSON object in the reply")
    return json.loads(raw[start : end + 1])


def _tidy(spec: SceneSpec, text: str) -> SceneSpec:
    """Streets the model built: lanes as the user's words say, vehicles in lanes, no stray strips (any street)."""
    objects, _notes = tidy_streets([o.model_dump() for o in spec.objects], text)
    if not any(o.kind == "road" for o in spec.objects):
        return spec
    return spec.model_copy(update={"objects": [SceneObject.model_validate(o) for o in objects]})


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
