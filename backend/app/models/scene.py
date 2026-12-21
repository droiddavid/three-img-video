"""Scene specification the LLM produces and the three.js frontend renders.

Units are meters, Y is up, the floor is y = 0. An object's position is the
centre of its footprint at its *bottom* (so a sofa on the floor has y = 0).
Rotation is in degrees, applied X, Y, Z. Size is [width (x), height (y), depth (z)].
"""

from typing import Literal

from pydantic import BaseModel, Field, field_validator

ObjectKind = Literal[
    # architecture
    "floor", "wall", "window", "door", "ceiling",
    # furniture / props
    "sofa", "chair", "table", "bed", "shelf", "cabinet", "lamp", "plant", "rug", "picture", "tv",
    # outdoor / landscape (procedural, detailed)
    "terrain", "water", "rock", "tree", "bush", "forest", "path",
    # buildings (procedural, detailed)
    "castle", "keep", "tower", "castle_wall", "gatehouse", "house",
    # primitives
    "box", "sphere", "cylinder", "cone", "torus", "plane",
]

OBJECT_KINDS: tuple[str, ...] = ObjectKind.__args__  # type: ignore[attr-defined]

Vec3 = list[float]


def _vec3(v, default: list[float]) -> list[float]:
    if not isinstance(v, (list, tuple)):
        return list(default)
    out = [float(x) if isinstance(x, (int, float)) else d for x, d in zip(list(v) + default[len(v):], default)]
    return out[:3]


class SceneObject(BaseModel):
    id: str = ""
    kind: ObjectKind = "box"
    label: str = ""
    position: Vec3 = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    rotation: Vec3 = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    size: Vec3 = Field(default_factory=lambda: [1.0, 1.0, 1.0])
    color: str = "#cccccc"
    secondary_color: str | None = None
    image_index: int | None = None  # index of an uploaded image to use as a texture (picture, tv, rug, wall)
    group: str | None = None  # logical group, e.g. "castle" or "jungle" (scene hierarchy; actors can target groups later)
    on: str | None = None  # id of a terrain object: position y is then height above that terrain's surface
    attach: str | None = None  # "wall" or "ceiling" to hang it there; otherwise gravity: it rests on what is beneath it
    count: int | None = None  # forest: number of trees; castle: number of towers
    style: str | None = None  # variant, e.g. tree "palm" / terrain "mountain" / tower "conical"
    seed: int | None = None  # varies procedural detail

    @field_validator("count", mode="before")
    @classmethod
    def _count(cls, v):
        try:
            return max(0, min(400, int(v))) if v is not None else None
        except (TypeError, ValueError):
            return None

    @field_validator("style", "group", "on", "attach", mode="before")
    @classmethod
    def _str(cls, v):
        if v is None:
            return None
        v = str(v).strip()
        return v or None

    @field_validator("kind", mode="before")
    @classmethod
    def _kind(cls, v):
        v = str(v or "box").lower().strip()
        return v if v in OBJECT_KINDS else "box"

    @field_validator("position", "rotation", mode="before")
    @classmethod
    def _v0(cls, v):
        return _vec3(v, [0.0, 0.0, 0.0])

    @field_validator("size", mode="before")
    @classmethod
    def _size(cls, v):
        return [max(0.01, abs(x)) for x in _vec3(v, [1.0, 1.0, 1.0])]


class SceneLight(BaseModel):
    type: Literal["ambient", "directional", "point", "hemisphere"] = "directional"
    color: str = "#ffffff"
    intensity: float = 1.0
    position: Vec3 = Field(default_factory=lambda: [5.0, 8.0, 5.0])

    @field_validator("position", mode="before")
    @classmethod
    def _pos(cls, v):
        return _vec3(v, [5.0, 8.0, 5.0])


class SceneCamera(BaseModel):
    position: Vec3 = Field(default_factory=lambda: [6.0, 5.0, 8.0])
    target: Vec3 = Field(default_factory=lambda: [0.0, 1.0, 0.0])

    @field_validator("position", "target", mode="before")
    @classmethod
    def _v(cls, v):
        return _vec3(v, [0.0, 1.0, 0.0])


class SceneSpec(BaseModel):
    title: str = "Untitled scene"
    plan: list[str] = Field(default_factory=list)
    background: str = "#1b1d22"
    fog: float = 0.0  # exponential fog density (0 = none, 0.003 light haze, 0.008 jungle mist)
    camera: SceneCamera = Field(default_factory=SceneCamera)
    lights: list[SceneLight] = Field(default_factory=list)
    objects: list[SceneObject] = Field(default_factory=list)

    @field_validator("fog", mode="before")
    @classmethod
    def _fog(cls, v):
        try:
            return max(0.0, min(0.08, float(v)))
        except (TypeError, ValueError):
            return 0.0


def ollama_json_schema() -> dict:
    """A compact JSON schema handed to Ollama's `format` field (structured outputs)."""
    vec3 = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
    return {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "plan": {"type": "array", "items": {"type": "string"}},
            "background": {"type": "string"},
            "fog": {"type": "number"},
            "camera": {
                "type": "object",
                "properties": {"position": vec3, "target": vec3},
                "required": ["position", "target"],
            },
            "lights": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "type": {"type": "string", "enum": ["ambient", "directional", "point", "hemisphere"]},
                        "color": {"type": "string"},
                        "intensity": {"type": "number"},
                        "position": vec3,
                    },
                    "required": ["type", "color", "intensity", "position"],
                },
            },
            "objects": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "kind": {"type": "string", "enum": list(OBJECT_KINDS)},
                        "label": {"type": "string"},
                        "position": vec3,
                        "rotation": vec3,
                        "size": vec3,
                        "color": {"type": "string"},
                        "secondary_color": {"type": "string"},
                        "image_index": {"type": "integer"},
                        "group": {"type": "string"},
                        "on": {"type": "string"},
                        "attach": {"type": "string", "enum": ["none", "wall", "ceiling"]},
                        "count": {"type": "integer"},
                        "style": {"type": "string"},
                    },
                    "required": ["id", "kind", "position", "rotation", "size", "color"],
                },
            },
        },
        "required": ["title", "plan", "camera", "lights", "objects"],
    }
