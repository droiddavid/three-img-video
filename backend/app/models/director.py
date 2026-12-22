"""The director's script: who is on stage and what they do, in time. Works for any generated scene: every place
is a scene object id, another actor or a floor point, never something specific to one kind of room."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

ActionType = Literal[
    "walk_to", "run_to", "turn_to", "look_at", "wait", "sit", "stand_up", "pick_up", "put_down", "give",
    "reach", "point", "wave", "talk", "nod", "shake_head", "handshake", "hug", "clap", "bow",
]
ACTION_TYPES: tuple[str, ...] = ActionType.__args__  # type: ignore[attr-defined]


class Actor(BaseModel):
    id: str = Field(min_length=1, max_length=24)
    name: str = ""
    description: str = ""  # how the person looks in the final video (clothes, age, hair): goes into the video prompt
    height: float = Field(1.72, ge=0.9, le=2.2)
    start: list[float] = Field(default_factory=lambda: [0.0, 0.0])  # floor point [x, z]
    start_near: str | None = None  # or: next to this scene object / actor
    facing: float = 0.0  # degrees, 0 = towards -z (into the scene), 90 = towards +x
    start_pose: Literal["standing", "sitting"] = "standing"  # sitting: on start_near (a seat), or on the spot
    enters_from: Literal["left", "right", "back", "front"] | None = None  # walks in from that edge, as the camera sees it

    @field_validator("enters_from", mode="before")
    @classmethod
    def _edge(cls, v):
        v = (str(v).strip().lower() if v is not None else "")
        return v if v in ("left", "right", "back", "front") else None

    @field_validator("start_pose", mode="before")
    @classmethod
    def _pose(cls, v):
        return "sitting" if str(v or "").strip().lower() in ("sitting", "seated", "sit") else "standing"

    @field_validator("start")
    @classmethod
    def _xz(cls, v: list[float]) -> list[float]:
        v = [float(x) for x in (v or [])][:2]
        return v + [0.0] * (2 - len(v))


class Action(BaseModel):
    actor: str
    type: ActionType
    target: str | None = None  # a scene object id or another actor's id
    at: list[float] | None = None  # or a floor point [x, z]
    start: float | None = Field(None, ge=0)  # seconds; None = right after this actor's previous action
    duration: float | None = Field(None, gt=0, le=60)
    say: str | None = None  # for "talk": the line (shown as a caption, and the mouth/gesture timing)


class Prop(BaseModel):
    """A small thing the directions need that the scene doesn't have (a bag, a cup, a phone...)."""
    id: str = Field(min_length=1, max_length=32)
    label: str = ""
    size: list[float] = Field(default_factory=lambda: [0.3, 0.25, 0.12])  # width, height, depth in metres
    color: str = "#8a7a6a"
    held_by: str | None = None  # an actor holding it from the start
    on: str | None = None  # or resting on this scene object
    at: list[float] | None = None  # or on the floor at [x, z]

    @field_validator("size")
    @classmethod
    def _size(cls, v: list[float]) -> list[float]:
        v = [min(1.2, max(0.03, float(x))) for x in (v or [])][:3]
        return v + [0.15] * (3 - len(v))


class Script(BaseModel):
    title: str = "Untitled scene"
    actors: list[Actor] = Field(default_factory=list, max_length=8)
    actions: list[Action] = Field(default_factory=list, max_length=80)
    props: list[Prop] = Field(default_factory=list, max_length=12)
    video_prompt: str = ""  # what the final photoreal video shows (people's looks, mood, light)
    notes: list[str] = Field(default_factory=list)

    def validated(self, object_ids: set[str]) -> "Script":
        """Drop actions for unknown actors, and targets that don't exist (keeps the rest playable)."""
        ids = {a.id for a in self.actors}
        notes = list(self.notes)
        props = []
        for p in self.props:
            if p.id in object_ids or p.id in ids:
                continue  # it exists already
            if p.held_by and p.held_by not in ids:
                p = p.model_copy(update={"held_by": None})
            if p.on and p.on not in object_ids:
                p = p.model_copy(update={"on": None})
            props.append(p)
        object_ids = object_ids | {p.id for p in props}
        acts = []
        for a in self.actions:
            if a.actor not in ids:
                notes.append(f"Skipped an action for unknown actor '{a.actor}'.")
                continue
            if a.target and a.target not in object_ids and a.target not in ids:
                notes.append(f"'{a.target}' is not in the scene; {a.actor} {a.type.replace('_', ' ')} without a target.")
                a = a.model_copy(update={"target": None})
            acts.append(a)
        actors = [x if (not x.start_near or x.start_near in object_ids or x.start_near in ids)
                  else x.model_copy(update={"start_near": None}) for x in self.actors]
        return self.model_copy(update={"actions": acts, "actors": actors, "props": props, "notes": notes})


def script_schema() -> dict:
    """JSON schema for Ollama's structured output (kept small: models follow short schemas better)."""
    return {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "actors": {"type": "array", "items": {"type": "object", "properties": {
                "id": {"type": "string"}, "name": {"type": "string"}, "description": {"type": "string"},
                "height": {"type": "number"}, "start": {"type": "array", "items": {"type": "number"}},
                "start_near": {"type": ["string", "null"]}, "facing": {"type": "number"},
                "start_pose": {"type": "string", "enum": ["standing", "sitting"]},
                "enters_from": {"type": ["string", "null"], "enum": ["left", "right", "back", "front", None]},
            }, "required": ["id", "description", "start", "facing", "start_pose", "enters_from"]}},
            "props": {"type": "array", "items": {"type": "object", "properties": {
                "id": {"type": "string"}, "label": {"type": "string"}, "size": {"type": "array", "items": {"type": "number"}},
                "color": {"type": "string"}, "held_by": {"type": ["string", "null"]}, "on": {"type": ["string", "null"]},
            }, "required": ["id", "label", "size"]}},
            "actions": {"type": "array", "items": {"type": "object", "properties": {
                "actor": {"type": "string"}, "type": {"type": "string", "enum": list(ACTION_TYPES)},
                "target": {"type": ["string", "null"]}, "at": {"type": ["array", "null"], "items": {"type": "number"}},
                "start": {"type": ["number", "null"]}, "duration": {"type": ["number", "null"]},
                "say": {"type": ["string", "null"]},
            }, "required": ["actor", "type"]}},
            "video_prompt": {"type": "string"},
        },
        "required": ["title", "actors", "props", "actions", "video_prompt"],
    }
