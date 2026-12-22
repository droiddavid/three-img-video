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


class Script(BaseModel):
    title: str = "Untitled scene"
    actors: list[Actor] = Field(default_factory=list, max_length=8)
    actions: list[Action] = Field(default_factory=list, max_length=80)
    video_prompt: str = ""  # what the final photoreal video shows (people's looks, mood, light)
    notes: list[str] = Field(default_factory=list)

    def validated(self, object_ids: set[str]) -> "Script":
        """Drop actions for unknown actors, and targets that don't exist (keeps the rest playable)."""
        ids = {a.id for a in self.actors}
        acts = []
        notes = list(self.notes)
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
        return self.model_copy(update={"actions": acts, "actors": actors, "notes": notes})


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
            }, "required": ["id", "description", "start", "facing"]}},
            "actions": {"type": "array", "items": {"type": "object", "properties": {
                "actor": {"type": "string"}, "type": {"type": "string", "enum": list(ACTION_TYPES)},
                "target": {"type": ["string", "null"]}, "at": {"type": ["array", "null"], "items": {"type": "number"}},
                "start": {"type": ["number", "null"]}, "duration": {"type": ["number", "null"]},
                "say": {"type": ["string", "null"]},
            }, "required": ["actor", "type"]}},
            "video_prompt": {"type": "string"},
        },
        "required": ["title", "actors", "actions", "video_prompt"],
    }
