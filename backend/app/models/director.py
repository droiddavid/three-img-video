"""The director's script: who is on stage and what they do, in time. Works for any generated scene: every place
is a scene object id, another actor or a floor point, never something specific to one kind of room."""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

ActionType = Literal[
    "walk_to", "run_to", "turn_to", "look_at", "wait", "sit", "stand_up", "pick_up", "put_down", "give",
    "reach", "point", "wave", "talk", "nod", "shake_head", "handshake", "hug", "clap", "bow",
    "climb_onto", "vault_over", "jump_down", "jump", "crouch", "drive_to",
]
ACTION_TYPES: tuple[str, ...] = ActionType.__args__  # type: ignore[attr-defined]


class Actor(BaseModel):
    """One member of the cast: a person, or a vehicle (car, bus, bike, boat...) that moves in the film."""
    id: str = Field(min_length=1, max_length=24)
    name: str = ""
    description: str = ""  # how they look in the final video (clothes, age, hair / make, colour): goes into the video prompt
    kind: Literal["person", "vehicle"] = "person"
    size: list[float] | None = None  # vehicles: width, height, length in metres
    replaces: str | None = None  # a scene object this cast member is (a parked bus that drives off): it starts there
    height: float = Field(1.72, ge=0.9, le=2.2)
    start: list[float] = Field(default_factory=lambda: [0.0, 0.0])  # floor point [x, z]
    start_near: str | None = None  # or: next to this scene object / actor
    facing: float = 0.0  # degrees, 0 = towards -z (into the scene), 90 = towards +x
    start_pose: Literal["standing", "sitting"] = "standing"  # sitting: on start_near (a seat), or on the spot
    enters_from: Literal["left", "right", "back", "front"] | None = None  # walks in from that edge, as the camera sees it

    @field_validator("kind", mode="before")
    @classmethod
    def _kind(cls, v):
        return "vehicle" if str(v or "").strip().lower() in ("vehicle", "car", "bus", "truck", "van", "bike", "bicycle",
                                                              "motorbike", "motorcycle", "boat", "train", "tram") else "person"

    @field_validator("size", mode="before")
    @classmethod
    def _vsize(cls, v):
        if not isinstance(v, (list, tuple)) or len(v) < 3:
            return None
        try:
            w, h, l = (float(x) for x in v[:3])
        except (TypeError, ValueError):
            return None
        return [min(4.0, max(0.4, w)), min(5.0, max(0.6, h)), min(30.0, max(1.0, l))]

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
    speed: Literal["slow", "normal", "fast"] | None = None  # how fast a walk / run / drive goes

    @field_validator("speed", mode="before")
    @classmethod
    def _speed(cls, v):
        v = str(v or "").strip().lower()
        return v if v in ("slow", "normal", "fast") else None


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


CameraMove = Literal["static", "orbit", "dolly_in", "dolly_out", "dolly_zoom", "crane_up", "crane_down", "track",
                     "follow", "low_angle", "overhead"]
CAMERA_MOVES: tuple[str, ...] = CameraMove.__args__  # type: ignore[attr-defined]

# Colours of the actors in the grey guide video (same order as frontend/src/director/stage.ts GUIDE_COLOURS), so
# the video prompt can say which figure is whom.
GUIDE_COLOURS = ["blue", "red", "green", "yellow", "purple", "orange", "cyan", "pink"]


class Shot(BaseModel):
    """How the camera moves during the shot (it starts from the scene's camera)."""
    move: CameraMove = "static"
    subject: str | None = None  # actor the camera follows / frames; None = all of them
    amount: float | None = None  # move size: degrees for orbit, metres for dollies and cranes

    @field_validator("move", mode="before")
    @classmethod
    def _move(cls, v):
        v = str(v or "static").strip().lower().replace(" ", "_").replace("-", "_")
        return v if v in CAMERA_MOVES else "static"


ShotSize = Literal["extreme_wide", "wide", "full", "medium", "close_up", "extreme_close_up"]
SHOT_SIZES: tuple[str, ...] = ShotSize.__args__  # type: ignore[attr-defined]
ShotAngle = Literal["eye", "high", "low", "overhead", "ground"]
SHOT_ANGLES: tuple[str, ...] = ShotAngle.__args__  # type: ignore[attr-defined]
ShotMove = Literal["static", "pan", "track", "follow", "dolly_in", "dolly_out", "crane_up", "crane_down", "orbit", "handheld"]
SHOT_MOVES: tuple[str, ...] = ShotMove.__args__  # type: ignore[attr-defined]
ShotSide = Literal["front", "left", "right", "behind", "audience"]
SHOT_SIDES: tuple[str, ...] = ShotSide.__args__  # type: ignore[attr-defined]
# The lens each shot size gets when the script names none (35 mm full-frame equivalent).
DEFAULT_LENS = {"extreme_wide": 18, "wide": 24, "full": 35, "medium": 50, "close_up": 85, "extreme_close_up": 100}
MAX_SHOT_S = 8.0  # one MiniMax H3 clip (short clips are much faster on an 8 GB card)


def _pick(v, allowed: tuple[str, ...], default: str, aliases: dict[str, str] | None = None) -> str:
    v = str(v or "").strip().lower().replace(" ", "_").replace("-", "_")
    v = (aliases or {}).get(v, v)
    return v if v in allowed else default


class ShotSpec(BaseModel):
    """One shot of the shot list: from `start` until the next shot's start (a cut). Sizes, angles and lenses are
    film words the AI picks; the user never has to."""
    start: float = Field(0.0, ge=0)  # seconds
    end: float | None = None  # filled in by the stage once the timing is known
    size: ShotSize = "wide"
    angle: ShotAngle = "eye"
    lens: float | None = Field(None, ge=10, le=300)  # mm; None = the usual lens for the size
    move: ShotMove = "static"
    subject: str | None = None  # an actor id (None = the whole action)
    side: ShotSide = "audience"  # where the camera stands: the audience's side, or in front / left / right / behind the subject
    beat: str = ""  # what happens in this shot, in plain words
    camera: dict | None = None  # a view the user placed by hand: {"position": [x,y,z], "target": [x,y,z], "fov": deg}

    @field_validator("camera", mode="before")
    @classmethod
    def _camera(cls, v):
        try:
            pos = [float(x) for x in v["position"]][:3]
            tgt = [float(x) for x in v["target"]][:3]
            fov = float(v.get("fov") or 50)
            return {"position": pos, "target": tgt, "fov": max(5.0, min(120.0, fov))} if len(pos) == 3 == len(tgt) else None
        except (TypeError, KeyError, ValueError, AttributeError):
            return None

    @field_validator("size", mode="before")
    @classmethod
    def _size(cls, v):
        return _pick(v, SHOT_SIZES, "wide", {"establishing": "extreme_wide", "long": "wide", "medium_wide": "full",
                                             "cowboy": "full", "medium_close_up": "close_up", "closeup": "close_up",
                                             "close": "close_up", "ecu": "extreme_close_up", "cu": "close_up",
                                             "mcu": "close_up", "ms": "medium", "ws": "wide", "ews": "extreme_wide"})

    @field_validator("angle", mode="before")
    @classmethod
    def _angle(cls, v):
        return _pick(v, SHOT_ANGLES, "eye", {"eye_level": "eye", "high_angle": "high", "low_angle": "low",
                                              "birds_eye": "overhead", "top_down": "overhead", "worms_eye": "ground"})

    @field_validator("move", mode="before")
    @classmethod
    def _move(cls, v):
        return _pick(v, SHOT_MOVES, "static", {"locked_off": "static", "tracking": "track", "steadicam": "follow",
                                               "push_in": "dolly_in", "pull_out": "dolly_out", "pull_back": "dolly_out",
                                               "tilt": "pan", "crane": "crane_up", "boom_up": "crane_up",
                                               "boom_down": "crane_down", "arc": "orbit", "hand_held": "handheld"})

    @field_validator("side", mode="before")
    @classmethod
    def _side(cls, v):
        return _pick(v, SHOT_SIDES, "audience", {"camera": "audience", "back": "behind", "rear": "behind",
                                                  "side": "left", "profile": "left", "frontal": "front"})

    @field_validator("lens", mode="before")
    @classmethod
    def _lens(cls, v):
        try:
            f = float(str(v).lower().replace("mm", "").strip()) if v not in (None, "") else None
        except ValueError:
            return None
        return None if f is None or not 10 <= f <= 300 else f


class Script(BaseModel):
    title: str = "Untitled scene"
    actors: list[Actor] = Field(default_factory=list, max_length=16)
    actions: list[Action] = Field(default_factory=list, max_length=80)
    props: list[Prop] = Field(default_factory=list, max_length=12)
    camera: Shot = Field(default_factory=Shot)  # older scripts: one camera move for the whole film
    shots: list[ShotSpec] = Field(default_factory=list, max_length=40)  # the shot list (cuts and lenses)
    video_prompt: str = ""  # what the final photoreal video shows (people's looks, mood, light)
    notes: list[str] = Field(default_factory=list)

    def validated(self, object_ids: set[str], places: set[str] | frozenset = frozenset()) -> "Script":
        """Drop actions for unknown actors, and targets that don't exist (keeps the rest playable). Shots may also be
        on `places` (named spots such as an intersection)."""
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
        actors = [x if not x.replaces or x.replaces in object_ids else x.model_copy(update={"replaces": None}) for x in actors]
        cam = self.camera
        if cam.subject and cam.subject not in ids:
            cam = cam.model_copy(update={"subject": None})
        # a shot can be on a cast member, or on a place (a scene object or a named spot such as an intersection)
        shots = sorted((s if not s.subject or s.subject in ids or s.subject in object_ids or s.subject in places else s.model_copy(update={"subject": None})
                        for s in self.shots), key=lambda s: s.start)
        if shots and shots[0].start > 0:
            shots[0] = shots[0].model_copy(update={"start": 0.0})
        return self.model_copy(update={"actions": acts, "actors": actors, "props": props, "notes": notes, "camera": cam,
                                       "shots": shots})


# Plain-language cues for each kind of action (any scene: these are about what people do, not where).
_CUES: dict[str, str] = {
    "hug": r"\bhug(s|ged|ging)?\b|\bembrac",
    "wave": r"\bwav(e|es|ed|ing)\b",
    "handshake": r"\bshak(e|es|ing)\s+hands\b|\bshook\s+hands\b|\bhandshake",
    "sit": r"\bsit(s|ting)?\s+(down|on|in)\b|\bsat\s+(down|on|in)\b|\b(go|goes|went)\s+(and\s+)?sit\b|\btakes?\s+a\s+seat\b",
    "stand_up": r"\bstand(s|ing)?\s+up\b|\bstood\s+up\b|\bgets?\s+up\b|\brises\b",
    "pick_up": r"\bpick(s|ed|ing)?\s+(it\s+|\w+\s+)?up\b|\bgrab|\btakes?\s+(the|a|her|his)\b",
    "put_down": r"\bput(s|ting)?\b|\bplace[sd]?\b|\bset(s)?\s+(it\s+)?down\b|\bdrops?\b",
    "give": r"\bgives?\b|\bgave\b|\bhands?\s+(it|her|him|them|over)\b",
    "point": r"\bpoint(s|ed|ing)?\b",
    "clap": r"\bclap",
    "bow": r"\bbow(s|ed|ing)?\b",
    "nod": r"\bnod(s|ded|ding)?\b",
    "shake_head": r"\bshak(e|es|ing)\s+(his|her|their|the)\s+head\b",
    "talk": r"\b(say|says|said|talk|talks|speak|speaks|tell|tells|ask|asks|chat|chats)\b",
    "run_to": r"\brun(s|ning)?\b|\bran\b|\brush",
    "vault_over": r"\bvault|\bhurdl|\bleaps?\s+over\b|\bjumps?\s+over\b",
    "climb_onto": r"\bclimb|\bscal(e|es|ing)\b|\bclambers?\b",
    "jump_down": r"\bjumps?\s+(down|off)\b|\bdrops?\s+(down|off)\b|\bleaps?\s+(down|off)\b",
    "crouch": r"\bcrouch|\bduck(s|ing)?\b|\bhides?\s+behind\b|\bsquat",
    "drive_to": r"\bdriv(e|es|ing)\b|\bdrove\b|\bpulls?\s+(up|in|away|out)\b",
}


VEHICLE_WORDS = re.compile(r"\b(car|cars|bus|buses|coach|truck|lorry|van|taxi|cab|tram|train|bike|bicycle|motorbike|"
                           r"motorcycle|scooter|boat|ship|tractor|ambulance|jeep|suv|pickup|minibus|trolley|vehicle)\b", re.I)


# a vehicle word that names a place or a thing for vehicles ("bus stop", "car park", "bike rack") is not a vehicle
_NOT_VEHICLE = re.compile(r"\b(stop|station|shelter|lane|park|parking|rack|depot|garage|wash|shed|house|sign|seat|stand|"
                          r"port|yard|track|tracks|lift|ramp|bay|space|spot)\b", re.I)


def _vehicle_words(label: str) -> set[str]:
    out = set()
    for m in VEHICLE_WORDS.finditer(label):
        if not _NOT_VEHICLE.match(label[m.end():].lstrip(" _-")):
            out.add(m.group(1).lower())
    return out


def cast_scene_vehicles(script: "Script", objects: list[dict], text: str) -> "Script":
    """Vehicles the story moves that already stand on the stage (a bus from the place description) become the cast
    member that drives, instead of a fixed box plus a second, moving one. Matched by being a vehicle named in the
    directions, or standing where the vehicle actor starts. Works for any kind of vehicle and scene."""
    taken = {a.replaces for a in script.actors if a.replaces}
    out = []
    for a in script.actors:
        if a.kind != "vehicle" or a.replaces:
            out.append(a)
            continue
        words = set(VEHICLE_WORDS.findall(f"{a.name} {a.description} {a.id}".lower()))
        best, bd = None, 1e9
        for o in objects:
            oid = str(o.get("id"))
            label = f"{o.get('label') or ''} {o.get('kind') or ''} {oid}".lower()
            kinds = _vehicle_words(label)
            if oid in taken or not kinds:
                continue
            pos = o.get("position") or [0, 0, 0]
            d = ((pos[0] - a.start[0]) ** 2 + (pos[2] - a.start[1]) ** 2) ** 0.5
            same = bool(words & kinds)
            score = d - (50 if same else 0)
            if (same or d < 3.0) and score < bd:
                best, bd = oid, score
        if best:
            taken.add(best)
            a = a.model_copy(update={"replaces": best})
        out.append(a)
    return script.model_copy(update={"actors": out})


def missing_actions(instructions: str, script: "Script") -> list[str]:
    """Actions the directions plainly ask for that the script doesn't contain (a check on the model)."""
    import re

    text = instructions.lower()
    have = {a.type for a in script.actions}
    if any(x.start_pose == "sitting" for x in script.actors):
        have.add("sit")  # "a man sitting nearby" is a starting state
    vehicles = {x.id for x in script.actors if x.kind == "vehicle"}
    if any(a.actor in vehicles and a.type in ("walk_to", "run_to", "drive_to") for a in script.actions):
        have.add("drive_to")  # a vehicle moving is driving, whatever the verb
    out = []
    for kind, cue in _CUES.items():
        if kind in have or not re.search(cue, text):
            continue
        if kind == "run_to" and "walk_to" in have and not re.search(r"\brun", text):
            continue
        if kind == "put_down" and "give" in have:
            continue
        out.append(kind)
    return out


def script_schema() -> dict:
    """JSON schema for Ollama's structured output (kept small: models follow short schemas better)."""
    return {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "actors": {"type": "array", "items": {"type": "object", "properties": {
                "id": {"type": "string"}, "name": {"type": "string"}, "description": {"type": "string"},
                "kind": {"type": "string", "enum": ["person", "vehicle"]},
                "replaces": {"type": ["string", "null"]},
                "size": {"type": ["array", "null"], "items": {"type": "number"}},
                "height": {"type": "number"}, "start": {"type": "array", "items": {"type": "number"}},
                "start_near": {"type": ["string", "null"]}, "facing": {"type": "number"},
                "start_pose": {"type": "string", "enum": ["standing", "sitting"]},
                "enters_from": {"type": ["string", "null"], "enum": ["left", "right", "back", "front", None]},
            }, "required": ["id", "kind", "description", "start", "facing", "start_pose", "enters_from"]}},
            "props": {"type": "array", "items": {"type": "object", "properties": {
                "id": {"type": "string"}, "label": {"type": "string"}, "size": {"type": "array", "items": {"type": "number"}},
                "color": {"type": "string"}, "held_by": {"type": ["string", "null"]}, "on": {"type": ["string", "null"]},
            }, "required": ["id", "label", "size"]}},
            "actions": {"type": "array", "items": {"type": "object", "properties": {
                "actor": {"type": "string"}, "type": {"type": "string", "enum": list(ACTION_TYPES)},
                "target": {"type": ["string", "null"]}, "at": {"type": ["array", "null"], "items": {"type": "number"}},
                "start": {"type": ["number", "null"]}, "duration": {"type": ["number", "null"]},
                "say": {"type": ["string", "null"]},
                "speed": {"type": ["string", "null"], "enum": ["slow", "normal", "fast", None]},
            }, "required": ["actor", "type"]}},
            "shots": {"type": "array", "items": {"type": "object", "properties": {
                "start": {"type": "number"}, "size": {"type": "string", "enum": list(SHOT_SIZES)},
                "angle": {"type": "string", "enum": list(SHOT_ANGLES)}, "lens": {"type": ["number", "null"]},
                "move": {"type": "string", "enum": list(SHOT_MOVES)}, "subject": {"type": ["string", "null"]},
                "side": {"type": "string", "enum": list(SHOT_SIDES)}, "beat": {"type": "string"},
            }, "required": ["start", "size", "angle", "move", "beat"]}},
            "video_prompt": {"type": "string"},
        },
        "required": ["title", "actors", "props", "actions", "shots", "video_prompt"],
    }
