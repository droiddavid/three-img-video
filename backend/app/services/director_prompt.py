"""Prompt for the AI director: turns the user's directions into a timed script for the scene that exists now."""
from __future__ import annotations

import json
import math

from app.models.director import ACTION_TYPES

ACTION_HELP = {
    "walk_to": "walk to a target object/actor or an 'at' floor point (stops next to it, facing it)",
    "run_to": "same as walk_to, running",
    "turn_to": "turn to face a target or point",
    "look_at": "turn the head to a target (body stays)",
    "wait": "stand still for 'duration' seconds",
    "sit": "sit down (on the target if it is a seat, else on the spot)",
    "stand_up": "get up after sitting",
    "pick_up": "pick up the target (a prop or a small movable scene object) and keep holding it",
    "put_down": "put what they hold onto the target surface (or the floor)",
    "give": "hand what they hold to the target actor",
    "reach": "reach a hand towards the target",
    "point": "point at the target",
    "wave": "wave (at the target, if given)",
    "talk": "speak the line in 'say' with hand gestures, facing the target if given",
    "nod": "nod yes", "shake_head": "shake the head no",
    "handshake": "shake hands with the target actor (both take part)",
    "hug": "hug the target actor (both take part)",
    "clap": "clap hands", "bow": "bow",
    "climb_onto": "climb up onto the target object (a box, counter, car, wall top...) and stand on it",
    "vault_over": "run at the target obstacle and vault over it to the other side (parkour)",
    "jump_down": "jump down from where they stand to the floor (towards 'at' / the target if given)",
    "jump": "jump (on the spot, or forward towards 'at' / the target, up to 1.5 m)",
    "crouch": "crouch down low (hide, duck) for 'duration' seconds",
}

CAMERA_HELP = (
    "camera.move: 'static' unless the directions ask for a camera move; 'orbit' (circles the subject, amount = "
    "degrees), 'dolly_in' / 'dolly_out' (moves towards / away, amount = metres), 'dolly_zoom' (vertigo: pulls back "
    "while zooming in), 'crane_up' / 'crane_down' (rises / sinks, amount = metres), 'track' (moves alongside the "
    "subject), 'follow' (steadicam behind the subject), 'low_angle' (low camera looking up), 'overhead' (from "
    "above). camera.subject = the actor the camera is about, or null for everyone."
)


def _view(camera: dict):
    """The camera's ground-plane frame: position, forward and right (x, z)."""
    pos, tgt = camera.get("position"), camera.get("target")
    if not (isinstance(pos, list) and isinstance(tgt, list) and len(pos) >= 3 and len(tgt) >= 3):
        return None
    fx, fz = tgt[0] - pos[0], tgt[2] - pos[2]
    n = math.hypot(fx, fz)
    if n < 1e-6:
        return None
    fx, fz = fx / n, fz / n
    return (pos[0], pos[2]), (fx, fz), (-fz, fx)


def where_seen(x: float, z: float, view) -> str:
    """'left, near' etc.: where a floor point is in the camera's picture."""
    if not view:
        return ""
    (cx, cz), (fx, fz), (rx, rz) = view
    dx, dz = x - cx, z - cz
    depth = dx * fx + dz * fz
    side = (dx * rx + dz * rz) / max(0.5, depth)
    lr = "left" if side < -0.18 else "right" if side > 0.18 else "centre"
    return f"{lr}, {depth:.1f} m from camera"


def director_messages(instructions: str, objects: list[dict], floor: dict, camera: dict, current: dict | None,
                      max_seconds: float) -> list[dict]:
    view = _view(camera or {})
    things = [
        {"id": o["id"], "what": o.get("label") or o.get("kind"), "x": round(o["position"][0], 2),
         "z": round(o["position"][2], 2), "top": round(o["position"][1] + o["size"][1], 2),
         "size": [round(s, 2) for s in o["size"]], "seen": where_seen(o["position"][0], o["position"][2], view)}
        for o in objects
    ]
    actions = "\n".join(f"- {k}: {ACTION_HELP.get(k, k)}" for k in ACTION_TYPES)
    system = (
        "You are the director of a short film shot on a 3D stage. Mannequins act out your script; afterwards a video "
        "model paints real people over them, so every person in the film must be an actor in your script and "
        "nobody else may appear.\n"
        "Write a JSON script:\n"
        "- actors: one per person the user asks for (ids 'a', 'b', ...). description = how they look in the final "
        "video (age, build, clothes, hair), invented if the user gave none. start = [x, z] floor point where they "
        "begin, inside the floor area, not inside furniture, and in front of the camera so they are seen; or "
        "start_near = an object id. facing in degrees (0 = away from the camera, 180 = towards it). "
        "start_pose = 'sitting' if they are already seated when the film starts (with start_near = the seat). "
        "enters_from = 'left' / 'right' / 'back' / 'front' (as the camera sees it) if they walk into the scene; "
        "they then start at that edge, so their first action should take them in. 'seen' on each object tells you "
        "where it is in the camera's picture: use it for left/right in the directions.\n"
        "- props: small things the directions mention that are not in scene_objects (a bag, a cup, a phone, "
        "flowers...). Give id, label, size [w, h, d] in metres, color, and held_by = the actor carrying it from the "
        "start, or on = the object it rests on. Use the prop id as the target of pick_up / put_down / give. "
        "Someone who already holds a prop doesn't pick it up.\n"
        "- actions, in order for each actor; an actor's next action starts when the previous one ends unless you "
        "give 'start' (seconds) to make actors act at the same time. Only these types:\n"
        f"{actions}\n"
        "- target must be an id from the scene list, a prop id or an actor id; or give 'at' [x, z] for a floor point.\n"
        "- leave duration empty unless the directions say how long; the stage times walks by distance and gives "
        "each action a natural length.\n"
        f"- keep the whole film under about {max_seconds:.0f} seconds.\n"
        f"- {CAMERA_HELP}\n"
        "- video_prompt: one paragraph for the video model describing the people (matching the descriptions), what "
        "they do, and the setting's look. No camera moves.\n"
        "Do only what the user asks, in the order they ask; add small natural moves (turning to face, looking) only "
        "where needed to make it read."
    )
    user = {
        "directions": instructions.strip(),
        "scene_objects": things,
        "floor_area": floor,
        "camera": camera,
    }
    if current:
        user["current_script"] = current
        user["note"] = "Change the current script as the directions say; keep everything else."
    return [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(user)}]
