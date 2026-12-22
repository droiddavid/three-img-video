"""Prompt for the AI director: turns the user's directions into a timed script for the scene that exists now."""
from __future__ import annotations

import json

from app.models.director import ACTION_TYPES

ACTION_HELP = {
    "walk_to": "walk to a target object/actor or an 'at' floor point (stops next to it, facing it)",
    "run_to": "same as walk_to, running",
    "turn_to": "turn to face a target or point",
    "look_at": "turn the head to a target (body stays)",
    "wait": "stand still for 'duration' seconds",
    "sit": "sit down (on the target if it is a seat, else on the spot)",
    "stand_up": "get up after sitting",
    "pick_up": "pick up the target object (a small movable thing) and keep holding it",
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
}


def director_messages(instructions: str, objects: list[dict], floor: dict, camera: dict, current: dict | None,
                      max_seconds: float) -> list[dict]:
    things = [
        {"id": o["id"], "what": o.get("label") or o.get("kind"), "x": round(o["position"][0], 2),
         "z": round(o["position"][2], 2), "top": round(o["position"][1] + o["size"][1], 2),
         "size": [round(s, 2) for s in o["size"]]}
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
        "start_near = an object id. facing in degrees (0 = away from the camera, 180 = towards it).\n"
        "- actions, in order for each actor; an actor's next action starts when the previous one ends unless you "
        "give 'start' (seconds) to make actors act at the same time. Only these types:\n"
        f"{actions}\n"
        "- target must be an id from the scene list or an actor id; or give 'at' [x, z] for a floor point.\n"
        f"- keep the whole film under about {max_seconds:.0f} seconds.\n"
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
