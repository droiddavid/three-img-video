"""Prompt for the AI director: turns the user's directions into a timed script for the scene that exists now."""
from __future__ import annotations

import json
import math

from app.models.director import ACTION_TYPES, MAX_SHOT_S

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
    "drive_to": "a vehicle drives to the target or 'at' point (people: same as walk_to)",
}

SHOT_HELP = (
    "shots: the shot list, like a film director's. The user doesn't need to know film words: you choose. Start with "
    "a wide or extreme_wide shot that shows the place and where everyone is, then cut closer (full, medium, close_up) "
    "on whoever matters at each new moment, and back out wide when people or vehicles travel far. Cut at every new "
    "beat; most shots are 2-6 s, never longer than " + f"{MAX_SHOT_S:.0f}" + " s. Each shot: start (seconds from the "
    "beginning, first one 0), size, angle ('eye'; 'high' looks down and makes things small; 'low' looks up and makes "
    "them big and heroic; 'overhead'; 'ground'), lens in mm (optional: 18-24 wide, 35-50 normal, 85-135 tight), "
    "move ('static', 'pan' turns to follow, 'track' moves alongside, 'follow' behind, 'dolly_in' / 'dolly_out', "
    "'crane_up' / 'crane_down', 'orbit', 'handheld' for tension), subject (the actor id it is about, or null for "
    "everyone), side ('audience' = from the usual camera side, or 'front' / 'left' / 'right' / 'behind' the subject) "
    "and beat (one plain sentence on what happens in that shot). Time the shots to the actions: a walk takes about "
    "1 s per metre, a run 1 s per 3 m, a car 1 s per 8-10 m."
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


LANE_W, PARK_W = 3.3, 2.4  # same as frontend/src/three/street.ts


def road_lanes(o: dict) -> list[dict]:
    """Each lane of a road object, as a line on the floor the director can drive along (world x, z), and which way
    its traffic goes. Mirrors the frontend road layout (street.ts roadLayout)."""
    style = str(o.get("style") or "").lower()
    try:
        lanes = max(1, min(10, round(float(o.get("count") or 2))))
    except (TypeError, ValueError):
        lanes = 2
    one_way = "one" in style and "way" in style or lanes == 1
    parking = "park" in style
    left_hand = "left" in style
    half = (lanes * LANE_W + (2 * PARK_W if parking else 0)) / 2
    pos, size = o["position"], o["size"]
    a = math.radians(float((o.get("rotation") or [0, 0, 0])[1] or 0))
    length = float(size[2])

    def world(lx: float, lz: float) -> list[float]:
        return [round(pos[0] + lx * math.cos(a) + lz * math.sin(a), 2), round(pos[2] - lx * math.sin(a) + lz * math.cos(a), 2)]

    def runs(x: float) -> int:
        return 1 if one_way else (1 if (x < 0) != left_hand else -1)

    xs: list[tuple[float, bool]] = []
    x = -half
    if parking:
        xs.append((x + PARK_W / 2, True))
        x += PARK_W
    for _ in range(lanes):
        xs.append((x + LANE_W / 2, False))
        x += LANE_W
    if parking:
        xs.append((x + PARK_W / 2, True))
    out = []
    for cx, parked in xs:
        d = runs(cx if abs(cx) > 0.01 else -1)
        same = [c for c, p in xs if not p and runs(c if abs(c) > 0.01 else -1) == d]
        # count lanes from the driver's right-hand kerb: driving towards d, the right is -x*d (in road axes)
        order = sorted(same, key=lambda c: c * d) if not parked else []
        name = ("parking lane" if parked else
                ("right lane" if order and cx == order[0] else "left lane" if order and cx == order[-1] else "middle lane")
                if len(order) > 1 else "lane")
        start, end = (-length / 2, length / 2) if d > 0 else (length / 2, -length / 2)
        out.append({"lane": f"{name} ({'parked cars' if parked else 'traffic'})", "from": world(cx, start), "to": world(cx, end)})
    return out


def director_messages(instructions: str, objects: list[dict], floor: dict, camera: dict, current: dict | None,
                      max_seconds: float, focus: dict | None = None, place: str = "") -> list[dict]:
    view = _view(camera or {})
    things = [
        {"id": o["id"], "what": o.get("label") or o.get("kind"), "x": round(o["position"][0], 2),
         "z": round(o["position"][2], 2), "top": round(o["position"][1] + o["size"][1], 2),
         "size": [round(s, 2) for s in o["size"]], "seen": where_seen(o["position"][0], o["position"][2], view),
         **({"lanes": road_lanes(o)} if o.get("kind") == "road" else {})}
        for o in objects
    ]
    actions = "\n".join(f"- {k}: {ACTION_HELP.get(k, k)}" for k in ACTION_TYPES)
    system = (
        "You are the director of a short film shot on a 3D stage. Grey mannequins and grey vehicles act out your "
        "script; afterwards a video model paints the real thing over them, so every person and every moving vehicle "
        "in the film must be in your cast, and nobody else may appear.\n"
        "Write a JSON script:\n"
        "- actors: the cast. One per person the user asks for (kind 'person'), and one per vehicle that moves or "
        "matters to the story (kind 'vehicle': car, bus, bike, boat...; size = [width, height, length] in metres). "
        "Vehicles drive along a road's lanes: scene objects of kind road list their lanes, each from where its "
        "traffic starts to where it goes; use those points for start and drive_to. Traffic that is boxed in moves "
        "slowly, close behind the vehicle in front. "
        "Ids 'a', 'b', ... name = how the user calls them. description = how they look in the final video "
        "(people: age, build, clothes, hair; vehicles: make, colour), invented if the user gave none. A vehicle "
        "that is already in scene_objects and moves (or matters) in the story is a cast member too: give it "
        "replaces = that object's id, and it starts exactly there. start = [x, z] "
        "floor point where they begin, inside the floor area, not inside objects, in front of the camera; or "
        "start_near = an object id. facing in degrees (0 = away from the camera, 180 = towards it). start_pose = "
        "'sitting' if they are seated when the film starts (with start_near = the seat). enters_from = 'left' / "
        "'right' / 'back' / 'front' (as the camera sees it) if they come into the scene; their first action then "
        "takes them in. 'seen' on each object tells you where it is in the camera's picture: use it for left/right.\n"
        "- props: small things the directions mention that are not in scene_objects (a bag, a cup, a phone...). "
        "Give id, label, size [w, h, d] in metres, color, and held_by = the actor carrying it from the start, or on = "
        "the object it rests on. Use the prop id as the target of pick_up / put_down / give.\n"
        "- actions, in order for each actor; an actor's next action starts when the previous one ends unless you "
        "give 'start' (seconds) so things happen together. speed = 'slow' / 'fast' when the story needs it. "
        "Vehicles only use drive_to, turn_to and wait. Only these types:\n"
        f"{actions}\n"
        "- target must be an id from the scene list, a prop id or an actor id; or give 'at' [x, z] for a floor point.\n"
        "- leave duration empty unless the directions say how long; the stage times walks by distance.\n"
        f"- keep the whole film under about {max_seconds:.0f} seconds.\n"
        f"- {SHOT_HELP}\n"
        "- video_prompt: one paragraph for the video model about the place's look, light and mood. No camera words.\n"
        "The user may be a child, a senior or a professional, and may give only one line: fill in what a good "
        "director would, but keep everything the user asked for, in the order they asked."
    )
    user = {
        "directions": instructions.strip(),
        "scene_objects": things,
        "floor_area": floor,
        "camera": camera,
    }
    if place.strip():
        user["the_place"] = place.strip()
        user["place_note"] = ("This is how the user described the place. Anything in it that moves or acts (traffic, a "
                              "bus pulling in, a crowd walking) belongs in the film too: give it cast members and "
                              "actions, using the scene object it stands for (replaces) when one is on the stage.")
    if current:
        user["current_script"] = current
        user["note"] = ("The directions are a correction to the current script. Change only what they ask for and "
                        "whatever has to change with it (timing, shots); keep everything else exactly as it is.")
        if focus and focus.get("time") is not None:
            t = float(focus["time"])
            shot = focus.get("shot")
            user["note"] += (f" The user paused the film at {t:.1f} s" + (f" (shot {int(shot) + 1})" if shot is not None else "")
                             + " and wrote this about what they saw there.")
    return [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(user)}]
