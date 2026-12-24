"""Repairs a script the language model wrote, for any story and any stage.

Small local models often return a script that is almost right: a shot with no length (so it never appears on
screen), the same people cast twice under new ids after a correction, a vehicle the user said moves that has no
action, or traffic that a moving vehicle would drive straight through. These repairs use only the script, the
stage geometry and the user's own words.
"""

from __future__ import annotations

import math
import re
import statistics

from app.models.director import VEHICLE_WORDS, Action, Actor, Script, ShotSpec, _vehicle_words
from app.services import street_layout as streets
from app.services.street_layout import GAP

DRIVE = 9.0  # m/s, as frontend/src/director/motion.ts
VPACE = {"slow": 0.25, "normal": 1.0, "fast": 1.6}
_MOVES = re.compile(r"\b(mov(e|es|ing)|driv(e|es|ing)|drove|crawl(s|ing)?|creep(s|ing)?|inch(es|ing)?|roll(s|ing)?|"
                    r"pull(s|ing)?\s+(away|out|off|in|up)|travel(s|ling|ing)?|head(s|ing)?|speed(s|ing)?|cruis(e|es|ing)|"
                    r"comes?|coming|approach(es|ing)?|go(es|ing)?|leav(e|es|ing)|arriv(e|es|ing))\b", re.I)
_SLOW = re.compile(r"\b(slow(ly)?|crawl\w*|creep\w*|inch\w*|jam\w*|bumper|boxed|gridlock\w*|congest\w*|traffic|queue\w*|"
                   r"stop[\s-]and[\s-]go)\b", re.I)
_FAST = re.compile(r"\b(fast|quick(ly)?|speed\w*|rac(e|es|ing)|rush\w*|zoom\w*|tear(s|ing)?)\b", re.I)
_PARKED = re.compile(r"\bpark(ed|ing)?\b", re.I)


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?\n])\s*", text or "") if s.strip()]


def _words(a: Actor) -> set[str]:
    return _vehicle_words(f"{a.id} {a.name} {a.description}".replace("_", " ").lower())


# ----------------------------------------------------------------------------------------------------- shots

def repair_shots(script: Script) -> Script:
    """Shots in the order written, each a real length: a shot with no length (or starting before the one before it
    ends) is given the usual shot length and the list is laid end to end. The stage scales the times to the action."""
    shots = list(script.shots)
    if not shots:
        return script
    bad = any((s.end is not None and s.end <= s.start) for s in shots) or \
        any(b.start <= a.start for a, b in zip(shots, shots[1:]))
    if not bad:
        return script
    lengths = [s.end - s.start for s in shots if s.end is not None and s.end > s.start]
    usual = statistics.median(lengths) if lengths else 3.0
    t, out = 0.0, []
    for s in shots:
        n = s.end - s.start if s.end is not None and s.end > s.start else usual
        out.append(s.model_copy(update={"start": round(t, 3), "end": round(t + n, 3)}))
        t += n
    return script.model_copy(update={"shots": out})


def shot_subjects(script: Script) -> Script:
    """A shot whose description names exactly one cast member is about that cast member."""
    def named(a: Actor, beat: str) -> bool:
        b = beat.lower().replace("_", " ")
        keys = {a.id.lower().replace("_", " ")} | ({a.name.lower()} if a.name.strip() else set())
        if any(re.search(rf"\b{re.escape(k)}\b", b) for k in keys if len(k) > 1):
            return True
        # one-letter ids are names only as capitals on their own ("Runner A"), never the word "a"
        if len(a.id) == 1 and re.search(rf"(?<![\w'])({re.escape(a.id.upper())})(?![\w'])", beat):
            return True
        return a.kind == "vehicle" and bool(_words(a) & _vehicle_words(b))

    out = []
    for s in script.shots:
        if not s.subject:
            hits = [a.id for a in script.actors if named(a, s.beat)]
            if len(hits) == 1:
                s = s.model_copy(update={"subject": hits[0]})
        out.append(s)
    return script.model_copy(update={"shots": out})


# ------------------------------------------------------------------------------------------------------ cast

def drop_doubles(script: Script) -> Script:
    """The same person cast twice (an idle copy under another id, often after a correction): keep the one that acts."""
    acting = {x.actor for x in script.actions}
    seen: dict[tuple, str] = {}
    for a in script.actors:
        if a.id in acting:
            seen.setdefault((a.kind, a.description.strip().lower()), a.id)
    keep, notes = [], list(script.notes)
    for a in script.actors:
        key = (a.kind, a.description.strip().lower())
        if a.id not in acting and a.description.strip() and key in seen and seen[key] != a.id:
            notes.append(f"'{a.id}' was the same as '{seen[key]}', so it was cast once.")
            continue
        keep.append(a)
    if len(keep) == len(script.actors):
        return script
    gone = {a.id for a in script.actors} - {a.id for a in keep}
    shots = [s.model_copy(update={"subject": seen.get(next(((a.kind, a.description.strip().lower()) for a in script.actors
                                                            if a.id == s.subject), None), None)})
             if s.subject in gone else s for s in script.shots]
    return script.model_copy(update={"actors": keep, "shots": shots, "notes": notes})


def _facing(rot_y_deg: float) -> float:
    """A scene object's front is its local +z turned by rotation y; an actor's facing 0 is towards -z."""
    return (180.0 - rot_y_deg) % 360.0


def _on_lane(objects: list[dict], x: float, z: float, loose: bool = False):
    """(road, lane, position along the road) for a point in a lane; loose: anywhere on a road's carriageway."""
    for r in (o for o in objects if o.get("kind") == "road"):
        lx, lz = streets.to_local(r, x, z)
        if abs(lx) <= r["size"][0] / 2 and abs(lz) <= r["size"][2] / 2:
            lay = streets.layout(r)
            lane = min(lay["lanes"], key=lambda l: abs(l["x"] - lx))
            if abs(lane["x"] - lx) < 1.6 or (loose and abs(lx) <= lay["half"]):
                return r, lane, lz
    return None


CAR = [1.85, 1.5, 4.5]


def _is_vehicle_obj(o: dict | None) -> bool:
    return bool(o) and (o.get("kind") == "vehicle" or bool(_vehicle_words(f"{o.get('label') or ''} {o.get('id') or ''}".lower())))


def _length(a: Actor) -> float:
    return float(max((a.size or CAR)[0], (a.size or CAR)[2]))


def move_vehicles(script: Script, objects: list[dict], text: str, seconds: float) -> Script:
    """Vehicles the user's words say move (in the place or in the story) but that only wait get a drive: along their
    lane if they are on a road, else straight ahead, at the pace the words give (crawling traffic is slow). Cast
    vehicles the model dropped anywhere go into the nearest lane, behind what is already there. Whatever is queued
    in a mover's lane moves with it, so nothing drives through anything."""
    by_id = {str(o.get("id")): o for o in objects}
    actors = list(script.actors)
    notes = list(script.notes)
    sents = _sentences(text)
    idle = {a.id for a in actors if a.kind == "vehicle"} - {x.actor for x in script.actions if x.type != "wait"}
    # waiting is all an idle vehicle does: those waits go if it gets a drive
    actions = list(script.actions)

    # a vehicle stands in for a vehicle (never a road or a shelter), and faces the way it does
    for i, a in enumerate(actors):
        if a.kind != "vehicle" or not a.replaces:
            continue
        o = by_id.get(a.replaces)
        if not _is_vehicle_obj(o):
            actors[i] = a.model_copy(update={"replaces": None})
            continue
        w, h, l = (float(v) for v in (o.get("size") or CAR))
        actors[i] = a.model_copy(update={"facing": _facing(float((o.get("rotation") or [0, 0, 0])[1] or 0)),
                                         "start": [float(o["position"][0]), float(o["position"][2])],
                                         "size": [min(w, l), h, max(w, l)], "enters_from": None})

    # cast vehicles put down anywhere on a road: into the nearest traffic lane, queued behind what is there
    def lane_spans(r: dict, x: float, skip: str) -> list[tuple[float, float]]:
        out = []
        for o in objects:
            if not _is_vehicle_obj(o) or str(o.get("id")) == skip:
                continue
            hit = _on_lane(objects, o["position"][0], o["position"][2])
            if hit and hit[0] is r and abs(hit[1]["x"] - x) < 0.01:
                half = max(o["size"][0], o["size"][2]) / 2
                out.append((hit[2] - half, hit[2] + half))
        for b in actors:
            if b.kind == "vehicle" and b.id != skip and not b.replaces:
                hit = _on_lane(objects, b.start[0], b.start[1])
                if hit and hit[0] is r and abs(hit[1]["x"] - x) < 0.01:
                    out.append((hit[2] - _length(b) / 2, hit[2] + _length(b) / 2))
        return out

    for i, a in enumerate(actors):
        if a.kind != "vehicle" or a.replaces:
            continue
        hit = _on_lane(objects, a.start[0], a.start[1], loose=True)
        if not hit:
            continue
        r, _ln, lz = hit
        lay = streets.layout(r)
        lx = streets.to_local(r, a.start[0], a.start[1])[0]
        ln = min((l for l in lay["lanes"] if not l["parked"]), key=lambda l: abs(l["x"] - lx))
        half = _length(a) / 2
        taken_spans = lane_spans(r, ln["x"], a.id)
        for _ in range(40):  # step back against the traffic until there is room
            if all(lz + half + GAP <= s0 or lz - half - GAP >= s1 for s0, s1 in taken_spans):
                break
            lz -= ln["dir"] * (half + 1.0)
        x, z = streets.to_world(r, ln["x"], lz)
        yaw = math.degrees(streets._rot(r)) + (0 if ln["dir"] > 0 else 180)
        actors[i] = a.model_copy(update={"start": [round(x, 2), round(z, 2)], "facing": _facing(yaw), "enters_from": None})

    by_actor = {a.id: a for a in actors}
    taken = {a.replaces for a in actors if a.replaces}
    movers: list[tuple[Actor, str, float, float, float, tuple | None]] = []
    for a in actors:
        if a.kind != "vehicle" or a.id not in idle:
            continue
        words = _words(a)
        said = [s for s in sents if words & _vehicle_words(s.lower()) and _MOVES.search(s)]
        if not said:
            continue
        joined = " ".join(said)
        speed = "slow" if _SLOW.search(joined) else "fast" if _FAST.search(joined) else "normal"
        dist = DRIVE * VPACE[speed] * max(3.0, seconds - 2.0)
        heading = math.radians(a.facing)
        dx, dz = math.sin(heading), -math.cos(heading)
        lane = _on_lane(objects, a.start[0], a.start[1])
        if lane:
            r, ln, lz = lane
            dist = max(0.0, min(dist, r["size"][2] / 2 - 2.0 - lz * ln["dir"]))
            ex, ez = streets.to_world(r, ln["x"], lz + ln["dir"])
            fx, fz = streets.to_world(r, ln["x"], lz)
            dx, dz = ex - fx, ez - fz
        if dist < 0.5:
            continue
        movers.append((a, speed, dist, dx, dz, lane))

    def drive(actor_id: str, x: float, z: float, speed: str, dist: float, dx: float, dz: float):
        nonlocal actions
        actions = [x_ for x_ in actions if not (x_.actor == actor_id and x_.type == "wait")]
        actions.append(Action(actor=actor_id, type="drive_to", at=[round(x + dx * dist, 2), round(z + dz * dist, 2)],
                              start=0.0, speed=speed))
        idle.discard(actor_id)

    for a, speed, dist, dx, dz, lane in movers:
        drive(a.id, a.start[0], a.start[1], speed, dist, dx, dz)
        if lane and speed == "slow":
            # boxed in by traffic: cast traffic that only waits queues in its lane, ahead and behind, bumper to bumper
            r, ln, lz = lane
            ahead = behind = _length(a) / 2
            k = 0
            for b in list(by_actor.values()):
                if b.kind != "vehicle" or b.id not in idle or b.replaces or b.id == a.id:
                    continue
                if _PARKED.search(f"{b.id} {b.description}".replace("_", " ")):
                    continue
                half = _length(b) / 2
                if k % 2 == 0:
                    pos = lz + ln["dir"] * (ahead + GAP + half)
                    ahead += GAP + 2 * half
                else:
                    pos = lz - ln["dir"] * (behind + GAP + half)
                    behind += GAP + 2 * half
                k += 1
                x, z = streets.to_world(r, ln["x"], pos)
                yaw = math.degrees(streets._rot(r)) + (0 if ln["dir"] > 0 else 180)
                b = b.model_copy(update={"start": [round(x, 2), round(z, 2)], "facing": _facing(yaw), "enters_from": None})
                by_actor[b.id] = b
                actors = [b if x_.id == b.id else x_ for x_ in actors]
        how = {"slow": " slowly", "fast": " fast"}.get(speed, "")
        notes.append(f"'{a.id}' only waited, so it now drives{how}, as your words say.")
        if not lane:
            continue
        r, ln, _lz = lane
        # the queue it is in moves with it: cast vehicles that only wait, and the place's own vehicles
        for b in list(by_actor.values()):
            if b.kind == "vehicle" and b.id in idle:
                hit = _on_lane(objects, b.start[0], b.start[1])
                if hit and hit[0] is r and abs(hit[1]["x"] - ln["x"]) < 0.01:
                    drive(b.id, b.start[0], b.start[1], speed, dist, dx, dz)
        for o in objects:
            oid = str(o.get("id"))
            if oid in taken or not _is_vehicle_obj(o) or int(o.get("repeat_count") or 1) > 1:
                continue
            if _PARKED.search(f"{o.get('label') or ''} {oid}".replace("_", " ")):
                continue
            hit = _on_lane(objects, o["position"][0], o["position"][2])
            if not hit or hit[0] is not r or abs(hit[1]["x"] - ln["x"]) > 0.01:
                continue
            cid = re.sub(r"[^a-z0-9_]", "_", oid.lower())[:24] or f"car_{len(actors)}"
            while any(x.id == cid for x in actors):
                cid = (cid[:20] + f"_{len(actors)}")[:24]
            size = [float(v) for v in (o.get("size") or CAR)]
            actors.append(Actor(id=cid, name="", kind="vehicle", replaces=oid,
                                description=o.get("label") or "a car in the traffic",
                                size=[min(size[0], size[2]), size[1], max(size[0], size[2])],
                                start=[float(o["position"][0]), float(o["position"][2])],
                                facing=_facing(float((o.get("rotation") or [0, 0, 0])[1] or 0))))
            taken.add(oid)
            drive(cid, float(o["position"][0]), float(o["position"][2]), speed, dist, dx, dz)
    if actions == script.actions and actors == script.actors:
        return script
    return script.model_copy(update={"actors": actors[:16], "actions": actions, "notes": notes})


def repair(script: Script, objects: list[dict], text: str, seconds: float) -> Script:
    script = drop_doubles(script)
    script = move_vehicles(script, objects, text, seconds)
    script = repair_shots(script)
    return shot_subjects(script)
