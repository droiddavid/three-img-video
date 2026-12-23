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


def _on_lane(objects: list[dict], x: float, z: float):
    for r in (o for o in objects if o.get("kind") == "road"):
        lx, lz = streets.to_local(r, x, z)
        if abs(lx) <= r["size"][0] / 2 and abs(lz) <= r["size"][2] / 2:
            lay = streets.layout(r)
            lane = min(lay["lanes"], key=lambda l: abs(l["x"] - lx))
            if abs(lane["x"] - lx) < 1.6:
                return r, lane, lz
    return None


def move_vehicles(script: Script, objects: list[dict], text: str, seconds: float) -> Script:
    """Vehicles the user's words say move (in the place or in the story) but that have no action get one: along
    their lane if they are on a road, else straight ahead, at the pace the words give (crawling traffic is slow).
    Other vehicles queued in the same lane move with them, so nothing drives through anything."""
    by_id = {str(o.get("id")): o for o in objects}
    acting = {x.actor for x in script.actions}
    actors = list(script.actors)
    actions = list(script.actions)
    taken = {a.replaces for a in actors if a.replaces}
    notes = list(script.notes)
    sents = _sentences(text)

    # a vehicle standing in for a scene object faces the way that object does
    for i, a in enumerate(actors):
        o = by_id.get(a.replaces or "")
        if a.kind == "vehicle" and o is not None:
            actors[i] = a.model_copy(update={"facing": _facing(float((o.get("rotation") or [0, 0, 0])[1] or 0)),
                                             "start": [float(o["position"][0]), float(o["position"][2])]})

    for a in list(actors):
        if a.kind != "vehicle" or a.id in acting:
            continue
        words = _words(a)
        said = [s for s in sents if words & _vehicle_words(s.lower()) and _MOVES.search(s)]
        if not said:
            continue
        joined = " ".join(said)
        speed = "slow" if _SLOW.search(joined) else "fast" if _FAST.search(joined) else "normal"
        v = DRIVE * VPACE[speed]
        x, z = a.start
        heading = math.radians(a.facing)
        dx, dz = math.sin(heading), -math.cos(heading)
        dist = v * max(3.0, seconds - 2.0)
        lane = _on_lane(objects, x, z)
        if lane:
            r, ln, lz = lane
            room = r["size"][2] / 2 - 2.0 - lz * ln["dir"]
            dist = max(0.0, min(dist, room))
            ex, ez = streets.to_world(r, ln["x"], lz + ln["dir"] * dist)
            fx, fz = streets.to_world(r, ln["x"], lz)
            dx, dz = ex - fx, ez - fz
            n = math.hypot(dx, dz) or 1
            dx, dz = dx / n, dz / n
        if dist < 0.5:
            continue
        actions.append(Action(actor=a.id, type="drive_to", at=[round(x + dx * dist, 2), round(z + dz * dist, 2)],
                              start=0.0, speed=speed))
        acting.add(a.id)
        how = {"slow": " slowly", "fast": " fast"}.get(speed, "")
        notes.append(f"'{a.id}' had no move, so it now drives{how}, as your words say.")

        # the queue it is in moves with it
        if not lane:
            continue
        r, ln, lz = lane
        for o in objects:
            oid = str(o.get("id"))
            if oid in taken or oid == a.replaces or o.get("kind") == "road":
                continue
            if not (o.get("kind") == "vehicle" or _vehicle_words(f"{o.get('label') or ''} {oid}".lower())):
                continue
            if _PARKED.search(f"{o.get('label') or ''} {oid}".replace("_", " ")):
                continue
            hit = _on_lane(objects, o["position"][0], o["position"][2])
            if not hit or hit[0] is not r or abs(hit[1]["x"] - ln["x"]) > 0.01:
                continue
            if int(o.get("repeat_count") or 1) > 1:
                continue  # a row drawn as one object cannot be moved car by car
            cid = re.sub(r"[^a-z0-9_]", "_", oid.lower())[:24] or f"car_{len(actors)}"
            while any(x.id == cid for x in actors):
                cid = (cid[:20] + f"_{len(actors)}")[:24]
            size = [float(s) for s in (o.get("size") or [1.85, 1.5, 4.5])]
            actors.append(Actor(id=cid, name="", kind="vehicle", replaces=oid,
                                description=o.get("label") or "a car in the traffic",
                                size=[min(size[0], size[2]), size[1], max(size[0], size[2])],
                                start=[float(o["position"][0]), float(o["position"][2])],
                                facing=_facing(float((o.get("rotation") or [0, 0, 0])[1] or 0))))
            taken.add(oid)
            ox, oz = float(o["position"][0]), float(o["position"][2])
            actions.append(Action(actor=cid, type="drive_to", at=[round(ox + dx * dist, 2), round(oz + dz * dist, 2)],
                                  start=0.0, speed=speed))
            acting.add(cid)
    if len(actions) == len(script.actions) and actors == script.actors:
        return script
    return script.model_copy(update={"actors": actors[:16], "actions": actions, "notes": notes})


def repair(script: Script, objects: list[dict], text: str, seconds: float) -> Script:
    script = drop_doubles(script)
    script = move_vehicles(script, objects, text, seconds)
    script = repair_shots(script)
    return shot_subjects(script)
