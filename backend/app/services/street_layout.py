"""Roads and the vehicles on them, for any street the user describes.

The road layout here mirrors frontend/src/three/street.ts (roadLayout): a road runs along its local z, its driving
lanes are split half each way (unless one-way), parked-car lanes sit on the outside, and sidewalks take
the rest of the width. The language model often gets the details wrong (lane counts left out, a parked bus in the
traffic lane, cars inside each other, separate "sidewalk" strips laid across the road), so tidy_streets() repairs
those using only geometry and the user's own words. Nothing here knows about any particular street.
"""

from __future__ import annotations

import math
import re

LANE_W, PARK_W = 3.3, 2.4
MIN_SIDEWALK = 1.5
GAP = 0.8  # metres between vehicles queued in a lane

_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "single": 1, "double": 2}
_LANES = re.compile(r"\b(\d+|one|two|three|four|five|six|seven|eight|single|double)[\s-]+(?:(?:active|driving|traffic|travel|"
                    r"moving|car|vehicle|through)[\s-]+)?lanes?\b", re.I)
_EACH_WAY = re.compile(r"\b(\d+|one|two|three|four)\s+(?:lanes?\s+)?(?:each|in each|either)\s+(?:way|direction)\b", re.I)
_PARKING = re.compile(r"\bpark(ed|ing)\b", re.I)
_ONE_WAY = re.compile(r"\bone[\s-]?way\b", re.I)
_LEFT = re.compile(r"\b(drive|drives|driving|traffic keeps?)\s+on\s+the\s+left\b|\bleft[\s-]hand\s+traffic\b", re.I)
# separate strips the road already draws itself
_ROAD_PART = re.compile(r"\b(side ?walks?|pavements?|curbs?|kerbs?|parking|lanes?|road ?surface|asphalt|tarmac|carriageway|"
                        r"median|gutter)\b", re.I)
_PARKED = re.compile(r"\bpark(ed|ing)?\b", re.I)
_FLAT = {"road", "terrain", "path", "plane", "floor", "rug", "water", "forest", "mesh"}


def _rot(o: dict) -> float:
    r = o.get("rotation") or [0, 0, 0]
    return math.radians(float(r[1] if len(r) > 1 and r[1] is not None else 0))


def to_world(o: dict, lx: float, lz: float) -> tuple[float, float]:
    a = _rot(o)
    p = o.get("position") or [0, 0, 0]
    return p[0] + lx * math.cos(a) + lz * math.sin(a), p[2] - lx * math.sin(a) + lz * math.cos(a)


def to_local(o: dict, x: float, z: float) -> tuple[float, float]:
    a = _rot(o)
    p = o.get("position") or [0, 0, 0]
    dx, dz = x - p[0], z - p[2]
    return dx * math.cos(a) - dz * math.sin(a), dx * math.sin(a) + dz * math.cos(a)


def layout(o: dict) -> dict:
    """half: half width of the carriageway; lanes: [{x (local), dir (+1/-1 along local z), parked}] left to right."""
    style = str(o.get("style") or "").lower()
    try:
        n = max(1, min(10, round(float(o.get("count") or 2))))
    except (TypeError, ValueError):
        n = 2
    one_way = ("one" in style and "way" in style) or n == 1
    parking = "park" in style
    left_hand = "left" in style
    half = (n * LANE_W + (2 * PARK_W if parking else 0)) / 2

    def runs(x: float) -> int:
        return 1 if one_way else (1 if (x < 0) != left_hand else -1)

    lanes: list[dict] = []
    x = -half
    if parking:
        lanes.append({"x": x + PARK_W / 2, "parked": True})
        x += PARK_W
    for _ in range(n):
        lanes.append({"x": x + LANE_W / 2, "parked": False})
        x += LANE_W
    if parking:
        lanes.append({"x": x + PARK_W / 2, "parked": True})
    for l in lanes:
        l["dir"] = runs(l["x"] if abs(l["x"]) > 0.01 else -1)
    return {"half": half, "lanes": lanes, "count": n, "parking": parking}


def lanes_for_director(o: dict) -> list[dict]:
    """Each lane as a line on the floor (world x, z) from where its traffic starts to where it goes."""
    lay = layout(o)
    length = float(o["size"][2])
    out = []
    for l in lay["lanes"]:
        d = l["dir"]
        same = sorted((m["x"] for m in lay["lanes"] if not m["parked"] and m["dir"] == d), key=lambda c: c * d)
        # driving towards d (local z), the driver's right is local -x*d: the lowest x*d is the right lane
        if l["parked"]:
            name = "parking lane"
        elif len(same) > 1:
            name = "right lane" if l["x"] == same[0] else "left lane" if l["x"] == same[-1] else "middle lane"
        else:
            name = "lane"
        a, b = (-length / 2, length / 2) if d > 0 else (length / 2, -length / 2)
        fx, fz = to_world(o, l["x"], a)
        tx, tz = to_world(o, l["x"], b)
        out.append({"lane": f"{name} ({'parked cars' if l['parked'] else 'traffic'})",
                    "from": [round(fx, 2), round(fz, 2)], "to": [round(tx, 2), round(tz, 2)]})
    return out


def _num(s: str) -> int:
    return int(s) if s.isdigit() else _NUM.get(s.lower(), 0)


def lanes_from_words(text: str) -> tuple[int | None, bool, bool, bool]:
    """(driving lanes, parking lanes, one way, left-hand traffic) as the user's words say, None when not said."""
    n = None
    m = _EACH_WAY.search(text)
    if m and _num(m.group(1)):
        n = 2 * _num(m.group(1))
    else:
        for m in _LANES.finditer(text):
            before = text[max(0, m.start() - 25):m.start()].lower()
            if "park" in m.group(0).lower() or "park" in before[-12:]:
                continue
            if _num(m.group(1)):
                n = _num(m.group(1))
                break
    return n, bool(_PARKING.search(text)), bool(_ONE_WAY.search(text)), bool(_LEFT.search(text))


def _vehicle_like(o: dict) -> bool:
    from app.models.director import _vehicle_words  # one list of vehicle words for the whole app

    return o.get("kind") == "vehicle" or bool(_vehicle_words(f"{o.get('label') or ''} {o.get('id') or ''}".lower()))


def tidy_streets(objects: list[dict], text: str) -> tuple[list[dict], list[str]]:
    """Repairs roads and vehicles in a designed scene (dicts as in SceneObject.model_dump()). Returns the objects and
    plain notes on what was changed."""
    roads = [o for o in objects if o.get("kind") == "road"]
    if not roads:
        return objects, []
    notes: list[str] = []
    n, parking, one_way, left = lanes_from_words(text)
    for r in roads:
        style = str(r.get("style") or "").lower()
        if r.get("count") in (None, 0) and n:
            r["count"] = n
        if parking and "park" not in style:
            style += " parking"
        if one_way and "one" not in style:
            style += " one_way"
        if left and "left" not in style:
            style += " left_hand"
        r["style"] = style.strip() or None
        lay = layout(r)
        need = 2 * lay["half"] + 2 * MIN_SIDEWALK
        if float(r["size"][0]) < need:
            r["size"][0] = 2 * lay["half"] + 2 * 3.0
        r["position"][1] = 0.0

    def on_road(o: dict, pad: float = 0.0) -> dict | None:
        p = o.get("position") or [0, 0, 0]
        for r in roads:
            lx, lz = to_local(r, p[0], p[2])
            if abs(lx) <= r["size"][0] / 2 + pad and abs(lz) <= r["size"][2] / 2 + pad:
                return r
        return None

    # strips the road draws itself (sidewalks, parking strips, lane planes) would lie across or on top of it
    kept = []
    for o in objects:
        if o.get("kind") in ("path", "plane", "floor", "box", "rug") and o.get("kind") != "road" and \
                _ROAD_PART.search(f"{o.get('label') or ''} {o.get('id') or ''}".replace("_", " ")) and \
                float((o.get("size") or [1, 1, 1])[1]) <= 0.4 and on_road(o, 1.0):
            notes.append(f"Left out '{o.get('label') or o.get('id')}': the road already has it.")
            continue
        kept.append(o)
    objects = kept

    # things that stand on the street side (a bus stop, a bench, a lamp, a kiosk) go on the sidewalk, not in traffic
    for o in objects:
        if o.get("kind") in _FLAT or _vehicle_like(o) or float((o.get("size") or [1, 1, 1])[1]) < 0.3:
            continue
        r = on_road(o)
        if r is None:
            continue
        lay = layout(r)
        p = o["position"]
        lx, lz = to_local(r, p[0], p[2])
        if abs(lx) >= lay["half"]:
            continue
        side = 1 if lx >= 0 else -1
        walk = max(MIN_SIDEWALK, (float(r["size"][0]) - 2 * lay["half"]) / 2)
        depth = min(float(o["size"][0]), float(o["size"][2]))
        nx = side * (lay["half"] + max(walk / 2, min(walk - 0.2, 0.6 + depth / 2)))
        x, z = to_world(r, nx, lz)
        p[0], p[2] = round(x, 3), round(z, 3)
        if o.get("kind") == "shelter":  # its open side faces the road
            a = _rot(r)
            rot = list(o.get("rotation") or [0, 0, 0])
            rot[1] = round(math.degrees(math.atan2(-side * math.cos(a), side * math.sin(a))), 2)
            o["rotation"] = rot
        notes.append(f"Moved '{o.get('label') or o.get('id')}' out of the traffic onto the sidewalk.")

    # vehicles on a road: into the nearest lane of their kind, facing the way that lane's traffic goes
    queues: dict[tuple[str, float], list[dict]] = {}
    for o in objects:
        if not _vehicle_like(o):
            continue
        r = on_road(o)
        if r is None:
            continue
        lay = layout(r)
        p = o["position"]
        lx, lz = to_local(r, p[0], p[2])
        parked = bool(_PARKED.search(f"{o.get('label') or ''} {o.get('id') or ''}".replace("_", " ")))
        choice = [l for l in lay["lanes"] if l["parked"] == (parked and lay["parking"])] or lay["lanes"]
        lane = min(choice, key=lambda l: abs(l["x"] - lx))
        if abs(lane["x"] - lx) > 0.05:
            x, z = to_world(r, lane["x"], lz)
            p[0], p[2] = round(x, 3), round(z, 3)
        size = o.get("size") or [1.85, 1.5, 4.5]
        if size[0] > size[2]:  # given as [length, h, width]: the long side runs along the lane
            o["size"] = [size[2], size[1], size[0]]
        yaw = math.degrees(_rot(r)) + (0 if lane["dir"] > 0 else 180)
        rot = list(o.get("rotation") or [0, 0, 0])
        rot[1] = round(((yaw + 180) % 360) - 180, 2)
        o["rotation"] = rot
        p[1] = 0.0
        queues.setdefault((r["id"], lane["x"]), []).append(o)

    # vehicles in one lane don't stand inside each other: queue them, bumper to bumper at the least
    for (rid, _x), cars in queues.items():
        r = next(x for x in roads if x["id"] == rid)
        lane_dir = 1 if abs(((cars[0]["rotation"][1] - math.degrees(_rot(r))) + 180) % 360 - 180) < 90 else -1
        cars.sort(key=lambda o: to_local(r, o["position"][0], o["position"][2])[1] * lane_dir, reverse=True)
        front = None  # the back end of the vehicle ahead, along the travel direction
        for o in cars:
            lx, lz = to_local(r, o["position"][0], o["position"][2])
            along = lz * lane_dir
            half_len = float(o["size"][2]) / 2
            reps = int(o.get("repeat_count") or 1)
            if front is not None and along + half_len > front - GAP:
                along = front - GAP - half_len
                x, z = to_world(r, lx, along * lane_dir)
                o["position"][0], o["position"][2] = round(x, 3), round(z, 3)
            step = (o.get("repeat_step") or [0, 0, 0])[2] if reps > 1 else 0
            front = along - half_len - max(0, reps - 1) * abs(float(step or 0))
    return objects, notes


def crossings(o: dict, roads: list[dict]) -> list[tuple[float, float, dict]]:
    """Where other roads cross this one, as stretches of its local z (their carriageway). Mirrors street.ts."""
    a = _rot(o)
    out = []
    lay_o = layout(o)
    side_o = max(MIN_SIDEWALK, (float(o["size"][0]) - 2 * lay_o["half"]) / 2)
    for r in roads:
        if r is o or r.get("id") == o.get("id"):
            continue
        b = _rot(r)
        sin = abs(math.sin(b - a))
        if sin < 0.35:
            continue
        ux, uz, vx, vz = math.sin(a), math.cos(a), math.sin(b), math.cos(b)
        dx, dz = r["position"][0] - o["position"][0], r["position"][2] - o["position"][2]
        den = ux * vz - uz * vx
        t = (dx * vz - dz * vx) / den
        s_ = (dx * uz - dz * ux) / den
        if abs(s_) > float(r["size"][2]) / 2 + lay_o["half"] + side_o or abs(t) > float(o["size"][2]) / 2 + 1:
            continue
        w = layout(r)["half"] / sin
        out.append((t - w, t + w, r))
    return sorted(out, key=lambda g: g[0])


def spots(objects: list[dict]) -> list[dict]:
    """Named places that are not one object: where roads cross ("intersection", "intersection_2"...)."""
    roads = [o for o in objects if o.get("kind") == "road"]
    out: list[dict] = []
    for i, o in enumerate(roads):
        for r in roads[i + 1:]:
            gaps = crossings(o, [r])
            if not gaps:
                continue
            t = (gaps[0][0] + gaps[0][1]) / 2
            x, z = to_world(o, 0.0, t)
            n = len(out) + 1
            out.append({"id": "intersection" if n == 1 else f"intersection_{n}",
                        "what": f"the intersection of {o.get('label') or o.get('id')} and {r.get('label') or r.get('id')}",
                        "x": round(x, 2), "z": round(z, 2)})
    return out
