"""Things the user's text says are in the scene but the photo doesn't show (out of frame, hidden, or simply not
found), placed on the measured ground where the text says they are. General for any scene: the language model
names the things and where they are in words (left/right, near/far, on the ground or a raised level such as a
sidewalk or stage); the measured ground decides the actual spot, and nothing overlaps what was measured.

World frame (from the photo worker): camera at x = 0, z = 0, looking along -z; +x is to the right; y is up."""
from __future__ import annotations

import random

NOT_SOLID = ("floor", "wall", "ceiling", "background")


def _box(o: dict) -> tuple[float, float, float, float]:
    x, _, z = o["position"]
    w, _, d = o["size"]
    return x - w / 2, x + w / 2, z - d / 2, z + d / 2


def _overlaps(a, b, gap: float) -> bool:
    return not (a[1] + gap <= b[0] or b[1] + gap <= a[0] or a[3] + gap <= b[2] or b[3] + gap <= a[2])


def _span(lo: float, hi: float, where: str, near_is_high: bool) -> tuple[float, float]:
    """The part of [lo, hi] meant by left/right/middle or near/far/middle."""
    w = hi - lo
    if where in ("left", "far" if near_is_high else "near"):
        return lo, lo + 0.35 * w
    if where in ("right", "near" if near_is_high else "far"):
        return hi - 0.35 * w, hi
    if where == "middle":
        return lo + 0.35 * w, hi - 0.35 * w
    return lo, hi


def _fit(span: tuple[float, float], size: float, lo: float, hi: float) -> tuple[float, float]:
    """Widen a span that is narrower than the object, staying on the sheet."""
    a, b = span
    if b - a >= size:
        return a, b
    c = min(max((a + b) / 2, lo + size / 2), hi - size / 2)
    return c - size / 2, c + size / 2


def place_additions(objects: list[dict], additions: list[dict], seed: int = 0) -> tuple[list[dict], list[str]]:
    """additions: [{label, shape, size [w,h,d], count, side, distance, surface}]. Returns (new objects, notes)."""
    rng = random.Random(seed)
    floors = [o for o in objects if o.get("label") == "floor" and o.get("size")]
    if not floors:
        return [], ["Nothing from the text was added: no ground was measured."]
    main = next((o for o in floors if o["id"] == "floor"), floors[0])
    raised = [o for o in floors if o is not main]
    taken = [_box(o) for o in objects if o.get("label") not in NOT_SOLID and o.get("size")]
    out: list[dict] = []
    notes: list[str] = []
    used_ids = {o["id"] for o in objects}
    for add in additions[:8]:
        label = " ".join(str(add.get("label", "")).lower().split())[:30]
        try:
            w, h, d = (max(0.05, min(60.0, float(x))) for x in add.get("size", [])[:3])
        except (TypeError, ValueError):
            continue
        if not label:
            continue
        count = max(1, min(10, int(add.get("count") or 1)))
        side, dist = str(add.get("side") or "any"), str(add.get("distance") or "any")
        # which ground: a raised level on the asked side if the text wants one (or any level there), else the ground
        sheets = [main]
        if add.get("surface") == "raised" and raised:
            def on_side(o):
                x = o["position"][0]
                return side not in ("left", "right") or (x < 0) == (side == "left")
            sheets = [o for o in raised if on_side(o)] or raised
        placed = 0
        for sheet in sheets:
            x0, x1, z0, z1 = _box(sheet)
            strict = (_fit(_span(x0, x1, side, near_is_high=False), w, x0, x1),
                      _fit(_span(z0, z1, dist, near_is_high=True), d, z0, z1))  # z near 0 = near the camera
            # looser: just the camera's left or right half, and the nearer or further half
            loose_x = {"left": (x0, min(x1, 0.0)), "right": (max(x0, 0.0), x1)}.get(side, (x0, x1))
            zm = (z0 + z1) / 2
            loose_z = {"far": (z0, zm), "near": (zm, z1)}.get(dist, (z0, z1))
            loose = (_fit(loose_x, w, x0, x1), _fit(loose_z, d, z0, z1))
            for attempt in range(800):
                (sx0, sx1), (sz0, sz1) = strict if attempt < 400 else loose
                if placed >= count:
                    break
                cx = rng.uniform(sx0 + w / 2, max(sx0 + w / 2, sx1 - w / 2))
                cz = rng.uniform(sz0 + d / 2, max(sz0 + d / 2, sz1 - d / 2))
                box = (cx - w / 2, cx + w / 2, cz - d / 2, cz + d / 2)
                if box[0] < x0 or box[1] > x1 or box[2] < z0 or box[3] > z1:
                    continue
                if any(_overlaps(box, t, 0.3) for t in taken):
                    continue
                if sheet is main and any(_overlaps(box, _box(r), 0.2) for r in raised):
                    continue  # on the ground, not half inside a sidewalk or stage
                taken.append(box)
                base = label.replace(" ", "_")
                oid, k = base, 2
                while oid in used_ids:
                    oid, k = f"{base}_{k}", k + 1
                used_ids.add(oid)
                out.append({"id": oid, "kind": add.get("shape") or "box", "label": label, "group": "from your text",
                            "position": [round(cx, 3), round(float(sheet["position"][1]), 3), round(cz, 3)],
                            "rotation": [0, 0, 0], "size": [round(w, 3), round(h, 3), round(d, 3)],
                            "color": add.get("color") or "#8a8f98"})
                placed += 1
            if placed >= count:
                break
        if placed < count:
            notes.append(f"Only {placed} of {count} {label} from your text fitted on the measured ground.")
    return out, notes
