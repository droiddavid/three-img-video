"""The shot list: plain lines for people ("0-3 s: wide shot, high angle...") and timed shot prompts for MiniMax H3
("[Shot 2] At 00:03.000, the shot cuts to..."), and how a film longer than one H3 clip is split into clips.

Clips are cut where the film cuts: a cut is a new camera angle anyway, so nothing has to carry across a join."""
from __future__ import annotations

import math

from app.models.director import DEFAULT_LENS

SIZE_WORDS = {
    "extreme_wide": "extreme wide shot", "wide": "wide shot", "full": "full shot (head to toe)",
    "medium": "medium shot (waist up)", "close_up": "close-up", "extreme_close_up": "extreme close-up",
}
ANGLE_WORDS = {"eye": "eye level", "high": "high angle", "low": "low angle", "overhead": "overhead, looking straight down",
               "ground": "ground level, looking up"}
MOVE_WORDS = {
    "static": "locked-off camera", "pan": "camera pans to follow", "track": "tracking shot alongside",
    "follow": "camera follows behind", "dolly_in": "slow push in", "dolly_out": "slow pull back",
    "crane_up": "camera cranes up", "crane_down": "camera cranes down", "orbit": "camera circles around",
    "handheld": "handheld camera",
}
SIDE_WORDS = {"front": "from the front", "left": "from the left side", "right": "from the right side",
              "behind": "from behind", "audience": ""}
H3_MAX_FRAMES = 362  # 5 + 17k


def names_of(script: dict) -> dict[str, str]:
    return {str(a.get("id")): (a.get("name") or str(a.get("id"))) for a in script.get("actors") or []}


def lens_of(shot: dict) -> int:
    return int(round(float(shot.get("lens") or DEFAULT_LENS.get(shot.get("size") or "wide", 35))))


def shot_words(shot: dict, names: dict[str, str]) -> str:
    """'wide shot, high angle, 24 mm lens, locked-off camera, on Runner A'."""
    size = shot.get("size") or "wide"
    bits = [SIZE_WORDS.get(size, size.replace("_", " ")), ANGLE_WORDS.get(shot.get("angle") or "eye", "eye level"),
            f"{lens_of(shot)} mm lens", MOVE_WORDS.get(shot.get("move") or "static", "")]
    side = SIDE_WORDS.get(shot.get("side") or "audience", "")
    subj = shot.get("subject")
    if subj:
        bits.append(f"on {names.get(subj, 'the ' + str(subj).replace('_', ' '))}" + (f" {side}" if side else ""))
    elif side:
        bits.append(side)
    return ", ".join(b for b in bits if b)


def resolved(script: dict, duration: float) -> list[dict]:
    """The shots with start and end times that tile [0, duration] (each ends where the next starts)."""
    shots = sorted([dict(s) for s in script.get("shots") or [] if isinstance(s, dict)], key=lambda s: float(s.get("start") or 0))
    if not shots:
        return [{"start": 0.0, "end": duration, "size": "wide", "angle": "eye", "move": "static", "side": "audience",
                 "beat": "", "subject": None}]
    shots[0]["start"] = 0.0
    out = []
    for i, s in enumerate(shots):
        t0 = min(float(s.get("start") or 0), duration)
        t1 = float(shots[i + 1].get("start") or 0) if i + 1 < len(shots) else duration
        t1 = min(duration, max(t0, t1))
        if t1 - t0 < 1e-3 and i + 1 < len(shots):
            continue  # an empty shot (two shots at the same time)
        out.append({**s, "start": round(t0, 3), "end": round(t1, 3)})
    return out


def fmt_s(t: float) -> str:
    return f"{t:.0f}" if abs(t - round(t)) < 0.05 else f"{t:.1f}"


def shot_list_lines(script: dict, duration: float) -> list[str]:
    """For people: '0-3 s: wide shot, high angle, 24 mm lens, locked-off camera. The bus pulls in.'"""
    names = names_of(script)
    return [f"{fmt_s(s['start'])}\u2013{fmt_s(s['end'])} s: {shot_words(s, names)}." + (f" {s['beat'].strip()}" if s.get("beat") else "")
            for s in resolved(script, duration)]


def stamp(t: float) -> str:
    """00:03.000"""
    m, s = divmod(max(0.0, t), 60)
    return f"{int(m):02d}:{s:06.3f}"


def segments(shots: list[dict], fps: float, total_frames: int, max_frames: int = H3_MAX_FRAMES) -> list[dict]:
    """Split the film into H3 clips of at most max_frames, cutting only at shot cuts when possible.
    Returns [{"f0", "f1", "shots": [{"shot": index, "f0", "f1"}]}] in frames (f1 exclusive)."""
    pieces = []  # (shot index, f0, f1): shots longer than one clip are split in equal parts
    for i, s in enumerate(shots):
        f0 = min(total_frames, round(float(s["start"]) * fps))
        f1 = total_frames if i == len(shots) - 1 else min(total_frames, round(float(s["end"]) * fps))
        if f1 <= f0:
            continue
        n = math.ceil((f1 - f0) / max_frames)
        step = math.ceil((f1 - f0) / n)
        for k in range(n):
            a, b = f0 + k * step, min(f1, f0 + (k + 1) * step)
            if b > a:
                pieces.append((i, a, b))
    out: list[dict] = []
    for i, a, b in pieces:
        if out and b - out[-1]["f0"] <= max_frames:
            out[-1]["f1"] = b
            out[-1]["shots"].append({"shot": i, "f0": a, "f1": b})
        else:
            out.append({"f0": a, "f1": b, "shots": [{"shot": i, "f0": a, "f1": b}]})
    return out


def h3_length(frames: int) -> int:
    """Smallest 5 + 17k that covers the frames (H3 makes only those lengths); the extra frames are cut off after."""
    return min(H3_MAX_FRAMES, 5 + 17 * max(0, math.ceil((frames - 5) / 17)))


def segment_prompt(seg: dict, shots: list[dict], names: dict[str, str], fps: float) -> str:
    """'[Shot 1] At 00:00.000, wide shot, ...: beat. [Shot 2] At 00:03.000, the shot cuts to a close-up, ...: beat.'
    Times are from the start of this clip."""
    lines = []
    prev_shot = None
    for n, p in enumerate(seg["shots"], 1):
        s = shots[p["shot"]]
        t = (p["f0"] - seg["f0"]) / fps
        words = shot_words(s, names)
        beat = (s.get("beat") or "").strip().rstrip(".")
        cont = prev_shot == p["shot"]
        art = "an " if words[:1] in "aeiou" else "a "
        lead = "the shot continues" if cont else (f"the shot cuts to {art}" if n > 1 else art)
        body = (f"{lead}{words}" if not cont else lead) + (f": {beat}." if beat else ".")
        lines.append(f"[Shot {n}] At {stamp(t)}, {body}")
        prev_shot = p["shot"]
    return "\n".join(lines)
