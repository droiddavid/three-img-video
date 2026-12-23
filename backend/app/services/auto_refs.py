"""Reference pictures made automatically, so the final video is photoreal even when the user gives no pictures.

- A character sheet for every actor without a picture: a real-photo turnaround made from the actor's description.
- A photo of the place, when the user gave none: the first recorded frame repainted as a real photograph, with the
  depth pass holding the layout (when a depth ControlNet of the same model family is installed).

Everything comes from the script and the recording, so it works for any scene. Model files are picked from what
ComfyUI has installed, preferring photoreal checkpoints by name."""
from __future__ import annotations

from app.services.model_family import model_family

REALISM = ("juggernaut", "realvis", "epicrealism", "realistic", "photon", "dreamshaper", "absolutereality", "cyberrealistic")

SHEET_NEGATIVE = (
    "cartoon, anime, illustration, painting, drawing, 3d render, cgi, mannequin, doll, toy, plastic skin, "
    "different people, two different persons, extra limbs, bad anatomy, deformed, blurry, lowres, text, watermark, logo"
)
PLACE_NEGATIVE = (
    "3d render, cgi, video game, mannequin, doll, plastic, toy, miniature, cartoon, illustration, painting, "
    "flat colours, plain coloured surfaces, low poly, blurry, lowres, deformed, text, watermark, logo"
)


def pick_checkpoint(checkpoints: list[str], family: str | None = None) -> str | None:
    """A photoreal checkpoint, in the given family if asked (SDXL first otherwise)."""
    pool = [c for c in checkpoints if family is None or model_family(c) == family]
    if family is None:
        pool = [c for c in checkpoints if model_family(c) == "sdxl"] or checkpoints
    for word in REALISM:
        for c in pool:
            if word in c.lower():
                return c
    return pool[0] if pool else None


def pick_depth_controlnet(controlnets: list[str], checkpoints: list[str]) -> tuple[str, str] | None:
    """(controlnet, checkpoint) of the same family, for a depth ControlNet that has a checkpoint to go with it."""
    for cn in controlnets:
        if "depth" not in cn.lower():
            continue
        fam = model_family(cn)
        ck = pick_checkpoint(checkpoints, fam) if fam != "unknown" else None
        if ck:
            return cn, ck
    return None


def character_sheet_prompt(description: str) -> str:
    desc = (description or "an ordinary adult person").strip().rstrip(".")
    return (
        "character reference sheet, real photograph of one single person shown three times side by side: "
        f"full body front view, side view and back view, standing relaxed, arms slightly away from the body. {desc}. "
        "The same face, hair, body and clothes in all three views. Plain light grey studio backdrop, soft even studio "
        "light, natural skin texture, real fabric, sharp focus, 50mm lens, photorealistic"
    )


def place_prompt(scene: str, script: dict) -> str:
    people = [(a.get("description") or "").strip().rstrip(".") for a in (script.get("actors") or [])]
    who = "; ".join(p for p in people if p)
    parts = [
        "real photograph, a still from a live-action film shot on location",
        (scene or "").strip().rstrip("."),
        f"real people: {who}" if who else "",
        "real materials and textures, natural light, true-to-life colours, soft realistic shadows, subtle film grain, "
        "35mm lens, sharp focus, photorealistic",
    ]
    return ", ".join(p for p in parts if p)
