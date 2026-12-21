"""Guess a model's architecture from its file name, so checkpoints and ControlNets can be matched.

ComfyUI doesn't report this through its API, so this is a heuristic on common naming.
"""

import re

_RULES: list[tuple[str, re.Pattern]] = [
    ("flux", re.compile(r"flux", re.I)),
    ("sd3", re.compile(r"sd3|sd_3|stable-diffusion-3", re.I)),
    ("sdxl", re.compile(r"sdxl|sd_xl|[-_ .]xl[-_ .v\d]|xl$|^xl|juggernaut|realvis|pony|illustrious|noobai|dreamshaper.?xl|union.?promax|xinsir|t2i-adapter-.*xl", re.I)),
    ("sd15", re.compile(r"sd15|sd-?1[._-]?5|v1-5|v1_5|control_v11|control_sd15|controlnet11|_v11[fpe]|realistic.?vision|dreamshaper_?8|deliberate|cyberrealistic|epicrealism", re.I)),
]


def model_family(filename: str) -> str:
    """'sdxl', 'sd15', 'flux', 'sd3' or 'unknown'."""
    name = filename.replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0]
    for family, rx in _RULES:
        if rx.search(name):
            return family
    return "unknown"


def is_shape_mismatch(error: str) -> bool:
    """The error ComfyUI raises when a ControlNet/LoRA doesn't match the checkpoint's architecture."""
    return "mat1 and mat2 shapes cannot be multiplied" in error or "size mismatch" in error
