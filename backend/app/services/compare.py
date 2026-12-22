"""Objective comparisons between the target image and a render of the 3D scene.

These complement the vision model's judgement (which is noisy): a structural similarity score, and a
region-by-region depth comparison when depth maps are available. Pure Pillow, no numpy needed.
"""

import io
import math

from PIL import Image, ImageFilter, ImageOps

_GRID = 3
_NAMES = {
    (0, 0): "top-left", (0, 1): "top-centre", (0, 2): "top-right",
    (1, 0): "middle-left", (1, 1): "centre", (1, 2): "middle-right",
    (2, 0): "bottom-left", (2, 1): "bottom-centre", (2, 2): "bottom-right",
}


def _open(data: bytes, size: tuple[int, int], mode: str = "L") -> Image.Image:
    im = Image.open(io.BytesIO(data))
    im = ImageOps.exif_transpose(im).convert(mode)
    return im.resize(size, Image.BILINEAR)


def _corr(a: list[float], b: list[float]) -> float:
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((y - mb) ** 2 for y in b)
    if va < 1e-9 or vb < 1e-9:
        return 0.0
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / math.sqrt(va * vb)


def similarity(target: bytes, render: bytes) -> dict:
    """0-100 scores: layout (where light/dark masses are), edges (structure) and colour (palette)."""
    size = (64, 48)
    ta, ra = _open(target, size), _open(render, size)
    layout = _corr(list(ta.getdata()), list(ra.getdata()))
    te = ta.filter(ImageFilter.FIND_EDGES).filter(ImageFilter.BoxBlur(1))
    re_ = ra.filter(ImageFilter.FIND_EDGES).filter(ImageFilter.BoxBlur(1))
    edges = _corr(list(te.getdata()), list(re_.getdata()))
    tc, rc = _open(target, (16, 12), "RGB"), _open(render, (16, 12), "RGB")
    diff = sum(abs(p - q) for x, y in zip(tc.getdata(), rc.getdata()) for p, q in zip(x, y)) / (16 * 12 * 3 * 255)
    colour = 1 - diff
    to100 = lambda v: round(max(0.0, min(1.0, v)) * 100)  # noqa: E731
    out = {"layout": to100((layout + 1) / 2), "edges": to100((edges + 1) / 2), "colour": to100(colour)}
    out["overall"] = round(0.4 * out["layout"] + 0.3 * out["edges"] + 0.3 * out["colour"])
    return out


def _grid_means(data: bytes) -> list[list[float]]:
    im = _open(data, (96, 72))
    px = list(im.getdata())
    lo, hi = sorted(px)[int(len(px) * 0.05)], sorted(px)[int(len(px) * 0.95)]
    span = max(1, hi - lo)
    cw, ch = 96 // _GRID, 72 // _GRID
    grid = []
    for r in range(_GRID):
        row = []
        for c in range(_GRID):
            vals = [px[y * 96 + x] for y in range(r * ch, (r + 1) * ch) for x in range(c * cw, (c + 1) * cw)]
            row.append(max(0.0, min(1.0, (sum(vals) / len(vals) - lo) / span)))
        grid.append(row)
    return grid


def _word(v: float) -> str:
    return "near" if v > 0.66 else "middle distance" if v > 0.33 else "far"


def depth_notes(target_depth: bytes, render_depth: bytes) -> tuple[str, int]:
    """Compare two depth maps (bright = near) on a 3x3 grid. Returns text for the critic and a 0-100 agreement."""
    t, r = _grid_means(target_depth), _grid_means(render_depth)
    lines, err = [], 0.0
    for i in range(_GRID):
        for j in range(_GRID):
            d = r[i][j] - t[i][j]
            err += abs(d)
            if abs(d) > 0.25 and _word(t[i][j]) != _word(r[i][j]):
                lines.append(f"- {_NAMES[(i, j)]}: target is {_word(t[i][j])}, render is {_word(r[i][j])} "
                             f"({'too close' if d > 0 else 'too far / empty'})")
    agreement = round(100 * (1 - err / (_GRID * _GRID)))
    if not lines:
        lines.append("- depth layout matches in every region")
    return "\n".join(lines), agreement
