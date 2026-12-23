"""Photo -> measured 3D scene, run as a separate process.

It runs in a Python that has PyTorch with CUDA (by default ComfyUI Desktop's own .venv, which already has
torch, transformers, numpy, scipy, opencv, trimesh and Pillow), so the backend's venv stays small.

Commands (each prints progress lines "@@{json}" on stdout and ends with "@@{"done": true, ...}"):

  check  [--download]                     what is installed; optionally download the models
  scene  --image IMG --out DIR --labels JSON
         1. MoGe-2 measures the photo: a 3D point for every pixel (metres) and the camera's field of view.
         2. Grounding DINO finds the named things, SAM 2 cuts out each one exactly.
         3. The floor, walls and ceiling are found as flat planes; the scene is turned upright (Y up, floor at 0).
         4. Every object becomes a mesh textured with its piece of the photo (outline = alpha channel).
         5. The objects are painted out of the photo; floor, walls and ceiling become flat sheets on their
            planes, trimmed where they meet, with holes where the photo looks through (windows, doorways).
  fit    --work DIR --id OBJECT --raw GLB  places a generated full 3D model (Hunyuan3D) where the photo shows
                                          the object, at the measured size, and colours it from the photo.

Mesh files (.bin, little-endian): float32 positions (n*3), [float32 uvs (n*2)], [float32 colours (n*3)],
uint32 indices (m). Positions are relative to the object's origin: the centre of its bottom face.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "vendor"))

DEFAULT_MOGE = "microsoft/moge-2-vitl-normal"
DEFAULT_DETECTOR = "IDEA-Research/grounding-dino-tiny"
DEFAULT_SEGMENTER = "facebook/sam2.1-hiera-small"
STRUCTURE = ("floor", "wall", "ceiling", "background")


def emit(**kw) -> None:
    print("@@" + json.dumps(kw, default=_jsonable), flush=True)


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def step(name: str, pct: float, detail: str = "") -> None:
    emit(step=name, pct=round(pct, 1), detail=detail)


def retry(fn, *a, **k):
    """Hugging Face downloads on Windows sometimes fail once with WinError 1314 (a race between parallel
    downloads making links in the cache). Trying again works."""
    for attempt in range(3):
        try:
            return fn(*a, **k)
        except OSError:
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def device_name(requested: str) -> str:
    import torch

    if requested != "auto":
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def free_gpu() -> None:
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ----------------------------------------------------------------------------------------- check

def cmd_check(args) -> dict:
    import torch
    import transformers

    info = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.cuda.is_available(),
        "transformers": transformers.__version__,
    }
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info["gpu"] = p.name
        info["vram_gb"] = round(p.total_memory / 1024**3, 1)
    try:
        from transformers import Sam2Model  # noqa: F401
        info["sam2"] = True
    except ImportError:
        info["sam2"] = False
    try:
        import trimesh  # noqa: F401
        info["trimesh"] = True
    except ImportError:
        info["trimesh"] = False
    if args.download:
        from huggingface_hub import hf_hub_download, snapshot_download

        step("downloading MoGe-2", 10)
        retry(hf_hub_download, args.moge, "model.pt")
        step("downloading Grounding DINO", 50)
        retry(snapshot_download, args.detector, max_workers=1)
        step("downloading SAM 2", 80)
        retry(snapshot_download, args.segmenter if info["sam2"] else "facebook/sam-vit-base", max_workers=1)
        info["downloaded"] = True
    return info


# ----------------------------------------------------------------------------------------- MoGe

def measure(image: Image.Image, args, device: str) -> dict:
    import torch
    from moge.model.v2 import MoGeModel

    step("measuring the photo (MoGe-2)", 5, "loading the model (the first run downloads it, about 1.3 GB)")
    model = retry(MoGeModel.from_pretrained, args.moge).to(device).eval()
    step("measuring the photo (MoGe-2)", 12, "estimating depth and camera")
    arr = np.asarray(image, dtype=np.float32) / 255.0
    t = torch.tensor(arr, device=device).permute(2, 0, 1)
    with torch.no_grad():
        out = model.infer(t, resolution_level=args.resolution_level, use_fp16=device == "cuda")
    res = {
        "points": out["points"].float().cpu().numpy(),
        "mask": out["mask"].cpu().numpy() if "mask" in out else None,
        "intrinsics": out["intrinsics"].float().cpu().numpy(),
    }
    del model, out, t
    free_gpu()
    return res


# ----------------------------------------------------------------------------------------- segmentation

def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _match_label(text: str, labels: list[str]) -> str:
    text = (text or "").strip().lower()
    if not text:
        return ""
    if text in labels:
        return text
    words = set(text.split())
    best, best_n = text, 0
    for lab in labels:
        n = len(words & set(lab.split()))
        if n > best_n:
            best, best_n = lab, n
    return best


def detect(image: Image.Image, labels: list[str], args, device: str) -> list[dict]:
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    step("finding the objects (Grounding DINO)", 20, ", ".join(labels[:12]))
    proc = retry(AutoProcessor.from_pretrained, args.detector)
    det = retry(AutoModelForZeroShotObjectDetection.from_pretrained, args.detector).to(device).eval()
    found: list[dict] = []
    # Grounding DINO reads at most ~256 text tokens; a few labels per pass also finds more.
    for k in range(0, len(labels), 8):
        chunk = labels[k:k + 8]
        text = ". ".join(chunk) + "."
        inputs = proc(images=image, text=text, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = det(**inputs)
        try:
            r = proc.post_process_grounded_object_detection(
                outputs, inputs.input_ids, threshold=args.box_threshold, text_threshold=args.text_threshold,
                target_sizes=[image.size[::-1]])[0]
        except TypeError:
            r = proc.post_process_grounded_object_detection(
                outputs, inputs.input_ids, box_threshold=args.box_threshold, text_threshold=args.text_threshold,
                target_sizes=[image.size[::-1]])[0]
        names = r.get("text_labels") or r.get("labels") or []
        for box, score, name in zip(r["boxes"].cpu().numpy(), r["scores"].cpu().numpy(), names):
            lab = _match_label(name if isinstance(name, str) else str(name), chunk)
            if lab:
                found.append({"label": lab, "box": box.astype(float), "score": float(score)})
    del det, proc
    free_gpu()

    w, h = image.size
    found.sort(key=lambda d: -d["score"])
    keep: list[dict] = []
    for d in found:
        b = d["box"]
        area = (b[2] - b[0]) * (b[3] - b[1]) / (w * h)
        if area < 0.0004 or area > 0.7:  # specks, or a box around the whole picture
            continue
        if any(_iou(b, k["box"]) > (0.6 if k["label"] == d["label"] else 0.85) for k in keep):
            continue
        keep.append(d)
        if len(keep) >= args.max_objects:
            break
    return keep


def segment(image: Image.Image, dets: list[dict], args, device: str) -> list[np.ndarray]:
    import torch

    if not dets:
        return []
    step("cutting out each object (SAM 2)", 32, f"{len(dets)} objects")
    try:
        from transformers import Sam2Model, Sam2Processor

        proc = retry(Sam2Processor.from_pretrained, args.segmenter)
        model = retry(Sam2Model.from_pretrained, args.segmenter).to(device).eval()
        v2 = True
    except Exception:  # older transformers: the original SAM
        from transformers import SamModel, SamProcessor

        proc = SamProcessor.from_pretrained("facebook/sam-vit-base")
        model = SamModel.from_pretrained("facebook/sam-vit-base").to(device).eval()
        v2 = False
    masks: list[np.ndarray] = []
    for k in range(0, len(dets), 16):
        boxes = [[float(x) for x in d["box"]] for d in dets[k:k + 16]]
        inputs = proc(images=image, input_boxes=[boxes], return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(**inputs, multimask_output=False)
        if v2:
            m = proc.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"])[0]
        else:
            m = proc.image_processor.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"],
                                                        inputs["reshaped_input_sizes"])[0]
        m = m.numpy()
        for i in range(m.shape[0]):
            masks.append(m[i, 0] > 0.5 if m.ndim == 4 else m[i] > 0.5)
        step("cutting out each object (SAM 2)", 32 + 10 * min(1.0, (k + 16) / len(dets)))
    del model, proc
    free_gpu()
    return masks


# ----------------------------------------------------------------------------------------- planes

def ransac_plane(p: np.ndarray, ok, iters: int, thresh: float, rng: np.random.Generator):
    """Best plane n.x + d = 0 (unit n) whose (n, d) passes ok(n, d). Returns (n, d, inlier mask) or None."""
    best = None
    best_n = 0
    if len(p) < 50:
        return None
    for _ in range(iters):
        a, b, c = p[rng.choice(len(p), 3, replace=False)]
        n = np.cross(b - a, c - a)
        ln = np.linalg.norm(n)
        if ln < 1e-9:
            continue
        n = n / ln
        d = -float(n @ a)
        res = ok(n, d)
        if res is None:
            continue
        n, d = res
        inl = np.abs(p @ n + d) < thresh
        cnt = int(inl.sum())
        if cnt > best_n:
            best, best_n = (n, d), cnt
    if best is None:
        return None
    n, d = best
    inl = np.abs(p @ n + d) < thresh
    # least-squares refit on the inliers
    q = p[inl]
    if len(q) >= 3:
        c = q.mean(0)
        _, _, vt = np.linalg.svd(q - c, full_matrices=False)
        n2 = vt[-1]
        if n2 @ n < 0:
            n2 = -n2
        n, d = n2, -float(n2 @ c)
        inl = np.abs(p @ n + d) < thresh
    return n, d, inl


def find_structure(points: np.ndarray, valid: np.ndarray, labels: np.ndarray, rng) -> dict:
    """Floor (sets which way is up), then walls and ceiling, all in camera space."""
    free = valid & (labels == 0)
    idx = np.flatnonzero(free.ravel())
    if len(idx) < 200:
        idx = np.flatnonzero(valid.ravel())
    sample = idx if len(idx) <= 60000 else rng.choice(idx, 60000, replace=False)
    p = points.reshape(-1, 3)[sample]
    depth = float(np.median(np.linalg.norm(p, axis=1))) if len(p) else 3.0
    thresh = 0.02 + 0.006 * depth
    cam_up = np.array([0.0, -1.0, 0.0])

    def floor_ok(n, d):
        if n @ cam_up < 0:
            n, d = -n, -d
        if n @ cam_up < math.cos(math.radians(35)):
            return None
        return (n, d) if d > 0.25 else None  # at least 25 cm below the camera

    out: dict = {"thresh": thresh, "walls": [], "levels": []}
    fl = ransac_plane(p, floor_ok, 400, thresh, rng)
    if fl is not None and fl[2].sum() >= 0.03 * len(p):
        out["floor"] = (fl[0], fl[1])
        up = fl[0]
        rest = p[~fl[2]]
        # tighten the floor: noise grows with distance, so a fixed band either misses far ground or swallows a curb
        dist = np.linalg.norm(p, axis=1)
        n0, d0 = fl[0], fl[1]
        for _ in range(2):
            band = np.abs(p @ n0 + d0) < 0.015 + 0.003 * dist
            q = p[band]
            if len(q) < 50:
                break
            cq = q.mean(0)
            _, _, vt = np.linalg.svd(q - cq, full_matrices=False)
            n1 = vt[-1] if vt[-1] @ n0 > 0 else -vt[-1]
            n0, d0 = n1, -float(n1 @ cq)
        if n0 @ cam_up > math.cos(math.radians(35)) and d0 > 0.25:
            out["floor"] = (n0, d0)
            up = n0
        band = np.abs(p @ up + out["floor"][1]) < 0.015 + 0.003 * dist
        rest_all = p[~(band | fl[2])]  # for walls and ceiling: no floor at all
        rest = p[~band]  # for other ground levels: a curb can be inside the rough floor band
        d0 = out["floor"][1]
        # other ground levels parallel to the floor: sidewalks and curbs, a raised stage, a step down to a patio.
        # Actors step up and down between them, so each is its own walkable surface at its own height.
        hgt = rest @ up + d0  # height above the floor
        near = np.linalg.norm(rest, axis=1)
        sel = (np.abs(hgt) > 0.04) & (np.abs(hgt) < 0.6)
        if sel.any():
            bins = np.arange(-0.6, 0.6001, 0.02)
            hist, _ = np.histogram(hgt[sel], bins)
            for _ in range(3):
                k = int(hist.argmax())
                if hist[k] < 0.02 * len(p):
                    break
                c0 = (bins[k] + bins[k + 1]) / 2
                m = sel & (np.abs(hgt - c0) < 0.02 + 0.002 * near)
                hv = float(np.median(hgt[m]))
                # a real level is flat over an area, not a thin slice of something upright
                if m.sum() >= 0.02 * len(p) and d0 - hv > 0.25:
                    out["levels"].append((up.copy(), d0 - hv))
                    sel &= ~m
                    hl = rest_all @ up + d0
                    rest_all = rest_all[~(np.abs(hl - hv) < 0.02 + 0.002 * np.linalg.norm(rest_all, axis=1))]
                lo_k, hi_k = max(0, k - 3), min(len(hist), k + 4)
                hist[lo_k:hi_k] = 0
        rest = rest_all
    else:
        up = cam_up
        rest = p

    def wall_ok(n, d):
        return (n, d) if abs(n @ up) < 0.25 else None

    def ceil_ok(n, d):
        if n @ up > 0:
            n, d = -n, -d
        if n @ up > -math.cos(math.radians(30)):
            return None
        return (n, d) if d > 0.25 else None  # above the camera, normal pointing down

    ce = ransac_plane(rest, ceil_ok, 200, thresh, rng)
    if ce is not None and ce[2].sum() >= 0.04 * len(p):
        out["ceiling"] = (ce[0], ce[1])
        rest = rest[~ce[2]]
    wall_pts: list[np.ndarray] = []
    for _ in range(4):
        w = ransac_plane(rest, wall_ok, 250, thresh, rng)
        if w is None or w[2].sum() < 0.04 * len(p):
            break
        n, d = w[0], w[1]
        if d < 0:  # normal points towards the camera side
            n, d = -n, -d
        out["walls"].append((n, d))
        wall_pts.append(rest[w[2]])
        rest = rest[~w[2]]
    # A flat surface seen through a window or doorway (a garden wall, a building across the street) is not one of
    # this room's walls: most of it lies behind another wall.
    keep = []
    for i, (n, d) in enumerate(out["walls"]):
        q = wall_pts[i]
        behind = np.zeros(len(q), bool)
        for j, (n2, d2) in enumerate(out["walls"]):
            if j != i:
                behind |= q @ n2 + d2 < -max(0.1, 2 * thresh)
        if not len(q) or behind.mean() < 0.5:
            keep.append((n, d))
    out["walls"] = keep
    out["up"] = up
    return out


# ----------------------------------------------------------------------------------------- meshes

def frame(up: np.ndarray, cam_h: float):
    """Rotation rows (right, up, back) taking OpenCV camera coordinates to world (Y up, camera looks along -Z)."""
    fwd = np.array([0.0, 0.0, 1.0])
    fh = fwd - (fwd @ up) * up
    if np.linalg.norm(fh) < 1e-6:
        fh = np.array([0.0, -1.0, 0.0]) - (np.array([0.0, -1.0, 0.0]) @ up) * up
    fh /= np.linalg.norm(fh)
    back = -fh
    right = np.cross(up, back)
    right /= np.linalg.norm(right)
    rot = np.stack([right, up, back])
    off = np.array([0.0, cam_h, 0.0])
    return rot, off


def write_mesh(path: Path, pos: np.ndarray, idx: np.ndarray, uv: np.ndarray | None = None,
               col: np.ndarray | None = None) -> dict:
    with open(path, "wb") as f:
        f.write(np.ascontiguousarray(pos, dtype="<f4").tobytes())
        if uv is not None:
            f.write(np.ascontiguousarray(uv, dtype="<f4").tobytes())
        if col is not None:
            f.write(np.ascontiguousarray(col, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(idx, dtype="<u4").tobytes())
    return {"vertices": int(len(pos)), "indices": int(idx.size), "uv": uv is not None, "color": col is not None}


def box_sum(a: np.ndarray, r: int) -> np.ndarray:
    """Sum over a (2r+1) x (2r+1) window around every cell (zero outside)."""
    from scipy.ndimage import uniform_filter

    n = 2 * r + 1
    return uniform_filter(a.astype(np.float64), size=n, mode="constant") * (n * n)


def depth_edges(z: np.ndarray, tol: float, lab: np.ndarray) -> np.ndarray:
    """Cells at a break in the surface (or with no depth). On any flat surface 1/depth changes linearly across the
    picture, even one seen at a low angle, so a kink in 1/depth means two surfaces meet or a point is "flying"
    between them (MoGe blends depths across outlines; those points become streaks when you look from the side).
    Only judged inside one label: where an object meets what is behind it the outline already separates them."""
    with np.errstate(invalid="ignore", divide="ignore"):
        inv = 1.0 / z
        edge = ~np.isfinite(inv)
        for a, b, c, la, lb, lc, mid in (
                (inv[:, :-2], inv[:, 1:-1], inv[:, 2:], lab[:, :-2], lab[:, 1:-1], lab[:, 2:], np.s_[:, 1:-1]),
                (inv[:-2], inv[1:-1], inv[2:], lab[:-2], lab[1:-1], lab[2:], np.s_[1:-1])):
            kink = np.abs(a - 2 * b + c) / np.abs(b) > tol
            edge[mid] |= kink & np.isfinite(a) & np.isfinite(c) & (la == lb) & (lb == lc)
    return edge


def item_mesh(lab: np.ndarray, good: np.ndarray, z: np.ndarray, ray: np.ndarray, tol: float, min_facing: float):
    """Grid cells for one object. Cells touching the object at all are kept, so the outline can come from the
    texture's alpha (smooth) instead of the grid (stair steps). Corners that are off the object or on a depth edge
    take the depth of the object's nearby good pixels, so nothing is stretched back to whatever is behind it.
    Returns (cell mask, depth per grid vertex, object's own vertices) or None."""
    core = lab & good
    if core.sum() < 3:
        return None
    cnt = box_sum(core, 2)
    zs = box_sum(np.where(core, z, 0.0), 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        zv = np.where(core, z, np.where(cnt > 0.5, zs / np.maximum(cnt, 1e-9), np.nan))
    touch = lab[:-1, :-1] | lab[:-1, 1:] | lab[1:, :-1] | lab[1:, 1:]
    c4 = np.stack([zv[:-1, :-1], zv[:-1, 1:], zv[1:, :-1], zv[1:, 1:]])
    fin = np.isfinite(c4).all(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        smooth = np.max(c4, 0) / np.min(c4, 0) < 1 + tol
        p = ray * zv[..., None]
        e1 = p[1:, :-1] - p[:-1, :-1]
        e2 = p[:-1, 1:] - p[:-1, :-1]
        nrm = np.cross(e1, e2)
        vd = p[:-1, :-1]
        facing = np.abs((nrm * vd).sum(-1)) / (np.linalg.norm(nrm, axis=-1) * np.linalg.norm(vd, axis=-1) + 1e-12)
    sel = touch & fin & smooth & (facing > min_facing)  # a face seen almost edge-on is a streak, not a surface
    if sel.sum() < 2:
        return None
    return sel, np.nan_to_num(zv, nan=1.0), lab


def save_rgba(orig: np.ndarray, pix: np.ndarray, box: tuple, side: int, path: Path) -> None:
    """The photo crop with the object's outline as a smooth alpha channel (mask scaled up to full resolution)."""
    from PIL import ImageFilter

    x0, y0, x1, y1 = box
    h0, w0 = orig.shape[:2]
    mh, mw = pix.shape
    sx, sy = mw / w0, mh / h0
    # the mask's matching piece, scaled up with smoothing
    mx0, my0 = int(x0 * sx), int(y0 * sy)
    mx1, my1 = min(mw, int(math.ceil(x1 * sx)) + 1), min(mh, int(math.ceil(y1 * sy)) + 1)
    m = Image.fromarray((pix[my0:my1, mx0:mx1] * 255).astype(np.uint8))
    big = m.resize((max(1, round((mx1 - mx0) / sx)), max(1, round((my1 - my0) / sy))), Image.BILINEAR)
    big = big.filter(ImageFilter.GaussianBlur(max(0.5, 0.5 / sx)))
    ox, oy = round(x0 - mx0 / sx), round(y0 - my0 / sy)
    alpha = big.crop((ox, oy, ox + (x1 - x0), oy + (y1 - y0)))
    rgba = Image.fromarray(orig[y0:y1, x0:x1]).convert("RGBA")
    rgba.putalpha(alpha)
    cs = min(1.0, side / max(rgba.size))
    if cs < 1:
        rgba = rgba.resize((max(1, round(rgba.size[0] * cs)), max(1, round(rgba.size[1] * cs))), Image.LANCZOS)
    rgba.save(path)


def build_scene(args) -> dict:
    out_dir = Path(args.out)
    (out_dir / "mesh").mkdir(parents=True, exist_ok=True)
    (out_dir / "work").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    device = device_name(args.device)
    labels_in = [str(x).strip().lower() for x in json.loads(args.labels or "[]") if str(x).strip()]
    labels_in = [x for x in dict.fromkeys(labels_in) if x not in ("wall", "walls", "floor", "ceiling", "sky", "ground")]

    original = Image.open(args.image).convert("RGB")
    w0, h0 = original.size
    scale = min(1.0, args.max_side / max(w0, h0))
    image = original.resize((max(8, round(w0 * scale)), max(8, round(h0 * scale))), Image.LANCZOS) if scale < 1 else original
    w, h = image.size

    geo = measure(image, args, device)
    points = geo["points"]
    valid = np.isfinite(points).all(-1)
    if geo["mask"] is not None:
        valid &= geo["mask"].astype(bool)
    points = np.where(valid[..., None], points, 0.0)
    depth = np.where(valid, points[..., 2], np.inf)
    k = geo["intrinsics"]
    fx, fy = float(k[0, 0]), float(k[1, 1])
    fov_x = math.degrees(2 * math.atan(0.5 / fx))
    fov_y = math.degrees(2 * math.atan(0.5 / fy))

    # --- objects
    dets = detect(image, labels_in, args, device) if labels_in else []
    masks = segment(image, dets, args, device)
    label_map = np.zeros((h, w), np.int32)
    objects: list[dict] = []
    order = sorted(range(len(masks)), key=lambda i: -int(masks[i].sum()))  # big first, small painted on top
    counts: dict[str, int] = {}
    for i in order:
        m = masks[i] & valid
        if m.sum() < max(30, 0.0003 * w * h):
            continue
        lab = dets[i]["label"]
        counts[lab] = counts.get(lab, 0) + 1
        objects.append({"label": lab, "score": dets[i]["score"], "box": dets[i]["box"]})
        label_map[m] = len(objects)
    for o in objects:
        o["id"] = o["label"].replace(" ", "_") + (f"_{sum(1 for p in objects[:objects.index(o) + 1] if p['label'] == o['label'])}"
                                                   if counts[o["label"]] > 1 else "")

    # --- structure: floor decides which way is up
    step("finding floor, walls and ceiling", 46)
    st = find_structure(points, valid, label_map, rng)
    up = st["up"]
    cam_h = float(st["floor"][1]) if "floor" in st else None
    if cam_h is None:
        proj = points[valid] @ up
        cam_h = float(-np.percentile(proj, 2)) if proj.size else 1.6
        if not (0.3 < cam_h < 50):
            cam_h = 1.6
    rot, off = frame(up, cam_h)
    world = points @ rot.T + off

    planes: list[tuple[str, np.ndarray, float]] = []
    if "floor" in st:
        planes.append(("floor", *st["floor"]))
    for i, (n, d) in enumerate(st.get("levels", [])):
        planes.append((f"floor_{i + 2}", n, d))
    if "ceiling" in st:
        planes.append(("ceiling", *st["ceiling"]))
    for i, (n, d) in enumerate(st["walls"]):
        planes.append((f"wall_{i + 1}", n, d))
    n_obj = len(objects)
    structure: list[dict] = []
    if planes:
        free = valid & (label_map == 0)
        pf = points[free]
        dist = np.stack([np.abs(pf @ n + d) for _, n, d in planes], axis=1)
        best = dist.argmin(1)
        near = dist[np.arange(len(pf)), best] < st["thresh"] * 2.5
        # only inside the room: a garden seen through a window can cross the walls' and floor's extended planes
        for _, n, d in planes:
            near &= pf @ n + d > -st["thresh"] * 2.5
        lm = label_map[free]
        lm[near] = n_obj + 1 + best[near]
        label_map[free] = lm
        for j, (name, n, d) in enumerate(planes):
            structure.append({"id": name, "label": name.split("_")[0], "normal_cam": n, "d": d})
    bg_id = n_obj + len(planes) + 1
    label_map[valid & (label_map == 0)] = bg_id
    all_items = objects + structure + [{"id": "background", "label": "background"}]

    # --- meshes: objects and whatever else the photo shows (outside, clutter). Floor, walls and ceiling are flat
    # sheets made further down.
    step("building the meshes", 55)
    cx, cy = float(k[0, 2]), float(k[1, 2])
    s = max(1, round(max(w, h) / args.mesh_side))
    gi = np.arange(0, h, s)
    gj = np.arange(0, w, s)
    lab_g = label_map[np.ix_(gi, gj)]
    ok_g = valid[np.ix_(gi, gj)]
    z_g = np.where(ok_g, depth[np.ix_(gi, gj)], np.nan)
    gh, gw = lab_g.shape
    ray_g = np.empty((gh, gw, 3))
    ray_g[..., 0] = (((gj + 0.5) / w - cx) / fx)[None, :]
    ray_g[..., 1] = (((gi + 0.5) / h - cy) / fy)[:, None]
    ray_g[..., 2] = 1.0
    tol = args.depth_tol * s
    edge = depth_edges(z_g, 1.5 * tol, lab_g)
    vid = np.arange(gh * gw).reshape(gh, gw)
    q00, q01, q10, q11 = vid[:-1, :-1], vid[:-1, 1:], vid[1:, :-1], vid[1:, 1:]
    u_all = ((gj + 0.5) / w)[None, :].repeat(gh, 0).ravel()
    v_all = ((gi + 0.5) / h)[:, None].repeat(gw, 1).ravel()
    orig_np = np.asarray(original)

    result_objects: list[dict] = []
    bodies: list[dict] = []
    try:
        proxies = {str(k).lower(): v for k, v in json.loads(getattr(args, "proxies", "{}") or "{}").items()}
    except ValueError:
        proxies = {}
    mesh_items = [(li, it) for li, it in enumerate(all_items, start=1) if it["label"] not in STRUCTURE or it["id"] == "background"]
    for li, item in mesh_items:
        made = item_mesh(lab_g == li, ok_g & ~edge, z_g, ray_g, tol, args.min_facing)
        if made is None:
            continue
        sel, zv, own = made
        tri = np.concatenate([
            np.stack([q00[sel], q10[sel], q01[sel]], 1),
            np.stack([q01[sel], q10[sel], q11[sel]], 1),
        ])
        used, inv = np.unique(tri.ravel(), return_inverse=True)
        idx = inv.reshape(-1, 3).astype(np.uint32)
        p = (ray_g.reshape(-1, 3)[used] * zv.ravel()[used, None]) @ rot.T + off
        own_p = p[own.ravel()[used]]
        ref = own_p if len(own_p) >= 3 else p  # size from the object's own pixels, not the padding round its edge
        lo, hi = ref.min(0), ref.max(0)
        origin = np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2])
        u, v = u_all[used], v_all[used]
        # texture: this object's piece of the full-resolution photo; its exact outline is the alpha channel
        x0, x1 = max(0, int(u.min() * w0) - 2), min(w0, int(math.ceil(u.max() * w0)) + 2)
        y0, y1 = max(0, int(v.min() * h0) - 2), min(h0, int(math.ceil(v.max() * h0)) + 2)
        pix = label_map == li
        name = item["id"]
        save_rgba(orig_np, pix, (x0, y0, x1, y1), args.texture_side, out_dir / "mesh" / f"{name}.png")
        uv = np.stack([(u * w0 - x0) / max(1, x1 - x0), 1.0 - (v * h0 - y0) / max(1, y1 - y0)], 1)
        info = write_mesh(out_dir / "mesh" / f"{name}.bin", p - origin, idx, uv=uv)
        info["alpha"] = True
        colour = np.median(np.asarray(image)[pix], axis=0) if pix.any() else np.array([128, 128, 128])
        result_objects.append({
            "id": name, "label": item["label"], "group": "room" if item["label"] in STRUCTURE else "objects",
            "kind": "mesh", "position": origin.round(4).tolist(), "rotation": [0, 0, 0],
            "size": (hi - lo).round(4).tolist(), "color": "#%02x%02x%02x" % tuple(int(c) for c in colour),
            "mesh_url": f"mesh/{name}.bin", "texture_url": f"mesh/{name}.png", "mesh_info": info,
            "pixels": int(pix.sum()),
        })
        if item["label"] not in STRUCTURE:
            # kept for "full 3D": the measured points and a cut-out of the object
            wp = world[pix]
            body = proxy_body(name, item["label"], wp, np.array([0.0, 0.0]), proxies.get(item["label"]),
                              result_objects[-1]["color"])
            if body:
                bodies.append(body)
            if len(wp) > 20000:
                wp = wp[rng.choice(len(wp), 20000, replace=False)]
            np.save(out_dir / "work" / f"{name}_points.npy", wp.astype(np.float32))
            save_cutout(original, pix, out_dir / "work" / f"{name}_cutout.png")
            Image.fromarray((pix * 255).astype(np.uint8)).save(out_dir / "work" / f"{name}_mask.png")

    # --- the room: the photo with the objects painted out, on flat floor/wall/ceiling sheets
    step("painting the room behind the objects", 75)
    hide = (label_map >= 1) & (label_map <= n_obj)
    room_texture(original, np.asarray(image), hide, out_dir)
    step("building floor, walls and ceiling", 85)
    result_objects += bodies
    result_objects += room_sheets(structure, world, valid, depth, label_map, n_obj, rot, off, cam_h,
                                  (fx, fy, cx, cy), np.asarray(image), out_dir)

    cam_pos = np.array([0.0, cam_h, 0.0])
    fwd_w = rot @ np.array([0.0, 0.0, 1.0])
    centre = depth[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
    centre = centre[np.isfinite(centre)]
    dist = float(np.median(centre)) if centre.size else 3.0
    camera = {"position": cam_pos.round(4).tolist(), "target": (cam_pos + fwd_w * dist).round(4).tolist(),
              "fov": round(fov_y, 2)}
    json.dump({"rot": rot.tolist(), "off": off.tolist(), "intrinsics": k.tolist(), "width": w, "height": h,
               "orig_width": w0, "orig_height": h0}, open(out_dir / "work" / "camera.json", "w"))
    np.save(out_dir / "work" / "depth.npy", np.where(np.isfinite(depth), depth, 0).astype(np.float16))
    image.save(out_dir / "work" / "image.png")
    # --- how well the stage explains the photo (the backend shows it and retries when it is poor)
    found_labels = {o["label"] for o in objects}
    asked = [x for x in labels_in if x not in ("wall", "walls")]
    lower = valid[2 * h // 3:]
    lm_low = label_map[2 * h // 3:]
    floors = [n_obj + 1 + i for i, s_ in enumerate(structure) if s_["label"] == "floor"]
    ground_px = (np.isin(lm_low, floors) | ((lm_low >= 1) & (lm_low <= n_obj))) & lower
    quality = {
        "floor": "floor" in st,
        "levels": len(st.get("levels", [])),
        "found": sorted(found_labels),
        "missing": [x for x in asked if x not in found_labels],
        "found_ratio": round(len([x for x in asked if x in found_labels]) / len(asked), 3) if asked else 1.0,
        "ground_share": round(float(ground_px.sum() / max(1, lower.sum())), 3),
        "camera_height_ok": bool(0.2 < cam_h < 60),
    }
    quality["score"] = round(10 * (0.4 * quality["floor"] * quality["camera_height_ok"] + 0.4 * quality["found_ratio"]
                                   + 0.2 * quality["ground_share"]), 1)
    step("done", 100)
    return {
        "quality": quality,
        "camera": camera, "fov_x": round(fov_x, 2), "objects": result_objects,
        "found": [{"id": o["id"], "label": o["label"], "score": round(o["score"], 3)} for o in objects],
        "structure": [x["id"] for x in structure], "floor_found": "floor" in st, "camera_height": round(cam_h, 3),
        "labels_asked": labels_in,
    }


def proxy_body(name: str, label: str, wp: np.ndarray, cam_xz: np.ndarray, typical: dict | None,
               colour: str) -> dict | None:
    """The whole object, not just the side the photo saw: a simple solid (box, cylinder, tree...) as big as the
    thing really is, lined up with the measured part and reaching away from the camera into the hidden side.
    This is what actors bump into and what a moving camera sees from behind. typical = {"size": [w, h, d],
    "shape": ...} from the language model; without it the hidden side is estimated from the visible one."""
    if len(wp) < 20:
        return None
    xz = wp[:, [0, 2]].astype(np.float64)
    c = xz.mean(0)
    if not np.all(np.isfinite(c)):
        return None
    # heading: the tightest rectangle round the measured footprint (a bus's back and side give a corner, which
    # a principal axis would split down the middle)
    q = xz - c
    if len(q) > 4000:
        q = q[np.random.default_rng(0).choice(len(q), 4000, replace=False)]
    best = None
    for deg in range(0, 180, 1):
        t = math.radians(deg)
        u = np.array([math.cos(t), math.sin(t)])
        v = np.array([-u[1], u[0]])
        pu, pv = q @ u, q @ v
        area = float(np.ptp(np.percentile(pu, [2, 98])) * np.ptp(np.percentile(pv, [2, 98])))
        if best is None or area < best[0] - 1e-9:
            best = (area, u, v)
    a, b = best[1], best[2]
    if np.ptp(np.percentile(q @ b, [2, 98])) > np.ptp(np.percentile(q @ a, [2, 98])):
        a, b = b, -a  # a = the longer measured side
    pa, pb = (xz - c) @ a, (xz - c) @ b
    # near pixels outnumber far ones many times over, so trim only the very ends
    a0, a1 = np.percentile(pa, [0.3, 99.7])
    b0, b1 = np.percentile(pb, [0.3, 99.7])
    ea, eb = float(a1 - a0), float(b1 - b0)
    y0, y1 = np.percentile(wp[:, 1], [1, 99])
    hgt = float(y1 - max(0.0, y0)) if y1 > 0 else float(y1 - y0)
    if typical:
        tw, th, td = (float(x) for x in typical["size"])
        long_t, short_t = max(tw, td), min(tw, td)
        if eb < 0.5 * short_t:  # only one face of it was seen
            if abs(ea - long_t) < abs(ea - short_t):
                A, B = max(ea, long_t), short_t  # its long side faces the camera
            else:
                A, B = max(ea, short_t), long_t  # its end faces the camera: it reaches away
        else:
            A, B = (max(ea, long_t), max(eb, short_t)) if ea >= eb else (max(ea, short_t), max(eb, long_t))
        hgt = max(hgt, 0.6 * th)
        shape = typical.get("shape") or "box"
    else:
        A, B = ea, max(eb, 0.5 * min(ea, 2.0))
        shape = "box"
    # grow from the seen face away from the camera, not towards it
    cb = (cam_xz - c) @ b
    if B > eb + 1e-3:
        if cb < (b0 + b1) / 2:  # camera on the low side: the hidden part lies towards +b
            b0, b1 = b0, b0 + B
        else:
            b0, b1 = b1 - B, b1
    if A > ea + 1e-3:
        mid = (a0 + a1) / 2
        a0, a1 = mid - A / 2, mid + A / 2
    centre = c + a * (a0 + a1) / 2 + b * (b0 + b1) / 2
    yaw = math.degrees(math.atan2(-a[1], a[0]))  # three.js: rotating by yaw about y takes local x onto a
    shrink = 0.96  # just inside the photo mesh, so the photo stays what you see from the camera
    return {
        "id": f"{name}_body", "label": label, "group": "objects", "kind": shape,
        "position": [round(float(centre[0]), 4), round(float(max(0.0, y0)) if y0 > -0.3 else float(y0), 4),
                     round(float(centre[1]), 4)],
        "rotation": [0, round(yaw, 2), 0],
        "size": [round(A * shrink, 4), round(hgt * shrink, 4), round(B * shrink, 4)],
        "color": colour, "body_of": name,
    }


def save_cutout(original: Image.Image, mask: np.ndarray, path: Path) -> None:
    """The object alone on white, squared with a margin: what image-to-3D models expect."""
    big = Image.fromarray((mask * 255).astype(np.uint8)).resize(original.size, Image.NEAREST)
    m = np.asarray(big) > 127
    ys, xs = np.nonzero(m)
    if not len(xs):
        return
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    rgb = np.asarray(original)[y0:y1, x0:x1].copy()
    rgb[~m[y0:y1, x0:x1]] = 255
    side = int(max(x1 - x0, y1 - y0) * 1.2) + 2
    canvas = Image.new("RGB", (side, side), (255, 255, 255))
    canvas.paste(Image.fromarray(rgb), ((side - (x1 - x0)) // 2, (side - (y1 - y0)) // 2))
    canvas.resize((518, 518), Image.LANCZOS).save(path)


PAD = 0.5  # room.jpg reaches this far past each edge of the photo (as a share of its width/height)


def room_texture(original: Image.Image, image: np.ndarray, hide: np.ndarray, out_dir: Path) -> None:
    """mesh/room.jpg: the photo with the objects painted out, extended past its edges, so floor and walls behind
    furniture or outside the photo's view are not holes or stretched edge pixels. This quick fill (OpenCV, mirrored
    edges) is replaced by a better painting from ComfyUI when it runs (see the backend).
    Also saves work/room_in.png and work/inpaint_mask.png (white = to paint), both with the margin."""
    from PIL import ImageFilter

    h, w = hide.shape
    ph, pw = round(h * PAD), round(w * PAD)
    grow = max(2, round(max(w, h) / 150))
    obj = np.asarray(Image.fromarray((hide * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(2 * grow + 1))) > 127
    try:
        import cv2

        filled = cv2.inpaint(np.ascontiguousarray(image), obj.astype(np.uint8), 7, cv2.INPAINT_TELEA)
    except Exception:  # no OpenCV: blurred surroundings
        filled = image.copy()
        if (~obj).any():
            filled[obj] = np.median(image[~obj], axis=0).astype(np.uint8)
        filled = np.asarray(Image.fromarray(filled).filter(ImageFilter.GaussianBlur(grow * 3)))
    # margin: mirrored and blurred (a rough guess that ComfyUI paints over properly)
    big = np.pad(filled, ((ph, ph), (pw, pw), (0, 0)), mode="reflect")
    blur = np.asarray(Image.fromarray(big).filter(ImageFilter.GaussianBlur(max(4, w / 40))))
    margin = np.ones(big.shape[:2], bool)
    margin[ph:ph + h, pw:pw + w] = False
    big = np.where(margin[..., None], blur, big)
    mask = margin.copy()
    mask[ph:ph + h, pw:pw + w] = obj
    Image.fromarray(big).save(out_dir / "work" / "room_in.png")
    Image.fromarray((mask * 255).astype(np.uint8)).save(out_dir / "work" / "inpaint_mask.png")
    composite_room(original, Image.fromarray(big), out_dir / "mesh" / "room.jpg", Image.fromarray((obj * 255).astype(np.uint8)))


def composite_room(original: Image.Image, filled: Image.Image, path: Path, obj: Image.Image | None = None,
                   side: int = 4096) -> None:
    """room.jpg: the painted, extended picture (filled, with the margin) at full resolution, with the photo itself
    pasted back wherever it is visible, i.e. everywhere except the painted-out objects (obj, white = object)."""
    from PIL import ImageFilter

    w0, h0 = original.size
    W, H = round(w0 * (1 + 2 * PAD)), round(h0 * (1 + 2 * PAD))
    cs = min(1.0, side / max(W, H))
    size = (max(1, round(W * cs)), max(1, round(H * cs)))
    out = filled.convert("RGB").resize(size, Image.LANCZOS)
    pw, ph = round(w0 * PAD * cs), round(h0 * PAD * cs)
    inner = (size[0] - 2 * pw, size[1] - 2 * ph)
    photo = original.convert("RGB").resize(inner, Image.LANCZOS)
    keep = Image.new("L", inner, 255)
    if obj is not None:
        keep = obj.convert("L").resize(inner, Image.BILINEAR).point(lambda x: 255 - x)
        keep = keep.filter(ImageFilter.GaussianBlur(max(1, inner[0] / 600)))
    out.paste(photo, (pw, ph), keep)
    out.save(path, quality=90)


def room_uv(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Photo coordinates (0..1 inside the photo) -> room.jpg texture coordinates (which has a margin)."""
    s = 1 + 2 * PAD
    return np.stack([np.clip((u + PAD) / s, 0.0005, 0.9995), 1.0 - np.clip((v + PAD) / s, 0.0005, 0.9995)], 1)


def room_sheets(structure: list[dict], world: np.ndarray, valid: np.ndarray, depth: np.ndarray, label_map: np.ndarray,
                n_obj: int, rot: np.ndarray, off: np.ndarray, cam_h: float, intr: tuple, image: np.ndarray,
                out_dir: Path) -> list[dict]:
    """Floor, walls and ceiling as flat sheets exactly on their measured planes, trimmed where they meet, textured
    by projecting mesh/room.jpg (the photo with objects painted out) onto them. Where the photo looks through a
    sheet (a window, a doorway, an opening), the sheet gets a hole so the view stays visible."""
    fx, fy, cx, cy = intr
    h, w = depth.shape
    up = np.array([0.0, 1.0, 0.0])
    planes = [(s, rot @ s["normal_cam"], float(s["d"])) for s in structure]  # side(P) > 0 on the camera's side

    def side(P, n, d):
        return (P - off) @ n + d

    # how far the room reaches: measured objects and room surfaces that are on the inside of every plane
    inside = valid & (label_map >= 1) & (label_map <= n_obj + len(structure))
    P = world[inside]
    for _, n, d in planes:
        P = P[side(P, n, d) > -0.1]
    if len(P) < 50:
        P = world[valid]
    lo = np.minimum(np.percentile(P, 1, axis=0), [0.0, 0.0, 0.0]) - [0.3, 0, 0.3]
    hi = np.maximum(np.percentile(P, 99, axis=0), [0.0, 0.0, 0.0]) + [0.3, 0, 0.3]
    ceil = next((p for p in planes if p[0]["label"] == "ceiling"), None)
    top = cam_h - ceil[2] / ceil[1][1] if ceil is not None and ceil[1][1] < -0.5 else max(float(hi[1]), cam_h + 0.6)

    res = []
    for s, n, d in planes:
        pix = label_map == n_obj + 1 + structure.index(s)
        if pix.sum() < 50:
            continue
        if s["label"] in ("floor", "ceiling"):
            if s["id"] != "floor" and s["label"] == "floor":
                # a second ground level covers only where it was seen (a sidewalk, not the whole street)
                lo2, hi2 = world[pix].min(0) - [0.3, 0, 0.3], world[pix].max(0) + [0.3, 0, 0.3]
            else:
                lo2, hi2 = lo, hi
            ext = hi2 - lo2
            step_m = max(0.02, max(ext[0], ext[2]) / 160)
            xs = np.linspace(lo2[0], hi2[0], max(2, int(ext[0] / step_m) + 1))
            zs = np.linspace(lo2[2], hi2[2], max(2, int(ext[2] / step_m) + 1))
            X, Z = np.meshgrid(xs, zs)
            if s["id"] == "floor":
                Y = np.zeros_like(X)
            else:
                # on the measured plane: n.(P - off) + d = 0
                Y = cam_h - (d + n[0] * X + n[2] * Z) / (n[1] if abs(n[1]) > 1e-6 else -1.0)
            G = np.stack([X, Y, Z], -1)
        else:
            nh = np.array([n[0], 0.0, n[2]])
            nh /= np.linalg.norm(nh) + 1e-12
            along = np.array([-nh[2], 0.0, nh[0]])
            corners = np.array([[lo[0], 0, lo[2]], [hi[0], 0, lo[2]], [hi[0], 0, hi[2]], [lo[0], 0, hi[2]]])
            a = corners @ along
            a0, a1 = float(a.min()), float(a.max())
            step_m = max(0.02, max(a1 - a0, top) / 160)
            A, Yv = np.meshgrid(np.linspace(a0, a1, max(2, int((a1 - a0) / step_m) + 1)),
                                np.linspace(0.0, top, max(2, int(top / step_m) + 1)))
            # exactly on the measured plane: n.(P - off) + d = 0 with P = along*a + up*y + nh*c
            c = (n @ off - d - A * (n @ along) - Yv * (n @ up)) / (n @ nh if abs(n @ nh) > 1e-6 else 1.0)
            G = along * A[..., None] + up * Yv[..., None] + nh * c[..., None]
        gh, gw = G.shape[:2]
        flat = G.reshape(-1, 3)
        # trim where it meets the other surfaces
        ok = np.ones(len(flat), bool)
        for s2, n2, d2 in planes:
            if s2 is not s and not (s["label"] == "floor" and s2["label"] == "floor"):  # ground levels don't cut each other
                ok &= side(flat, n2, d2) > -0.05
        if s["label"] == "floor" and s["id"] != "floor":
            # keep the cells near where this level was actually measured
            gx = np.clip(((world[pix][:, 0] - lo2[0]) / step_m).astype(int), 0, len(xs) - 1)
            gz = np.clip(((world[pix][:, 2] - lo2[2]) / step_m).astype(int), 0, len(zs) - 1)
            occ = np.zeros((len(zs), len(xs)), bool)
            occ[gz, gx] = True
            r = 2
            pad = np.pad(occ, r)
            grown = np.zeros_like(occ)
            for dz in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    grown |= pad[r + dz: r + dz + occ.shape[0], r + dx: r + dx + occ.shape[1]]
            ok &= grown.ravel()
        # project into the photo: texture coordinates, and openings the photo sees through
        cam = (flat - off) @ rot
        Zc = np.maximum(cam[:, 2], 0.05)
        u = fx * cam[:, 0] / Zc + cx
        v = fy * cam[:, 1] / Zc + cy
        seen = (cam[:, 2] > 0.05) & (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
        pi = np.clip((v * h).astype(int), 0, h - 1)
        pj = np.clip((u * w).astype(int), 0, w - 1)
        # only walls open up, and only where the photo shows what lies outside (not an object, not the room):
        # depth on ceilings, lights and glossy floors is too unreliable to cut holes from
        lab_px = label_map[pi, pj]
        outside_px = (lab_px == 0) | (lab_px > n_obj + len(structure))
        beyond = (seen & (depth[pi, pj] > cam[:, 2] * 1.08 + 0.1) & outside_px) if s["label"] == "wall" \
            else np.zeros(len(flat), bool)
        ok &= ~beyond
        ok = ok.reshape(gh, gw)
        sel = ok[:-1, :-1] & ok[:-1, 1:] & ok[1:, :-1] & ok[1:, 1:]
        if sel.sum() < 1:
            continue
        vid = np.arange(gh * gw).reshape(gh, gw)
        q00, q01, q10, q11 = vid[:-1, :-1], vid[:-1, 1:], vid[1:, :-1], vid[1:, 1:]
        tri = np.concatenate([np.stack([q00[sel], q10[sel], q01[sel]], 1), np.stack([q01[sel], q10[sel], q11[sel]], 1)])
        used, inv = np.unique(tri.ravel(), return_inverse=True)
        p = flat[used]
        uv = room_uv(u[used], v[used])
        plo, phi = p.min(0), p.max(0)
        origin = np.array([(plo[0] + phi[0]) / 2, plo[1], (plo[2] + phi[2]) / 2])
        name = s["id"]
        info = write_mesh(out_dir / "mesh" / f"{name}.bin", p - origin, inv.reshape(-1, 3).astype(np.uint32), uv=uv)
        colour = np.median(image[pix], axis=0)
        res.append({"id": name, "label": s["label"], "group": "room", "kind": "mesh",
                    "position": origin.round(4).tolist(), "rotation": [0, 0, 0],
                    "size": np.maximum(phi - plo, 0.01).round(4).tolist(),
                    "color": "#%02x%02x%02x" % tuple(int(c) for c in colour),
                    "mesh_url": f"mesh/{name}.bin", "texture_url": "mesh/room.jpg", "mesh_info": info,
                    "pixels": int(pix.sum()), "openings": int(beyond.sum())})

    # What the photo sees through windows and doorways, as one flat backdrop behind it: from a new angle the part
    # of the view that furniture hid in the photo shows the painted-out version instead of a black hole.
    walls = [(n, d) for s, n, d in planes if s["label"] == "wall"]
    if walls:
        out_px = valid.copy()
        behind = np.zeros(int(valid.sum()), bool)
        Pv = world[valid]
        for n, d in walls:
            behind |= side(Pv, n, d) < -0.2
        out_px[valid] = behind
        if out_px.sum() > 0.01 * valid.size:
            zf = float(np.percentile(depth[out_px], 90)) * 1.03
            uu = np.array([-PAD, 1 + PAD, 1 + PAD, -PAD])
            vv = np.array([1 + PAD, 1 + PAD, -PAD, -PAD])
            camp = np.stack([(uu - cx) / fx * zf, (vv - cy) / fy * zf, np.full(4, zf)], 1)
            p = camp @ rot.T + off
            plo, phi = p.min(0), p.max(0)
            origin = np.array([(plo[0] + phi[0]) / 2, plo[1], (plo[2] + phi[2]) / 2])
            info = write_mesh(out_dir / "mesh" / "outside_view.bin", p - origin, np.array([0, 1, 2, 0, 2, 3], np.uint32),
                              uv=room_uv(uu, vv))
            colour = np.median(image[out_px], axis=0)
            res.append({"id": "outside_view", "label": "background", "group": "room", "kind": "mesh",
                        "position": origin.round(4).tolist(), "rotation": [0, 0, 0],
                        "size": np.maximum(phi - plo, 0.01).round(4).tolist(),
                        "color": "#%02x%02x%02x" % tuple(int(c) for c in colour),
                        "mesh_url": "mesh/outside_view.bin", "texture_url": "mesh/room.jpg", "mesh_info": info,
                        "pixels": int(out_px.sum())})
    return res


# ----------------------------------------------------------------------------------------- fit

def _surface_sample(trimesh, v: np.ndarray, f: np.ndarray, n: int) -> np.ndarray:
    if not len(f):
        return v
    m = trimesh.Trimesh(v, f, process=False)
    try:
        return np.asarray(m.sample(n, seed=0))
    except TypeError:  # older trimesh
        return np.asarray(m.sample(n))


def cmd_fit(args) -> dict:
    import trimesh
    from scipy.spatial import cKDTree

    work = Path(args.work)
    cam = json.load(open(work / "work" / "camera.json"))
    rot, off = np.array(cam["rot"]), np.array(cam["off"])
    k = np.array(cam["intrinsics"])
    depth = np.load(work / "work" / "depth.npy").astype(np.float32)
    image = np.asarray(Image.open(work / "work" / "image.png").convert("RGB"))
    pts = np.load(work / "work" / f"{args.id}_points.npy")

    step("fitting the 3D model to the photo", 10, args.id)
    mesh = trimesh.load(args.raw, force="mesh")
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    if len(f) > args.max_faces:
        try:
            simp = mesh.simplify_quadric_decimation(face_count=args.max_faces)
            v, f = np.asarray(simp.vertices, np.float64), np.asarray(simp.faces, np.int64)
        except Exception:
            pass
    v = v - np.array([(v[:, 0].min() + v[:, 0].max()) / 2, v[:, 1].min(), (v[:, 2].min() + v[:, 2].max()) / 2])
    hv = max(1e-6, float(v[:, 1].max()))
    top, bottom = float(np.percentile(pts[:, 1], 99.5)), float(np.percentile(pts[:, 1], 0.5))
    if bottom < 0.15:
        bottom = 0.0  # it stands on the floor
    sc = max(0.02, top - bottom) / hv
    vs = v * sc
    # compare against points spread over the model's surface (not just its vertices, which can be sparse)
    sub = _surface_sample(trimesh, vs, f, 15000)
    px = pts if len(pts) <= 6000 else pts[np.random.default_rng(1).choice(len(pts), 6000, replace=False)]
    cam_pos = off
    best = None
    for yaw in range(0, 360, 15):
        a = math.radians(yaw)
        ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
        vr = sub @ ry.T
        tree = cKDTree(vr)
        # start with the model's centre behind the visible surface, then pull the surfaces together
        t = np.array([np.median(px[:, 0]), bottom, np.median(px[:, 2])])
        view = t - cam_pos
        view[1] = 0
        view /= np.linalg.norm(view) + 1e-9
        t = t + view * (vr[:, 2].max() - vr[:, 2].min()) * 0.25
        for _ in range(10):
            d, i = tree.query(px - t)
            delta = (px - t - vr[i]).mean(0)
            t[0] += delta[0]
            t[2] += delta[2]
        d, _ = tree.query(px - t)
        err = float(np.mean(np.minimum(d, 0.5)))
        if best is None or err < best[0]:
            best = (err, ry, t.copy())
    err, ry, t = best
    wv = vs @ ry.T + t

    # Does the placed model hide things the photo clearly shows in front of it? Then it is the wrong shape
    # (for example a whole counter generated from a cut-out of one end) and the photo mesh should be kept.
    h, w = depth.shape
    mpath = work / "work" / f"{args.id}_mask.png"
    own = np.asarray(Image.open(mpath).convert("L").resize((w, h))) > 127 if mpath.is_file() else np.ones((h, w), bool)
    sw = sub @ ry.T + t
    sc_ = (sw - off) @ rot
    with np.errstate(divide="ignore", invalid="ignore"):
        su = (k[0, 0] * sc_[:, 0] / sc_[:, 2] + k[0, 2]) * w
        sv = (k[1, 1] * sc_[:, 1] / sc_[:, 2] + k[1, 2]) * h
    sin = (sc_[:, 2] > 0.05) & (su >= 0) & (su < w) & (sv >= 0) & (sv < h)
    si, sj = np.clip(sv.astype(int), 0, h - 1), np.clip(su.astype(int), 0, w - 1)
    sd = depth[si, sj]
    blocks = sin & ~own[si, sj] & (sd > 0) & (sc_[:, 2] < sd * 0.92 - 0.08)
    in_front = sin & (sd > 0) & (sc_[:, 2] < sd * 1.06 + 0.05)  # samples the camera would see
    overlap = float(blocks.sum() / max(1, in_front.sum()))

    # dense enough that per-vertex colours from the photo don't smear across big triangles
    try:
        ext = float(np.max(wv.max(0) - wv.min(0)))
        target = max(0.01, ext / 150)
        for _ in range(4):
            e = np.linalg.norm(wv[f[:, 0]] - wv[f[:, 1]], axis=1).max()
            if e <= target or len(f) > 4 * args.max_faces:
                break
            wv, f = trimesh.remesh.subdivide(wv, f)
    except Exception:
        pass

    step("colouring the 3D model from the photo", 60, args.id)
    pc = (wv - off) @ rot  # world -> camera (rot rows are the world axes in camera space)
    z = pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = (k[0, 0] * pc[:, 0] / z + k[0, 2]) * w
        vv = (k[1, 1] * pc[:, 1] / z + k[1, 2]) * h
    inside = (z > 0.05) & (u >= 0) & (u < w) & (vv >= 0) & (vv < h)
    ui, vi = np.clip(u.astype(int), 0, w - 1), np.clip(vv.astype(int), 0, h - 1)
    d_img = depth[vi, ui]
    visible = inside & (d_img > 0) & (z <= d_img * 1.06 + 0.05)
    col = np.zeros((len(wv), 3), np.float32)
    col[visible] = image[vi[visible], ui[visible]] / 255.0
    if visible.any():
        # sides the photo never saw: the object's typical colour, nudged towards the nearest seen colour
        tree = cKDTree(wv[visible])
        _, j = tree.query(wv[~visible])
        typical = np.median(col[visible], axis=0)
        col[~visible] = 0.6 * typical + 0.4 * col[visible][j]
    else:
        col[:] = np.median(image.reshape(-1, 3), 0) / 255.0
    lo, hi = wv.min(0), wv.max(0)
    origin = np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2])
    name = f"{args.id}_3d"
    info = write_mesh(Path(args.work) / "mesh" / f"{name}.bin", wv - origin, f.astype(np.uint32).ravel(), col=col)
    step("done", 100)
    return {"id": args.id, "mesh_url": f"mesh/{name}.bin", "mesh_info": info, "position": origin.round(4).tolist(),
            "size": (hi - lo).round(4).tolist(), "fit_error_m": round(err, 3), "overlap": round(overlap, 3),
            "visible_share": round(float(visible.mean()), 3)}


# ----------------------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["check", "scene", "fit"])
    ap.add_argument("--image")
    ap.add_argument("--out")
    ap.add_argument("--labels", default="[]")
    ap.add_argument("--work")
    ap.add_argument("--id")
    ap.add_argument("--raw")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--moge", default=DEFAULT_MOGE)
    ap.add_argument("--detector", default=DEFAULT_DETECTOR)
    ap.add_argument("--segmenter", default=DEFAULT_SEGMENTER)
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--mesh-side", type=int, default=400)
    ap.add_argument("--texture-side", type=int, default=2048)
    ap.add_argument("--resolution-level", type=int, default=9)
    ap.add_argument("--depth-tol", type=float, default=0.04)
    ap.add_argument("--min-facing", type=float, default=0.12)
    ap.add_argument("--box-threshold", type=float, default=0.3)
    ap.add_argument("--text-threshold", type=float, default=0.25)
    ap.add_argument("--max-objects", type=int, default=40)
    ap.add_argument("--max-faces", type=int, default=60000)
    ap.add_argument("--proxies", default="{}")
    args = ap.parse_args()
    started = time.time()
    try:
        fn = {"check": cmd_check, "scene": build_scene, "fit": cmd_fit}[args.command]
        res = fn(args)
        emit(done=True, ok=True, seconds=round(time.time() - started, 1), result=res)
    except Exception as e:  # report to the backend instead of a bare traceback
        emit(done=True, ok=False, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-3000:])
        sys.exit(1)


if __name__ == "__main__":
    main()
