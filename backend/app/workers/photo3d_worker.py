"""Photo -> measured 3D scene, run as a separate process.

It runs in a Python that has PyTorch with CUDA (by default ComfyUI Desktop's own .venv, which already has
torch, transformers, numpy, scipy, opencv, trimesh and Pillow), so the backend's venv stays small.

Commands (each prints progress lines "@@{json}" on stdout and ends with "@@{"done": true, ...}"):

  check  [--download]                     what is installed; optionally download the models
  scene  --image IMG --out DIR --labels JSON
         1. MoGe-2 measures the photo: a 3D point for every pixel (metres) and the camera's field of view.
         2. Grounding DINO finds the named things, SAM 2 cuts out each one exactly.
         3. The floor, walls and ceiling are found as flat planes; the scene is turned upright (Y up, floor at 0).
         4. Every object, and the room itself, becomes a mesh textured with its piece of the photo.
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

    out: dict = {"thresh": thresh, "walls": []}
    fl = ransac_plane(p, floor_ok, 400, thresh, rng)
    if fl is not None and fl[2].sum() >= 0.03 * len(p):
        out["floor"] = (fl[0], fl[1])
        up = fl[0]
        rest = p[~fl[2]]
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
    for _ in range(4):
        w = ransac_plane(rest, wall_ok, 250, thresh, rng)
        if w is None or w[2].sum() < 0.04 * len(p):
            break
        n, d = w[0], w[1]
        if d < 0:  # normal points towards the camera side
            n, d = -n, -d
        out["walls"].append((n, d))
        rest = rest[~w[2]]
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


def grid_faces(lab_g: np.ndarray, ok_g: np.ndarray, dep_g: np.ndarray, tol: float):
    """Two triangles per grid cell whose 4 corners are valid, share one label and have no depth jump."""
    a, b = lab_g[:-1, :-1], lab_g[:-1, 1:]
    c, d = lab_g[1:, :-1], lab_g[1:, 1:]
    same = (a == b) & (a == c) & (a == d)
    valid = ok_g[:-1, :-1] & ok_g[:-1, 1:] & ok_g[1:, :-1] & ok_g[1:, 1:]
    ds = np.stack([dep_g[:-1, :-1], dep_g[:-1, 1:], dep_g[1:, :-1], dep_g[1:, 1:]])
    with np.errstate(invalid="ignore", divide="ignore"):
        smooth = ds.max(0) / np.maximum(ds.min(0), 1e-6) < 1 + tol
    return same & valid & smooth, a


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
        lm = label_map[free]
        lm[near] = n_obj + 1 + best[near]
        label_map[free] = lm
        for j, (name, n, d) in enumerate(planes):
            structure.append({"id": name, "label": name.split("_")[0], "normal_cam": n, "d": d})
    bg_id = n_obj + len(planes) + 1
    label_map[valid & (label_map == 0)] = bg_id
    all_items = objects + structure + [{"id": "background", "label": "background"}]

    # --- meshes
    step("building the meshes", 55)
    s = max(1, round(max(w, h) / args.mesh_side))
    gi = np.arange(0, h, s)
    gj = np.arange(0, w, s)
    lab_g = label_map[np.ix_(gi, gj)]
    ok_g = valid[np.ix_(gi, gj)]
    dep_g = np.where(ok_g, depth[np.ix_(gi, gj)], 0.0)
    pos_g = world[np.ix_(gi, gj)]
    cell_ok, cell_lab = grid_faces(lab_g, ok_g, dep_g, args.depth_tol * s)
    gh, gw = lab_g.shape
    vid = np.arange(gh * gw).reshape(gh, gw)
    q00, q01, q10, q11 = vid[:-1, :-1], vid[:-1, 1:], vid[1:, :-1], vid[1:, 1:]
    u_all = ((gj + 0.5) / w)[None, :].repeat(gh, 0).ravel()
    v_all = ((gi + 0.5) / h)[:, None].repeat(gw, 1).ravel()
    pos_all = pos_g.reshape(-1, 3)
    orig_np = np.asarray(original)

    result_objects: list[dict] = []
    for li, item in enumerate(all_items, start=1):
        sel = cell_ok & (cell_lab == li)
        if sel.sum() < 2:
            continue
        tri = np.concatenate([
            np.stack([q00[sel], q10[sel], q01[sel]], 1),
            np.stack([q01[sel], q10[sel], q11[sel]], 1),
        ])
        used, inv = np.unique(tri.ravel(), return_inverse=True)
        idx = inv.reshape(-1, 3).astype(np.uint32)
        p = pos_all[used]
        lo, hi = p.min(0), p.max(0)
        origin = np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2])
        u, v = u_all[used], v_all[used]
        # texture: this object's piece of the full-resolution photo
        x0, x1 = max(0, int(u.min() * w0) - 2), min(w0, int(math.ceil(u.max() * w0)) + 2)
        y0, y1 = max(0, int(v.min() * h0) - 2), min(h0, int(math.ceil(v.max() * h0)) + 2)
        crop = Image.fromarray(orig_np[y0:y1, x0:x1])
        cs = min(1.0, args.texture_side / max(crop.size))
        if cs < 1:
            crop = crop.resize((max(1, round(crop.size[0] * cs)), max(1, round(crop.size[1] * cs))), Image.LANCZOS)
        name = item["id"]
        crop.save(out_dir / "mesh" / f"{name}.jpg", quality=90)
        uv = np.stack([(u * w0 - x0) / max(1, x1 - x0), 1.0 - (v * h0 - y0) / max(1, y1 - y0)], 1)
        info = write_mesh(out_dir / "mesh" / f"{name}.bin", p - origin, idx, uv=uv)
        pix = label_map == li
        colour = np.median(np.asarray(image)[pix], axis=0) if pix.any() else np.array([128, 128, 128])
        kind_group = "room" if item["label"] in STRUCTURE else "objects"
        result_objects.append({
            "id": name, "label": item["label"], "group": kind_group, "kind": "mesh",
            "position": origin.round(4).tolist(), "rotation": [0, 0, 0], "size": (hi - lo).round(4).tolist(),
            "color": "#%02x%02x%02x" % tuple(int(c) for c in colour),
            "mesh_url": f"mesh/{name}.bin", "texture_url": f"mesh/{name}.jpg", "mesh_info": info,
            "pixels": int(pix.sum()),
        })
        if item["label"] not in STRUCTURE:
            # kept for "full 3D": the measured points and a cut-out of the object
            wp = world[pix]
            if len(wp) > 20000:
                wp = wp[rng.choice(len(wp), 20000, replace=False)]
            np.save(out_dir / "work" / f"{name}_points.npy", wp.astype(np.float32))
            save_cutout(original, pix, out_dir / "work" / f"{name}_cutout.png")
    step("filling in the room behind the objects", 80)
    result_objects += backfill(structure, world, valid, label_map, n_obj, np.asarray(image), rot, out_dir)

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
    step("done", 100)
    return {
        "camera": camera, "fov_x": round(fov_x, 2), "objects": result_objects,
        "found": [{"id": o["id"], "label": o["label"], "score": round(o["score"], 3)} for o in objects],
        "structure": [x["id"] for x in structure], "floor_found": "floor" in st, "camera_height": round(cam_h, 3),
        "labels_asked": labels_in,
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


def backfill(structure: list[dict], world: np.ndarray, valid: np.ndarray, label_map: np.ndarray, n_obj: int, image: np.ndarray,
             rot: np.ndarray, out_dir: Path) -> list[dict]:
    """A solid sheet behind every floor/wall/ceiling, in its average colour, so there are no holes behind objects
    when you orbit, and actors have real surfaces to stand on and bump into."""
    res = []
    for j, s in enumerate(structure):
        pix = label_map == n_obj + 1 + j
        if pix.sum() < 50:
            continue
        p = world[pix]
        n = rot @ s["normal_cam"]
        colour = np.median(image[pix], axis=0) / 255.0
        if s["label"] in ("floor", "ceiling"):
            lo, hi = np.percentile(world[valid], [1, 99], axis=0)
            y = float(np.median(p[:, 1])) + (-0.01 if s["label"] == "floor" else 0.01)
            corners = np.array([[lo[0], y, lo[2]], [hi[0], y, lo[2]], [hi[0], y, hi[2]], [lo[0], y, hi[2]]])
        else:
            nh = np.array([n[0], 0.0, n[2]])
            nh /= np.linalg.norm(nh) + 1e-9
            along = np.array([-nh[2], 0.0, nh[0]])
            a = p @ along
            behind = float(np.median(p @ nh)) - 0.02  # 2 cm behind the photo surface (away from the room)
            a0, a1 = np.percentile(a, [0.5, 99.5])
            y1 = float(np.percentile(p[:, 1], 99.5))
            base = nh * behind
            corners = np.array([base + along * a0, base + along * a1, base + along * a1 + [0, y1, 0],
                                base + along * a0 + [0, y1, 0]])
            corners[:2, 1] = 0.0
            corners[2:, 1] = max(y1, 0.5)
        lo, hi = corners.min(0), corners.max(0)
        origin = np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2])
        name = f"{s['id']}_fill"
        info = write_mesh(out_dir / "mesh" / f"{name}.bin", corners - origin, np.array([0, 1, 2, 0, 2, 3], np.uint32),
                          col=np.tile(colour, (4, 1)))
        res.append({"id": name, "label": f"{s['label']} (solid)", "group": "room", "kind": "mesh",
                    "position": origin.round(4).tolist(), "rotation": [0, 0, 0],
                    "size": np.maximum(hi - lo, 0.01).round(4).tolist(),
                    "color": "#%02x%02x%02x" % tuple(int(c * 255) for c in colour),
                    "mesh_url": f"mesh/{name}.bin", "texture_url": None, "mesh_info": info, "pixels": 0})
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

    step("colouring the 3D model from the photo", 60, args.id)
    pc = (wv - off) @ rot  # world -> camera (rot rows are the world axes in camera space)
    h, w = depth.shape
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
        tree = cKDTree(wv[visible])
        _, j = tree.query(wv[~visible])
        col[~visible] = col[visible][j]
    else:
        col[:] = np.median(image.reshape(-1, 3), 0) / 255.0
    lo, hi = wv.min(0), wv.max(0)
    origin = np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2])
    name = f"{args.id}_3d"
    info = write_mesh(Path(args.work) / "mesh" / f"{name}.bin", wv - origin, f.astype(np.uint32).ravel(), col=col)
    step("done", 100)
    return {"id": args.id, "mesh_url": f"mesh/{name}.bin", "mesh_info": info, "position": origin.round(4).tolist(),
            "size": (hi - lo).round(4).tolist(), "fit_error_m": round(err, 3),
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
    ap.add_argument("--box-threshold", type=float, default=0.3)
    ap.add_argument("--text-threshold", type=float, default=0.25)
    ap.add_argument("--max-objects", type=int, default=40)
    ap.add_argument("--max-faces", type=int, default=60000)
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
