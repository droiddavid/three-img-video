"""The worker's geometry on a synthetic room (no models needed): upright frame, floor, walls, object size, fitting."""
import json
import math
import sys
import types
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
trimesh = pytest.importorskip("trimesh")
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app" / "workers"))
import photo3d_worker as W  # noqa: E402


def _room(h=240, w=320, cam_h=1.5, pitch_deg=-10.0):
    fy = 0.5 / math.tan(math.radians(30))
    fx = fy * h / w
    c = np.array([0.0, cam_h, 0.0])
    p = math.radians(pitch_deg)
    f = np.array([0, math.sin(p), -math.cos(p)])
    r = np.array([1.0, 0, 0])
    dn = np.cross(f, r)
    uu, vv = np.meshgrid((np.arange(w) + 0.5) / w, (np.arange(h) + 0.5) / h)
    d = ((uu - 0.5) / fx)[..., None] * r + ((vv - 0.5) / fy)[..., None] * dn + f
    best = np.full((h, w), np.inf)
    lab = np.zeros((h, w), int)
    for axis, val, tag in ((1, 0.0, 1), (1, 3.0, 2), (2, -5.0, 3), (0, -3.0, 4), (0, 3.0, 5)):
        t = (val - c[axis]) / d[..., axis]
        ok = (t > 0) & (t < best)
        best[ok], lab[ok] = t[ok], tag
    lo, hi = np.array([0.0, 0, -3.5]), np.array([1.0, 1.0, -2.5])
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (lo - c) / d, (hi - c) / d
    tn, tf = np.nanmax(np.minimum(t1, t2), -1), np.nanmin(np.maximum(t1, t2), -1)
    ok = (tn < tf) & (tn > 0) & (tn < best)
    best[ok], lab[ok] = tn[ok], 9
    rel = d * best[..., None]
    pts = np.stack([rel @ r, rel @ dn, rel @ f], -1).astype(np.float32)
    img = np.zeros((h, w, 3), np.uint8)
    for k, col in {1: (150, 110, 70), 2: (240, 240, 235), 3: (220, 210, 190), 4: (200, 200, 180), 5: (200, 200, 180),
                   9: (180, 30, 30)}.items():
        img[lab == k] = col
    return pts, lab, img, np.array([[fx, 0, 0.5], [0, fy, 0.5], [0, 0, 1]])


def test_scene_and_fit(tmp_path, monkeypatch):
    pts, lab, img, k = _room()
    Image.fromarray(img).save(tmp_path / "in.png")
    monkeypatch.setattr(W, "measure", lambda image, args, device: {"points": pts, "mask": np.ones(lab.shape, bool), "intrinsics": k})
    monkeypatch.setattr(W, "device_name", lambda r: "cpu")
    monkeypatch.setattr(W, "detect", lambda image, labels, args, device: [{"label": "box", "box": np.array([0, 0, 9, 9.]), "score": 0.9}])
    monkeypatch.setattr(W, "segment", lambda image, dets, args, device: [lab == 9])
    a = types.SimpleNamespace(image=str(tmp_path / "in.png"), out=str(tmp_path / "out"), labels='["box", "wall"]', device="cpu",
                              moge="", detector="", segmenter="", max_side=1024, mesh_side=200, texture_side=512,
                              resolution_level=9, depth_tol=0.04, box_threshold=.3, text_threshold=.25, max_objects=40,
                              max_faces=60000)
    res = W.build_scene(a)
    assert res["floor_found"] and abs(res["camera_height"] - 1.5) < 0.05
    assert res["labels_asked"] == ["box"]
    objs = {o["id"]: o for o in res["objects"]}
    box = objs["box"]
    assert np.allclose(box["position"][0], 0.5, atol=0.05) and abs(box["position"][1]) < 0.05
    assert np.allclose(box["size"], [1, 1, 1], atol=0.2)  # only the visible faces are measured
    assert "floor" in objs and "wall_1" in objs and "floor_fill" in objs
    info = box["mesh_info"]
    size = (tmp_path / "out" / box["mesh_url"]).stat().st_size
    assert size == 4 * (info["vertices"] * 5 + info["indices"])
    assert abs(res["camera"]["fov"] - 60) < 0.5

    trimesh.creation.box(extents=(1, 1, 1)).export(tmp_path / "raw.glb")
    fit = W.cmd_fit(types.SimpleNamespace(work=str(tmp_path / "out"), id="box", raw=str(tmp_path / "raw.glb"), max_faces=60000))
    assert np.allclose(fit["position"], [0.5, 0, -3.0], atol=0.1)
    assert fit["fit_error_m"] < 0.05
    json.dumps(fit)
