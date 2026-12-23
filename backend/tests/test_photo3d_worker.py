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


def _room(h=240, w=320, cam_h=1.5, pitch_deg=-10.0, win=False):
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
    if win:  # a window in the back wall (x -1..1, y 1..2.5) looking out to a garden at z = -15
        hit = c + d * best[..., None]
        hole = (lab == 3) & (np.abs(hit[..., 0]) < 1) & (hit[..., 1] > 1) & (hit[..., 1] < 2.5)
        t = (-15.0 - c[2]) / d[..., 2]
        best[hole], lab[hole] = t[hole], 7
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
                   7: (60, 160, 60), 9: (180, 30, 30)}.items():
        img[lab == k] = col
    return pts, lab, img, np.array([[fx, 0, 0.5], [0, fy, 0.5], [0, 0, 1]])


def _verts(out, o):
    n = o["mesh_info"]["vertices"]
    raw = np.frombuffer((out / o["mesh_url"]).read_bytes()[: n * 12], "<f4").reshape(n, 3)
    return raw + np.array(o["position"])


def _run(tmp_path, monkeypatch, pts, lab, img, k, labels='["box", "wall"]', proxies="{}"):
    Image.fromarray(img).save(tmp_path / "in.png")
    monkeypatch.setattr(W, "measure", lambda image, args, device: {"points": pts, "mask": np.isfinite(pts).all(-1), "intrinsics": k})
    monkeypatch.setattr(W, "device_name", lambda r: "cpu")
    monkeypatch.setattr(W, "detect", lambda image, labels, args, device: [{"label": "box", "box": np.array([0, 0, 9, 9.]), "score": 0.9}])
    monkeypatch.setattr(W, "segment", lambda image, dets, args, device: [lab == 9])
    a = types.SimpleNamespace(image=str(tmp_path / "in.png"), out=str(tmp_path / "out"), labels=labels, device="cpu",
                              moge="", detector="", segmenter="", max_side=1024, mesh_side=200, texture_side=512,
                              resolution_level=9, depth_tol=0.04, min_facing=0.12, box_threshold=.3, text_threshold=.25,
                              max_objects=40, max_faces=60000, proxies=proxies)
    return W.build_scene(a)


def test_window_stays_open(tmp_path, monkeypatch):
    """A window in the back wall: the photo sees a garden 10 m further; the wall sheet must have a hole there."""
    pts, lab, img, k = _room(win=True)
    res = _run(tmp_path, monkeypatch, pts, lab, img, k)
    walls = [o for o in res["objects"] if o["label"] == "wall"]
    back = [o for o in walls if o["size"][2] < 0.2]
    assert back, [o["size"] for o in walls]
    v = _verts(tmp_path / "out", back[0])
    inside = (np.abs(v[:, 0]) < 0.8) & (v[:, 1] > 1.2) & (v[:, 1] < 2.3)
    assert not inside.any()  # the window area is open
    assert ((np.abs(v[:, 0]) < 0.8) & (v[:, 1] < 0.8)).any()  # the wall below it is there
    assert back[0]["openings"] > 0
    # the garden seen through it is one whole piece (none of it mistaken for the walls' extended planes)
    from PIL import Image as I
    bg = next(o for o in res["objects"] if o["id"] == "background")
    alpha = np.asarray(I.open(tmp_path / "out" / bg["texture_url"]))[..., 3]
    inner = alpha[alpha.shape[0] // 4: -alpha.shape[0] // 4, alpha.shape[1] // 4: -alpha.shape[1] // 4]
    assert (inner > 128).mean() > 0.97
    assert any(o["id"] == "outside_view" for o in res["objects"])


def test_scene_and_fit(tmp_path, monkeypatch):
    pts, lab, img, k = _room()
    res = _run(tmp_path, monkeypatch, pts, lab, img, k)
    assert res["floor_found"] and abs(res["camera_height"] - 1.5) < 0.05
    assert res["labels_asked"] == ["box"]
    objs = {o["id"]: o for o in res["objects"]}
    box = objs["box"]
    assert np.allclose(box["position"][0], 0.5, atol=0.05) and abs(box["position"][1]) < 0.05
    assert np.allclose(box["size"], [1, 1, 1], atol=0.2)  # only the visible faces are measured
    assert "floor" in objs and "wall_1" in objs
    assert objs["floor"]["texture_url"] == "mesh/room.jpg" and box["texture_url"] == "mesh/box.png"
    assert (tmp_path / "out" / "mesh" / "room.jpg").exists()
    assert Image.open(tmp_path / "out" / "mesh" / "box.png").mode == "RGBA"
    # floor and walls lie exactly on their planes (flat), and stay inside the room
    fl = _verts(tmp_path / "out", objs["floor"])
    assert np.abs(fl[:, 1]).max() < 1e-3
    assert fl[:, 0].min() > -3.1 and fl[:, 0].max() < 3.1 and fl[:, 2].min() > -5.1
    info = box["mesh_info"]
    size = (tmp_path / "out" / box["mesh_url"]).stat().st_size
    assert size == 4 * (info["vertices"] * 5 + info["indices"])
    assert abs(res["camera"]["fov"] - 60) < 0.5

    trimesh.creation.box(extents=(1, 1, 1)).export(tmp_path / "raw.glb")
    fit = W.cmd_fit(types.SimpleNamespace(work=str(tmp_path / "out"), id="box", raw=str(tmp_path / "raw.glb"), max_faces=60000))
    assert np.allclose(fit["position"], [0.5, 0, -3.0], atol=0.1)
    assert fit["fit_error_m"] < 0.05 and fit["overlap"] < 0.12
    json.dumps(fit)


def _street(h=240, w=360, cam_h=1.6, pitch_deg=-8.0):
    """A street: road (y 0, |x| < 4), raised sidewalks (y 0.15, 4 < |x| < 8), shop fronts at x = +-8, sky above."""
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
    with np.errstate(divide="ignore", invalid="ignore"):
        for y, tag, keep in ((0.0, 1, lambda x: np.abs(x) < 4), (0.15, 2, lambda x: (np.abs(x) >= 4) & (np.abs(x) < 8))):
            t = (y - c[1]) / d[..., 1]
            x = c[0] + t * d[..., 0]
            z = c[2] + t * d[..., 2]
            ok = (t > 0) & keep(x) & (z > -80) & (t < best)
            best[ok], lab[ok] = t[ok], tag
        for xw in (-8.0, 8.0):
            t = (xw - c[0]) / d[..., 0]
            yy = c[1] + t * d[..., 1]
            z = c[2] + t * d[..., 2]
            ok = (t > 0) & (yy < 10) & (yy > 0.15) & (z > -80) & (t < best)
            best[ok], lab[ok] = t[ok], 3
    lo, hi = np.array([1.0, 0, -18.0]), np.array([3.5, 3.2, -6.0])  # a bus in the right lane
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (lo - c) / d, (hi - c) / d
    tn, tf = np.nanmax(np.minimum(t1, t2), -1), np.nanmin(np.maximum(t1, t2), -1)
    ok = (tn < tf) & (tn > 0) & (tn < best)
    best[ok], lab[ok] = tn[ok], 9
    rel = d * best[..., None]
    pts = np.stack([rel @ r, rel @ dn, rel @ f], -1).astype(np.float32)
    pts[~np.isfinite(best)] = np.nan  # sky: no depth
    img = np.zeros((h, w, 3), np.uint8)
    for k, col in {0: (150, 190, 230), 1: (70, 70, 75), 2: (170, 165, 160), 3: (180, 120, 90), 9: (30, 90, 200)}.items():
        img[lab == k] = col
    return pts, lab, img, np.array([[fx, 0, 0.5], [0, fy, 0.5], [0, 0, 1]])


def test_street_has_road_and_raised_sidewalks(tmp_path, monkeypatch):
    pts, lab, img, k = _street()
    res = _run(tmp_path, monkeypatch, pts, lab, img, k)
    assert res["floor_found"] and abs(res["camera_height"] - 1.6) < 0.1
    objs = {o["id"]: o for o in res["objects"]}
    assert "floor" in objs and "floor_2" in objs, list(objs)
    road = _verts(tmp_path / "out", objs["floor"])
    assert np.abs(road[:, 1]).max() < 1e-3
    side = _verts(tmp_path / "out", objs["floor_2"])
    assert abs(np.median(side[:, 1]) - 0.15) < 0.05  # the kerb height
    assert (np.abs(side[:, 0]) > 3).mean() > 0.9  # only where the sidewalk is, not over the road
    bus = objs["box"]
    assert abs(bus["position"][0] - 2.25) < 0.4 and bus["size"][1] > 2.5


def test_bus_body_reaches_its_real_length(tmp_path, monkeypatch):
    """Only the bus's back and part of a side are in the photo; its body is the real bus, lined up with them."""
    pts, lab, img, k = _street()
    res = _run(tmp_path, monkeypatch, pts, lab, img, k, proxies=json.dumps({"box": {"size": [2.5, 3.2, 12.0], "shape": "box"}}))
    body = next(o for o in res["objects"] if o["id"] == "box_body")
    assert body["kind"] == "box"
    size = sorted(body["size"][::2])
    assert 2.2 < size[0] < 2.8 and 11 < size[1] < 12.5, body
    assert abs(body["position"][0] - 2.25) < 0.4 and -13.5 < body["position"][2] < -10.5, body
    assert 2.9 < body["size"][1] < 3.3
