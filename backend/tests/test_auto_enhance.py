"""Default enhancement: adaptive CPU pipeline on the actual upload (no GPU worker, no demo substitution), depth map, large images, consecutive uploads."""
import io, time
import numpy as np
import pytest
from PIL import Image
from test_api import register


def greenish(size=(320, 240), seed=1):
    r = np.random.default_rng(seed)
    base = np.linspace(0.2, 0.7, size[0])[None, :, None] * np.ones((size[1], 1, 3))
    img = base * np.array([0.15, 0.8, 0.45]) + r.normal(0, 0.01, (size[1], size[0], 3))     # green cast, little red
    b = io.BytesIO(); Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(b, "PNG"); return b.getvalue()


def wait(c, h, pid, t=900):
    end = time.time() + t
    while time.time() < end:
        p = c.get(f"/api/projects/{pid}", headers=h).json()
        if all(j["status"] not in ("queued", "running") and (j["status"] != "succeeded" or "depth" in j["meta"] or "depth_error" in j["meta"]) for j in p["jobs"]):
            return p
        time.sleep(1)
    raise AssertionError("job did not finish")


def test_default_mode_runs_on_cpu_without_gpu(make_client):
    c = make_client("", token="", executor="none")            # no GPU worker, no Kaggle
    h = register(c)
    r = c.post("/api/projects", headers=h, files=[("files", ("a.png", greenish(), "image/png"))])
    assert r.status_code == 201, r.text
    p = wait(c, h, r.json()["id"]); j = p["jobs"][0]
    assert j["status"] == "succeeded", j
    m = j["meta"]
    assert m["options"]["mode"] == "auto" and m["source"] == "local_cpu" and "DiffWater" not in m["model"]
    assert m["restoration"]["pipeline"] == "adaptive_classical_cpu" and m["restoration"]["steps"]
    out = c.get(f"/api/jobs/{j['id']}/image/restored", headers=h); orig = c.get(f"/api/jobs/{j['id']}/image/original", headers=h)
    a, b = Image.open(io.BytesIO(orig.content)), Image.open(io.BytesIO(out.content))
    assert a.size == b.size == (320, 240)
    assert np.asarray(b, float).mean(axis=(0, 1))[0] > np.asarray(a, float).mean(axis=(0, 1))[0]      # red restored on a red-depleted image
    assert "depth" in m and c.get(f"/api/jobs/{j['id']}/image/depth", headers=h).status_code == 200


def test_two_consecutive_uploads_and_large_image(make_client):
    c = make_client("", token="", executor="none")
    h = register(c)
    for sz, seed in (((300, 200), 2), ((2600, 1700), 3)):         # the large one is downscaled to <=2048 for processing, aspect preserved
        r = c.post("/api/projects", headers=h, files=[("files", ("x.png", greenish(sz, seed), "image/png"))])
        assert r.status_code == 201, r.text
        j = wait(c, h, r.json()["id"], 300)["jobs"][0]
        assert j["status"] == "succeeded", j
        b = Image.open(io.BytesIO(c.get(f"/api/jobs/{j['id']}/image/restored", headers=h).content))
        assert abs(b.width / b.height - sz[0] / sz[1]) < 0.01 and max(b.size) <= 2048


def test_gpu_method_is_optional_and_refused_when_unavailable(make_client):
    c = make_client("", token="", executor="none")
    h = register(c)
    r = c.post("/api/projects", headers=h, data={"mode": "aligned"}, files=[("files", ("a.png", greenish(), "image/png"))])
    assert r.status_code == 503 and "automatic CPU" in r.text


def test_depth_to_ply_is_valid_and_labelled():
    import numpy as np
    from app.restore_post import depth_to_ply
    h, w = 120, 160
    d01 = np.tile(np.linspace(0, 1, w, dtype=np.float32), (h, 1))
    rgb = np.full((h, w, 3), 90, np.uint8)
    data, info = depth_to_ply(rgb, d01)
    head, body = data.split(b"end_header\n", 1)
    assert b"binary_little_endian" in head and b"not metric" in head
    assert len(body) == info["points"] * 15 and info["points"] > 1000
    z = np.frombuffer(body, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("c", "u1", 3)])["z"]
    assert z.max() < 0 and np.isfinite(z).all()


def test_depth_grid_shape_and_range():
    import numpy as np
    from app.restore_post import depth_grid
    d01 = np.random.default_rng(0).random((300, 500)).astype("float32")
    b, gw, gh = depth_grid(d01)
    a = np.frombuffer(b, dtype="<f2")
    assert (gw, gh) == (360, 216) and a.size == gw * gh and 0 <= float(a.min()) and float(a.max()) <= 1
