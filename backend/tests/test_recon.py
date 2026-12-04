"""Reconstruction API: validation/ownership/limits (no COLMAP run) + real frame extraction on a synthetic video."""
import io
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import png_bytes, register

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from worker import sfm  # noqa: E402

needs_colmap = pytest.mark.skipif(not sfm.colmap_info()["available"], reason="COLMAP binary not installed")


def post(c, h, files, **data):
    return c.post("/api/reconstructions", files=files, data=data, headers=h)


def imgs(n):
    return [("files", (f"i{k}.png", png_bytes(color=(k, 50, 90)), "image/png")) for k in range(n)]


@needs_colmap
def test_validation_and_ownership(make_client):
    c = make_client("", EXECUTOR="none", SFM_EXECUTOR="local", RL_UPLOAD_PER_HOUR=1000)
    h = register(c)
    assert c.get("/api/reconstruction/status").json()["ready"] is True
    assert post(c, h, imgs(2)).status_code == 400                       # <3 images
    assert post(c, h, [("files", ("a.gif", b"GIF89a", "image/gif"))] * 3).status_code == 415
    assert post(c, h, imgs(2) + [("files", ("v.mp4", b"x", "video/mp4"))]).status_code == 400  # mixed
    bad = imgs(3)[:2] + [("files", ("bad.png", b"notanimage", "image/png"))]
    assert post(c, h, bad).status_code == 400
    assert post(c, h, imgs(3), params='{"fps": 999}').status_code == 400
    assert post(c, h, imgs(3), params='{"matcher": "rm -rf"}').status_code == 400
    assert c.get("/api/projects", headers=h).json() == []               # nothing created by rejected uploads


@needs_colmap
def test_create_history_cancel_delete(make_client):
    c = make_client("", EXECUTOR="none", SFM_EXECUTOR="local", RUN_JOB_RUNNER="false", RL_UPLOAD_PER_HOUR=1000)
    h, h2 = register(c, "a@example.com"), register(c, "b@example.com")
    r = post(c, h, imgs(4), name="scene")
    assert r.status_code == 201, r.text
    rid, pid = r.json()["id"], r.json()["project_id"]
    assert r.json()["status"] == "queued" and r.json()["input_kind"] == "image"
    assert c.get(f"/api/reconstructions/{rid}", headers=h2).status_code == 404
    p = c.get("/api/projects", headers=h).json()[0]
    assert p["kind"] == "reconstruct" and p["n_active"] == 1
    assert c.delete(f"/api/projects/{pid}", headers=h).status_code == 409
    assert c.post(f"/api/reconstructions/{rid}/cancel", headers=h).json()["status"] == "cancelled"
    assert c.get(f"/api/reconstructions/{rid}/artifact/poses.json", headers=h).status_code == 404  # nothing fabricated
    assert c.delete(f"/api/projects/{pid}", headers=h).status_code == 204


def test_video_frame_extraction_rejects_blur_and_duplicates(tmp_path):
    import cv2
    rng = np.random.default_rng(0)
    base = (rng.random((240, 320, 3)) * 255).astype(np.uint8)
    base = cv2.GaussianBlur(base, (0, 0), 1.2)
    frames = []
    for k in range(30):                                    # moving textured scene
        M = np.float32([[1, 0, k * 6], [0, 1, k * 2]])
        frames.append(cv2.warpAffine(base, M, (320, 240), borderMode=cv2.BORDER_REFLECT))
    frames = frames[:10] + [frames[9]] * 5 + frames[10:20] + [cv2.GaussianBlur(f, (0, 0), 9) for f in frames[20:25]] + frames[25:]
    v = tmp_path / "t.avi"
    w = cv2.VideoWriter(str(v), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
    for f in frames:
        w.write(f)
    w.release()
    manifest, rep = sfm.extract_frames(v, tmp_path / "frames", dict(sfm.DEFAULTS, fps=10, max_frames=100))
    assert 0 < len(manifest) < len(frames)
    assert rep["rejected_duplicate"] >= 4 and rep["rejected_blur"] >= 3, rep
    assert all((m["width"], m["height"]) == (320, 240) for m in manifest)  # aspect/resolution preserved


def _silent(tmp_path, **kw):
    log = open(tmp_path / "l.log", "w")
    return sfm.run_colmap([sys.executable, "-c", "import time; time.sleep(60)"], log, kw.get("cancelled"), kw.get("timeout_s", 60), tick=0.1)


def test_silent_subprocess_times_out(tmp_path):
    import time
    t = time.time()
    with pytest.raises(sfm.SfmError, match="timed out"):
        _silent(tmp_path, timeout_s=1)
    assert time.time() - t < 10


def test_silent_subprocess_cancels(tmp_path):
    import time
    t = time.time()
    with pytest.raises(sfm.SfmCancelled):
        _silent(tmp_path, cancelled=lambda: time.time() - t > 1)
    assert time.time() - t < 10



def test_pycolmap_shim_is_used_when_no_colmap_binary(monkeypatch):
    pycolmap = pytest.importorskip("pycolmap")
    from worker import sfm
    monkeypatch.delenv("COLMAP_BIN", raising=False)
    monkeypatch.setattr(sfm.shutil, "which", lambda *_a, **_k: None)
    monkeypatch.setattr(sfm, "ROOT", sfm.ROOT / "nonexistent")
    assert sfm.find_colmap() == "pycolmap"
    info = sfm.colmap_info()
    assert info["available"] and info["gpu"] is False and pycolmap.__version__ in info["version"]
