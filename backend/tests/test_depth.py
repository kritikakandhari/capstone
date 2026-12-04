"""depth: metric maths (synthetic geometry), artifact plumbing with a test-only fake engine, API/ownership/history, and the REAL
Depth Anything V2 Small model on an existing local photo (skipped if the weights/deps are absent)."""
import io, time, zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from conftest import register
from worker import depth as D

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------- metric maths
def _scene():
    yy, xx = np.mgrid[0:60, 0:80]
    return (2.0 + 0.05 * xx + 0.03 * yy).astype(np.float64)  # metric depth in metres


def test_metrics_perfect_up_to_affine_and_not_otherwise():
    gt = _scene()
    pred = 3.7 * (1 / gt) + 0.4          # relative inverse depth with arbitrary scale/shift == affine-invariant ideal
    m = D.depth_metrics(pred, gt, min_valid=100)
    assert m["abs_rel"] < 1e-6 and m["delta1"] == 1.0 and m["rmse"] < 1e-6 and m["spearman_rho"] > 0.999
    rng = np.random.default_rng(0)
    bad = D.depth_metrics(rng.random(gt.shape), gt, min_valid=100)
    assert bad["abs_rel"] > 0.1 and bad["delta1"] < 1.0 and abs(bad["spearman_rho"]) < 0.3


def test_metrics_masks_invalid_and_refuses_when_too_few():
    gt = _scene(); gt[:30] = 0; gt[40:, :10] = np.nan
    pred = 1 / np.where(gt > 0, gt, 1)
    m = D.depth_metrics(pred, gt, min_valid=100)
    assert m["n_valid_pixels"] == int(np.isfinite(gt).sum() - (gt[np.isfinite(gt)] <= 0).sum()) and m["abs_rel"] < 1e-6
    assert D.depth_metrics(pred, np.zeros_like(gt)) is None                  # no valid GT -> no metric, never a number
    with pytest.raises(ValueError):
        D.depth_metrics(pred, gt[:10])


def test_agreement_proxy_is_labelled_and_load_gt():
    d = _scene()
    a = D.agreement_proxy(d, 5 * d + 2)
    assert a["spearman_rho"] > 0.999 and a["kind"] == "proxy_agreement_not_accuracy"
    buf = io.BytesIO(); Image.fromarray((_scene() * 1000).astype(np.uint16)).save(buf, "PNG")
    g = D.load_gt(buf.getvalue(), "x.png", 0.001)
    assert abs(float(g[0, 0]) - 2.0) < 1e-3
    with pytest.raises(ValueError):
        D.load_gt(b"", "x.npy", 1) if False else D.load_gt(io.BytesIO().getvalue() or _rgb_png(), "x.png", 1)


def _rgb_png():
    b = io.BytesIO(); Image.new("RGB", (4, 4)).save(b, "PNG"); return b.getvalue()


class FakeDepth:  # tests only: deterministic gradient, no model
    name, source, device = "fake-depth", "test", "test"
    def load(self): pass
    def estimate(self, img):
        w, h = img.size
        return (np.linspace(0, 1, w)[None, :] + np.linspace(0, 0.5, h)[:, None]).astype(np.float32) + 0.1, dict(model=self.name, device="test", inference_s=0.0, input_size=[w, h])


def test_run_pairs_artifacts_and_gt_only_where_supplied(tmp_path):
    a, b = Image.new("RGB", (64, 48), (10, 80, 120)), Image.new("RGB", (64, 48), (60, 120, 140))
    gt = {"p1": (1 / (np.linspace(0, 1, 64)[None, :] + np.linspace(0, 0.5, 48)[:, None] + 0.1)).astype(np.float32) * 3}
    rep, arts = D.run_pairs(FakeDepth(), [("p1", a, b), ("p2", a, None)], tmp_path, gt=gt)
    assert {"p1__original__depth_color.png", "p1__enhanced__depth_relative.npy", "p2__original__depth_relative_16bit.png"} <= set(arts)
    assert not any(k.startswith("p2__enhanced") for k in arts)
    p1, p2 = rep["items"]
    assert p1["variants"]["original"]["gt_metrics"]["abs_rel"] < 1e-3 and "agreement" in p1
    assert "gt_metrics" not in p2["variants"]["original"] and "agreement" not in p2   # nothing invented without GT / without a pair
    assert np.load(arts["p1__original__depth_relative.npy"]).shape == (48, 64) and rep["kind"] == "relative_inverse_depth"


# ---------------------------------------------------------------- API
def _png(c=(20, 90, 130), size=(96, 64)):
    b = io.BytesIO(); Image.new("RGB", size, c).save(b, "PNG"); return b.getvalue()


@pytest.fixture()
def dc(make_client):
    from app import depth_runner
    c = make_client("", EXECUTOR="none", SFM_EXECUTOR="none", TRAIN_EXECUTOR="none")
    depth_runner.set_engine(FakeDepth())
    yield c, register(c)
    depth_runner.set_engine(None)


def _wait(c, h, did, t=20):
    end = time.time() + t
    while time.time() < end:
        j = c.get(f"/api/depth/{did}", headers=h).json()
        if j["status"] in ("succeeded", "failed", "cancelled"):
            return j
        time.sleep(0.1)
    raise AssertionError(j)


def test_depth_api_flow(dc):
    c, h = dc
    assert c.get("/api/depth/status").json()["ready"]
    gt = io.BytesIO(); Image.fromarray((np.full((64, 96), 2000)).astype(np.uint16)).save(gt, "PNG")
    r = c.post("/api/depth", headers=h, files=[("originals", ("a.png", _png())), ("originals", ("b.png", _png((5, 5, 5)))), ("enhanced", ("a.png", _png((90, 90, 90)))),
                                               ("enhanced", ("b.png", _png()))], )
    assert r.status_code == 201, r.text
    j = _wait(c, h, r.json()["id"])
    assert j["status"] == "succeeded" and j["has_enhanced"] and not j["has_gt"] and "NOT metres" in j["note"]
    assert all("gt_metrics" not in v for it in j["report"]["items"] for v in it["variants"].values())     # no GT -> no accuracy numbers
    names = {a["name"] for a in j["artifacts"]}
    assert {"report.json", "depth_all.zip", "a__enhanced__depth_color.png", "b__original__depth_relative.npy"} <= names
    d = c.get(f"/api/depth/{j['id']}/artifact/a__original__depth_color.png?download=1", headers=h)
    assert d.headers["content-type"] == "image/png" and "attachment" in d.headers["content-disposition"] and d.content[:4] == b"\x89PNG"
    assert zipfile.ZipFile(io.BytesIO(c.get(f"/api/depth/{j['id']}/artifact/depth_all.zip", headers=h).content)).testzip() is None
    assert Image.open(io.BytesIO(c.get(f"/api/depth/{j['id']}/input/enhanced/a", headers=h).content)).size == (96, 64)
    assert c.get(f"/api/depth/{j['id']}", headers=register(c)).status_code == 404            # ownership
    proj = [p for p in c.get("/api/projects", headers=h).json() if p["kind"] == "depth"]
    assert proj and proj[0]["depth"][0]["id"] == j["id"]                                     # history
    assert c.delete(f"/api/projects/{proj[0]['id']}", headers=h).status_code == 204


def test_depth_api_gt_metrics_and_validation(dc):
    c, h = dc
    mk = lambda **kw: c.post("/api/depth", headers=h, **kw)
    assert mk(files=[("originals", ("a.png", _png())), ("enhanced", ("zzz.png", _png()))]).status_code == 400       # enhanced names must match
    assert mk(files=[("originals", ("a.png", _png())), ("gt", ("other.png", b"x"))]).status_code == 400            # GT must match an original
    assert mk(files=[("originals", ("a.png", b"not an image"))]).status_code in (400, 415)
    assert mk(files=[("originals", ("a.png", _png()))], data=dict(gt_scale="0")).status_code == 400
    gt = io.BytesIO(); Image.fromarray(np.full((64, 96), 2000, np.uint16)).save(gt, "PNG")
    r = mk(files=[("originals", ("a.png", _png())), ("gt", ("a.png", gt.getvalue()))], data=dict(gt_scale="0.001"))
    assert r.status_code == 201, r.text
    j = _wait(c, h, r.json()["id"])
    assert j["status"] == "succeeded" and j["has_gt"]
    gm = j["report"]["items"][0]["variants"]["original"]["gt_metrics"]
    assert gm is None or "abs_rel" in gm          # constant GT plane: computed or refused (never invented)


def test_depth_api_wrong_aspect_gt_fails_honestly(dc):
    c, h = dc
    gt = io.BytesIO(); Image.fromarray(np.full((10, 96), 2000, np.uint16)).save(gt, "PNG")
    r = c.post("/api/depth", headers=h, files=[("originals", ("a.png", _png())), ("gt", ("a.png", gt.getvalue()))])
    j = _wait(c, h, r.json()["id"])
    assert j["status"] == "failed" and "aspect ratio" in j["error"]


# ---------------------------------------------------------------- real model (skipped if unavailable)
MODEL = ROOT / "models/depth_anything_v2_small/model.safetensors"
SAMPLE = ROOT / "data/samples/palmyra.jpg"


@pytest.mark.skipif(not (MODEL.exists() and SAMPLE.exists()), reason="Depth Anything V2 Small weights or sample image not present")
def test_real_depth_anything_on_local_photo():
    pytest.importorskip("transformers")
    eng = D.DepthEngine(device="cpu")
    im = Image.open(SAMPLE).convert("RGB")
    d1, meta = eng.estimate(im)
    d2, _ = eng.estimate(im)
    assert d1.shape == (im.height, im.width) and d1.dtype == np.float32 and np.isfinite(d1).all()
    assert d1.std() > 1e-3 and np.array_equal(d1, d2) and meta["kind"] == "relative_inverse_depth"


def test_depth_from_finished_enhancement_job_no_reupload(dc, worker):
    """Chained workflow: depth of an enhancement job's input vs output without downloading/re-uploading anything."""
    from conftest import TOKEN, png_bytes, wait_job
    from app import executors, gpu_link
    c, h = dc
    gpu_link.connect(worker["url"], TOKEN, persist=False)
    p = c.post("/api/projects", files=[("files", ("reef.png", png_bytes((120, 80), (20, 80, 110)), "image/png"))], data={"mode": "aligned", "name": "t"}, headers=h)
    jid = p.json()["jobs"][0]["id"]
    assert wait_job(c, h, jid)["status"] == "succeeded"
    r = c.post("/api/depth", headers=h, data={"from_jobs": [jid]})
    assert r.status_code == 201, r.text
    j = _wait(c, h, r.json()["id"])
    assert j["status"] == "succeeded" and j["has_enhanced"] and j["names"] == ["reef"]
    assert c.post("/api/depth", headers=register(c), data={"from_jobs": [jid]}).status_code == 400    # someone else's job
    assert c.post("/api/depth", headers=h, data={"from_jobs": ["nope"]}).status_code == 400
