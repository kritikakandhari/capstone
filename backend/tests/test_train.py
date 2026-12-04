"""(CPU-testable parts): dataset prep/validation, geometry-preserving enhancement transfer, experiment configs,
training-job failure honesty on a host without CUDA/Nerfstudio. No training is run here."""
import io, sys, time, zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from worker import enhance_aligned, experiments, ns_data  # noqa: E402
from worker.train import TrainManager, env_info  # noqa: E402

REAL = ROOT / "runs/sfm_seathru"
real = pytest.mark.skipif(not (REAL / "input.zip").exists() or not (REAL / "work/artifacts/sparse_model.zip").exists(), reason="run artifacts not present")


@real
def test_real_dataset_prepare_validate_and_enhanced_geometry(tmp_path):
    ds = tmp_path / "ds"
    names = ns_data.prepare_dataset(REAL / "input.zip", REAL / "work/artifacts/sparse_model.zip", ds)
    man = ns_data.validate_dataset(ds)
    assert man["n_images"] == len(names) == 29 and man["eval_names"] and len(man["eval_names"]) == 4
    assert sorted((ds / "sparse/0").iterdir())[0].suffix == ".txt" and man["aspect_ratios"] == [1.5005]
    # an enhanced set with different pixel dimensions (e.g. raw 256x256 DiffWater output) must be rejected
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        for n in names:
            b = io.BytesIO(); Image.new("RGB", (256, 256)).save(b, "PNG"); z.writestr(n, b.getvalue())
    with pytest.raises(ns_data.DatasetError, match="geometry"):
        ns_data.add_enhanced(ds, bad, man)
    # a same-size set is accepted
    good = tmp_path / "good.zip"
    with zipfile.ZipFile(good, "w") as z:
        for r in man["images"]:
            b = io.BytesIO(); Image.new("RGB", (r["width"], r["height"])).save(b, "PNG"); z.writestr(r["name"], b.getvalue())
    assert len(ns_data.add_enhanced(ds, good, man)) == 29


@real
def test_validation_catches_size_mismatch(tmp_path):
    ds = tmp_path / "ds"
    names = ns_data.prepare_dataset(REAL / "input.zip", REAL / "work/artifacts/sparse_model.zip", ds)
    Image.new("RGB", (100, 100)).save(ds / "images" / names[0])
    with pytest.raises(ns_data.DatasetError, match="camera was estimated"):
        ns_data.validate_dataset(ds)


def test_transfer_residual_preserves_geometry_and_detail():
    """Plumbing test with a stand-in 'enhancer' (constant +20 gain). Checks size/alignment maths only, not enhancement quality."""
    rng = np.random.default_rng(1)
    orig = Image.fromarray((rng.random((90, 137, 3)) * 200).astype(np.uint8))   # non-square on purpose
    o256 = np.asarray(orig.resize((256, 256), Image.BICUBIC), dtype=np.float32)
    enh = Image.fromarray(np.clip(o256 + 20, 0, 255).astype(np.uint8))
    out, st = enhance_aligned.transfer_residual(orig, enh)
    assert out.size == orig.size
    d = np.asarray(out, np.float32) - np.asarray(orig, np.float32)
    assert abs(d.mean() - 20) < 1.0 and d.std() < 1.0          # uniform correction, high-frequency content untouched
    same, st0 = enhance_aligned.transfer_residual(orig, orig.resize((256, 256), Image.BICUBIC))
    assert np.abs(np.asarray(same, np.float32) - np.asarray(orig, np.float32)).max() <= 1  # no-op enhancer -> unchanged


def test_experiment_configs_identical_except_method_and_images(tmp_path):
    a = {e: experiments.train_args(e, "smoke", tmp_path / "ds", tmp_path / "o") for e in experiments.EXPERIMENTS}
    strip = lambda x: [str(v) for v in x if str(v) not in ("nerfacto", "splatfacto", "images", "images_enhanced", "E1", "E2", "E3", "E4")]
    assert strip(a["E1"]) == strip(a["E2"]) == strip(a["E3"]) == strip(a["E4"])   # same seed/iters/split/downscale/camera-opt off
    assert "images_enhanced" in a["E2"] and "images_enhanced" in a["E4"] and "images" in a["E1"] and "images" in a["E3"]
    assert a["E1"][1] == a["E2"][1] == "nerfacto" and a["E3"][1] == a["E4"][1] == "splatfacto"
    assert a["E1"][a["E1"].index("--pipeline.model.camera-optimizer.mode") + 1] == "off"


def test_train_job_fails_honestly_without_cuda(tmp_path):
    if env_info()["available"]:
        pytest.skip("this host can really train")
    m = TrainManager(tmp_path)
    z = tmp_path / "x.zip"; zipfile.ZipFile(z, "w").close()
    jid = m.submit("E1", "smoke", z, z)
    for _ in range(50):
        s = m.state(jid)
        if s["status"] in ("failed", "succeeded"):
            break
        time.sleep(0.1)
    assert s["status"] == "failed" and "CUDA" in s["error"] and not s["artifacts"] and s["report"] is None


def test_worker_http_train_endpoints_honest_without_cuda(worker, make_client):
    """Real worker HTTP app + backend RemoteTrain: multipart upload works and a CUDA-less host reports/fails honestly."""
    if env_info()["available"]:
        pytest.skip("this host can really train")
    from conftest import TOKEN
    make_client(worker["url"])
    from app import train_exec
    from app.config import get_settings
    rt = train_exec.RemoteTrain(get_settings())
    h = rt.health()
    assert h["ready"] is False and "CUDA" in h["message"]
    rid = rt.submit("E2", "smoke", b"PK\x05\x06" + b"\0" * 18, b"PK\x05\x06" + b"\0" * 18)
    for _ in range(50):
        s = rt.state(rid)
        if s["status"] != "queued" and s["status"] != "running":
            break
        time.sleep(0.1)
    assert s["status"] == "failed" and "CUDA" in s["error"] and s["artifacts"] == []
    rt.cancel(rid)
    assert rt.state(rid) is None
