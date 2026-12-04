"""monitored subprocess runner, scoped checkpoint trust, resumable enhancement, recovery + import of real results,
results API. Metrics/PLY/checkpoint files below are SYNTHETIC test fixtures (arbitrary numbers) used only to exercise validation code."""
import io, json, struct, sys, time, zipfile
from pathlib import Path

import pytest
from PIL import Image

from conftest import register
from test_training_api import env, wait  # noqa: F401  (fixture)
from worker import enhance_aligned, ns_data, proc, recover, trusted_ckpt


# ---------------------------------------------------------------- proc
def _run(tmp_path, code, **kw):
    log = open(tmp_path / "p.log", "w")
    return proc.run_monitored([sys.executable, "-c", code], log, kw.pop("cancelled", None), kw.pop("timeout_s", 30), **kw)


def test_error_label_is_the_stage_not_colmap(tmp_path):
    with pytest.raises(proc.ProcError) as e:
        _run(tmp_path, "print('boom: CUDA out of memory'); raise SystemExit(3)", label="Training")
    m = str(e.value)
    assert m.startswith("Training:") and "code 3" in m and "CUDA out of memory" in m and "COLMAP" not in m


def test_stdin_closed_and_prompt_detected(tmp_path):
    _run(tmp_path, "import sys; assert sys.stdin.read() == ''", label="X")  # EOF immediately, never blocks
    t = time.time()
    with pytest.raises(proc.ProcError, match="interactive input"):
        _run(tmp_path, "import time; print('Would you like to downscale the images now? [y/N]', flush=True); time.sleep(60)", label="Training")
    assert time.time() - t < 10


def test_heartbeat_and_timeout(tmp_path):
    beats = []
    with pytest.raises(proc.ProcError, match="Training: timed out after"):
        _run(tmp_path, "import time; time.sleep(60)", label="Training", timeout_s=2.5, heartbeat_s=0.5, tick=0.1, on_heartbeat=lambda a, b: beats.append(b))
    assert len(beats) >= 2 and "[heartbeat]" in (tmp_path / "p.log").read_text()


def test_cancel(tmp_path):
    with pytest.raises(proc.ProcCancelled):
        _run(tmp_path, "import time; time.sleep(60)", cancelled=lambda: True)


# ---------------------------------------------------------------- scoped checkpoint trust
class Weird:  # a non-tensor python object, like Nerfstudio checkpoints contain
    def __init__(self):
        self.v = 1


def test_trusted_checkpoint_scope(tmp_path, monkeypatch):
    import torch
    orig = torch.load
    try:
        run = tmp_path / "run"; run.mkdir()
        good, other = run / "step-000.ckpt", tmp_path / "step-001.ckpt"
        torch.save({"w": torch.zeros(2), "o": Weird()}, good); torch.save({"o": Weird()}, other)
        trusted_ckpt.install([str(run)])
        with pytest.raises(Exception):               # not registered -> PyTorch's safe default still applies
            torch.load(good, map_location="cpu")
        trusted_ckpt.register(run, [good])
        assert torch.load(good, map_location="cpu")["o"].v == 1   # trusted + hash verified
        with pytest.raises(Exception):               # same content class but outside trusted dir
            torch.load(other, map_location="cpu")
        with open(good, "ab") as f:
            f.write(b"x")                            # tampered after registration -> refused
        with pytest.raises(Exception):
            torch.load(good, map_location="cpu")
        assert torch.load.__wrapped__ is orig
    finally:
        torch.load = orig; trusted_ckpt._installed = False


# ---------------------------------------------------------------- predownscale (no interactive prompt)
def test_predownscale_creates_dir_nerfstudio_expects(tmp_path):
    (tmp_path / "images").mkdir()
    Image.new("RGB", (101, 51), (10, 20, 30)).save(tmp_path / "images" / "a.jpg")
    r = ns_data.predownscale(tmp_path, "images", 2)
    with Image.open(tmp_path / "images_2" / "a.jpg") as im:
        assert im.size == (50, 25) and r["n_images"] == 1   # floor rounding, same as Nerfstudio
    assert ns_data.predownscale(tmp_path, "images", 1)["method"] == "none"


# ---------------------------------------------------------------- resumable enhancement
class CountEngine:  # stand-in enhancer (+20 gain), tests only
    name, sha = "count-engine", "abc"
    def __init__(self): self.calls = 0
    def load(self): pass
    def enhance(self, img, progress=None, cancelled=None, seed=0):
        import numpy as np
        self.calls += 1
        return Image.fromarray(np.clip(np.asarray(img, dtype=int) + 20, 0, 255).astype("uint8")), dict(inference_s=0.0)


def test_enhancement_resume_validation_backup(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"; src.mkdir()
    for i in range(4):
        Image.new("RGB", (64, 40), (i * 30, 50, 90)).save(src / f"im{i}.png")
    eng = CountEngine()
    enhance_aligned.enhance_set(eng, src, out, backup_zip=tmp_path / "b.zip", backup_every=2)
    assert eng.calls == 4 and (tmp_path / "b.zip").exists()
    with zipfile.ZipFile(tmp_path / "b.zip") as z:
        assert sorted(n for n in z.namelist() if n.endswith(".png")) == [f"images_enhanced/im{i}.png" for i in range(4)]
    m = enhance_aligned.enhance_set(eng, src, out)                       # full resume: nothing recomputed
    assert eng.calls == 4 and all(x["resumed"] for x in m)
    (out / "im2.png").write_bytes(b"truncated")                          # corrupt one output -> only that one is regenerated
    m = enhance_aligned.enhance_set(eng, src, out)
    assert eng.calls == 5 and [x["resumed"] for x in m] == [True, True, False, True]
    eng.sha = "other-model"                                              # different model -> nothing is reused
    enhance_aligned.enhance_set(eng, src, out)
    assert eng.calls == 9
    assert not list(out.glob("*.partial*"))


# ---------------------------------------------------------------- recovery -> import -> results
def _ply(n=3, splat=False):
    props = ["x", "y", "z"] + (["f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0"] if splat else [])
    h = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n + "".join(f"property float {p}\n" for p in props) + "end_header\n"
    return h.encode() + struct.pack("<" + "f" * len(props) * n, *([0.1] * len(props) * n))


def _experiment_dir(root, exp="E3", names=("a.png", "b.png"), splat=True, metrics=True):
    d = root / exp; (d / "renders").mkdir(parents=True)
    if metrics:
        v = dict(psnr=24.0, ssim=0.75, lpips=0.3)
        (d / "metrics.json").write_text(json.dumps(dict(checkpoint_step=2000, n_eval_views=len(names), eval_names=list(names), lpips_net="alex",
                                                        per_image=[dict(name=n, own_gt=v, original_gt=v) for n in names],
                                                        mean=dict(own_gt=v, original_gt=v))))
    (d / "run.json").write_text(json.dumps(dict(experiment=exp, settings=dict(preset="smoke"), is_smoke=True, steps_trained=2000)))
    (d / "step-000001999.ckpt").write_bytes(b"PK" + b"\0" * 4000)
    (d / "export_splat.ply").write_bytes(_ply(5, splat))
    for n in names:
        Image.new("RGB", (32, 20), (200, 10, 10)).save(d / "renders" / (Path(n).stem + ".png"))
    return d


def test_recover_reports_missing_and_refuses_without_metrics(tmp_path):
    _experiment_dir(tmp_path / "src", "E1", metrics=False)
    rep = recover.recover_one("E1", [tmp_path / "src" / "E1"], tmp_path / "out")
    assert not rep["importable"] and "bundle" not in rep and any("metrics.json" in p for p in rep["problems"])
    _experiment_dir(tmp_path / "src2", "E3")
    rep = recover.recover_one("E3", recover.find_experiments(tmp_path / "src2")["E3"], tmp_path / "out2")
    assert rep["importable"] and "config.yml" in rep["missing"] and rep["verified"]["export_splat.ply"].endswith("gaussian splat")
    assert Path(rep["bundle"]).exists()


def _png_zip(names):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for n in names:
            im = io.BytesIO(); Image.new("RGB", (64, 40), (10, 10, 200)).save(im, "PNG"); z.writestr(n, im.getvalue())
    return b.getvalue()


def test_import_results_end_to_end(env, tmp_path):
    from app.db import session_scope
    from app.models import Reconstruction
    from app.storage import get_storage
    c, h, ft, mk = env
    rid, _ = mk()
    get_storage().put("recon/x/input.zip", _png_zip(["a.png", "b.png"]))
    with session_scope() as db:
        db.get(Reconstruction, rid).input_names = ["a.png", "b.png"]
    _experiment_dir(tmp_path / "src", "E3")
    rep = recover.recover_one("E3", [tmp_path / "src" / "E3"], tmp_path / "out")
    up = lambda p, **d: c.post(f"/api/reconstructions/{rid}/training/import", headers=h, data=d, files=dict(bundle=("b.zip", Path(p).read_bytes())))
    r = up(rep["bundle"])
    assert r.status_code == 201, r.text
    t = r.json()
    assert t["source"] == "imported" and t["imported"] and t["status"] == "succeeded" and t["experiment"] == "E3" and t["preset"] == "smoke"
    assert t["metrics"]["original_gt"]["psnr"] == 24.0 and t["import_meta"]["checksums_verified"]
    # results page data: only E3 present, E1/E2/E4 pending (never invented), viewer is the splat PLY, per-image metrics from metrics.json
    res = c.get(f"/api/reconstructions/{rid}/results", headers=h).json()
    assert [p["id"] for p in res["pending"]] == ["E1", "E2", "E4"]
    run = res["runs"][0]
    assert run["viewer"] == dict(artifact="export_splat.ply", kind="gaussian_splat") and run["has_renders"] and len(run["per_image"]) == 2
    # held-out comparison images: render from renders.zip, original from the reconstruction's own upload
    assert c.get(f"/api/training/{t['id']}/render/a.png", headers=h).headers["content-type"] == "image/png"
    assert Image.open(io.BytesIO(c.get(f"/api/training/{t['id']}/original/a.png", headers=h).content)).size == (64, 40)
    assert c.get(f"/api/training/{t['id']}/render/..%2Fx", headers=h).status_code in (400, 404)
    assert c.get(f"/api/training/{t['id']}/artifact/export_splat.ply", headers=h).content.startswith(b"ply")
    # not charged against the live-run daily/active limits
    assert c.post(f"/api/reconstructions/{rid}/training", json=dict(experiment="E1"), headers=h).status_code == 201
    # ownership
    assert c.get(f"/api/reconstructions/{rid}/results", headers=register(c)).status_code == 404


def test_import_rejections(env, tmp_path):
    from app.db import session_scope
    from app.models import Reconstruction
    c, h, ft, mk = env
    rid, _ = mk()
    with session_scope() as db:
        db.get(Reconstruction, rid).input_names = ["other.png"]
    def bundle(mut=None, **kw):
        d = _experiment_dir(tmp_path / f"s{time.time_ns()}", "E1", **kw)
        if mut: mut(d)
        b = io.BytesIO()
        with zipfile.ZipFile(b, "w") as z:
            for f in d.rglob("*"):
                if f.is_file(): z.write(f, f"E1/{f.relative_to(d).as_posix()}")
        return b.getvalue()
    post = lambda data: c.post(f"/api/reconstructions/{rid}/training/import", headers=h, files=dict(bundle=("b.zip", data)))
    assert "wrong scene" in post(bundle()).text                                   # held-out names not in this reconstruction
    assert post(bundle(metrics=False)).status_code == 400                         # no metrics.json -> never importable
    assert post(b"not a zip").status_code == 400
    def nan_metrics(d):
        m = json.loads((d / "metrics.json").read_text()); m["mean"]["own_gt"]["psnr"] = "high"; (d / "metrics.json").write_text(json.dumps(m))
    assert post(bundle(nan_metrics, names=("other.png",))).status_code == 400    # non-numeric metric rejected
    assert post(bundle(lambda d: (d / "export_splat.ply").write_bytes(b"junk"), names=("other.png",))).status_code == 400
    assert c.get(f"/api/reconstructions/{rid}/results", headers=h).json()["runs"] == []   # failed imports leave nothing behind


# ---------------------------------------------------------------- portable config for recovery (REAL E1 config from the Kaggle backup if present)
def test_portable_config_rewrites_machine_paths(tmp_path):
    from worker.recover_eval import portable_config
    cfg = ("output_dir: !!python/object/apply:pathlib._local.PosixPath\n- /kaggle/working/x/_work/aquarecon_train/abc/outputs\n"
           "data: !!python/object/apply:pathlib._local.PosixPath\n      - /kaggle/working/x/_work/aquarecon_train/abc/dataset\n"
           "colmap_path: sparse/0\ntimestamp: run\n")
    t = portable_config(cfg, tmp_path / "o", tmp_path / "d")
    assert "/kaggle/" not in t and (tmp_path / "o").as_posix() in t and (tmp_path / "d").as_posix() in t and "timestamp: run" in t
    with pytest.raises(SystemExit):
        portable_config("nothing: 1\n", tmp_path, tmp_path)
    real = list(Path(__file__).resolve().parents[2].glob("runs/colab/_extracted/E1_*/_work/aquarecon_train/*/outputs/E1/nerfacto/run/config.yml"))
    if real:
        out = portable_config(real[0].read_text(errors="replace"), tmp_path / "o", tmp_path / "d")
        assert "/kaggle/" not in out and out.count((tmp_path / "d").as_posix()) >= 1
