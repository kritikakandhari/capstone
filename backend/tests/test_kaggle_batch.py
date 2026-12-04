"""Kaggle batch jobs (training / benchmark): API plumbing against a fake of the official Kaggle API + the REAL kernel script executed locally (dry and with real
commands) against both zip layouts. Not evidence that Kaggle accepts the push or that nerfstudio installs: that needs a live run (docs/GPU_WORKER.md)."""
import base64, json, shutil, subprocess, sys, types, zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


class FakeApi:
    def __init__(self):
        self.calls, self.datasets, self.kernels, self.error, self.bad = [], {}, {}, None, ()
    def get_config_value(self, k): return "alice"
    def dataset_status(self, ds):
        if ds not in self.datasets: raise RuntimeError("404")
        return "ready"
    def dataset_create_new(self, folder, public=False, quiet=True, dir_mode="skip"):
        assert public is False
        self.datasets["alice/aquarecon-in-job1"] = sorted(p.name for p in Path(folder).iterdir()); self.calls.append("create")
        return types.SimpleNamespace(error=None)
    def dataset_create_version(self, folder, notes, quiet=True, dir_mode="skip"):
        self.datasets["alice/aquarecon-in-job1"] = sorted(p.name for p in Path(folder).iterdir()); self.calls.append("version"); return types.SimpleNamespace(error=None)
    def kernels_push(self, folder, timeout=None, acc=None, no_run=False):
        self.kernels[json.loads((Path(folder) / "kernel-metadata.json").read_text())["id"]] = dict(
            meta=json.loads((Path(folder) / "kernel-metadata.json").read_text()), src=(Path(folder) / "script.py").read_text(), timeout=timeout, acc=acc)
        return types.SimpleNamespace(error=self.error, invalid_dataset_sources=list(self.bad))
    def kernels_status(self, k): return types.SimpleNamespace(status="KernelWorkerStatus.RUNNING", failure_message="")
    def kernels_output(self, k, path, file_pattern=None, quiet=True, **kw): pass
    def kernels_delete(self, k, no_confirm=False): self.calls.append("kdelete")
    def dataset_delete(self, owner, slug, no_confirm=False): self.calls.append("ddelete")


@pytest.fixture
def kb(make_client):
    make_client(worker_url="", token="", executor="none", kaggle_username="alice")
    from app.kaggle_batch import KaggleBatch
    from app.config import get_settings
    api = FakeApi()
    return KaggleBatch(get_settings(), api=api), api


def test_submit_stages_inputs_without_zip_extension_and_pushes_gpu_kernel(kb, tmp_path):
    b, api = kb
    (tmp_path / "in").mkdir(); (tmp_path / "in/images.zip").write_bytes(b"PK"); (tmp_path / "in/notes.txt").write_text("x")
    out = b.submit("Job1", ["echo {IN}"], tmp_path / "in", required_inputs=["images.zip"], bootstrap=True)
    assert api.datasets["alice/aquarecon-in-job1"] == ["dataset-metadata.json", "images.zip.bin", "notes.txt"]      # no *.zip that Kaggle could extract
    m = api.kernels["alice/aquarecon-batch-job1"]["meta"]
    assert m["enable_gpu"] is True and m["enable_internet"] is True and m["is_private"] is True and m["title"] == "aquarecon batch job1"
    assert m["dataset_sources"] == ["alice/aquarecon-worker-assets", "alice/aquarecon-in-job1"] and out["internet"] is True
    assert api.kernels["alice/aquarecon-batch-job1"]["timeout"] == str(12 * 3600)
    b.submit("Job1", ["echo"], tmp_path / "in", bootstrap=False)         # second submit = new dataset VERSION, internet off by default
    assert "version" in api.calls and api.kernels["alice/aquarecon-batch-job1"]["meta"]["enable_internet"] is False


def test_rejected_push_and_bad_names(kb, tmp_path):
    b, api = kb
    (tmp_path / "i").mkdir(); (tmp_path / "i/a.txt").write_text("x")
    api.bad = ("alice/aquarecon-in-job1",)
    with pytest.raises(RuntimeError, match="not accessible"):
        b.submit("job1", ["x"], tmp_path / "i")
    with pytest.raises(ValueError):
        b.slugs("!!")
    assert b.slugs("My Scene_2")[0] == "my-scene-2"


@pytest.mark.parametrize("layout", ["zip", "extracted"])
@pytest.mark.parametrize("mode", ["dry", "run", "fail"])
def test_real_batch_script_runs_locally_in_both_layouts(kb, tmp_path, layout, mode):
    from app.kaggle_batch import BATCH_TEMPLATE
    inp, work = tmp_path / "input", tmp_path / "working"; (inp / "aquarecon-worker-assets").mkdir(parents=True); (inp / "aquarecon-in-t").mkdir(); work.mkdir()
    a = inp / "aquarecon-worker-assets"
    subprocess.run([sys.executable, str(ROOT / "backend/scripts/make_worker_update.py")], check=True, capture_output=True)
    upd = ROOT / "runs/colab/aquarecon_worker_update.zip"
    (a / "I860000_E607_gen.pth").write_bytes(b"x")
    dw = {"DiffWater/DiffWater/model/ddpm_modules/diffusion.py": "#\n"}
    if layout == "zip":
        shutil.copy(upd, a / "aquarecon_worker_update.zip")
        with zipfile.ZipFile(a / "diffwater_repo.zip", "w") as z:
            [z.writestr(k, v) for k, v in dw.items()]
    else:
        zipfile.ZipFile(upd).extractall(a)
        for k, v in dw.items(): (a / k).parent.mkdir(parents=True, exist_ok=True); (a / k).write_text(v)
    (inp / "aquarecon-in-t/data.zip.bin").write_bytes(b"PKdata")
    cmds = ["python -c \"import os; open('{OUT}/ok.txt','w').write(str(os.path.exists('{IN}/data.zip')))\""] if mode != "fail" else ["python -c \"import sys; sys.exit(3)\"", "echo never"]
    cfg = dict(name="t", commands=cmds, bootstrap=False, inputs_slug="aquarecon-in-t", required_inputs=["data.zip"], dry=(mode == "dry"))
    src = (BATCH_TEMPLATE % dict(cfg_b64=base64.b64encode(json.dumps(cfg).encode()).decode())).replace("/kaggle/input", inp.as_posix()).replace("/kaggle/working", work.as_posix())
    r = subprocess.run([sys.executable, "-I", "-c", src], capture_output=True, text=True, cwd=tmp_path)
    res = work / "batch_result.zip"
    assert res.exists(), r.stdout + r.stderr                                    # packaged even when a command failed
    z = zipfile.ZipFile(res); st = json.loads(z.read("batch_status.json")); names = z.namelist()
    if mode == "run":
        assert r.returncode == 0 and st["failed"] == [] and z.read("ok.txt") == b"True" and "batch_log.txt" in names           # real name restored from .zip.bin
    elif mode == "dry":
        assert r.returncode == 0 and st["dry"] is True and "ok.txt" not in names
    else:
        assert r.returncode == 1 and len(st["failed"]) == 1 and "never" not in z.read("batch_log.txt").decode()


def test_status_fetch_delete(kb, tmp_path):
    b, api = kb
    assert b.status("job1")["status"] == "RUNNING"
    with pytest.raises(RuntimeError, match="not produced"):
        b.fetch("job1", tmp_path / "d")
    b.delete("job1"); assert api.calls[-2:] == ["kdelete", "ddelete"]
