"""Automatic Kaggle GPU executor: plumbing tested against a fake of the OFFICIAL Kaggle API boundary (kernels_push/status/output, dataset_status).
The 'kernel' work is done by the real worker.offline_job code with the test-only fake engine. This proves submit/poll/fetch/validate/recovery/error
handling; it is NOT evidence that Kaggle accepts the push or that DiffWater ran: that needs the user's real Kaggle run (docs/GPU_WORKER.md)."""
import base64, io, json, re, shutil, time, types, zipfile
from pathlib import Path

import pytest

from conftest import FakeEngine, png_bytes, register, wait_job


class FakeKaggle:
    def __init__(self, tmp, sequence=("QUEUED", "RUNNING", "COMPLETE"), tamper=False, fail_push=False):
        self.tmp, self.seq, self.tamper, self.fail_push = Path(tmp), list(sequence), tamper, fail_push
        self.pushed, self.deleted, self.calls, self.polls = {}, [], [], 0

    user = "alice"; ds_status = "ready"; push_error = None; bad_sources = (); tree = None
    files = ("I860000_E607_gen.pth", "RealESRGAN_x4plus.pth", "aquarecon_worker_update/worker/engine.py", "diffwater_repo/DiffWater/DiffWater/model/ddpm_modules/diffusion.py", "assets_manifest.json")

    def get_config_value(self, name):
        return self.user if name == "username" else None

    def dataset_status(self, ds):
        return self.ds_status

    pages = 0

    def dataset_list_files(self, ds, page_token=None, page_size=20):      # paginated like the real API: tiny pages, next_page_token
        self.pages += 1
        i = int(page_token or 0); chunk = self.files[i:i + 2]
        return types.SimpleNamespace(dataset_files=[types.SimpleNamespace(name=n) for n in chunk], next_page_token=str(i + 2) if i + 2 < len(self.files) else None)

    def dataset_download_file(self, ds, name, path, force=False, quiet=True):
        from app.kaggle_exec import worker_tree_sha256
        (Path(path) / name).write_text(json.dumps(dict(worker_tree_sha256=self.tree or worker_tree_sha256())))

    def kernels_push(self, folder, timeout=None, acc=None, no_run=False):
        if self.fail_push:
            raise ConnectionError("boom")
        meta = json.loads((Path(folder) / "kernel-metadata.json").read_text()); src = (Path(folder) / "script.py").read_text()
        self.pushed[meta["id"]] = dict(meta=meta, src=src, acc=acc, timeout=timeout)
        return types.SimpleNamespace(error=self.push_error, invalid_dataset_sources=list(self.bad_sources))

    def kernels_status(self, slug):
        self.polls += 1
        name = self.seq[min(self.polls - 1, len(self.seq) - 1)]
        return types.SimpleNamespace(status=f"KernelWorkerStatus.{name}", failure_message="out of memory" if name == "ERROR" else "")

    def kernels_output(self, slug, path, quiet=True, **kw):
        from worker import offline_job
        job = json.loads(base64.b64decode(re.search(r'base64\.b64decode\("([^"]+)"\)', self.pushed[slug]["src"]).group(1)))
        pkg = self.tmp / "pkg.zip"
        with zipfile.ZipFile(pkg, "w") as z:
            z.writestr("input_256.png", base64.b64decode(job["input_png_b64"]))
            z.writestr("job.json", json.dumps(dict(job_id=job["job_id"], input_name="input.png", seed=job["seed"], input_sha256=job["input_sha256"])))
        eng = FakeEngine(); orig = eng.enhance
        def enh(img, progress=None, cancelled=None, seed=0):
            o, m = orig(img, progress, cancelled, seed); m.update(model="diffwater-uieb", steps=2000, ckpt_sha256="abc", inference_s=1.0, preprocess="official"); return o, m
        eng.enhance = enh
        dest = offline_job.run_package(eng, pkg, self.tmp / "o")
        if self.tamper:   # a result for a DIFFERENT input
            zin = zipfile.ZipFile(dest); run = json.loads(zin.read("run.json")); run["input_sha256"] = "0" * 64
            with zipfile.ZipFile(Path(path) / "result.zip", "w") as zo:
                zo.writestr("output.png", zin.read("output.png")); zo.writestr("run.json", json.dumps(run))
        else:
            shutil.copy(dest, Path(path) / "result.zip")

    def kernels_delete(self, slug, no_confirm=False):
        self.deleted.append(slug)


def _client(make_client, tmp_path, **kw):
    from app import executors
    from app.config import get_settings
    from app.kaggle_exec import KaggleExecutor
    c = make_client(worker_url="", token="", executor="kaggle", kaggle_username="alice")
    fk = FakeKaggle(tmp_path, **kw)
    ex = KaggleExecutor(get_settings(), api=fk); ex.min_poll_s = 0; ex.lost_after_s = 2
    executors.set_executor(ex)
    return c, fk, ex


def test_health_layers_never_claim_gpu_without_a_real_job(make_client, tmp_path, monkeypatch):
    c, fk, ex = _client(make_client, tmp_path)
    d = ex.diagnose(max_age=0)
    assert d["auth"]["ok"] and d["auth"]["user"] == "alice" and d["assets"]["ok"] and d["submit_ready"] is True and fk.pages >= 3   # extracted-folder layout + pagination handled
    assert d["gpu_verified"] is False and ex.health()["state"] == "unverified" and "NOT verified" in ex.health()["message"]
    assert c.get("/api/system/status").json()["ready"] is True
    ex._mark_verified("aquarecon-x")
    ex._diag = (0.0, None); assert ex.health()["state"] == "ready"
    fk.ds_status = "pending"; ex._diag = (0.0, None); h = ex.health()
    assert h["ready"] is False and h["state"] == "assets_missing" and "not ready" in h["message"].lower()
    fk.ds_status, fk.files = "ready", ("assets_manifest.json",); ex._diag = (0.0, None)
    assert ex.health()["ready"] is False and "I860000_E607_gen.pth" in str(ex.diagnose()["assets"]["missing"])
    fk.files = ("I860000_E607_gen.pth", "assets_manifest.json", "aquarecon_worker_update.zip", "diffwater_repo.zip"); fk.tree = "0" * 64; ex._diag = (0.0, None)
    h = ex.health(); assert h["ready"] is False and "OLDER worker code" in h["message"] and h["detail"]["assets"]["worker_code_current"] is False


def test_no_credentials_and_auth_exit_do_not_crash_the_server(make_client, tmp_path, monkeypatch):
    from app.config import get_settings
    from app.kaggle_exec import KaggleExecutor
    pytest.importorskip("kaggle")
    from kaggle.api.kaggle_api_extended import KaggleApi   # (importing kaggle may print auth help; harmless)
    c = make_client(worker_url="", token="", executor="kaggle")
    for k in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"): monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path / "nokaggle"))
    ex = KaggleExecutor(get_settings()); h = ex.health()
    assert h["ready"] is False and h["state"] == "not_configured" and "kaggle_setup" in h["message"]
    monkeypatch.setenv("KAGGLE_API_TOKEN", "dummy-not-a-real-token")
    monkeypatch.setattr(KaggleApi, "authenticate", lambda self: (_ for _ in ()).throw(SystemExit(1)))   # what kaggle does on bad credentials
    ex = KaggleExecutor(get_settings()); h = ex.health()
    assert h["ready"] is False and h["state"] == "unreachable" and "dummy" not in json.dumps(h)


def test_username_must_match_authenticated_account(make_client, tmp_path):
    c, fk, ex = _client(make_client, tmp_path)
    fk.user = "mallory"; ex._user = None
    assert ex.health()["ready"] is False
    with pytest.raises(Exception, match="does not match"):
        ex._owner()


def test_rejected_push_response_is_reported_not_ignored(make_client, tmp_path):
    c, fk, ex = _client(make_client, tmp_path)
    fk.bad_sources = ("alice/aquarecon-worker-assets",)
    with pytest.raises(RuntimeError, match="not accessible"):
        ex.submit(png_bytes((64, 64)))
    fk.bad_sources, fk.push_error = (), "quota exceeded"
    with pytest.raises(RuntimeError, match="quota exceeded"):
        ex.submit(png_bytes((64, 64)))


@pytest.mark.parametrize("layout", ["zip", "extracted"])
def test_kernel_asset_discovery_handles_both_zip_layouts(make_client, tmp_path, layout):
    """Kaggle may keep an uploaded .zip or extract it: run the REAL kernel prologue (up to the torch import) against both layouts."""
    import base64, subprocess, sys, zipfile
    from app.kaggle_exec import KERNEL_TEMPLATE
    root = Path(__file__).resolve().parents[2]
    inp, work = tmp_path / "input/aquarecon-worker-assets", tmp_path / "working"; inp.mkdir(parents=True); work.mkdir()
    subprocess.run([sys.executable, str(root / "backend/scripts/make_worker_update.py")], check=True, capture_output=True)
    upd = root / "runs/colab/aquarecon_worker_update.zip"
    (inp / "I860000_E607_gen.pth").write_bytes(b"x")
    fake_dw = {"DiffWater/DiffWater/model/ddpm_modules/diffusion.py": "# stub\n", "DiffWater/LICENSE": "x"}
    if layout == "zip":
        shutil.copy(upd, inp / "aquarecon_worker_update.zip")
        with zipfile.ZipFile(inp / "diffwater_repo.zip", "w") as z:
            for k, v in fake_dw.items(): z.writestr(k, v)
    else:
        zipfile.ZipFile(upd).extractall(inp)
        for k, v in fake_dw.items(): (inp / k).parent.mkdir(parents=True, exist_ok=True); (inp / k).write_text(v)
    job = base64.b64encode(json.dumps(dict(job_id="x")).encode()).decode()
    src = (KERNEL_TEMPLATE % dict(job_b64=job)).replace("/kaggle/input", (tmp_path / "input").as_posix()).replace("/kaggle/working", work.as_posix())
    prologue = src[: src.index("import torch; assert")] + "\nprint('LAYOUT_OK', os.path.isfile(REPO + '/worker/engine.py'), os.path.isfile(REPO + '/third_party/DiffWater/DiffWater/model/ddpm_modules/diffusion.py'), os.environ['DIFFWATER_CKPT'])\n"
    r = subprocess.run([sys.executable, "-I", "-c", prologue], capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0 and "LAYOUT_OK True True" in r.stdout, r.stdout + r.stderr


def test_full_automatic_job_no_manual_steps(make_client, tmp_path):
    c, fk, ex = _client(make_client, tmp_path)
    h = register(c)
    p = c.post("/api/projects", files=[("files", ("u.png", png_bytes((90, 60)), "image/png"))], data={"mode": "aligned", "name": "auto"}, headers=h)
    assert p.status_code == 201, p.text
    j = wait_job(c, h, p.json()["jobs"][0]["id"], t=30)
    assert j["status"] == "succeeded", j
    assert j["meta"]["source"] == "kaggle_api" and j["meta"]["steps"] == 2000 and j["meta"]["preprocess"] == "official"
    assert c.get(f"/api/jobs/{j['id']}/image/output?download=1", headers=h).content[:4] == b"\x89PNG"
    (slug, pushed), = fk.pushed.items()
    m = pushed["meta"]
    assert m["enable_gpu"] is True and m["is_private"] is True and m["enable_internet"] is False and m["dataset_sources"] == ["alice/aquarecon-worker-assets"]
    assert pushed["acc"] == "NvidiaTeslaT4" and slug.startswith("alice/aquarecon-") and fk.deleted == [slug]     # kernel cleaned up after collection


def test_recovery_after_restart_is_stateless(make_client, tmp_path):
    from app.kaggle_exec import KaggleExecutor
    from app.config import get_settings
    c, fk, ex = _client(make_client, tmp_path)
    rid = ex.submit(png_bytes((256, 256)))
    ex2 = KaggleExecutor(get_settings(), api=fk); ex2.min_poll_s = 0          # a "restarted" backend: no memory of the run
    seen = []
    for _ in range(5):
        seen.append(ex2.state(rid)["status"])
    assert seen[0] == "queued" and "running" in seen and seen[-1] == "succeeded"
    assert ex2.result(rid)[:4] == b"\x89PNG"


def test_kernel_error_and_tampered_result_and_push_failure(make_client, tmp_path):
    c, fk, ex = _client(make_client, tmp_path, sequence=("RUNNING", "ERROR"))
    h = register(c)
    jid = c.post("/api/projects", files=[("files", ("u.png", png_bytes(), "image/png"))], data={"mode": "aligned", "name": "e"}, headers=h).json()["jobs"][0]["id"]
    j = wait_job(c, h, jid, t=30)
    assert j["status"] == "failed" and "ERROR" in j["error"] and "out of memory" in j["error"]
    fk.seq, fk.polls, fk.tamper = ["COMPLETE"], 0, True
    jid = c.post("/api/projects", files=[("files", ("u2.png", png_bytes((50, 50)), "image/png"))], data={"mode": "aligned", "name": "t"}, headers=h).json()["jobs"][0]["id"]
    j = wait_job(c, h, jid, t=30)
    assert j["status"] == "failed" and ("hash" in j["error"].lower() or "collect" in j["error"].lower())
    fk.fail_push = True
    jid = c.post("/api/projects", files=[("files", ("u3.png", png_bytes((40, 40)), "image/png"))], data={"mode": "aligned", "name": "p"}, headers=h).json()["jobs"][0]["id"]
    assert wait_job(c, h, jid, t=30)["status"] == "failed"


def test_cancel_deletes_kernel(make_client, tmp_path):
    c, fk, ex = _client(make_client, tmp_path, sequence=("RUNNING",))
    h = register(c)
    jid = c.post("/api/projects", files=[("files", ("u.png", png_bytes(), "image/png"))], data={"mode": "aligned", "name": "c"}, headers=h).json()["jobs"][0]["id"]
    t0 = time.time()
    while not fk.pushed and time.time() - t0 < 10:
        time.sleep(0.05)
    c.post(f"/api/jobs/{jid}/cancel", headers=h)
    assert wait_job(c, h, jid, want=("cancelled",), t=10)["status"] == "cancelled"
    t0 = time.time()
    while not fk.deleted and time.time() - t0 < 10:
        time.sleep(0.05)
    assert fk.deleted


def test_gpu_status_exposes_layers_and_hides_account_from_users(make_client, tmp_path):
    c, fk, ex = _client(make_client, tmp_path)
    admin = register(c); user = register(c)
    sa = c.get("/api/gpu/status", headers=admin).json()
    assert sa["kaggle"]["auth"]["user"] == "alice" and sa["kaggle"]["submit_ready"] is True and sa["kaggle"]["gpu_verified"] is False
    assert sa["capabilities"]["enhance"] is True and "not yet verified" in sa["message"]
    su = c.get("/api/gpu/status", headers=user).json()
    assert "user" not in su["kaggle"]["auth"] and "dataset" not in su["kaggle"]["assets"] and "files" not in su["kaggle"]["assets"] and su["kaggle"]["gpu_verified"] is False
    fk.ds_status = "pending"
    assert c.get("/api/gpu/status?refresh=true", headers=user).json()["kaggle"]["assets"]["ok"] is True      # a normal user cannot force a refresh
    assert c.get("/api/gpu/status?refresh=true", headers=admin).json()["kaggle"]["assets"]["ok"] is False


def test_launcher_preserves_configured_executor(tmp_path, monkeypatch):
    """run_local.py must not replace a configured EXECUTOR (env var or backend/.env) with 'none'."""
    import ast
    src = (Path(__file__).resolve().parents[2] / "run_local.py").read_text(encoding="utf-8")
    ns = {"os": __import__("os"), "root": tmp_path}
    mod = ast.parse(src); fns = [n for n in mod.body if isinstance(n, ast.FunctionDef) and n.name in ("dotenv", "pick")]
    exec(compile(ast.Module(fns, []), "run_local", "exec"), ns)
    (tmp_path / "backend").mkdir(); (tmp_path / "backend/.env").write_text("EXECUTOR=kaggle\nKAGGLE_USERNAME=bob\n")
    monkeypatch.delenv("EXECUTOR", raising=False)
    assert ns["pick"]("EXECUTOR", "none") == "kaggle"                 # from backend/.env
    monkeypatch.setenv("EXECUTOR", "remote"); assert ns["pick"]("EXECUTOR", "none") == "remote"   # environment wins
    (tmp_path / "backend/.env").unlink(); monkeypatch.delenv("EXECUTOR")
    assert ns["pick"]("EXECUTOR", "none") == "none"
    assert 'EXECUTOR="kaggle", WORKER_URL="", WORKER_TOKEN=""' in src and "--gpu" in src and "api_executor" in src and "--restart" in src


def test_kaggle_mode_beats_saved_and_env_tunnel_settings(make_client, tmp_path):
    """Root cause of the 'old remote interface' report: a saved/env tunnel config must never override EXECUTOR=kaggle."""
    import json as _json
    from app import gpu_link, executors
    from app.config import get_settings
    from app.kaggle_exec import KaggleExecutor
    c = make_client(worker_url="https://old-tunnel.trycloudflare.com", token="x" * 20, executor="kaggle", kaggle_username="alice")
    (Path(get_settings().local_storage_dir).resolve().parent / "gpu_link.json").write_text(_json.dumps(dict(url="https://saved.trycloudflare.com", token="y" * 20)))
    gpu_link.load_persisted()
    assert get_settings().executor == "kaggle"                                    # not switched to 'remote'
    fk = FakeKaggle(tmp_path); ex = KaggleExecutor(get_settings(), api=fk); executors.set_executor(ex)
    admin = register(c)
    st = c.get("/api/gpu/status", headers=admin).json()
    assert st["executor"] == "kaggle" and st["configured"] is False and st["host"] is None and st["source"] == "kaggle" and st["can_configure"] is False
    assert st["remote_config_ignored"] is True and st["kaggle"]["submit_ready"] is True
    for path, body in (("/api/gpu/connect", dict(url="https://x.trycloudflare.com", token="z" * 20)), ("/api/gpu/test", dict(url="https://x.trycloudflare.com", token="z" * 20))):
        assert c.post(path, json=body, headers=admin).status_code == 409
    assert c.post("/api/gpu/warmup", headers=admin).status_code == 409
    assert c.get("/api/system/status").json()["executor"] == "kaggle"


def test_launcher_dotenv_ignores_inline_comments(tmp_path):
    import ast
    src = (Path(__file__).resolve().parents[2] / "run_local.py").read_text(encoding="utf-8")
    ns = {"os": __import__("os"), "root": tmp_path}
    fns = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name in ("dotenv", "pick")]
    exec(compile(ast.Module(fns, []), "run_local", "exec"), ns)
    (tmp_path / "backend").mkdir(); (tmp_path / "backend/.env").write_text("EXECUTOR=remote                     # remote | local | none\nWORKER_URL=                         # e.g. https://x\n")
    assert ns["dotenv"]("EXECUTOR") == "remote" and ns["dotenv"]("WORKER_URL") is None


def test_queue_timeout_cancels_our_job_and_explains(make_client, tmp_path):
    c, fk, ex = _client(make_client, tmp_path, sequence=("QUEUED",))
    rid = ex.submit(png_bytes((256, 256)))
    s = ex.state(rid)
    assert s["status"] == "queued" and "Queued on Kaggle" in s["message"] and s["url"].endswith(f"/code/alice/{rid}")      # live message + link for the UI
    ex.s.kaggle_queue_timeout_s = -1                                                                                   # simulate a long wait
    s = ex.state(rid)
    assert s["status"] == "failed" and "did not start the GPU job" in s["error"] and "quota" in s["error"] and "2 GPU sessions" in s["error"]
    assert f"alice/{rid}" in fk.deleted                                                                                # no orphan that could start later and use quota
    ex.s.kaggle_queue_timeout_s = 3600


def test_running_message_and_session_cap(make_client, tmp_path):
    c, fk, ex = _client(make_client, tmp_path, sequence=("RUNNING",))
    rid = ex.submit(png_bytes((256, 256)))
    assert ex.state(rid)["status"] == "running" and "Running on a Kaggle GPU" in ex.state(rid)["message"]
    ex._side(rid, running_since=time.time() - ex.s.kaggle_timeout_s - 1000)
    s = ex.state(rid); assert s["status"] == "failed" and "ran longer" in s["error"] and f"alice/{rid}" in fk.deleted


def test_job_shows_live_progress_message_while_queued(make_client, tmp_path):
    c, fk, ex = _client(make_client, tmp_path, sequence=("QUEUED",))
    h = register(c)
    jid = c.post("/api/projects", files=[("files", ("q.png", png_bytes((64, 48)), "image/png"))], data={"mode": "aligned", "name": "q"}, headers=h).json()["jobs"][0]["id"]
    t0 = time.time(); j = {}
    while time.time() - t0 < 15:
        j = c.get(f"/api/jobs/{jid}", headers=h).json()
        if (j.get("meta") or {}).get("progress"): break
        time.sleep(0.25)
    assert "Queued on Kaggle" in j["meta"]["progress"]["message"] and j["meta"]["progress"]["url"].startswith("https://www.kaggle.com/code/alice/")
    c.post(f"/api/jobs/{jid}/cancel", headers=h)
