"""Runtime GPU-worker link: connect/test/disconnect against the REAL worker HTTP app (test-only fake engine), secrets never returned,
and a job runs through the link without restarting the API."""
from conftest import TOKEN, png_bytes, register, wait_job


def test_gpu_link_flow(make_client, worker, tmp_path):
    c = make_client(worker_url="", token="", executor="none")
    h = register(c)
    assert c.get("/api/gpu/status").status_code == 401
    s = c.get("/api/gpu/status", headers=h).json()
    assert not s["configured"] and not s["reachable"]
    assert c.post("/api/gpu/connect", json=dict(url="ftp://x", token="abcdefgh1"), headers=h).status_code == 400
    r = c.post("/api/gpu/connect", json=dict(url=worker["url"], token="wrong-token-123"), headers=h)
    assert r.status_code == 400 and "rejected" in r.json()["detail"]
    assert not c.get("/api/gpu/status", headers=h).json()["configured"]
    r = c.post("/api/gpu/connect", json=dict(url="http://127.0.0.1:9", token=TOKEN), headers=h)
    assert r.status_code == 400 and "Cannot reach" in r.json()["detail"]
    r = c.post("/api/gpu/connect", json=dict(url=worker["url"], token=TOKEN), headers=h)
    assert r.status_code == 200, r.text
    s = r.json()
    assert s["configured"] and s["authenticated"] and s["gpu"] == "Fake GPU" and s["capabilities"]["enhance"]
    assert TOKEN not in r.text and TOKEN not in c.get("/api/gpu/status", headers=h).text
    # a job now runs through the freshly connected worker (no restart)
    p = c.post("/api/projects", files=[("files", ("a.png", png_bytes(), "image/png"))], data={"mode": "aligned", "name": "t"}, headers=h)
    assert p.status_code == 201, p.text
    jid = p.json()["jobs"][0]["id"]
    assert wait_job(c, h, jid)["status"] == "succeeded"
    assert (tmp_path / "gpu_link.json").exists()
    assert c.delete("/api/gpu/connect", headers=h).json()["configured"] is False
    assert not (tmp_path / "gpu_link.json").exists()


def test_gpu_link_disabled_in_production(make_client, monkeypatch):
    from app import gpu_link
    c = make_client(worker_url="", token="", executor="none")
    h = register(c)
    from app.config import get_settings
    s = get_settings(); s.app_env = "production"
    assert c.post("/api/gpu/connect", json=dict(url="https://x.example", token="abcdefgh1"), headers=h).status_code == 403
    assert gpu_link.status()["can_configure"] is False


def test_only_admin_and_secrets_hidden(make_client, worker):
    c = make_client(worker_url="", token="", executor="none")
    admin = register(c); user = register(c)           # first account = owner/admin in a non-production install
    body = dict(url=worker["url"], token=TOKEN)
    for path in ("/api/gpu/test", "/api/gpu/connect"):
        assert c.post(path, json=body, headers=user).status_code == 403
    assert c.delete("/api/gpu/connect", headers=user).status_code == 403
    assert c.post("/api/gpu/warmup", headers=user).status_code == 403
    assert c.post("/api/gpu/connect", json=body, headers=admin).status_code == 200
    su = c.get("/api/gpu/status", headers=user).json()
    assert su["configured"] and not su["can_configure"] and "host" not in su and "source" not in su and TOKEN not in str(su)
    sa = c.get("/api/gpu/status", headers=admin).json()
    assert sa["host"] == "127.0.0.1" and sa["can_configure"] and TOKEN not in str(sa)
    assert c.get("/api/auth/me", headers=user).json()["is_admin"] is False and c.get("/api/auth/me", headers=admin).json()["is_admin"] is True


def test_ssrf_validation(make_client):
    from app import gpu_link
    make_client(worker_url="", token="", executor="none")
    bad = ["http://example.com", "https://user:pw@example.com", "https://example.com/path", "https://example.com/?x=1", "ftp://example.com",
           "https://10.0.0.5", "https://192.168.1.10", "https://169.254.169.254", "http://169.254.169.254", "https:///x", "not a url", "https://0.0.0.0", "https://[fe80::1]"]
    for u in bad:
        try:
            gpu_link.clean_url(u)
        except gpu_link.LinkError:
            continue
        raise AssertionError("accepted " + u)
    assert gpu_link.clean_url("http://127.0.0.1:8001") == "http://127.0.0.1:8001"     # local worker in dev
    from app.config import get_settings
    get_settings().app_env = "production"
    for u in ("http://127.0.0.1:8001", "https://127.0.0.1", "https://localhost", "https://example.com:8443"):
        try:
            gpu_link.clean_url(u); raise AssertionError("prod accepted " + u)
        except gpu_link.LinkError:
            pass


def test_production_blocks_test_and_connect(make_client):
    c = make_client(worker_url="", token="", executor="none")
    h = register(c)
    from app.config import get_settings
    get_settings().app_env = "production"
    for path in ("/api/gpu/test", "/api/gpu/connect"):
        assert c.post(path, json=dict(url="https://example.com", token="abcdefgh1"), headers=h).status_code in (403,)


def test_disconnect_restores_previous_config_and_switch_guard(make_client, worker):
    from app import executors, gpu_link
    from app.db import session_scope
    from app.models import Job, Project, User
    c = make_client(worker_url="", token="", executor="local", train_executor="none", local_allow_cpu="true")
    h = register(c)
    from app.config import get_settings
    s = get_settings(); assert (s.executor, s.train_executor) == ("local", "none")
    assert c.post("/api/gpu/connect", json=dict(url=worker["url"], token=TOKEN), headers=h).status_code == 200
    assert (s.executor, s.train_executor) == ("remote", "remote")
    # a job running on the remote worker: connecting to a different worker is refused unless forced
    with session_scope() as db:
        u = db.query(User).first(); p = Project(user_id=u.id, name="x"); db.add(p); db.flush()
        j = Job(project_id=p.id, user_id=u.id, input_name="a.png", input_key="k", orig_width=1, orig_height=1, status="running", remote_job_id="r1"); db.add(j); db.flush(); jid = j.id
    r = c.delete("/api/gpu/connect", headers=h)
    assert r.status_code == 409 and "running" in r.json()["detail"]
    assert (s.executor, s.train_executor) == ("remote", "remote")
    r = c.delete("/api/gpu/connect?force=true", headers=h)
    assert r.status_code == 200 and not r.json()["configured"]
    assert (s.executor, s.train_executor, s.worker_url, s.worker_token) == ("local", "none", "", "")
    assert executors.get_executor().kind == "local"
    with session_scope() as db:
        assert db.get(Job, jid).status == "failed" and "disconnected" in db.get(Job, jid).error


def test_readiness_requires_checkpoint_not_just_cuda(make_client, worker):
    c = make_client(worker_url=worker["url"], token=TOKEN)
    assert c.get("/api/system/status").json()["ready"] is True
    worker["engine"].health = lambda: dict(engine="f", device="cuda", cuda=True, gpu="Fake GPU", vram_total_mb=1, checkpoint_present=False, model_loaded=False)
    from app import executors
    executors._health_cache = (0.0, None)
    s = c.get("/api/system/status").json()
    assert s["ready"] is False and s["state"] == "no_checkpoint"
    h = register(c)
    assert c.get("/api/gpu/status", headers=h).json()["needs_warmup"] is True


def test_offline_gpu_job_roundtrip(make_client, tmp_path):
    """Offline workflow: queue without any worker -> package -> (test-only fake engine runs worker.offline_job) -> import -> validated + labelled."""
    import io, zipfile
    from conftest import FakeEngine
    from worker import offline_job
    c = make_client(worker_url="", token="", executor="none")
    h = register(c)
    assert c.post("/api/projects", files=[("files", ("a.png", png_bytes((900, 900)), "image/png"))], data={"mode": "aligned", "name": "x"}, headers=h).status_code == 503   # normal path needs a GPU
    p = c.post("/api/projects", files=[("files", ("a.png", png_bytes((90, 70)), "image/png"))], data={"mode": "aligned", "name": "x", "offline": "true"}, headers=h)
    assert p.status_code == 201, p.text
    jid = p.json()["jobs"][0]["id"]
    assert p.json()["jobs"][0]["status"] == "offline"
    pkg = c.get(f"/api/jobs/{jid}/gpu-package", headers=h)
    assert pkg.status_code == 200
    f = tmp_path / f"aquarecon_job_{jid[:8]}.zip"; f.write_bytes(pkg.content)
    eng = FakeEngine()
    orig = eng.enhance
    def enh(img, progress=None, cancelled=None, seed=0):
        o, m = orig(img, progress, cancelled, seed); m.update(model="diffwater-uieb", steps=2000, ckpt_sha256="abc", inference_s=1.0); return o, m
    eng.enhance = enh
    dest = offline_job.run_package(eng, f, tmp_path / "out")
    # tampered / foreign results are refused
    bad = io.BytesIO()
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("output.png", png_bytes((256, 256))); z.writestr("run.json", '{"job_id":"x","input_sha256":"y","meta":{}}')
    assert c.post(f"/api/jobs/{jid}/gpu-result", files={"file": ("r.zip", bad.getvalue())}, headers=h).status_code == 400
    assert c.post(f"/api/jobs/{jid}/gpu-result", files={"file": ("r.zip", dest.read_bytes())}, headers=register(c)).status_code == 404   # ownership
    r = c.post(f"/api/jobs/{jid}/gpu-result", files={"file": ("r.zip", dest.read_bytes())}, headers=h)
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["status"] == "succeeded" and j["meta"]["source"] == "offline_gpu_import" and j["meta"]["steps"] == 2000
    out = c.get(f"/api/jobs/{jid}/image/output?download=1", headers=h)
    assert out.status_code == 200 and out.content[:4] == b"\x89PNG"
    assert c.post(f"/api/jobs/{jid}/gpu-result", files={"file": ("r.zip", dest.read_bytes())}, headers=h).status_code == 409   # only once
