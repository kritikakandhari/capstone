import io

import pytest
from PIL import Image

from conftest import png_bytes, register, wait_job


def up(c, h, files=None, name="t"):
    files = files or [("files", ("a.png", png_bytes(), "image/png"))]
    return c.post("/api/projects", files=files, data={"mode": "aligned", "name": name}, headers=h)


def test_auth_and_ownership(make_client, worker):
    c = make_client(worker["url"])
    assert c.get("/api/projects").status_code == 401
    h1 = register(c, "a@example.com")
    h2 = register(c, "b@example.com")
    assert c.post("/api/auth/login", json=dict(email="a@example.com", password="wrong password!")).status_code == 401
    assert c.post("/api/auth/register", json=dict(email="c@example.com", password="short")).status_code == 422
    p = up(c, h1).json()
    jid = p["jobs"][0]["id"]
    assert c.get(f"/api/jobs/{jid}", headers=h2).status_code == 404
    assert c.get(f"/api/jobs/{jid}/image/input", headers=h2).status_code == 404
    assert c.get(f"/api/projects/{p['id']}", headers=h2).status_code == 404
    assert c.get("/api/projects", headers=h2).json() == []


def test_full_job_flow(make_client, worker):
    c = make_client(worker["url"])
    h = register(c)
    assert c.get("/api/system/status").json()["ready"] is True
    files = [("files", ("x.png", png_bytes((300, 200)), "image/png")), ("files", ("y.png", png_bytes(), "image/png"))]
    p = up(c, h, files).json()
    assert len(p["jobs"]) == 2
    for j in p["jobs"]:
        done = wait_job(c, h, j["id"])
        assert done["status"] == "succeeded", done
        assert done["total_steps"] == 20 and done["meta"]["model"] == "fake-test-engine"
        out = c.get(f"/api/jobs/{j['id']}/image/output", headers=h)
        assert out.status_code == 200 and out.content[:4] == b"\x89PNG"
        dl = c.get(f"/api/jobs/{j['id']}/image/output?download=1", headers=h)
        assert dl.headers["content-disposition"].startswith("attachment")
        assert c.get(f"/api/jobs/{j['id']}/metadata", headers=h).json()["status"] == "succeeded"
    s = c.get("/api/stats", headers=h).json()
    assert s["succeeded"] == 2 and s["mean_inference_s"] == 0.4
    assert c.delete(f"/api/projects/{p['id']}", headers=h).status_code == 204
    assert c.get(f"/api/jobs/{p['jobs'][0]['id']}", headers=h).status_code == 404


def test_worker_failure_is_reported(make_client, worker):
    worker["engine"].fail = True
    c = make_client(worker["url"])
    h = register(c)
    j = wait_job(c, h, up(c, h).json()["jobs"][0]["id"])
    assert j["status"] == "failed" and "boom" in j["error"] and j["has_output"] is False


def test_cancel(make_client, worker):
    c = make_client(worker["url"])
    h = register(c)
    jid = up(c, h).json()["jobs"][0]["id"]
    assert c.post(f"/api/jobs/{jid}/cancel", headers=h).json()["status"] == "cancelled"
    assert wait_job(c, h, jid)["status"] == "cancelled"


def test_validation(make_client, worker):
    c = make_client(worker["url"], MAX_UPLOAD_MB="0.001")
    h = register(c)
    assert up(c, h, [("files", ("a.png", png_bytes((400, 400)), "image/png"))]).status_code == 413
    c = make_client(worker["url"], MAX_IMAGES_PER_BATCH=2)
    h = register(c)
    assert up(c, h, [("files", ("a.txt", b"hello", "text/plain"))]).status_code == 400
    bad = io.BytesIO()
    Image.new("RGB", (8, 8)).save(bad, "GIF")
    assert up(c, h, [("files", ("a.gif", bad.getvalue(), "image/gif"))]).status_code == 415
    three = [("files", (f"{i}.png", png_bytes(), "image/png")) for i in range(3)]
    assert up(c, h, three).status_code == 413
    assert c.get("/api/projects", headers=h).json() == []  # nothing partially created


def test_not_ready_states(make_client, worker):
    c = make_client("http://127.0.0.1:9")  # nothing listening
    h = register(c)
    st = c.get("/api/system/status").json()
    assert st["ready"] is False and st["state"] == "unreachable"
    r = up(c, h)   # the GPU (DiffWater) method is refused with a clear message...
    assert r.status_code == 503 and "unreachable" in r.text
    c = make_client(worker["url"], token="wrong")
    assert c.get("/api/system/status").json()["state"] == "auth_failed"
    c = make_client("", token="")
    assert c.get("/api/system/status").json()["state"] == "not_configured"


def test_quotas_and_rate_limit(make_client, worker):
    c = make_client(worker["url"], MAX_JOBS_PER_USER_PER_DAY=1)
    h = register(c)
    assert up(c, h).status_code == 201
    assert up(c, h).status_code == 429
    c = make_client(worker["url"], MAX_GPU_SECONDS_PER_USER_PER_DAY=100, EST_GPU_SECONDS_PER_JOB=200)
    h = register(c)
    assert up(c, h).status_code == 429
    c = make_client(worker["url"], RL_AUTH_PER_MIN=3)
    codes = [c.post("/api/auth/login", json=dict(email="z@example.com", password="whatever password")).status_code
             for _ in range(5)]
    assert codes[:3] == [401] * 3 and codes[3] == 429


def test_prod_config_guard(monkeypatch):
    from app import config
    monkeypatch.setenv("APP_ENV", "production")
    config.get_settings.cache_clear()
    with pytest.raises(RuntimeError):
        config.get_settings().validate_for_start()
    config.get_settings.cache_clear()
