"""Test harness. The FakeEngine below exists ONLY in tests to exercise job plumbing; the app never uses it."""
import io
import socket
import sys
import threading
import time
from pathlib import Path

import pytest
import uvicorn
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TOKEN = "test-worker-token"


class FakeEngine:  # tests only
    name = "fake-test-engine"
    fail = False

    def health(self):
        return dict(engine=self.name, device="cuda", cuda=True, gpu="Fake GPU", vram_total_mb=1,
                    checkpoint_present=True, model_loaded=True)

    def load(self):
        pass

    def enhance(self, img, progress=None, cancelled=None, seed=0):
        from worker.engine import Cancelled
        if self.fail:
            raise RuntimeError("boom")
        for i in range(20):
            if cancelled and cancelled():
                raise Cancelled()
            progress(i, 20)
            time.sleep(0.02)
        progress(20, 20)
        return img.convert("RGB").resize((256, 256)), dict(model=self.name, steps=20, inference_s=0.4,
                                                           device="cuda", gpu="Fake GPU")


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture()
def worker():
    from worker.server import create_app
    eng = FakeEngine()
    app = create_app(engine=eng, token=TOKEN)
    port = free_port()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    while not srv.started:
        time.sleep(0.02)
    yield dict(url=f"http://127.0.0.1:{port}", engine=eng)
    srv.should_exit = True
    t.join(5)


@pytest.fixture()
def make_client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    clients = []

    def _make(worker_url="", token=TOKEN, **env):
        base = dict(APP_ENV="dev", DATABASE_URL=f"sqlite:///{tmp_path / 't.db'}",
                    LOCAL_STORAGE_DIR=str(tmp_path / "files"), EXECUTOR="remote", WORKER_URL=worker_url,
                    WORKER_TOKEN=token, SECRET_KEY="x" * 40)
        base.update({k.upper(): str(v) for k, v in env.items()})
        for k, v in base.items():
            monkeypatch.setenv(k, v)
        from app import config, executors, runner, security, storage
        config.get_settings.cache_clear()
        from app import gpu_link
        gpu_link._state.update(orig=None, last_error=None, source='env'); gpu_link._cache[:] = [0.0, None, None]
        storage.reset_storage()
        executors.set_executor(None)
        from app import sfm_exec
        sfm_exec.set_sfm(None)
        from app import train_exec, train_runner
        train_exec.set_train(None)
        train_runner.POLL_S = 0.05
        train_runner.IDLE_S = 0.05
        security.reset_rate_limits()
        runner.POLL_S = 0.05
        runner.IDLE_S = 0.05
        from app.main import create_app
        c = TestClient(create_app())
        c.__enter__()
        clients.append(c)
        return c

    yield _make
    for c in clients:
        c.__exit__(None, None, None)


def png_bytes(size=(64, 48), color=(10, 90, 120)):
    b = io.BytesIO()
    Image.new("RGB", size, color).save(b, "PNG")
    return b.getvalue()


def register(c, email=None, pw="correct horse battery"):
    email = email or f"u{time.time_ns()}@example.com"
    r = c.post("/api/auth/register", json=dict(email=email, password=pw))
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['token']}"}


def wait_job(c, h, jid, want=("succeeded", "failed", "cancelled"), t=60):
    end = time.time() + t
    j = None
    while time.time() < end:
        j = c.get(f"/api/jobs/{jid}", headers=h).json()
        assert "status" in j, j
        if j["status"] in want:
            return j
        time.sleep(0.25)
    raise AssertionError(f"timeout; last={j}")
