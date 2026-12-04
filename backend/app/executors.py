"""Execution backends for GPU work. Remote = HTTP GPU worker (RunPod or any CUDA host); Local = in-process engine."""
import sys
import time
from pathlib import Path

import httpx

from .config import Settings, get_settings


class Unreachable(Exception):
    pass


class RemoteExecutor:
    kind = "remote"

    def __init__(self, s: Settings):
        self.s = s
        self.c = httpx.Client(base_url=s.worker_url.rstrip("/"), timeout=s.worker_timeout_s,
                              headers={"Authorization": f"Bearer {s.worker_token}"})

    def _req(self, method, path, **kw):
        try:
            return self.c.request(method, path, **kw)
        except httpx.HTTPError as e:
            raise Unreachable(f"{type(e).__name__}: {e}")

    def submit(self, data: bytes, seed=0) -> str:
        r = self._req("POST", "/jobs", files={"file": ("input.png", data, "image/png")}, data={"seed": str(seed)})
        if r.status_code != 202:
            raise RuntimeError(f"worker rejected job ({r.status_code}): {r.text[:200]}")
        return r.json()["id"]

    def state(self, rid):
        r = self._req("GET", f"/jobs/{rid}")
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.json()

    def result(self, rid) -> bytes:
        r = self._req("GET", f"/jobs/{rid}/result")
        r.raise_for_status()
        return r.content

    def cancel(self, rid):
        try:
            self._req("DELETE", f"/jobs/{rid}")
        except Unreachable:
            pass

    discard = cancel

    def health(self) -> dict:
        if not (self.s.worker_url and self.s.worker_token):
            return dict(ready=False, state="not_configured", message="GPU worker is not configured (WORKER_URL / WORKER_TOKEN).")
        try:
            r = self.c.get("/health", timeout=6)
        except httpx.HTTPError:
            return dict(ready=False, state="unreachable", message="GPU worker is unreachable (pod stopped or starting).")
        if r.status_code == 401:
            return dict(ready=False, state="auth_failed", message="GPU worker rejected the configured token.")
        if r.status_code != 200:
            return dict(ready=False, state="error", message=f"GPU worker returned HTTP {r.status_code}.")
        h = r.json()
        if not h.get("cuda"):
            return dict(ready=False, state="no_gpu", message="Worker is up but reports no CUDA GPU.", detail=h)
        if not (h.get("model_loaded") or h.get("checkpoint_present")):
            return dict(ready=False, state="no_checkpoint", message="Worker has a GPU but the DiffWater checkpoint is missing: use GPU Worker -> 'Download / load model' (or set CHECKPOINT_URL on the worker).", detail=h)
        return dict(ready=True, state="ready", message="GPU worker ready.", gpu=h.get("gpu"),
                    vram_total_mb=h.get("vram_total_mb"), model_loaded=h.get("model_loaded"),
                    checkpoint_present=h.get("checkpoint_present"), worker_busy=h.get("busy"), detail=h)


class LocalExecutor:
    """Runs the same worker core in this process. Only sensible with a local CUDA GPU (or LOCAL_ALLOW_CPU for tests)."""
    kind = "local"

    def __init__(self, s: Settings, engine=None, allow_cpu=False):
        root = Path(__file__).resolve().parents[2]
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from worker.core import JobManager
        if engine is None:
            from worker.engine import DiffWaterEngine
            engine = DiffWaterEngine()
        self.engine, self.allow_cpu = engine, allow_cpu
        self.mgr = JobManager(engine)

    def submit(self, data, seed=0):
        return self.mgr.submit(data, seed)

    def state(self, rid):
        return self.mgr.state(rid)

    def result(self, rid):
        return self.mgr.result(rid)

    def cancel(self, rid):
        self.mgr.cancel(rid)

    def discard(self, rid):
        self.mgr.discard(rid)

    def health(self):
        h = self.engine.health()
        if not h.get("cuda") and not self.allow_cpu:
            return dict(ready=False, state="no_gpu", message="No local CUDA GPU; use a remote GPU worker.", detail=h)
        return dict(ready=True, state="ready", message="Local engine ready" + ("" if h.get("cuda") else " (CPU: ~2.4 h per image, measured 4.4 s/step)"),
                    gpu=h.get("gpu"), detail=h)


class NoExecutor:
    kind = "none"

    def health(self):
        return dict(ready=False, state="not_configured", message="No GPU executor configured (EXECUTOR=none).")


_ex = None
_health_cache = (0.0, None)


def get_executor():
    global _ex
    if _ex is None:
        s = get_settings()
        if s.executor == "remote":
            _ex = RemoteExecutor(s)
        elif s.executor == "local":
            _ex = LocalExecutor(s, allow_cpu=s.local_allow_cpu)
        elif s.executor == "kaggle":
            from .kaggle_exec import KaggleExecutor
            _ex = KaggleExecutor(s)
        else:
            _ex = NoExecutor()
    return _ex


def set_executor(ex):
    global _ex, _health_cache
    _ex, _health_cache = ex, (0.0, None)


def readiness(max_age=5.0) -> dict:
    global _health_cache
    t, h = _health_cache
    if h is None or time.monotonic() - t > max_age:
        h = get_executor().health()
        _health_cache = (time.monotonic(), h)
    return h
