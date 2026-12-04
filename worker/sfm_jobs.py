"""Background SfM job manager (one COLMAP job at a time). Used by worker/server.py and the backend's local executor."""
import shutil, tempfile, threading, time, uuid
from pathlib import Path

from . import sfm

TTL_S = 6 * 3600


class SfmManager:
    def __init__(self, root=None):
        self.root = Path(root or tempfile.gettempdir()) / "aquarecon_sfm"
        self.root.mkdir(parents=True, exist_ok=True)
        self.jobs, self.lock, self.run_lock = {}, threading.Lock(), threading.Lock()

    def busy(self):
        return any(j["status"] in ("queued", "running") for j in self.jobs.values())

    def submit(self, zip_bytes: bytes, params=None, versions=None):
        self._gc()
        jid = uuid.uuid4().hex[:16]
        d = self.root / jid
        d.mkdir(parents=True)
        (d / "input.zip").write_bytes(zip_bytes)
        j = dict(id=jid, status="queued", stage="queued", pct=0.0, message="Queued", error=None, report=None,
                 artifacts=[], cancel=False, dir=d, created=time.time())
        with self.lock:
            self.jobs[jid] = j
        threading.Thread(target=self._run, args=(j, params or {}, versions), daemon=True, name=f"sfm-{jid}").start()
        return jid

    def _run(self, j, params, versions):
        with self.run_lock:
            if j["cancel"]:
                j["status"] = "cancelled"; return
            j["status"] = "running"
            def prog(stage, pct, msg):
                j.update(stage=stage, pct=round(float(pct), 1), message=msg)
            try:
                res = sfm.run_sfm(j["dir"] / "input.zip", j["dir"] / "work", params, prog, lambda: j["cancel"], versions)
                j.update(report=res["report"], artifacts=sorted(res["artifacts"]), status="succeeded", pct=100.0)
                j["paths"] = res["artifacts"]
            except sfm.SfmCancelled:
                j.update(status="cancelled", message="Cancelled")
            except sfm.SfmError as e:
                j.update(status="failed", error=str(e))
            except Exception as e:
                j.update(status="failed", error=f"{type(e).__name__}: {e}")
            if j["status"] == "failed":
                j["log_tail"] = sfm.log_tail(j["dir"] / "work")
            j["finished"] = time.time()

    def state(self, jid):
        j = self.jobs.get(jid)
        if not j:
            return None
        return {k: j.get(k) for k in ("id", "status", "stage", "pct", "message", "error", "report", "artifacts", "log_tail")}

    def artifact(self, jid, name):
        j = self.jobs.get(jid)
        p = (j or {}).get("paths", {}).get(name)
        return Path(p) if p and Path(p).exists() else None

    def cancel(self, jid):
        if jid in self.jobs:
            self.jobs[jid]["cancel"] = True

    def discard(self, jid):
        j = self.jobs.pop(jid, None)
        if j:
            j["cancel"] = True
            shutil.rmtree(j["dir"], ignore_errors=True)

    def _gc(self):
        now = time.time()
        for jid, j in list(self.jobs.items()):
            if j.get("finished") and now - j["finished"] > TTL_S:
                self.discard(jid)
