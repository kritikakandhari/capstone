"""SfM execution backends. Local runs COLMAP in this process's host; remote talks to the worker's /sfm endpoints."""
import sys
from pathlib import Path

import httpx

from .config import get_settings
from .executors import Unreachable


class RemoteSfm:
    kind = "remote"

    def __init__(self, s):
        self.c = httpx.Client(base_url=s.worker_url.rstrip("/"), timeout=max(s.worker_timeout_s, 60),
                              headers={"Authorization": f"Bearer {s.worker_token}"})

    def _req(self, m, path, **kw):
        try:
            return self.c.request(m, path, **kw)
        except httpx.HTTPError as e:
            raise Unreachable(f"{type(e).__name__}: {e}")

    def health(self):
        s = get_settings()
        if not (s.worker_url and s.worker_token):
            return dict(ready=False, message="GPU worker is not configured (WORKER_URL / WORKER_TOKEN).")
        try:
            r = self.c.get("/sfm/health", timeout=8)
        except httpx.HTTPError:
            return dict(ready=False, message="Reconstruction worker is unreachable.")
        if r.status_code != 200:
            return dict(ready=False, message=f"Worker returned HTTP {r.status_code} (does it support /sfm?).")
        h = r.json()
        return dict(ready=bool(h.get("available")), message="ready" if h.get("available") else h.get("message"),
                    colmap=h.get("version"), gpu=h.get("gpu"))

    def submit(self, zip_bytes, params):
        import json
        r = self._req("POST", "/sfm", files={"file": ("input.zip", zip_bytes, "application/zip")}, data={"params": json.dumps(params)})
        if r.status_code != 202:
            raise RuntimeError(f"worker rejected job ({r.status_code}): {r.text[:200]}")
        return r.json()["id"]

    def state(self, rid):
        r = self._req("GET", f"/sfm/{rid}")
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.json()

    def artifact(self, rid, name) -> bytes:
        r = self._req("GET", f"/sfm/{rid}/artifact/{name}")
        r.raise_for_status()
        return r.content

    def cancel(self, rid):
        try:
            self._req("DELETE", f"/sfm/{rid}")
        except Unreachable:
            pass

    discard = cancel


class LocalSfm:
    kind = "local"

    def __init__(self, s):
        root = Path(__file__).resolve().parents[2]
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from worker.sfm_jobs import SfmManager
        self.m = SfmManager(Path(s.local_storage_dir).resolve().parent / "sfm_work")

    def health(self):
        from worker import sfm
        i = sfm.colmap_info()
        return dict(ready=bool(i.get("available")), message="ready" if i.get("available") else i.get("message"),
                    colmap=i.get("version"), gpu=i.get("gpu"))

    def submit(self, zip_bytes, params):
        return self.m.submit(zip_bytes, params)

    def state(self, rid):
        return self.m.state(rid)

    def artifact(self, rid, name) -> bytes:
        return self.m.artifact(rid, name).read_bytes()

    def cancel(self, rid):
        self.m.cancel(rid)

    def discard(self, rid):
        self.m.discard(rid)


class NoSfm:
    kind = "none"

    def health(self):
        return dict(ready=False, message="3D reconstruction is not configured (SFM_EXECUTOR=none).")


_ex = None


def get_sfm():
    global _ex
    if _ex is None:
        s = get_settings()
        _ex = {"remote": RemoteSfm, "local": LocalSfm}.get(s.sfm_executor, lambda _: NoSfm())(s)
    return _ex


def set_sfm(ex):
    global _ex
    _ex = ex
