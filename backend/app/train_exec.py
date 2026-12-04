"""Training execution backends (Nerfstudio on a CUDA worker). Same shape as sfm_exec."""
import json
import sys
from pathlib import Path

import httpx

from .config import get_settings
from .executors import Unreachable


class RemoteTrain:
    kind = "remote"

    def __init__(self, s):
        self.c = httpx.Client(base_url=s.worker_url.rstrip("/"), timeout=httpx.Timeout(600, connect=15),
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
            r = self.c.get("/train/health", timeout=8)
        except httpx.HTTPError:
            return dict(ready=False, message="GPU worker is unreachable (start the Colab worker notebook).")
        if r.status_code != 200:
            return dict(ready=False, message=f"Worker returned HTTP {r.status_code} (does it support /train?).")
        h = r.json()
        return dict(ready=bool(h.get("available")), message=h.get("message"), gpu=h.get("gpu"), vram_total_mb=h.get("vram_total_mb"),
                    nerfstudio=h.get("nerfstudio"), busy=h.get("busy"))

    def submit(self, exp, preset, images, sparse, enhanced=None, overrides=None):
        files = {"images": ("images.zip", images, "application/zip"), "sparse": ("sparse.zip", sparse, "application/zip")}
        if enhanced:
            files["enhanced"] = ("enhanced.zip", enhanced, "application/zip")
        r = self._req("POST", "/train", files=files, data=dict(exp=exp, preset=preset, overrides=json.dumps(overrides or {})))
        if r.status_code != 202:
            raise RuntimeError(f"worker rejected job ({r.status_code}): {r.text[:200]}")
        return r.json()["id"]

    def state(self, rid):
        r = self._req("GET", f"/train/{rid}")
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.json()

    def artifact(self, rid, name) -> bytes:
        r = self._req("GET", f"/train/{rid}/artifact/{name}")
        r.raise_for_status()
        return r.content

    def cancel(self, rid):
        try:
            self._req("DELETE", f"/train/{rid}")
        except Unreachable:
            pass

    discard = cancel


class LocalTrain:
    """Only meaningful on a host with CUDA + nerfstudio (never a CPU laptop)."""
    kind = "local"

    def __init__(self, s):
        root = Path(__file__).resolve().parents[2]
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from worker.train import TrainManager
        self.m = TrainManager(Path(s.local_storage_dir).resolve().parent / "train_work")

    def health(self):
        from worker.train import env_info
        h = env_info()
        return dict(ready=h["available"], message=h["message"], gpu=h.get("gpu"), vram_total_mb=h.get("vram_total_mb"), nerfstudio=h.get("nerfstudio"))

    def submit(self, exp, preset, images, sparse, enhanced=None, overrides=None):
        import tempfile
        d = Path(tempfile.mkdtemp(prefix="trainup_"))
        (d / "i.zip").write_bytes(images); (d / "s.zip").write_bytes(sparse)
        if enhanced:
            (d / "e.zip").write_bytes(enhanced)
        return self.m.submit(exp, preset, d / "i.zip", d / "s.zip", d / "e.zip" if enhanced else None, overrides)

    def state(self, rid):
        return self.m.state(rid)

    def artifact(self, rid, name) -> bytes:
        return self.m.artifact(rid, name).read_bytes()

    def cancel(self, rid):
        self.m.cancel(rid)

    def discard(self, rid):
        self.m.discard(rid)


class NoTrain:
    kind = "none"

    def health(self):
        return dict(ready=False, message="Training is not configured (TRAIN_EXECUTOR=none).")


_ex = None


def get_train():
    global _ex
    if _ex is None:
        s = get_settings()
        _ex = {"remote": RemoteTrain, "local": LocalTrain}.get(s.train_executor, lambda _: NoTrain())(s)
    return _ex


def set_train(ex):
    global _ex
    _ex = ex
