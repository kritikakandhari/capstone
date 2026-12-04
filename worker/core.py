"""Job manager shared by the HTTP worker and the in-process LocalExecutor. One job at a time (GPU-safe)."""
import io, queue, threading, time, uuid
from PIL import Image
from .engine import Cancelled


class JobManager:
    def __init__(self, engine, max_kept=50):
        self.engine = engine
        self.jobs = {}
        self.q = queue.Queue()
        self.max_kept = max_kept
        threading.Thread(target=self._loop, daemon=True).start()

    def submit(self, data: bytes, seed: int = 0) -> str:
        Image.open(io.BytesIO(data)).verify()  # fail fast on corrupt input
        jid = uuid.uuid4().hex
        self.jobs[jid] = dict(status="queued", step=0, total=None, error=None, meta=None, result=None,
                              cancel=False, created=time.time())
        self.q.put((jid, data, seed))
        self._gc()
        return jid

    def state(self, jid):
        j = self.jobs.get(jid)
        if not j:
            return None
        return {k: j[k] for k in ("status", "step", "total", "error", "meta")}

    def result(self, jid):
        j = self.jobs.get(jid)
        return j["result"] if j and j["status"] == "succeeded" else None

    def cancel(self, jid):
        j = self.jobs.get(jid)
        if j:
            j["cancel"] = True
            if j["status"] == "queued":
                j["status"] = "cancelled"

    def discard(self, jid):
        self.jobs.pop(jid, None)

    def busy(self):
        return sum(1 for j in self.jobs.values() if j["status"] in ("queued", "running"))

    def _gc(self):
        done = sorted((k for k, j in self.jobs.items() if j["status"] in ("succeeded", "failed", "cancelled")),
                      key=lambda k: self.jobs[k]["created"])
        for k in done[:-self.max_kept]:
            self.jobs.pop(k, None)

    def _loop(self):
        while True:
            jid, data, seed = self.q.get()
            j = self.jobs.get(jid)
            if not j or j["cancel"]:
                continue
            j["status"] = "running"

            def prog(n, total, j=j):
                j["step"], j["total"] = n, total
            try:
                img, meta = self.engine.enhance(Image.open(io.BytesIO(data)), progress=prog,
                                                cancelled=lambda j=j: j["cancel"], seed=seed)
                buf = io.BytesIO()
                img.save(buf, "PNG")
                j.update(result=buf.getvalue(), meta=meta, status="succeeded")
            except Cancelled:
                j["status"] = "cancelled"
            except Exception as e:  # report the real error
                j.update(status="failed", error=f"{type(e).__name__}: {e}")
