"""Persistent reconstruction runner (separate thread from the enhancement runner; jobs are long-running)."""
import io
import threading
import time
from datetime import datetime, timezone

from sqlalchemy import select, update

from .config import get_settings
from .db import session_scope
from .executors import Unreachable
from .models import Reconstruction
from .sfm_exec import get_sfm
from .storage import get_storage

POLL_S, IDLE_S = 2.0, 1.0
_stop = threading.Event()
_thread = None
MEDIA = {"png": "image/png", "jpg": "image/jpeg", "ply": "application/octet-stream", "json": "application/json", "zip": "application/zip"}


def _now():
    return datetime.now(timezone.utc)


def _fail(rid, msg):
    with session_scope() as db:
        r = db.get(Reconstruction, rid)
        if r and r.status in ("queued", "running"):
            r.status, r.error, r.finished_at = "failed", msg, _now()


def recover():
    with session_scope() as db:
        for r in db.scalars(select(Reconstruction).where(Reconstruction.status == "running")):
            if not r.remote_id:
                r.status = "queued"


def claim():
    with session_scope() as db:
        r = db.scalars(select(Reconstruction).where(Reconstruction.status == "running", Reconstruction.remote_id.is_not(None))
                       .order_by(Reconstruction.created_at).limit(1)).first()
        if r:
            return r.id
        r = db.scalars(select(Reconstruction).where(Reconstruction.status == "queued").order_by(Reconstruction.created_at).limit(1)).first()
        if not r:
            return None
        n = db.execute(update(Reconstruction).where(Reconstruction.id == r.id, Reconstruction.status == "queued")
                       .values(status="running", started_at=_now(), stage="submitting"))
        return r.id if n.rowcount == 1 else None


def process(rid: str, poll_s=None):
    s, ex, store = get_settings(), get_sfm(), get_storage()
    poll = POLL_S if poll_s is None else poll_s
    with session_scope() as db:
        r = db.get(Reconstruction, rid)
        remote, key, params = r.remote_id, r.input_key, dict(r.params or {})
    try:
        if not remote:
            remote = ex.submit(store.get(key), params)
            with session_scope() as db:
                db.get(Reconstruction, rid).remote_id = remote
    except Unreachable as e:
        return _fail(rid, f"Reconstruction worker unreachable when submitting: {e}")
    except Exception as e:
        return _fail(rid, f"Submit failed: {e}")
    lost = None
    while not _stop.is_set():
        with session_scope() as db:
            if db.get(Reconstruction, rid).status == "cancelled":
                ex.cancel(remote)
                return
        try:
            st = ex.state(remote)
            lost = None
        except Unreachable as e:
            lost = lost or time.monotonic()
            if time.monotonic() - lost > s.worker_lost_after_s:
                return _fail(rid, f"Worker unreachable for >{s.worker_lost_after_s}s: {e}")
            time.sleep(poll)
            continue
        if st is None:
            return _fail(rid, "Worker no longer knows this job (it was probably restarted).")
        status = st["status"]
        if status in ("queued", "running"):
            with session_scope() as db:
                r = db.get(Reconstruction, rid)
                if r.status == "running":
                    r.stage, r.pct, r.message = st.get("stage") or "running", st.get("pct") or 0.0, (st.get("message") or "")[:250]
        elif status == "succeeded":
            try:
                arts = []
                for name in st.get("artifacts") or []:
                    data = ex.artifact(remote, name)
                    k = f"recon/{rid}/{name}"
                    store.put(k, data, MEDIA.get(name.rsplit(".", 1)[-1], "application/octet-stream"))
                    arts.append(dict(name=name, key=k, size=len(data)))
                with session_scope() as db:
                    r = db.get(Reconstruction, rid)
                    if r.status == "cancelled":
                        return
                    r.status, r.report, r.artifacts, r.stage, r.pct, r.message = "succeeded", st.get("report"), arts, "done", 100.0, "Finished"
                    r.finished_at = _now()
                ex.discard(remote)
            except Exception as e:
                _fail(rid, f"Could not collect results: {e}")
            return
        elif status == "failed":
            return _fail(rid, st.get("error") or "Reconstruction failed")
        elif status == "cancelled":
            with session_scope() as db:
                r = db.get(Reconstruction, rid)
                r.status, r.finished_at = "cancelled", _now()
            return
        time.sleep(poll)


def loop():
    recover()
    while not _stop.is_set():
        try:
            rid = claim()
        except Exception:
            rid = None
        if rid:
            try:
                process(rid)
            except Exception as e:
                _fail(rid, f"Internal error: {type(e).__name__}: {e}")
        else:
            _stop.wait(IDLE_S)


def start():
    global _thread
    _stop.clear()
    _thread = threading.Thread(target=loop, daemon=True, name="sfm-runner")
    _thread.start()


def stop():
    _stop.set()
    if _thread:
        _thread.join(timeout=3)
