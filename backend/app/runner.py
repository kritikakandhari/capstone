"""Persistent job runner: state lives in the DB, so a restart resumes (remote job id kept) or requeues."""
import threading
import time
from datetime import datetime, timezone

from sqlalchemy import select, update

from .config import get_settings
from .db import session_scope
from .executors import Unreachable, get_executor
from .models import Job
from .storage import get_storage

POLL_S = 1.0
IDLE_S = 1.0
_stop = threading.Event()
_thread = None


def _now():
    return datetime.now(timezone.utc)


def recover():
    """Jobs left 'running' by a previous process: resume if we know the remote id, otherwise requeue."""
    with session_scope() as db:
        for j in db.scalars(select(Job).where(Job.status == "running")):
            if not j.remote_job_id:
                j.status = "queued"


def claim_next():
    with session_scope() as db:
        j = db.scalars(select(Job).where(Job.status == "queued").order_by(Job.created_at).limit(1)).first()
        if not j:
            # a resumed job (running + remote id) that no thread owns yet
            return None
        r = db.execute(update(Job).where(Job.id == j.id, Job.status == "queued")
                       .values(status="running", started_at=_now()))
        return j.id if r.rowcount == 1 else None


def resumable():
    with session_scope() as db:
        j = db.scalars(select(Job).where(Job.status == "running", Job.remote_job_id.is_not(None))
                       .order_by(Job.created_at).limit(1)).first()
        return j.id if j else None


def _fail(job_id, msg):
    with session_scope() as db:
        j = db.get(Job, job_id)
        if j and j.status in ("queued", "running"):
            j.status, j.error, j.finished_at = "failed", msg, _now()


def process(job_id: str, poll_s: float | None = None):
    s, ex, store = get_settings(), get_executor(), get_storage()
    poll = max(POLL_S if poll_s is None else poll_s, getattr(ex, "min_poll_s", 0))   # remote batch APIs (Kaggle) must not be polled every second
    lost_after = getattr(ex, "lost_after_s", s.worker_lost_after_s)
    with session_scope() as db:
        j = db.get(Job, job_id)
        rid, input_key = j.remote_job_id, j.input_key
    from . import restore_post
    if restore_post.load_options(job_id).get("mode") in restore_post.CPU_MODES:     # CPU-only product: no GPU worker involved
        return restore_post.run_detail_job(job_id)
    try:
        if not rid:
            rid = ex.submit(store.get(input_key), 0)
            with session_scope() as db:
                db.get(Job, job_id).remote_job_id = rid
    except Unreachable as e:
        return _fail(job_id, f"GPU worker unreachable when submitting: {e}")
    except Exception as e:
        return _fail(job_id, f"Submit failed: {e}")

    first_fail = None
    while not _stop.is_set():
        with session_scope() as db:
            if db.get(Job, job_id).status == "cancelled":
                ex.cancel(rid)
                return
        try:
            st = ex.state(rid)
            first_fail = None
        except Unreachable as e:
            first_fail = first_fail or time.monotonic()
            if time.monotonic() - first_fail > lost_after:
                return _fail(job_id, f"GPU worker unreachable for >{lost_after}s: {e}")
            time.sleep(poll)
            continue
        if st is None:
            return _fail(job_id, "GPU worker no longer knows this job (it was probably restarted).")
        status = st["status"]
        if status in ("queued", "running"):
            with session_scope() as db:
                j = db.get(Job, job_id)
                if j.status == "running":
                    j.step, j.total_steps = st.get("step") or 0, st.get("total")
                    if st.get("message"):      # live phase text (e.g. "Queued on Kaggle for 12 min"); replaced by the result metadata on success
                        j.meta = {"progress": {"message": st["message"], "url": st.get("url")}}
        elif status == "succeeded":
            try:
                png = ex.result(rid)
                meta = st.get("meta") or {}
                key = f"jobs/{job_id}/enhanced.png"
                store.put(key, png, "image/png")
                with session_scope() as db:
                    j = db.get(Job, job_id)
                    if j.status == "cancelled":
                        return
                    j.output_key, j.meta = key, meta                 # stays 'running' until the chosen product has been composed
                    j.gpu_seconds = float(meta.get("inference_s") or 0)
                restore_post.finalize(job_id)
                with session_scope() as db:
                    j = db.get(Job, job_id)
                    j.status, j.step, j.total_steps, j.finished_at = "succeeded", meta.get("steps"), meta.get("steps"), _now()
                ex.discard(rid)
            except Exception as e:
                _fail(job_id, f"Could not collect result: {e}")
            return
        elif status == "failed":
            return _fail(job_id, f"Worker error: {st.get('error')}")
        elif status == "cancelled":
            with session_scope() as db:
                j = db.get(Job, job_id)
                j.status, j.finished_at = "cancelled", _now()
            return
        time.sleep(poll)


def loop():
    recover()
    while not _stop.is_set():
        try:
            jid = resumable() or claim_next()
        except Exception:
            jid = None
        if jid:
            try:
                process(jid)
            except Exception as e:  # never kill the runner
                _fail(jid, f"Internal error: {type(e).__name__}: {e}")
        else:
            _stop.wait(IDLE_S)


def start():
    global _thread
    _stop.clear()
    _thread = threading.Thread(target=loop, daemon=True, name="job-runner")
    _thread.start()


def stop():
    _stop.set()
    if _thread:
        _thread.join(timeout=5)
