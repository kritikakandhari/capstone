"""Persistent training runner. Jobs are long (minutes-hours) so state lives in the DB and a restart resumes polling."""
import threading
import time
from datetime import datetime, timezone

from sqlalchemy import select, update

from .config import get_settings
from .db import session_scope
from .executors import Unreachable
from . import plyinfo
from .models import Reconstruction, TrainingRun
from .storage import get_storage
from .train_exec import get_train

POLL_S, IDLE_S = 3.0, 1.0
_stop = threading.Event()
_thread = None


def _now():
    return datetime.now(timezone.utc)


def _fail(tid, msg, tail=None):
    with session_scope() as db:
        t = db.get(TrainingRun, tid)
        if t and t.status in ("queued", "running"):
            t.status, t.error, t.finished_at = "failed", msg, _now()
            if tail:
                t.log_tail = tail[-2500:]


def recover():
    with session_scope() as db:
        for t in db.scalars(select(TrainingRun).where(TrainingRun.status == "running")):
            if not t.remote_id:
                t.status = "queued"


def claim():
    with session_scope() as db:
        t = db.scalars(select(TrainingRun).where(TrainingRun.status == "running", TrainingRun.remote_id.is_not(None))
                       .order_by(TrainingRun.created_at).limit(1)).first()
        if t:
            return t.id
        t = db.scalars(select(TrainingRun).where(TrainingRun.status == "queued").order_by(TrainingRun.created_at).limit(1)).first()
        if not t:
            return None
        n = db.execute(update(TrainingRun).where(TrainingRun.id == t.id, TrainingRun.status == "queued")
                       .values(status="running", started_at=_now(), stage="submitting"))
        return t.id if n.rowcount == 1 else None


def _inputs(db, t):
    """Original images (input.zip, or frames.zip for video runs), COLMAP model, and a previously generated aligned enhanced set."""
    r = db.get(Reconstruction, t.reconstruction_id)
    keys = {a["name"]: a["key"] for a in (r.artifacts or [])}
    img_key = keys.get("frames.zip") if r.input_kind == "video" else r.input_key
    return img_key, keys.get("sparse_model.zip"), keys.get("enhanced_aligned.zip") if t.experiment in ("E2", "E4") else None


def process(tid: str, poll_s=None):
    s, ex, store = get_settings(), get_train(), get_storage()
    poll = POLL_S if poll_s is None else poll_s
    with session_scope() as db:
        t = db.get(TrainingRun, tid)
        remote, exp, preset = t.remote_id, t.experiment, t.preset
        ik, sk, ek = _inputs(db, t)
    try:
        if not remote:
            if not (ik and sk):
                return _fail(tid, "Reconstruction artifacts are missing (sparse_model.zip / images)")
            remote = ex.submit(exp, preset, store.get(ik), store.get(sk), store.get(ek) if ek else None)
            with session_scope() as db:
                db.get(TrainingRun, tid).remote_id = remote
    except Unreachable as e:
        return _fail(tid, f"GPU worker unreachable when submitting: {e}")
    except Exception as e:
        return _fail(tid, f"Submit failed: {e}")
    lost = None
    while not _stop.is_set():
        with session_scope() as db:
            if db.get(TrainingRun, tid).status == "cancelled":
                ex.cancel(remote)
                return
        try:
            st = ex.state(remote)
            lost = None
        except Unreachable as e:
            lost = lost or time.monotonic()
            if time.monotonic() - lost > max(s.worker_lost_after_s, 300):
                return _fail(tid, f"GPU worker unreachable for >{max(s.worker_lost_after_s, 300)}s: {e}")
            time.sleep(poll)
            continue
        if st is None:
            return _fail(tid, "Worker no longer knows this run (the Colab session probably ended; artifacts were lost).")
        status = st["status"]
        if status in ("queued", "running"):
            with session_scope() as db:
                t = db.get(TrainingRun, tid)
                if t.status == "running":
                    t.stage, t.pct, t.step, t.total_steps = st.get("stage") or "running", st.get("pct") or 0.0, st.get("step") or 0, st.get("total")
                    t.message = (st.get("message") or "")[:250]
                    t.log_tail = (st.get("log_tail") or "")[-2500:] or t.log_tail
        elif status == "succeeded":
            try:
                arts = []
                for name in st.get("artifacts") or []:
                    data = ex.artifact(remote, name)
                    k = f"train/{tid}/{name}"
                    store.put(k, data, "application/octet-stream")
                    info = plyinfo.parse_header(data[:70000]) if name.lower().endswith(".ply") else None
                    arts.append(dict(name=name, key=k, size=len(data), **({"info": {x: info[x] for x in ("kind", "vertex_count", "format")}} if info else {})))
                    if name == "enhanced_aligned.zip":  # reusable by the other enhanced experiment
                        with session_scope() as db:
                            rec = db.get(Reconstruction, db.get(TrainingRun, tid).reconstruction_id)
                            if not any(a["name"] == name for a in (rec.artifacts or [])):
                                store.put(f"recon/{rec.id}/{name}", data, "application/zip")
                                rec.artifacts = [*(rec.artifacts or []), dict(name=name, key=f"recon/{rec.id}/{name}", size=len(data))]
                with session_scope() as db:
                    t = db.get(TrainingRun, tid)
                    if t.status == "cancelled":
                        return
                    t.status, t.report, t.artifacts, t.stage, t.pct, t.message = "succeeded", st.get("report"), arts, "done", 100.0, "Finished"
                    t.step, t.finished_at = st.get("step") or t.step, _now()
                ex.discard(remote)
            except Exception as e:
                _fail(tid, f"Could not collect results: {e}")
            return
        elif status == "failed":
            return _fail(tid, st.get("error") or "Training failed", st.get("log_tail"))
        elif status == "cancelled":
            with session_scope() as db:
                t = db.get(TrainingRun, tid)
                t.status, t.finished_at = "cancelled", _now()
            return
        time.sleep(poll)


def loop():
    recover()
    while not _stop.is_set():
        try:
            tid = claim()
        except Exception:
            tid = None
        if tid:
            try:
                process(tid)
            except Exception as e:
                _fail(tid, f"Internal error: {type(e).__name__}: {e}")
        else:
            _stop.wait(IDLE_S)


def start():
    global _thread
    _stop.clear()
    _thread = threading.Thread(target=loop, daemon=True, name="train-runner")
    _thread.start()


def stop():
    _stop.set()
    if _thread:
        _thread.join(timeout=3)
