"""In-process depth runner (Depth Anything V2 Small is small: CPU is fine, CUDA is used automatically if this host has it)."""
import io, json, sys, threading, zipfile
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import select, update

from .config import get_settings
from .db import session_scope
from .models import DepthRun
from .storage import get_storage

IDLE_S = 1.0
_stop = threading.Event()
_thread = None
_engine = None


def _worker():
    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from worker import depth
    return depth


def set_engine(e):
    global _engine
    _engine = e


def engine():
    global _engine
    if _engine is None:
        _engine = _worker().DepthEngine()
    return _engine


def health():
    s = get_settings()
    if not s.depth_enabled:
        return dict(ready=False, message="Depth estimation is disabled (DEPTH_ENABLED=false).")
    if _engine is not None and getattr(_engine, "name", "").startswith("fake"):  # tests only
        return dict(ready=True, message="ready (test engine)", device="test")
    i = _worker().env_info()
    return dict(ready=bool(i["available"]), message=i["message"] if i["available"] else f"{i.get('message')} (pip install -r backend/requirements-depth.txt)",
                device=("cuda: " + i["gpu"]) if i.get("cuda") else "cpu")


def _now():
    return datetime.now(timezone.utc)


def _fail(did, msg):
    with session_scope() as db:
        x = db.get(DepthRun, did)
        if x and x.status in ("queued", "running"):
            x.status, x.error, x.finished_at = "failed", msg, _now()


def recover():
    with session_scope() as db:
        for x in db.scalars(select(DepthRun).where(DepthRun.status == "running")):
            x.status = "queued"  # in-process job lost on restart: just run again


def claim():
    with session_scope() as db:
        x = db.scalars(select(DepthRun).where(DepthRun.status == "queued").order_by(DepthRun.created_at).limit(1)).first()
        if not x:
            return None
        n = db.execute(update(DepthRun).where(DepthRun.id == x.id, DepthRun.status == "queued").values(status="running", started_at=_now(), stage="loading_model", pct=2.0))
        return x.id if n.rowcount == 1 else None


def _set(did, stage, pct, msg):
    with session_scope() as db:
        x = db.get(DepthRun, did)
        if x and x.status == "running":
            x.stage, x.pct, x.message = stage, round(pct, 1), msg
        return x.status if x else None


def process(did: str):
    from PIL import Image
    d, store = _worker(), get_storage()
    with session_scope() as db:
        x = db.get(DepthRun, did)
        key, names, gt_scale = x.input_key, list(x.names), float((x.params or {}).get("gt_scale", 0.001))
    zin = zipfile.ZipFile(io.BytesIO(store.get(key)))
    zn = set(zin.namelist())
    load = lambda p: Image.open(io.BytesIO(zin.read(p))).convert("RGB")
    pairs = [(n, load(f"originals/{n}.png"), load(f"enhanced/{n}.png") if f"enhanced/{n}.png" in zn else None) for n in names]
    gt = {}
    for n in names:
        g = next((p for p in zn if p.startswith(f"gt/{n}.")), None)
        if g:
            try:
                gt[n] = d.load_gt(zin.read(g), g, gt_scale)
            except Exception as e:
                return _fail(did, f"Ground-truth depth for {n} is unusable: {e}")
            ow, oh = pairs[names.index(n)][1].size
            if abs(gt[n].shape[1] / gt[n].shape[0] - ow / oh) > 0.01 * ow / oh:
                return _fail(did, f"Ground-truth depth for {n} has a different aspect ratio ({gt[n].shape[1]}x{gt[n].shape[0]}) than the image ({ow}x{oh})")
    _set(did, "loading_model", 4, "Loading Depth Anything V2 Small")
    eng = engine()
    eng.load()
    cancelled = lambda: _is_cancelled(did)
    prog = lambda k, n: _set(did, "estimating", 8 + 87 * k / n, f"Estimated depth for {k}/{n} image{'s' if n > 1 else ''}")
    _set(did, "estimating", 8, "Estimating depth")
    out = Path(get_settings().local_storage_dir).resolve().parent / "depth_work" / did
    try:
        report, arts = d.run_pairs(eng, pairs, out, prog, cancelled, gt or None)
    except RuntimeError as e:
        if "cancelled" in str(e):
            return
        raise
    report["versions"] = dict(python=sys.version.split()[0])
    (out / "report.json").write_text(json.dumps(report, indent=1)); arts["report.json"] = out / "report.json"
    with zipfile.ZipFile(out / "depth_all.zip", "w", zipfile.ZIP_STORED) as z:
        for n, p in sorted(arts.items()):
            z.write(p, n)
    arts["depth_all.zip"] = out / "depth_all.zip"
    rec = []
    for n, p in sorted(arts.items()):
        k = f"depth/{did}/{n}"
        b = Path(p).read_bytes()
        store.put(k, b, "application/octet-stream")
        rec.append(dict(name=n, key=k, size=len(b)))
    import shutil
    shutil.rmtree(out, ignore_errors=True)
    with session_scope() as db:
        x = db.get(DepthRun, did)
        if x.status == "cancelled":
            return
        x.status, x.report, x.artifacts, x.stage, x.pct, x.message, x.finished_at = "succeeded", report, rec, "done", 100.0, "Finished", _now()


def _is_cancelled(did):
    with session_scope() as db:
        x = db.get(DepthRun, did)
        return not x or x.status == "cancelled"


def loop():
    recover()
    while not _stop.is_set():
        try:
            did = claim()
        except Exception:
            did = None
        if did:
            try:
                process(did)
            except Exception as e:
                _fail(did, f"{type(e).__name__}: {e}")
        else:
            _stop.wait(IDLE_S)


def start():
    global _thread
    _stop.clear()
    _thread = threading.Thread(target=loop, daemon=True, name="depth-runner")
    _thread.start()


def stop():
    _stop.set()
    if _thread:
        _thread.join(timeout=3)
