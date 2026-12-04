"""Runtime GPU-worker link (ADMIN only). Lets the site owner (re)connect a remote worker without editing .env, and tests it.
Security model:
 * only administrators may test, connect, warm up or disconnect (gpu_routes.admin_user); production additionally needs ALLOW_WORKER_CONFIG=true;
 * destination validation (SSRF): https only (http only for loopback in non-production), no credentials/path/query in the URL, port 443 in production,
   every resolved address must be public (loopback allowed only in non-production), redirects are never followed, only fixed /health-type paths are
   requested and no response body is ever echoed back;
 * URL + token live server-side (file next to the database); no API returns them, errors never contain them;
 * disconnect restores the configuration that existed before the first connect (e.g. EXECUTOR=local or the .env worker);
 * switching to a DIFFERENT worker while remote jobs are running is refused (409) unless force=true, which fails those jobs explicitly with a clear reason.
Residual risk (documented): DNS can change between validation and use (rebinding); the token is only sent to the validated host over TLS."""
import ipaddress, json, os, re, socket
from pathlib import Path
from urllib.parse import urlparse

import httpx
from sqlalchemy import select

from . import executors, sfm_exec, train_exec
from .config import get_settings
from .db import session_scope
from .models import Job, Reconstruction, TrainingRun

_state = dict(last_error=None, source="env", orig=None)
_cache = [0.0, None, None]
LOOPBACK = {"localhost", "127.0.0.1", "::1"}


class LinkError(ValueError):
    def __init__(self, msg, code=400):
        super().__init__(msg); self.code = code


def _file() -> Path:
    return Path(get_settings().local_storage_dir).resolve().parent / "gpu_link.json"


def allowed() -> bool:
    s = get_settings()
    return (not s.is_prod) or bool(s.allow_worker_config)


def clean_url(url: str) -> str:
    """Validate and normalise to scheme://host[:port]. Raises LinkError for anything unsafe."""
    s = get_settings()
    try:
        u = urlparse((url or "").strip()); port = u.port
    except ValueError:
        raise LinkError("Malformed URL")
    if u.scheme not in ("http", "https") or not u.hostname:
        raise LinkError("URL must start with https://")
    if u.username or u.password or "@" in u.netloc:
        raise LinkError("Credentials inside the URL are not allowed (paste the token separately)")
    if u.path not in ("", "/") or u.query or u.fragment or u.params:
        raise LinkError("Give only the worker's base URL (no path, query or fragment)")
    host = u.hostname.lower()
    loop = host in LOOPBACK
    if u.scheme == "http" and not (loop and not s.is_prod):
        raise LinkError("Use https:// (plain http is only accepted for localhost in a non-production install)")
    if s.is_prod and port not in (None, 443):
        raise LinkError("Only port 443 is accepted in production")
    try:
        infos = {i[4][0] for i in socket.getaddrinfo(host, port or (443 if u.scheme == "https" else 80), type=socket.SOCK_STREAM)}
    except OSError:
        raise LinkError("The host name does not resolve")
    for a in infos:
        ip = ipaddress.ip_address(a.split("%")[0])
        if ip.is_loopback and not s.is_prod:
            continue
        if not ip.is_global:
            raise LinkError("The host resolves to a private, loopback, link-local or otherwise non-public address, which is not accepted")
    return f"{u.scheme}://{u.netloc}".rstrip("/")


def probe(url: str, token: str, timeout=10) -> dict:
    """Ask a worker for /health, /train/health, /sfm/health with the given credentials. Never raises, never echoes bodies; returns no secrets.
    `ready_for_enhancement` requires CUDA AND the DiffWater checkpoint (present or loaded), not CUDA alone."""
    out = dict(reachable=False, authenticated=False, gpu=None, vram_total_mb=None, model_loaded=None, checkpoint_present=None, busy=None,
               capabilities=dict(enhance=False, train=False, sfm_cuda=None), needs_warmup=False, message="")
    try:
        with httpx.Client(base_url=url, headers={"Authorization": f"Bearer {token}"}, timeout=timeout, follow_redirects=False) as c:
            r = c.get("/health")
            out["reachable"] = True
            if r.status_code == 401:
                out["message"] = "The worker rejected the token (HTTP 401)."; return out
            if r.status_code != 200 or "json" not in r.headers.get("content-type", ""):
                out["message"] = f"Unexpected response (HTTP {r.status_code}): is this an AquaRecon worker URL?"; return out
            try:
                j = r.json()
            except ValueError:
                out["message"] = "Not an AquaRecon worker (invalid health response)."; return out
            if not isinstance(j, dict) or "cuda" not in j:
                out["message"] = "Not an AquaRecon worker (unexpected health response)."; return out
            out["authenticated"] = True
            out.update(gpu=j.get("gpu"), vram_total_mb=j.get("vram_total_mb"), model_loaded=bool(j.get("model_loaded")),
                       checkpoint_present=bool(j.get("checkpoint_present")), busy=j.get("busy"))
            model_ok = out["model_loaded"] or out["checkpoint_present"]
            out["capabilities"]["enhance"] = bool(j.get("cuda")) and model_ok
            out["needs_warmup"] = bool(j.get("cuda")) and not model_ok
            try:
                t = c.get("/train/health")
                tj = t.json() if t.status_code == 200 else {}
                out["capabilities"]["train"] = bool(tj.get("available"))
                out["train_message"] = str(tj.get("message") or "")[:200] if t.status_code == 200 else f"HTTP {t.status_code}"
            except Exception:
                out["train_message"] = "no /train endpoint (old worker code: load the update bundle)"
            try:
                sf = c.get("/sfm/health")
                if sf.status_code == 200:
                    out["capabilities"]["sfm_cuda"] = bool(sf.json().get("colmap_cuda"))
            except Exception:
                pass
            if not j.get("cuda"):
                out["message"] = "Connected, but the worker reports no CUDA GPU."
            elif not model_ok:
                out["message"] = "Connected, but the DiffWater checkpoint is not on the worker: use 'Download / load model' (or set CHECKPOINT_URL on the worker)."
            else:
                out["message"] = "Connected."
    except httpx.HTTPError as e:
        out["message"] = f"Cannot reach the worker ({type(e).__name__}). A temporary tunnel may have ended: start the worker again and paste the new URL."
    return out


def running_remote_jobs() -> int:
    s = get_settings()
    with session_scope() as db:
        n = len(db.scalars(select(Job.id).where(Job.status == "running", Job.remote_job_id.is_not(None))).all())
        n += len(db.scalars(select(TrainingRun.id).where(TrainingRun.status == "running", TrainingRun.remote_id.is_not(None))).all())
        if s.sfm_executor == "remote":
            n += len(db.scalars(select(Reconstruction.id).where(Reconstruction.status == "running", Reconstruction.remote_id.is_not(None))).all())
    return n


def _fail_running_remote(reason: str):
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc); s = get_settings()
    with session_scope() as db:
        rows = list(db.scalars(select(Job).where(Job.status == "running", Job.remote_job_id.is_not(None))))
        rows += list(db.scalars(select(TrainingRun).where(TrainingRun.status == "running", TrainingRun.remote_id.is_not(None))))
        if s.sfm_executor == "remote":
            rows += list(db.scalars(select(Reconstruction).where(Reconstruction.status == "running", Reconstruction.remote_id.is_not(None))))
        for r in rows:
            r.status, r.error, r.finished_at = "failed", reason, now


def kaggle_mode() -> bool:
    """EXECUTOR=kaggle was chosen explicitly: a saved/runtime/environment remote-tunnel configuration must never override it."""
    return get_settings().executor == "kaggle"


def _no_remote_in_kaggle_mode():
    if kaggle_mode():
        raise LinkError("This server runs in Kaggle mode (EXECUTOR=kaggle): the remote tunnel worker is disabled. Restart without --gpu kaggle to use a tunnel.", 409)


def _remember_original():
    if _state["orig"] is None:
        s = get_settings()
        _state["orig"] = dict(executor=s.executor, train_executor=s.train_executor, worker_url=s.worker_url, worker_token=s.worker_token)


def _reset_executors():
    s = get_settings()
    executors.set_executor(None); train_exec.set_train(None)
    if s.sfm_executor == "remote":
        sfm_exec.set_sfm(None)


def _apply(url: str, token: str):
    s = get_settings(); _remember_original()
    s.worker_url, s.worker_token = url, token
    s.executor, s.train_executor = "remote", "remote"     # enhancement + training go to the worker; SfM stays on this machine unless SFM_EXECUTOR=remote
    _cache[:] = [0.0, None, None]; _reset_executors(); _state["source"] = "runtime"


def connect(url: str, token: str, persist=True, force=False) -> dict:
    _no_remote_in_kaggle_mode()
    s = get_settings(); url = clean_url(url)
    if not token or len(token) < 8 or len(token) > 512 or re.search(r"\s", token):
        raise LinkError("Token missing or malformed")
    st = probe(url, token)
    if not st["authenticated"]:
        _state["last_error"] = st["message"]; raise LinkError(st["message"])
    if s.worker_url and s.worker_url.rstrip("/") != url:
        n = running_remote_jobs()
        if n and not force:
            raise LinkError(f"{n} job(s) are running on the current worker. Switching would orphan them: wait, cancel them, or reconnect with force=true (they will be marked failed).", 409)
        if n:
            _fail_running_remote("Failed: the GPU worker was switched while this job was running.")
    _apply(url, token)
    if persist:
        f = _file(); f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(dict(url=url, token=token)))
        try: os.chmod(f, 0o600)
        except OSError: pass
    _state["last_error"] = None
    return status()


def disconnect(force=False) -> dict:
    _no_remote_in_kaggle_mode()
    s = get_settings()
    n = running_remote_jobs() if s.worker_url else 0
    if n and not force:
        raise LinkError(f"{n} job(s) are running on this worker; cancel/wait or disconnect with force=true (they will be marked failed).", 409)
    if n:
        _fail_running_remote("Failed: the GPU worker was disconnected while this job was running.")
    try: _file().unlink()
    except FileNotFoundError: pass
    o = _state["orig"]
    if o:   # back to exactly what the environment configured before the first connect
        s.executor, s.train_executor, s.worker_url, s.worker_token = o["executor"], o["train_executor"], o["worker_url"], o["worker_token"]
        _state["orig"] = None
    else:
        s.worker_url = s.worker_token = ""
    _reset_executors(); _state["source"] = "env" if s.worker_url else "none"
    return status()


def warmup() -> dict:
    _no_remote_in_kaggle_mode()
    s = get_settings()
    if not (s.worker_url and s.worker_token):
        raise LinkError("No worker connected")
    try:
        r = httpx.post(s.worker_url.rstrip("/") + "/warmup", headers={"Authorization": f"Bearer {s.worker_token}"}, timeout=900, follow_redirects=False)
    except httpx.HTTPError as e:
        raise LinkError(f"Worker unreachable during warm-up ({type(e).__name__})", 502)
    if r.status_code != 200:
        raise LinkError(f"Warm-up failed (HTTP {r.status_code}); see the worker log", 502)
    executors._health_cache = (0.0, None)
    return status()


def load_persisted():
    if kaggle_mode():     # explicit Kaggle mode wins over a previously saved tunnel
        return
    try:
        d = json.loads(_file().read_text())
        _apply(clean_url(d["url"]), d["token"]); _state["source"] = "saved"
    except Exception:
        pass


def _kaggle_block(refresh=False):
    from . import executors
    ex = executors.get_executor()
    if getattr(ex, "kind", "") != "kaggle":
        return None
    if refresh:
        ex._diag = (0.0, None); executors.set_executor(ex)
    return ex.diagnose()


def status(test=True, refresh=False) -> dict:
    s = get_settings()
    km = kaggle_mode()
    base = dict(configured=bool(s.worker_url and s.worker_token) and not km, host=urlparse(s.worker_url).hostname if (s.worker_url and not km) else None,
                source="kaggle" if km else (_state["source"] if s.worker_url else "none"), can_configure=allowed() and not km, mode_enhance=s.executor, mode_train=s.train_executor,
                mode_sfm=s.sfm_executor, last_error=_state["last_error"], running_remote_jobs=running_remote_jobs() if (s.worker_url and not km) else 0, executor=s.executor, remote_config_ignored=bool(km and s.worker_url))
    if base["configured"] and test:
        import time
        key = (s.worker_url, s.worker_token); t, k, v = _cache
        if k != key or time.monotonic() - t > 4:    # a few seconds of caching so polling clients cannot hammer the worker
            v = probe(s.worker_url, s.worker_token, timeout=8); _cache[:] = [time.monotonic(), key, v]
        base.update(v)
    else:
        base.update(reachable=False, authenticated=False, capabilities=dict(enhance=False, train=False, sfm_cuda=None), needs_warmup=False,
                    message="No GPU worker connected. Local CPU features (depth, COLMAP) and imported results work; enhancement and NeRF/3DGS training need a worker or the offline GPU notebook workflow.")
    if s.executor == "kaggle":
        k = _kaggle_block(refresh)
        if k is not None:
            base.update(kaggle=k, reachable=bool(k["auth"]["ok"]), authenticated=bool(k["auth"]["ok"]), needs_warmup=False,
                        capabilities=dict(enhance=bool(k["submit_ready"]), train=False, sfm_cuda=None),
                        message=("Kaggle GPU verified by a completed job." if k["gpu_verified"] else "Kaggle submission available, GPU not yet verified." if k["submit_ready"] else (k.get("next") or "Kaggle GPU not available.")))
    return base
