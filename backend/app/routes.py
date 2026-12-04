import io
import json
import re
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile
from PIL import Image, ImageOps
from pydantic import BaseModel, EmailStr, field_validator
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from . import executors
from .config import get_settings
from .db import get_db
from .models import Job, Project, User
from .security import current_user, hash_password, make_token, rate_limit, verify_password
from .storage import get_storage

api = APIRouter(prefix="/api", dependencies=[Depends(rate_limit("api", "rl_api_per_min", 60))])
ALLOWED = {"JPEG", "PNG", "WEBP", "BMP"}
_DUMMY_HASH = hash_password("dummy-password-for-timing")


# ------------------------------------------------------------------ auth
class Creds(BaseModel):
    email: EmailStr
    password: str

    @field_validator("password")
    @classmethod
    def _len(cls, v):
        if not 10 <= len(v) <= 128:
            raise ValueError("password must be 10-128 characters")
        return v


@api.post("/auth/register", dependencies=[Depends(rate_limit("auth", "rl_auth_per_min", 60))])
def register(c: Creds, db: Session = Depends(get_db)):
    if not get_settings().registration_open:
        raise HTTPException(403, "Registration is closed")
    email = c.email.lower()
    if db.scalar(select(User).where(User.email == email)):
        raise HTTPException(409, "Email already registered")
    u = User(email=email, password_hash=hash_password(c.password))
    db.add(u)
    db.commit()
    return {"token": make_token(u.id), "user": {"id": u.id, "email": u.email}}


@api.post("/auth/login", dependencies=[Depends(rate_limit("auth", "rl_auth_per_min", 60))])
def login(c: Creds, db: Session = Depends(get_db)):
    u = db.scalar(select(User).where(User.email == c.email.lower()))
    ok = verify_password(c.password, u.password_hash if u else _DUMMY_HASH)
    if not (u and ok):
        raise HTTPException(401, "Invalid email or password")
    return {"token": make_token(u.id), "user": {"id": u.id, "email": u.email}}


@api.get("/auth/me")
def me(u: User = Depends(current_user), db: Session = Depends(get_db)):
    from .security import is_admin
    return {"id": u.id, "email": u.email, "is_admin": is_admin(db, u)}


# ------------------------------------------------------------------ system
@api.get("/system/status")
def system_status(db: Session = Depends(get_db)):
    s = get_settings()
    h = executors.readiness()
    out = {k: h.get(k) for k in ("ready", "state", "message", "gpu", "vram_total_mb", "model_loaded", "worker_busy")}
    out["executor"] = executors.get_executor().kind
    out["queue_length"] = db.scalar(select(func.count()).select_from(Job).where(Job.status.in_(["queued", "running"])))
    try:
        get_storage().check()
        out["storage"] = {"ok": True, "backend": s.storage_backend}
    except Exception as e:
        out["storage"] = {"ok": False, "backend": s.storage_backend, "error": type(e).__name__}
    out["limits"] = dict(max_upload_mb=s.max_upload_mb, max_images_per_batch=s.max_images_per_batch,
                         max_jobs_per_day=s.max_jobs_per_user_per_day,
                         max_gpu_seconds_per_day=s.max_gpu_seconds_per_user_per_day, model_resolution=256,
                         diffusion_steps=2000)
    return out


# ------------------------------------------------------------------ helpers
def job_dict(j: Job):
    return dict(id=j.id, project_id=j.project_id, status=j.status, input_name=j.input_name, step=j.step,
                total_steps=j.total_steps, error=j.error, meta=j.meta, gpu_seconds=j.gpu_seconds,
                orig_size=[j.orig_width, j.orig_height], has_output=bool(j.output_key),
                created_at=j.created_at, started_at=j.started_at, finished_at=j.finished_at)


def project_dict(p: Project, with_jobs=True):
    d = dict(id=p.id, name=p.name, kind=p.kind, created_at=p.created_at, n_jobs=len(p.jobs),
             n_done=sum(j.status == "succeeded" for j in p.jobs), n_failed=sum(j.status == "failed" for j in p.jobs),
             n_active=sum(j.status in ("queued", "running") for j in p.jobs))
    if with_jobs:
        d["jobs"] = [job_dict(j) for j in p.jobs]
    if p.reconstructions:
        from .recon_routes import recon_dict
        d["reconstructions"] = [recon_dict(r) for r in p.reconstructions]
        d["n_active"] += sum(r.status in ("queued", "running") for r in p.reconstructions)
        from .train_routes import train_dict
        d["training"] = [train_dict(t) for t in p.training_runs]
        d["n_active"] += sum(t.status in ("queued", "running") for t in p.training_runs)
    if p.depth_runs:
        from .depth_routes import depth_dict
        d["depth"] = [depth_dict(x) for x in p.depth_runs]
        d["n_active"] += sum(x.status in ("queued", "running") for x in p.depth_runs)
    return d


def own_job(db, user, job_id) -> Job:
    j = db.get(Job, job_id)
    if not j or j.user_id != user.id:  # 404 (not 403) so ids can't be probed
        raise HTTPException(404, "Job not found")
    return j


def validate_image(raw: bytes, name: str, s):
    if len(raw) > s.max_upload_mb * 2**20:
        raise HTTPException(413, f"{name}: larger than {s.max_upload_mb:g} MB")
    Image.MAX_IMAGE_PIXELS = s.max_pixels
    try:
        im = Image.open(io.BytesIO(raw))
        fmt = im.format
        if fmt not in ALLOWED:
            raise HTTPException(415, f"{name}: unsupported format {fmt}; use JPEG, PNG, WebP or BMP")
        if im.width * im.height > s.max_pixels:
            raise HTTPException(413, f"{name}: image too large ({im.width}x{im.height})")
        im = ImageOps.exif_transpose(im)
        im.load()  # detects truncated/corrupt data
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(400, f"{name}: not a valid image")
    w, h = im.size
    inp = im.convert("RGB").resize((256, 256), Image.BICUBIC)  # model input; EXIF/GPS metadata is dropped
    buf = io.BytesIO()
    inp.save(buf, "PNG")
    return buf.getvalue(), w, h


# ------------------------------------------------------------------ projects / jobs
@api.post("/projects", status_code=201, dependencies=[Depends(rate_limit("upload", "rl_upload_per_hour", 3600))])
async def create_project(files: list[UploadFile] = File(...), name: str = Form(""), offline: bool = Form(False), mode: str = Form("auto"), scale: int = Form(1), strength: float = Form(1.0), detail: bool = Form(False), db: Session = Depends(get_db),
                         user: User = Depends(current_user)):
    s = get_settings()
    if not files:
        raise HTTPException(400, "No files")
    if len(files) > s.max_images_per_batch:
        raise HTTPException(413, f"At most {s.max_images_per_batch} images per batch")
    from . import restore_post
    try:
        opt = restore_post.parse_options(mode, scale, strength, detail)
    except ValueError as e:
        raise HTTPException(400, str(e))
    cpu_mode = opt["mode"] in restore_post.CPU_MODES          # 'auto' (default) and 'detail' never need a GPU, Kaggle or the diffusion model
    if cpu_mode and offline:
        raise HTTPException(400, "The automatic CPU enhancement runs on this machine; it never needs an offline GPU job")
    h = executors.readiness()
    if not cpu_mode and not offline and not h.get("ready"):
        raise HTTPException(503, f"DiffWater (GPU) enhancement is unavailable: {h.get('message')}. Use the default automatic CPU enhancement instead.")

    prepared = []
    for f in files:  # validate everything before creating anything
        raw = await f.read(int(s.max_upload_mb * 2**20) + 1)
        fname = re.sub(r"[^\w.\- ]", "_", (f.filename or "image"))[:120]
        prepared.append((fname, *validate_image(raw, fname, s), restore_post.normalize_original(raw)))
    notices = []
    n = len(files)
    since = datetime.now(timezone.utc) - timedelta(days=1)
    active = db.scalar(select(func.count()).select_from(Job).where(Job.user_id == user.id, Job.status.in_(["queued", "running"])))
    if active + n > s.max_queued_jobs_per_user:
        raise HTTPException(429, f"Too many active jobs (limit {s.max_queued_jobs_per_user})")
    today = db.scalar(select(func.count()).select_from(Job).where(Job.user_id == user.id, Job.created_at >= since))
    if today + n > s.max_jobs_per_user_per_day:
        raise HTTPException(429, f"Daily job limit reached ({s.max_jobs_per_user_per_day}/24 h)")
    if not cpu_mode:
        used = db.scalar(select(func.coalesce(func.sum(Job.gpu_seconds), 0.0)).where(Job.user_id == user.id, Job.created_at >= since))
        if used + (active + n) * s.est_gpu_seconds_per_job > s.max_gpu_seconds_per_user_per_day:
            raise HTTPException(429, "Daily GPU-time budget would be exceeded")

    store = get_storage()
    p = Project(user_id=user.id, name=(name.strip()[:200] or prepared[0][0]))
    db.add(p)
    db.flush()
    for fname, png, w, h_, (orig_png, orig_down) in prepared:
        j = Job(project_id=p.id, user_id=user.id, input_name=fname, input_key="", orig_width=w, orig_height=h_, status="offline" if offline else "queued")
        db.add(j)
        db.flush()
        j.input_key = f"jobs/{j.id}/input_256.png"
        store.put(j.input_key, png, "image/png")
        store.put(restore_post.original_key(j.id), orig_png, "image/png")
        store.put(restore_post.options_key(j.id), json.dumps(dict(opt, original_downscaled=orig_down)).encode(), "application/json")
    db.commit()
    db.refresh(p)
    out = project_dict(p)
    out["notices"] = notices
    return out


@api.get("/projects")
def list_projects(db: Session = Depends(get_db), user: User = Depends(current_user)):
    ps = db.scalars(select(Project).where(Project.user_id == user.id).order_by(Project.created_at.desc()).limit(200))
    return [project_dict(p, with_jobs=False) for p in ps]


@api.get("/projects/{pid}")
def get_project(pid: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    p = db.get(Project, pid)
    if not p or p.user_id != user.id:
        raise HTTPException(404, "Project not found")
    return project_dict(p)


@api.delete("/projects/{pid}", status_code=204)
def delete_project(pid: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    p = db.get(Project, pid)
    if not p or p.user_id != user.id:
        raise HTTPException(404, "Project not found")
    if any(j.status in ("queued", "running") for j in [*p.jobs, *p.reconstructions, *p.training_runs, *p.depth_runs]):
        raise HTTPException(409, "Cancel active jobs first")
    st = get_storage()
    for t in p.training_runs:
        for a in (t.artifacts or []):
            st.delete(a["key"])
    for x in p.depth_runs:
        for k in [x.input_key, *[a["key"] for a in (x.artifacts or [])]]:
            if k:
                st.delete(k)
    for r in p.reconstructions:
        for k in [r.input_key, *[a["key"] for a in (r.artifacts or [])]]:
            st.delete(k)
    for j in p.jobs:
        for k in (j.input_key, j.output_key):
            if k:
                st.delete(k)
    db.delete(p)
    db.commit()
    return Response(status_code=204)


@api.get("/jobs/{jid}")
def get_job(jid: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    return job_dict(own_job(db, user, jid))


@api.post("/jobs/{jid}/cancel")
def cancel_job(jid: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    j = own_job(db, user, jid)
    if j.status in ("queued", "running", "offline"):
        j.status = "cancelled"
        j.finished_at = datetime.now(timezone.utc)
        db.commit()
    return job_dict(j)


@api.get("/jobs/{jid}/cloud")
def job_cloud(jid: str, download: bool = False, db: Session = Depends(get_db), user: User = Depends(current_user)):
    j = own_job(db, user, jid)
    from . import restore_post
    try:
        data = get_storage().get(restore_post.cloud_key(j.id))
    except Exception:
        raise HTTPException(404, "Not available")
    headers = {"Cache-Control": "private, max-age=3600", "X-Content-Type-Options": "nosniff"}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="{re.sub(r"[^A-Za-z0-9_.-]", "_", j.input_name.rsplit(".", 1)[0]) or "image"}_pointcloud.ply"'
    return Response(data, media_type="application/octet-stream", headers=headers)


@api.get("/jobs/{jid}/depthgrid")
def job_depthgrid(jid: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    j = own_job(db, user, jid)
    from . import restore_post
    try:
        data = get_storage().get(restore_post.grid_key(j.id))
    except Exception:
        raise HTTPException(404, "Not available")
    return Response(data, media_type="application/octet-stream", headers={"Cache-Control": "private, max-age=3600", "X-Content-Type-Options": "nosniff"})


@api.get("/jobs/{jid}/image/{kind}")
def job_image(jid: str, kind: str, download: bool = False, db: Session = Depends(get_db), user: User = Depends(current_user)):
    j = own_job(db, user, jid)
    from . import restore_post
    key = {"input": j.input_key, "output": j.output_key, "original": restore_post.original_key(j.id), "restored": restore_post.restored_key(j.id), "depth": restore_post.depth_key(j.id)}.get(kind)
    if not key:
        raise HTTPException(404, "Not available")
    stem = re.sub(r"\.[^.]+$", "", j.input_name) or "image"
    fname = f"{stem}_{ {'output': 'diffwater256', 'input': 'input256', 'original': 'original', 'restored': 'restored', 'depth': 'depth'}[kind] }.png"
    headers = {"Cache-Control": "private, max-age=3600", "X-Content-Type-Options": "nosniff"}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="{fname}"'
    try:
        data = get_storage().get(key)
    except Exception:
        raise HTTPException(404, "Not available")
    return Response(data, media_type="image/png", headers=headers)


@api.get("/jobs/{jid}/metadata")
def job_metadata(jid: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    j = own_job(db, user, jid)
    body = json.dumps(job_dict(j), indent=2, default=str)
    return Response(body, media_type="application/json",
                    headers={"Content-Disposition": f'attachment; filename="{j.id}_metadata.json"'})


@api.get("/stats")
def stats(db: Session = Depends(get_db), user: User = Depends(current_user)):
    """Aggregates over this user's real stored jobs only."""
    rows = db.scalars(select(Job).where(Job.user_id == user.id)).all()
    done = [j for j in rows if j.status == "succeeded" and j.meta]
    inf = [j.meta["inference_s"] for j in done if j.meta.get("inference_s") is not None]
    return dict(total_jobs=len(rows), succeeded=len(done), failed=sum(j.status == "failed" for j in rows),
                active=sum(j.status in ("queued", "running") for j in rows),
                mean_inference_s=round(sum(inf) / len(inf), 2) if inf else None,
                gpu_seconds_total=round(sum(j.gpu_seconds for j in rows), 1),
                devices=sorted({j.meta.get("gpu") or j.meta.get("device") for j in done}))


# ------------------------------------------------------------------ offline GPU notebook workflow (no tunnel, no inbound connection)
def _sha(b: bytes):
    import hashlib
    return hashlib.sha256(b).hexdigest()


@api.get("/jobs/{jid}/gpu-package")
def gpu_package(jid: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    """Zip for `python -m worker.offline_job`: the 256x256 model input + a manifest. Only for jobs created with offline=true that are still waiting."""
    import io, zipfile
    j = own_job(db, user, jid)
    if j.status != "offline":
        raise HTTPException(409, "This job is not waiting for an offline GPU run")
    png = get_storage().get(j.input_key)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("input_256.png", png)
        z.writestr("job.json", json.dumps(dict(schema=1, job_id=j.id, input_name=j.input_name, seed=0, input_sha256=_sha(png), model="diffwater-uieb", steps=2000)))
    return Response(buf.getvalue(), media_type="application/zip", headers={"Content-Disposition": f'attachment; filename="aquarecon_job_{j.id[:8]}.zip"'})


@api.post("/jobs/{jid}/gpu-result")
async def gpu_result(jid: str, file: UploadFile = File(...), db: Session = Depends(get_db), user: User = Depends(current_user)):
    """Import the result zip made by `python -m worker.offline_job` (output.png + run.json). Validated against the stored input; labelled as an offline import."""
    import io, zipfile
    from . import restore_post
    j = own_job(db, user, jid)
    if j.status != "offline":
        raise HTTPException(409, "This job is not waiting for an offline GPU result")
    raw = await file.read(30 * 2**20 + 1)
    from . import gpu_results
    try:
        png, meta = gpu_results.validate_result_zip(raw, j.id, get_storage().get(j.input_key))
    except ValueError as e:
        raise HTTPException(400, f"Result rejected: {e}")
    key = f"jobs/{j.id}/enhanced.png"
    get_storage().put(key, png, "image/png")
    meta = {**meta, "source": "offline_gpu_import", "note": "Run by the user in their own GPU notebook and imported; not executed by this server."}
    j.status, j.output_key, j.meta, j.step, j.total_steps = "succeeded", key, meta, 2000, 2000
    j.finished_at = datetime.now(timezone.utc)
    db.commit()
    restore_post.finalize(j.id)
    db.refresh(j)
    return job_dict(j)
