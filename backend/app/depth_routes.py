"""Depth API: relative monocular depth (Depth Anything V2 Small) for uploaded original [+ enhanced] images, optional ground-truth depth."""
import io, re, zipfile
from datetime import datetime, timedelta, timezone
from pathlib import PurePosixPath

from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile
from PIL import Image, ImageOps
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .config import get_settings
from .db import get_db
from .models import DepthRun, Job, Project, User
from .routes import validate_image
from .security import current_user, rate_limit
from .storage import get_storage

depth = APIRouter(prefix="/api", dependencies=[Depends(rate_limit("api", "rl_api_per_min", 60))])
MAX_SIDE = 2048
GT_EXT = (".png", ".tif", ".tiff", ".npy")
RELATIVE_NOTE = ("Relative inverse depth (disparity-like: warmer = nearer). Per-image scale and shift are unknown, so values are NOT metres. "
                 "Accuracy metrics appear only when real ground-truth depth is supplied.")
NOTES = {"report.json": "Run report: model, device, per-image stats, any GT metrics", "depth_all.zip": "All depth artifacts of this run"}


def depth_dict(x: DepthRun, full=False):
    d = dict(id=x.id, project_id=x.project_id, status=x.status, stage=x.stage, pct=x.pct, message=x.message, error=x.error, names=x.names,
             has_enhanced=x.has_enhanced, has_gt=x.has_gt, created_at=x.created_at, started_at=x.started_at, finished_at=x.finished_at,
             kind="relative_inverse_depth", note=RELATIVE_NOTE)
    if full:
        d.update(report=x.report, artifacts=[dict(name=a["name"], size=a["size"], note=NOTES.get(a["name"], (
            "Float32 array of relative inverse depth" if a["name"].endswith(".npy") else "16-bit PNG, display-normalised relative depth" if a["name"].endswith("16bit.png")
            else "Colour-mapped relative depth (turbo)" if a["name"].endswith("color.png") else ""))) for a in (x.artifacts or [])])
    return d


def own_depth(db, user, did) -> DepthRun:
    x = db.get(DepthRun, did)
    if not x or x.user_id != user.id:
        raise HTTPException(404, "Depth run not found")
    return x


def _status():
    from . import depth_runner
    return depth_runner.health()


@depth.get("/depth/status")
def depth_status():
    s = get_settings()
    h = _status()
    return dict(ready=h["ready"], message=h["message"], device=h.get("device"), model="Depth Anything V2 Small (relative depth)", kind="relative_inverse_depth",
                note=RELATIVE_NOTE, max_images=s.max_depth_images, max_per_day=s.max_depth_runs_per_day,
                gt_formats="16-bit PNG/TIFF (value x scale = metres) or .npy float array in metres, same file stem as the original")


def _stem(name):
    return re.sub(r"[^\w\-]", "_", PurePosixPath(name or "image").stem)[:80] or "image"


def _full_png(raw: bytes):
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")  # EXIF/GPS dropped
    if max(im.size) > MAX_SIDE:
        im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    b = io.BytesIO(); im.save(b, "PNG")
    return b.getvalue(), im.size


@depth.post("/depth", status_code=201, dependencies=[Depends(rate_limit("upload", "rl_upload_per_hour", 3600))])
async def start_depth(originals: list[UploadFile] = File(default=[]), from_jobs: list[str] = Form(default=[]), enhanced: list[UploadFile] = File(default=[]), gt: list[UploadFile] = File(default=[]),
                      gt_scale: float = Form(0.001), name: str = Form(""), db: Session = Depends(get_db), user: User = Depends(current_user)):
    s = get_settings()
    h = _status()
    if not h["ready"]:
        raise HTTPException(503, f"Depth estimation unavailable: {h['message']}")
    if not (originals or from_jobs) or len(originals) + len(from_jobs) > s.max_depth_images:
        raise HTTPException(400, f"Send 1-{s.max_depth_images} original images or finished enhancement jobs")
    if not (0 < gt_scale <= 1000):
        raise HTTPException(400, "gt_scale must be in (0, 1000]")
    since = datetime.now(timezone.utc) - timedelta(days=1)
    if db.scalar(select(func.count()).select_from(DepthRun).where(DepthRun.user_id == user.id, DepthRun.status.in_(["queued", "running"]))) >= 1:
        raise HTTPException(429, "A depth run is already active; wait or cancel it")
    if db.scalar(select(func.count()).select_from(DepthRun).where(DepthRun.user_id == user.id, DepthRun.created_at >= since)) >= s.max_depth_runs_per_day:
        raise HTTPException(429, f"Daily depth limit reached ({s.max_depth_runs_per_day}/24 h)")
    lim = int(s.max_upload_mb * 2**20) + 1

    async def read_images(files, label):
        out = {}
        for f in files:
            raw = await f.read(lim)
            fname = f.filename or "image"
            validate_image(raw, fname, s)  # size, format whitelist, pixel cap, decodes fully
            st = _stem(fname)
            if st in out:
                raise HTTPException(400, f"{label}: duplicate file name {st}")
            out[st] = _full_png(raw)[0]
        return out
    orig, enh = await read_images(originals, "original"), await read_images(enhanced, "enhanced")
    for jid in from_jobs:   # chain: finished enhancement jobs supply BOTH the 256x256 model input and the enhanced output (no manual re-upload)
        j = db.get(Job, jid)
        if not j or j.user_id != user.id or j.status != "succeeded" or not j.output_key:
            raise HTTPException(400, f"Enhancement job {jid[:8]} is not a finished job of yours")
        st = _stem(j.input_name)
        if st in orig:
            raise HTTPException(400, f"duplicate image name {st}")
        from . import restore_post
        stg = get_storage(); rs = (j.meta or {}).get("restoration") or {}
        if rs.get("mode") not in (None, "standard") and not (j.meta or {}).get("restoration_error"):
            o_png, e_png = stg.get(restore_post.original_key(j.id)), stg.get(restore_post.restored_key(j.id))     # full-resolution original vs restored product
            oi, ei = Image.open(io.BytesIO(o_png)).convert("RGB"), Image.open(io.BytesIO(e_png)).convert("RGB")
            if ei.size != oi.size:      # compare at the original size
                b = io.BytesIO(); ei.resize(oi.size, Image.LANCZOS).save(b, "PNG"); e_png = b.getvalue()
            orig[st], enh[st] = o_png, e_png
        else:
            orig[st], enh[st] = stg.get(j.input_key), stg.get(j.output_key)
    if enh and set(enh) != set(orig):
        raise HTTPException(400, f"Enhanced files must match the originals by file name (missing {sorted(set(orig) - set(enh))[:3]}, extra {sorted(set(enh) - set(orig))[:3]})")
    gts = {}
    for f in gt:
        raw = await f.read(50 * 2**20 + 1)
        st = _stem(f.filename)
        if not (f.filename or "").lower().endswith(GT_EXT) or len(raw) > 50 * 2**20:
            raise HTTPException(400, f"{f.filename}: ground-truth depth must be .png/.tif/.npy up to 50 MB")
        if st not in orig:
            raise HTTPException(400, f"Ground-truth file {f.filename} does not match any original image name")
        gts[st] = (f.filename.lower().rsplit(".", 1)[1], raw)
    p = Project(user_id=user.id, name=(name.strip()[:200] or f"Depth: {next(iter(orig))}" + (f" +{len(orig) - 1}" if len(orig) > 1 else "")), kind="depth")
    db.add(p); db.flush()
    x = DepthRun(project_id=p.id, user_id=user.id, names=sorted(orig), has_enhanced=bool(enh), has_gt=bool(gts), params=dict(gt_scale=gt_scale))
    db.add(x); db.flush()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for st, b in orig.items(): z.writestr(f"originals/{st}.png", b)
        for st, b in enh.items(): z.writestr(f"enhanced/{st}.png", b)
        for st, (ext, b) in gts.items(): z.writestr(f"gt/{st}.{ext}", b)
    x.input_key = f"depth/{x.id}/input.zip"
    get_storage().put(x.input_key, buf.getvalue(), "application/zip")
    db.commit()
    return depth_dict(x)


@depth.get("/depth/{did}")
def get_depth(did: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    return depth_dict(own_depth(db, user, did), full=True)


@depth.post("/depth/{did}/cancel")
def cancel_depth(did: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    x = own_depth(db, user, did)
    if x.status in ("queued", "running"):
        x.status, x.finished_at = "cancelled", datetime.now(timezone.utc)
        db.commit()
    return depth_dict(x)


@depth.get("/depth/{did}/artifact/{name}")
def depth_artifact(did: str, name: str, download: bool = False, db: Session = Depends(get_db), user: User = Depends(current_user)):
    x = own_depth(db, user, did)
    a = next((a for a in (x.artifacts or []) if a["name"] == name), None)
    if not a:
        raise HTTPException(404, "Not available")
    mt = "image/png" if name.endswith(".png") else "application/json" if name.endswith(".json") else "application/zip" if name.endswith(".zip") else "application/octet-stream"
    h = {"X-Content-Type-Options": "nosniff"}
    if download:
        h["Content-Disposition"] = f'attachment; filename="{name}"'
    return Response(get_storage().get(a["key"]), media_type=mt, headers=h)


@depth.get("/depth/{did}/input/{tag}/{stem}")
def depth_input(did: str, tag: str, stem: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    """The (metadata-stripped) uploaded original/enhanced image, for side-by-side display."""
    x = own_depth(db, user, did)
    if tag not in ("original", "enhanced") or stem != _stem(stem):
        raise HTTPException(400, "Bad request")
    try:
        with zipfile.ZipFile(io.BytesIO(get_storage().get(x.input_key))) as z:
            data = z.read(f"{'originals' if tag == 'original' else 'enhanced'}/{stem}.png")
    except KeyError:
        raise HTTPException(404, "Not available")
    return Response(data, media_type="image/png", headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "private, max-age=300"})
