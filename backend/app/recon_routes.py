"""3D reconstruction API: multi-view image / video upload -> COLMAP poses + sparse cloud."""
import io
import json
import re
import tempfile
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile
from PIL import Image
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .config import get_settings
from .db import get_db
from .models import Project, Reconstruction, User
from .security import current_user, rate_limit
from .sfm_exec import get_sfm
from .storage import get_storage

recon = APIRouter(prefix="/api", dependencies=[Depends(rate_limit("api", "rl_api_per_min", 60))])
IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
# tunable-by-user pipeline parameters (whitelisted + range-checked; everything else is ignored)
PARAM_RANGES = dict(fps=(0.2, 10), max_frames=(10, 300), blur_rel=(0, 1), dedupe_diff=(0, 30), max_image_size=(640, 3200),
                    max_num_features=(1000, 16384), sequential_overlap=(2, 30))
PARAM_CHOICES = dict(matcher={"auto", "exhaustive", "sequential"}, camera_model={"SIMPLE_RADIAL", "SIMPLE_PINHOLE", "RADIAL", "OPENCV"})
ARTIFACT_NOTES = {
    "poses.json": "Camera intrinsics + world-to-camera and camera-to-world poses (COLMAP frame, arbitrary scale)",
    "points3D.ply": "Sparse point cloud (colored)", "sparse_model.zip": "COLMAP sparse model (binary + TXT) for Nerfstudio / gsplat",
    "report.json": "Full run report: statistics, readiness checks, timings, parameters", "images_manifest.json": "Original image sizes + sharpness",
    "frames.zip": "Frames kept from the video", "frames_preview.jpg": "Contact sheet of inputs", "sparse_topdown.png": "Top-down view of cameras + points",
}


def reconstruction_origin(r):
    """'research' = the pre-computed IUI3-RedSea benchmark scene seeded by seed_demo (no run params stored); 'user' = a scene the user uploaded and processed here."""
    return "research" if (r.params is None or (r.params or {}).get("origin") == "research") else "user"


def recon_dict(r: Reconstruction, full=False):
    d = dict(id=r.id, project_id=r.project_id, status=r.status, input_kind=r.input_kind, n_inputs=len(r.input_names),
             stage=r.stage, pct=r.pct, message=r.message, error=r.error, created_at=r.created_at, started_at=r.started_at,
             finished_at=r.finished_at, origin=reconstruction_origin(r), readiness=(r.report or {}).get("readiness"), stats=(r.report or {}).get("stats"))
    if full:
        from .train_routes import train_dict
        d["training"] = [train_dict(t) for t in r.project.training_runs if t.reconstruction_id == r.id]
        d.update(input_names=r.input_names, params=r.params, report=r.report,
                 artifacts=[dict(name=a["name"], size=a["size"], note=ARTIFACT_NOTES.get(a["name"], "")) for a in (r.artifacts or [])])
    return d


def own(db, user, rid) -> Reconstruction:
    r = db.get(Reconstruction, rid)
    if not r or r.user_id != user.id:
        raise HTTPException(404, "Reconstruction not found")
    return r


@recon.get("/reconstruction/status")
def recon_status():
    h = get_sfm().health()
    s = get_settings()
    return dict(ready=h.get("ready", False), message=h.get("message"), colmap=h.get("colmap"), gpu=h.get("gpu"),
                executor=get_sfm().kind, limits=dict(max_images=s.max_recon_images, max_upload_mb=s.max_recon_upload_mb,
                                                     max_per_day=s.max_recon_jobs_per_day, min_images=3))


def _clean_params(raw: str):
    try:
        p = json.loads(raw or "{}")
        assert isinstance(p, dict)
    except Exception:
        raise HTTPException(400, "params must be a JSON object")
    out = {}
    for k, (lo, hi) in PARAM_RANGES.items():
        if p.get(k) is not None:
            try:
                v = float(p[k])
            except (TypeError, ValueError):
                raise HTTPException(400, f"{k} must be a number")
            if not lo <= v <= hi:
                raise HTTPException(400, f"{k} must be between {lo} and {hi}")
            out[k] = int(v) if k not in ("fps", "blur_rel", "dedupe_diff") else v
    for k, allowed in PARAM_CHOICES.items():
        if p.get(k) is not None:
            if p[k] not in allowed:
                raise HTTPException(400, f"{k} must be one of {sorted(allowed)}")
            out[k] = p[k]
    return out


@recon.post("/reconstructions", status_code=201, dependencies=[Depends(rate_limit("upload", "rl_upload_per_hour", 3600))])
async def create_reconstruction(files: list[UploadFile] = File(...), name: str = Form(""), params: str = Form("{}"),
                                db: Session = Depends(get_db), user: User = Depends(current_user)):
    s = get_settings()
    h = get_sfm().health()
    if not h.get("ready"):
        raise HTTPException(503, f"Reconstruction unavailable: {h.get('message')}")
    prm = _clean_params(params)
    exts = {Path(f.filename or "").suffix.lower() for f in files}
    is_video = bool(exts & VIDEO_EXT)
    if is_video and (len(files) != 1 or exts - VIDEO_EXT):
        raise HTTPException(400, "Upload exactly one video, or a set of images (not a mix)")
    if not is_video and (exts - IMG_EXT):
        raise HTTPException(415, f"Unsupported file type(s): {sorted(exts - IMG_EXT)}. Use JPEG/PNG/TIFF/BMP images or one MP4/MOV/AVI/MKV/WebM video")
    if not is_video and not 3 <= len(files) <= s.max_recon_images:
        raise HTTPException(400, f"Send 3-{s.max_recon_images} images (20+ recommended)")
    since = datetime.now(timezone.utc) - timedelta(days=1)
    if db.scalar(select(func.count()).select_from(Reconstruction).where(Reconstruction.user_id == user.id, Reconstruction.created_at >= since)) >= s.max_recon_jobs_per_day:
        raise HTTPException(429, f"Daily reconstruction limit reached ({s.max_recon_jobs_per_day}/24 h)")
    if db.scalar(select(func.count()).select_from(Reconstruction).where(Reconstruction.user_id == user.id, Reconstruction.status.in_(["queued", "running"]))) >= 2:
        raise HTTPException(429, "Too many active reconstructions (limit 2)")

    cap, per = int(s.max_recon_upload_mb * 2**20), int(s.max_recon_image_mb * 2**20)
    total, names = 0, []
    with tempfile.SpooledTemporaryFile(max_size=64 * 2**20) as tmp:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:  # originals are stored byte-for-byte (no re-encode, EXIF kept)
            for f in files:
                fname = re.sub(r"[^\w.\- ]", "_", Path(f.filename or "file").name)[:120]
                if fname in names:
                    raise HTTPException(400, f"Duplicate file name: {fname}")
                data = await f.read(cap + 1)
                total += len(data)
                if total > cap:
                    raise HTTPException(413, f"Upload larger than {s.max_recon_upload_mb:g} MB")
                if not is_video:
                    if len(data) > per:
                        raise HTTPException(413, f"{fname}: larger than {s.max_recon_image_mb:g} MB")
                    try:
                        Image.MAX_IMAGE_PIXELS = s.max_pixels
                        im = Image.open(io.BytesIO(data))
                        if im.width * im.height > s.max_pixels:
                            raise HTTPException(413, f"{fname}: image too large")
                        im.verify()
                    except HTTPException:
                        raise
                    except Exception:
                        raise HTTPException(400, f"{fname}: not a valid image")
                z.writestr(zipfile.ZipInfo(fname), data)
                names.append(fname)
        tmp.seek(0)
        blob = tmp.read()
    p = Project(user_id=user.id, name=(name.strip()[:200] or (names[0] if is_video else f"{len(names)} images")), kind="reconstruct")
    db.add(p)
    db.flush()
    r = Reconstruction(project_id=p.id, user_id=user.id, input_kind="video" if is_video else "image", input_names=names,
                       input_key="", params=prm)
    db.add(r)
    db.flush()
    r.input_key = f"recon/{r.id}/input.zip"
    get_storage().put(r.input_key, blob, "application/zip")
    db.commit()
    return recon_dict(r)


@recon.get("/reconstructions/{rid}")
def get_reconstruction(rid: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    return recon_dict(own(db, user, rid), full=True)


@recon.post("/reconstructions/{rid}/cancel")
def cancel_reconstruction(rid: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    r = own(db, user, rid)
    if r.status in ("queued", "running"):
        r.status, r.finished_at = "cancelled", datetime.now(timezone.utc)
        db.commit()
    return recon_dict(r)


@recon.get("/reconstructions/{rid}/artifact/{name}")
def recon_artifact(rid: str, name: str, download: bool = False, db: Session = Depends(get_db), user: User = Depends(current_user)):
    r = own(db, user, rid)
    a = next((a for a in (r.artifacts or []) if a["name"] == name), None)
    if not a:
        raise HTTPException(404, "Not available")
    ext = name.rsplit(".", 1)[-1]
    headers = {"Cache-Control": "private, max-age=3600", "X-Content-Type-Options": "nosniff"}
    if download or ext not in ("png", "jpg", "json"):
        headers["Content-Disposition"] = f'attachment; filename="{r.id[:8]}_{name}"'
    mt = {"png": "image/png", "jpg": "image/jpeg", "json": "application/json", "zip": "application/zip"}.get(ext, "application/octet-stream")
    return Response(get_storage().get(a["key"]), media_type=mt, headers=headers)
