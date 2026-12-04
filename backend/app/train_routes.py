"""Training API: launch Nerfstudio runs (E1-E4) on a finished COLMAP reconstruction; progress, history, artifacts."""
import hashlib, io, json, math, re, tempfile, zipfile
from datetime import datetime, timedelta, timezone
from pathlib import PurePosixPath

from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .config import get_settings
from .db import get_db
from . import plyinfo
from .models import Reconstruction, TrainingRun, User
from .recon_routes import own as own_recon
from .security import current_user, rate_limit
from .storage import get_storage
from .train_exec import get_train

train = APIRouter(prefix="/api", dependencies=[Depends(rate_limit("api", "rl_api_per_min", 60))])
EXPERIMENTS = {
    "E1": ("original", "nerfacto", "Original images + NeRF (Nerfacto)"), "E2": ("enhanced", "nerfacto", "Enhanced images + NeRF (Nerfacto)"),
    "E3": ("original", "splatfacto", "Original images + Gaussian Splatting (Splatfacto)"),
    "E4": ("enhanced", "splatfacto", "Enhanced images + Gaussian Splatting (Splatfacto)"),
}
PRESETS = {"smoke": "Validation run: 2,000 iterations at half resolution. NOT a research result.",
           "full": "Nerfstudio default budget: 30,000 iterations at full resolution."}
NOTES = {"train.log": "Full training log", "config.yml": "Nerfstudio config (load with ns-eval / ns-render)", "metrics.json": "Held-out-view metrics (PSNR/SSIM/LPIPS)",
         "renders.zip": "Rendered held-out views", "rendered_depth.zip": "Rendered depth of held-out views (scene units, NOT metres)", "run.json": "Run report: settings, environment, timings", "dataset_manifest.json": "Dataset, split, intrinsics + file hashes",
         "enhanced_aligned.zip": "Geometry-preserving enhanced images (same size as originals)"}


def train_dict(t: TrainingRun, full=False):
    d = dict(id=t.id, project_id=t.project_id, reconstruction_id=t.reconstruction_id, experiment=t.experiment, label=EXPERIMENTS[t.experiment][2],
             preset=t.preset, status=t.status, stage=t.stage, pct=t.pct, step=t.step, total_steps=t.total_steps, message=t.message, error=t.error,
             created_at=t.created_at, started_at=t.started_at, finished_at=t.finished_at,
             metrics=(t.report or {}).get("metrics"), is_smoke=t.preset == "smoke", source=t.source or "live", imported=(t.source == "imported"))
    if full:
        d.update(report=t.report, log_tail=t.log_tail, import_meta=t.import_meta, artifacts=[dict(name=a["name"], size=a["size"], note=NOTES.get(a["name"], ("Checkpoint" if a["name"].endswith(".ckpt") else "Export" if a["name"].endswith(".ply") or a["name"].startswith("export_") else "")), viewer=(a.get("info") or {}).get("kind")) for a in (t.artifacts or [])])
    return d


def own_train(db, user, tid) -> TrainingRun:
    t = db.get(TrainingRun, tid)
    if not t or t.user_id != user.id:
        raise HTTPException(404, "Training run not found")
    return t


@train.get("/training/status")
def training_status():
    h = get_train().health()
    s = get_settings()
    return dict(ready=h.get("ready", False), message=h.get("message"), gpu=h.get("gpu"), vram_total_mb=h.get("vram_total_mb"), nerfstudio=h.get("nerfstudio"),
                executor=get_train().kind, max_per_day=s.max_training_runs_per_day,
                experiments=[dict(id=k, images=v[0], method=v[1], label=v[2]) for k, v in EXPERIMENTS.items()],
                presets=[dict(id=k, note=v) for k, v in PRESETS.items()])


class NewRun(BaseModel):
    experiment: str
    preset: str = "smoke"


@train.post("/reconstructions/{rid}/training", status_code=201)
def start_training(rid: str, body: NewRun, db: Session = Depends(get_db), user: User = Depends(current_user)):
    s = get_settings()
    r: Reconstruction = own_recon(db, user, rid)
    if body.experiment not in EXPERIMENTS or body.preset not in PRESETS:
        raise HTTPException(400, "Unknown experiment or preset")
    lvl = (r.report or {}).get("readiness", {}).get("level")
    if r.status != "succeeded" or lvl not in ("ready", "marginal"):
        raise HTTPException(409, f"Reconstruction is not ready for training (readiness: {lvl or r.status})")
    h = get_train().health()
    if not h.get("ready"):
        raise HTTPException(503, f"Training unavailable: {h.get('message')}")
    since = datetime.now(timezone.utc) - timedelta(days=1)
    if db.scalar(select(func.count()).select_from(TrainingRun).where(TrainingRun.user_id == user.id, TrainingRun.created_at >= since, TrainingRun.source != "imported")) >= s.max_training_runs_per_day:
        raise HTTPException(429, f"Daily training limit reached ({s.max_training_runs_per_day}/24 h)")
    if db.scalar(select(func.count()).select_from(TrainingRun).where(TrainingRun.user_id == user.id, TrainingRun.status.in_(["queued", "running"]))) >= 1:
        raise HTTPException(429, "A training run is already active; wait or cancel it")
    t = TrainingRun(project_id=r.project_id, reconstruction_id=r.id, user_id=user.id, experiment=body.experiment, preset=body.preset)
    db.add(t)
    db.commit()
    return train_dict(t)


@train.get("/training/{tid}")
def get_training(tid: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    return train_dict(own_train(db, user, tid), full=True)


@train.post("/training/{tid}/cancel")
def cancel_training(tid: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    t = own_train(db, user, tid)
    if t.status in ("queued", "running"):
        t.status, t.finished_at = "cancelled", datetime.now(timezone.utc)
        db.commit()
    return train_dict(t)


@train.get("/training/{tid}/artifact/{name}")
def training_artifact(tid: str, name: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    t = own_train(db, user, tid)
    a = next((a for a in (t.artifacts or []) if a["name"] == name), None)
    if not a:
        raise HTTPException(404, "Not available")
    mt = "application/json" if name.endswith(".json") else "text/plain" if name.endswith((".log", ".yml")) else "application/octet-stream"
    return Response(get_storage().get(a["key"]), media_type=mt, headers={"Content-Disposition": f'attachment; filename="{t.experiment}_{t.id[:6]}_{name}"',
                                                                        "X-Content-Type-Options": "nosniff"})


# ---------------------------------------------------------------- imported (real, previously trained) results
ALLOWED_FIXED = {"run.json", "metrics.json", "train.log", "config.yml", "renders.zip", "dataset_manifest.json", "enhanced_aligned.zip",
                 "import_manifest.json", "trusted_checkpoints.json", "rendered_depth.zip"}
CKPT_RE = re.compile(r"^step-\d+\.ckpt$")


def _num(v):
    return v is None or (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v))


def check_metrics(m):
    """Strict structural validation of a Nerfstudio-eval metrics.json produced by worker/ns_eval_script.py. Never invents values."""
    try:
        mean, n = m["mean"], int(m["n_eval_views"])
        for tag in ("own_gt", "original_gt"):
            for k in ("psnr", "ssim", "lpips"):
                if not _num(mean[tag][k]):
                    raise ValueError(f"mean.{tag}.{k} is not a finite number")
        if n < 1 or len(m.get("eval_names") or []) != n:
            raise ValueError("n_eval_views does not match eval_names")
    except (KeyError, TypeError, ValueError) as e:
        raise HTTPException(400, f"metrics.json is not a valid evaluation file: {e}")
    return m


@train.post("/reconstructions/{rid}/training/import", status_code=201)
def import_results(rid: str, bundle: UploadFile = File(...), experiment: str | None = Form(None), preset: str | None = Form(None),
                   db: Session = Depends(get_db), user: User = Depends(current_user)):
    """Attach REAL results from a GPU session (e.g. Kaggle) to a reconstruction: a zip of one experiment folder (see worker/recover.py).
    Stored as source='imported'; metrics shown come only from the uploaded metrics.json. Nothing is trained or recomputed here."""
    s = get_settings()
    r: Reconstruction = own_recon(db, user, rid)
    if r.status != "succeeded":
        raise HTTPException(409, "Reconstruction must be finished before importing results")
    cap = int(s.max_import_mb * 2**20)
    with tempfile.SpooledTemporaryFile(max_size=64 * 2**20) as tmp:
        n = 0
        while chunk := bundle.file.read(1 << 20):
            n += len(chunk)
            if n > cap:
                raise HTTPException(413, f"Bundle larger than {s.max_import_mb:g} MB")
            tmp.write(chunk)
        tmp.seek(0)
        try:
            z = zipfile.ZipFile(tmp)
        except zipfile.BadZipFile:
            raise HTTPException(400, "Not a zip file")
        infos = [i for i in z.infolist() if not i.is_dir() and "__MACOSX" not in i.filename]
        if sum(i.file_size for i in infos) > 2 * cap:
            raise HTTPException(413, "Bundle is too large when unpacked")
        tops = {PurePosixPath(i.filename).parts[0] for i in infos if len(PurePosixPath(i.filename).parts) > 1}
        root = next(iter(tops)) + "/" if len(tops) == 1 and all(len(PurePosixPath(i.filename).parts) > 1 for i in infos) else ""
        files, loose = {}, {}
        for i in infos:
            rel = PurePosixPath(i.filename[len(root):])
            if ".." in rel.parts or rel.is_absolute():
                raise HTTPException(400, "Unsafe path in bundle")
            nm = rel.name
            if len(rel.parts) == 2 and rel.parts[0] == "renders" and nm.lower().endswith(".png"):
                loose[nm] = i
            elif len(rel.parts) == 1 and (nm in ALLOWED_FIXED or CKPT_RE.match(nm) or nm.lower().endswith(".ply")):
                files[nm] = i
        if "metrics.json" not in files:
            raise HTTPException(400, "Bundle has no metrics.json: only real evaluated runs can be imported")
        metrics = check_metrics(json.loads(z.read(files["metrics.json"])))
        run = json.loads(z.read(files["run.json"])) if "run.json" in files else {}
        exp = run.get("experiment") or experiment
        if experiment and run.get("experiment") and experiment != run["experiment"]:
            raise HTTPException(400, f"Bundle is {run['experiment']} but {experiment} was selected")
        if exp not in EXPERIMENTS:
            raise HTTPException(400, "Experiment (E1-E4) could not be determined: pass it explicitly")
        pre = run.get("settings", {}).get("preset") or preset or ("smoke" if run.get("is_smoke") else None)
        if pre not in PRESETS:
            raise HTTPException(400, "Preset (smoke|full) could not be determined: pass it explicitly")
        if r.input_kind == "image" and r.input_names:
            miss = [x for x in metrics["eval_names"] if x not in set(r.input_names)]
            if miss:
                raise HTTPException(409, f"Held-out images {miss[:3]} are not part of this reconstruction: wrong scene?")
        if "renders.zip" not in files and loose:  # loose renders -> renders.zip
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as rz:
                for nm, i in sorted(loose.items()):
                    rz.writestr(f"renders/{nm}", z.read(i))
            extra = {"renders.zip": buf.getvalue()}
        else:
            extra = {}
        # integrity: verify checksums if the recovery tool included them
        verified, mismatched = [], []
        if "import_manifest.json" in files:
            for nm, want in (json.loads(z.read(files["import_manifest.json"])).get("sha256") or {}).items():
                if nm in files:
                    h = hashlib.sha256()
                    with z.open(files[nm]) as f:
                        for b in iter(lambda: f.read(1 << 22), b""):
                            h.update(b)
                    (verified if h.hexdigest() == want else mismatched).append(nm)
        if mismatched:
            raise HTTPException(400, f"Checksum mismatch (corrupt or modified): {mismatched[:3]}")
        t = TrainingRun(project_id=r.project_id, reconstruction_id=r.id, user_id=user.id, experiment=exp, preset=pre, status="succeeded", stage="done",
                        pct=100.0, source="imported", message="Imported results", started_at=datetime.now(timezone.utc), finished_at=datetime.now(timezone.utc))
        db.add(t)
        db.flush()
        st, arts = get_storage(), []
        def put(name, data):
            info = plyinfo.parse_header(data[:70000]) if name.lower().endswith(".ply") else None
            if name.lower().endswith(".ply") and not info:
                raise HTTPException(400, f"{name} is not a valid PLY with vertex positions")
            key = f"train/{t.id}/{name}"
            st.put(key, data, "application/octet-stream")
            arts.append(dict(name=name, key=key, size=len(data), **({"info": {k: info[k] for k in ("kind", "vertex_count", "format")}} if info else {})))
        try:
            for nm, i in sorted(files.items()):
                put(nm if (not nm.lower().endswith(".ply") or nm.startswith("export_")) else f"export_{nm}", z.read(i))
            for nm, data in extra.items():
                put(nm, data)
        except HTTPException:
            db.rollback()
            raise
        step = metrics.get("checkpoint_step") or run.get("steps_trained")
        report = dict(run, experiment=exp, metrics=metrics["mean"], n_eval_views=metrics["n_eval_views"], steps_trained=step,
                      lpips_error=metrics.get("lpips_error"), is_smoke=pre == "smoke", imported=True)
        t.report, t.artifacts, t.step, t.total_steps = report, arts, int(step or 0), int(step or 0) or None
        t.import_meta = dict(bundle_name=bundle.filename, imported_at=datetime.now(timezone.utc).isoformat(), checksums_verified=verified,
                             has_run_json="run.json" in files, files=[a["name"] for a in arts],
                             note="Real results produced elsewhere (GPU session) and uploaded; not trained by this website.")
        db.commit()
    return train_dict(t, full=True)


# ---------------------------------------------------------------- results page
def _view_artifact(t):
    best = None
    for a in t.artifacts or []:
        k = (a.get("info") or {}).get("kind")
        if k and (best is None or (k == "gaussian_splat") > (best[1] == "gaussian_splat")):
            best = (a["name"], k)
    return best


@train.get("/reconstructions/{rid}/results")
def recon_results(rid: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    """Everything the results page shows, from stored run artifacts only. Experiments with no run are reported as 'pending'."""
    r = own_recon(db, user, rid)
    runs = [t for t in r.project.training_runs if t.reconstruction_id == r.id]
    out = []
    for t in sorted(runs, key=lambda x: x.created_at):
        d = train_dict(t)
        d["artifacts"] = [dict(name=a["name"], size=a["size"], viewer=(a.get("info") or {}).get("kind"), note=NOTES.get(a["name"], "")) for a in (t.artifacts or [])]
        v = _view_artifact(t)
        d["viewer"] = dict(artifact=v[0], kind=v[1]) if v else None
        d["has_renders"] = any(a["name"] == "renders.zip" for a in (t.artifacts or []))
        d["per_image"] = None
        a = next((a for a in (t.artifacts or []) if a["name"] == "metrics.json"), None)
        if a and t.status == "succeeded":
            try:
                m = json.loads(get_storage().get(a["key"]))
                d["per_image"] = m.get("per_image")
                d["lpips_net"] = m.get("lpips_net")
            except Exception:
                pass
        d["steps_trained"] = (t.report or {}).get("steps_trained")
        out.append(d)
    have = {d["experiment"] for d in out if d["status"] == "succeeded"}
    return dict(reconstruction_id=r.id, runs=out, sparse_cloud=any(a["name"] == "points3D.ply" for a in (r.artifacts or [])), pending=[dict(id=k, label=v[2]) for k, v in EXPERIMENTS.items() if k not in have],
                notes=dict(original_gt="Held-out photos: the same reference for raw and enhanced runs, but enhanced images differ from them by a large global colour shift (~12.7 dB PSNR), so this mixes 3D quality with that shift. original_cc (when stored) removes global colour per image; exploratory.",
                           own_gt="Held-out images of the dataset the model was trained on (enhanced images for E2/E4); not comparable across raw/enhanced.",
                           smoke="Smoke runs (2,000 iterations, half resolution) validate the pipeline and are not research results."))


def _zip_member(blob: bytes, name: str, folder=None):
    base = PurePosixPath(name).name
    if base != name or not base:
        raise HTTPException(400, "Bad file name")
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for cand in ([f"{folder}/{base}"] if folder else []) + [base]:
            if cand in z.namelist():
                return z.read(cand)
        for n in z.namelist():  # input zips may nest folders
            if PurePosixPath(n).name == base:
                return z.read(n)
    raise HTTPException(404, "Not available")


def _img_response(data: bytes, name: str):
    mt = "image/png" if name.lower().endswith(".png") else "image/jpeg" if name.lower().endswith((".jpg", ".jpeg")) else "application/octet-stream"
    return Response(data, media_type=mt, headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "private, max-age=300"})


@train.get("/training/{tid}/render/{name}")
def training_render(tid: str, name: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    t = own_train(db, user, tid)
    a = next((a for a in (t.artifacts or []) if a["name"] == "renders.zip"), None)
    if not a:
        raise HTTPException(404, "Not available")
    return _img_response(_zip_member(get_storage().get(a["key"]), name, "renders"), name)


@train.get("/training/{tid}/original/{name}")
def training_original(tid: str, name: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    """The original held-out photo, from the reconstruction's own uploaded images."""
    t = own_train(db, user, tid)
    r = db.get(Reconstruction, t.reconstruction_id)
    keys = {a["name"]: a["key"] for a in (r.artifacts or [])}
    key = keys.get("frames.zip") if r.input_kind == "video" else r.input_key
    if not key:
        raise HTTPException(404, "Not available")
    return _img_response(_zip_member(get_storage().get(key), name), name)
