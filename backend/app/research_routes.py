"""research API: enhancement evaluation, enhanced-ZIP validation, raw-vs-enhanced COLMAP comparison, CSV/JSON research report."""
import io, json, tempfile, zipfile
from pathlib import Path, PurePosixPath

import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile
from PIL import Image
from sqlalchemy import select
from sqlalchemy.orm import Session

from . import research
from .config import get_settings
from .db import get_db
from .models import DepthRun, EvalRun, Reconstruction, User
from .routes import validate_image
from .security import current_user, rate_limit
from .storage import get_storage
from .train_routes import EXPERIMENTS, train_dict

res = APIRouter(prefix="/api/research", dependencies=[Depends(rate_limit("api", "rl_api_per_min", 60))])
MAX_EVAL_IMAGES = 40
IMG = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def _recon(db, user, rid):
    r = db.get(Reconstruction, rid)
    if not r or r.user_id != user.id:
        raise HTTPException(404, "Reconstruction not found")
    return r


def _sfm_side(r):
    return dict(id=r.id, names=r.input_names or [], params=r.params, stats=(r.report or {}).get("stats") if r.status == "succeeded" else None)


def _zip_images(blob: bytes):
    out = {}
    try:
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            infos = [i for i in z.infolist() if not i.is_dir() and PurePosixPath(i.filename).suffix.lower() in IMG]
            if sum(i.file_size for i in infos) > 600 * 2**20:
                raise HTTPException(413, "ZIP contents too large")
            for i in infos:
                out[PurePosixPath(i.filename).name] = z.read(i)
    except zipfile.BadZipFile:
        raise HTTPException(400, "Not a valid ZIP file")
    return out


@res.post("/reconstructions/{rid}/validate-enhanced")
async def validate_enhanced(rid: str, enhanced_zip: UploadFile = File(...), db: Session = Depends(get_db), user: User = Depends(current_user)):
    """Checks an enhanced-image ZIP (e.g. Kaggle's enhanced_aligned.zip) against the reconstruction's original images: names, resolution, readability, pixel change."""
    r = _recon(db, user, rid)
    orig = _zip_images(get_storage().get(r.input_key))
    enh = _zip_images(await enhanced_zip.read())
    em = {PurePosixPath(n).stem: (n, b) for n, b in enh.items()}
    rows, ok = [], True
    for n, b in sorted(orig.items()):
        stem = PurePosixPath(n).stem
        row = dict(name=n, present=stem in em, readable=False, size_match=False, mean_abs_diff=None)
        if stem in em:
            try:
                with Image.open(io.BytesIO(b)) as a, Image.open(io.BytesIO(em[stem][1])) as c:
                    a, c = a.convert("RGB"), c.convert("RGB")
                    row["readable"] = True
                    row["size_match"] = a.size == c.size
                    if row["size_match"]:
                        row["mean_abs_diff"] = float(np.mean(np.abs(np.asarray(a, np.float32) - np.asarray(c, np.float32))) / 255.0)
            except Exception:
                pass
        row["changed"] = bool(row["mean_abs_diff"]) if row["mean_abs_diff"] is not None else False
        row["ok"] = row["present"] and row["readable"] and row["size_match"] and row["changed"]
        ok &= row["ok"]
        rows.append(row)
    extra = sorted(set(em) - {PurePosixPath(n).stem for n in orig})
    ok &= not extra
    return dict(reconstruction_id=rid, valid=bool(ok), n_original=len(orig), n_enhanced=len(enh), n_ok=sum(x["ok"] for x in rows), unexpected_files=extra, per_image=rows,
                next_step="Upload this enhanced ZIP as a new reconstruction with identical COLMAP settings, then compare it with the raw one." if ok else "Fix the listed problems first.")


@res.post("/reconstructions/{rid}/consistency")
def consistency(rid: str, enhanced_zip: UploadFile | None = File(None), db: Session = Depends(get_db), user: User = Depends(current_user)):
    """Multi-view colour consistency of the reconstruction's raw images (and of an uploaded same-named enhanced ZIP) at COLMAP-triangulated points."""
    from worker import consistency as CO
    r = _recon(db, user, rid)
    art = next((a for a in (r.artifacts or []) if a["name"] == "sparse_model.zip"), None)
    if r.status != "succeeded" or not art:
        raise HTTPException(409, "This reconstruction has no stored COLMAP sparse model")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td); (td / "model").mkdir(); (td / "raw").mkdir(); (td / "enh").mkdir()
        with zipfile.ZipFile(io.BytesIO(get_storage().get(art["key"]))) as z:
            for n in ("cameras.txt", "images.txt"):
                m = next((i for i in z.namelist() if i.endswith("sparse_txt/" + n)), None)
                if not m:
                    raise HTTPException(409, f"Stored model has no {n}")
                (td / "model" / n).write_bytes(z.read(m))
        for n, b in _zip_images(get_storage().get(r.input_key)).items():
            (td / "raw" / n).write_bytes(b)
        if enhanced_zip is not None:
            for n, b in _zip_images(enhanced_zip.file.read()).items():
                (td / "enh" / n).write_bytes(b)
        try:
            rep = CO.evaluate(td / "model", td / "raw", td / "enh" if enhanced_zip is not None else None)
            if enhanced_zip is not None:   # control: one global colour recipe applied to every raw view (no per-view variation)
                rep["global_affine_control"] = CO.global_affine_control(td / "model", td / "raw", td / "enh", td / "ctl")
            return rep
        except ValueError as e:
            raise HTTPException(400, str(e))


@res.get("/sfm-compare")
def sfm_compare(raw: str, enhanced: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    return research.sfm_compare(_sfm_side(_recon(db, user, raw)), _sfm_side(_recon(db, user, enhanced)))


@res.post("/enhancement-eval", status_code=201)
def enhancement_eval(raw: list[UploadFile] = File(...), enhanced: list[UploadFile] = File(...), reference: list[UploadFile] = File(default=[]),
                     name: str = Form("Enhancement evaluation"), manifest: str | None = Form(None), db: Session = Depends(get_db), user: User = Depends(current_user)):
    """UIQM/UCIQE for raw and enhanced; PSNR/SSIM only if `reference` images AND a provenance manifest (name, licence, source_url, reference_kind, split) are given."""
    from worker import enhance_eval as EE
    s = get_settings()
    if max(len(raw), len(enhanced)) > MAX_EVAL_IMAGES:
        raise HTTPException(413, f"At most {MAX_EVAL_IMAGES} images per evaluation")
    man = None
    if reference:
        try:
            man = EE.validate_manifest(json.loads(manifest or "null"))
        except (ValueError, TypeError) as e:
            raise HTTPException(400, f"Full-reference metrics need a dataset provenance manifest: {e}")
    with tempfile.TemporaryDirectory() as td:
        dirs = {}
        for tag, files in (("raw", raw), ("enhanced", enhanced), ("reference", reference)):
            d = Path(td) / tag; d.mkdir(); dirs[tag] = d if files else None
            for f in files:
                data = f.file.read()
                validate_image(data, f.filename, s)
                (d / PurePosixPath(f.filename).name).write_bytes(data)
        try:
            rep = EE.evaluate(dirs["raw"], dirs["enhanced"], dirs["reference"], man)
        except ValueError as e:
            raise HTTPException(400, str(e))
    x = EvalRun(user_id=user.id, name=name[:200], report=rep)
    db.add(x); db.commit()
    return dict(id=x.id, name=x.name, **rep)


@res.get("/enhancement-evals")
def list_evals(db: Session = Depends(get_db), user: User = Depends(current_user)):
    xs = db.scalars(select(EvalRun).where(EvalRun.user_id == user.id).order_by(EvalRun.created_at.desc())).all()
    return [dict(id=x.id, name=x.name, created_at=x.created_at, n_images=x.report["n_images"], full_reference=x.report["full_reference"], summary=x.report["summary"]) for x in xs]


@res.get("/enhancement-evals/{eid}")
def get_eval(eid: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    x = db.get(EvalRun, eid)
    if not x or x.user_id != user.id:
        raise HTTPException(404, "Evaluation not found")
    return dict(id=x.id, name=x.name, created_at=x.created_at, **x.report)


def _run_detail(t):
    d = train_dict(t)
    rep = t.report or {}
    d.update(steps_trained=rep.get("steps_trained"), settings=rep.get("settings"), reconstruction_id=t.reconstruction_id, eval_names=None)
    a = next((a for a in (t.artifacts or []) if a["name"] == "metrics.json"), None)
    if a:
        try:
            d["eval_names"] = json.loads(get_storage().get(a["key"])).get("eval_names")
        except Exception:
            pass
    return d


@res.get("/report")
def report(reconstruction: str, enhanced_reconstruction: str | None = None, format: str = "json", db: Session = Depends(get_db), user: User = Depends(current_user)):
    r = _recon(db, user, reconstruction)
    runs = [_run_detail(t) for t in sorted(r.project.training_runs, key=lambda x: x.created_at) if t.reconstruction_id == r.id]
    sfm = research.sfm_compare(_sfm_side(r), _sfm_side(_recon(db, user, enhanced_reconstruction))) if enhanced_reconstruction else None
    evs = [dict(id=x.id, name=x.name, **{k: x.report[k] for k in ("n_images", "full_reference", "dataset", "summary")}) for x in
           db.scalars(select(EvalRun).where(EvalRun.user_id == user.id).order_by(EvalRun.created_at)).all()]
    dr = []
    for x in db.scalars(select(DepthRun).where(DepthRun.user_id == user.id, DepthRun.status == "succeeded")).all():
        ms = [v["gt_metrics"] for it in (x.report or {}).get("items", []) for v in it["variants"].values() if v.get("gt_metrics")]
        if ms:
            dr.append(dict(id=x.id, n_with_metrics=len(ms), mean_metrics={k: sum(m[k] for m in ms) / len(ms) for k in ("abs_rel", "rmse", "delta1", "spearman_rho")}))
    rep = research.build_report(r.id, runs, sfm, evs, dr)
    if format == "csv":
        return Response(research.report_csv(rep), media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="aquarecon_report_{r.id[:8]}.csv"'})
    if format != "json":
        raise HTTPException(400, "format must be json or csv")
    return Response(json.dumps(rep, indent=1, default=str), media_type="application/json", headers={"Content-Disposition": f'attachment; filename="aquarecon_report_{r.id[:8]}.json"'})
