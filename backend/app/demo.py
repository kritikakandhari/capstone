"""DEMO MODE: a curated scene (IUI3-RedSea) served from a PRECOMPUTED pack built from real stored runs (backend/scripts/build_demo_assets.py).
Nothing here computes or invents results: it matches an uploaded image to the scene and returns files/numbers that already exist in data/demo/.
Files are served only through a whitelist of kinds + stems taken from the manifest (no path from the client is ever joined to the file system)."""
import hashlib, io, json, re
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .config import get_settings

ROOT = Path(__file__).resolve().parents[2]
_cache = {"mtime": None, "man": None, "pix": None}


def pack_dir() -> Path:
    s = get_settings()
    return Path(s.demo_dir) if getattr(s, "demo_dir", "") else ROOT / "data/demo/iui3-redsea"


def manifest():
    f = pack_dir() / "manifest.json"
    if not f.exists():
        return None
    m = f.stat().st_mtime
    if _cache["mtime"] != m:
        _cache.update(mtime=m, man=json.loads(f.read_text(encoding="utf-8")), pix=None)
    return _cache["man"]


def available() -> bool:
    return manifest() is not None


def assets_present() -> bool:
    """Scene images / renders / 3D files are installed (they are not part of the repository: dataset terms). Without them only the stored metrics are served."""
    return (pack_dir() / "images").exists()


def item(stem):
    m = manifest()
    return next((i for i in (m or {}).get("items", []) if i["stem"] == stem), None) if re.fullmatch(r"[A-Za-z0-9_\-]{1,60}", stem or "") else None


def _pixel_hashes():
    if _cache["pix"] is None:
        out = {}
        for it in manifest()["items"]:
            with Image.open(pack_dir() / "images" / f"{it['stem']}.png") as im:
                out[hashlib.sha256(np.asarray(im.convert("RGB")).tobytes()).hexdigest()] = it["stem"]
        _cache["pix"] = out
    return _cache["pix"]


def match(raw: bytes, filename: str):
    """-> dict(stem, how) or None. how: 'identical-file' (sha256), 'identical-pixels' (re-saved PNG/JPEG-lossless copy) or 'name+size' (same file name and pixel size)."""
    if not available():
        return None
    sha = hashlib.sha256(raw).hexdigest()
    for it in manifest()["items"]:
        if it["original_sha256"] == sha:
            return dict(stem=it["stem"], how="identical-file")
    try:
        with Image.open(io.BytesIO(raw)) as im:
            im = ImageOps.exif_transpose(im); size = im.size
            ph = hashlib.sha256(np.asarray(im.convert("RGB")).tobytes()).hexdigest()
    except Exception:
        return None
    st = _pixel_hashes().get(ph)
    if st:
        return dict(stem=st, how="identical-pixels")
    stem = re.sub(r"\.[^.]+$", "", Path(filename or "").name)
    it = item(stem)
    if it and list(size) == it["size"]:
        return dict(stem=stem, how="name+size")
    return None


KINDS = {"image": ("images", "{s}.png", "image/png"), "thumb": ("thumbs", "{s}.jpg", "image/jpeg"), "enhanced": ("enhanced", "{s}.png", "image/png"),
         "enhanced_thumb": ("enhanced_thumbs", "{s}.jpg", "image/jpeg"), "depth_original": ("depth", "{s}__original.png", "image/png"),
         "depth_enhanced": ("depth", "{s}__enhanced.png", "image/png")}
RECON = {"points": ("recon/points3D.ply", "application/octet-stream"), "splat_E3": ("recon/E3_splat.ply", "application/octet-stream"),
         "splat_E4": ("recon/E4_splat.ply", "application/octet-stream"), "topdown": ("recon/sparse_topdown.png", "image/png")}


def file_for(kind: str, name: str = ""):
    """-> (path, media_type) or None. `name` is validated against the manifest, never used as a path."""
    base = pack_dir()
    if kind in KINDS and item(name):
        d, pat, mt = KINDS[kind]
        p = base / d / pat.format(s=name)
        return (p, mt) if p.exists() else None
    if kind in RECON:
        p = base / RECON[kind][0]
        return (p, RECON[kind][1]) if p.exists() else None
    m = re.fullmatch(r"render_(E[234])", kind)
    if m and manifest():
        e = (manifest()["experiments"].get(m.group(1)) or {})
        if name in e.get("held_out", []):
            p = base / "renders" / m.group(1) / f"{name}.png"
            return (p, "image/png") if p.exists() else None
    return None


def _mean(vals):
    v = [x for x in vals if isinstance(x, (int, float))]
    return round(float(np.mean(v)), 4) if v else None


def report():
    """Assemble the report from the stored manifest only. Missing pieces stay None and are shown as 'not available'."""
    m = manifest()
    if not m:
        return None
    its = m["items"]
    prox = {k: dict(before=_mean([i["proxy"]["before"][k] for i in its]), after=_mean([i["proxy"]["after"][k] for i in its])) for k in ("uiqm", "uciqe", "sharpness")}
    ag = [i.get("depth_agreement") for i in its if i.get("depth_agreement")]
    depth = dict(available=m["depth"]["has"], model=m["depth"].get("model"), note=m["depth"].get("note"), n=len(ag),
                 mean_spearman=_mean([a["spearman_rho"] for a in ag]), mean_abs_diff=_mean([a["mean_abs_diff_normalized"] for a in ag]))
    rows = []
    for e in ("E1", "E2", "E3", "E4"):
        x = m["experiments"].get(e) or {}
        mm = x.get("metrics_mean")
        rows.append(dict(id=e, label=x.get("label"), status=x.get("status") or "evaluated on held-out views", preset=x.get("preset"), iterations=x.get("iterations"), train_seconds=x.get("train_seconds"),
                         own_gt=(mm or {}).get("own_gt"), original_gt=(mm or {}).get("original_gt"), original_cc=(mm or {}).get("original_cc"), n_eval_views=x.get("n_eval_views"),
                         export=x.get("export"), enhanced_set=x.get("enhanced_set"), checkpoint_sha256=x.get("checkpoint_sha256")))
    return dict(built=m["built"], scene=m["scene"], enhancement=dict(n=len(its), proxies=prox, note="No-reference proxies (UIQM, UCIQE, Laplacian sharpness) computed from the stored original and enhanced images. They do NOT measure fidelity: higher values can come from saturation or noise amplification. No ground-truth reference exists for these photos."),
                depth=depth, colmap=m["colmap"].get("stats") or m["colmap"], experiments=rows, choice=m["choice"], sfm_compare=m.get("sfm_compare"), restoration_benchmark=m.get("restoration_benchmark"),
                caveats=m["caveats"], held_out=m["scene"]["held_out"])
