"""Geometry-preserving enhancement for 3D reconstruction.

DiffWater works on a fixed 256x256 input (the aspect ratio is squashed). Using its output directly would change the image
geometry and break the COLMAP poses/intrinsics. Instead we transfer only the *colour/tone correction* the model predicts:

    orig256 = squash(original -> 256x256)        enh256 = DiffWater(orig256)
    residual = enh256 - orig256                   (a smooth, low-frequency colour correction)
    enhanced = original + resize(residual -> original size)   (clipped to 0..255)

Pixel dimensions, aspect ratio and all high-frequency detail/geometry come from the original, so the result is aligned with the
original camera poses by construction. It is NOT a raw DiffWater output and is labelled as such everywhere."""
import io, json, os, time, zipfile
from pathlib import Path

import numpy as np
from PIL import Image

METHOD = ("DiffWater 256x256 colour/tone residual (enhanced256 - original256) upsampled bicubically and added to the "
          "full-resolution original; geometry and detail preserved")


def transfer_residual(original: Image.Image, enhanced256: Image.Image):
    """Pure function (unit-tested). Returns (PIL image at original size, stats)."""
    import cv2
    o = np.asarray(original.convert("RGB"), dtype=np.float32)
    h, w = o.shape[:2]
    o256 = np.asarray(original.convert("RGB").resize((256, 256), Image.BICUBIC), dtype=np.float32)
    e256 = np.asarray(enhanced256.convert("RGB"), dtype=np.float32)
    res = cv2.resize(e256 - o256, (w, h), interpolation=cv2.INTER_CUBIC)
    out = np.clip(o + res, 0, 255)
    return Image.fromarray(out.round().astype(np.uint8)), dict(
        mean_abs_residual=round(float(np.abs(res).mean()), 3), clipped_fraction=round(float(((o + res < 0) | (o + res > 255)).mean()), 4))


IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
META_DIR = "_meta"   # per-image sidecar JSON; kept OUT of the image folder so zips/datasets only contain images


def _sha(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def validate_output(src: Path, dst: Path, meta_dir: Path, engine_id: str, seed: int):
    """True only when `dst` is a complete, readable enhanced image for exactly this source/model/seed: its sidecar records the
    source sha256 + engine id + seed, and its pixel size equals the original's. Anything else (partial write, other model, other
    input) is regenerated, so resuming can never mix in stale or corrupt images."""
    mp = meta_dir / (src.name + ".json")
    if not (dst.exists() and mp.exists()):
        return None
    try:
        m = json.loads(mp.read_text())
        if m.get("src_sha256") != _sha(src) or m.get("engine_id") != engine_id or m.get("seed") != seed or m.get("method") != METHOD:
            return None
        with Image.open(src) as a, Image.open(dst) as b:
            b.load()
            if a.size != b.size:
                return None
        if m.get("dst_sha256") != _sha(dst):
            return None
        return m
    except Exception:
        return None


def make_backup(out_dir, zip_path):
    """Zip the images finished so far (no sidecars) + a progress manifest: a downloadable intermediate backup. Atomic."""
    out_dir, zip_path = Path(out_dir), Path(zip_path)
    tmp = zip_path.with_suffix(".tmp")
    files = sorted(p for p in out_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXT)
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
        for f in files:
            z.write(f, f"images_enhanced/{f.name}")
        z.writestr("PARTIAL_BACKUP.json", json.dumps(dict(n_images=len(files), names=[f.name for f in files], method=METHOD)))
    os.replace(tmp, zip_path)
    return len(files)


def enhance_set(engine, images_dir, out_dir, progress=None, cancelled=None, seed=0, resume=True, backup_zip=None, backup_every=5):
    """Runs the engine on every image (one at a time) and writes aligned images with the same names. RESUMABLE: each image is written
    atomically with a sidecar (out_dir/_meta/<name>.json: source hash, engine id, seed, output hash); already-valid images are skipped.
    Returns per-image meta (including `resumed: True` for skipped ones). `backup_zip` is refreshed every `backup_every` new images."""
    from .engine import Cancelled
    images_dir, out_dir = Path(images_dir), Path(out_dir)
    meta_dir = out_dir / META_DIR
    meta_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMG_EXT)
    if hasattr(engine, "load"):
        engine.load()  # so the checkpoint sha is known and becomes part of the resume key
    engine_id = f"{getattr(engine, 'name', 'engine')}:{getattr(engine, 'sha', None) or 'nosha'}:{getattr(engine, 'preprocess', 'legacy')}"
    metas, fresh = [], 0
    for k, p in enumerate(files):
        if cancelled and cancelled():
            raise Cancelled()
        dst = out_dir / p.name
        m = validate_output(p, dst, meta_dir, engine_id, seed) if resume else None
        if m:
            metas.append({**m, "resumed": True})
        else:
            with Image.open(p) as im:
                orig = im.convert("RGB")  # raw pixels, no EXIF rotation: COLMAP poses refer to the stored pixel grid
                orig.load()
            o256 = orig.resize((256, 256), Image.BICUBIC)
            e256, meta = engine.enhance(o256, progress=None, cancelled=cancelled, seed=seed)
            img, stats = transfer_residual(orig, e256)
            tmp = out_dir / (p.stem + ".partial" + p.suffix)  # atomic: a crash leaves only a .partial file, never a half-written image
            img.save(tmp, **({"quality": 98, "subsampling": 0} if p.suffix.lower() in (".jpg", ".jpeg") else {}))
            os.replace(tmp, dst)
            m = dict(name=p.name, **stats, inference_s=meta.get("inference_s"), src_sha256=_sha(p), dst_sha256=_sha(dst),
                     engine_id=engine_id, seed=seed, method=METHOD, done_at=time.time())
            (meta_dir / (p.name + ".json")).write_text(json.dumps(m))
            metas.append({**m, "resumed": False})
            fresh += 1
            if backup_zip and fresh % backup_every == 0:
                make_backup(out_dir, backup_zip)
        if progress:
            progress(k + 1, len(files))
    if backup_zip:
        make_backup(out_dir, backup_zip)
    return metas
