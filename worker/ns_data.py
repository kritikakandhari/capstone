"""Nerfstudio dataset preparation + validation (CPU only). The COLMAP model is used as-is by Nerfstudio's `colmap` dataparser,
so no pose/intrinsics conversion is done by us. Original images are copied byte-for-byte."""
import hashlib, json, shutil, subprocess, zipfile
from pathlib import Path

from PIL import Image

from . import sfm

IMG_EXT = sfm.IMG_EXT
SUPPORTED_CAMERAS = {"SIMPLE_PINHOLE", "PINHOLE", "SIMPLE_RADIAL", "RADIAL", "OPENCV"}


class DatasetError(Exception):
    pass


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _extract(zip_path, dest, prefix=None, exts=None):
    """Flat, whitelisted, byte-exact extraction. `prefix` selects a folder inside the zip."""
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    with zipfile.ZipFile(zip_path) as z:
        for i in z.infolist():
            if i.is_dir():
                continue
            p = Path(i.filename)
            if ".." in p.parts or p.is_absolute():
                raise DatasetError(f"unsafe path in archive: {i.filename}")
            if prefix and not i.filename.startswith(prefix):
                continue
            if exts and p.suffix.lower() not in exts:
                continue
            with z.open(i) as s, open(dest / p.name, "wb") as d:
                shutil.copyfileobj(s, d)
            out.append(p.name)
    return sorted(out)


def prepare_dataset(images_zip, sparse_zip, ds):
    """images_zip: originals (input.zip of an image run, or frames.zip of a video run). sparse_zip: sparse_model.zip artifact."""
    ds = Path(ds)
    names = _extract(images_zip, ds / "images", prefix=None, exts=IMG_EXT)
    if not names:
        raise DatasetError("No images found in the image archive")
    # TXT model only: Nerfstudio prefers it when present, and it avoids binary-format drift between COLMAP 4.x and Nerfstudio's reader
    _extract(sparse_zip, ds / "sparse/0", prefix="sparse_txt/")
    return names


def validate_dataset(ds, expect_images="images", eval_interval=8):
    """Checks the COLMAP model against the image folder; returns a manifest (split, intrinsics, hashes). Raises DatasetError."""
    ds = Path(ds)
    cams, imgs, pts = sfm.read_text_model(ds / "sparse/0")
    imgs = sorted(imgs, key=lambda i: i["image_id"])  # Nerfstudio's colmap dataparser orders frames by COLMAP image id
    if not imgs:
        raise DatasetError("COLMAP model has no registered images")
    problems = []
    for c in cams.values():
        if c["model"] not in SUPPORTED_CAMERAS:
            problems.append(f"camera model {c['model']} is not supported by Nerfstudio's colmap dataparser")
    rows = []
    for im in imgs:  # Nerfstudio frame order
        f = ds / expect_images / im["name"]
        if not f.exists():
            problems.append(f"missing image {im['name']}")
            continue
        with Image.open(f) as pil:
            size = pil.size
        c = cams[im["camera_id"]]
        if size != (c["width"], c["height"]):
            problems.append(f"{im['name']}: image is {size[0]}x{size[1]} but the camera was estimated at {c['width']}x{c['height']}")
        rows.append(dict(name=im["name"], width=size[0], height=size[1], camera_id=im["camera_id"], sha256=_sha(f)))
    if problems:
        raise DatasetError("; ".join(problems[:5]))
    n = len(rows)
    eval_idx = [i for i in range(n) if i % eval_interval == 0]
    if n < 8 or len(eval_idx) < 1 or n - len(eval_idx) < 6:
        raise DatasetError(f"{n} registered images are too few for training with every-{eval_interval}th held out")
    return dict(images_dir=expect_images, n_images=n, n_points=len(pts), cameras=list(cams.values()), images=rows,
                eval_interval=eval_interval, eval_names=[rows[i]["name"] for i in eval_idx],
                train_names=[r["name"] for i, r in enumerate(rows) if i % eval_interval],
                sparse_sha256={p.name: _sha(p) for p in sorted((ds / "sparse/0").iterdir())},
                aspect_ratios=sorted({round(r["width"] / r["height"], 4) for r in rows}))


def add_enhanced(ds, enhanced_zip, manifest):
    """Install enhanced images; they must have exactly the same names and pixel dimensions as the originals."""
    ds = Path(ds)
    names = _extract(enhanced_zip, ds / "images_enhanced", exts=IMG_EXT)
    want = {r["name"]: (r["width"], r["height"]) for r in manifest["images"]}
    if set(names) != set(want):
        raise DatasetError(f"enhanced set differs from originals: missing {sorted(set(want) - set(names))[:3]}, extra {sorted(set(names) - set(want))[:3]}")
    for n in names:
        with Image.open(ds / "images_enhanced" / n) as im:
            if im.size != want[n]:
                raise DatasetError(f"{n}: enhanced image is {im.size}, original is {want[n]} (geometry must be preserved)")
    return names


def predownscale(ds, images_dir, factor, log=None):
    """Create `<images_dir>_<factor>/` exactly where Nerfstudio's colmap dataparser looks for it, so it never shows its interactive
    "Downscaled images do not exist ... Would you like to downscale now?" prompt (default answer there is No -> sys.exit).
    Uses the same ffmpeg command and floor rounding as Nerfstudio 1.1.5 (`-noautorotate -q:v 2 -vf scale=W:H`) when ffmpeg exists;
    otherwise a PIL fallback (Lanczos, floor) whose use is reported. Returns a dict recorded in the run manifest."""
    import math
    ds, factor = Path(ds), int(factor)
    if factor <= 1:
        return dict(factor=factor, method="none")
    src, dst = ds / images_dir, ds / f"{images_dir}_{factor}"
    ff = shutil.which("ffmpeg")
    dst.mkdir(exist_ok=True)
    n = 0
    for f in sorted(src.iterdir()):
        if f.suffix.lower() not in IMG_EXT:
            continue
        with Image.open(f) as im:
            w, h = im.size
        ws, hs = math.floor(w / factor), math.floor(h / factor)
        out = dst / f.name
        if ff:
            r = subprocess.run([ff, "-y", "-noautorotate", "-i", str(f), "-q:v", "2", "-vf", f"scale={ws}:{hs}", str(out)],
                               stdin=subprocess.DEVNULL, capture_output=True, text=True)
            if r.returncode != 0 or not out.exists():
                raise DatasetError(f"ffmpeg failed downscaling {f.name}: {r.stderr[-300:]}")
        else:
            with Image.open(f) as im:
                im.convert("RGB").resize((ws, hs), Image.LANCZOS).save(out, quality=95)
        n += 1
    if n == 0:
        raise DatasetError("no images to downscale")
    return dict(factor=factor, method="ffmpeg (as Nerfstudio)" if ff else "PIL Lanczos fallback (ffmpeg not found)", n_images=n, dir=dst.name)
