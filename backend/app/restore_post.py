"""Restoration products for a finished job (runs on this machine's CPU): turns the DiffWater 256x256 result + the stored original into the product the
user chose (see worker/restore.py for the definitions and the honesty notes). Also handles the CPU-only 'detail' mode, which needs no diffusion/GPU."""
import io, json, sys
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageOps

from .db import session_scope
from .models import Job
from .storage import get_storage

ROOT = Path(__file__).resolve().parents[2]
MODES = ("auto", "standard", "aligned", "advanced", "detail")
CPU_MODES = ("auto", "detail")      # run on this machine, no GPU / Kaggle / diffusion model
MAX_SIDE = 2048


def _worker():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from worker import restore
    return restore


def normalize_original(raw: bytes):
    """EXIF-transposed RGB PNG (metadata dropped), max side 2048. -> (png bytes, downscaled?)."""
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB"); down = False
    if max(im.size) > MAX_SIDE:
        f = MAX_SIDE / max(im.size); im = im.resize((round(im.width * f), round(im.height * f)), Image.LANCZOS); down = True
    b = io.BytesIO(); im.save(b, "PNG")
    return b.getvalue(), down


def parse_options(mode, scale, strength=1.0, detail=False):
    mode = (mode or "auto").lower()
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    scale = int(scale or 1)
    if scale not in (1, 2, 4):
        raise ValueError("scale must be 1, 2 or 4")
    if scale > 1 and mode not in ("advanced", "detail"):
        raise ValueError("scale > 1 needs mode 'advanced' or 'detail'")
    o = dict(mode=mode, scale=scale)
    if mode == "auto":
        o["strength"] = min(max(float(strength or 1.0), 0.5), 1.5); o["detail"] = bool(detail)
    return o


def options_key(jid): return f"jobs/{jid}/options.json"
def original_key(jid): return f"jobs/{jid}/original.png"
def restored_key(jid): return f"jobs/{jid}/restored.png"
def depth_key(jid): return f"jobs/{jid}/depth.png"
def cloud_key(jid): return f"jobs/{jid}/depth_cloud.ply"


def grid_key(jid): return f"jobs/{jid}/depth_grid.bin"


def depth_grid(d01, long_side=360):
    """Edge-preserving smoothed, down-sampled relative depth grid (float16, row-major, 0 = far .. 1 = near) for the browser relief mesh."""
    import cv2, numpy as np
    h, w = d01.shape
    f = long_side / max(h, w)
    gw, gh = max(8, round(w * f)), max(8, round(h * f))
    g = cv2.resize(d01.astype("float32"), (gw, gh), interpolation=cv2.INTER_AREA)
    g = cv2.bilateralFilter(g, 9, 0.08, 5)
    g = cv2.GaussianBlur(g, (0, 0), 0.8)
    return np.clip(g, 0, 1).astype("<f2").tobytes(), gw, gh


def depth_to_ply(rgb, d01, fov_deg=60.0, max_points=150_000, edge_thr=0.08):
    """Back-project a relative depth map into a coloured point cloud (binary little-endian PLY bytes) + stats.
    Single-view 2.5D geometry: depth is RELATIVE (arbitrary scale), the camera field of view is ASSUMED, occluded sides are not reconstructed.
    Depth discontinuities (|grad| > edge_thr of the normalised map) are dropped to avoid stretched 'flying pixels'."""
    import numpy as np
    h, w = d01.shape
    gy, gx = np.gradient(d01)
    keep = (np.hypot(gx, gy) < edge_thr)
    step = max(1, int(np.ceil(np.sqrt(h * w / max_points))))
    ys, xs = np.mgrid[0:h:step, 0:w:step]
    k = keep[ys, xs]
    ys, xs = ys[k], xs[k]
    z = 1.0 / (0.25 + 0.75 * d01[ys, xs])                      # inverse depth -> depth, nearest = 1, farthest = 4 (relative units)
    f = 0.5 * w / np.tan(np.radians(fov_deg) / 2)
    x = (xs - w / 2) / f * z
    y = -(ys - h / 2) / f * z
    pts = np.stack([x, y, -z], 1).astype("<f4")
    col = np.asarray(rgb, dtype=np.uint8)[ys, xs]
    rec = np.empty(len(pts), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    rec["x"], rec["y"], rec["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    rec["r"], rec["g"], rec["b"] = col[:, 0], col[:, 1], col[:, 2]
    head = ("ply\nformat binary_little_endian 1.0\ncomment single-image relative-depth point cloud (assumed %.0f deg FOV; not metric)\n"
            "element vertex %d\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n" % (fov_deg, len(rec)))
    return head.encode() + rec.tobytes(), dict(points=int(len(rec)), fov_deg=fov_deg, step=step)


def load_options(jid):
    try:
        return json.loads(get_storage().get(options_key(jid)))
    except Exception:
        return dict(mode="standard", scale=1)       # jobs created before the restoration modes existed


def finalize(job_id: str):
    """Compose and store the chosen product; record an honest summary in Job.meta. Never raises: a failure is recorded as meta['restoration_error']."""
    st = get_storage(); opt = load_options(job_id); restore = _worker()
    with session_scope() as db:
        j = db.get(Job, job_id); out_key, meta = j.output_key, dict(j.meta or {})
    meta["options"] = opt
    try:
        if opt["mode"] == "auto":
            orig = Image.open(io.BytesIO(st.get(original_key(job_id)))).convert("RGB")
            img, rep = restore.compose_auto(orig, strength=opt.get("strength", 1.0), detail=bool(opt.get("detail")))
            b = io.BytesIO(); img.save(b, "PNG"); st.put(restored_key(job_id), b.getvalue(), "image/png")
            rep["proxy_metrics"] = restore.proxy_metrics(orig, img); rep["warning"] = rep.get("warning")
            meta["restoration"] = rep
        elif opt["mode"] == "standard":
            meta["restoration"] = dict(mode="standard", aspect_preserved=False, note="raw DiffWater output at 256x256 (aspect ratio not preserved)")
        else:
            orig = Image.open(io.BytesIO(st.get(original_key(job_id)))).convert("RGB")
            e256 = Image.open(io.BytesIO(st.get(out_key))).convert("RGB") if opt["mode"] != "detail" and out_key else None
            mode, warn = opt["mode"], None
            try:
                img, rep = restore.compose(orig, e256, mode, opt["scale"])
            except ValueError as e:     # e.g. image too large for CPU detail restoration: fall back to the colour product and say so
                if mode != "advanced":
                    raise
                img, rep = restore.compose(orig, e256, "aligned", 1); warn = f"advanced detail restoration skipped: {e}"
            b = io.BytesIO(); img.save(b, "PNG"); st.put(restored_key(job_id), b.getvalue(), "image/png")
            rep["proxy_metrics"] = restore.proxy_metrics(orig, img); rep["warning"] = warn
            meta["restoration"] = rep
    except Exception as e:
        meta["restoration_error"] = f"{type(e).__name__}: {str(e)[:300]}"
    with session_scope() as db:
        j = db.get(Job, job_id); j.meta = meta


def run_detail_job(job_id: str):
    """CPU-only job (modes 'auto' and 'detail'): no GPU, no diffusion model. The enhanced image is published first; relative depth is added afterwards (meta['depth'] or meta['depth_error'])."""
    with session_scope() as db:
        j = db.get(Job, job_id)
        if j.status != "running":
            return
    finalize(job_id)
    with session_scope() as db:
        m = dict(db.get(Job, job_id).meta or {})
    failed = "restoration_error" in m
    with session_scope() as db:
        j = db.get(Job, job_id); m = dict(j.meta or {})
        if j.status != "running":      # cancelled meanwhile
            return
        if failed:
            j.status, j.error = "failed", m["restoration_error"]
        else:
            auto = (m.get("options") or {}).get("mode") == "auto"
            j.status, j.step, j.total_steps = "succeeded", 1, 1
            j.meta = {**m, "source": "local_cpu", "device": "cpu",
                      "model": ("adaptive classical CPU pipeline (no neural network)" + (" + RealESRGAN_x4plus detail" if (m.get("options") or {}).get("detail") else "")) if auto else "RealESRGAN_x4plus"}
        j.finished_at = datetime.now(timezone.utc)
    if not failed:
        add_depth(job_id)       # the enhanced image is already available to the user; depth follows (CPU model load can take a while on a busy laptop)


_depth_engine = None


def add_depth(job_id: str):
    """Relative depth (Depth Anything V2 Small, CPU) of the enhanced image. Never fails the job: errors are recorded in meta['depth_error']."""
    global _depth_engine
    st = get_storage(); meta_add = {}
    try:
        _worker(); from worker import depth as dp
        _depth_engine = _depth_engine or dp.DepthEngine(device="cpu")
        img = Image.open(io.BytesIO(st.get(restored_key(job_id)))).convert("RGB")
        if max(img.size) > 1024:
            f = 1024 / max(img.size); img = img.resize((round(img.width * f), round(img.height * f)), Image.LANCZOS)
        d, m = _depth_engine.estimate(img)
        d01, (lo, hi) = dp.normalize01(d)
        b = io.BytesIO(); dp.colorize(d01).save(b, "PNG"); st.put(depth_key(job_id), b.getvalue(), "image/png")
        try:   # single-view 3D point cloud from the same depth map (never blocks the depth result)
            ply, ci = depth_to_ply(img, d01); st.put(cloud_key(job_id), ply, "application/octet-stream")
            gb, gw, gh = depth_grid(d01); st.put(grid_key(job_id), gb, "application/octet-stream")
            meta_add["cloud3d"] = dict(kind="single_view_relative_depth_relief", grid=[gw, gh], **ci,note="2.5D geometry from ONE image: relative depth, assumed 60° field of view, no hidden sides, no metric scale. Not a NeRF/3DGS or multi-view reconstruction.")
        except Exception as e:
            meta_add["cloud3d_error"] = f"{type(e).__name__}: {str(e)[:200]}"
        meta_add["depth"] = dict(model=m["model"], device=m["device"], inference_s=m["inference_s"], input_size=m["input_size"], source_image="enhanced", kind="relative_inverse_depth",
                                 note="Relative (not metric) inverse depth from a single image. No ground truth, so no accuracy is claimed.")
    except Exception as e:
        meta_add["depth_error"] = f"{type(e).__name__}: {str(e)[:300]}"
    with session_scope() as db:
        j = db.get(Job, job_id); j.meta = {**(j.meta or {}), **meta_add}


def warm_depth():
    global _depth_engine
    try:
        _worker(); from worker import depth as dp
        _depth_engine = _depth_engine or dp.DepthEngine(device="cpu")
        _depth_engine.load()
    except Exception:
        pass
