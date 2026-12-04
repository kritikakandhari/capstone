"""Monocular depth with Depth Anything V2 Small (Hugging Face `transformers` port; Apache-2.0 weights `depth-anything/Depth-Anything-V2-Small-hf`).
CPU works; CUDA is used automatically when available. No algorithm is reimplemented: the pretrained network is called as released.

IMPORTANT - what the output is: Depth Anything V2 predicts RELATIVE inverse depth (disparity-like, larger = nearer) with an unknown per-image
scale and shift. It is NOT metric depth (no metres). Everything derived here is labelled 'relative'. Accuracy metrics against ground truth are
computed only when real GT depth is supplied (`depth_metrics`), after a per-image affine alignment that is stated with the numbers."""
import os, time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(os.environ.get("AQUA_ROOT", Path(__file__).resolve().parents[1]))
MODEL_DIR = Path(os.environ.get("DEPTH_MODEL_DIR", ROOT / "models/depth_anything_v2_small"))
HF_ID = "depth-anything/Depth-Anything-V2-Small-hf"
MAX_SIDE = 2048

RELATIVE_NOTE = ("Relative inverse depth (disparity-like: brighter/warmer = nearer). Per-image scale and shift are unknown, so values are NOT metres "
                 "and are not comparable between images without a reference.")


def env_info():
    info = dict(available=False, torch=None, transformers=None, cuda=False, gpu=None, model_dir=str(MODEL_DIR), model_present=MODEL_DIR.exists())
    try:
        import torch, transformers
        info.update(torch=torch.__version__, transformers=transformers.__version__, cuda=torch.cuda.is_available())
        if info["cuda"]:
            info["gpu"] = torch.cuda.get_device_name(0)
        info["available"] = True
    except Exception as e:
        info["message"] = f"depth dependencies missing: {type(e).__name__}"
        return info
    info["message"] = "ready" if info["model_present"] else "ready (model weights will be downloaded from Hugging Face on first use)"
    return info


class DepthEngine:
    name = "depth-anything-v2-small"

    def __init__(self, device=None):
        self._device, self.model, self.proc, self.load_s, self.source = device, None, None, None, None

    @property
    def device(self):
        import torch
        return self._device or ("cuda" if torch.cuda.is_available() else "cpu")

    def load(self):
        if self.model is not None:
            return
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        t0 = time.time()
        src = str(MODEL_DIR) if (MODEL_DIR / "config.json").exists() else HF_ID
        self.proc = AutoImageProcessor.from_pretrained(src)
        self.model = AutoModelForDepthEstimation.from_pretrained(src).to(self.device).eval()
        self.source, self.load_s = src, round(time.time() - t0, 2)

    def estimate(self, img: Image.Image):
        """-> (float32 HxW relative inverse depth at the image's own size, meta). Deterministic (no sampling)."""
        import torch
        self.load()
        img = img.convert("RGB")
        w, h = img.size
        t0 = time.time()
        inp = self.proc(images=img, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model(**inp).predicted_depth
        d = torch.nn.functional.interpolate(out[None] if out.ndim == 3 else out, size=(h, w), mode="bicubic", align_corners=False)[0, 0]
        d = d.float().cpu().numpy().astype(np.float32)
        return d, dict(model=self.name, device=self.device, inference_s=round(time.time() - t0, 3), input_size=[w, h], kind="relative_inverse_depth")


# ---------------------------------------------------------------- visualisation / artifacts
def normalize01(d, lo=None, hi=None):
    """Percentile-normalised copy for display only (2nd-98th). The raw float array is what gets exported as the data artifact."""
    lo = np.percentile(d, 2) if lo is None else lo
    hi = np.percentile(d, 98) if hi is None else hi
    return np.clip((d - lo) / max(hi - lo, 1e-9), 0, 1).astype(np.float32), (float(lo), float(hi))


def colorize(d01):
    import cv2
    bgr = cv2.applyColorMap((d01 * 255).round().astype(np.uint8), cv2.COLORMAP_TURBO)
    return Image.fromarray(bgr[..., ::-1])


def to_png16(d01):
    return Image.fromarray((d01 * 65535).round().astype(np.uint16))


def _ranks(x):
    o = np.argsort(x, kind="stable")
    r = np.empty(len(x), dtype=np.float64)
    r[o] = np.arange(len(x))
    return r


def spearman(a, b, max_n=200000, seed=0):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    if len(a) > max_n:
        idx = np.random.default_rng(seed).choice(len(a), max_n, replace=False)
        a, b = a[idx], b[idx]
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(_ranks(a), _ranks(b))[0, 1])


def agreement_proxy(d_orig, d_enh):
    """Original-vs-enhanced depth AGREEMENT. A consistency proxy only - NOT accuracy: with no ground truth it cannot say which map is right.
    Both maps are per-image normalised first (relative depth has arbitrary scale/shift)."""
    a, _ = normalize01(d_orig); b, _ = normalize01(d_enh)
    return dict(kind="proxy_agreement_not_accuracy", spearman_rho=spearman(a, b), mean_abs_diff_normalized=float(np.abs(a - b).mean()),
                note="Agreement between the depth predicted from the original and from the enhanced image. Not an accuracy metric.")


# ---------------------------------------------------------------- accuracy vs ground truth (only when GT exists)
def depth_metrics(pred_rel, gt_depth, min_valid=1000):
    """Accuracy of a RELATIVE inverse-depth prediction against ground-truth METRIC depth (same size; gt<=0/NaN = invalid).
    Standard protocol for affine-invariant models: per-image least-squares fit s*pred+t to the GT inverse depth (1/gt), convert back to depth,
    then AbsRel, RMSE (GT units), delta<1.25 and Spearman rho (alignment-free). Returns None when GT has too few valid pixels."""
    pred_rel = np.asarray(pred_rel, np.float64)
    gt = np.asarray(gt_depth, np.float64)
    if pred_rel.shape != gt.shape:
        raise ValueError(f"shape mismatch {pred_rel.shape} vs {gt.shape}")
    m = np.isfinite(gt) & (gt > 0) & np.isfinite(pred_rel)
    n = int(m.sum())
    if n < min_valid:
        return None
    p, g = pred_rel[m], gt[m]
    ig = 1.0 / g
    A = np.stack([p, np.ones_like(p)], 1)
    (s, t), *_ = np.linalg.lstsq(A, ig, rcond=None)
    pa = np.clip(s * p + t, 1e-6, None)
    dep = 1.0 / pa
    ratio = np.maximum(dep / g, g / dep)
    return dict(n_valid_pixels=n, alignment="per-image least-squares scale+shift on inverse depth (affine-invariant protocol)",
                abs_rel=float(np.mean(np.abs(dep - g) / g)), rmse=float(np.sqrt(np.mean((dep - g) ** 2))), delta1=float(np.mean(ratio < 1.25)),
                spearman_rho=spearman(p, ig), scale=float(s), shift=float(t),
                note="Valid only because ground-truth depth was supplied. Prediction is relative; metrics are after affine alignment, not absolute metric accuracy.")


def load_gt(raw: bytes, name: str, scale_to_m: float):
    """GT depth map from a 16-bit/32-bit PNG/TIFF (value*scale_to_m = metres) or a .npy float array (metres). Returns float32 array."""
    import io
    if name.lower().endswith(".npy"):
        a = np.load(io.BytesIO(raw), allow_pickle=False)
        if a.ndim != 2:
            raise ValueError("GT .npy must be a 2-D depth array")
        return a.astype(np.float32)
    im = Image.open(io.BytesIO(raw))
    if im.mode not in ("I;16", "I", "F", "L"):
        raise ValueError("GT image must be single-channel (16-bit PNG/TIFF, 32-bit TIFF)")
    return np.asarray(im, dtype=np.float32) * float(scale_to_m)


def run_pairs(engine, pairs, out_dir, progress=None, cancelled=None, gt=None):
    """pairs: [(stem, original PIL, enhanced PIL|None)]. Writes artifacts to out_dir and returns (report, {name: path}).
    gt: optional {stem: (depth_m array)} — metrics are computed ONLY for stems present here."""
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    arts, items = {}, []
    for k, (stem, orig, enh) in enumerate(pairs):
        if cancelled and cancelled():
            raise RuntimeError("cancelled")
        item = dict(name=stem, size=list(orig.size), variants={})
        raw = {}
        for tag, im in (("original", orig), ("enhanced", enh)):
            if im is None:
                continue
            d, meta = engine.estimate(im)
            raw[tag] = d
            d01, (lo, hi) = normalize01(d)
            files = {f"{stem}__{tag}__depth_color.png": colorize(d01), f"{stem}__{tag}__depth_relative_16bit.png": to_png16(d01)}
            for fn, im_out in files.items():
                im_out.save(out / fn); arts[fn] = out / fn
            np.save(out / f"{stem}__{tag}__depth_relative.npy", d); arts[f"{stem}__{tag}__depth_relative.npy"] = out / f"{stem}__{tag}__depth_relative.npy"
            v = dict(meta, display_range=[lo, hi], raw_min=float(d.min()), raw_max=float(d.max()))
            if gt and stem in gt:
                gd = gt[stem]
                if gd.shape != d.shape:  # GT is resized to the prediction grid with nearest-neighbour (no interpolation of depth values)
                    gd = np.asarray(Image.fromarray(gd).resize((d.shape[1], d.shape[0]), Image.NEAREST))
                v["gt_metrics"] = depth_metrics(d, gd)
            item["variants"][tag] = v
        if "original" in raw and "enhanced" in raw:
            item["agreement"] = agreement_proxy(raw["original"], raw["enhanced"])
        items.append(item)
        if progress:
            progress(k + 1, len(pairs))
    report = dict(model=engine.name, source=engine.source, device=engine.device, kind="relative_inverse_depth", note=RELATIVE_NOTE,
                  gt_supplied=bool(gt), items=items)
    return report, arts
