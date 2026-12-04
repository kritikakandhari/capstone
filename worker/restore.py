"""Restoration products for the website and the benchmarks (CPU; deterministic given the DiffWater 256x256 output).

Why this exists (audit): DiffWater only sees 256x256 and mainly corrects colour/tone; on its own it returns a squashed 256x256 image and cannot
restore detail that is not in the input. Products:
  standard  the raw DiffWater output, 256x256 (aspect ratio NOT preserved)         <- needs the DiffWater result (GPU)
  aligned   original resolution + aspect: DiffWater's colour/tone residual (e256 - o256, upsampled) added to the original   <- needs DiffWater result
  advanced  detail restoration (Real-ESRGAN x4plus, optional scale 1/2/4) of the original + the same DiffWater colour residual  <- needs DiffWater result
  detail    detail restoration only (Real-ESRGAN)                                    <- CPU only, no diffusion model
Detail restoration is a learned prior: texture it adds is PLAUSIBLE, not measured. Severely blurred / tiny inputs lose information irrecoverably;
nothing here recovers true geometry, and outputs must not be used as evidence of scene structure (3D reconstruction uses 'aligned' only)."""
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DETAIL_CKPT = ROOT / "models/realesrgan/RealESRGAN_x4plus.pth"
DETAIL_SHA256 = "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1"   # official release v0.1.0 (BSD-3-Clause)
DETAIL_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
MODES = ("auto", "standard", "aligned", "advanced", "detail")
NEEDS_DIFFUSION = {"standard", "aligned", "advanced"}
MAX_DETAIL_PX_CPU = 500_000       # measured here: 400x267 (107k px) took 99 s on this laptop CPU, so ~0.5 MP is the practical ceiling
MAX_DETAIL_PX_GPU = 8_000_000
DISCLOSURE = ("Detail restoration is a learned prior (Real-ESRGAN): added texture is plausible, not recovered ground truth. Severely blurred or low-resolution "
              "inputs lose information irrecoverably. Do not treat restored detail as measured geometry.")

_model = {}


def detail_model(path=None):
    """spandrel loads the official checkpoint (architecture auto-detected); no network code is re-implemented."""
    p = Path(path or DETAIL_CKPT)
    if str(p) not in _model:
        import torch
        from spandrel import ModelLoader
        if not p.exists():
            import urllib.request
            p.parent.mkdir(parents=True, exist_ok=True); urllib.request.urlretrieve(DETAIL_URL, p)
        m = ModelLoader().load_from_file(str(p)).eval()
        _model[str(p)] = m
    return _model[str(p)]


def _run_tiled(m, arr, tile=128, overlap=16, device="cpu"):
    """arr float32 HxWx3 [0,1] -> x(scale) output, processed in overlapping tiles (bounded memory)."""
    import torch
    s = int(m.scale); H, W, _ = arr.shape
    out = np.zeros((H * s, W * s, 3), np.float32)
    t = torch.from_numpy(arr).permute(2, 0, 1)[None].to(device)
    step = tile - 2 * overlap
    with torch.no_grad():
        for y in range(0, H, step):
            for x in range(0, W, step):
                y0, x0 = max(0, y - overlap), max(0, x - overlap)
                y1, x1 = min(H, y + step + overlap), min(W, x + step + overlap)
                o = m(t[:, :, y0:y1, x0:x1]).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
                cy0, cx0 = (y - y0) * s, (x - x0) * s
                ch, cw = min(step, H - y) * s, min(step, W - x) * s
                out[y * s:y * s + ch, x * s:x * s + cw] = o[cy0:cy0 + ch, cx0:cx0 + cw]
    return out


def detail_restore(img: Image.Image, scale=1, model_path=None, tile=128, device="cpu"):
    """Real-ESRGAN x4plus on `img`; result resized to `scale` x the INPUT size (scale 1 = same size: denoise/deblur-lite, 2/4 = super-resolution)."""
    if scale not in (1, 2, 4):
        raise ValueError("scale must be 1, 2 or 4")
    img = img.convert("RGB")
    w, h = img.size
    lim = MAX_DETAIL_PX_GPU if str(device).startswith("cuda") else MAX_DETAIL_PX_CPU
    if w * h > lim:
        raise ValueError(f"Image is {w}x{h} ({w * h / 1e6:.2f} MP): detail restoration is limited to {lim / 1e6:.1f} MP on {'GPU' if lim == MAX_DETAIL_PX_GPU else 'CPU'}. Resize it or run it on a GPU.")
    m = detail_model(model_path); m.to(device)
    info = dict(model="RealESRGAN_x4plus", checkpoint_sha256=DETAIL_SHA256, scale=scale, tile=tile, device=device)
    t0 = time.time()
    up = _run_tiled(m, np.asarray(img, np.float32) / 255.0, tile=tile, device=device)
    res = Image.fromarray((up * 255 + 0.5).astype(np.uint8))
    tw, th = img.size[0] * scale, img.size[1] * scale
    if (tw, th) != res.size:
        res = res.resize((tw, th), Image.LANCZOS)
    info["seconds"] = round(time.time() - t0, 2)
    return res, info


def residual_field(original: Image.Image, e256: Image.Image):
    """DiffWater's colour/tone correction as a float field at the ORIGINAL size: upsample(e256 - squash(original))."""
    import cv2
    o = original.convert("RGB"); w, h = o.size
    o256 = np.asarray(o.resize((256, 256), Image.BICUBIC), np.float32)
    return cv2.resize(np.asarray(e256.convert("RGB"), np.float32) - o256, (w, h), interpolation=cv2.INTER_CUBIC)


def compose(original: Image.Image, e256, mode="aligned", scale=1, detail_device="cpu", model_path=None):
    """-> (PIL image, report). `e256` = DiffWater 256x256 output (None allowed only for mode 'detail')."""
    import cv2
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    original = original.convert("RGB")
    rep = dict(mode=mode, original_size=list(original.size), disclosure=DISCLOSURE if mode in ("advanced", "detail") else None)
    if mode in NEEDS_DIFFUSION and e256 is None:
        raise ValueError(f"mode '{mode}' needs the DiffWater result")
    if mode == "standard":
        out = e256.convert("RGB"); rep.update(aspect_preserved=False, note="raw DiffWater output at its 256x256 working resolution (aspect ratio not preserved)")
    elif mode == "aligned":
        res = residual_field(original, e256)
        out = Image.fromarray(np.clip(np.asarray(original, np.float32) + res, 0, 255).round().astype(np.uint8))
        rep.update(aspect_preserved=True, note="original pixels + DiffWater colour/tone residual (geometry and detail come from the original; blur is NOT removed)")
    else:
        base, info = detail_restore(original, scale if mode == "advanced" else scale, model_path, device=detail_device)
        rep["detail"] = info
        if mode == "advanced":
            res = residual_field(original, e256)
            res = cv2.resize(res, base.size, interpolation=cv2.INTER_CUBIC)
            out = Image.fromarray(np.clip(np.asarray(base, np.float32) + res, 0, 255).round().astype(np.uint8))
            rep.update(aspect_preserved=True, note="Real-ESRGAN detail restoration of the original + DiffWater colour/tone residual")
        else:
            out = base; rep.update(aspect_preserved=True, note="Real-ESRGAN detail restoration only (no colour restoration)")
    rep["output_size"] = list(out.size)
    return out, rep


def compose_auto(original, strength=1.0, detail=False):
    """Default product: adaptive classical CPU enhancement (worker/classical.py; no neural network, NOT DiffWater), optionally followed by Real-ESRGAN
    detail restoration when the image is small enough for the CPU. -> (PIL image, report)."""
    from . import classical
    original = original.convert("RGB")
    arr, rep = classical.enhance(np.asarray(original), strength=strength)
    out = Image.fromarray(arr)
    rep.update(mode="auto", original_size=list(original.size), aspect_preserved=True, disclosure=None,
               note="Automatic CPU restoration (classical image processing, parameters measured from this image). It is NOT DiffWater inference. It improves colour, contrast and visibility; it cannot recover detail that is not in the photo.")
    if detail:
        if original.width * original.height <= MAX_DETAIL_PX_CPU:
            out, info = detail_restore(out, 1)
            rep["detail"] = info; rep["disclosure"] = DISCLOSURE; rep["note"] += " Real-ESRGAN detail restoration (learned prior) was applied afterwards."
        else:
            rep["warning"] = f"Real-ESRGAN detail restoration skipped: image above the {MAX_DETAIL_PX_CPU // 1000} kpx CPU limit"
    rep["output_size"] = list(out.size)
    return out, rep


def proxy_metrics(before: Image.Image, after: Image.Image):
    """NO-REFERENCE proxies computed at the ORIGINAL size (after is resized if needed): UIQM, UCIQE, Laplacian-variance sharpness. They do not measure
    fidelity; higher UIQM/UCIQE/sharpness can come from over-saturation or noise amplification and must be read next to the pictures."""
    import cv2
    from .enhance_eval import uciqe, uiqm
    b = before.convert("RGB"); a = after.convert("RGB")
    if a.size != b.size:
        a = a.resize(b.size, Image.LANCZOS)
    f = lambda im: np.asarray(im, np.float32) / 255.0
    lap = lambda im: float(cv2.Laplacian(cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())
    fb, fa = f(b), f(a)
    return dict(kind="no_reference_proxy", compared_at_size=list(b.size),
                before=dict(uiqm=round(float(uiqm(fb)['uiqm']), 4), uciqe=round(float(uciqe(fb)), 4), sharpness=round(lap(b), 3)),
                after=dict(uiqm=round(float(uiqm(fa)['uiqm']), 4), uciqe=round(float(uciqe(fa)), 4), sharpness=round(lap(a), 3)),
                mean_abs_change=round(float(np.abs(fa - fb).mean()), 4))
