"""Image-enhancement evaluation: UIQM, UCIQE (no-reference proxies) and PSNR/SSIM (full-reference, ONLY with a paired reference).
Reference-free scores are widely used but are NOT ground truth for quality; UIEB-style references are themselves pseudo-ground-truth.
UIQM/UCIQE here follow the common published formulas (Panetta 2016, Yang & Sowmya 2015); published code differs in details, so absolute
values are only comparable to numbers produced by THIS implementation.
CLI:  python -m worker.enhance_eval --raw DIR --enhanced DIR [--reference DIR --manifest dataset.json] --out report.json [--csv report.csv]"""
import argparse, csv, json, math
from pathlib import Path

import numpy as np
from PIL import Image

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
NOTE_NR = "UIQM/UCIQE are no-reference proxies, not ground-truth quality."
NOTE_FR = "Full-reference metrics are computed only against a supplied paired reference; UIEB-type references are pseudo-ground-truth (best of several enhancement outputs chosen by volunteers)."
MANIFEST_FIELDS = ("name", "licence", "source_url", "reference_kind", "split")


def _gray(a):
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def _trim_stats(x, a=0.1):
    x = np.sort(x.ravel()); n = len(x); lo, hi = int(a * n), int(math.ceil((1 - a) * n))
    t = x[lo:hi]
    return float(t.mean()), float(t.var())


def _eme(x, bs=8):
    h, w = (x.shape[0] // bs) * bs, (x.shape[1] // bs) * bs
    if h == 0 or w == 0:
        return 0.0
    b = x[:h, :w].reshape(h // bs, bs, w // bs, bs).swapaxes(1, 2).reshape(-1, bs, bs)
    mx, mn = b.max((1, 2)), b.min((1, 2))
    ok = (mx > 0) & (mn > 0)
    return float(2.0 / (h // bs * (w // bs)) * np.sum(np.log(mx[ok] / mn[ok]))) if ok.any() else 0.0


def uiqm(rgb01):
    """rgb01: float HxWx3 in [0,1]. Returns dict(uiqm, uicm, uism, uiconm)."""
    from scipy import ndimage
    a = np.asarray(rgb01, np.float64) * 255.0
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    (mrg, vrg), (myb, vyb) = _trim_stats(R - G), _trim_stats((R + G) / 2 - B)
    uicm = -0.0268 * math.sqrt(mrg ** 2 + myb ** 2) + 0.1586 * math.sqrt(vrg + vyb)
    uism = 0.0
    for c, w in zip((R, G, B), (0.299, 0.587, 0.114)):
        e = np.hypot(ndimage.sobel(c, 0), ndimage.sobel(c, 1))
        uism += w * _eme(e * c)
    g = _gray(a); bs = 8
    h, wd = (g.shape[0] // bs) * bs, (g.shape[1] // bs) * bs
    blk = g[:h, :wd].reshape(h // bs, bs, wd // bs, bs).swapaxes(1, 2).reshape(-1, bs, bs)
    mx, mn = blk.max((1, 2)), blk.min((1, 2)); top, bot = mx - mn, mx + mn
    ok = (top > 0) & (bot > 0); r = top[ok] / bot[ok]
    uiconm = float(-np.sum(r * np.log(r)) / max(1, len(blk))) if ok.any() else 0.0
    return dict(uiqm=0.0282 * uicm + 0.2953 * uism + 3.5753 * uiconm, uicm=uicm, uism=uism, uiconm=uiconm)


def uciqe(rgb01):
    """Yang & Sowmya 2015 in CIELab: 0.4680*sigma_chroma + 0.2745*contrast_luminance + 0.2576*mean_saturation."""
    from skimage.color import rgb2lab
    lab = rgb2lab(np.clip(np.asarray(rgb01, np.float64), 0, 1))
    L, A, B = lab[..., 0] / 100.0, lab[..., 1] / 100.0, lab[..., 2] / 100.0
    chroma = np.hypot(A, B)
    sat = chroma / np.sqrt(chroma ** 2 + L ** 2 + 1e-12)
    l = np.sort(L.ravel()); k = max(1, int(0.01 * len(l)))
    con = float(l[-k:].mean() - l[:k].mean())
    return float(0.4680 * chroma.std() + 0.2745 * con + 0.2576 * sat.mean())


def _load(p):
    with Image.open(p) as im:
        return np.asarray(im.convert("RGB"), np.float32) / 255.0


def full_ref(x, ref):
    """PSNR (dB) and SSIM of x against ref. Same size required (no silent resizing)."""
    from skimage.metrics import structural_similarity
    if x.shape != ref.shape:
        raise ValueError(f"size mismatch {x.shape[1]}x{x.shape[0]} vs {ref.shape[1]}x{ref.shape[0]}")
    mse = float(np.mean((x - ref) ** 2))
    return dict(psnr=float("inf") if mse == 0 else float(-10 * np.log10(mse)),
                ssim=float(structural_similarity(x, ref, channel_axis=2, data_range=1.0)))


def validate_manifest(m):
    """Dataset provenance record required before any full-reference number is reported."""
    miss = [k for k in MANIFEST_FIELDS if not str((m or {}).get(k, "")).strip()]
    if miss:
        raise ValueError("dataset manifest is missing: " + ", ".join(miss))
    return m


def _files(d):
    return {p.stem: p for p in sorted(Path(d).iterdir()) if p.suffix.lower() in IMG_EXT}


def evaluate(raw_dir, enh_dir, ref_dir=None, manifest=None):
    """Compares raw vs enhanced images (matched by file stem). Returns a report dict; values that cannot be computed are None with a reason."""
    raw, enh = _files(raw_dir), _files(enh_dir)
    ref = _files(ref_dir) if ref_dir else None
    if ref is not None:
        validate_manifest(manifest)
    stems = sorted(set(raw) & set(enh))
    if not stems:
        raise ValueError("no matching file names between raw and enhanced sets")
    rows, skipped = [], dict(raw_only=sorted(set(raw) - set(enh)), enhanced_only=sorted(set(enh) - set(raw)))
    for s in stems:
        a, b = _load(raw[s]), _load(enh[s])
        row = dict(name=s, size=[a.shape[1], a.shape[0]], size_match=a.shape == b.shape,
                   raw=dict(**uiqm(a), uciqe=uciqe(a)), enhanced=dict(**uiqm(b), uciqe=uciqe(b)))
        if ref is not None:
            row["reference"] = ref[s].name if s in ref else None
            if s in ref:
                r = _load(ref[s])
                for tag, x in (("raw", a), ("enhanced", b)):
                    try:
                        row[tag].update(full_ref(x, r))
                    except ValueError as e:
                        row[tag].update(psnr=None, ssim=None, fr_error=str(e))
        rows.append(row)
    keys = ["uiqm", "uciqe"] + (["psnr", "ssim"] if ref is not None else [])
    def mean(tag, k):
        v = [r[tag][k] for r in rows if r[tag].get(k) is not None and math.isfinite(r[tag][k])]
        return float(np.mean(v)) if v else None
    summary = {t: {k: mean(t, k) for k in keys} for t in ("raw", "enhanced")}
    return dict(n_images=len(rows), full_reference=ref is not None, dataset=manifest if ref is not None else None, summary=summary,
                per_image=rows, unmatched=skipped, notes=[NOTE_NR] + ([NOTE_FR] if ref is not None else ["No paired reference supplied: PSNR/SSIM not computed (not available)."]),
                implementation="worker/enhance_eval.py (UIQM: Panetta 2016 coefficients, 8x8 blocks; UCIQE: Yang & Sowmya 2015, CIELab)")


def to_csv(rep, path):
    cols = ["uiqm", "uciqe", "psnr", "ssim"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["name", "variant"] + cols)
        for r in rep["per_image"]:
            for t in ("raw", "enhanced"):
                w.writerow([r["name"], t] + ["" if r[t].get(k) is None else r[t][k] for k in cols])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--enhanced", required=True)
    ap.add_argument("--reference"); ap.add_argument("--manifest", help="JSON with " + ", ".join(MANIFEST_FIELDS))
    ap.add_argument("--out", required=True); ap.add_argument("--csv")
    a = ap.parse_args()
    man = json.loads(Path(a.manifest).read_text()) if a.manifest else None
    rep = evaluate(a.raw, a.enhanced, a.reference, man)
    Path(a.out).write_text(json.dumps(rep, indent=1))
    if a.csv:
        to_csv(rep, a.csv)
    print(json.dumps(rep["summary"], indent=1))


if __name__ == "__main__":
    main()
