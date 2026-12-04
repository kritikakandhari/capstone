"""Independent OFFLINE re-evaluation of the imported held-out renders (CPU, no GPU, no retraining).
For each of E2/E3/E4: reads renders.zip, builds references from images.zip (originals) and enhanced_aligned.zip (E2/E4 own domain) at the render size
(PIL Lanczos), and computes PSNR/SSIM
  - vs own-domain reference (should reproduce the stored own_gt within 8-bit/resampling error  -> verification of the stored numbers),
  - vs the ORIGINAL photos (should reproduce stored original_gt),
  - vs the ORIGINAL photos after a per-image affine colour fit render -> reference (3x3 matrix + bias, least squares): 'colour-corrected'.
Why: enhanced images differ from originals by a large global colour/brightness shift (see 'ref_shift'), so PSNR against originals mostly measures that shift, not 3D
quality. Colour-corrected metrics remove global colour while keeping structure/blur/geometry errors; they are EXPLORATORY and favour no domain.
LPIPS is not recomputed here (needs the AlexNet weights); stored LPIPS is left as is.  Output: JSON (historical stored metrics are never overwritten)."""
import argparse, io, json, zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="runs/colab/_extracted"); ap.add_argument("--colab", default="runs/colab"); ap.add_argument("--out", default="runs/p7/reeval_renders.json")
a = ap.parse_args(); src, colab = Path(a.src), Path(a.colab)


def zimgs(path, size=None):
    z = zipfile.ZipFile(path)
    return {Path(n).stem: z.read(n) for n in z.namelist() if n.lower().endswith(".png")}


def load(b, size=None):
    im = Image.open(io.BytesIO(b)).convert("RGB")
    if size and im.size != size:
        im = im.resize(size, Image.LANCZOS)
    return np.asarray(im, np.float32) / 255.0


def psnr(x, y):
    m = float(((x - y) ** 2).mean()); return float("inf") if m == 0 else -10 * np.log10(m)


def ssim(x, y):
    return float(structural_similarity(x, y, channel_axis=2, data_range=1.0))


def affine_fit(x, y):
    A = np.concatenate([x.reshape(-1, 3), np.ones((x.shape[0] * x.shape[1], 1), np.float32)], 1)
    W, *_ = np.linalg.lstsq(A, y.reshape(-1, 3), rcond=None)
    return np.clip((A @ W).reshape(x.shape), 0, 1)


orig, enh = zimgs(colab / "images.zip"), (zimgs(colab / "enhanced_aligned.zip") if (colab / "enhanced_aligned.zip").exists() else {})
out = dict(note=__doc__.split("\n")[0], references="PIL Lanczos at render size from images.zip / enhanced_aligned.zip", experiments={})
for e in ("E1", "E2", "E3", "E4"):
    d = src / f"{e}_complete_backup" / e
    if not (d / "renders.zip").exists():
        out["experiments"][e] = dict(status="no renders in backup: cannot re-evaluate"); continue
    stored = json.loads((d / "metrics.json").read_text())
    rz = zipfile.ZipFile(d / "renders.zip"); rn = {Path(n).stem: n for n in rz.namelist() if n.lower().endswith(".png")}
    rows = []
    for p in stored["per_image"]:
        stem = Path(p["name"]).stem; r = load(rz.read(rn[stem])); size = (r.shape[1], r.shape[0]); o = load(orig[stem + ""] if stem in orig else orig[p["name"]], size)
        own = load(enh[stem], size) if e in ("E2", "E4") else o
        row = dict(name=p["name"], own=dict(psnr=psnr(r, own), ssim=ssim(r, own)), original=dict(psnr=psnr(r, o), ssim=ssim(r, o)),
                   original_colour_corrected=dict(psnr=psnr(affine_fit(r, o), o), ssim=ssim(affine_fit(r, o), o)),
                   own_colour_corrected=dict(psnr=psnr(affine_fit(r, own), own), ssim=ssim(affine_fit(r, own), own)),
                   ref_shift=dict(psnr_enh_vs_orig=psnr(own, o), mean_rgb_shift=[float(v) for v in (own - o).mean((0, 1))]),
                   stored=dict(own_gt=p["own_gt"], original_gt=p["original_gt"]))
        rows.append(row)
    mean = lambda k, m: float(np.mean([r[k][m] for r in rows]))
    out["experiments"][e] = dict(n_views=len(rows), per_image=rows,
        mean={k: {"psnr": mean(k, "psnr"), "ssim": mean(k, "ssim")} for k in ("own", "original", "original_colour_corrected", "own_colour_corrected")},
        stored_mean=dict(own_gt=stored["mean"]["own_gt"], original_gt=stored["mean"]["original_gt"]),
        max_abs_diff_vs_stored=dict(own_psnr=max(abs(r["own"]["psnr"] - r["stored"]["own_gt"]["psnr"]) for r in rows), original_psnr=max(abs(r["original"]["psnr"] - r["stored"]["original_gt"]["psnr"]) for r in rows),
                                    own_ssim=max(abs(r["own"]["ssim"] - r["stored"]["own_gt"]["ssim"]) for r in rows), original_ssim=max(abs(r["original"]["ssim"] - r["stored"]["original_gt"]["ssim"]) for r in rows)))
    s = out["experiments"][e]
    print(f"{e}: own PSNR/SSIM {s['mean']['own']['psnr']:.2f}/{s['mean']['own']['ssim']:.3f} (stored {s['stored_mean']['own_gt']['psnr']:.2f}/{s['stored_mean']['own_gt']['ssim']:.3f}) | vs original {s['mean']['original']['psnr']:.2f}/{s['mean']['original']['ssim']:.3f} (stored {s['stored_mean']['original_gt']['psnr']:.2f}/{s['stored_mean']['original_gt']['ssim']:.3f}) | colour-corrected vs original {s['mean']['original_colour_corrected']['psnr']:.2f}/{s['mean']['original_colour_corrected']['ssim']:.3f} | max |dPSNR| vs stored own/orig {s['max_abs_diff_vs_stored']['own_psnr']:.3f}/{s['max_abs_diff_vs_stored']['original_psnr']:.3f}")
Path(a.out).write_text(json.dumps(out, indent=1))
