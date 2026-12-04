"""OPTIONAL consistency-preserving ablation (NOT part of E1-E4; no training; CPU only).
Hypothesis: the per-image DiffWater enhancement changes colour differently in every view, which raises the CIELab dispersion of the same 3D point
across views (measured by worker.consistency). Remedy tested here: a post-hoc, sequence-level colour calibration of the ALREADY enhanced images --
each enhanced view's per-channel Lab mean/std is mapped onto ONE shared reference (the median over views of the enhanced Lab means/stds), so every
view receives the same target colour statistics while the enhancer's structure/detail is kept. It uses only the enhanced set (no ground truth) and
changes pixels, so it is a different image set: any reconstruction experiment on it (E5 = Nerfacto/Splatfacto on these images) needs GPU time and the
user's approval and must be reported separately from E1-E4.
  python -m worker.consistency_ablation --model <sparse_dir> --raw <raw_images> --enhanced <enh_images> --out <dir>
Reports the dispersion proxy of raw / enhanced / calibrated and the PSNR/SSIM of calibrated vs enhanced (how much was changed). A proxy, one scene."""
import argparse, json
from pathlib import Path

import numpy as np
from PIL import Image
from skimage import color
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from . import consistency


def _load(p):
    with Image.open(p) as im:
        return np.asarray(im.convert("RGB"), np.float32) / 255.0


def calibrate(enh_dir, out_dir):
    files = sorted(p for p in Path(enh_dir).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    labs = [color.rgb2lab(_load(p)) for p in files]
    mu = np.array([l.reshape(-1, 3).mean(0) for l in labs]); sd = np.array([l.reshape(-1, 3).std(0) for l in labs])
    ref_mu, ref_sd = np.median(mu, 0), np.median(sd, 0)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    psnr, ssim = [], []
    for p, l, m, s in zip(files, labs, mu, sd):
        t = np.clip(color.lab2rgb((l - m) / np.maximum(s, 1e-6) * ref_sd + ref_mu), 0, 1).astype(np.float32)
        Image.fromarray((t * 255).round().astype(np.uint8)).save(out / (p.stem + ".png"))
        e = _load(p); psnr.append(peak_signal_noise_ratio(e, t, data_range=1.0)); ssim.append(structural_similarity(e, t, channel_axis=2, data_range=1.0))
    return dict(n_images=len(files), reference_lab_mean=ref_mu.tolist(), reference_lab_std=ref_sd.tolist(), per_view_lab_mean_spread=mu.std(0).tolist(),
                vs_enhanced=dict(psnr=float(np.mean(psnr)), ssim=float(np.mean(ssim))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True); ap.add_argument("--raw", required=True); ap.add_argument("--enhanced", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--max-points", type=int, default=20000)
    a = ap.parse_args()
    out = Path(a.out); cal = calibrate(a.enhanced, out / "images")
    ev = consistency.evaluate(a.model, a.raw, out / "images", max_points=a.max_points)   # raw vs calibrated
    base = consistency.evaluate(a.model, a.raw, a.enhanced, max_points=a.max_points)    # raw vs original enhanced
    rep = dict(kind="consistency_ablation_proxy", experiment="optional ablation (not E1-E4)", calibration=cal,
               dispersion=dict(raw=base["raw"], enhanced=base["enhanced"], calibrated=ev["enhanced"]),
               paired_calibrated_minus_raw=ev["paired"], paired_enhanced_minus_raw=base["paired"],
               note="Dispersion = CIELab spread of the same sparse 3D point across views (lower = more consistent). Proxy only; says nothing about reconstruction quality until E5 is trained and evaluated.")
    (out / "ablation.json").write_text(json.dumps(rep, indent=1)); print(json.dumps(dict(calibration=cal["vs_enhanced"], dispersion=rep["dispersion"]), indent=1))


if __name__ == "__main__":
    main()
