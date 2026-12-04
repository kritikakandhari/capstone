"""Controlled restoration benchmark with GENUINE references: clean public-domain/CC underwater photos are degraded by documented, seeded recipes
(SYNTHETIC degradations: the clean photo is the reference, so PSNR/SSIM/LPIPS are valid full-reference scores *for those synthetic degradations*;
they do not prove performance on real turbid water). No-reference proxies (UIQM/UCIQE/sharpness) are reported separately and labelled.
Stages (all deterministic):
  make      clean images (max side 256) -> degraded set + manifest
  diffwater GPU: DiffWater 256x256 output of every selected degraded image for each preprocessing variant (official/legacy), cached as PNG
  eval      every arm vs the clean reference -> bench.json / bench.csv / montages. DiffWater arms appear only for cases that have a cached output.
Arms: input (degraded) | three_c (the official CPU colour-channel compensation alone) | detail (Real-ESRGAN x4plus, scale 1, CPU) |
      dw_legacy_aligned | dw_official_aligned | dw_official_standard | dw_official_advanced   (the dw_* arms need the GPU stage).
Usage: python -m worker.restore_bench make --clean DIR --out OUT | diffwater --out OUT [--cases a,b] | eval --out OUT"""
import argparse, csv, json, sys, time, zlib
from pathlib import Path

import numpy as np
from PIL import Image

MAXSIDE = 256
ROOT = Path(__file__).resolve().parents[1]


def _f(im): return np.asarray(im.convert("RGB"), np.float32) / 255.0
def _u(a): return Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8))


def d_cast(x, rng):      # exponential attenuation per channel over a uniform 3 m path (red lost fastest) + blue-green veil
    t = np.exp(-np.array([0.55, 0.14, 0.06], np.float32) * 3.0); B = np.array([0.05, 0.35, 0.45], np.float32)
    return x * t + B * (1 - t)
def d_haze(x, rng):      # turbidity: I = J*t + A*(1-t), t = 0.55, A = greenish veil
    return x * 0.55 + np.array([0.30, 0.50, 0.50], np.float32) * 0.45
def d_lowcon(x, rng):    return 0.5 + (x - x.mean()) * 0.4
def d_noise(x, rng):     return x + rng.normal(0, 0.05, x.shape).astype(np.float32)
def d_blur(x, rng):
    import cv2; return cv2.GaussianBlur(x, (0, 0), 2.0)
def d_lowlight(x, rng):  return np.clip(x, 0, 1) ** 2.0 * 0.35 + rng.normal(0, 0.015, x.shape).astype(np.float32)
def d_turbid_cast(x, rng): return d_haze(d_cast(x, rng), rng)
def d_blur_noise(x, rng):
    import cv2; return cv2.GaussianBlur(x, (0, 0), 1.5) + rng.normal(0, 0.03, x.shape).astype(np.float32)
DEGRADATIONS = dict(cast=d_cast, haze=d_haze, lowcontrast=d_lowcon, noise=d_noise, blur=d_blur, lowlight=d_lowlight, turbid_cast=d_turbid_cast, blur_noise=d_blur_noise)
GPU_DEGRADATIONS = ("turbid_cast", "blur_noise")   # DiffWater costs ~5 min/image on a T4, so the GPU arms use two representative degradations


def make(clean_dir, out):
    out = Path(out); (out / "clean").mkdir(parents=True, exist_ok=True); (out / "degraded").mkdir(exist_ok=True)
    cases = []
    for p in sorted(Path(clean_dir).iterdir()):
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png"): continue
        im = Image.open(p).convert("RGB"); f = MAXSIDE / max(im.size); im = im.resize((round(im.width * f), round(im.height * f)), Image.LANCZOS)
        stem = "".join(c if c.isalnum() else "_" for c in p.stem)[:24]; im.save(out / "clean" / f"{stem}.png")
        for k, fn in DEGRADATIONS.items():
            rng = np.random.default_rng(zlib.crc32(f"{stem}|{k}".encode()))
            name = f"{stem}__{k}"; _u(fn(_f(im), rng)).save(out / "degraded" / f"{name}.png")
            cases.append(dict(case=name, clean=f"{stem}.png", degradation=k, gpu_arm=k in GPU_DEGRADATIONS))
    (out / "manifest.json").write_text(json.dumps(dict(note="SYNTHETIC degradations of clean photos; recipes in worker/restore_bench.py", max_side=MAXSIDE, cases=cases), indent=1))
    print(len(cases), "cases ->", out)


def diffwater_stage(out, cases=None, variants=("official", "legacy"), seed=0):
    from .engine import DiffWaterEngine
    out = Path(out); man = json.loads((out / "manifest.json").read_text()); cache = out / "dw_cache"; cache.mkdir(exist_ok=True)
    want = [c["case"] for c in man["cases"] if (c["gpu_arm"] if cases is None else c["case"] in cases)]
    for v in variants:
        eng = DiffWaterEngine(preprocess=v); eng.load()
        for name in want:
            dst = cache / f"{name}__{v}.png"
            if dst.exists(): continue
            img = Image.open(out / "degraded" / f"{name}.png")
            t0 = time.time(); e, meta = eng.enhance(img, seed=seed); e.save(dst)
            (cache / f"{name}__{v}.json").write_text(json.dumps(meta)); print(f"{name} [{v}] {time.time() - t0:.0f}s on {meta.get('gpu') or meta['device']}", flush=True)


def evaluate(out, limit_detail=None):
    import lpips, torch
    from skimage.metrics import peak_signal_noise_ratio as PSNR, structural_similarity as SSIM
    from . import restore
    from .enhance_eval import uciqe, uiqm
    sys.path.insert(0, str(ROOT / "third_party/DiffWater/DiffWater")); from model.ColorChannelCompensation import three_c
    out = Path(out); man = json.loads((out / "manifest.json").read_text()); cache = out / "dw_cache"
    lp = lpips.LPIPS(net="alex", verbose=False).eval(); t = lambda a: torch.from_numpy(a).permute(2, 0, 1)[None] * 2 - 1
    import cv2
    sharp = lambda a: float(cv2.Laplacian(cv2.cvtColor((a * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())
    rows = []; (out / "arms").mkdir(exist_ok=True)
    for c in man["cases"]:
        ref = _f(Image.open(out / "clean" / c["clean"])); deg_im = Image.open(out / "degraded" / f"{c['case']}.png"); deg = _f(deg_im)
        arms = {"input": (deg, 0.0), "three_c": (np.clip(three_c(deg), 0, 1).astype(np.float32), 0.0)}
        if limit_detail is None or len(rows) < limit_detail:
            d, info = restore.detail_restore(deg_im, 1); arms["detail"] = (_f(d), info["seconds"])
        for v in ("legacy", "official"):
            f = cache / f"{c['case']}__{v}.png"
            if not f.exists(): continue
            e256 = Image.open(f); sec = json.loads((cache / f"{c['case']}__{v}.json").read_text()).get("inference_s")
            arms[f"dw_{v}_aligned"] = (_f(restore.compose(deg_im, e256, "aligned")[0]), sec)
            if v == "official":
                arms["dw_official_standard"] = (_f(e256.resize(deg_im.size, Image.BICUBIC)), sec)
                if "detail" in arms: arms["dw_official_advanced"] = (_f(restore.compose(deg_im, e256, "advanced")[0]), sec + arms["detail"][1])
        for arm, (img, secs) in arms.items():
            with torch.no_grad(): l = float(lp(t(img), t(ref)))
            rows.append(dict(case=c["case"], degradation=c["degradation"], arm=arm, psnr=PSNR(ref, img, data_range=1.0), ssim=SSIM(ref, img, channel_axis=2, data_range=1.0), lpips=l,
                             uiqm=uiqm(img)["uiqm"], uciqe=uciqe(img), sharpness=sharp(img), seconds=secs))
        row = np.concatenate([ref] + [a[0] for a in arms.values()], 1); _u(row).save(out / "arms" / f"{c['case']}.png")
    (out / "bench.json").write_text(json.dumps(dict(kind="synthetic_degradation_full_reference", rows=rows, arms_order=list(dict.fromkeys(r["arm"] for r in rows)),
                                                    note="montage per case: [clean | " + " | ".join(dict.fromkeys(r["arm"] for r in rows)) + "]"), indent=1, default=float))
    with open(out / "bench.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summ = {}
    for r in rows: summ.setdefault((r["arm"]), []).append(r)
    print(f"{'arm':22s} n   PSNR   SSIM  LPIPS  UIQM  UCIQE sharp")
    for a, rs in summ.items():
        m = lambda k: np.mean([x[k] for x in rs]); print(f"{a:22s} {len(rs):<3d} {m('psnr'):6.2f} {m('ssim'):.3f} {m('lpips'):.3f} {m('uiqm'):5.2f} {m('uciqe'):.3f} {m('sharpness'):7.1f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["make", "diffwater", "eval"]); ap.add_argument("--clean"); ap.add_argument("--out", required=True); ap.add_argument("--cases")
    a = ap.parse_args()
    if a.stage == "make": make(a.clean, a.out)
    elif a.stage == "diffwater": diffwater_stage(a.out, a.cases.split(",") if a.cases else None)
    else: evaluate(a.out)


if __name__ == "__main__":
    main()
