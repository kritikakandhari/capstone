"""Multi-view colour-consistency evaluation (RQ2) from a COLMAP model and an image set: raw vs enhanced.
For each triangulated 3D point seen in >=2 views we sample the image colour at every COLMAP observation (3x3..5x5 mean) and measure how much the
colour of the SAME 3D point varies between views (dispersion in CIELab: full dE and chromaticity-only a*b*). Lower = more view-consistent.
Camera poses are the shared raw-image COLMAP model for both sets, so only appearance differs. No depth or rendering is needed.
LIMITATIONS (also written to every report): (1) only sparse, textured keypoints are covered, not the whole image or hallucinated texture elsewhere;
(2) real colour of an underwater point legitimately changes with distance/viewing angle (backscatter, attenuation), so non-zero dispersion is not
an error and a LOWER value on enhanced images does not by itself prove better quality (an enhancer that flattens colour would also score lower);
(3) it is an appearance-consistency proxy, not the spec's dense depth-warp photometric error, which needs rendered depth from a trained
model (GPU; see worker/render_depth.py); (4) no significance claim: we report the paired mean difference with a seeded bootstrap interval over points,
which ignores correlation between points in the same view.
CLI: python -m worker.consistency --model <dir with cameras.txt images.txt> --raw DIR [--enhanced DIR] --out report.json"""
import argparse, json
from pathlib import Path

import numpy as np
from PIL import Image

LIMITS = [
    "Sparse COLMAP keypoints only (textured regions); hallucinated or inconsistent texture elsewhere is not measured.",
    "True underwater colour varies with distance and viewing angle, so dispersion > 0 is expected and lower is not automatically better (colour flattening also lowers it).",
    "Appearance-consistency proxy, not the dense depth-warp photometric error of the spec (needs rendered depth from trained NeRF/3DGS on a GPU).",
    "Shared raw-image COLMAP poses are used for both sets; paired bootstrap interval ignores correlation between points, so it is descriptive, not a significance test.",
]


def read_observations(model_dir):
    """-> cams {id:(w,h)}, imgs [{name, camera_id, obs:[(x,y,point3d_id)]}] from COLMAP TXT images.txt/cameras.txt."""
    d = Path(model_dir)
    cams = {}
    for ln in (d / "cameras.txt").read_text().splitlines():
        if ln and not ln.startswith("#"):
            t = ln.split(); cams[int(t[0])] = (int(t[2]), int(t[3]))
    lines = [l for l in (d / "images.txt").read_text().splitlines() if not l.startswith("#")]
    imgs = []
    for a, b in zip(lines[0::2], lines[1::2]):
        t = a.split(); v = b.split()
        obs = [(float(v[i]), float(v[i + 1]), int(v[i + 2])) for i in range(0, len(v) - 2, 3) if int(v[i + 2]) >= 0]
        imgs.append(dict(name=t[9], camera_id=int(t[8]), obs=obs))
    return cams, imgs


def _find(dir_, name):
    stem = Path(name).stem
    for p in Path(dir_).iterdir():
        if p.stem == stem and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
            return p
    return None


def sample_colours(model, img_dir, radius=2, max_points=20000, seed=0):
    """-> (pid_idx array, rgb01 (N,3), meta) for the observations of sampled points with track >= 2 views present in img_dir."""
    cams, imgs = model
    cnt = {}
    for im in imgs:
        for _, _, p in im["obs"]:
            cnt[p] = cnt.get(p, 0) + 1
    ok = sorted(p for p, c in cnt.items() if c >= 2)
    rng = np.random.default_rng(seed)
    keep = set(rng.permutation(ok)[:max_points].tolist()) if len(ok) > max_points else set(ok)
    P, C, missing = [], [], []
    for im in imgs:
        f = _find(img_dir, im["name"])
        if f is None:
            missing.append(im["name"]); continue
        with Image.open(f) as pil:
            a = np.asarray(pil.convert("RGB"), np.float32) / 255.0
        w, h = cams[im["camera_id"]]
        sx, sy = a.shape[1] / w, a.shape[0] / h
        if abs(sx - sy) > 0.02 * max(sx, sy):
            raise ValueError(f"{im['name']}: image aspect differs from the COLMAP camera ({a.shape[1]}x{a.shape[0]} vs {w}x{h})")
        for x, y, p in im["obs"]:
            if p not in keep:
                continue
            cx, cy = int(round(x * sx)), int(round(y * sy))
            if radius <= cx < a.shape[1] - radius and radius <= cy < a.shape[0] - radius:
                P.append(p); C.append(a[cy - radius:cy + radius + 1, cx - radius:cx + radius + 1].reshape(-1, 3).mean(0))
    return np.asarray(P), np.asarray(C, np.float32).reshape(-1, 3), dict(missing_images=missing, n_images=len(imgs) - len(missing))


def dispersion(pids, rgb):
    """Per-point colour dispersion in CIELab over views. Returns (point_ids, dE_disp, ab_disp, n_views) for points with >=2 samples."""
    from skimage.color import rgb2lab
    lab = rgb2lab(np.clip(rgb, 0, 1).reshape(-1, 1, 3)).reshape(-1, 3)
    u, inv, n = np.unique(pids, return_inverse=True, return_counts=True)
    out = []
    for cols in ((0, 1, 2), (1, 2)):
        x = lab[:, cols]
        mean = np.zeros((len(u), len(cols))); np.add.at(mean, inv, x); mean /= n[:, None]
        var = np.zeros(len(u)); np.add.at(var, inv, ((x - mean[inv]) ** 2).sum(1)); var /= n
        out.append(np.sqrt(var))
    keep = n >= 2
    return u[keep], out[0][keep], out[1][keep], n[keep]


def _boot(d, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def evaluate(model_dir, raw_dir, enh_dir=None, radius=2, max_points=20000, seed=0):
    model = read_observations(model_dir)
    pr, cr, mr = sample_colours(model, raw_dir, radius, max_points, seed)
    if len(pr) == 0:
        raise ValueError("no observations could be sampled (image names do not match the COLMAP model?)")
    ids, de_r, ab_r, nv = dispersion(pr, cr)
    rep = dict(n_points=int(len(ids)), n_observations=int(nv.sum()), mean_views_per_point=float(nv.mean()), patch=f"{2 * radius + 1}x{2 * radius + 1} mean", seed=seed,
               raw=dict(mean_dE=float(de_r.mean()), median_dE=float(np.median(de_r)), mean_ab=float(ab_r.mean()), median_ab=float(np.median(ab_r))),
               enhanced=None, paired=None, input_info=mr, limitations=LIMITS, kind="appearance_consistency_proxy")
    if enh_dir is not None:
        pe, ce, me = sample_colours(model, enh_dir, radius, max_points, seed)
        if len(pe) != len(pr) or not np.array_equal(pe, pr):
            raise ValueError("raw and enhanced sets do not cover identical observations (missing/renamed/aspect-mismatched images)")
        _, de_e, ab_e, _ = dispersion(pe, ce)
        rep["enhanced"] = dict(mean_dE=float(de_e.mean()), median_dE=float(np.median(de_e)), mean_ab=float(ab_e.mean()), median_ab=float(np.median(ab_e)))
        rep["paired"] = {k: dict(mean_diff_enh_minus_raw=float((e - r).mean()), ci95_bootstrap=_boot(e - r, seed=seed), frac_points_enhanced_lower=float((e < r).mean()))
                         for k, e, r in (("dE", de_e, de_r), ("ab", ab_e, ab_r))}
        rep["input_info_enhanced"] = me
    return rep



def global_affine_control(model_dir, raw_dir, enh_dir, tmp_dir, radius=2, max_points=20000, seed=0, sample_px=200000):
    """CONTROL for the scale effect: dispersion in CIELab grows when an enhancer brightens/saturates every view by the same recipe, even if it is perfectly
    view-consistent. Fit ONE affine colour map (3x3 + bias, shared by all images) raw -> enhanced from pixels sampled over all views, apply it to the raw
    images, and measure dispersion of THAT set. Enhanced dispersion above this control is evidence of per-view (inconsistent) colour changes beyond a global recipe."""
    rng = np.random.default_rng(seed)
    X, Y, files = [], [], []
    for p in sorted(Path(raw_dir).iterdir()):
        q = _find(enh_dir, p.name)
        if q is None or p.suffix.lower() not in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
            continue
        with Image.open(p) as a, Image.open(q) as b:
            a, b = np.asarray(a.convert("RGB"), np.float32) / 255.0, np.asarray(b.convert("RGB"), np.float32) / 255.0
        if a.shape != b.shape:
            raise ValueError(f"{p.name}: raw/enhanced size differ")
        i = rng.integers(0, a.shape[0] * a.shape[1], max(1, sample_px // 29))
        X.append(a.reshape(-1, 3)[i]); Y.append(b.reshape(-1, 3)[i]); files.append((p, a))
    X, Y = np.concatenate(X), np.concatenate(Y)
    W, *_ = np.linalg.lstsq(np.concatenate([X, np.ones((len(X), 1), np.float32)], 1), Y, rcond=None)
    out = Path(tmp_dir); out.mkdir(parents=True, exist_ok=True)
    for p, a in files:
        t = np.clip(np.concatenate([a.reshape(-1, 3), np.ones((a.shape[0] * a.shape[1], 1), np.float32)], 1) @ W, 0, 1).reshape(a.shape)
        Image.fromarray((t * 255).round().astype(np.uint8)).save(out / (p.stem + ".png"))
    rep = evaluate(model_dir, out, None, radius, max_points, seed)
    rep["control"] = "single global affine colour map raw->enhanced applied to the raw images (no per-view variation)"
    rep["affine_matrix"] = W.tolist()
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--raw", required=True); ap.add_argument("--enhanced"); ap.add_argument("--out", required=True)
    ap.add_argument("--max-points", type=int, default=20000); ap.add_argument("--control-dir", help="also run the global-affine control (writes its images here)")
    a = ap.parse_args()
    rep = evaluate(a.model, a.raw, a.enhanced, max_points=a.max_points)
    if a.control_dir and a.enhanced:
        rep["global_affine_control"] = global_affine_control(a.model, a.raw, a.enhanced, a.control_dir, max_points=a.max_points)
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("n_points", "raw", "enhanced", "paired")}, indent=1))
    if "global_affine_control" in rep:
        print("global-affine control (no per-view variation):", json.dumps(rep["global_affine_control"]["raw"]))


if __name__ == "__main__":
    main()
