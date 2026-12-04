"""DENSE multi-view depth-warp consistency (spec RQ2): warp source view j into target view i using the COLMAP poses and the RENDERED depth of view i
(from worker/render_depth.py), then measure photometric error over co-visible pixels. Run it on the raw and the enhanced image set with the SAME poses and
the SAME depth: any difference is then due to image appearance (colour / hallucinated detail varying between views), not geometry.
Reported per set: mean |warped - target| (RGB, 0-1) and the same after a per-pair affine colour fit (removes global colour/brightness differences, keeping
structural / detail inconsistency). Pixels are co-visible when they land inside the source image, have positive depth and (if the source view also has rendered
depth) pass an occlusion check |z_proj - z_j| < tol*z_proj.
STATUS: validated on a SYNTHETIC textured plane (known answer, wrong-depth control, ray-vs-z conversion, radial distortion). NOT yet run on real rendered depth.
Depth units: Nerfstudio scene units. They are converted with dataparser_transforms.json `scale` (depth_colmap = depth / scale; rotation preserves length).
`--depth-kind ray` = distance along the (normalised) ray (Nerfacto expected depth), `z` = camera-axis depth (gsplat). CHECK this against your render before trusting numbers.
CLI: python -m worker.depth_warp --model sparse_txt_dir --images DIR --depth DIR --transforms dataparser_transforms.json --depth-kind ray|z --out report.json [--k-neighbours 3]"""
import argparse, json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import sfm

LIMITS = ["Depends on the rendered depth being right (smoke-run depth is poor); errors in depth show up as photometric error for BOTH image sets, so only the raw-vs-enhanced difference is interpretable.",
          "View-dependent lighting/backscatter changes real colour between views: absolute error is not zero for raw images either.",
          "Few target views (held-out only) and few neighbours: descriptive numbers, not a significance test.",
          "Radial distortion handled for SIMPLE_RADIAL only; images are compared at the rendered-depth resolution."]


def _cam(cams, cid, w, h):
    c = cams[cid]; p = c["params"]
    assert c["model"] in ("SIMPLE_RADIAL", "PINHOLE", "SIMPLE_PINHOLE"), c["model"]
    sx, sy = w / c["width"], h / c["height"]
    if c["model"] == "PINHOLE":
        return dict(fx=p[0] * sx, fy=p[1] * sy, cx=p[2] * sx, cy=p[3] * sy, k=0.0)
    return dict(fx=p[0] * sx, fy=p[0] * sy, cx=p[1] * sx, cy=p[2] * sy, k=(p[3] if c["model"] == "SIMPLE_RADIAL" else 0.0))


def distort(xn, yn, k):
    r2 = xn * xn + yn * yn; f = 1 + k * r2
    return xn * f, yn * f


def undistort(xd, yd, k, it=8):
    xn, yn = xd.copy(), yd.copy()
    for _ in range(it):
        r2 = xn * xn + yn * yn; f = 1 + k * r2
        xn, yn = xd / f, yd / f
    return xn, yn


def warp_pair(img_src, depth_t, cam_t, cam_s, w2c_t, w2c_s, depth_kind="z", depth_s=None, occl_tol=0.05):
    """img_src: HxWx3 float source image; depth_t: HxW depth of the TARGET in COLMAP units. Returns (warped HxWx3, valid mask HxW)."""
    h, w = depth_t.shape
    v, u = np.mgrid[0:h, 0:w].astype(np.float64); u += 0.5; v += 0.5   # pixel centres (COLMAP convention: centre of first pixel = 0.5)
    xn, yn = undistort((u - cam_t["cx"]) / cam_t["fx"], (v - cam_t["cy"]) / cam_t["fy"], cam_t["k"])
    z = depth_t / np.sqrt(xn * xn + yn * yn + 1) if depth_kind == "ray" else depth_t
    Pc = np.stack([xn * z, yn * z, z], -1)                                # points in target camera frame
    Pw = (Pc - w2c_t[:3, 3]) @ w2c_t[:3, :3]                              # R^T (P - t)
    Ps = Pw @ w2c_s[:3, :3].T + w2c_s[:3, 3]
    zs = Ps[..., 2]
    ok = (zs > 1e-6) & np.isfinite(zs) & (depth_t > 0) & np.isfinite(depth_t)
    xs, ys = Ps[..., 0] / np.where(ok, zs, 1), Ps[..., 1] / np.where(ok, zs, 1)
    xd, yd = distort(xs, ys, cam_s["k"])
    us, vs = xd * cam_s["fx"] + cam_s["cx"], yd * cam_s["fy"] + cam_s["cy"]
    ok &= (us >= 0.5) & (us <= w - 0.5) & (vs >= 0.5) & (vs <= h - 0.5)
    mx, my = (us - 0.5).astype(np.float32), (vs - 0.5).astype(np.float32)
    warped = cv2.remap(img_src.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    if depth_s is not None:                                              # occlusion check against the source view's own depth
        ds = cv2.remap(depth_s.astype(np.float32), mx, my, cv2.INTER_NEAREST)
        zs_view = ds / np.sqrt(xs * xs + ys * ys + 1) if depth_kind == "ray" else ds
        ok &= np.abs(zs - zs_view) < occl_tol * zs
    return warped, ok


def _affine_residual(a, b, m):
    A = np.concatenate([a[m], np.ones((int(m.sum()), 1), np.float32)], 1)
    W, *_ = np.linalg.lstsq(A, b[m], rcond=None)
    return float(np.mean(np.abs(A @ W - b[m])))


def evaluate(model_dir, images_dir, depth_dir, scale, depth_kind="z", k_neighbours=3, min_pixels=2000):
    cams, imgs, _ = sfm.read_text_model(Path(model_dir))
    by = {Path(i["name"]).stem: i for i in imgs}
    depths = {p.name.split("__")[0]: np.load(p) for p in Path(depth_dir).glob("*__rendered_depth.npy")}
    if not depths:
        raise ValueError("no *__rendered_depth.npy files found")
    def w2c(i):
        M = np.eye(4); M[:3, :3] = np.array(sfm._qvec2rot(i["qvec_wxyz"])); M[:3, 3] = i["tvec"]; return M
    def load(stem, size):
        for p in Path(images_dir).iterdir():
            if p.stem == stem and p.suffix.lower() in (".png", ".jpg", ".jpeg"):
                im = Image.open(p).convert("RGB")
                return np.asarray(im.resize(size, Image.LANCZOS) if im.size != size else im, np.float32) / 255.0
        raise FileNotFoundError(stem)
    rows = []
    for t_stem, d in sorted(depths.items()):
        if t_stem not in by:
            continue
        ti = by[t_stem]; h, w = d.shape; dt = d.astype(np.float64) / scale
        ct = _cam(cams, ti["camera_id"], w, h); Mt = w2c(ti); img_t = load(t_stem, (w, h))
        order = sorted((i for i in imgs if i is not ti), key=lambda i: np.linalg.norm(np.array(i["center"]) - np.array(ti["center"])))[:k_neighbours]
        for sj in order:
            s_stem = Path(sj["name"]).stem
            ds = (depths[s_stem].astype(np.float64) / scale) if s_stem in depths else None
            warped, ok = warp_pair(load(s_stem, (w, h)), dt, ct, _cam(cams, sj["camera_id"], w, h), Mt, w2c(sj), depth_kind, ds)
            n = int(ok.sum())
            if n < min_pixels:
                rows.append(dict(target=t_stem, source=s_stem, n_covisible=n, l1=None, l1_colour_fit=None)); continue
            rows.append(dict(target=t_stem, source=s_stem, n_covisible=n, covisible_frac=n / ok.size, l1=float(np.mean(np.abs(warped[ok] - img_t[ok]))), l1_colour_fit=_affine_residual(warped, img_t, ok)))
    good = [r for r in rows if r["l1"] is not None]
    mean = lambda k: float(np.mean([r[k] for r in good])) if good else None
    return dict(kind="dense_depth_warp_photometric_error", n_pairs=len(rows), n_pairs_used=len(good), mean_l1=mean("l1"), mean_l1_colour_fit=mean("l1_colour_fit"),
                depth_kind=depth_kind, depth_scale=scale, per_pair=rows, limitations=LIMITS, validated_on_real_depth=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True); ap.add_argument("--images", required=True); ap.add_argument("--depth", required=True)
    ap.add_argument("--transforms", required=True); ap.add_argument("--depth-kind", choices=["ray", "z"], required=True)
    ap.add_argument("--k-neighbours", type=int, default=3); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    scale = float(json.loads(Path(a.transforms).read_text())["scale"])
    rep = evaluate(a.model, a.images, a.depth, scale, a.depth_kind, a.k_neighbours)
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("n_pairs", "n_pairs_used", "mean_l1", "mean_l1_colour_fit")}))


if __name__ == "__main__":
    main()
