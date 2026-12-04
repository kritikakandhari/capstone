"""Runs INSIDE the Nerfstudio environment (python -m worker.ns_eval_script ...). Renders every held-out view from a trained
checkpoint and computes PSNR/SSIM/LPIPS against two references:
  own_gt      the held-out images of the dataset the model was trained on (enhanced images for E2/E4)
  original_gt the corresponding ORIGINAL photos (the only reference that is comparable between raw and enhanced runs)
Nothing is computed unless a real checkpoint exists."""
import argparse, json, sys, zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def psnr(a, b):
    mse = float(np.mean((a - b) ** 2))
    return float("inf") if mse == 0 else float(-10 * np.log10(mse))


def affine_colour_fit(x, y):
    """Least-squares 3x3 + bias colour map fitted per image so that x ~ y, clipped to [0,1]. Removes GLOBAL colour/brightness differences only
    (the enhancement changes these a lot), keeping structure/blur/geometry errors. Exploratory cross-domain metric; symmetric for raw and enhanced."""
    A = np.concatenate([x.reshape(-1, 3), np.ones((x.shape[0] * x.shape[1], 1), np.float32)], 1)
    W, *_ = np.linalg.lstsq(A, y.reshape(-1, 3), rcond=None)
    return np.clip((A @ W).reshape(x.shape), 0, 1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--originals", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from . import trusted_ckpt
    trusted_ckpt.install()  # scoped: only manifest-verified local checkpoints load with weights_only=False
    from nerfstudio.utils.eval_utils import eval_setup
    from skimage.metrics import structural_similarity
    out = Path(a.out); (out / "renders").mkdir(parents=True, exist_ok=True)
    config, pipeline, ckpt, step = eval_setup(Path(a.config), test_mode="test")
    pipeline.eval()
    ds = pipeline.datamanager.eval_dataset
    lp = None
    lp_err = None
    try:
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
        lp = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(pipeline.device)
    except Exception as e:  # report, never fake
        lp_err = f"{type(e).__name__}: {e}"

    def lpips_val(x, y):
        if lp is None:
            return None
        t = lambda v: torch.from_numpy(v).permute(2, 0, 1)[None].float().to(pipeline.device)
        with torch.no_grad():
            return float(lp(t(x), t(y)))

    rows = []
    for i in range(len(ds)):
        name = Path(ds.image_filenames[i]).name
        cam = ds.cameras[i:i + 1].to(pipeline.device)
        with torch.no_grad():
            rgb = pipeline.model.get_outputs_for_camera(cam)["rgb"].clamp(0, 1).cpu().numpy().astype(np.float32)
        Image.fromarray((rgb * 255).round().astype(np.uint8)).save(out / "renders" / (Path(name).stem + ".png"))
        gt = ds[i]["image"]
        gt = (gt.float() / 255.0 if gt.dtype == torch.uint8 else gt.float()).cpu().numpy()[..., :3]
        with Image.open(Path(a.originals) / name) as o:
            o = o.convert("RGB").resize((rgb.shape[1], rgb.shape[0]), Image.LANCZOS)
        orig = np.asarray(o, dtype=np.float32) / 255.0
        row = dict(name=name, render_size=[rgb.shape[1], rgb.shape[0]])
        for tag, ref, img in (("own_gt", gt, rgb), ("original_gt", orig, rgb), ("original_cc", orig, affine_colour_fit(rgb, orig))):
            row[tag] = dict(psnr=psnr(img, ref), ssim=float(structural_similarity(img, ref, channel_axis=2, data_range=1.0)),
                            lpips=lpips_val(img, ref))
        rows.append(row)
    def mean(tag, k):
        v = [r[tag][k] for r in rows if r[tag][k] is not None]
        return float(np.mean(v)) if v else None
    res = dict(checkpoint_step=int(step), n_eval_views=len(rows), eval_names=[r["name"] for r in rows], per_image=rows,
               lpips_error=lp_err, lpips_net="alex (torchmetrics, normalize=True)",
               mean={t: {k: mean(t, k) for k in ("psnr", "ssim", "lpips")} for t in ("own_gt", "original_gt", "original_cc")},
               note="own_gt = held-out images of the training dataset (enhanced for E2/E4). original_gt = original photos. original_cc = renders colour-corrected per image (3x3+bias fit to the original), exploratory: removes global colour shifts. "
                    "original_gt mixes 3D quality with the enhancement colour shift (enhanced images differ from originals by ~12.7 dB PSNR on the held-out views): do not read it as reconstruction quality across domains. Held-out views were never used for training.")
    (out / "metrics.json").write_text(json.dumps(res, indent=1))
    with zipfile.ZipFile(out / "renders.zip", "w", zipfile.ZIP_STORED) as z:
        for f in sorted((out / "renders").iterdir()):
            z.write(f, f"renders/{f.name}")
    print("EVAL_DONE", len(rows))


if __name__ == "__main__":
    main()
