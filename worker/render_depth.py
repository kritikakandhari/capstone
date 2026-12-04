"""Rendered-depth extraction from a trained Nerfacto/Splatfacto checkpoint (RUNS IN THE NERFSTUDIO GPU ENV, e.g. Kaggle):
    python -m worker.render_depth --config <config.yml> --out <dir> [--split eval|train]
Writes per-view float32 .npy depth in NERFSTUDIO SCENE UNITS (COLMAP scale is arbitrary: NOT metres), a turbo colour PNG, and depth_report.json.
STATUS: written for subsequent GPU execution; NOT yet run against a real checkpoint. Pure helpers below are unit-tested on CPU."""
import argparse, json
from pathlib import Path

import numpy as np
from PIL import Image

UNITS_NOTE = "Rendered depth is in Nerfstudio scene units derived from the COLMAP model; the scale is arbitrary, so this is NOT metric depth."


def save_depth(out, stem, depth, lo=None, hi=None):
    """depth: HxW (or HxWx1) float array. Writes <stem>__rendered_depth.npy and __color.png (shared lo/hi keeps views comparable)."""
    d = np.asarray(depth, np.float32)
    d = d[..., 0] if d.ndim == 3 else d
    if d.ndim != 2 or not np.isfinite(d).any():
        raise ValueError("depth render is empty or not 2-D")
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{stem}__rendered_depth.npy", d)
    f = d[np.isfinite(d)]
    lo = float(np.percentile(f, 2)) if lo is None else lo
    hi = float(np.percentile(f, 98)) if hi is None else hi
    n = np.clip((np.nan_to_num(d, nan=hi) - lo) / max(hi - lo, 1e-9), 0, 1)
    from .depth import colorize  # turbo, near = warm (rendered depth is distance, so invert)
    colorize((1 - n).astype(np.float32)).save(out / f"{stem}__rendered_depth_color.png")
    return dict(name=stem, shape=list(d.shape), min=float(f.min()), max=float(f.max()), color_range=[lo, hi])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--out", required=True); ap.add_argument("--split", default="eval", choices=["eval", "train"])
    a = ap.parse_args()
    import torch
    from . import trusted_ckpt
    trusted_ckpt.install()
    from nerfstudio.utils.eval_utils import eval_setup
    config, pipeline, ckpt, step = eval_setup(Path(a.config), test_mode="test")
    pipeline.eval()
    ds = pipeline.datamanager.eval_dataset if a.split == "eval" else pipeline.datamanager.train_dataset
    items = []
    for i in range(len(ds)):
        cam = ds.cameras[i:i + 1].to(pipeline.device)
        with torch.no_grad():
            o = pipeline.model.get_outputs_for_camera(cam)
        if "depth" not in o:
            raise SystemExit("model outputs have no 'depth' entry; cannot extract rendered depth")
        items.append(save_depth(a.out, Path(ds.image_filenames[i]).stem, o["depth"].float().cpu().numpy()))
    tf = Path(a.config).parent / "dataparser_transforms.json"   # scene scale: needed to convert scene units back to COLMAP units (worker/depth_warp.py)
    if tf.exists():
        Path(a.out, "dataparser_transforms.json").write_text(tf.read_text())
    Path(a.out, "depth_report.json").write_text(json.dumps(dict(config=str(a.config), checkpoint_step=int(step), split=a.split, units="nerfstudio scene units (not metres)",
                                                               note=UNITS_NOTE, n_views=len(items), items=items), indent=1))
    print("RENDER_DEPTH_DONE", len(items))


if __name__ == "__main__":
    main()
