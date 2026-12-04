"""Depth ACCURACY evaluation against genuine ground-truth depth (e.g. Sea-thru D1-D5 range maps). Needs a provenance manifest that states
where the GT came from; estimated depth is never accepted as GT. Runs Depth Anything V2 Small (CPU ok) on the images.
Layout: --images DIR (photos), --gt DIR (same file stems; 16/32-bit TIFF/PNG scaled by --scale to metres, or .npy in metres).
CLI: python -m worker.depth_gt_eval --images I --gt G --scale 0.001 --manifest m.json --out report.json"""
import argparse, json
from pathlib import Path

from PIL import Image

REQ = ("name", "licence", "source_url", "gt_kind")
BAD_KINDS = ("estimated", "predicted", "monocular", "synthetic-from-model")


def validate_manifest(m):
    miss = [k for k in REQ if not str((m or {}).get(k, "")).strip()]
    if miss:
        raise ValueError("GT manifest is missing: " + ", ".join(miss))
    if any(b in m["gt_kind"].lower() for b in BAD_KINDS):
        raise ValueError(f"gt_kind={m['gt_kind']!r}: estimated depth is not ground truth")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True); ap.add_argument("--gt", required=True); ap.add_argument("--scale", type=float, required=True)
    ap.add_argument("--manifest", required=True); ap.add_argument("--out", required=True); ap.add_argument("--max", type=int, default=50)
    a = ap.parse_args()
    man = validate_manifest(json.loads(Path(a.manifest).read_text()))
    from . import depth as D
    gts = {p.stem: p for p in Path(a.gt).iterdir() if p.suffix.lower() in (".png", ".tif", ".tiff", ".npy")}
    imgs = [p for p in sorted(Path(a.images).iterdir()) if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff") and p.stem in gts][: a.max]
    if not imgs:
        raise SystemExit("no images with matching ground-truth files")
    gt = {p.stem: D.load_gt(gts[p.stem].read_bytes(), gts[p.stem].name, a.scale) for p in imgs}
    pairs = [(p.stem, Image.open(p).convert("RGB"), None) for p in imgs]
    rep, _ = D.run_pairs(D.DepthEngine(), pairs, Path(a.out).parent / "depth_gt_artifacts", gt=gt)
    ms = [v["gt_metrics"] for it in rep["items"] for v in it["variants"].values() if v.get("gt_metrics")]
    agg = {k: sum(m[k] for m in ms) / len(ms) for k in ("abs_rel", "rmse", "delta1", "spearman_rho")} if ms else None
    rep.update(dataset=man, n_with_metrics=len(ms), mean_metrics=agg)
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps(agg, indent=1))


if __name__ == "__main__":
    main()
