"""Resumable standalone enhancement of an image set (e.g. on Kaggle). Safe to re-run after a crash/timeout: finished, validated images are
skipped. Intermediate backups (enhanced_partial.zip) are refreshed every few images; the complete set is enhanced_aligned.zip.
  python -m worker.enhance_cli --images images.zip --out /kaggle/working/enhance [--backup-every 5]"""
import argparse, json, shutil, sys, zipfile
from pathlib import Path

from . import enhance_aligned, ns_data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="images.zip (originals) or a folder"); ap.add_argument("--out", required=True)
    ap.add_argument("--backup-every", type=int, default=5); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--preprocess", default="official", choices=["official", "legacy"], help="official = DiffWater ColorChannelCompensation on the input (audit fix); legacy = the pre-audit pipeline that produced the E1-E4 enhanced images")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    src = Path(a.images)
    if src.is_dir():
        imgs = src
    else:
        imgs = out / "originals"
        if not imgs.exists() or not any(imgs.iterdir()):
            ns_data._extract(src, imgs, exts=ns_data.IMG_EXT)
    from .engine import DiffWaterEngine
    eng = DiffWaterEngine(preprocess=a.preprocess); eng.load()
    enh = out / "images_enhanced"
    n_total = len([p for p in imgs.iterdir() if p.suffix.lower() in enhance_aligned.IMG_EXT])
    def prog(k, n):
        print(f"[enhance] {k}/{n}", flush=True)
    metas = enhance_aligned.enhance_set(eng, imgs, enh, progress=prog, seed=a.seed, backup_zip=out / "enhanced_partial.zip", backup_every=a.backup_every)
    # final validation: every original has a same-size enhanced image
    from PIL import Image
    bad = []
    for p in sorted(imgs.iterdir()):
        if p.suffix.lower() in enhance_aligned.IMG_EXT:
            e = enh / p.name
            with Image.open(p) as o:
                if not e.exists() or Image.open(e).size != o.size:
                    bad.append(p.name)
    if bad:
        sys.exit(f"validation failed for {bad[:5]}")
    zp = out / "enhanced_aligned.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
        for f in sorted(p for p in enh.iterdir() if p.is_file()):
            z.write(f, f"images_enhanced/{f.name}")
    (out / "enhance_report.json").write_text(json.dumps(dict(n_images=n_total, resumed=sum(m["resumed"] for m in metas), generated=sum(not m["resumed"] for m in metas),
                                                           method=enhance_aligned.METHOD, per_image=metas), indent=1))
    print(f"DONE {n_total} images -> {zp} (resumed {sum(m['resumed'] for m in metas)}, generated {sum(not m['resumed'] for m in metas)})")


if __name__ == "__main__":
    main()
