"""Build the files to upload to Colab/Drive (runs/colab/, git-ignored):
  aquarecon_worker_bundle.zip  worker/*.py + diffwater_infer.py
  images.zip, sparse_model.zip from a finished reconstruction (pass the artifacts dir and the input zip)
Usage: python make_colab_bundle.py --input-zip runs/sfm_seathru/input.zip --artifacts runs/sfm_seathru/work/artifacts"""
import argparse, shutil, zipfile
from pathlib import Path
root = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser(); ap.add_argument("--input-zip", required=True); ap.add_argument("--artifacts", required=True)
a = ap.parse_args()
out = root / "runs/colab"; out.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(out / "aquarecon_worker_bundle.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted((root / "worker").glob("*.py")):
        z.write(f, f"worker/{f.name}")
    z.write(root / "backend/scripts/diffwater_infer.py", "backend/scripts/diffwater_infer.py")
shutil.copy2(a.input_zip, out / "images.zip"); shutil.copy2(Path(a.artifacts) / "sparse_model.zip", out / "sparse_model.zip")
for f in sorted(out.iterdir()):
    print(f.name, round(f.stat().st_size / 2**20, 1), "MB")
