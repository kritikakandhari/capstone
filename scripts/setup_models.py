"""Download and verify the model files AquaRecon AI uses. Run from the repository root; nothing is downloaded twice.

  python scripts/setup_models.py                 # Depth Anything V2 Small (needed for depth + 3D relief, ~100 MB)
  python scripts/setup_models.py --realesrgan    # optional: Real-ESRGAN x4plus (~64 MB, optional CPU detail option)
  python scripts/setup_models.py --diffwater     # optional: DiffWater code at the pinned commit (GPU research pathway)
  python scripts/setup_models.py --diffwater-ckpt path/to/I860000_E607_gen.pth   # place + verify the DiffWater UIEB checkpoint you downloaded

The default enhancement (adaptive classical pipeline) needs no model at all. Versions and SHA-256 values are recorded in models/MANIFEST.json."""
import argparse, hashlib, json, shutil, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
DEPTH_ID, DEPTH_DIR = "depth-anything/Depth-Anything-V2-Small-hf", MODELS / "depth_anything_v2_small"        # Apache-2.0
ESRGAN_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"           # BSD-3-Clause
ESRGAN_SHA = "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1"                                # official v0.1.0 release file
ESRGAN_PATH = MODELS / "realesrgan/RealESRGAN_x4plus.pth"
DIFFWATER_REPO, DIFFWATER_COMMIT = "https://github.com/Guan-MS/DiffWater", "7db68f34060bbf1d7c5b8153664fb16a3dcda1ae"   # Apache-2.0
DIFFWATER_CKPT = MODELS / "diffwater/UIEB/I860000_E607_gen.pth"
DIFFWATER_CKPT_SHA = "926a8dda06e3feb157cb079adab0553294995d7a40615c7e266073cc52e7c2a4"                       # the checkpoint used by the reported experiments


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def record(name, **kw):
    mf = MODELS / "MANIFEST.json"
    d = json.loads(mf.read_text()) if mf.exists() else {}
    d[name] = {**kw, "recorded": time.strftime("%Y-%m-%d")}
    MODELS.mkdir(exist_ok=True); mf.write_text(json.dumps(d, indent=1))


def depth():
    if (DEPTH_DIR / "config.json").exists() and (DEPTH_DIR / "model.safetensors").exists():
        print("depth model already present:", DEPTH_DIR); return
    from huggingface_hub import snapshot_download, model_info
    rev = model_info(DEPTH_ID).sha
    snapshot_download(DEPTH_ID, revision=rev, local_dir=str(DEPTH_DIR), allow_patterns=["*.json", "*.safetensors", "README.md"])
    record("depth_anything_v2_small", source=DEPTH_ID, revision=rev, licence="Apache-2.0", sha256=sha256(DEPTH_DIR / "model.safetensors"))
    print("depth model ready:", DEPTH_DIR, "revision", rev)


def realesrgan():
    if ESRGAN_PATH.exists() and sha256(ESRGAN_PATH) == ESRGAN_SHA:
        print("Real-ESRGAN already present and verified"); return
    ESRGAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = ESRGAN_PATH.with_suffix(".part")
    print("downloading", ESRGAN_URL)
    urllib.request.urlretrieve(ESRGAN_URL, tmp)
    if sha256(tmp) != ESRGAN_SHA:
        tmp.unlink(); sys.exit("Real-ESRGAN checksum mismatch: download discarded")
    shutil.move(tmp, ESRGAN_PATH)
    record("realesrgan_x4plus", source=ESRGAN_URL, licence="BSD-3-Clause", sha256=ESRGAN_SHA)
    print("Real-ESRGAN ready (checksum verified)")


def diffwater():
    dst = ROOT / "third_party/DiffWater"
    if not (dst / ".git").exists():
        dst.parent.mkdir(exist_ok=True)
        subprocess.run(["git", "clone", "--quiet", DIFFWATER_REPO, str(dst)], check=True)
    subprocess.run(["git", "-C", str(dst), "checkout", "--quiet", DIFFWATER_COMMIT], check=True)
    record("diffwater_code", source=DIFFWATER_REPO, commit=DIFFWATER_COMMIT, licence="Apache-2.0")
    print("DiffWater code at", DIFFWATER_COMMIT)
    print("The UIEB checkpoint is distributed by the authors (Google Drive / BaiduYun, see third_party/DiffWater/README.md, 'pre-trained model').\n"
          "Download it, then:  python scripts/setup_models.py --diffwater-ckpt <path>")


def diffwater_ckpt(path):
    src = Path(path)
    if not src.exists():
        sys.exit(f"missing {src}")
    h = sha256(src)
    DIFFWATER_CKPT.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() != DIFFWATER_CKPT.resolve():
        shutil.copy2(src, DIFFWATER_CKPT)
    record("diffwater_uieb_checkpoint", sha256=h, matches_reported_experiments=(h == DIFFWATER_CKPT_SHA), licence="from the DiffWater authors; trained on UIEB (non-commercial)")
    print("checkpoint placed:", DIFFWATER_CKPT, "| sha256", h, "| identical to the one used for the reported runs:", h == DIFFWATER_CKPT_SHA)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--realesrgan", action="store_true"); ap.add_argument("--diffwater", action="store_true"); ap.add_argument("--diffwater-ckpt")
    a = ap.parse_args()
    depth()
    if a.realesrgan: realesrgan()
    if a.diffwater: diffwater()
    if a.diffwater_ckpt: diffwater_ckpt(a.diffwater_ckpt)
