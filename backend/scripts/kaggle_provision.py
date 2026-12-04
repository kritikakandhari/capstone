"""ONE-TIME provisioning of the PRIVATE Kaggle dataset 'aquarecon-worker-assets' used by EXECUTOR=kaggle (automatic GPU jobs).
It uploads from THIS machine to YOUR Kaggle account (about 700 MB, mostly the 622 MB DiffWater checkpoint): current worker bundle, DiffWater code
(Apache-2.0), the DiffWater UIEB checkpoint, the Real-ESRGAN x4plus checkpoint (BSD-3) and assets_manifest.json (sha256 of every file + worker-code
fingerprint, which the website uses to detect a stale dataset). Credentials: run backend/scripts/kaggle_setup.ps1 first (token never printed).

  python backend/scripts/kaggle_provision.py            # dry run: builds + verifies the staging folder, uploads nothing
  python backend/scripts/kaggle_provision.py --upload   # create the dataset, or add a new version if it exists
  python backend/scripts/kaggle_provision.py --status   # remote dataset status + file list (no upload)

Kaggle may keep uploaded .zip files or extract them; the kernel (backend/app/kaggle_exec.py) accepts both layouts."""
import argparse, hashlib, json, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "backend"))
from app.kaggle_exec import credential_source, worker_tree_sha256   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--upload", action="store_true"); ap.add_argument("--status", action="store_true"); ap.add_argument("--slug", default="aquarecon-worker-assets")
a = ap.parse_args()
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest() if Path(p).stat().st_size < 2**28 else _sha_big(p)


def _sha_big(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def login():
    if credential_source() is None:
        sys.exit("No Kaggle credentials found. Run once in PowerShell:  powershell -ExecutionPolicy Bypass -File backend\\scripts\\kaggle_setup.ps1")
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi(); api.authenticate()
    user = api.get_config_value("username")
    if not user:
        sys.exit("Kaggle authentication did not report an account name (token invalid or expired?).")
    return api, user


if a.status:
    api, user = login()
    print("account:", user, "| dataset status:", api.dataset_status(f"{user}/{a.slug}"))
    from app.kaggle_exec import KaggleExecutor
    from app.config import get_settings
    ex = KaggleExecutor(get_settings(), api=api); names = ex._list_dataset_files(f"{user}/{a.slug}")
    print(f"   {len(names)} files; top level: " + ", ".join(sorted({n.split('/')[0] for n in names})))
    for need in ("I860000_E607_gen.pth", "RealESRGAN_x4plus.pth", "assets_manifest.json"):
        print(f"   {need}: {'present' if need in names else 'MISSING'}")
    print("   worker code:", "present" if any(n.endswith("worker/engine.py") for n in names) or "aquarecon_worker_update.zip" in names else "MISSING",
          "| DiffWater code:", "present" if any(n.endswith("DiffWater/model/ddpm_modules/diffusion.py") for n in names) or "diffwater_repo.zip" in names else "MISSING")
    sys.exit(0)

# ---- stage (always rebuilt from the CURRENT source; files are compared by sha256, never by size) -------------------------------------------------
subprocess.run([sys.executable, str(root / "backend/scripts/make_worker_update.py")], check=True, stdout=subprocess.DEVNULL)
stage = root / "runs/kaggle_assets"; stage.mkdir(parents=True, exist_ok=True)
sources = {"aquarecon_worker_update.zip": root / "runs/colab/aquarecon_worker_update.zip",
           "I860000_E607_gen.pth": root / "models/diffwater/UIEB/I860000_E607_gen.pth",
           "RealESRGAN_x4plus.pth": root / "models/realesrgan/RealESRGAN_x4plus.pth"}
for n, p in sources.items():
    if not p.exists():
        sys.exit(f"missing {p}")
    t = stage / n
    if not t.exists() or t.stat().st_size != p.stat().st_size or sha(t) != sha(p):
        shutil.copy2(p, t)
dw = stage / "diffwater_repo.zip"   # one flat zip: the Kaggle API skips sub-directories by default
tmp = stage / "diffwater_repo.tmp"
with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted((root / "third_party/DiffWater").rglob("*")):
        if f.is_file() and ".git" not in f.parts and "__pycache__" not in f.parts and f.suffix != ".pth":
            z.write(f, "DiffWater/" + f.relative_to(root / "third_party/DiffWater").as_posix())
shutil.move(tmp, dw)
# the checkpoint must be the one the experiments used
if not (root / "models/diffwater/UIEB/I860000_E607_gen.pth").stat().st_size > 5e8:
    sys.exit("DiffWater checkpoint looks truncated")
git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
files = {n: dict(size=(stage / n).stat().st_size, sha256=sha(stage / n)) for n in ("aquarecon_worker_update.zip", "diffwater_repo.zip", "I860000_E607_gen.pth", "RealESRGAN_x4plus.pth")}
user_hint = os.environ.get("KAGGLE_USERNAME", "")
manifest = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), git_commit=git, worker_tree_sha256=worker_tree_sha256(root), files=files,
                note="Written by backend/scripts/kaggle_provision.py; the website compares worker_tree_sha256 with its own source to detect stale assets.")
(stage / "assets_manifest.json").write_text(json.dumps(manifest, indent=1))
# staged bundle must really contain the current worker code
with zipfile.ZipFile(stage / "aquarecon_worker_update.zip") as z:
    m = json.loads(z.read("MANIFEST.json"))
    assert "worker/engine.py" in m["files"] and "worker/restore.py" in m["files"], "worker bundle lacks current files"
    for rel, h in m["files"].items():
        assert hashlib.sha256(z.read(rel)).hexdigest() == h, f"corrupt bundle entry {rel}"
size = sum(f.stat().st_size for f in stage.glob("*") if f.is_file()) / 2**20
print(f"staged {stage} ({size:.0f} MB), worker commit {git}, worker fingerprint {manifest['worker_tree_sha256'][:12]}")
for n, v in files.items():
    print(f"  {n:34s} {v['size'] / 2**20:8.1f} MB  sha256 {v['sha256'][:16]}...")
if not a.upload:
    print("dry run complete: staging verified. Add --upload to send it to your PRIVATE Kaggle dataset.")
    sys.exit(0)

api, user = login()
(stage / "dataset-metadata.json").write_text(json.dumps(dict(
    title="aquarecon worker assets", id=f"{user}/{a.slug}", licenses=[{"name": "other"}],
    subtitle="Private assets for the AquaRecon AI automatic GPU executor",
    description="DiffWater (Apache-2.0) code + UIEB checkpoint, Real-ESRGAN x4plus (BSD-3), AquaRecon worker code. Private.")))
try:
    exists = True; api.dataset_status(f"{user}/{a.slug}")
except Exception:
    exists = False
print("account:", user, "| dataset", "exists: uploading a new version" if exists else "does not exist: creating it (private)")
resp = api.dataset_create_version(str(stage), f"worker {git}", quiet=False, dir_mode="skip") if exists else api.dataset_create_new(str(stage), public=False, quiet=False, dir_mode="skip")
err = getattr(resp, "error", None)
if err:
    sys.exit(f"Kaggle rejected the upload: {err}")
print(f"upload accepted. Kaggle now processes it (a few minutes). Check:  python backend/scripts/kaggle_provision.py --status   (wait for 'ready')")
