"""Import every real Kaggle/Colab artifact found under runs/colab (default) into the local website - nothing is retrained or recomputed.
  python backend/scripts/import_colab.py --dry-run                      # inspect + verify only (no network, no login)
  python backend/scripts/import_colab.py --email you@x --password ...   # import all importable experiments (E1-E4)
Steps: (1) unzip result archives that contain metrics.json/run.json/checkpoints into <src>/_extracted (once), (2) worker.recover verifies metrics.json
strictly, PLY headers and checkpoint containers and builds E?_import_bundle.zip in <src>/_recovered, (3) each bundle is POSTed to
/api/reconstructions/<id>/training/import (stored as source='imported'),
(4) any enhanced_aligned.zip is validated against the reconstruction's original images (report only)."""
import argparse, json, sys, urllib.error, urllib.request, uuid, zipfile
from pathlib import Path

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from worker import recover  # noqa: E402

SKIP = {"images.zip", "sparse_model.zip", "aquarecon_worker_bundle.zip"}
MARK = ("metrics.json", "run.json", ".ckpt", ".ply", "config.yml")
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--src", default=str(root / "runs/colab")); ap.add_argument("--api", default="http://127.0.0.1:8000")
ap.add_argument("--email", default="demo@example.com"); ap.add_argument("--password", default="aquarecon-demo-2026")
ap.add_argument("--reconstruction", help="reconstruction id (default: your newest finished reconstruction)"); ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()
src = Path(a.src)
if not src.is_dir():
    sys.exit(f"{src} does not exist yet: download the Kaggle outputs there first.")
ext = src / "_extracted"; rec = src / "_recovered"


def results_zip(z: Path):
    try:
        with zipfile.ZipFile(z) as f:
            return any(n.endswith(MARK) for n in f.namelist())
    except zipfile.BadZipFile:
        print(f"  ! {z.name}: not a valid zip (incomplete download?) - skipped"); return False


zips = [z for z in sorted(src.glob("*.zip")) if z.name not in SKIP and not z.name.endswith("_import_bundle.zip") and z.name != "enhanced_aligned.zip"]
for z in zips:
    d = ext / z.stem
    if d.exists():
        continue
    if results_zip(z):
        print(f"extracting {z.name} -> {d}"); zipfile.ZipFile(z).extractall(d)
exps = recover.find_experiments(src, None)
exps = {e: [d for d in ds if "_recovered" not in d.parts and not any(x.startswith("_restore") for x in d.parts)] for e, ds in exps.items()}
exps = {e: ds for e, ds in exps.items() if ds}
if not exps:
    sys.exit("No experiment results found under " + str(src))
reps = [recover.recover_one(e, d, rec) for e, d in sorted(exps.items())]
rec.mkdir(parents=True, exist_ok=True); (rec / "recovery_report.json").write_text(json.dumps(reps, indent=1))
for r in reps:
    print(f"{r['experiment']}: {'IMPORTABLE' if r['importable'] else 'NOT importable'}  missing={r['missing']}  problems={r['problems']}")
ez = sorted(src.rglob("enhanced_aligned.zip"))
print("enhanced images:", [str(p) for p in ez] or "none found yet")
if a.dry_run:
    sys.exit(0)


def call(path, data=None, headers=None, tok=None):
    h = dict(headers or {}); tok and h.update(Authorization=f"Bearer {tok}")
    try:
        return json.load(urllib.request.urlopen(urllib.request.Request(a.api + path, data=data, headers=h)))
    except urllib.error.HTTPError as e:
        raise SystemExit(f"{path}: {e.code} {e.read().decode()[:300]}")
    except urllib.error.URLError:
        raise SystemExit(f"Cannot reach {a.api}. Start the website first (start_aquarecon.bat).")


def multipart(fields, files):
    b = uuid.uuid4().hex; out = []
    for k, v in fields.items():
        out.append(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    for k, p in files.items():
        out.append(f'--{b}\r\nContent-Disposition: form-data; name="{k}"; filename="{Path(p).name}"\r\nContent-Type: application/zip\r\n\r\n'.encode() + Path(p).read_bytes() + b"\r\n")
    out.append(f"--{b}--\r\n".encode())
    return b"".join(out), {"Content-Type": f"multipart/form-data; boundary={b}"}


tok = call("/api/auth/login", json.dumps(dict(email=a.email, password=a.password)).encode(), {"Content-Type": "application/json"})["token"]
rid = a.reconstruction
if not rid:
    ps = [p for p in call("/api/projects", tok=tok) if p["kind"] == "reconstruct" and p["reconstructions"][0]["status"] == "succeeded"]
    if not ps:
        sys.exit("No finished reconstruction in this account. Run the SfM step (or start with --demo) first.")
    rid = ps[0]["reconstructions"][0]["id"]
    print("using reconstruction", rid, ps[0]["name"])
for r in reps:
    if not r["importable"]:
        continue
    body, h = multipart({}, {"bundle": r["bundle"]})
    h["Authorization"] = f"Bearer {tok}"
    try:
        res = json.load(urllib.request.urlopen(urllib.request.Request(f"{a.api}/api/reconstructions/{rid}/training/import", body, h)))
        print(f"imported {res['experiment']} ({res['preset']}, {res['source']}): {json.dumps(res['metrics'])}")
    except urllib.error.HTTPError as e:
        print(f"{r['experiment']}: import refused ({e.code}) {e.read().decode()[:250]}")
for p in ez:
    body, h = multipart({}, {"enhanced_zip": p}); h["Authorization"] = f"Bearer {tok}"
    try:
        v = json.load(urllib.request.urlopen(urllib.request.Request(f"{a.api}/api/research/reconstructions/{rid}/validate-enhanced", body, h)))
        print(f"{p.name}: valid={v['valid']} {v['n_ok']}/{v['n_original']} images OK, unexpected={v['unexpected_files']}")
    except urllib.error.HTTPError as e:
        print(f"{p.name}: validation failed ({e.code}) {e.read().decode()[:200]}")
print("Done. Open /dashboard, /compare and /research.")
