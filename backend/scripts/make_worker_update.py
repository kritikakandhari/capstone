"""Build runs/colab/aquarecon_worker_update.zip: ALL current worker/*.py (+ diffwater_infer.py) with a sha256 MANIFEST.json, for a Kaggle session that
already runs older worker code. Only pure-Python files: no dependency is (re)installed. Upload the zip to the session, then run the 'load update' cell in
docs/KAGGLE_FULL_RUNS.md (it verifies every hash, backs up the old worker/ folder and installs the new files)."""
import hashlib, json, subprocess, time, zipfile
from pathlib import Path

root = Path(__file__).resolve().parents[2]
files = sorted(p for p in (root / "worker").glob("*.py")) + [root / "backend/scripts/diffwater_infer.py"]
sha = lambda b: hashlib.sha256(b).hexdigest()
man = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), git_commit=subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip(),
           note="pure-Python worker update; extract at the repo root (folder that contains worker/)", files={})
out = root / "runs/colab/aquarecon_worker_update.zip"; out.parent.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for p in files:
        rel = p.relative_to(root).as_posix(); data = p.read_bytes().replace(b"\r\n", b"\n")   # LF: the Kaggle host is Linux
        man["files"][rel] = sha(data); z.writestr(rel, data)
    z.writestr("MANIFEST.json", json.dumps(man, indent=1))
print(out, out.stat().st_size, "bytes,", len(files), "files, commit", man["git_commit"])
print("zip sha256:", sha(out.read_bytes()))
