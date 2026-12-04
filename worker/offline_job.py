"""Run website enhancement jobs in YOUR OWN GPU notebook, with no server, tunnel or inbound connection.
  1. On the website upload the image with 'Queue for my own GPU notebook' and download the job package (aquarecon_job_<id>.zip) from the job card.
  2. In the notebook:  python -m worker.offline_job --packages /kaggle/input/jobs --out /kaggle/working/results
  3. Download <job_id>_result.zip and upload it on the same job card (Import GPU result).
Uses the real DiffWaterEngine (2000 steps, seed from the package). The result zip holds output.png + run.json (model, checkpoint sha256, device, timings,
input hash); the website validates it against the stored input and labels the run an offline import."""
import argparse, hashlib, io, json, sys, time, zipfile
from pathlib import Path

from PIL import Image


def find_packages(p):
    p = Path(p)
    return [p] if p.is_file() else sorted(p.rglob("aquarecon_job_*.zip"))


def run_package(engine, pkg, out):
    with zipfile.ZipFile(pkg) as z:
        if set(z.namelist()) != {"input_256.png", "job.json"}:
            raise SystemExit(f"{pkg}: unexpected content")
        man = json.loads(z.read("job.json")); raw = z.read("input_256.png")
    if hashlib.sha256(raw).hexdigest() != man["input_sha256"]:
        raise SystemExit(f"{pkg}: input hash mismatch (corrupt package)")
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    last = [0.0]
    def prog(n, total):
        if time.time() - last[0] > 20 or n == total:
            last[0] = time.time(); print(f"  step {n}/{total}", flush=True)
    print(f"{man['job_id'][:8]} {man['input_name']}: DiffWater {man.get('steps', 2000)} steps ...", flush=True)
    res, meta = engine.enhance(img, progress=prog, seed=int(man.get("seed", 0)))
    b = io.BytesIO(); res.save(b, "PNG")
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    dest = out / f"{man['job_id']}_result.zip"
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_STORED) as z:
        z.writestr("output.png", b.getvalue())
        z.writestr("run.json", json.dumps(dict(job_id=man["job_id"], input_sha256=man["input_sha256"], meta=meta), indent=1))
    print("done ->", dest, f"({meta['inference_s']} s on {meta.get('gpu') or meta['device']})", flush=True)
    return dest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--packages", required=True, help="a package zip or a folder containing aquarecon_job_*.zip")
    ap.add_argument("--out", required=True); ap.add_argument("--allow-cpu", action="store_true")
    a = ap.parse_args()
    pk = find_packages(a.packages)
    if not pk:
        sys.exit("no aquarecon_job_*.zip found")
    from .engine import DiffWaterEngine
    eng = DiffWaterEngine()
    if eng.device != "cuda" and not a.allow_cpu:
        sys.exit("No CUDA GPU in this session (Settings -> Accelerator). Refusing to run 2000 steps on CPU; use --allow-cpu to force.")
    eng.load()
    for p in pk:
        run_package(eng, p, a.out)


if __name__ == "__main__":
    main()
