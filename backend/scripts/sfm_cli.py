"""Run the SfM pipeline directly (no API): python sfm_cli.py INPUT_DIR_OR_VIDEO --out WORKDIR [--key value ...]"""
import argparse, json, sys, time, zipfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from worker import sfm  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("input"); ap.add_argument("--out", required=True)
ap.add_argument("--param", action="append", default=[], help="key=value overrides (e.g. fps=1)")
a = ap.parse_args()
src, out = Path(a.input), Path(a.out)
out.mkdir(parents=True, exist_ok=True)
zp = out / "input.zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:  # originals stored byte-for-byte
    for f in ([src] if src.is_file() else sorted(p for p in src.iterdir() if p.is_file())):
        z.write(f, f.name)
prm = {}
for kv in a.param:
    k, v = kv.split("=", 1)
    try: v = json.loads(v)
    except Exception: pass
    prm[k] = v
last = [None]
def prog(stage, pct, msg):
    if (stage, int(pct) // 10) != last[0]:
        last[0] = (stage, int(pct) // 10); print(f"[{pct:5.1f}%] {stage}: {msg}", flush=True)
t0 = time.time()
res = sfm.run_sfm(zp, out / "work", prm, prog, None)
r = res["report"]
print(json.dumps(dict(stats=r["stats"], readiness=r["readiness"]["level"], reasons=r["readiness"]["reasons"], timings=r["timings"],
                      colmap=r["colmap"], matcher=r["matcher"], unregistered=r["unregistered"]), indent=1))
print("artifacts:", {k: Path(v).stat().st_size for k, v in res["artifacts"].items()})
print("wall", round(time.time() - t0), "s")
