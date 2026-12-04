"""Run one or more experiments directly (no website / tunnel), e.g. on a Colab GPU:
  python -m worker.train_cli --images images.zip --sparse sparse_model.zip --exp E1,E2,E3,E4 --preset smoke --out /content/runs
E2/E4 share one geometry-preserving enhanced set (generated once, reused). Artifacts are copied to OUT/<exp>/."""
import argparse, json, shutil, sys, time
from pathlib import Path

from . import experiments
from .train import TrainManager, env_info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True); ap.add_argument("--sparse", required=True)
    ap.add_argument("--exp", default="E1"); ap.add_argument("--preset", default="smoke", choices=list(experiments.PRESETS))
    ap.add_argument("--out", required=True); ap.add_argument("--iters", type=int, help="override iterations (identical for all runs!)")
    ap.add_argument("--preprocess", default="official", choices=["official", "legacy"], help="DiffWater preprocessing for generated enhanced sets (E1-E4 on IUI3 used legacy; recorded in run.json)")
    ap.add_argument("--enhanced", help="existing enhanced_aligned.zip to reuse")
    ap.add_argument("--render-depth", action="store_true", help="after each run, extract rendered depth of the held-out views (worker.render_depth) into rendered_depth.zip")
    a = ap.parse_args()
    env = env_info()
    print("env:", json.dumps({k: env[k] for k in ("nerfstudio", "torch", "gpu", "vram_total_mb", "available")}))
    if not env["available"]:
        sys.exit("No CUDA + nerfstudio: " + env["message"])
    exps = [e.strip() for e in a.exp.split(",")]
    engine = None
    if any(experiments.EXPERIMENTS[e]["images"] == "enhanced" for e in exps) and not a.enhanced:
        from .engine import DiffWaterEngine
        engine = DiffWaterEngine(preprocess=a.preprocess)
    mgr = TrainManager(Path(a.out) / "_work", engine=engine)
    enhanced = Path(a.enhanced) if a.enhanced else None
    for e in exps:
        jid = mgr.submit(e, a.preset, a.images, a.sparse, enhanced if experiments.EXPERIMENTS[e]["images"] == "enhanced" else None,
                         dict(iters=a.iters) if a.iters else {})
        last = None
        while True:
            s = mgr.state(jid)
            if (s["stage"], int(s["pct"] // 5)) != last:
                last = (s["stage"], int(s["pct"] // 5)); print(f"[{e}] {s['status']} {s['stage']} {s['pct']}% {s['message']}", flush=True)
            if s["status"] in ("succeeded", "failed", "cancelled"):
                break
            time.sleep(5)
        if s["status"] != "succeeded":
            print(f"[{e}] {s['status']}: {s['error']}\n{s.get('log_tail', '')}"); sys.exit(1)
        dst = Path(a.out) / e
        dst.mkdir(parents=True, exist_ok=True)
        for n in s["artifacts"]:
            if mgr.artifact(jid, n):
                shutil.copy2(mgr.artifact(jid, n), dst / n)
        if a.render_depth:  # must run before mgr.discard() removes the work dir; failure is reported, never hidden
            import os, subprocess, zipfile
            cfg = mgr.artifact(jid, "config.yml"); outs = next((p for p in Path(cfg).parents if p.name == "outputs"), None)
            rd = dst / "rendered_depth"
            r = subprocess.run([sys.executable, "-m", "worker.render_depth", "--config", str(cfg), "--out", str(rd), "--split", "eval"],
                               env={**os.environ, "AQUA_TRUSTED_CKPT_DIRS": str(outs)}, capture_output=True, text=True)
            if r.returncode == 0 and rd.exists():
                with zipfile.ZipFile(dst / "rendered_depth.zip", "w", zipfile.ZIP_STORED) as z:
                    for f in sorted(rd.iterdir()):
                        z.write(f, f.name)
                print(f"[{e}] rendered depth: {len(list(rd.glob('*.npy')))} views -> rendered_depth.zip", flush=True)
            else:
                (dst / "rendered_depth_error.txt").write_text((r.stdout + r.stderr)[-3000:]); print(f"[{e}] rendered depth FAILED (see rendered_depth_error.txt)", flush=True)
        if (dst / "enhanced_aligned.zip").exists():
            enhanced = dst / "enhanced_aligned.zip"
        print(f"[{e}] DONE  metrics={json.dumps(s['report']['metrics'])}  artifacts={s['artifacts']}", flush=True)
        mgr.discard(jid)


if __name__ == "__main__":
    main()
