"""Audit extracted E1-E4 artifacts BEFORE full training (read-only, offline). Checks: identical settings/seed/split/COLMAP model/iterations/downscale,
held-out names, per-image metric aggregation (mean of per-image values, recomputed), original_gt vs own_gt separation, LPIPS availability, config fields.
  python backend/scripts/audit_experiments.py [--src runs/colab/_extracted] [--json out.json]"""
import argparse, json, math, re
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("--src", default="runs/colab/_extracted"); ap.add_argument("--json")
a = ap.parse_args(); src = Path(a.src)
res, finds = {}, []
def note(ok, msg): finds.append(dict(ok=bool(ok), msg=msg)); print(("OK   " if ok else "FLAG ") + msg)
for e in ("E1", "E2", "E3", "E4"):
    ds = list(src.glob(f"{e}_*/{e}")) or list(src.glob(f"{e}_*/_work/aquarecon_train/*/outputs/{e}/*/run"))
    d = next(iter(ds), None)
    r = dict(dir=str(d) if d else None)
    if e == "E1":
        root = next(iter(src.glob("E1_*/_work/aquarecon_train/*")), None)
        r["config"] = next(iter(root.glob("outputs/E1/*/run/config.yml")), None) if root else None
        r["manifest"] = json.loads((root / "dataset_manifest.json").read_text()) if root and (root / "dataset_manifest.json").exists() else None
        r["metrics"], r["run"] = None, None
    else:
        r["config"] = d / "config.yml"
        r["run"] = json.loads((d / "run.json").read_text()) if (d / "run.json").exists() else None
        r["metrics"] = json.loads((d / "metrics.json").read_text()) if (d / "metrics.json").exists() else None
        r["manifest"] = None
    res[e] = r
def cfg(e, key):
    p = res[e]["config"]
    if not p or not Path(p).exists(): return None
    m = re.search(rf"^\s*{key}:\s*(.+)$", Path(p).read_text(errors="replace"), re.M)
    return m.group(1).strip() if m else None
# 1 settings
runs = {e: r["run"] for e, r in res.items() if r["run"]}
for k in ("seed", "iters", "downscale", "eval_interval", "preset"):
    vals = {e: r["settings"].get(k) for e, r in runs.items()}
    note(len(set(map(str, vals.values()))) == 1, f"setting {k} identical across runs with run.json: {vals}")
for e in res:
    note(cfg(e, "max_num_iterations") in (None, "2000"), f"{e} config max_num_iterations={cfg(e, 'max_num_iterations')} seed={cfg(e, 'seed')} downscale={cfg(e, 'downscale_factor')}")
# 2 COLMAP model + split
sp = {e: json.dumps(r["dataset"]["sparse_sha256"], sort_keys=True) for e, r in runs.items()}
note(len(set(sp.values())) == 1, f"sparse model sha256 identical (E2-E4): {len(set(sp.values()))} distinct")
nm = {e: tuple(r["dataset"]["eval_names"]) for e, r in runs.items()}
note(len(set(nm.values())) == 1, f"held-out names identical in run.json: {sorted(set(map(str, nm.values())))[:1]}")
if res["E1"]["manifest"]:
    m1 = res["E1"]["manifest"]; names1 = tuple(m1.get("eval_names", ())); note(names1 == next(iter(nm.values()), None), f"E1 dataset_manifest held-out names match E2-E4: {names1}")
    note(json.dumps(m1.get("sparse_sha256"), sort_keys=True) in set(sp.values()), "E1 manifest sparse_sha256 (all 5 COLMAP files) equals E2-E4")
for e, r in res.items():
    m = r["metrics"]
    if not m: note(False, f"{e}: no metrics.json in backup (not evaluated in the artifact)"); continue
    note(tuple(m["eval_names"]) == nm.get(e), f"{e}: metrics eval_names == run.json eval_names ({len(m['eval_names'])} views)")
    note(m.get("lpips_error") is None and all(p["original_gt"]["lpips"] is not None for p in m["per_image"]), f"{e}: LPIPS computed for every view ({m.get('lpips_net')})")
    for tag in ("own_gt", "original_gt"):
        for k in ("psnr", "ssim", "lpips"):
            v = [p[tag][k] for p in m["per_image"]]; mean = sum(v) / len(v)
            note(math.isclose(mean, m["mean"][tag][k], rel_tol=1e-6), f"{e} mean.{tag}.{k} == mean of per-image ({mean:.4f}); per-image min/max {min(v):.3f}/{max(v):.3f}")
    note(r["run"]["split_matches_expected"], f"{e}: Nerfstudio eval views == expected split (split_matches_expected)")
    note(all(p["original_gt"]["psnr"] != p["own_gt"]["psnr"] for p in m["per_image"]) if e in ("E2", "E4") else True, f"{e}: own_gt and original_gt are distinct measurements")
    note("psnr_mean_of_mse" not in m, f"{e}: PSNR aggregated as mean of per-image dB (not PSNR of mean MSE) - disclose")
res_out = {e: dict(has_metrics=bool(r["metrics"]), has_run=bool(r["run"]), has_config=bool(r["config"])) for e, r in res.items()}
if a.json: Path(a.json).write_text(json.dumps(dict(findings=finds, experiments=res_out), indent=1))
print(f"\n{sum(f['ok'] for f in finds)}/{len(finds)} checks OK; flags listed above")
