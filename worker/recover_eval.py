"""RECOVER an experiment from its backup WITHOUT retraining (run on a Kaggle/Colab GPU session; CPU cannot run Nerfacto/Splatfacto):
restore portable paths for an existing checkpoint, re-run the held-out evaluation, export the point cloud / Gaussian splat, and write a complete
importable bundle.  Typical use (E1: evaluation artifacts missing; E2: no point-cloud export):

  python -m worker.recover_eval --exp E1 --backup /kaggle/working/E1_model_backup.zip --images images.zip --sparse sparse_model.zip \
        --out /kaggle/working/recovered --trust-checkpoint
  python -m worker.recover_eval --exp E2 --backup E2_complete_backup.zip --images images.zip --sparse sparse_model.zip \
        --enhanced enhanced_aligned.zip --out /kaggle/working/recovered --trust-checkpoint

The dataset is rebuilt with the SAME code the training used (ns_data.prepare_dataset/validate/add_enhanced/predownscale), so split, intrinsics and image
files are the original ones; the held-out names and COLMAP hashes are checked against the backup's own run.json / dataset_manifest.json when present.
--trust-checkpoint = you attest the .ckpt is your own training output (torch pickles can run code; its sha256 is printed and recorded in run.json).
The result is labelled `recovered.reevaluation = true`; any metrics already stored for the old run are kept in `recovered.previous_metrics`."""
import argparse, json, os, re, shutil, subprocess, sys, zipfile
from pathlib import Path

from . import experiments, ns_data, recover, trusted_ckpt


def _safe_extract(zp, dest):
    dest = Path(dest).resolve(); dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zp) as z:
        for m in z.infolist():
            t = (dest / m.filename).resolve()
            if dest not in t.parents and t != dest:
                raise SystemExit(f"unsafe path in {zp}: {m.filename}")
        z.extractall(dest)


def find_run(root: Path):
    """-> (config.yml, newest step-*.ckpt) anywhere under root (flat E?/ layout or nested outputs/E?/<method>/run/)."""
    cfgs = sorted(root.rglob("config.yml"))
    ck = sorted(root.rglob("step-*.ckpt"), key=lambda p: int(re.search(r"step-(\d+)", p.name).group(1)))
    if not cfgs or not ck:
        raise SystemExit("backup has no config.yml + step-*.ckpt")
    return cfgs[0], ck[-1]


def portable_config(cfg_text, new_output_dir: Path, new_dataset: Path):
    """Nerfstudio's config.yml stores absolute PosixPath entries of the original machine. Rewrite output_dir and the dataset path to the new locations."""
    old_out = re.search(r"output_dir: !!python/object/apply:pathlib\.[\w.]+\n- (\S+)", cfg_text)
    old_ds = re.findall(r"- (\S+/dataset)\b", cfg_text)
    if not old_out or not old_ds:
        raise SystemExit("config.yml has no recognisable output_dir/dataset paths")
    t = cfg_text.replace(old_out.group(1), new_output_dir.as_posix())
    for o in sorted(set(old_ds), key=len, reverse=True):
        t = t.replace(o, new_dataset.as_posix())
    leftovers = re.findall(r"/(?:kaggle|content)/\S+", t)
    if leftovers:
        raise SystemExit(f"config still references machine-specific paths: {leftovers[:3]}")
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, choices=list(experiments.EXPERIMENTS)); ap.add_argument("--backup", required=True)
    ap.add_argument("--images", required=True); ap.add_argument("--sparse", required=True); ap.add_argument("--enhanced")
    ap.add_argument("--out", required=True); ap.add_argument("--preset", default="smoke", choices=list(experiments.PRESETS))
    ap.add_argument("--trust-checkpoint", action="store_true"); ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--render-depth", action="store_true", help="also extract rendered depth of the held-out views into rendered_depth.zip")
    a = ap.parse_args()
    if not a.trust_checkpoint:
        sys.exit("Refusing to load a pickled checkpoint without --trust-checkpoint (state that it is your own training output).")
    st = experiments.settings(a.exp, a.preset)
    if st["images"] == "enhanced" and not a.enhanced:
        sys.exit(f"{a.exp} is an enhanced-image experiment: pass --enhanced enhanced_aligned.zip")
    out = Path(a.out) / a.exp; work = Path(a.out) / f"_restore_{a.exp}"
    out.mkdir(parents=True, exist_ok=True)
    _safe_extract(a.backup, work / "backup")
    cfg0, ck0 = find_run(work / "backup")
    prev = {}
    for p in (work / "backup").rglob("metrics.json"):
        prev = json.loads(p.read_text()).get("mean", {})
    old_run = next(iter((work / "backup").rglob("run.json")), None)
    old_run = json.loads(old_run.read_text()) if old_run else None
    # dataset: rebuilt with the training code
    ds = work / "dataset"
    ns_data.prepare_dataset(a.images, a.sparse, ds)
    man = ns_data.validate_dataset(ds, "images", st["eval_interval"])
    if st["images"] == "enhanced":
        ns_data.add_enhanced(ds, a.enhanced, man)
        man2 = ns_data.validate_dataset(ds, "images_enhanced", st["eval_interval"]); assert man2["eval_names"] == man["eval_names"]
    man["training_images_dir"] = "images" if st["images"] == "original" else "images_enhanced"
    man["downscale"] = ns_data.predownscale(ds, man["training_images_dir"], st["downscale"])
    checks = {}
    if old_run:
        checks["held_out_names_match_old_run"] = old_run["dataset"]["eval_names"] == man["eval_names"]
        checks["colmap_hashes_match_old_run"] = old_run["dataset"]["sparse_sha256"] == man["sparse_sha256"]
    bm = next(iter((work / "backup").rglob("dataset_manifest.json")), None)
    if bm:
        b = json.loads(bm.read_text())
        checks["held_out_names_match_backup_manifest"] = b["eval_names"] == man["eval_names"]; checks["colmap_hashes_match_backup_manifest"] = b["sparse_sha256"] == man["sparse_sha256"]
    print("consistency checks:", json.dumps(checks))
    if not all(checks.values()):
        sys.exit("Rebuilt dataset does not match what the checkpoint was trained on: refusing to evaluate.")
    # portable run dir: <out>/_run/outputs/<exp>/<method>/run/{config.yml,nerfstudio_models/step-*.ckpt}
    outputs = work / "outputs"; rd = outputs / a.exp / st["method"] / "run"; (rd / "nerfstudio_models").mkdir(parents=True, exist_ok=True)
    shutil.copy2(ck0, rd / "nerfstudio_models" / ck0.name)
    for extra in ("dataparser_transforms.json",):
        for p in cfg0.parent.glob(extra):
            shutil.copy2(p, rd / p.name)
    cfg = rd / "config.yml"; cfg.write_text(portable_config(cfg0.read_text(errors="replace"), outputs, ds), encoding="utf-8")
    ckpt_sha = trusted_ckpt.sha256(rd / "nerfstudio_models" / ck0.name)
    print(f"checkpoint {ck0.name} sha256={ckpt_sha}")
    trusted_ckpt.register(outputs, list(outputs.rglob("step-*.ckpt")))
    tenv = {**os.environ, "AQUA_TRUSTED_CKPT_DIRS": str(outputs)}
    log = open(out / "recover.log", "w", encoding="utf-8")
    def run(args):
        r = subprocess.run([str(x) for x in args], env=tenv, stdout=log, stderr=subprocess.STDOUT)
        return r.returncode
    export_error = None
    if not a.no_export:
        exp_dir = out / "export"
        cmd = [sys.executable, "-m", "worker.ns_run", "export"] + (["gaussian-splat"] if st["method"] == "splatfacto" else ["pointcloud", "--num-points", 1000000]) + ["--load-config", cfg, "--output-dir", exp_dir]
        if run(cmd) != 0:
            export_error = "export failed; see recover.log"
    ev = out / "eval"
    if run([sys.executable, "-m", "worker.ns_eval_script", "--config", cfg, "--originals", ds / "images", "--out", ev]) != 0:
        sys.exit("evaluation failed; see " + str(out / "recover.log"))
    metrics = json.loads((ev / "metrics.json").read_text())
    step = int(re.search(r"step-(\d+)", ck0.name).group(1))
    report = dict(experiment=a.exp, settings=st, method=st["method"], steps_trained=step, timings=(old_run or {}).get("timings", {}),
                  dataset=dict(n_images=man["n_images"], n_points=man["n_points"], eval_names=man["eval_names"], sparse_sha256=man["sparse_sha256"], aspect_ratios=man["aspect_ratios"],
                               training_images_dir=man["training_images_dir"], downscale=man.get("downscale")),
                  enhanced=(dict(source="supplied", method="previously generated aligned set") if st["images"] == "enhanced" else None),
                  split_matches_expected=metrics["eval_names"] == man["eval_names"], metrics=metrics["mean"], n_eval_views=metrics["n_eval_views"], lpips_error=metrics.get("lpips_error"),
                  export_error=export_error, is_smoke=(a.preset == "smoke"),
                  recovered=dict(reevaluation=True, note="Existing checkpoint re-evaluated/exported WITHOUT retraining; dataset rebuilt with the training code; config paths rewritten.",
                                 checkpoint=ck0.name, checkpoint_sha256=ckpt_sha, previous_metrics=prev or None, consistency_checks=checks))
    (out / "run.json").write_text(json.dumps(report, indent=1))
    shutil.copy2(ev / "metrics.json", out / "metrics.json"); shutil.copy2(ev / "renders.zip", out / "renders.zip"); shutil.copy2(cfg, out / "config.yml")
    shutil.copy2(rd / "nerfstudio_models" / ck0.name, out / ck0.name)
    old_log = next(iter((work / "backup").rglob("train.log")), None)
    if old_log:
        shutil.copy2(old_log, out / "train.log")
    for f in sorted((out / "export").glob("*")) if (out / "export").exists() else []:
        shutil.copy2(f, out / f"export_{f.name}")
    if a.render_depth:
        rd_out = out / "rendered_depth"
        if run([sys.executable, "-m", "worker.render_depth", "--config", cfg, "--out", rd_out, "--split", "eval"]) == 0 and rd_out.exists():
            with zipfile.ZipFile(out / "rendered_depth.zip", "w", zipfile.ZIP_STORED) as z:
                for f in sorted(rd_out.iterdir()):
                    z.write(f, f.name)
            print("rendered depth ->", out / "rendered_depth.zip")
        else:
            (out / "rendered_depth_error.txt").write_text((out / "recover.log").read_text(errors="replace")[-3000:]); print("rendered depth FAILED (see rendered_depth_error.txt)")
    rep = recover.recover_one(a.exp, [out], Path(a.out) / "bundles")
    print(json.dumps({k: rep[k] for k in ("experiment", "importable", "missing", "problems", "bundle") if k in rep}, indent=1))
    print("mean metrics (re-evaluation):", json.dumps(metrics["mean"]))
    if prev:
        print("previous stored metrics (kept in run.json):", json.dumps(prev))


if __name__ == "__main__":
    main()
