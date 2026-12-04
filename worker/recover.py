"""Recovery workflow: turn previously trained results (checkpoints, metrics, renders, PLY exports) into verified import bundles
WITHOUT retraining and without a GPU (CPU, standard library only). Typical use after a Kaggle/Colab session:

  python -m worker.recover --src /path/to/downloaded/results --out recovered [--exp E1]

It scans --src for experiment folders (any folder holding metrics.json and/or step-*.ckpt / *.ply), checks what is really there,
records sha256 of every file, and writes recovered/<EXP>_import_bundle.zip plus recovered/recovery_report.json.
The bundle is uploaded with backend/scripts/import_results.py (or the website's "Import results" button).
Nothing is invented: a missing file is reported as missing, and a bundle without a valid metrics.json is flagged NOT importable."""
import argparse, hashlib, json, math, re, sys, zipfile
from pathlib import Path

KEEP = {"run.json", "metrics.json", "train.log", "config.yml", "renders.zip", "dataset_manifest.json", "enhanced_aligned.zip", "rendered_depth.zip"}
CKPT = re.compile(r"^step-\d+\.ckpt$")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def ply_ok(p):
    try:
        with open(p, "rb") as f:
            head = f.read(65536)
        end = head.find(b"end_header")
        if not head.startswith(b"ply") or end < 0:
            return False, "no PLY header"
        txt = head[:end].decode("ascii", "replace")
        m = re.search(r"element vertex (\d+)", txt)
        if not m or int(m.group(1)) < 1 or "property float x" not in txt:
            return False, "no vertex positions"
        return True, f"{int(m.group(1))} vertices, {'gaussian splat' if 'f_dc_0' in txt else 'point cloud'}"
    except Exception as e:
        return False, str(e)


def metrics_ok(p):
    try:
        m = json.loads(Path(p).read_text())
        for tag in ("own_gt", "original_gt"):
            for k in ("psnr", "ssim", "lpips"):
                v = m["mean"][tag][k]
                if v is not None and not math.isfinite(v):
                    return False, f"mean.{tag}.{k} not finite"
        if int(m["n_eval_views"]) != len(m["eval_names"]):
            return False, "n_eval_views != len(eval_names)"
        return True, f"{m['n_eval_views']} held-out views, step {m.get('checkpoint_step')}"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def find_experiments(src: Path, only=None):
    """Group folders by experiment id (from run.json, else the folder name E1..E4, else config.yml experiment_name)."""
    found = {}
    for d in sorted({p.parent for p in src.rglob("*") if p.is_file() and (p.name in ("metrics.json", "run.json", "config.yml") or CKPT.match(p.name) or p.suffix == ".ply")}):
        exp = None
        if (d / "run.json").exists():
            try:
                exp = json.loads((d / "run.json").read_text()).get("experiment")
            except Exception:
                pass
        if not exp:
            for part in reversed((d.relative_to(src) if d != src else Path(".")).parts):
                if re.fullmatch(r"E[1-4]", part):
                    exp = part; break
        if not exp and (d / "config.yml").exists():
            m = re.search(r"experiment_name:\s*(E[1-4])", (d / "config.yml").read_text(errors="replace"))
            exp = m and m.group(1)
        if exp and (not only or exp in only):
            found.setdefault(exp, []).append(d)
    return found


def recover_one(exp, dirs, out: Path):
    files, notes, problems = {}, [], []
    renders_loose = {}
    for d in dirs:  # a folder may hold a nested outputs/.../nerfstudio_models/step-*.ckpt; collect from the whole subtree of its parent run
        for p in d.iterdir():
            if p.is_file() and (p.name in KEEP or CKPT.match(p.name) or p.suffix == ".ply"):
                files.setdefault(p.name, p)
        if (d / "renders").is_dir():
            renders_loose.update({q.name: q for q in (d / "renders").glob("*.png")})
        for sub in ("nerfstudio_models",):
            for p in d.rglob(f"{sub}/step-*.ckpt"):
                files.setdefault(p.name, p)
        for p in (d / "export").glob("*.ply") if (d / "export").is_dir() else []:
            files.setdefault(f"export_{p.name}" if not p.name.startswith("export_") else p.name, p)
    rep = dict(experiment=exp, source_dirs=[str(d) for d in dirs], present=sorted(files), missing=[], verified={}, importable=False)
    ok, msg = metrics_ok(files["metrics.json"]) if "metrics.json" in files else (False, "metrics.json missing")
    rep["verified"]["metrics.json"] = msg
    if not ok:
        problems.append(f"metrics.json: {msg} -> cannot be imported (no valid evaluation; re-run the evaluation on the GPU host instead)")
    for n in sorted(files):
        if n.endswith(".ply"):
            good, m = ply_ok(files[n]); rep["verified"][n] = m
            if not good:
                problems.append(f"{n}: {m}"); files.pop(n)
        elif CKPT.match(n):
            with open(files[n], "rb") as f:
                good = f.read(2) == b"PK" and files[n].stat().st_size > 1024  # torch checkpoints are zip archives
            rep["verified"][n] = "zip container ok" if good else "NOT a torch zip checkpoint"
            if not good:
                problems.append(f"{n}: not a valid checkpoint file"); files.pop(n)
    for want in ("run.json", "renders.zip", "config.yml", "train.log"):
        if want not in files and not (want == "renders.zip" and renders_loose):
            rep["missing"].append(want)
    if not any(CKPT.match(n) for n in files):
        rep["missing"].append("step-*.ckpt")
    if not any(n.endswith(".ply") for n in files):
        rep["missing"].append("*.ply export (3D viewer will be unavailable for this run)")
    rep["problems"] = problems
    rep["importable"] = ok and "metrics.json" in files
    if rep["importable"]:
        out.mkdir(parents=True, exist_ok=True)
        manifest = dict(experiment=exp, sha256={n: sha(p) for n, p in sorted(files.items())},
                        note="Created by worker.recover from existing artifacts; no retraining, no recomputation.")
        z = out / f"{exp}_import_bundle.zip"
        with zipfile.ZipFile(z, "w", zipfile.ZIP_STORED) as zf:
            for n, p in sorted(files.items()):
                zf.write(p, f"{exp}/{n}")
            if "renders.zip" not in files:
                for n, p in sorted(renders_loose.items()):
                    zf.write(p, f"{exp}/renders/{n}")
            zf.writestr(f"{exp}/import_manifest.json", json.dumps(manifest, indent=1))
        rep["bundle"] = str(z)
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True); ap.add_argument("--out", required=True); ap.add_argument("--exp", help="comma list, e.g. E1,E3")
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    only = set(a.exp.split(",")) if a.exp else None
    exps = find_experiments(src, only)
    if not exps:
        sys.exit("No experiment folders found (looked for metrics.json / run.json / step-*.ckpt / *.ply under --src)")
    reps = [recover_one(e, d, out) for e, d in sorted(exps.items())]
    out.mkdir(parents=True, exist_ok=True)
    (out / "recovery_report.json").write_text(json.dumps(reps, indent=1))
    for r in reps:
        print(f"{r['experiment']}: {'IMPORTABLE -> ' + r['bundle'] if r['importable'] else 'NOT importable'}  missing={r['missing']}  problems={r['problems']}")


if __name__ == "__main__":
    main()
