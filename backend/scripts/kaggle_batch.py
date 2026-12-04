"""Run GPU batch jobs on YOUR free Kaggle quota, fully from this PC (official Kaggle API; no notebook editing, no manual ZIP transfer).
  python backend/scripts/kaggle_batch.py recipes
  python backend/scripts/kaggle_batch.py submit --recipe restore-bench            # official-vs-legacy DiffWater benchmark (no internet, ~1.5 h)
  python backend/scripts/kaggle_batch.py submit --recipe newscene-raw-smoke       # Nerfacto+Splatfacto smoke on the new scene (installs nerfstudio, internet on)
  python backend/scripts/kaggle_batch.py submit --recipe newscene-enhanced-smoke  # enhanced set (DiffWater) + E4/E2 smoke
  python backend/scripts/kaggle_batch.py status --name restore-bench
  python backend/scripts/kaggle_batch.py fetch  --name restore-bench              # downloads + unpacks to runs/kaggle_batch/<name>/
  python backend/scripts/kaggle_batch.py delete --name restore-bench              # removes the kernel + private inputs dataset
Custom: submit --name X --inputs DIR --require images.zip --cmd "python -m worker.train_cli --images {IN}/images.zip ... --out {OUT}" [--bootstrap]
Needs: kaggle_setup.ps1 (token) and kaggle_provision.py --upload (assets) done once. Quota and queue limits of Kaggle's free tier apply."""
import argparse, json, shutil, sys, zipfile
from pathlib import Path

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "backend"))
from app.kaggle_batch import KaggleBatch   # noqa: E402

TRAIN = "python -m worker.train_cli --images {IN}/images.zip --sparse {IN}/sparse_model.zip --exp %s --preset smoke --out {OUT}/runs --render-depth"
RECOVER = "python -m worker.recover_eval --exp %s --backup {IN}/%s.zip --images {IN}/images.zip --sparse {IN}/sparse_model.zip%s --out {OUT}/recovered --trust-checkpoint --render-depth%s"
RECIPES = {
    "restore-bench": dict(files=["runs/colab/restore_bench_inputs.zip"], require=["restore_bench_inputs.zip"], bootstrap=False,
        cmds=["python -c \"import zipfile; zipfile.ZipFile('{IN}/restore_bench_inputs.zip').extractall('{OUT}/rb')\"", "python -m worker.restore_bench diffwater --out {OUT}/rb"],
        note="DiffWater official+legacy on the 8 GPU-arm cases (about 16 runs); then download and run the CPU-side 'eval' stage locally."),
    "newscene-raw-smoke": dict(files=["runs/colab/newscene/images.zip", "runs/colab/newscene/sparse_model.zip"], require=["images.zip", "sparse_model.zip"], bootstrap=True, cmds=[TRAIN % "E3,E1"],
        note="Smoke budget (pipeline validation, NOT a research result). Installs PyTorch/nerfstudio/gsplat/tiny-cuda-nn first (about 30-45 min, internet on)."),
    "newscene-enhanced-smoke": dict(files=["runs/colab/newscene/images.zip", "runs/colab/newscene/sparse_model.zip"], require=["images.zip", "sparse_model.zip"], bootstrap=True,
        cmds=["python -m worker.enhance_cli --images {IN}/images.zip --out {OUT}/enhance --preprocess official --backup-every 5", TRAIN.replace("--images", "--enhanced {OUT}/enhance/enhanced_aligned.zip --images") % "E4,E2"],
        note="DiffWater (official preprocessing) on 20 images (about 1 h on a T4) then E4/E2 smoke."),
    "recover-e1-e4": dict(files=["runs/colab/E1_model_backup.zip", "runs/colab/E2_complete_backup.zip", "runs/colab/E3_complete_backup.zip", "runs/colab/E4_complete_backup.zip",
                                 "runs/colab/images.zip", "runs/colab/sparse_model.zip", "runs/colab/enhanced_aligned.zip"],
        require=["E1_model_backup.zip", "images.zip", "sparse_model.zip", "enhanced_aligned.zip"], bootstrap=True,
        cmds=[RECOVER % ("E1", "E1_model_backup", "", "") , RECOVER % ("E2", "E2_complete_backup", " --enhanced {IN}/enhanced_aligned.zip", ""),
              RECOVER % ("E3", "E3_complete_backup", "", " --no-export"), RECOVER % ("E4", "E4_complete_backup", " --enhanced {IN}/enhanced_aligned.zip", " --no-export")],
        note="NO retraining: re-evaluates the existing IUI3 checkpoints (E1 held-out metrics, E1/E2 point-cloud exports, rendered depth of all four). Private upload ~500 MB of your own data; installs nerfstudio first."),
}
ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="action", required=True)
sub.add_parser("recipes")
s = sub.add_parser("submit"); s.add_argument("--recipe", choices=list(RECIPES)); s.add_argument("--name"); s.add_argument("--inputs"); s.add_argument("--require", action="append", default=[])
s.add_argument("--cmd", action="append", default=[], dest="commands"); s.add_argument("--bootstrap", action="store_true")
s.add_argument("--dry", action="store_true", help="run the kernel WITHOUT executing the commands (checks assets/inputs/extraction only)"); s.add_argument("--no-upload", action="store_true")
for n in ("status", "fetch", "delete"):
    sub.add_parser(n).add_argument("--name", required=True)
a = ap.parse_args()
if a.action == "recipes":
    for k, v in RECIPES.items():
        print(f"{k:26s} {v['note']}")
    sys.exit(0)
kb = KaggleBatch()
if a.action == "submit":
    r = RECIPES.get(a.recipe) if a.recipe else {}
    name = a.name or a.recipe or sys.exit("give --recipe or --name")
    if r.get("files"):      # stage the recipe's files in one folder (originals untouched)
        inputs = root / "runs/kaggle_batch" / name / "inputs"; inputs.mkdir(parents=True, exist_ok=True)
        for f in r["files"]:
            src = root / f
            if not src.exists():
                sys.exit(f"missing input file {src}")
            if not (inputs / src.name).exists() or (inputs / src.name).stat().st_size != src.stat().st_size:
                shutil.copy2(src, inputs / src.name)
    else:
        inputs = Path(a.inputs or sys.exit("--inputs required for a custom job")); inputs = inputs if inputs.is_absolute() else root / inputs
    commands = a.commands or r.get("cmds") or sys.exit("no commands: use --recipe or --cmd")
    out = kb.submit(name, commands, inputs, required_inputs=a.require or r.get("require", []), bootstrap=a.bootstrap or r.get("bootstrap", False), dry=a.dry, upload=not a.no_upload)
    print(json.dumps(out, indent=1)); print("Follow progress with:  python backend/scripts/kaggle_batch.py status --name", out["name"])
elif a.action == "status":
    print(json.dumps(kb.status(a.name), indent=1))
elif a.action == "fetch":
    f = kb.fetch(a.name, root / "runs/kaggle_batch" / a.name / "download")
    dest = f.parent.parent / "result"
    with zipfile.ZipFile(f) as z:
        for m in z.infolist():
            if (dest / m.filename).resolve().parent != dest.resolve() and dest.resolve() not in (dest / m.filename).resolve().parents:
                sys.exit(f"unsafe path in result: {m.filename}")
        z.extractall(dest)
    print("unpacked to", dest); print(json.dumps(json.loads((dest / "batch_status.json").read_text()), indent=1))
elif a.action == "delete":
    kb.delete(a.name); print("deleted kernel and inputs dataset for", a.name)
