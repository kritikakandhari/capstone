# Kaggle cells (run IN ORDER, in your existing session; no dependency is reinstalled)

Files you need in the session (Add data / upload): `aquarecon_worker_update.zip` (64 KB, built by `backend/scripts/make_worker_update.py`), plus the files you already have:
`images.zip`, `sparse_model.zip`, `enhanced_aligned.zip`, `E1_model_backup.zip`, `E2_complete_backup.zip` (E3/E4 backups optional). Never regenerate the enhanced images: `enhanced_aligned.zip` is reused.
Do not restart or interrupt a running training cell; paste these into NEW cells and run them after it finishes (Nerfstudio needs the GPU).

## Cell A - load the updated worker code into the existing session (pure Python, hash-verified, old folder backed up)
```python
import glob, hashlib, json, os, shutil, sys, zipfile
UPD = next(iter(glob.glob("/kaggle/input/**/aquarecon_worker_update.zip", recursive=True) + glob.glob("/kaggle/working/**/aquarecon_worker_update.zip", recursive=True)))
cands = glob.glob("/kaggle/working/**/worker/train_cli.py", recursive=True)
REPO = os.path.dirname(os.path.dirname(cands[0])) if cands else "/kaggle/working/aquarecon"
os.makedirs(REPO, exist_ok=True)
if os.path.isdir(f"{REPO}/worker") and not os.path.isdir(f"{REPO}/worker_old"):
    shutil.copytree(f"{REPO}/worker", f"{REPO}/worker_old")          # rollback copy
z = zipfile.ZipFile(UPD); man = json.loads(z.read("MANIFEST.json"))
for rel, h in man["files"].items():
    assert hashlib.sha256(z.read(rel)).hexdigest() == h, f"corrupt: {rel}"
z.extractall(REPO)
os.chdir(REPO); sys.path.insert(0, REPO)
for m in [m for m in sys.modules if m == "worker" or m.startswith("worker.")]:
    del sys.modules[m]                                                # drop stale imports of the old code
import importlib; importlib.invalidate_caches()
import worker.recover_eval, worker.render_depth, worker.train_cli, worker.consistency   # import check
print("worker updated from commit", man["git_commit"], "-> REPO =", REPO)
def sh(cmd):
    import subprocess; r = subprocess.run(cmd, shell=True, cwd=REPO); assert r.returncode == 0, cmd
```

## Cell B - inputs + integrity (identical data for every run)
```python
IN  = "/kaggle/input/aquarecon"        # <- folder that holds the files listed above (adjust)
OUT = "/kaggle/working"
EXPECT = {"images.zip": "fca4baa2ed8f5cc2cd576158e295ae67454f174427ae61241b375c070d0a4324",
          "sparse_model.zip": "43cfa286f1d30fad3ecc8c8852a5a7c6db1a9b2af1b7803e4984ae27fce0f733",
          "enhanced_aligned.zip": "787eb09e0ca44a4869281f52d8365d98dc7ac851d27e92d60d2a633be8db1fe0"}
for n, h in EXPECT.items():
    assert hashlib.sha256(open(f"{IN}/{n}", "rb").read()).hexdigest() == h, f"{n} differs from the smoke-run input: STOP"
print("inputs identical to the smoke runs")
```

## Cell C - recover E1: held-out evaluation + NeRF point cloud (no retraining; also extracts rendered depth)
```python
sh(f"python -m worker.recover_eval --exp E1 --backup {IN}/E1_model_backup.zip --images {IN}/images.zip --sparse {IN}/sparse_model.zip "
   f"--out {OUT}/recovered --trust-checkpoint --render-depth")
```
It refuses to evaluate if the rebuilt held-out names / COLMAP hashes differ from the backup's own manifest, prints the checkpoint sha256, writes `recovered/bundles/E1_import_bundle.zip`.

## Cell D - recover E2: NeRF point cloud (+ re-evaluation labelled `recovered.reevaluation`, old metrics kept inside; rendered depth)
```python
sh(f"python -m worker.recover_eval --exp E2 --backup {IN}/E2_complete_backup.zip --images {IN}/images.zip --sparse {IN}/sparse_model.zip "
   f"--enhanced {IN}/enhanced_aligned.zip --out {OUT}/recovered --trust-checkpoint --render-depth")
```

## Cell E - (optional, cheap) re-evaluate + extract rendered depth for the E3/E4 smoke checkpoints so they also store colour-corrected metrics
```python
for e in ("E3", "E4"):
    extra = f"--enhanced {IN}/enhanced_aligned.zip" if e == "E4" else ""
    sh(f"python -m worker.recover_eval --exp {e} --backup {IN}/{e}_complete_backup.zip --images {IN}/images.zip --sparse {IN}/sparse_model.zip {extra} "
       f"--out {OUT}/recovered --trust-checkpoint --no-export --render-depth")
```

## Cell F - back up everything recovered (download this)
```python
sh(f"cd {OUT} && mkdir -p backups && zip -r -0 backups/recovered_results.zip recovered/bundles recovered/E1 recovered/E2 && ls -la backups")
```

## Cell G - background checkpoint backup while the full runs train (start once, before Cell H)
```python
import threading, time
def _bk():
    while True:
        time.sleep(600)
        for c in glob.glob(f"{OUT}/full/_work/aquarecon_train/*/outputs/*/*/run/nerfstudio_models/step-*.ckpt"):
            d = f"{OUT}/backups/ckpt/{c.split('/outputs/')[1].split('/')[0]}"; os.makedirs(d, exist_ok=True); shutil.copy2(c, d)
threading.Thread(target=_bk, daemon=True).start()
def run_full(e):
    """30,000 its, downscale 1, seed 42, every 8th view held out - identical for E1-E4. Backs up after the experiment (checkpoint, export, renders, depth)."""
    sh(f"python -m worker.train_cli --images {IN}/images.zip --sparse {IN}/sparse_model.zip --enhanced {IN}/enhanced_aligned.zip "
       f"--exp {e} --preset full --out {OUT}/full --render-depth")
    os.makedirs(f"{OUT}/backups", exist_ok=True)
    sh(f"cd {OUT}/full && zip -r -0 {OUT}/backups/{e}_full_backup.zip {e} && ls -la {OUT}/backups/{e}_full_backup.zip")
```

## Cells H1-H4 - the four full experiments, ONE PER CELL (each ends with its own downloadable backup)
```python
run_full("E3")      # H1: original + Splatfacto
```
```python
run_full("E4")      # H2: enhanced + Splatfacto (reuses enhanced_aligned.zip)
```
```python
run_full("E1")      # H3: original + Nerfacto
```
```python
run_full("E2")      # H4: enhanced + Nerfacto (reuses enhanced_aligned.zip)
```
A failed depth render writes `rendered_depth_error.txt` and does not stop a run. Rendered depth is in scene units (NOT metres). No full-run duration has been measured (smoke Splatfacto training: 63 s / 2,000 its). There is no automatic resume of an interrupted run: re-run that experiment's cell (checkpoint copies are in `backups/ckpt`).

## Cell I - final bundles
```python
sh(f"python -m worker.recover --src {OUT}/full --out {OUT}/full_bundles")
sh(f"cd {OUT} && zip -r -0 backups/full_bundles.zip full_bundles && ls -la backups")
```
Download from `/kaggle/working/backups/`: `recovered_results.zip`, `full_bundles.zip` and the `E?_full_backup.zip` files.

## Import into the website (on your laptop)
```
cd D:\capstone
:: unzip recovered_results.zip into runs\colab\recovered\ and full_bundles.zip into runs\colab\full\
python backend\scripts\import_colab.py --src runs\colab\recovered --dry-run
python backend\scripts\import_colab.py --src runs\colab\recovered --api http://127.0.0.1:8001
python backend\scripts\import_colab.py --src runs\colab\full --api http://127.0.0.1:8001
```
(use the API port printed by `start_aquarecon.bat`; existing smoke imports are never overwritten: the new E1/E2 runs are added next to them, full runs are stored as preset `full` and preferred in the comparison.)


## Optional (needs your approval, separate from E1-E4): E5 = consistency-calibrated enhanced images

`python -m worker.consistency_ablation` (CPU, already run locally) writes `runs/p9_ablation_b/images` (not the DiffWater images). Training Nerfacto/Splatfacto on that set would be an extra GPU run with the same settings as E1-E4; do it only if you decide the local proxy result justifies it, and report it as an ablation, never as part of the E1-E4 comparison.
