# GPU for the website: what is permitted, and exactly how to use it

## What needs a GPU / what does not
Needs a GPU: **DiffWater enhancement** (about 175 s per image on a T4; about 2.4 h on this laptop's CPU, measured 4.4 s/step x 2000) and **NeRF / Gaussian-Splatting training**. Does **not**: depth (Depth Anything V2 Small), video frame extraction, COLMAP, the viewer and imported results: they run on the website's own CPU.

## Platform rules (checked 2026-12, secondary sources: confirm on the official pages yourself)
* **Kaggle:** I could not find any Kaggle rule that explicitly allows or forbids exposing a notebook through a tunnel; the terms (kaggle.com/terms) could not be read in full here. Internet access in a notebook is a setting you control. Because permission is unconfirmed, the tunnel option below is **off by default and unverified**: use it only if you read the terms and are satisfied. Nothing here keeps a session alive or works around GPU quotas.
* **Google Colab (free):** the official FAQ lists "file hosting, media serving, or other web service offerings not related to interactive computing with Colab" as **disallowed on free runtimes**, so a web worker/tunnel on free Colab is not an acceptable option. `notebooks/worker_colab_dev.ipynb` is therefore development-only on a paid runtime you are entitled to use that way, or not at all.
* No free hosted GPU service whose terms allow running this worker was verified. Permitted ways to get a *live* worker: a GPU machine you control (own PC, lab/university server, or any paid/credit host you choose) running `worker/Dockerfile` or `uvicorn worker.server:app_factory`.

## Supported workflow that needs no server and no tunnel: offline GPU notebook jobs
You use your own Kaggle GPU notebook the normal way (no inbound connection). The website prepares a job package, the notebook runs the **real DiffWater model** on it, and you import the result.
1. Website -> Enhancement -> choose the unseen image -> **Queue for my own GPU notebook** (appears when no GPU worker is connected).
2. On the job card click **Download the job package** (`aquarecon_job_<id>.zip`).
3. Kaggle: new dataset **aquarecon-jobs** -> upload that zip (Add Data > Upload). Then run the cells below in your existing GPU session.
4. Download `<job_id>_result.zip` from the notebook Output tab; on the same job card choose **Import GPU result**.
The site validates the zip (exactly `output.png` + `run.json`, job id, SHA-256 of the stored input, 256x256 RGB PNG, model `diffwater-uieb`, 2000 steps, checkpoint hash) and marks the job an *offline GPU import*. It cannot cryptographically prove that you ran the model; the label says so.

## Cells (one at a time; no package is installed; the existing environment and checkpoint are kept)
Upload `aquarecon_worker_update.zip` (from `runs/colab/`) as a dataset or into the session first.

<!--nb-->
**Cell 1 - load the updated worker code (hash-verified, old folder backed up)**
```python
import glob, hashlib, json, os, shutil, subprocess, sys, zipfile
UPD = next(iter(glob.glob("/kaggle/input/**/aquarecon_worker_update.zip", recursive=True) + glob.glob("/kaggle/working/**/aquarecon_worker_update.zip", recursive=True)))
cands = glob.glob("/kaggle/working/**/worker/train_cli.py", recursive=True)
REPO = os.path.dirname(os.path.dirname(cands[0])) if cands else "/kaggle/working/aqua"
os.makedirs(REPO, exist_ok=True)
if os.path.isdir(f"{REPO}/worker") and not os.path.isdir(f"{REPO}/worker_old"):
    shutil.copytree(f"{REPO}/worker", f"{REPO}/worker_old")
z = zipfile.ZipFile(UPD); man = json.loads(z.read("MANIFEST.json"))
for rel, h in man["files"].items():
    assert hashlib.sha256(z.read(rel)).hexdigest() == h, f"corrupt: {rel}"
z.extractall(REPO); os.chdir(REPO); sys.path.insert(0, REPO)
for m in [m for m in sys.modules if m == "worker" or m.startswith("worker.")]: del sys.modules[m]
import importlib; importlib.invalidate_caches(); import worker.offline_job, worker.engine
def sh(cmd):
    r = subprocess.run(cmd, shell=True, cwd=REPO); assert r.returncode == 0, cmd
print("worker code from commit", man["git_commit"], "-> REPO =", REPO)
```
**Cell 2 - GPU + DiffWater code + checkpoint check (changes nothing)**
```python
import torch
assert torch.cuda.is_available(), "No GPU: Session options > Accelerator > GPU"
print(torch.cuda.get_device_name(0))
assert os.path.isdir(f"{REPO}/third_party/DiffWater"), "third_party/DiffWater missing: run cell 6 of notebooks/kaggle_setup.ipynb"
ck = glob.glob("/kaggle/**/I860000_E607_gen.pth", recursive=True)
print("checkpoint:", ck[:1] or "not found (the worker will download it from the official Drive id on first use)")
if ck: os.environ["DIFFWATER_CKPT"] = ck[0]
os.environ["AQUA_ROOT"] = REPO
```
**Cell 3 - run the job(s) with the real DiffWater model (2000 steps, ~3 min per image on a T4)**
```python
JOBS = "/kaggle/input/aquarecon-jobs"      # the dataset that holds aquarecon_job_*.zip (adjust)
sh(f"python -m worker.offline_job --packages {JOBS} --out /kaggle/working/results")
print(os.listdir("/kaggle/working/results"))   # download <job_id>_result.zip from the Output tab
```
<!--/nb-->

After the first image is imported, click **Depth: original vs enhanced** on the job card (CPU, automatic, no re-upload).

## Automatic GPU jobs through the official Kaggle API (free, no tunnel, no manual ZIPs)

`EXECUTOR=kaggle` makes the backend submit each restoration job as a private Kaggle notebook (kernel) with the official `kaggle` Python API, poll its status, download the result and import it. Cost: Rs 0 (Kaggle free tier, about 30 GPU hours per week; account must be phone-verified for GPU/internet).

One-time setup (you do this; the assistant cannot log in for you and you must never paste the token into a chat). In PowerShell, from the project folder `D:\capstone`:
1. Browser: kaggle.com -> profile picture -> Settings -> verify your phone number (needed for GPU + internet) -> API -> "Generate New Token". Keep the page open.
2. `powershell -ExecutionPolicy Bypass -File backend\scripts\kaggle_setup.ps1` : paste the token when asked (hidden). It is stored only in `%USERPROFILE%\.kaggle\access_token` (outside the repo, owner-only permissions), verified with the official API, and only your Kaggle user name is printed.
3. `backend\.venv\Scripts\python backend\scripts\kaggle_provision.py` (dry run: builds and verifies the staging folder, uploads nothing), then the same with `--upload` (private dataset `aquarecon-worker-assets`, ~650 MB: worker code, DiffWater code + checkpoint, Real-ESRGAN, `assets_manifest.json` with sha256 of every file). `--status` shows when Kaggle finished processing it (`ready`).
4. `python run_local.py --gpu kaggle --open` (or put `EXECUTOR=kaggle` into `backend\.env`; the launcher never overrides a configured executor). The **GPU page** then shows five separate checks: credentials found, authentication accepted, assets ready/complete/current, submission available, and **GPU verified by a real completed job**. The dataset existing is NOT treated as proof that the GPU works. Re-run `kaggle_provision.py --upload` after any change to `worker/`; the page reports "older worker code" until you do.

Honest limits: the token never leaves the server (admin only, never returned to the browser); Kaggle adds queue/start-up latency (minutes), there is no step counter (progress is phase-based), a session cannot be force-stopped through the API (cancel stops tracking and deletes the kernel), and the weekly quota is shared with your manual notebooks. If the quota is exhausted or the account is unverified the job fails with that reason; the offline ZIP workflow above remains the fallback. Tested so far: the plumbing against a fake of the official API, plus the real kernel script run locally against both Kaggle zip layouts. Not yet proven: a live push/run on your account (your first real job does that and flips check 5). Jobs are processed one at a time (never more than one Kaggle session from this site). Kaggle's free tier is meant for your own ML work: keep this a personal/capstone workflow, do not expose it as a public GPU service, and read Kaggle's current Terms of Use and notebook quota page yourself (I could not confirm from an official page that scripted `kernels push` is treated differently from the UI).

## Restoration modes and what they can honestly claim
- `aligned` (default): original resolution and aspect; DiffWater colour/tone correction (official `three_c` preprocessing) applied as a residual. Blur is not removed.
- `advanced`: aligned + Real-ESRGAN x4plus detail restoration (scale 1/2/4). Added detail is a learned prior (plausible, not measured). 
- `detail`: Real-ESRGAN only, CPU-capable (<= 0.5 MP on CPU), no GPU.
- `standard`: raw DiffWater 256x256 output.
Multi-view 3D training uses `aligned` only (detail synthesis is not view-consistent). Metrics shown for an unseen photo are no-reference proxies (UIQM/UCIQE/sharpness), never fidelity; full-reference numbers exist only for the synthetic-degradation benchmark (`python -m worker.restore_bench`).

## Live worker (only on a machine you control, or a tunnel you have confirmed is permitted)
The website talks to `worker/server.py` (FastAPI, bearer token: `/health`, `/jobs`, `/sfm`, `/train`). On your own GPU host:
`set WORKER_TOKEN=<random 32+ chars>` then `python -m uvicorn worker.server:app_factory --factory --host 0.0.0.0 --port 8001` behind HTTPS (reverse proxy / your provider's HTTPS endpoint).
Website: sign in as the **administrator** -> GPU Worker page -> paste URL + token -> *Test & connect*; if the page shows "checkpoint missing" press *Download / load model*.
Security: only the administrator (first account on a local install, or `ADMIN_EMAILS`) can test/connect/disconnect; destinations must be https and public (loopback only for local development); the token is kept server-side and never shown again; in production this is disabled unless `ALLOW_WORKER_CONFIG=true`. Switching or disconnecting while jobs run on the worker needs a confirmation and marks those jobs failed with a clear reason; disconnect restores the previous local configuration.
If you decide a Kaggle tunnel is acceptable, the earlier cell is kept in git history (docs/GPU_WORKER.md at commit 9b0f4bb): it is intentionally no longer promoted.

## New scene (3D) on the GPU
Same idea, using the training CLI in your own notebook (no server): see "Exact Kaggle cells for a NEW scene" below.

## Exact Kaggle cells for a NEW scene / new image WITHOUT the tunnel (after Cell A of KAGGLE_FULL_RUNS.md defined `REPO` and `sh`)
Inputs from the website: for your scene's results page download `sparse_model.zip` and the inputs (`frames.zip` for a video, or zip your photos yourself - names must equal those in the COLMAP model); upload them as a Kaggle dataset/input (`NEW`).
```python
NEW = "/kaggle/input/newscene"; OUT = "/kaggle/working/newscene"       # adjust
```
**N1 - DiffWater on any new image(s)** (real model, 2000 steps, ~175 s/image on a T4; resumable):
```python
sh(f"python -m worker.enhance_cli --images {NEW}/images.zip --out {OUT}/enhance --backup-every 1")   # images.zip = your new photos
sh(f"ls -la {OUT}/enhance")
```
**N2 - raw reconstruction of the new scene, smoke budget** (Splatfacto E3 and Nerfacto E1; use `--preset full` only after smoke passes):
```python
for e in ("E3", "E1"):
    sh(f"python -m worker.train_cli --images {NEW}/frames.zip --sparse {NEW}/sparse_model.zip --exp {e} --preset smoke --out {OUT}/runs --render-depth")
```
**N3 - enhanced reconstruction of the same scene** (generates the aligned enhanced set from N1's model on the GPU, then trains; identical settings to N2):
```python
for e in ("E4", "E2"):
    sh(f"python -m worker.train_cli --images {NEW}/frames.zip --sparse {NEW}/sparse_model.zip --exp {e} --preset smoke --out {OUT}/runs --render-depth")
sh(f"cd {OUT} && zip -qr -0 newscene_results.zip runs && ls -la newscene_results.zip")   # download from the Output tab
```
Import: website -> scene results page -> *Import real results*, or `python backend/scripts/import_colab.py --src <extracted> --api http://127.0.0.1:8000`.

## Automatic batch jobs (training, benchmark, recovery) from this PC
`backend/scripts/kaggle_batch.py` uploads the job inputs as a private dataset (zip files are renamed `.zip.bin` because Kaggle may auto-extract `.zip` uploads; the kernel restores the names), pushes one GPU kernel, and later downloads `batch_result.zip`. Needs steps 1-3 above done once.
```
python backend/scripts/kaggle_batch.py recipes
python backend/scripts/kaggle_batch.py submit --recipe restore-bench --dry     # checks assets/inputs/extraction on Kaggle WITHOUT running the commands (minutes, almost no GPU)
python backend/scripts/kaggle_batch.py submit --recipe restore-bench           # official-vs-legacy DiffWater on 8 cases (~1.5 h GPU, no internet)
python backend/scripts/kaggle_batch.py status --name restore-bench
python backend/scripts/kaggle_batch.py fetch  --name restore-bench             # -> runs/kaggle_batch/restore-bench/result/
```
Then copy `result/rb/dw_cache/*` into `runs/restore_bench/dw_cache/` and run `python -m worker.restore_bench eval --out runs/restore_bench` (CPU). The historical CPU metrics (`bench.json`) are overwritten only by that command: copy the old file first if you want to keep it (`runs/restore_bench/bench.json` -> `bench_cpu_arms.json`).
Other recipes: `newscene-raw-smoke` (Nerfacto+Splatfacto smoke on JapaneseGardens-RedSea; installs nerfstudio first via `worker/kaggle_bootstrap.py`, 30-45 min before training; NOT yet executed end to end), `newscene-enhanced-smoke`, `recover-e1-e4` (no retraining: E1 held-out evaluation, E1/E2 point clouds, rendered depth). Smoke budgets are pipeline checks, never research results. The 30k-step experiments are not started until restoration quality and the automatic workflow are verified.
Limits: kernels cannot be stopped through the API (delete only removes them); if a session hits Kaggle's limits the log in `batch_result.zip`/on kaggle.com shows why. The offline notebook cells above remain the fallback.
