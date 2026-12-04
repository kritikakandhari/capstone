"""Automatic GPU execution through the OFFICIAL Kaggle API (kaggle>=2): each enhancement job becomes a private Kaggle script kernel with GPU enabled
that runs the real DiffWater model; the backend polls its status and downloads the output. No tunnel, no inbound connection, no interaction.
Same interface as RemoteExecutor (submit/state/result/cancel/discard/health), so the existing runner, progress, retry and recovery code is reused.

Credentials: KAGGLE_API_TOKEN (or KAGGLE_USERNAME + KAGGLE_KEY) in the SERVER environment only; the browser never sees them.
One-time provisioning of the private assets dataset (worker code, DiffWater repo + checkpoint, Real-ESRGAN): backend/scripts/kaggle_provision.py.
Honest limits: a run is queued by Kaggle (start-up latency of minutes, GPU quota ~30 h/week, session limits), the API gives status (queued/running/
complete/error) and logs but no exact step counter, and a running kernel cannot be force-stopped through the API (cancel deletes the kernel; the
session may still finish and use quota). Respect Kaggle's terms and quotas; nothing here bypasses them."""
import base64, contextlib, hashlib, io, json, os, re, tempfile, time, uuid
from pathlib import Path

from .config import Settings, get_settings
from .executors import Unreachable
from . import gpu_results

KERNEL_TEMPLATE = r'''
import base64, glob, hashlib, io, json, os, shutil, sys, time, zipfile
JOB = json.loads(base64.b64decode("%(job_b64)s").decode())
REPO = "/kaggle/working/aqua"; os.makedirs(REPO + "/third_party/DiffWater", exist_ok=True)
def _hits(pat): return sorted(glob.glob("/kaggle/input/**/" + pat, recursive=True))
# Kaggle may keep an uploaded .zip as a file OR extract it when the dataset is created: accept both layouts.
upd = _hits("aquarecon_worker_update.zip")
if upd:
    zipfile.ZipFile(upd[0]).extractall(REPO); print("worker code: from zip", upd[0])
else:
    m = _hits("worker/engine.py"); assert m, "worker code missing in the assets dataset (run kaggle_provision.py --upload)"
    base = m[0][: -len("worker/engine.py")]
    for sub in ("worker", "backend", "MANIFEST.json"):
        if os.path.isdir(base + sub): shutil.copytree(base + sub, REPO + "/" + sub, dirs_exist_ok=True)
        elif os.path.isfile(base + sub): shutil.copy(base + sub, REPO + "/" + sub)
    print("worker code: extracted layout at", base)
dwz = _hits("diffwater_repo.zip")
if dwz:
    zipfile.ZipFile(dwz[0]).extractall(REPO + "/third_party")
else:
    m = _hits("DiffWater/model/ddpm_modules/diffusion.py"); assert m, "DiffWater code missing in the assets dataset"
    shutil.copytree(m[0][: -len("/model/ddpm_modules/diffusion.py")], REPO + "/third_party/DiffWater/DiffWater", dirs_exist_ok=True)
if os.path.isfile(REPO + "/MANIFEST.json"):   # verify the worker bundle (hashes recorded when it was built)
    man = json.load(open(REPO + "/MANIFEST.json"))
    for rel, h in man["files"].items():
        assert hashlib.sha256(open(REPO + "/" + rel, "rb").read()).hexdigest() == h, "worker file corrupt: " + rel
ck = _hits("I860000_E607_gen.pth"); assert ck, "DiffWater checkpoint missing in the assets dataset"
os.environ.update(AQUA_ROOT=REPO, DIFFWATER_CKPT=ck[0]); sys.path.insert(0, REPO); os.chdir(REPO)
import torch; assert torch.cuda.is_available(), "NO_GPU: the kernel was not given a GPU"
from worker import offline_job
from worker.engine import DiffWaterEngine
pkg = "/kaggle/working/pkg.zip"
with zipfile.ZipFile(pkg, "w") as z:
    z.writestr("input_256.png", base64.b64decode(JOB["input_png_b64"]))
    z.writestr("job.json", json.dumps(dict(schema=1, job_id=JOB["job_id"], input_name="input.png", seed=JOB["seed"], input_sha256=JOB["input_sha256"])))
eng = DiffWaterEngine(preprocess=JOB["preprocess"]); eng.load()
dest = offline_job.run_package(eng, pkg, "/kaggle/working/out")
shutil.copy(dest, "/kaggle/working/result.zip"); shutil.rmtree("/kaggle/working/out"); os.remove(pkg); shutil.rmtree(REPO, ignore_errors=True)
print("AQUARECON_DONE")
'''


CRLF, LF = b"\r\n", b"\n"
ASSET_FILES = ("aquarecon_worker_update.zip", "diffwater_repo.zip", "I860000_E607_gen.pth", "RealESRGAN_x4plus.pth", "assets_manifest.json")


def credential_source():
    """Where Kaggle credentials WOULD come from (presence only: values are never read into logs or returned): 'env', 'file', or None."""
    if os.environ.get("KAGGLE_API_TOKEN") or (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")):
        return "env"
    home = Path(os.environ.get("KAGGLE_CONFIG_DIR") or Path.home() / ".kaggle")
    if (home / "access_token").is_file() or (home / "kaggle.json").is_file():
        return "file"
    return None


def worker_tree_sha256(root: Path | None = None) -> str:
    """Fingerprint of the worker code that the kernel will run (same LF-normalised files make_worker_update.py bundles)."""
    root = root or Path(__file__).resolve().parents[2]
    files = sorted((root / "worker").glob("*.py")) + [root / "backend/scripts/diffwater_infer.py"]
    h = hashlib.sha256()
    for p in files:
        h.update(p.relative_to(root).as_posix().encode() + b":" + hashlib.sha256(p.read_bytes().replace(CRLF, LF)).digest())
    return h.hexdigest()


class KaggleExecutor:
    kind = "kaggle"
    min_poll_s = 15          # do not hammer the Kaggle API
    lost_after_s = 900       # tolerate transient API/network errors for 15 minutes before failing the job

    def __init__(self, s: Settings, api=None):
        self.s = s
        self._api = api
        self._user = None
        self._diag = (0.0, None)
        self._cache = {}                    # rid -> (png, meta) once downloaded and validated
        self.runs = Path(s.local_storage_dir).resolve().parent / "kaggle_runs"

    # -- API plumbing ---------------------------------------------------------------------------------------
    @property
    def api(self):
        if self._api is None:
            if credential_source() is None:
                raise Unreachable("No Kaggle credentials found on the server (run backend/scripts/kaggle_setup.ps1 once).")
            try:
                with contextlib.redirect_stdout(io.StringIO()):   # importing kaggle already tries to authenticate and prints help text
                    from kaggle.api.kaggle_api_extended import KaggleApi
                    a = KaggleApi()
                    a.authenticate()
            except BaseException as e:   # kaggle's authenticate() calls exit(1) (SystemExit) on failure: never let that stop the server
                raise Unreachable(f"Kaggle authentication failed ({type(e).__name__}): token missing, invalid or expired.")
            self._api = a
        return self._api

    def _call(self, fn, *a, **kw):
        try:
            return fn(*a, **kw)
        except Unreachable:
            raise
        except Exception as e:   # network / API errors: runner treats Unreachable as transient and retries until WORKER_LOST_AFTER_S
            raise Unreachable(f"{type(e).__name__}: {str(e)[:200]}")

    def _owner(self):
        """Account name: taken from the authenticated token itself (Kaggle introspects it); KAGGLE_USERNAME, if set, must agree."""
        if self._user is None:
            u = (self.api.get_config_value("username") or "").strip()
            cfg = (self.s.kaggle_username or "").strip()
            if cfg and u and cfg.lower() != u.lower():
                raise RuntimeError(f"KAGGLE_USERNAME ('{cfg}') does not match the authenticated Kaggle account ('{u}').")
            self._user = u or cfg
            if not self._user:
                raise Unreachable("Kaggle account name unknown (authentication did not report one).")
        return self._user

    def _slug(self, rid):
        return f"{self._owner()}/{rid}"

    # -- executor interface -----------------------------------------------------------------------------------
    def submit(self, data: bytes, seed=0, preprocess="official") -> str:
        rid = "aquarecon-" + uuid.uuid4().hex[:12]
        job = dict(job_id=rid, seed=int(seed), preprocess=preprocess, input_sha256=gpu_results.sha256(data), input_png_b64=base64.b64encode(data).decode())
        if len(data) > 400_000:
            raise RuntimeError("input too large for an embedded kernel job")
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "script.py").write_text(KERNEL_TEMPLATE % dict(job_b64=base64.b64encode(json.dumps(job).encode()).decode()), encoding="utf-8")
            (d / "kernel-metadata.json").write_text(json.dumps(dict(
                id=self._slug(rid), title=rid.replace("-", " "), code_file="script.py", language="python", kernel_type="script", is_private=True,
                enable_gpu=True, enable_internet=False, dataset_sources=[f"{self._owner()}/{self.s.kaggle_assets_slug}"], competition_sources=[], kernel_sources=[], model_sources=[])))
            resp = self._call(self.api.kernels_push, str(d), timeout=str(self.s.kaggle_timeout_s), acc=self.s.kaggle_accelerator)
            # kernels_push does NOT raise for a rejected save: the response carries the error / invalid sources
            err = getattr(resp, "error", None)
            bad = list(getattr(resp, "invalid_dataset_sources", None) or [])
            if err or bad:
                raise RuntimeError("Kaggle rejected the GPU job: " + (str(err) if err else f"dataset not accessible: {bad}. Run backend/scripts/kaggle_provision.py --upload first.")[:300])
        self.runs.mkdir(parents=True, exist_ok=True)
        (self.runs / f"{rid}.json").write_text(json.dumps(dict(input_sha256=job["input_sha256"], submitted=time.time())))
        return rid

    @staticmethod
    def _status_name(st):
        x = getattr(st, "status", st)
        return re.sub(r"^.*\.", "", str(x)).upper()

    def _side(self, rid, **upd):
        f = self.runs / f"{rid}.json"
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            d = {}
        if upd:
            d.update(upd)
            try:
                self.runs.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(d))
            except OSError:
                pass
        return d

    def _give_up(self, rid, why):
        try:   # our own job that never got a GPU: remove it so it cannot start later and silently use free quota
            self._call(self.api.kernels_delete, self._slug(rid), no_confirm=True)
        except Unreachable:
            pass
        return dict(status="failed", error=why)

    def state(self, rid):
        if rid in self._cache:
            return dict(status="succeeded", step=2000, total=2000, meta=self._cache[rid][1])
        st = self._call(self.api.kernels_status, self._slug(rid))
        name = self._status_name(st)
        side = self._side(rid); now = time.time(); url = f"https://www.kaggle.com/code/{self._slug(rid)}"
        if name in ("QUEUED", "NEW_SCRIPT", "NEW", ""):
            waited = now - side["submitted"] if side.get("submitted") else None
            if waited is not None and waited > self.s.kaggle_queue_timeout_s:
                return self._give_up(rid, f"Kaggle did not start the GPU job within {int(self.s.kaggle_queue_timeout_s / 60)} min (it stayed queued) and it was cancelled. "
                                          "Kaggle gives free GPUs on availability: check your remaining GPU quota (kaggle.com -> your profile -> Settings/quota), stop any open GPU notebook "
                                          "sessions (free accounts run at most 2 GPU sessions), then try again later or use the offline workflow. Nothing was charged.")
            m = f"Queued on Kaggle" + (f" for {int(waited // 60)} min" if waited is not None else "") + " (Kaggle starts free GPU jobs when a GPU is available)"
            return dict(status="queued", step=0, total=2000, message=m, url=url)
        if name in ("RUNNING", "STARTING"):
            if not side.get("running_since"):
                side = self._side(rid, running_since=now)
            ran = now - side["running_since"]
            if ran > self.s.kaggle_timeout_s + 900:
                return self._give_up(rid, f"The Kaggle session ran longer than {int(self.s.kaggle_timeout_s / 60)} min without producing a result and was cancelled.")
            return dict(status="running", step=0, total=None, message=f"Running on a Kaggle GPU for {int(ran // 60)} min (the API gives no step counter)", progress_known=False, url=url)
        if name == "COMPLETE":
            png, meta = self._fetch(rid)
            self._cache[rid] = (png, meta)
            return dict(status="succeeded", step=2000, total=2000, meta=meta)
        if name in ("CANCEL_REQUESTED", "CANCEL_ACKNOWLEDGED", "CANCELLED", "CANCELED"):
            return dict(status="cancelled")
        msg = str(getattr(st, "failure_message", "") or getattr(st, "failureMessage", "") or "")[:300]
        return dict(status="failed", error=f"Kaggle kernel ended with status {name}. {msg}".strip())

    def _fetch(self, rid):
        with tempfile.TemporaryDirectory() as d:
            self._call(self.api.kernels_output, self._slug(rid), d, file_pattern=r"^result\.zip$", quiet=True)
            f = next(iter(Path(d).rglob("result.zip")), None)
            if f is None:
                raise RuntimeError("Kaggle kernel finished without result.zip (see its log on kaggle.com)")
            side = self.runs / f"{rid}.json"
            sha = json.loads(side.read_text()).get("input_sha256") if side.exists() else None
            raw = f.read_bytes()
        # input hash check against what WE submitted (None only if the side file is missing after a data move)
        png, meta = gpu_results.validate_result_zip(raw, rid, None)
        if sha:
            run = json.loads(__import__("zipfile").ZipFile(io.BytesIO(raw)).read("run.json"))
            if run.get("input_sha256") != sha:
                raise RuntimeError("Result does not belong to the submitted image (input hash mismatch)")
        self._mark_verified(rid)
        meta = {**meta, "source": "kaggle_api", "note": "Executed automatically on a private Kaggle GPU kernel via the official Kaggle API."}
        return png, meta

    def result(self, rid) -> bytes:
        if rid not in self._cache:
            self.state(rid)
        return self._cache[rid][0]

    def cancel(self, rid):
        try:   # the API has no 'stop session': deleting the kernel is the only supported action; quota may still be used by a session already running
            self._call(self.api.kernels_delete, self._slug(rid), no_confirm=True)
        except Unreachable:
            pass

    def discard(self, rid):
        self._cache.pop(rid, None)
        try:
            self._call(self.api.kernels_delete, self._slug(rid), no_confirm=True)
        except Unreachable:
            pass

    # -- readiness ------------------------------------------------------------------------------------------
    @property
    def _verified_file(self):
        return self.runs / "gpu_verified.json"

    def _mark_verified(self, rid):
        try:
            self.runs.mkdir(parents=True, exist_ok=True)
            self._verified_file.write_text(json.dumps(dict(at=time.time(), kernel=rid)))
        except OSError:
            pass

    def last_verified(self):
        try:
            return json.loads(self._verified_file.read_text())
        except (OSError, ValueError):
            return None

    def diagnose(self, max_age=300.0) -> dict:
        """Layered readiness, each layer from a REAL API call: credentials -> authentication -> assets dataset (ready + expected files + current worker
        code) -> a job that actually completed on a Kaggle GPU. `submit_ready` never implies `gpu_verified`."""
        t, d = self._diag
        if d is not None and time.monotonic() - t < max_age:
            d["verified_job"] = self.last_verified(); d["gpu_verified"] = bool(d["verified_job"])
            return d
        src = credential_source()
        d = dict(credentials=dict(ok=self._api is not None or src is not None, source=src), auth=dict(ok=False), assets=dict(ok=False), submit_ready=False,
                 gpu_verified=False, accelerator=self.s.kaggle_accelerator, verified_job=self.last_verified())
        d["gpu_verified"] = bool(d["verified_job"])
        if not d["credentials"]["ok"]:
            d["next"] = "Run backend/scripts/kaggle_setup.ps1 (one-time, in PowerShell) to store your Kaggle token safely."
        else:
            try:
                owner = self._owner(); d["auth"] = dict(ok=True, user=owner)
                slug = f"{owner}/{self.s.kaggle_assets_slug}"
                st = str(self._call(self.api.dataset_status, slug)).lower()
                a = dict(ok=False, dataset=slug, status=st, files=[], missing=[])
                if st == "ready":
                    names = self._list_dataset_files(slug)
                    a["files"] = names[:60]; a["n_files"] = len(names)
                    a["missing"] = [n for n in ("I860000_E607_gen.pth", "assets_manifest.json") if n not in names]
                    # Kaggle keeps an uploaded .zip OR extracts it into a folder named after it: either layout counts
                    a["worker_code_present"] = "aquarecon_worker_update.zip" in names or any(x.endswith("worker/engine.py") for x in names)
                    a["diffwater_code_present"] = "diffwater_repo.zip" in names or any(x.endswith("DiffWater/model/ddpm_modules/diffusion.py") for x in names)
                    man = self._remote_manifest(slug)
                    a["worker_code_current"] = (man.get("worker_tree_sha256") == worker_tree_sha256()) if man else None
                    a["ok"] = not a["missing"] and a["worker_code_present"] and a["diffwater_code_present"] and a["worker_code_current"] is True
                    if a["worker_code_current"] is False:
                        d["next"] = "The assets dataset holds OLDER worker code. Re-run backend/scripts/kaggle_provision.py --upload."
                    elif not a["ok"]:
                        d["next"] = f"Assets dataset incomplete (missing: {a['missing'] or 'worker/DiffWater code or manifest'}). Re-run kaggle_provision.py --upload."
                else:
                    d["next"] = f"Assets dataset is not ready (status: {st}). Run kaggle_provision.py --upload, then wait a few minutes for Kaggle to process it."
                d["assets"] = a
            except Unreachable as e:
                d["auth"] = dict(ok=False, error=str(e)); d["next"] = "Kaggle authentication/network problem: " + str(e)
            except RuntimeError as e:
                d["auth"] = dict(ok=False, error=str(e)); d["next"] = str(e)
        d["submit_ready"] = bool(d["auth"]["ok"] and d["assets"].get("ok"))
        if d["submit_ready"] and not d["gpu_verified"]:
            d["next"] = "Submission is possible, but no job has completed on a Kaggle GPU yet: run one real enhancement to verify (uses free quota)."
        self._diag = (time.monotonic(), d)
        return d

    def _list_dataset_files(self, slug, max_pages=60):
        """All file names of the dataset (the API is paginated: the default page holds only 20 entries)."""
        names, token = [], None
        for _ in range(max_pages):
            resp = self._call(self.api.dataset_list_files, slug, page_token=token, page_size=200)
            names += [f.name for f in (getattr(resp, "dataset_files", None) or getattr(resp, "files", None) or [])]
            token = getattr(resp, "next_page_token", None) or getattr(resp, "nextPageToken", None)
            if not token:
                break
        return names

    def _remote_manifest(self, slug):
        try:
            with tempfile.TemporaryDirectory() as td:
                self._call(self.api.dataset_download_file, slug, "assets_manifest.json", td, force=True, quiet=True)
                f = next(iter(Path(td).rglob("assets_manifest.json")), None)
                return json.loads(f.read_text()) if f else {}
        except Exception:
            return {}

    def health(self) -> dict:
        d = self.diagnose()
        if d["submit_ready"]:
            msg = ("Kaggle GPU ready (verified by a completed job). Jobs start after Kaggle's queue: typically several minutes per image." if d["gpu_verified"] else
                   "Kaggle submission is available but GPU execution is NOT verified yet: the first real job proves it.")
            return dict(ready=True, state="ready" if d["gpu_verified"] else "unverified", message=msg, gpu="Kaggle GPU (assigned per run)",
                        model_loaded=None, checkpoint_present=True, detail=d)
        state = "not_configured" if not d["credentials"]["ok"] else ("unreachable" if not d["auth"]["ok"] else "assets_missing")
        return dict(ready=False, state=state, message=d.get("next") or "Kaggle automatic GPU is not available.", detail=d)
