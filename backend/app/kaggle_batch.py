"""Automatic Kaggle BATCH jobs (training, restoration benchmark, E1/E2 recovery ...) through the official Kaggle API: no notebook editing, no manual ZIP
transfer. One batch = a private inputs dataset + one GPU script kernel that (optionally) bootstraps nerfstudio, runs your commands, and packages /kaggle/working/out
and a log into batch_result.zip, which `fetch` downloads. Reuses KaggleExecutor for authentication, account name and the assets dataset (worker code + DiffWater).

Input .zip files are uploaded as '<name>.zip.bin' because Kaggle may auto-extract archives with a .zip extension; the kernel restores the real names into {IN}.
Honest limits: free-tier queue and weekly quota apply; a running session cannot be stopped through the API (delete only removes the kernel); package installation
for NeRF/3DGS (worker/kaggle_bootstrap.py) was written from the pins of a verified manual session but has not yet been executed end to end by this workflow."""
import base64, json, re, shutil, tempfile, time
from pathlib import Path

from .config import Settings, get_settings
from .kaggle_exec import KERNEL_TEMPLATE, KaggleExecutor

_P0 = KERNEL_TEMPLATE.index('REPO = "/kaggle/working/aqua"')
_P1 = KERNEL_TEMPLATE.index("import torch; assert")
PROLOGUE = KERNEL_TEMPLATE[_P0:_P1]          # same asset discovery as the enhancement kernel (accepts zip or Kaggle-extracted layout)

BATCH_TEMPLATE = r'''
import base64, glob, hashlib, io, json, os, shutil, subprocess, sys, time, zipfile
CFG = json.loads(base64.b64decode("%(cfg_b64)s").decode())
''' + PROLOGUE + r'''
IN, OUT, LOG = "/kaggle/working/in", "/kaggle/working/out", "/kaggle/working/batch_log.txt"
os.makedirs(IN, exist_ok=True); os.makedirs(OUT, exist_ok=True)
for f in _hits(CFG["inputs_slug"] + "/*"):
    if os.path.isfile(f):
        shutil.copy(f, IN + "/" + (os.path.basename(f)[:-4] if f.endswith(".zip.bin") else os.path.basename(f)))
print("inputs:", sorted(os.listdir(IN)))
for need in CFG["required_inputs"]:
    assert os.path.exists(IN + "/" + need), "input missing in the job dataset: " + need
env = {**os.environ, "AQUA_ROOT": REPO, "DIFFWATER_CKPT": ck[0], "PYTHONPATH": REPO, "NO_COLOR": "1"}
failed = []
def step(cmd):
    cmd = cmd.replace("{IN}", IN).replace("{OUT}", OUT).replace("{REPO}", REPO)
    with open(LOG, "a", encoding="utf-8") as lg:
        lg.write("\n$ " + cmd + "\n"); lg.flush(); print("$", cmd, flush=True)
        if CFG.get("dry"):
            return 0
        p = subprocess.Popen(cmd, shell=True, cwd=REPO, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            lg.write(line); sys.stdout.write(line)
        rc = p.wait(); lg.write("[exit %%d]\n" %% rc)
    return rc
if CFG["bootstrap"] and step("python -m worker.kaggle_bootstrap") != 0:
    failed.append("bootstrap")
if not failed:
    for c in CFG["commands"]:
        if step(c) != 0:
            failed.append(c); break
shutil.copy(LOG, OUT + "/batch_log.txt") if os.path.exists(LOG) else None
res = "/kaggle/working/batch_result.zip"
with zipfile.ZipFile(res, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
    for dp, dn, fn in os.walk(OUT):
        for f in fn:
            z.write(os.path.join(dp, f), os.path.relpath(os.path.join(dp, f), OUT))
    z.writestr("batch_status.json", json.dumps(dict(name=CFG["name"], failed=failed, commands=CFG["commands"], dry=bool(CFG.get("dry")), finished=time.time())))
shutil.rmtree(REPO, ignore_errors=True)
print("AQUARECON_BATCH_DONE", "FAILED: " + str(failed) if failed else "ok")
sys.exit(1 if failed else 0)
'''


def safe_name(name: str) -> str:
    n = re.sub(r"[^a-z0-9-]+", "-", name.lower()).strip("-")[:40]
    if len(n) < 3:
        raise ValueError("name must have at least 3 letters/digits")
    return n


class KaggleBatch:
    def __init__(self, s: Settings | None = None, api=None):
        self.s = s or get_settings()
        self.ex = KaggleExecutor(self.s, api=api)

    def slugs(self, name):
        n = safe_name(name); owner = self.ex._owner()
        return n, f"{owner}/aquarecon-batch-{n}", f"{owner}/aquarecon-in-{n}", f"aquarecon-in-{n}"

    def stage_inputs(self, name, folder, into: Path):
        """Copy the input files, renaming *.zip -> *.zip.bin so Kaggle cannot auto-extract them; writes dataset-metadata.json."""
        n, _, ds_id, ds_slug = self.slugs(name)
        files = [f for f in Path(folder).iterdir() if f.is_file()]
        if not files:
            raise ValueError(f"no input files in {folder}")
        for f in files:
            shutil.copy2(f, into / (f.name + ".bin" if f.suffix.lower() == ".zip" else f.name))
        (into / "dataset-metadata.json").write_text(json.dumps(dict(title=f"aquarecon in {n}", id=ds_id, licenses=[{"name": "other"}], subtitle="Private job inputs (AquaRecon)",
                                                                    description="Private inputs of an AquaRecon batch job; may contain non-redistributable data. Delete after use.")))
        return [f.name for f in files]

    def submit(self, name, commands, inputs_dir, required_inputs=(), bootstrap=False, internet=None, dry=False, wait_dataset_s=900, upload=True):
        n, kslug, ds_id, ds_slug = self.slugs(name)
        internet = bootstrap if internet is None else internet
        api = self.ex.api
        if upload:
            with tempfile.TemporaryDirectory() as td:
                names = self.stage_inputs(name, inputs_dir, Path(td))
                try:
                    exists = bool(self.ex._call(api.dataset_status, ds_id))
                except Exception:
                    exists = False
                resp = (self.ex._call(api.dataset_create_version, td, "inputs", quiet=True, dir_mode="skip") if exists else
                        self.ex._call(api.dataset_create_new, td, public=False, quiet=True, dir_mode="skip"))
                if getattr(resp, "error", None):
                    raise RuntimeError(f"Kaggle rejected the inputs upload: {resp.error}")
            end = time.time() + wait_dataset_s
            while str(self.ex._call(api.dataset_status, ds_id)).lower() != "ready":
                if time.time() > end:
                    raise RuntimeError("inputs dataset not ready in time; run status later and re-submit with upload=False")
                time.sleep(10)
        cfg = dict(name=n, commands=list(commands), bootstrap=bool(bootstrap), inputs_slug=ds_slug, required_inputs=list(required_inputs), dry=bool(dry))
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "script.py").write_text(BATCH_TEMPLATE % dict(cfg_b64=base64.b64encode(json.dumps(cfg).encode()).decode()), encoding="utf-8")
            (d / "kernel-metadata.json").write_text(json.dumps(dict(
                id=kslug, title=f"aquarecon batch {n}", code_file="script.py", language="python", kernel_type="script", is_private=True, enable_gpu=True,
                enable_internet=bool(internet), dataset_sources=[f"{self.ex._owner()}/{self.s.kaggle_assets_slug}", ds_id], competition_sources=[], kernel_sources=[], model_sources=[])))
            resp = self.ex._call(api.kernels_push, str(d), timeout=str(max(self.s.kaggle_timeout_s, 3600) if not bootstrap else 12 * 3600), acc=self.s.kaggle_accelerator)
            err, bad = getattr(resp, "error", None), list(getattr(resp, "invalid_dataset_sources", None) or [])
            if err or bad:
                raise RuntimeError("Kaggle rejected the batch job: " + (str(err) if err else f"dataset not accessible: {bad}"))
        return dict(name=n, kernel=kslug, inputs_dataset=ds_id, internet=bool(internet), url=f"https://www.kaggle.com/code/{kslug}")

    def status(self, name):
        _, kslug, _, _ = self.slugs(name)
        st = self.ex._call(self.ex.api.kernels_status, kslug)
        return dict(kernel=kslug, status=self.ex._status_name(st), message=str(getattr(st, "failure_message", "") or ""))

    def fetch(self, name, dest):
        _, kslug, _, _ = self.slugs(name)
        dest = Path(dest); dest.mkdir(parents=True, exist_ok=True)
        self.ex._call(self.ex.api.kernels_output, kslug, str(dest), file_pattern=r"^batch_result\.zip$", quiet=True)
        f = dest / "batch_result.zip"
        if not f.exists():
            raise RuntimeError("the kernel has not produced batch_result.zip (still running, or it failed before packaging: see the log on kaggle.com)")
        return f

    def delete(self, name, with_inputs=True):
        _, kslug, ds_id, _ = self.slugs(name)
        self.ex._call(self.ex.api.kernels_delete, kslug, no_confirm=True)
        if with_inputs and hasattr(self.ex.api, "dataset_delete"):
            try:
                self.ex._call(self.ex.api.dataset_delete, ds_id.split('/')[0], ds_id.split('/')[1], no_confirm=True)
            except Exception:
                pass
