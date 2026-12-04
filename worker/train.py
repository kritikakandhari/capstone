"""Asynchronous Nerfstudio training jobs (Nerfacto / Splatfacto). One job at a time; requires a CUDA GPU + nerfstudio.
Everything reported (progress, metrics, artifacts) is read from the real process output / files it produced."""
import hashlib, json, os, platform, re, shutil, sys, tempfile, threading, time, uuid, zipfile
from pathlib import Path

from . import experiments, ns_data, sfm
from .proc import ProcCancelled, ProcError, run_monitored  # monitored runner: closed stdin, heartbeat, cancel, active-time timeout
from .sfm import SfmCancelled, SfmError
from . import trusted_ckpt
from .engine import Cancelled as EngineCancelled

STAGE_LABEL = dict(prepare="Dataset preparation", enhancing="Enhancement", training="Training", exporting="Export", evaluating="Evaluation")

TTL_S = 12 * 3600
STAGES = [("prepare", 0, 4), ("enhancing", 4, 30), ("training", 30, 85), ("exporting", 85, 90), ("evaluating", 90, 99)]


def env_info():
    """Capability report used by /train/health and the backend readiness check."""
    import importlib.util, shutil as sh
    info = dict(nerfstudio=None, torch=None, cuda=False, gpu=None, vram_total_mb=None, ns_train=bool(sh.which("ns-train")))
    try:
        import importlib.metadata as md
        info["nerfstudio"] = md.version("nerfstudio")
    except Exception:
        pass
    try:
        import torch
        info.update(torch=torch.__version__, cuda=torch.cuda.is_available())
        if info["cuda"]:
            pr = torch.cuda.get_device_properties(0)
            info.update(gpu=pr.name, vram_total_mb=pr.total_memory // 2**20)
    except Exception:
        pass
    info["available"] = bool(info["nerfstudio"] and info["ns_train"] and info["cuda"])
    info["message"] = "ready" if info["available"] else "Nerfstudio + CUDA GPU not available on this host"
    return info


class TrainManager:
    def __init__(self, root=None, engine=None):
        self.root = Path(root or tempfile.gettempdir()) / "aquarecon_train"
        self.root.mkdir(parents=True, exist_ok=True)
        self.engine = engine  # DiffWaterEngine, only needed for enhanced configs without a supplied enhanced set
        self.jobs, self.run_lock = {}, threading.Lock()

    def busy(self):
        return any(j["status"] in ("queued", "running") for j in self.jobs.values())

    def submit(self, exp, preset, images_zip, sparse_zip, enhanced_zip=None, overrides=None):
        if exp not in experiments.EXPERIMENTS or preset not in experiments.PRESETS:
            raise ValueError("unknown experiment or preset")
        self._gc()
        jid = uuid.uuid4().hex[:16]
        d = self.root / jid
        d.mkdir(parents=True)
        j = dict(id=jid, status="queued", stage="queued", pct=0.0, message="Queued", error=None, report=None, artifacts=[],
                 cancel=False, dir=d, exp=exp, preset=preset, step=0, total=experiments.PRESETS[preset]["iters"],
                 paths={}, log_tail="", failed_stage=None, heartbeat=None, created=time.time())
        self.jobs[jid] = j
        threading.Thread(target=self._run, args=(j, Path(images_zip), Path(sparse_zip), enhanced_zip and Path(enhanced_zip), overrides or {}),
                         daemon=True, name=f"train-{jid}").start()
        return jid

    # ------------------------------------------------------------------
    def _set(self, j, stage, pct, msg):
        a, b = next((x[1], x[2]) for x in STAGES if x[0] == stage)
        j.update(stage=stage, pct=round(a + (b - a) * pct / 100.0, 1), message=msg)

    def _step(self, j, args, logf, timeout_s, on_line=None, env=None):
        """Run one subprocess for the current stage: live log tail, heartbeat messages, errors labelled with the stage (never 'COLMAP')."""
        stage = j["stage"]
        tail = j.setdefault("_tail", [])
        def line(l):
            tail.append(l.rstrip()); del tail[:-30]
            j["log_tail"] = "\n".join(tail)[-2500:]
            if on_line:
                on_line(l)
        def hb(elapsed, silent):
            j["heartbeat"] = round(time.time(), 1)
            j["message"] = f"{STAGE_LABEL[stage]}: running {elapsed / 60:.1f} min, no output for {silent:.0f}s (still alive)"
        try:
            run_monitored(args, logf, lambda: j["cancel"], timeout_s, line, label=STAGE_LABEL[stage], on_heartbeat=hb, env=env)
        except ProcCancelled:
            raise SfmCancelled()

    def _run(self, j, images_zip, sparse_zip, enhanced_zip, ov):
        with self.run_lock:
            if j["cancel"]:
                j["status"] = "cancelled"; return
            j["status"] = "running"
            cancelled = lambda: j["cancel"]
            exp, preset, d = j["exp"], j["preset"], j["dir"]
            st = experiments.settings(exp, preset)
            if ov.get("iters"):
                st["iters"] = j["total"] = int(ov["iters"])
            logf = open(d / "train.log", "a", encoding="utf-8")
            t = {}
            try:
                env = env_info()
                if not env["available"]:
                    raise SfmError(env["message"])
                ds = d / "dataset"
                # 1. dataset
                self._set(j, "prepare", 10, "Preparing + validating dataset")
                t0 = time.time()
                ns_data.prepare_dataset(images_zip, sparse_zip, ds)
                man = ns_data.validate_dataset(ds, "images", st["eval_interval"])
                t["prepare_s"] = round(time.time() - t0, 1)
                # 2. enhanced images (geometry-preserving)
                enh_meta = None
                if st["images"] == "enhanced":
                    t0 = time.time()
                    if enhanced_zip:
                        ns_data.add_enhanced(ds, enhanced_zip, man)
                        enh_meta = dict(source="supplied", method="previously generated aligned set")
                    else:
                        if self.engine is None:
                            raise SfmError("Enhanced configuration needs the enhancement engine on this worker (or a supplied enhanced set)")
                        from . import enhance_aligned
                        self._set(j, "enhancing", 0, "Enhancing images (DiffWater, aligned)")
                        # persistent, resumable cache keyed by the original image set; partial backup is downloadable while running
                        key = hashlib.sha256("|".join(f"{r['name']}:{r['sha256']}" for r in man["images"]).encode()).hexdigest()[:16]
                        cache = self.root / "enhance_cache" / key
                        j["paths"]["enhanced_partial.zip"] = str(d / "enhanced_partial.zip")
                        metas = enhance_aligned.enhance_set(self.engine, ds / "images", cache,
                                                            progress=lambda k, n: self._set(j, "enhancing", 100 * k / n, f"Enhanced {k}/{n} images"),
                                                            cancelled=cancelled, backup_zip=d / "enhanced_partial.zip")
                        j["paths"].pop("enhanced_partial.zip", None)  # superseded by the complete enhanced_aligned.zip
                        ns_data.add_enhanced(ds, self._zip_dir(cache, d / "enhanced_aligned.zip", "images_enhanced"), man)
                        j["paths"]["enhanced_aligned.zip"] = str(d / "enhanced_aligned.zip")
                        enh_meta = dict(source="generated", method=enhance_aligned.METHOD, per_image=metas, engine_id=(metas[0]["engine_id"] if metas else None),
                                    preprocess=getattr(self.engine, "preprocess", None))
                    man_e = ns_data.validate_dataset(ds, "images_enhanced", st["eval_interval"])
                    assert man_e["eval_names"] == man["eval_names"]
                    t["enhance_s"] = round(time.time() - t0, 1)
                    man["enhanced"] = enh_meta
                man["training_images_dir"] = "images" if st["images"] == "original" else "images_enhanced"
                (d / "dataset_manifest.json").write_text(json.dumps(man, indent=1)); j["paths"]["dataset_manifest.json"] = str(d / "dataset_manifest.json")
                # 3. train
                out = d / "outputs"
                args = experiments.train_args(exp, preset, ds, out)
                if ov.get("iters"):
                    args[args.index("--max-num-iterations") + 1] = ov["iters"]
                self._set(j, "training", 0, "Preparing downscaled images (no interactive prompt)")
                man["downscale"] = ns_data.predownscale(ds, man["training_images_dir"], st["downscale"])
                self._set(j, "training", 0, "Training")
                def on_line(line):
                    m = re.search(r"^\s*(\d+)\s+\((\d+(?:\.\d+)?)%\)", line)
                    if m:
                        j["step"] = int(m.group(1)); self._set(j, "training", float(m.group(2)), f"Step {m.group(1)}/{st['iters']}")
                stop = threading.Event()
                def poll():  # checkpoints are real files: progress still advances if the progress table is not parseable
                    while not stop.wait(5):
                        ck = self._latest_ckpt(out)
                        if ck and ck[1] > j["step"]:
                            j["step"] = ck[1]; self._set(j, "training", 100 * ck[1] / st["iters"], f"Checkpoint at step {ck[1]}/{st['iters']}")
                threading.Thread(target=poll, daemon=True).start()
                t0 = time.time()
                try:
                    self._step(j, args, logf, int(st["timeout_min"] * 60), on_line)
                finally:
                    stop.set()
                t["train_s"] = round(time.time() - t0, 1)
                cfg = next(out.rglob("config.yml"), None)
                ck = self._latest_ckpt(out)
                if not cfg or not ck:
                    raise SfmError("Training finished but no config.yml/checkpoint was produced")
                j["step"] = ck[1]
                trusted_ckpt.register(out, [c for c in out.rglob("step-*.ckpt")])  # these files were produced by this run, on this host
                tenv = {"AQUA_TRUSTED_CKPT_DIRS": str(out)}
                # 4. export (best effort: failure is recorded, not hidden)
                self._set(j, "exporting", 0, "Exporting reconstruction")
                exp_dir, export_error = d / "export", None
                cmd = [sys.executable, "-m", "worker.ns_run", "export"] + (["gaussian-splat"] if st["method"] == "splatfacto" else ["pointcloud", "--num-points", 1000000]) + \
                      ["--load-config", cfg, "--output-dir", exp_dir]
                try:
                    self._step(j, cmd, logf, 1800, env=tenv)
                except SfmCancelled:
                    raise
                except Exception as e:
                    export_error = str(e)
                # 5. evaluate on held-out views
                self._set(j, "evaluating", 0, "Rendering held-out views + metrics")
                ev = d / "eval"
                self._step(j, [sys.executable, "-m", "worker.ns_eval_script", "--config", cfg, "--originals", ds / "images", "--out", ev],
                           logf, 3600, env=tenv)
                metrics = json.loads((ev / "metrics.json").read_text())
                # 6. artifacts
                paths = j["paths"]
                paths.update({"train.log": str(d / "train.log"), "config.yml": str(cfg), "metrics.json": str(ev / "metrics.json"),
                              "renders.zip": str(ev / "renders.zip"), ck[0].name: str(ck[0])})
                for f in sorted(exp_dir.glob("*")) if exp_dir.exists() else []:
                    paths[f"export_{f.name}"] = str(f)
                report = dict(experiment=exp, settings=st, method=st["method"], steps_trained=j["step"], timings=t,
                              dataset=dict(n_images=man["n_images"], n_points=man["n_points"], eval_names=man["eval_names"],
                                           sparse_sha256=man["sparse_sha256"], aspect_ratios=man["aspect_ratios"],
                                           training_images_dir=man["training_images_dir"], downscale=man.get("downscale")),
                              enhanced=enh_meta and {k: v for k, v in enh_meta.items() if k != "per_image"},
                              split_matches_expected=metrics["eval_names"] == man["eval_names"],
                              metrics=metrics["mean"], n_eval_views=metrics["n_eval_views"], lpips_error=metrics.get("lpips_error"),
                              export_error=export_error, env=dict(env, python=platform.python_version()), command=[str(x) for x in args],
                              is_smoke=(preset == "smoke"))
                (d / "run.json").write_text(json.dumps(report, indent=1)); paths["run.json"] = str(d / "run.json")
                j.update(report=report, artifacts=sorted(paths), status="succeeded", pct=100.0, message="Finished")
            except (SfmCancelled, EngineCancelled):
                j.update(status="cancelled", message="Cancelled")
            except Exception as e:
                j.update(status="failed", failed_stage=j["stage"], error=f"{STAGE_LABEL.get(j['stage'], j['stage'])} stage failed. {type(e).__name__}: {e}")
            finally:
                logf.close()
            if j["status"] != "succeeded":
                p = d / "train.log"
                j["log_tail"] = p.read_text(errors="replace")[-2500:] if p.exists() else j["log_tail"]
            j["finished"] = time.time()

    @staticmethod
    def _latest_ckpt(out):
        best = None
        for p in Path(out).rglob("step-*.ckpt"):
            m = re.search(r"step-(\d+)\.ckpt", p.name)
            if m and (best is None or int(m.group(1)) > best[1]):
                best = (p, int(m.group(1)))
        return best

    @staticmethod
    def _zip_dir(folder, zpath, arc):
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:
            for f in sorted(Path(folder).iterdir()):
                z.write(f, f"{arc}/{f.name}")
        return zpath

    # ------------------------------------------------------------------
    def state(self, jid):
        j = self.jobs.get(jid)
        if not j:
            return None
        s = {k: j.get(k) for k in ("id", "status", "stage", "pct", "message", "error", "report", "artifacts", "log_tail", "step", "total", "failed_stage", "heartbeat")}
        if j["status"] in ("queued", "running"):  # intermediate backups (e.g. enhanced_partial.zip) are downloadable while running
            s["artifacts"] = sorted(n for n, p in j["paths"].items() if Path(p).exists())
        return s

    def artifact(self, jid, name):
        p = (self.jobs.get(jid) or {}).get("paths", {}).get(name)
        return Path(p) if p and Path(p).exists() else None

    def cancel(self, jid):
        if jid in self.jobs:
            self.jobs[jid]["cancel"] = True

    def discard(self, jid):
        j = self.jobs.pop(jid, None)
        if j:
            j["cancel"] = True
            shutil.rmtree(j["dir"], ignore_errors=True)

    def _gc(self):
        now = time.time()
        for jid, j in list(self.jobs.items()):
            if j.get("finished") and now - j["finished"] > TTL_S:
                self.discard(jid)
