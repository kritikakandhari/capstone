"""GPU worker HTTP service (run on RunPod / any CUDA host). Bearer-token auth; refuses to start without a token."""
import hmac, os, tempfile
from pathlib import Path
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response

MAX_BYTES = int(os.environ.get("WORKER_MAX_UPLOAD_MB", "15")) * 2**20


def create_app(engine=None, token=None) -> FastAPI:
    from .core import JobManager
    if engine is None:
        from .engine import DiffWaterEngine
        engine = DiffWaterEngine()
    tok = token if token is not None else os.environ.get("WORKER_TOKEN", "")
    if not tok:
        raise RuntimeError("WORKER_TOKEN must be set")
    mgr = JobManager(engine)
    app = FastAPI(title="AquaRecon GPU worker")
    app.state.mgr = mgr

    def auth(request: Request):
        got = request.headers.get("authorization", "")
        if not hmac.compare_digest(got.encode(), f"Bearer {tok}".encode()):
            raise HTTPException(401, "invalid token")

    @app.get("/health", dependencies=[Depends(auth)])
    def health():
        return {**engine.health(), "busy": mgr.busy()}

    @app.post("/warmup", dependencies=[Depends(auth)])
    def warmup():
        engine.load()
        return {"model_loaded": True, "load_s": getattr(engine, "load_s", None)}

    @app.post("/jobs", status_code=202, dependencies=[Depends(auth)])
    async def submit(file: UploadFile = File(...), seed: int = Form(0)):
        data = await file.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "file too large")
        try:
            return {"id": mgr.submit(data, seed)}
        except Exception as e:
            raise HTTPException(400, f"invalid image: {e}")

    @app.get("/jobs/{jid}", dependencies=[Depends(auth)])
    def state(jid: str):
        s = mgr.state(jid)
        if s is None:
            raise HTTPException(404, "unknown job")
        return s

    @app.get("/jobs/{jid}/result", dependencies=[Depends(auth)])
    def result(jid: str):
        r = mgr.result(jid)
        if r is None:
            raise HTTPException(404, "no result")
        return Response(r, media_type="image/png")

    @app.delete("/jobs/{jid}", dependencies=[Depends(auth)])
    def delete(jid: str):
        mgr.cancel(jid)
        mgr.discard(jid)
        return {"ok": True}

    # ---- Structure-from-Motion (COLMAP): CPU or CUDA build, independent of the enhancement engine
    from .sfm_jobs import SfmManager
    from . import sfm as _sfm
    sfm_mgr = app.state.sfm = SfmManager()
    SFM_MAX = int(os.environ.get("WORKER_SFM_MAX_UPLOAD_MB", "1024")) * 2**20

    @app.get("/sfm/health", dependencies=[Depends(auth)])
    def sfm_health():
        return {**_sfm.colmap_info(), "busy": sfm_mgr.busy()}

    @app.post("/sfm", status_code=202, dependencies=[Depends(auth)])
    async def sfm_submit(file: UploadFile = File(...), params: str = Form("{}")):
        import json
        data = await file.read(SFM_MAX + 1)
        if len(data) > SFM_MAX:
            raise HTTPException(413, "upload too large")
        try:
            prm = json.loads(params)
            assert isinstance(prm, dict)
        except Exception:
            raise HTTPException(400, "params must be a JSON object")
        return {"id": sfm_mgr.submit(data, prm)}

    @app.get("/sfm/{jid}", dependencies=[Depends(auth)])
    def sfm_state(jid: str):
        s = sfm_mgr.state(jid)
        if s is None:
            raise HTTPException(404, "unknown job")
        return s

    @app.get("/sfm/{jid}/artifact/{name}", dependencies=[Depends(auth)])
    def sfm_artifact(jid: str, name: str):
        from fastapi.responses import FileResponse
        p = sfm_mgr.artifact(jid, name)
        if not p:
            raise HTTPException(404, "no such artifact")
        return FileResponse(p)

    @app.delete("/sfm/{jid}", dependencies=[Depends(auth)])
    def sfm_delete(jid: str):
        sfm_mgr.cancel(jid)
        sfm_mgr.discard(jid)
        return {"ok": True}

    # ---- Nerfstudio training (needs CUDA + nerfstudio on this host)
    from .train import TrainManager, env_info
    from . import experiments as _exp
    import shutil, json as _json
    train_mgr = app.state.train = TrainManager(engine=engine)
    TRAIN_MAX = int(os.environ.get("WORKER_TRAIN_MAX_UPLOAD_MB", "1536")) * 2**20

    def _save(up, path):
        n = 0
        with open(path, "wb") as f:
            while chunk := up.file.read(1 << 20):
                n += len(chunk)
                if n > TRAIN_MAX:
                    raise HTTPException(413, "upload too large")
                f.write(chunk)
        return path

    @app.get("/train/health", dependencies=[Depends(auth)])
    def train_health():
        return {**env_info(), "busy": train_mgr.busy(), "experiments": _exp.EXPERIMENTS, "presets": _exp.PRESETS}

    @app.post("/train", status_code=202, dependencies=[Depends(auth)])
    def train_submit(images: UploadFile = File(...), sparse: UploadFile = File(...), enhanced: UploadFile | None = File(None),
                     exp: str = Form(...), preset: str = Form("smoke"), overrides: str = Form("{}")):
        if exp not in _exp.EXPERIMENTS or preset not in _exp.PRESETS:
            raise HTTPException(400, "unknown experiment or preset")
        tmp = Path(tempfile.mkdtemp(prefix="trainup_"))
        try:
            ip, sp = _save(images, tmp / "images.zip"), _save(sparse, tmp / "sparse.zip")
            ep = _save(enhanced, tmp / "enhanced.zip") if enhanced is not None and enhanced.filename else None
            ov = _json.loads(overrides)
            jid = train_mgr.submit(exp, preset, ip, sp, ep, ov if isinstance(ov, dict) else {})
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(400, f"bad request: {e}")
        return {"id": jid}

    @app.get("/train/{jid}", dependencies=[Depends(auth)])
    def train_state(jid: str):
        s = train_mgr.state(jid)
        if s is None:
            raise HTTPException(404, "unknown job")
        return s

    @app.get("/train/{jid}/artifact/{name}", dependencies=[Depends(auth)])
    def train_artifact(jid: str, name: str):
        from fastapi.responses import FileResponse
        p = train_mgr.artifact(jid, name)
        if not p:
            raise HTTPException(404, "no such artifact")
        return FileResponse(p)

    @app.delete("/train/{jid}", dependencies=[Depends(auth)])
    def train_delete(jid: str):
        train_mgr.cancel(jid)
        train_mgr.discard(jid)
        return {"ok": True}

    return app


def app_factory():
    return create_app()
