import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import depth_runner, runner, sfm_runner, train_runner
from .config import get_settings
from .db import init_db
from .demo_routes import dm as demo_router
from .depth_routes import depth as depth_router
from . import gpu_link
from .gpu_routes import gpu as gpu_router
from .recon_routes import recon
from .research_routes import res as research_router
from .routes import api
from .train_routes import train as train_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    s.validate_for_start()
    init_db()
    gpu_link.load_persisted()
    if s.run_job_runner:
        runner.start()
        sfm_runner.start()
        train_runner.start()
        depth_runner.start()
        if not os.environ.get("PYTEST_CURRENT_TEST") and os.environ.get("AQUARECON_NO_WARMUP") != "1":      # load the CPU depth model in the background so the first upload is not slowed down
            import threading
            from . import restore_post
            threading.Thread(target=restore_post.warm_depth, daemon=True).start()
    yield
    runner.stop()
    sfm_runner.stop()
    train_runner.stop()
    depth_runner.stop()


def create_app() -> FastAPI:
    s = get_settings()
    app = FastAPI(title="AquaRecon AI API", version="0.2.0", lifespan=lifespan,
                  docs_url=None if s.is_prod else "/docs", redoc_url=None, openapi_url=None if s.is_prod else "/openapi.json")
    app.add_middleware(CORSMiddleware, allow_origins=s.cors_list, allow_methods=["GET", "POST", "DELETE"],
                       allow_headers=["Authorization", "Content-Type"], allow_credentials=False)
    app.include_router(api)
    app.include_router(recon)
    app.include_router(train_router)
    app.include_router(depth_router)
    app.include_router(research_router)
    app.include_router(gpu_router)
    app.include_router(demo_router)

    @app.get("/healthz")
    def healthz():
        return {"ok": True}

    return app


app = create_app()
