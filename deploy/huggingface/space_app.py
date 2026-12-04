"""Entry point of the Hugging Face *Gradio-SDK* Space (free tier = ZeroGPU container). It serves the AquaRecon FastAPI backend on port 7860.
No GPU is used: all jobs run on the container CPU. The no-op @spaces.GPU function below only satisfies ZeroGPU's startup check; it is never called."""
import os, secrets, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("APP_ENV", "production")
os.environ.setdefault("ALLOW_EPHEMERAL_STORAGE", "true")
os.environ.setdefault("TRUST_PROXY", "true")
os.environ.setdefault("EXECUTOR", "none"); os.environ.setdefault("TRAIN_EXECUTOR", "none"); os.environ.setdefault("SFM_EXECUTOR", "none")
os.environ.setdefault("DATABASE_URL", f"sqlite:///{ROOT / 'storage/aquarecon.db'}")
os.environ.setdefault("LOCAL_STORAGE_DIR", str(ROOT / "storage/files"))
os.environ.setdefault("MAX_IMAGES_PER_BATCH", "4")
os.environ.setdefault("CORS_ORIGINS", "https://aquarecon-ai.vercel.app")   # override with the Space variable CORS_ORIGINS for other front ends
if len(os.environ.get("SECRET_KEY", "")) < 32:
    os.environ["SECRET_KEY"] = secrets.token_urlsafe(48)       # the disk is ephemeral anyway: sessions end on restart
(ROOT / "storage").mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "backend"))   # backend first: the package `app` lives in backend/app

try:
    import spaces

    @spaces.GPU
    def _zero_gpu_startup_check():
        return None
except Exception:
    pass

try:                                  # fetch the pinned Depth Anything V2 Small revision once (cached by the HF hub)
    sys.path.insert(0, str(ROOT / "scripts")); import setup_models; setup_models.depth()
except Exception as e:
    print("depth model setup failed (depth/3D will report an error):", repr(e)[:200], flush=True)

import uvicorn
uvicorn.run("app.main:app", host="0.0.0.0", port=int(os.environ.get("PORT", "7860")), proxy_headers=True, forwarded_allow_ips="*")
