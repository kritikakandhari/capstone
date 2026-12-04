"""Entry point of the Hugging Face *Gradio-SDK* Space (free tier = ZeroGPU container). It serves the AquaRecon FastAPI backend on port 7860.
No GPU is used: all jobs run on the container CPU. The no-op @spaces.GPU function below only satisfies ZeroGPU's startup check; it is never called."""
import os, secrets, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("APP_ENV", "production")
os.environ.setdefault("ALLOW_EPHEMERAL_STORAGE", "true")
os.environ.setdefault("TRUST_PROXY", "true")
os.environ.setdefault("EXECUTOR", "none"); os.environ.setdefault("TRAIN_EXECUTOR", "none")
os.environ.setdefault("SFM_EXECUTOR", "local")      # multi-view camera poses with pycolmap (CPU); training stays disabled
os.environ.setdefault("MAX_RECON_IMAGES", "40"); os.environ.setdefault("MAX_RECON_UPLOAD_MB", "120")
os.environ.setdefault("DATABASE_URL", f"sqlite:///{ROOT / 'storage/aquarecon.db'}")
os.environ.setdefault("LOCAL_STORAGE_DIR", str(ROOT / "storage/files"))
os.environ.setdefault("MAX_IMAGES_PER_BATCH", "4")
os.environ.setdefault("CORS_ORIGINS", "https://aquarecon-ai.vercel.app")   # override with the Space variable CORS_ORIGINS for other front ends
if len(os.environ.get("SECRET_KEY", "")) < 32:
    os.environ["SECRET_KEY"] = secrets.token_urlsafe(48)       # the disk is ephemeral anyway: sessions end on restart
(ROOT / "storage").mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "backend"))   # backend first: the package `app` lives in backend/app

try:                                  # fetch the pinned Depth Anything V2 Small revision once (cached by the HF hub)
    sys.path.insert(0, str(ROOT / "scripts")); import setup_models; setup_models.depth()
except Exception as e:
    print("depth model setup failed (depth/3D will report an error):", repr(e)[:200], flush=True)

import gradio as gr
import uvicorn
import spaces
from app.main import app as api_app            # the AquaRecon FastAPI application (backend/app/main.py)


@spaces.GPU
def _zero_gpu_startup_check():
    """Never used for work. ZeroGPU only starts a Space that registers a GPU function through a Gradio UI."""
    return "AquaRecon AI API is running (CPU). See /healthz and /docs."


with gr.Blocks(title="AquaRecon AI API") as demo:
    gr.Markdown("**AquaRecon AI API** - this Space hosts the backend of https://aquarecon-ai.vercel.app. Jobs run on the container CPU; no GPU is used.")
    out = gr.Textbox(label="status", interactive=False)
    gr.Button("Check").click(_zero_gpu_startup_check, None, out)

app = gr.mount_gradio_app(api_app, demo, path="/ui")
uvicorn.run(app, host="0.0.0.0", port=7860, proxy_headers=True, forwarded_allow_ips="*")
