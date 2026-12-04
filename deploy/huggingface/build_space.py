"""Assemble the minimal Hugging Face Space repository (API only) from this repo into a new folder.
  python deploy/huggingface/build_space.py ../aquarecon-space "https://your-app.vercel.app"
Then:  cd ../aquarecon-space && git init -b main && git add -A && git commit -m "AquaRecon API" && git remote add origin https://huggingface.co/spaces/<user>/aquarecon-ai && git push origin main
Only code is copied: no models, data, databases or credentials."""
import shutil, sys
from pathlib import Path

root = Path(__file__).resolve().parents[2]
out = Path(sys.argv[1]).resolve()
origin = sys.argv[2] if len(sys.argv) > 2 else ""
if out.exists() and any(out.iterdir()):
    sys.exit(f"{out} is not empty")
for rel in ("backend/app", "backend/requirements.txt", "backend/requirements-depth.txt", "worker", "scripts/setup_models.py", "data/demo/iui3-redsea/manifest.json"):
    s, d = root / rel, out / rel
    d.parent.mkdir(parents=True, exist_ok=True)
    if s.is_dir():
        shutil.copytree(s, d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    else:
        shutil.copy2(s, d)
shutil.copy2(root / "deploy/huggingface/space_app.py", out / "space_app.py")
# Space-specific requirements: relaxed pins (the ZeroGPU/Gradio base image provides its own torch/gradio); the pinned set was tested on Python 3.11 locally
reqs = """fastapi>=0.115
uvicorn[standard]
SQLAlchemy>=2.0
pydantic-settings>=2.5
PyJWT>=2.8
argon2-cffi>=23
python-multipart>=0.0.9
httpx
pillow
email-validator
numpy
scipy
scikit-image
opencv-python-headless
transformers>=4.45
huggingface_hub
torch
pycolmap==4.2.1
opentelemetry-api==1.45.3
"""
(out / "requirements.txt").write_text(reqs, encoding="utf-8")
(out / "README.md").write_text(f"""---
title: AquaRecon AI API
emoji: 🌊
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.29.0
python_version: "3.12"
app_file: space_app.py
pinned: false
license: mit
---

Backend API for AquaRecon AI (automatic CPU underwater image enhancement, relative depth and single-image 3D relief).
Runs on the container CPU; no GPU function is used. Storage is ephemeral on the free tier: accounts and results are lost when the Space restarts.
Set the Space variable `CORS_ORIGINS` to the front-end origin ({origin or 'https://<your-app>.vercel.app'}) and optionally the secret `SECRET_KEY`.
""", encoding="utf-8")
print("Space folder ready:", out)
