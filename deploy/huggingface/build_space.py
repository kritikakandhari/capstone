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
for rel in ("backend/app", "backend/requirements.txt", "backend/requirements-depth.txt", "worker", "scripts/setup_models.py"):
    s, d = root / rel, out / rel
    d.parent.mkdir(parents=True, exist_ok=True)
    if s.is_dir():
        shutil.copytree(s, d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    else:
        shutil.copy2(s, d)
shutil.copy2(root / "deploy/huggingface/Dockerfile", out / "Dockerfile")
(out / "README.md").write_text(f"""---
title: AquaRecon AI API
emoji: 🌊
colorFrom: blue
colorTo: cyan
sdk: docker
app_port: 7860
pinned: false
license: mit
---

Backend API for AquaRecon AI (automatic CPU underwater image enhancement, relative depth and single-image 3D relief).
Source: the AquaRecon-AI repository. Storage is ephemeral on the free tier: accounts and results are lost when the Space restarts.
Set the Space variable `CORS_ORIGINS` to the front-end origin ({origin or 'https://<your-app>.vercel.app'}) and the secret `SECRET_KEY` (random, >= 32 chars).
""", encoding="utf-8")
print("Space folder ready:", out)
