# AquaRecon AI API for a free Hugging Face Docker Space (CPU basic: 2 vCPU / 16 GB RAM, ephemeral disk).
# Build context = repository root:  docker build -f deploy/huggingface/Dockerfile -t aquarecon-api .
# Hosted features: accounts, automatic CPU enhancement, depth + 3D relief, downloads. GPU work (DiffWater, NeRF/3DGS training) and COLMAP are not hosted.
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 HF_HOME=/home/user/.cache/huggingface
RUN useradd -m -u 1000 user
WORKDIR /home/user/app
COPY backend/requirements.txt backend/requirements-depth.txt backend/
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r backend/requirements.txt -r backend/requirements-depth.txt \
    && apt-get update -qq && apt-get install -y -qq --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/* || true
COPY backend/app backend/app
COPY worker worker
COPY scripts scripts
RUN mkdir -p backend/storage models && chown -R user /home/user
USER user
# model is fetched once at build time (pinned revision recorded in models/MANIFEST.json) so the container never downloads it at request time
RUN python scripts/setup_models.py
ENV APP_ENV=production ALLOW_EPHEMERAL_STORAGE=true TRUST_PROXY=true EXECUTOR=none TRAIN_EXECUTOR=none SFM_EXECUTOR=none \
    DATABASE_URL=sqlite:///./storage/aquarecon.db LOCAL_STORAGE_DIR=./storage/files MAX_UPLOAD_MB=10 MAX_IMAGES_PER_BATCH=4
EXPOSE 7860
WORKDIR /home/user/app/backend
# SECRET_KEY: set it as a Space secret; if absent a random one is generated per start (sessions end on restart anyway: the disk is ephemeral)
CMD ["sh", "-c", "export SECRET_KEY=${SECRET_KEY:-$(python -c 'import secrets;print(secrets.token_urlsafe(48))')}; export PYTHONPATH=/home/user/app:/home/user/app/backend; exec uvicorn app.main:app --host 0.0.0.0 --port 7860 --proxy-headers --forwarded-allow-ips='*'"]
