# GPU worker image (RunPod pod / any NVIDIA host). Build context = repo root:
#   docker build -f worker/Dockerfile -t aquarecon-worker .
# NOT yet built/tested locally (no Docker on the dev machine).
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
RUN apt-get update && apt-get install -y --no-install-recommends git colmap libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY worker/requirements.txt worker/requirements.txt
RUN pip install --no-cache-dir -r worker/requirements.txt
RUN git clone --depth 1 https://github.com/Guan-MS/DiffWater third_party/DiffWater
COPY worker worker
COPY backend/scripts/diffwater_infer.py backend/scripts/diffwater_infer.py
ENV AQUA_ROOT=/app PYTHONUNBUFFERED=1
# SfM: apt COLMAP is used (CPU on stock Ubuntu; for CUDA SIFT/matching mount/build a CUDA COLMAP and set COLMAP_BIN). /sfm/health reports which.
# Set CHECKPOINT_URL to a bucket copy of I860000_E607_gen.pth (recommended), or mount /app/models/diffwater/UIEB/
EXPOSE 8001
CMD ["uvicorn", "worker.server:app_factory", "--factory", "--host", "0.0.0.0", "--port", "8001"]
