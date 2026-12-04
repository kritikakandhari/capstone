# Deployment (zero cost)

| Part | Host | Plan | What runs there |
|---|---|---|---|
| Front end (React/Vite) | Vercel | Hobby (free) | static site, SPA rewrites (`frontend/vercel.json`) |
| API (FastAPI + CPU enhancement + Depth Anything V2 Small) | Hugging Face **Docker Space**, CPU basic | free | accounts, enhancement, depth, 3D relief, downloads |
| GPU research work (DiffWater, Nerfstudio, gsplat) | your own machine / Kaggle | free quota | **not hosted**; results are imported and shown from stored artifacts |

## Why not Render / Vercel functions for the API
- Render free web services have 512 MB RAM. The API with PyTorch + Depth Anything V2 Small needs roughly 1-2 GB while running, so it does not fit.
- Vercel serverless functions have a small bundle size and short execution limit; PyTorch plus a model does not fit.
- A Hugging Face CPU Space offers 2 vCPU / 16 GB RAM for free, which is enough. Limits of the free tier: the Space sleeps after a period of inactivity and cold-starts when visited, and its disk is **ephemeral** (accounts, jobs and uploads are lost when it restarts). That is acceptable for a demonstration, not for long-term storage. For persistence set `DATABASE_URL` (free Postgres, e.g. Neon) and the `S3_*` variables (a free S3-compatible bucket) and unset `ALLOW_EPHEMERAL_STORAGE`.

## 1. API on a Hugging Face Space
1. Create a Space: **Docker** SDK, hardware **CPU basic (free)**, visibility public. Sign in to Hugging Face in a terminal with `hf auth login` (the token is typed into your terminal only).
2. Assemble and push the Space repository (code only, no models/data):
   ```
   python deploy/huggingface/build_space.py ../aquarecon-space https://<your-app>.vercel.app
   cd ../aquarecon-space
   git init -b main && git add -A && git commit -m "AquaRecon API"
   git remote add origin https://huggingface.co/spaces/<user>/<space-name>
   git push origin main
   ```
3. In the Space **Settings -> Variables and secrets** set:
   - secret `SECRET_KEY` - random, at least 32 characters (`python -c "import secrets;print(secrets.token_urlsafe(48))"`)
   - variable `CORS_ORIGINS` - your Vercel origin, e.g. `https://aquarecon-ai.vercel.app` (comma separated for several)
4. The first build downloads the pinned Depth Anything V2 Small revision into the image (`scripts/setup_models.py`). Health check: `https://<user>-<space-name>.hf.space/healthz`.

The container runs with `EXECUTOR=none`, `TRAIN_EXECUTOR=none`, `SFM_EXECUTOR=none`: nothing in the hosted API calls a GPU or exposes any personal machine or Kaggle account.

## 2. Front end on Vercel
1. Import the GitHub repository in Vercel, **Root Directory = `frontend`** (framework Vite, build `npm run build`, output `dist`).
2. Environment variable `VITE_API_BASE_URL = https://<user>-<space-name>.hf.space` (no trailing slash). Only this public URL is exposed to the browser; never put secrets in `VITE_*` variables.
3. Deploy. `frontend/vercel.json` rewrites every route to `index.html`, so deep links and refreshes work.

CLI alternative: `cd frontend && vercel link && vercel env add VITE_API_BASE_URL production && vercel --prod`.

## 3. Optional GPU pathway
See [GPU_WORKER.md](GPU_WORKER.md) and [KAGGLE_FULL_RUNS.md](KAGGLE_FULL_RUNS.md). It is intentionally not enabled on the public deployment.

## Local fallback
`python run_local.py --open` (see the README) runs the complete application on one machine.
