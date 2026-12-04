# AquaRecon AI

**Diffusion-Enhanced Neural Radiance Fields for Underwater 3D Reconstruction**

A web application and research pipeline for underwater imagery: upload a degraded underwater photo and get an automatically enhanced version, a relative depth map and a tiltable single-image 3D relief. For the research question behind the project, the repository also contains a multi-view pipeline (COLMAP, Nerfstudio Nerfacto and Splatfacto, optional DiffWater diffusion enhancement) and the stored results of four controlled experiments.

**Live demo:** https://aquarecon-ai.vercel.app (front end on Vercel) with the API at https://kritikakandhari19-aquarecon-ai.hf.space (free Hugging Face Space, CPU; it sleeps when idle and its storage is ephemeral, so accounts and results reset on restart; the first request after sleep can take a minute or more).

![Enhancement result with before/after slider](assets/enhance-result.png)

![Single-image 3D relief, tilted](assets/relief-3d.png)

## Problem
Underwater photos suffer from wavelength-dependent absorption (red disappears first), scattering haze and low contrast. These degradations also hurt structure-from-motion and radiance-field training. The project asks (RQ1) whether enhancing images before NeRF / 3D Gaussian Splatting improves reconstruction and (RQ2) whether independent per-image enhancement introduces multi-view inconsistencies.

## What is in the application
Four pathways exist and are kept clearly separate:

| Pathway | Input | Runs on | Status |
|---|---|---|---|
| **1. Automatic CPU enhancement** (default) | one photo | server CPU, seconds | works in the hosted and local app |
| **2. Single-image depth + 3D relief** | one photo | CPU (Depth Anything V2 Small) | works in the hosted and local app |
| **3. Diffusion enhancement (DiffWater)** - research | one photo | GPU (own machine or Kaggle) | optional; not hosted; reported from stored runs |
| **4. Multi-view reconstruction** | many overlapping photos (3-40 hosted) | COLMAP SfM on CPU (pycolmap): works in the hosted and local app; Nerfacto / Splatfacto training needs a GPU | camera poses + sparse 3D point cloud are live; NeRF/3DGS training is research-only and not hosted (stored experiment results are shown) |

1. **Automatic CPU enhancement** is an adaptive *classical* image-processing pipeline (`worker/classical.py`), **not** a neural network and **not** DiffWater: it measures each image (colour cast, red-channel loss, haze, brightness, noise) and applies trimmed gray-world white balance, red-channel compensation, dark-channel dehazing with a guided filter, a tint guard, gamma / percentile stretch, CLAHE on luminance, chroma limiting, highlight desaturation, unsharp masking and (only if noisy) non-local-means denoising. It cannot recover detail that is not in the photo (no deblurring). Optional Real-ESRGAN detail restoration is available for images up to 0.5 MP.
2. **Depth and 3D relief**: Depth Anything V2 Small gives *relative* inverse depth. The enhanced photo is draped over a mesh displaced by the smoothed depth and shown in an interactive WebGL viewer (limited orbit); a point cloud `.ply` can be downloaded. Geometry is 2.5D: relative scale, an *assumed* 60 degree field of view, no hidden sides. It is **not** NeRF or Gaussian Splatting and a single photo cannot produce those.
3. **DiffWater** (pretrained conditional diffusion model, UIEB checkpoint) runs at 256x256; the colour/tone residual is transferred to the full-resolution original (`worker/enhance_aligned.py`). It needs a CUDA GPU (about 3 minutes per image on a Kaggle T4; hours on CPU).
4. **Multi-view reconstruction**: COLMAP camera poses, then Nerfstudio Nerfacto (NeRF) and Splatfacto (3D Gaussian Splatting) trained under identical settings, seeds, splits and iteration counts on raw vs. enhanced images, evaluated on held-out views.

Other features: accounts (Argon2 password hashing, JWT), per-user data isolation, upload limits and rate limits, job history, no-reference quality proxies (UIQM, UCIQE, sharpness - labelled as proxies, never as accuracy), metadata export, a research page with the stored experiment results.

## Architecture
```
Browser (React 18 + Vite + Tailwind, WebGL viewers)
   |  HTTPS, JWT
FastAPI backend (backend/app) --- SQLite / PostgreSQL ---  local disk / S3-compatible storage
   |-- in-process CPU jobs: worker/classical.py (enhancement), Depth Anything V2 Small (depth, 3D relief)
   |-- optional executors (disabled in the hosted deployment):
         remote GPU worker (worker/server.py) | Kaggle kernel (backend/app/kaggle_exec.py) | local COLMAP (worker/sfm.py)
         -> DiffWater inference, Nerfstudio Nerfacto/Splatfacto training (worker/*)
```
More detail: [docs/ARCHITECTURE_DIAGRAMS.md](docs/ARCHITECTURE_DIAGRAMS.md), [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## Technologies
React, Vite, Tailwind CSS, WebGL, FastAPI, SQLAlchemy, PyTorch, Transformers (Depth Anything V2), OpenCV, scikit-image, COLMAP, Nerfstudio, gsplat, DiffWater, Real-ESRGAN.

## Local setup
Prerequisites: Python 3.11 (the pinned stack is tested on 3.11; the hosted Space runs 3.12), Node.js 18+, about 4 GB free disk, 8 GB RAM. No GPU is needed for pathways 1, 2 and the COLMAP step of 4.

```bash
python -m venv backend/.venv
backend/.venv/Scripts/python -m pip install -r backend/requirements.txt -r backend/requirements-depth.txt -r backend/requirements-sfm.txt   # Linux/macOS: backend/.venv/bin/python
backend/.venv/Scripts/python scripts/setup_models.py            # Depth Anything V2 Small (~100 MB), checksum recorded in models/MANIFEST.json
cd frontend && npm ci && cd ..
backend/.venv/Scripts/python run_local.py --open                # API on :8000 + web on :5173
```
Open http://127.0.0.1:5173, create an account and use **Enhancement**. `start_aquarecon.bat` wraps the same command on Windows. `--demo` additionally seeds a local demo account (`demo@example.com`) and, if built, the sample reconstruction.

### Model setup
| Model | Command | Source / licence |
|---|---|---|
| Depth Anything V2 Small | `python scripts/setup_models.py` | Hugging Face `depth-anything/Depth-Anything-V2-Small-hf`, Apache-2.0; revision recorded |
| Real-ESRGAN x4plus (optional) | `python scripts/setup_models.py --realesrgan` | official release v0.1.0, BSD-3, SHA-256 verified |
| DiffWater code (optional, GPU) | `python scripts/setup_models.py --diffwater` | pinned commit `7db68f3`, Apache-2.0 |
| DiffWater UIEB checkpoint (optional, GPU) | download from the authors, then `--diffwater-ckpt <file>` | not redistributed; hash is compared with the one used for the reported runs |

Models are never committed. Details and licences: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

### Environment variables
Backend (`backend/.env.example`): `APP_ENV`, `SECRET_KEY` (random, >= 32 chars in production), `DATABASE_URL`, `CORS_ORIGINS`, `STORAGE_BACKEND` / `S3_*`, `EXECUTOR`, `TRAIN_EXECUTOR`, `SFM_EXECUTOR`, `ALLOW_EPHEMERAL_STORAGE`, upload and rate limits. Frontend (`frontend/.env.example`): `VITE_API_BASE_URL` (public API URL only). Never commit real values.

### Tests
```bash
backend/.venv/Scripts/python -m pytest -q backend/tests      # run from the repository root
```
Tests that need the optional sample reconstruction, GPU or COLMAP skip themselves when those are absent.

## Deployment
Front end on Vercel (Hobby), API on a free Hugging Face Space (Gradio SDK used as a CPU host for the FastAPI backend); GPU research work stays off the public deployment. Steps, limits and the reasons Render's free tier is not used: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Research methodology and verified results
Four experiments on one real multi-view scene (SeaThru-NeRF *IUI3-Red Sea*, 29 images; held-out: every 8th image): E1 raw + Nerfacto, E2 enhanced + Nerfacto, E3 raw + Splatfacto, E4 enhanced + Splatfacto, identical seed (42), split and budget. Enhanced images come from DiffWater (aligned to the original resolution; produced without the official `three_c` colour preprocessing).

| Run | Held-out PSNR vs. own images | PSNR vs. **original** photos | SSIM (own / original) | LPIPS (own / original) |
|---|---|---|---|---|
| E1 raw + NeRF | not available (evaluation artifacts were not stored) | - | - | - |
| E2 enhanced + NeRF | 18.55 | 17.07 | 0.840 / 0.850 | 0.264 / 0.326 |
| E3 raw + 3DGS | 24.01 | 23.92 | 0.754 / 0.747 | 0.305 / 0.324 |
| E4 enhanced + 3DGS | 21.40 | 13.62 | 0.702 / 0.651 | 0.336 / 0.539 |

**How to read this honestly:** these are *smoke* budgets (2,000 iterations, half resolution), one scene and only 4 held-out views, so differences are descriptive and no significance is claimed. E4's low score against the original photos is mostly the enhancement's colour shift, not necessarily worse geometry. The numbers are read from stored run artifacts (`data/demo/iui3-redsea/manifest.json`); the application never displays a number that is not backed by a stored artifact and shows "not available" otherwise. No ground-truth depth exists for this scene, so no depth accuracy is claimed.

The scene images, renders and splat/point-cloud files are **not** in this GitHub repository (the dataset authors state no licence). The live Space hosts a copy with attribution so the research viewer works online; to run it locally, rebuild the sample with `backend/scripts/build_demo_assets.py` from your own run artifacts. Without them the application shows the stored metrics but no images/3D for that scene.

## Known limitations
- The CPU pipeline is classical image processing: it improves colour, contrast and visibility but cannot deblur or invent detail; strongly blue scenes can come out slightly indigo, and a single heavy yellow cast is only mildly corrected.
- Depth is relative and unvalidated against ground truth; the 3D relief is single-view 2.5D with an assumed field of view.
- DiffWater and NeRF/3DGS training are not hosted; they need a GPU and are shown through stored results.
- The free hosted API sleeps when idle and has ephemeral storage (accounts and results reset on restart).
- Only one multi-view scene was evaluated, at smoke budgets.

## References and acknowledgements
- Guan et al., *DiffWater: Underwater Image Enhancement Based on Conditional Denoising Diffusion Probabilistic Model* (https://github.com/Guan-MS/DiffWater).
- Yang et al., *Depth Anything V2*, 2024.
- Schonberger and Frahm, *Structure-from-Motion Revisited* (COLMAP), CVPR 2016.
- Mildenhall et al., *NeRF*, ECCV 2020; Kerbl et al., *3D Gaussian Splatting*, SIGGRAPH 2023; Tancik et al., *Nerfstudio*, 2023.
- Levy et al., *SeaThru-NeRF*, CVPR 2023; Akkaynak and Treibitz, *Sea-thru*, CVPR 2019.
- Ancuti et al., *Color Balance and Fusion for Underwater Image Enhancement*, IEEE TIP 2018; He et al., *Single Image Haze Removal Using Dark Channel Prior*, CVPR 2009; Drews et al., *Underwater Depth Estimation and Image Restoration Based on Single Images* (UDCP).
- Li et al., *An Underwater Image Enhancement Benchmark Dataset and Beyond* (UIEB).
- Wang et al., *Real-ESRGAN*, ICCVW 2021.

Screenshot photo: "Ship wreck Carnatic" by W. Strickling, CC BY-SA 4.0, Wikimedia Commons.

Licence: MIT for this repository's source code; third-party terms in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
