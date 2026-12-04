# Methodology, models, limitations

## Research question
RQ1: does diffusion-based enhancement before NeRF / 3D Gaussian Splatting improve reconstruction? RQ2: does per-image enhancement introduce multi-view inconsistencies?

## Models used (existing research implementations; none reimplemented)
| Stage | Model / tool | Notes |
|---|---|---|
| Enhancement | DiffWater (DM_underwater), pretrained diffusion checkpoint | Works at 256x256; we transfer its colour/tone residual onto the full-resolution original (`worker/enhance_aligned.py`) so geometry/size stay identical to the raw images |
| Poses/SfM | COLMAP | One model from raw images, shared by all four experiments |
| NeRF | Nerfstudio Nerfacto (tiny-cuda-nn) | camera-pose optimisation OFF |
| 3DGS | Nerfstudio Splatfacto (gsplat) | same settings otherwise |
| Depth | Depth Anything V2 Small (Apache-2.0) | relative inverse depth only |
| Perceptual metric | LPIPS (AlexNet) via torchmetrics | |

## Protocol
Same scene, held-out split (every 8th image, `--eval-mode interval`), seed 42, iteration budget and resolution for E1-E4 (`worker/experiments.py`). Smoke = 2,000 its at half resolution (pipeline check); full = 30,000 its (Nerfstudio default). Held-out views are scored against the **original photos** (the only reference comparable between raw and enhanced runs). Enhanced-domain scores (`own_gt`) are stored but not compared across domains.

## Metrics and what they mean
- PSNR/SSIM/LPIPS: rendering fidelity on held-out views. With 4 held-out views no significance claim is made.
- UIQM/UCIQE: no-reference proxies of underwater image quality; PSNR/SSIM on enhancement need a paired reference (UIEB references are pseudo-ground-truth).
- COLMAP statistics (registration rate, sparse points, reprojection error, track length): descriptive; reprojection error is not comparable across different point sets.
- Consistency proxy: colour variation of the same 3D point across views (CIELab) at COLMAP keypoints; not the dense depth-warp error.
- Depth: Depth Anything is relative; AbsRel/RMSE/delta only after per-image affine alignment and only with real GT.

## Limitations 
1. One scene of 29 images, 4 held-out views: no statistical power. Smoke runs are not research results.
2. DiffWater is trained at 256x256 and applied through a residual transfer; its effect on clear photos is mild.
3. No GT geometry/depth for SeaThru-NeRF scenes; depth accuracy needs another dataset.
4. Enhancement can change colour inconsistently across views; the consistency proxy only measures sparse keypoints.
5. The viewer shows 3DGS as Gaussian centres, not splat rendering.
6. GPU stages ran on Kaggle by hand; the website imports their artifacts (marked "imported"). Nothing GPU runs on the laptop.
7. UIQM/UCIQE implementations vary between papers; compare only with this repo's numbers.

## Evaluation audit (from the real smoke artifacts; `backend/scripts/audit_experiments.py`, `reeval_renders.py`)
- **Identical protocol (checked from run.json / config.yml / manifests):** E2, E3, E4 share seed 42, 2,000 iterations, downscale 2, eval-interval 8, preset smoke, the same five COLMAP files (sha256) and the same 4 held-out views (MTN_5898, 5903, 5908, 5931); E1's dataset_manifest.json has the same held-out names and COLMAP hashes. 46/47 checks pass; the one flag is that E1 has **no metrics.json** (evaluation artifact missing, so E1 is not imported).
- **Aggregation:** stored mean values equal the mean of the per-image values (recomputed). PSNR is the mean of per-image dB values (not PSNR of the mean MSE). LPIPS = AlexNet via torchmetrics (`normalize=True`), computed per view for every view, no LPIPS error.
- **Independent recomputation:** PSNR/SSIM recomputed offline from the stored renders (8-bit PNG) and Lanczos references reproduce the stored numbers (own-domain max |dPSNR| 0.03-0.14 dB; vs-original max 0.002 dB).
- **Alignment/distortion:** all runs render at 685x456 (half of 1370x913). COLMAP camera is SIMPLE_RADIAL, k = -0.0426. The reference for original_gt is the original resized to the render size (Lanczos); own_gt uses Nerfstudio's training image. For the raw Splatfacto run (E3) own_gt and original_gt differ by only 0.09 dB, so no sign of misalignment there; **not verified:** whether Splatfacto's internal undistortion changes the pixel grid slightly (to be checked on the GPU with the recovery re-evaluation).
- **Poses/initialisation disclosure:** the COLMAP poses, intrinsics and the sparse points used to initialise Splatfacto were estimated from ALL 29 views, including the 4 held-out ones. Held-out images were never used as training pixels, but their poses were. This is the standard protocol for COLMAP-based NeRF benchmarks and is applied identically to all four experiments; it is a (small) optimistic bias for every run.
- **KEY FINDING - original_gt is confounded across domains.** The aligned enhanced images differ from the originals by a large global colour/brightness shift: PSNR(enhanced, original) = 12.75 dB and SSIM 0.855 on the held-out views, mean RGB shift about +0.28/+0.26/+0.06. So a model that reproduces its enhanced training images is *penalised* by PSNR-vs-original (E4: 13.62 dB). Plain original_gt differences between a raw and an enhanced run therefore mostly measure that colour shift, not 3D quality. Smoke numbers are kept unchanged as historical records.
- **Corrected, exploratory cross-domain metric (`original_cc`):** per-image affine colour fit (3x3 + bias) of the render to the original, then PSNR/SSIM. Offline, from the stored renders (`reeval_renders.py`): E3 25.84 dB / 0.751 SSIM, E4 23.81 / 0.719, E2 30.61 / 0.896 (E2's value is high mostly because Nerfacto at 2,000 iterations renders smooth, low-detail images, which PSNR rewards; PSNR/SSIM also reward blur). On this metric the enhanced Splatfacto run (E4) is *not* better than the raw one (E3) at smoke budget. 4 held-out views, 2,000 iterations: descriptive only, no claim about the full-budget outcome. Future evaluations (`ns_eval_script.py`) store `original_cc` in metrics.json; the website shows it when present.
- **Multi-view colour consistency (shared raw COLMAP poses, 19,999 points, 29 views, `worker/consistency.py`):** mean CIELab dispersion of the same 3D point across views: raw 3.19, enhanced 8.79 (paired difference +5.61, 95% bootstrap 5.55-5.67, enhanced lower for 7.8% of points); chroma-only 1.40 vs 6.05. **Control:** one global affine colour recipe applied to every raw view gives 3.24 / 1.83, so the increase is **not** just a brightness-scale effect: the per-image enhancement changes colour inconsistently between views (sparse keypoints, 29 images, one scene; the bootstrap interval ignores point correlation). This supports the RQ2 concern. It does not by itself say whether reconstruction quality suffers.
- **Dense depth-warp consistency:** `worker/depth_warp.py` implemented (poses + rendered depth, radial distortion, ray-vs-z handling, scale conversion) and validated on a synthetic plane with a wrong-depth control; **never run on real rendered depth** (needs GPU `render_depth.py` output) so no real number exists.

## Disclosure: preprocessing used for the E1-E4 enhanced images (found 2026-12 audit)
The official DiffWater pipeline applies `ColorChannelCompensation.three_c` (Lab a/b compensation) before the 256x256 diffusion. The enhanced images used for E2/E4 were generated WITHOUT that step ("legacy" preprocessing, kept reproducible via `--preprocess legacy`). They are valid outputs of the DiffWater network on the inputs it was given, but not identical to the authors' inference pipeline. The website now defaults to the official preprocessing; the effect on quality and on the four-experiment comparison has NOT yet been measured on a GPU. The four controlled experiments must be re-run (or at least E2/E4 re-enhanced) with a single, declared preprocessing before final conclusions; enhanced sets from different preprocessing must never be mixed (engine ids/caches include the preprocessing).
