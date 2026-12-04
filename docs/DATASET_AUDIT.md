# Dataset audit against the original capstone PDF

Status legend: **USED** = images/files from it were processed in a stored run; **LISTED** = named in the PDF/spec only; **INVESTIGATED** = licence/availability researched, nothing downloaded.
Licence statements come from web searches (secondary sources), **not** verified against the official terms: check the linked page before any redistribution.

| Dataset | Status in this project | What it could provide | Licence / access evidence | Blocker / action |
|---|---|---|---|---|
| UIEB | LISTED (enhancement benchmark; no images downloaded) | 890 raw + reference pairs (reference = best of 12 methods, not true GT) | Non-commercial only, redistribution forbidden; manual download (Google Drive/Baidu) | Manual download by the user; never committed. Only valid for 2D enhancement metrics with the "reference" label |
| EUVP | LISTED / INVESTIGATED | ~12K paired + 8K unpaired images (2D enhancement) | No dataset licence found in searches; code port is MIT. Home: irvlab.cs.umn.edu/resources/euvp-dataset | Check README; large download; not needed for 3D |
| LSUI | LISTED / INVESTIGATED | 4,279/5,004 pairs with transmission maps | Early arXiv: non-commercial use; current licence not confirmed (lintaopeng.github.io/code) | 2D only |
| RUIE | LISTED / INVESTIGATED | Quality/colour-cast/task subsets, no reference | No licence found (github dlut-dimt RUIE) | 2D, no-reference only |
| SeaThru (Sea-thru D1-D5) | INVESTIGATED (VISEAON page says "5 subsets with RAW images and corresponding depth maps"; access via a Kaggle mirror) | RAW images + range maps: the only candidate for genuine GT depth | Not stated on the VISEAON page; a Hugging Face mirror says CC BY-NC-SA 4.0 (secondary); sizes/format not retrievable here | Not downloaded (size/licence unconfirmed, needs Kaggle login). `worker/depth_gt_eval.py` is ready to run once a subset + camera alignment is supplied |
| **SeaThru-NeRF (IUI3-RedSea, 29 images)** | **USED** (all E1-E4, COLMAP raw/enhanced, depth, consistency) | Underwater multi-view images + COLMAP poses; **no GT depth** | Dataset of the SeaThru-NeRF project (Levy et al.); terms to be checked on its page | No GT depth/geometry exists in the files used, so 3D accuracy metrics are "not available" |
| SQUID | INVESTIGATED | Stereo GT 3D/distance maps (4 scenes), 6-17 GB archives (Zenodo 5744037) | Citation requested; licence not seen | Too large for this budget; not downloaded |
| Aqualoc | INVESTIGATED | Visual-inertial sequences (ROS bags), trajectory GT for localisation, not dense depth | No licence found (lirmm.fr/aqualoc), contact authors | Different task (localisation); not downloaded |
| single photo / MTN_* views | USED (UI demo, depth) | - | Part of SeaThru-NeRF scene / user-provided | - |

## Evaluation actually runnable on CPU here

* COLMAP raw vs enhanced (done): real numbers, no GT needed.
* Multi-view colour-consistency proxy and its global-affine control (done).
* Ground-truth depth accuracy (`worker/depth_gt_eval.py`, `worker/depth_warp.py`): **blocked** - no legally obtained GT depth with verified camera alignment is on disk. Nothing was invented; the UI shows "not available".
* UIEB full-reference PSNR/SSIM would use references that are themselves enhancement outputs, so they are labelled proxy/reference-based and need the manual download.
