# Third-party components

Nothing below is redistributed in this repository; models and datasets are downloaded by the user from the official sources.

| Component | Use | Licence / terms | Source |
|---|---|---|---|
| DiffWater (DM_underwater), Guan et al. | Optional GPU enhancement (research pathway) | Apache-2.0 (code); UIEB-trained checkpoint from the authors | https://github.com/Guan-MS/DiffWater (pinned commit `7db68f34060bbf1d7c5b8153664fb16a3dcda1ae`) |
| Depth Anything V2 Small (HF format) | Relative depth, single-image 3D relief | Apache-2.0 | https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf |
| Real-ESRGAN x4plus | Optional detail restoration (CPU, <= 0.5 MP) | BSD-3-Clause | https://github.com/xinntao/Real-ESRGAN (release v0.1.0) |
| COLMAP | Structure-from-motion camera poses | BSD-3-Clause | https://colmap.github.io |
| Nerfstudio (Nerfacto, Splatfacto) / gsplat | NeRF and 3D Gaussian Splatting experiments (GPU) | Apache-2.0 | https://docs.nerf.studio |
| UIEB benchmark | DiffWater training data (not used or shipped here) | Non-commercial research use, no redistribution | https://li-chongyi.github.io/proj_benchmark.html |
| SeaThru-NeRF IUI3-Red Sea scene | Source of the multi-view research scene | Research dataset; **not redistributed here** | https://sea-thru-nerf.github.io |
| React, Vite, Tailwind CSS, FastAPI, SQLAlchemy, PyTorch, Transformers, OpenCV | Application stack | MIT / BSD / Apache-2.0 | see package manifests |

Redistribution of dataset-derived images, renders and splats is deliberately avoided until the dataset terms are checked.
