# Architecture diagrams (Mermaid; render on GitHub or any Mermaid viewer)

## System
```mermaid
flowchart LR
  U[Browser: React/Vite SPA] -->|HTTPS + JWT| API[FastAPI API]
  API --> DB[(SQLite / Postgres)]
  API --> ST[(Local disk / S3 storage)]
  API -->|in process, CPU| DEP[Depth Anything V2 Small]
  API -->|in process, CPU| SFM[COLMAP SfM + metrics + consistency]
  API -.->|optional HTTP + token| W[GPU worker: DiffWater, Nerfstudio]
  K[Kaggle / Colab GPU notebook] -->|bundles: metrics.json, ckpt, PLY| IMP[Import: recover + import_colab]
  IMP --> API
```

## Experiment pipeline
```mermaid
flowchart TD
  IMG[Raw images] --> SFM[COLMAP poses: ONE shared model]
  IMG --> ENH[DiffWater enhancement -> aligned enhanced set]
  SFM --> E1[E1 raw + Nerfacto]
  SFM --> E3[E3 raw + Splatfacto]
  SFM --> E2[E2 enhanced + Nerfacto]
  SFM --> E4[E4 enhanced + Splatfacto]
  ENH --> E2
  ENH --> E4
  E1 & E2 & E3 & E4 --> EV[Held-out views: PSNR SSIM LPIPS vs original photos]
  EV --> REP[Compare page + CSV/JSON report]
  ENH --> SFM2[Secondary: COLMAP on enhanced images]
  SFM2 --> REP
```

## Data trust
```mermaid
flowchart LR
  A[Run artifact on disk: metrics.json etc.] -->|strict validation| S[(Stored run: live or imported)]
  S --> UI[UI numbers]
  X[No artifact] --> N[UI shows 'not available / pending']
```
