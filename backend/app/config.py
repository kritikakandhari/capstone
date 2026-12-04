"""Environment-based configuration. No secrets in code; see backend/.env.example."""
from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

INSECURE_DEFAULT_KEY = "dev-insecure-change-me"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_env: str = "dev"  # dev | production
    secret_key: str = INSECURE_DEFAULT_KEY
    access_token_minutes: int = 720
    database_url: str = "sqlite:///./storage/aquarecon.db"  # production: postgresql+psycopg://...
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    trust_proxy: bool = False  # honour X-Forwarded-For (set true behind a trusted reverse proxy)
    registration_open: bool = True
    allow_ephemeral_storage: bool = False  # production on a free host WITHOUT external Postgres/S3: SQLite + local disk are LOST on restart (accounts and results reset)

    storage_backend: str = "local"  # local | s3
    local_storage_dir: str = "./storage/files"
    s3_bucket: str = ""
    s3_endpoint_url: str = ""  # R2 / MinIO / B2; empty for AWS
    s3_region: str = "auto"
    s3_access_key_id: str = ""
    s3_secret_access_key: str = ""

    executor: str = "remote"  # remote | local | kaggle | none
    local_allow_cpu: bool = False  # EXECUTOR=local without CUDA: real DiffWater on CPU (measured 4.4 s/step x 2000 steps = ~2.4 h per image)
    kaggle_username: str = ""        # EXECUTOR=kaggle: your Kaggle user name. The API token comes ONLY from KAGGLE_API_TOKEN / ~/.kaggle (never stored here)
    kaggle_assets_slug: str = "aquarecon-worker-assets"
    kaggle_accelerator: str = "NvidiaTeslaT4"
    kaggle_timeout_s: int = 3600
    demo_dir: str = ""                    # curated demo pack folder (default data/demo/iui3-redsea, built by scripts/build_demo_assets.py)
    kaggle_queue_timeout_s: int = 3600     # a job still QUEUED on Kaggle after this long is cancelled and reported (free GPUs can be busy / quota exhausted / sessions in use)
    worker_url: str = ""
    worker_token: str = ""
    admin_emails: str = ""  # comma separated. Only admins may change the shared GPU worker. Non-production with this empty: the oldest account is the admin (single-owner local use)
    allow_worker_config: bool = False  # production only: allow signed-in users to (re)connect the worker from the website
    worker_timeout_s: float = 20.0
    worker_lost_after_s: int = 90  # consecutive unreachable seconds before a job is failed
    run_job_runner: bool = True

    # 3D reconstruction (COLMAP SfM): local = in-process COLMAP binary (CPU ok); remote = worker /sfm endpoints (CUDA COLMAP)
    sfm_executor: str = "local"  # local | remote | none
    max_recon_upload_mb: float = 300
    max_recon_images: int = 100
    max_recon_image_mb: float = 25
    max_recon_jobs_per_day: int = 10

    # Nerfstudio training (needs a CUDA worker with nerfstudio): remote = worker /train endpoints
    train_executor: str = "remote"  # remote | local | none
    max_training_runs_per_day: int = 6
    max_import_mb: float = 2048
    depth_enabled: bool = True          # runs Depth Anything V2 Small in this process (CPU ok, CUDA used if present)
    max_depth_images: int = 8
    max_depth_runs_per_day: int = 20

    # abuse / cost controls
    max_upload_mb: float = 10
    max_pixels: int = 40_000_000
    max_images_per_batch: int = 8
    max_queued_jobs_per_user: int = 10
    max_jobs_per_user_per_day: int = 20
    max_gpu_seconds_per_user_per_day: int = 3600
    est_gpu_seconds_per_job: int = 200  # budget reservation for queued jobs (T4 measured: 179 s)
    rl_auth_per_min: int = 10
    rl_api_per_min: int = 120
    rl_upload_per_hour: int = 30

    @property
    def is_prod(self) -> bool:
        return self.app_env == "production"

    @property
    def cors_list(self):
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def validate_for_start(self):
        if self.is_prod:
            if self.secret_key == INSECURE_DEFAULT_KEY or len(self.secret_key) < 32:
                raise RuntimeError("SECRET_KEY must be a random string of >= 32 chars in production")
            if not self.allow_ephemeral_storage:
                if self.database_url.startswith("sqlite"):
                    raise RuntimeError("Use PostgreSQL (DATABASE_URL) in production (or set ALLOW_EPHEMERAL_STORAGE=true to accept data loss on restart)")
                if self.storage_backend != "s3":
                    raise RuntimeError("Use STORAGE_BACKEND=s3 (persistent object storage) in production (or set ALLOW_EPHEMERAL_STORAGE=true)")
        if self.executor == "remote" and not (self.worker_url and self.worker_token):
            # not fatal: readiness endpoint will report it; uploads are refused until configured
            pass


@lru_cache
def get_settings() -> Settings:
    return Settings()
