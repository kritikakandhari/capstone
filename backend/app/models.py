import uuid
from datetime import datetime, timezone
from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .db import Base


def now():
    return datetime.now(timezone.utc)


def uid():
    return uuid.uuid4().hex


class User(Base):
    __tablename__ = "users"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=uid)
    email: Mapped[str] = mapped_column(String(320), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    is_admin: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class Project(Base):
    """One upload batch = one history entry."""
    __tablename__ = "projects"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=uid)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    name: Mapped[str] = mapped_column(String(200))
    kind: Mapped[str] = mapped_column(String(32), default="enhance")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    jobs: Mapped[list["Job"]] = relationship(back_populates="project", cascade="all, delete-orphan",
                                             order_by="Job.created_at")
    reconstructions: Mapped[list["Reconstruction"]] = relationship(back_populates="project", cascade="all, delete-orphan",
                                                                   order_by="Reconstruction.created_at")
    training_runs: Mapped[list["TrainingRun"]] = relationship(back_populates="project", cascade="all, delete-orphan",
                                                              order_by="TrainingRun.created_at")
    depth_runs: Mapped[list["DepthRun"]] = relationship(back_populates="project", cascade="all, delete-orphan", order_by="DepthRun.created_at")


class Job(Base):
    """status: queued | running | succeeded | failed | cancelled"""
    __tablename__ = "jobs"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=uid)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id"), index=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    status: Mapped[str] = mapped_column(String(16), default="queued", index=True)
    input_name: Mapped[str] = mapped_column(String(255))
    input_key: Mapped[str] = mapped_column(String(255))      # storage key of the 256x256 model input
    output_key: Mapped[str | None] = mapped_column(String(255), nullable=True)
    orig_width: Mapped[int] = mapped_column(Integer)
    orig_height: Mapped[int] = mapped_column(Integer)
    step: Mapped[int] = mapped_column(Integer, default=0)
    total_steps: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    remote_job_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    meta: Mapped[dict | None] = mapped_column(JSON, nullable=True)  # real run metadata from the worker
    gpu_seconds: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, index=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    project: Mapped[Project] = relationship(back_populates="jobs")


class Reconstruction(Base):
    """Multi-view / video -> COLMAP camera poses + sparse cloud. status: queued | running | succeeded | failed | cancelled"""
    __tablename__ = "reconstructions"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=uid)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id"), index=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    status: Mapped[str] = mapped_column(String(16), default="queued", index=True)
    input_kind: Mapped[str] = mapped_column(String(8))            # image | video
    input_names: Mapped[list] = mapped_column(JSON)
    input_key: Mapped[str] = mapped_column(String(255))           # storage key of the original-bytes zip
    params: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    stage: Mapped[str] = mapped_column(String(24), default="queued")
    pct: Mapped[float] = mapped_column(Float, default=0.0)
    message: Mapped[str | None] = mapped_column(String(255), nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    remote_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    report: Mapped[dict | None] = mapped_column(JSON, nullable=True)     # real COLMAP report (stats, readiness, timings)
    artifacts: Mapped[list | None] = mapped_column(JSON, nullable=True)  # [{name, key, size}]
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, index=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    project: Mapped[Project] = relationship(back_populates="reconstructions")


class TrainingRun(Base):
    """One Nerfstudio training run (experiment E1-E4) on a finished reconstruction. status: queued | running | succeeded | failed | cancelled"""
    __tablename__ = "training_runs"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=uid)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id"), index=True)
    reconstruction_id: Mapped[str] = mapped_column(ForeignKey("reconstructions.id"), index=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    experiment: Mapped[str] = mapped_column(String(4))             # E1..E4
    preset: Mapped[str] = mapped_column(String(8))                 # smoke | full
    status: Mapped[str] = mapped_column(String(16), default="queued", index=True)
    stage: Mapped[str] = mapped_column(String(24), default="queued")
    pct: Mapped[float] = mapped_column(Float, default=0.0)
    step: Mapped[int] = mapped_column(Integer, default=0)
    total_steps: Mapped[int | None] = mapped_column(Integer, nullable=True)
    message: Mapped[str | None] = mapped_column(String(255), nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    log_tail: Mapped[str | None] = mapped_column(Text, nullable=True)
    remote_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    report: Mapped[dict | None] = mapped_column(JSON, nullable=True)     # real run report (settings, metrics, env, timings)
    artifacts: Mapped[list | None] = mapped_column(JSON, nullable=True)  # [{name, key, size}]
    source: Mapped[str] = mapped_column(String(12), default="live")      # live (GPU worker job) | imported (real results uploaded from a GPU session)
    import_meta: Mapped[dict | None] = mapped_column(JSON, nullable=True)  # imported runs: bundle name, file hashes, verification
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, index=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    project: Mapped[Project] = relationship(back_populates="training_runs")


class DepthRun(Base):
    """Monocular depth estimation (Depth Anything V2 Small) for uploaded original [+ enhanced] images. Output is RELATIVE depth.
    status: queued | running | succeeded | failed | cancelled"""
    __tablename__ = "depth_runs"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=uid)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id"), index=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    status: Mapped[str] = mapped_column(String(16), default="queued", index=True)
    stage: Mapped[str] = mapped_column(String(24), default="queued")
    pct: Mapped[float] = mapped_column(Float, default=0.0)
    message: Mapped[str | None] = mapped_column(String(255), nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    names: Mapped[list] = mapped_column(JSON)                      # image stems
    has_enhanced: Mapped[bool] = mapped_column(Boolean, default=False)
    has_gt: Mapped[bool] = mapped_column(Boolean, default=False)
    input_key: Mapped[str] = mapped_column(String(255), default="")   # zip: originals/, enhanced/, gt/
    params: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    report: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    artifacts: Mapped[list | None] = mapped_column(JSON, nullable=True)  # [{name, key, size}]
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, index=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    project: Mapped[Project] = relationship(back_populates="depth_runs")


class EvalRun(Base):
    """Stored enhancement-evaluation report (UIQM/UCIQE, optional full-reference PSNR/SSIM). Computed from uploaded images only."""
    __tablename__ = "eval_runs"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=uid)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    name: Mapped[str] = mapped_column(String(200))
    report: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, index=True)
