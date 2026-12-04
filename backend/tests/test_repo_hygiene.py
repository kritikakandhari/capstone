"""Repository safety: no datasets/models/runs/secrets/large binaries tracked by git; production refuses insecure config."""
import re, subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN = re.compile(r"^(data|models|runs|storage|checkpoints|outputs|third_party|tools)/|(^|/)\.env$|\.(ckpt|pth|pt|safetensors|ply|splat|zip|db|sqlite|mp4)$")
SECRET = re.compile(r"AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----|ghp_[A-Za-z0-9]{30,}|hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{32,}")


ALLOWED_METRICS = "data/demo/iui3-redsea/manifest.json"   # stored research metrics only (no images/renders/splats)


def tracked():
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True)
    if out.returncode != 0:
        pytest.skip("not a git checkout")
    return out.stdout.split()


def test_no_restricted_or_large_files_tracked():
    files = tracked()
    bad = [f for f in files if FORBIDDEN.search(f) and f != ALLOWED_METRICS]
    assert not bad, f"tracked files that must stay local: {bad}"
    big = [f for f in files if (ROOT / f).exists() and (ROOT / f).stat().st_size > 5 * 2**20]
    assert not big, f"large tracked files: {big}"


def test_no_secrets_in_tracked_text():
    hits = []
    for f in tracked():
        p = ROOT / f
        if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".pdf", ".woff2", ".ico") or not p.exists():
            continue
        t = p.read_text(errors="ignore")
        if SECRET.search(t):
            hits.append(f)
    assert not hits, f"possible secrets in: {hits}"


def test_env_examples_have_no_real_values():
    for f in ("backend/.env.example", "frontend/.env.example"):
        t = (ROOT / f).read_text()
        for line in t.splitlines():
            k, _, v = line.partition("=")
            if any(w in k for w in ("SECRET", "PASSWORD", "TOKEN", "ACCESS_KEY")):
                assert v.split("#")[0].strip() in ("", "change-me"), f"{f}: {k} has a value"


def test_production_rejects_default_secret(monkeypatch):
    from app.config import Settings
    s = Settings(app_env="production", secret_key="change-me")
    with pytest.raises(RuntimeError, match="SECRET_KEY"):
        s.validate_for_start()


def test_production_ephemeral_opt_in(monkeypatch):
    from app.config import Settings
    key = "k" * 40
    with pytest.raises(RuntimeError, match="PostgreSQL"):
        Settings(app_env="production", secret_key=key).validate_for_start()
    Settings(app_env="production", secret_key=key, allow_ephemeral_storage=True).validate_for_start()
