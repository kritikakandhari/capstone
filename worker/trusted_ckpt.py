"""Scoped PyTorch >= 2.6 checkpoint-loading compatibility for TRUSTED, locally generated Nerfstudio checkpoints.

PyTorch 2.6 made torch.load(weights_only=True) the default; Nerfstudio checkpoints hold non-tensor Python objects, so loading them
fails. We do NOT disable the safe default globally. `install()` wraps torch.load so that ONLY a file that
  1. is a *.ckpt inside a trusted directory (AQUA_TRUSTED_CKPT_DIRS, os.pathsep separated), and
  2. is listed in that directory tree's `trusted_checkpoints.json` with a matching sha256
is loaded with weights_only=False. Everything else (other paths, unknown/modified files, calls that pass weights_only explicitly)
keeps PyTorch's default safe behaviour. Manifests are written by `register()` right after OUR training run produced the file, or by the
recovery importer when the user explicitly vouches for their own checkpoints."""
import hashlib, json, os
from pathlib import Path

MANIFEST = "trusted_checkpoints.json"
_installed = False


def sha256(p, chunk=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def register(root, ckpts):
    """Record sha256 of freshly produced checkpoints in root/trusted_checkpoints.json."""
    root = Path(root).resolve()
    mf = root / MANIFEST
    data = json.loads(mf.read_text()) if mf.exists() else {}
    for c in ckpts:
        c = Path(c).resolve()
        data[str(c.relative_to(root)).replace("\\", "/")] = sha256(c)
    mf.write_text(json.dumps(data, indent=1))
    return mf


def is_trusted(path, dirs=None):
    p = Path(path).resolve()
    if p.suffix != ".ckpt" or not p.is_file():
        return False
    dirs = dirs if dirs is not None else [d for d in os.environ.get("AQUA_TRUSTED_CKPT_DIRS", "").split(os.pathsep) if d]
    for d in dirs:
        root = Path(d).resolve()
        mf = root / MANIFEST
        if root in p.parents and mf.exists():
            want = json.loads(mf.read_text()).get(str(p.relative_to(root)).replace("\\", "/"))
            if want and want == sha256(p):
                return True
    return False


def install(dirs=None):
    """Idempotent. `dirs` overrides AQUA_TRUSTED_CKPT_DIRS (used by tests)."""
    global _installed
    import torch
    if _installed:
        return
    orig = torch.load

    def guarded(f, *a, **kw):
        if "weights_only" not in kw and isinstance(f, (str, os.PathLike)) and is_trusted(f, dirs):
            kw["weights_only"] = False
        return orig(f, *a, **kw)
    guarded.__wrapped__ = orig
    torch.load = guarded
    _installed = True
