"""DiffWater engine: thin wrapper around the existing backend/scripts/diffwater_infer.py (build()).
Adds checkpoint resolution, progress/cancel hooks and run metadata. No algorithm is reimplemented."""
import hashlib, importlib.util, os, sys, threading, time
from pathlib import Path

ROOT = Path(os.environ.get("AQUA_ROOT", Path(__file__).resolve().parents[1]))
CKPT_DEFAULT = ROOT / "models/diffwater/UIEB/I860000_E607_gen.pth"
CKPT_GDRIVE_ID = "1kbMk4NsVRZ-9fu63m0A9AhcW2z2azU9U"  # official DiffWater release (Google Drive)


class Cancelled(Exception):
    pass


def _load_infer_module():
    p = ROOT / "backend/scripts/diffwater_infer.py"
    spec = importlib.util.spec_from_file_location("diffwater_infer", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)  # also puts third_party/DiffWater on sys.path
    return m


def ensure_checkpoint(path: Path) -> Path:
    """Use the local file; otherwise download from CHECKPOINT_URL (recommended: your own bucket) or the official Drive id."""
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    url = os.environ.get("CHECKPOINT_URL")
    if url:
        import urllib.request
        urllib.request.urlretrieve(url, path)
    else:
        import gdown
        gdown.download(id=CKPT_GDRIVE_ID, output=str(path), quiet=True)
    if not path.exists():
        raise RuntimeError("DiffWater checkpoint could not be downloaded")
    return path


class DiffWaterEngine:
    name = "diffwater-uieb"

    def __init__(self, ckpt=None, device=None, preprocess=None):
        # "official" = resize to 256 then the repo's ColorChannelCompensation.three_c (applied to every input in the official UIEDataset for training AND
        # validation; the 6-channel UNet is conditioned on it). "legacy" = what AquaRecon used before the audit (raw resized input): kept only to
        # reproduce the E1-E4 enhanced images. Default can be set with DIFFWATER_PREPROCESS.
        self.preprocess = preprocess or os.environ.get("DIFFWATER_PREPROCESS", "official")
        if self.preprocess not in ("official", "legacy"):
            raise ValueError("preprocess must be 'official' or 'legacy'")
        self.ckpt = Path(ckpt or os.environ.get("DIFFWATER_CKPT", CKPT_DEFAULT))
        self._device = device
        self.mod = None
        self.net = None
        self.load_s = None
        self.sha = None
        self._lock = threading.Lock()

    @property
    def device(self):
        import torch
        return self._device or ("cuda" if torch.cuda.is_available() else "cpu")

    def checkpoint_present(self) -> bool:
        return self.ckpt.exists()

    def loaded(self) -> bool:
        return self.net is not None

    def load(self):
        with self._lock:
            if self.net is not None:
                return
            import torch
            t0 = time.time()
            self.mod = _load_infer_module()
            ensure_checkpoint(self.ckpt)
            h = hashlib.sha256()
            with open(self.ckpt, "rb") as f:
                for b in iter(lambda: f.read(1 << 24), b""):
                    h.update(b)
            self.sha = h.hexdigest()
            self.net = self.mod.build(str(self.ckpt), torch.device(self.device))
            self.load_s = round(time.time() - t0, 2)

    def enhance(self, pil_img, progress=None, cancelled=None, seed=0):
        """pil_img: PIL image. Returns (PIL 256x256 enhanced image, metadata)."""
        import numpy as np, psutil, torch
        from PIL import Image
        self.load()
        from model.ddpm_modules import diffusion  # third_party/DiffWater (path set by the loaded module)
        dev = torch.device(self.device)
        torch.manual_seed(seed)
        inp = pil_img.convert("RGB").resize((256, 256), Image.BICUBIC)
        arr = np.asarray(inp).astype(np.float32) / 255.0
        if self.preprocess == "official":
            sys.path.insert(0, str(ROOT / "third_party/DiffWater/DiffWater"))
            from model.ColorChannelCompensation import three_c   # the authors' own function, not reimplemented
            arr = np.clip(three_c(arr), 0, 1).astype(np.float32)
        x = torch.from_numpy(arr).permute(2, 0, 1)[None] * 2 - 1
        total = self.net.num_timesteps
        orig_tqdm = diffusion.tqdm

        def hooked(it, **kw):
            for n, v in enumerate(it):
                if cancelled and cancelled():
                    raise Cancelled()
                if progress:
                    progress(n, total)
                yield v
            if progress:
                progress(total, total)

        diffusion.tqdm = hooked
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        try:
            with torch.no_grad():
                y = self.net.restore(x.to(dev), continous=False)
        finally:
            diffusion.tqdm = orig_tqdm
        inf_s = time.time() - t0
        y = ((y.clamp(-1, 1).squeeze().cpu() + 1) / 2).permute(1, 2, 0).numpy()
        out = Image.fromarray((y * 255).round().astype(np.uint8))
        meta = dict(model=self.name, ckpt=self.ckpt.name, ckpt_sha256=self.sha, device=str(dev),
                    gpu=torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
                    torch=torch.__version__, steps=total, seed=seed, resolution=256, preprocess=self.preprocess,
                    inference_s=round(inf_s, 2), s_per_step=round(inf_s / total, 4),
                    model_load_s=self.load_s, peak_rss_mb=round(psutil.Process().memory_info().rss / 2**20),
                    peak_vram_mb=round(torch.cuda.max_memory_allocated() / 2**20) if dev.type == "cuda" else None)
        return out, meta

    def health(self) -> dict:
        import torch
        cuda = torch.cuda.is_available()
        return dict(engine=self.name, device=self.device, cuda=cuda,
                    gpu=torch.cuda.get_device_name(0) if cuda else None,
                    vram_total_mb=round(torch.cuda.get_device_properties(0).total_memory / 2**20) if cuda else None,
                    checkpoint_present=self.checkpoint_present(), model_loaded=self.loaded(), torch=torch.__version__)
