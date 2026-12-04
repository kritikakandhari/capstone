"""Validation of a DiffWater result package (output.png + run.json) produced by worker.offline_job, shared by the manual import route and the
automatic Kaggle executor, so both accept exactly the same evidence."""
import hashlib, io, json, zipfile

from PIL import Image

KEEP = ("model", "ckpt", "ckpt_sha256", "device", "gpu", "torch", "steps", "seed", "resolution", "preprocess", "inference_s", "s_per_step", "peak_vram_mb")


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def validate_result_zip(raw: bytes, job_id: str | None, input_png: bytes | None, max_mb=30):
    """-> (output_png_bytes, meta dict). Raises ValueError with every problem found."""
    if len(raw) > max_mb * 2**20:
        raise ValueError("result zip too large")
    try:
        z = zipfile.ZipFile(io.BytesIO(raw))
        if set(z.namelist()) != {"output.png", "run.json"} or sum(i.file_size for i in z.infolist()) > 40 * 2**20:
            raise ValueError("zip must contain exactly output.png and run.json")
        run = json.loads(z.read("run.json")); png = z.read("output.png")
        im = Image.open(io.BytesIO(png)); im.load(); meta = run["meta"]
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"invalid result package: {e}")
    problems = []
    if job_id is not None and run.get("job_id") != job_id: problems.append("job id does not match")
    if input_png is not None and run.get("input_sha256") != sha256(input_png): problems.append("input hash does not match the stored input")
    if im.format != "PNG" or im.size != (256, 256) or im.mode != "RGB": problems.append("output must be a 256x256 RGB PNG")
    if meta.get("model") != "diffwater-uieb" or int(meta.get("steps") or 0) != 2000: problems.append("not a full 2000-step DiffWater run")
    if not meta.get("ckpt_sha256"): problems.append("checkpoint hash missing")
    if problems:
        raise ValueError("; ".join(problems))
    return png, {k: meta.get(k) for k in KEEP}
