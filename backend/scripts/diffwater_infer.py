"""Minimal DiffWater inference (CPU/GPU), 256x256, batch 1. Records runtime + peak memory.
Usage: python diffwater_infer.py --input IMG --out OUTDIR [--ckpt PATH] [--steps 2000]
"""
import argparse, json, sys, time, threading
from pathlib import Path
import numpy as np, psutil, torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "third_party" / "DiffWater" / "DiffWater"))
from model.ddpm_modules import diffusion, unet  # noqa: E402

# Architecture/schedule values copied from the official config/config.yml
UNET = dict(in_channel=6, out_channel=3, inner_channel=64, norm_groups=16,
            channel_mults=[1, 2, 4, 8, 16], attn_res=[], res_blocks=1, dropout=0, image_size=256)
SCHED = dict(schedule="linear", n_timestep=2000, linear_start=1e-6, linear_end=1e-2)


def build(ckpt, device):
    net = diffusion.GaussianDiffusion(unet.UNet(**UNET), image_size=256, channels=3,
                                      loss_type="l1", conditional=True, schedule_opt=SCHED)
    net.set_new_noise_schedule(SCHED, device)  # registers schedule buffers stored in the checkpoint
    net.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=True)
    return net.to(device).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default=str(ROOT / "models/diffwater/UIEB/I860000_E607_gen.pth"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bench", type=int, default=0, help="run only N sampling steps (timing/memory benchmark; output is NOT a valid enhancement)")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    proc = psutil.Process(); peak = [proc.memory_info().rss]; stop = False
    def watch():
        while not stop:
            peak[0] = max(peak[0], proc.memory_info().rss); time.sleep(0.2)
    threading.Thread(target=watch, daemon=True).start()

    t0 = time.time(); net = build(a.ckpt, device); t_load = time.time() - t0
    src = Image.open(a.input).convert("RGB")
    inp = src.resize((256, 256), Image.BICUBIC)  # official pipeline resizes to 256x256
    x = torch.from_numpy(np.asarray(inp)).float().div(255).permute(2, 0, 1)[None] * 2 - 1
    if a.bench: net.num_timesteps = a.bench
    t0 = time.time()
    with torch.no_grad():
        y = net.restore(x.to(device), continous=False)
    t_inf = time.time() - t0
    y = ((y.clamp(-1, 1).squeeze().cpu() + 1) / 2).permute(1, 2, 0).numpy()
    if a.bench: out = out / "bench"; out.mkdir(exist_ok=True)
    Image.fromarray((y * 255).round().astype(np.uint8)).save(out / "enhanced_256.png")
    inp.save(out / "input_256.png")
    stop = True
    rep = dict(device=str(device), torch=torch.__version__, steps=a.bench or SCHED["n_timestep"], bench=bool(a.bench), s_per_step=round(t_inf / (a.bench or SCHED["n_timestep"]), 3), seed=a.seed,
               input=str(a.input), model_load_s=round(t_load, 2), inference_s=round(t_inf, 2),
               peak_rss_mb=round(peak[0] / 2**20), ckpt=Path(a.ckpt).name)
    (out / "run.json").write_text(json.dumps(rep, indent=2)); print(json.dumps(rep))

if __name__ == "__main__":
    main()
