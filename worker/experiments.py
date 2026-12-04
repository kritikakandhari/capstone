"""The four research configurations and their (identical-where-it-matters) training settings.
NOTE: labels follow the request (E1 raw+NeRF, E2 enhanced+NeRF, E3 raw+3DGS, E4 enhanced+3DGS);
the original spec numbers them differently (E2/E3 swapped). Only the labels differ, not the design."""
EXPERIMENTS = {
    "E1": dict(images="original", method="nerfacto", label="Original images + NeRF (Nerfacto)"),
    "E2": dict(images="enhanced", method="nerfacto", label="Enhanced images + NeRF (Nerfacto)"),
    "E3": dict(images="original", method="splatfacto", label="Original images + Gaussian Splatting (Splatfacto)"),
    "E4": dict(images="enhanced", method="splatfacto", label="Enhanced images + Gaussian Splatting (Splatfacto)"),
}
# smoke = cheap validation run on a T4 (NOT a research result); full = Nerfstudio default budget (30k its)
PRESETS = {
    "smoke": dict(iters=2000, downscale=2, steps_per_save=1000, timeout_min=60),
    "full": dict(iters=30000, downscale=1, steps_per_save=5000, timeout_min=240),
}
COMMON = dict(seed=42, eval_interval=8)  # LLFF convention: every 8th image held out (LLFF convention)


def settings(exp, preset):
    return {**COMMON, **PRESETS[preset], **EXPERIMENTS[exp], "preset": preset, "exp": exp}


def train_args(exp, preset, ds_dir, out_dir):
    """ns-train command. Camera pose optimisation is OFF so every run uses the COLMAP poses exactly as estimated."""
    s = settings(exp, preset)
    images_dir = "images" if s["images"] == "original" else "images_enhanced"
    return ["ns-train", s["method"], "--output-dir", out_dir, "--experiment-name", exp, "--timestamp", "run",
            "--max-num-iterations", s["iters"], "--steps-per-save", s["steps_per_save"], "--machine.seed", s["seed"],
            "--machine.num-devices", 1, "--vis", "tensorboard", "--viewer.quit-on-train-completion", "True",
            "--pipeline.model.camera-optimizer.mode", "off",
            "colmap", "--data", ds_dir, "--colmap-path", "sparse/0", "--images-path", images_dir,
            "--downscale-factor", s["downscale"], "--eval-mode", "interval", "--eval-interval", s["eval_interval"]]
