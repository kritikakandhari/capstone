"""Run a Nerfstudio CLI (`ns-export`, `ns-eval`, `ns-train`) with the scoped trusted-checkpoint loader installed:
    python -m worker.ns_run export gaussian-splat --load-config ... --output-dir ...
Only manifest-verified local checkpoints are loaded with weights_only=False (see worker/trusted_ckpt.py)."""
import importlib, sys

ENTRY = {"export": "nerfstudio.scripts.exporter", "eval": "nerfstudio.scripts.eval", "train": "nerfstudio.scripts.train"}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ENTRY:
        sys.exit(f"usage: python -m worker.ns_run {{{','.join(ENTRY)}}} <args...>")
    from . import trusted_ckpt
    trusted_ckpt.install()
    mod = importlib.import_module(ENTRY[sys.argv[1]])
    sys.argv = [f"ns-{sys.argv[1]}", *sys.argv[2:]]
    mod.entrypoint()


if __name__ == "__main__":
    main()
