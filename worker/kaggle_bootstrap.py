"""Non-interactive environment bootstrap for an AUTOMATIC Kaggle batch job (internet-enabled script kernel) that trains Nerfacto / Splatfacto.
It performs, in a fresh Kaggle session, the SAME steps as notebooks/kaggle_setup.ipynb (pins verified earlier on a Tesla T4, sm_75):
  PyTorch 2.11.0+cu130 -> nerfstudio 1.1.5 + gsplat 1.4.0 -> tiny-cuda-nn 2.0 (compiled for sm_75, ~10-20 min) -> gsplat CUDA backend check.
Every step is idempotent (skipped when the pinned version is already importable) and fails loudly with the failing command's output tail.
HONEST STATUS: written locally (no GPU here) and not yet executed end to end on Kaggle; first use = validation. Installs consume session time of the free
GPU quota (typically 30-45 min before training starts). Usage:  python -m worker.kaggle_bootstrap [--check]"""
import importlib.metadata as md
import os, shutil, subprocess, sys

PINS = dict(torch="2.11.0", nerfstudio="1.1.5", gsplat="1.4.0")
ENV = dict(LIBRARY_PATH="/usr/local/nvidia/lib64", TORCH_CUDA_ARCH_LIST="7.5", TCNN_CUDA_ARCHITECTURES="75", NO_COLOR="1")


def _ver(pkg):
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


def run(cmd, what):
    print(f"[bootstrap] {what}: {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env={**os.environ, **ENV})
    if r.returncode != 0:
        print(r.stdout[-4000:])
        sys.exit(f"[bootstrap] FAILED at '{what}' (exit {r.returncode}); see the output above")
    return r.stdout


def state():
    return dict(torch=(_ver("torch") or "").split("+")[0], nerfstudio=_ver("nerfstudio"), gsplat=_ver("gsplat"), tinycudann=_ver("tinycudann"))


def main():
    check_only = "--check" in sys.argv
    os.environ.update(ENV)
    s = state(); print("[bootstrap] found:", s, flush=True)
    if check_only:
        ok = s["torch"] == PINS["torch"] and s["nerfstudio"] == PINS["nerfstudio"] and s["gsplat"] == PINS["gsplat"] and s["tinycudann"]
        print("[bootstrap] environment complete" if ok else "[bootstrap] environment incomplete"); sys.exit(0 if ok else 1)
    if s["torch"] != PINS["torch"]:
        run('pip install -q "torch==2.11.0+cu130" torchvision --index-url https://download.pytorch.org/whl/cu130', "PyTorch 2.11.0+cu130")
    if s["nerfstudio"] != PINS["nerfstudio"] or s["gsplat"] != PINS["gsplat"]:
        run('pip install -q ninja "nerfstudio==1.1.5" "gsplat==1.4.0" scikit-image scipy pyyaml psutil gdown pillow opencv-python-headless', "nerfstudio + gsplat")
    s = state()
    if s["torch"] != PINS["torch"]:
        sys.exit(f"[bootstrap] pip changed torch to {s['torch']}; refusing to continue (pins verified only with {PINS['torch']})")
    if not s["tinycudann"]:
        run('pip install -q --no-build-isolation "git+https://github.com/NVlabs/tiny-cuda-nn@v2.0#subdirectory=bindings/torch"', "tiny-cuda-nn 2.0 (compile for sm_75)")
    code = ("import torch, tinycudann, gsplat.cuda._backend as b; assert torch.cuda.is_available(), 'no GPU'; assert b._C is not None, 'gsplat CUDA backend not built'; "
            "from gsplat import rasterization; d='cuda'; n=16; m=torch.randn(n,3,device=d)*.2+torch.tensor([0,0,3.],device=d); "
            "q=torch.nn.functional.normalize(torch.randn(n,4,device=d),dim=-1); K=torch.tensor([[[100.,0,64],[0,100.,48],[0,0,1]]],device=d); "
            "img,a,_=rasterization(m,q,torch.full((n,3),.05,device=d),torch.full((n,),.8,device=d),torch.rand(n,3,device=d),torch.eye(4,device=d)[None],K,128,96); "
            "assert img.shape==(1,96,128,3) and float(a.max())>0; print('gsplat+tcnn OK on', torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))")
    print(run(f'{sys.executable} -c "{code}"', "functional check (GPU)").strip())
    if not shutil.which("ns-train"):
        sys.exit("[bootstrap] ns-train not on PATH after installation")
    print("[bootstrap] environment ready:", state(), flush=True)


if __name__ == "__main__":
    main()
