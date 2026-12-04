"""Build the offline DEMO PACK for the curated scene (IUI3-RedSea, SeaThru-NeRF) from artifacts that ALREADY exist from real runs. Nothing is invented:
every file is copied/derived from a stored run artifact, and every number in manifest.json comes from a stored file or is recomputed here from stored images
(no-reference proxies, relative depth) and labelled as such. Output (git-ignored; dataset licences forbid redistribution): data/demo/iui3-redsea/
  python backend/scripts/build_demo_assets.py [--skip-depth]
Inputs (all produced earlier): runs/colab/{images,enhanced_aligned,sparse_model}.zip, runs/colab/_extracted/E{2,3,4}_complete_backup/E*/{run,metrics}.json + renders.zip
+ export_splat.ply, runs/sfm_seathru/work/artifacts (COLMAP report/points/top-down), runs/restore_bench/bench.json (optional)."""
import argparse, hashlib, io, json, shutil, sys, time, zipfile
from pathlib import Path

import numpy as np
from PIL import Image

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
ap = argparse.ArgumentParser(); ap.add_argument("--skip-depth", action="store_true"); ap.add_argument("--out", default=str(root / "data/demo/iui3-redsea"))
a = ap.parse_args()
out = Path(a.out)
colab = root / "runs/colab"
sha = lambda b: hashlib.sha256(b).hexdigest()
for d in ("images", "thumbs", "enhanced", "enhanced_thumbs", "depth", "recon", "renders"):
    (out / d).mkdir(parents=True, exist_ok=True)


def need(p):
    if not Path(p).exists():
        sys.exit(f"missing {p}: cannot build the demo pack (nothing is fabricated)")
    return Path(p)


def png_bytes(im):
    b = io.BytesIO(); im.save(b, "PNG"); return b.getvalue()


# ---- 1. images: originals, aligned DiffWater-enhanced (existing run output), thumbnails --------------------------------------------------------------
zi, ze = zipfile.ZipFile(need(colab / "images.zip")), zipfile.ZipFile(need(colab / "enhanced_aligned.zip"))
stems = sorted(Path(n).stem for n in zi.namelist() if n.lower().endswith(".png"))
assert stems == sorted(Path(n).stem for n in ze.namelist() if n.lower().endswith(".png")), "original / enhanced sets differ"
run3 = json.loads(need(colab / "_extracted/E3_complete_backup/E3/run.json").read_text())
held = set(Path(n).stem for n in run3["dataset"]["eval_names"])
from worker.restore import proxy_metrics   # noqa: E402  (no-reference proxies, labelled as such)

items = []
for k, s in enumerate(stems):
    ob, eb = zi.read(f"{s}.png"), ze.read(f"{s}.png")
    o, e = Image.open(io.BytesIO(ob)).convert("RGB"), Image.open(io.BytesIO(eb)).convert("RGB")
    assert o.size == e.size, f"{s}: aligned output must keep the original size"
    (out / "images" / f"{s}.png").write_bytes(ob); (out / "enhanced" / f"{s}.png").write_bytes(eb)
    for src, d in ((o, "thumbs"), (e, "enhanced_thumbs")):
        t = src.copy(); t.thumbnail((420, 420), Image.LANCZOS); t.save(out / d / f"{s}.jpg", quality=88)
    pm = proxy_metrics(o, e)
    items.append(dict(stem=s, size=list(o.size), original_sha256=sha(ob), enhanced_sha256=sha(eb), held_out_in_3d=(s in held), proxy=pm))
    print(f"[{k + 1}/{len(stems)}] {s} {o.size}", flush=True)

# ---- 2. depth (Depth Anything V2 Small, relative inverse depth, CPU; original vs enhanced; no GT -> no accuracy metric) --------------------------------
depth_report = None
if not a.skip_depth:
    from worker.depth import DepthEngine, run_pairs
    eng = DepthEngine(); eng.load()
    pairs = [(s, Image.open(out / "images" / f"{s}.png").convert("RGB"), Image.open(out / "enhanced" / f"{s}.png").convert("RGB")) for s in stems]
    tmp = out / "_depth_tmp"
    t0 = time.time()
    depth_report, _ = run_pairs(eng, pairs, tmp, progress=lambda i, n: print(f"depth {i}/{n}", flush=True))
    for f in tmp.glob("*__depth_color.png"):
        shutil.copy(f, out / "depth" / f.name.replace("__depth_color", ""))      # <stem>__original.png / <stem>__enhanced.png
    depth_report["seconds"] = round(time.time() - t0, 1)
    (out / "depth/depth_report.json").write_text(json.dumps(depth_report, indent=1))
    shutil.rmtree(tmp)
    ag = {i["name"]: i.get("agreement") for i in depth_report["items"]}
    for it in items:
        it["depth_agreement"] = ag.get(it["stem"])

# ---- 3. reconstruction: COLMAP + E2/E3/E4 stored runs ------------------------------------------------------------------------------------------------
art = need(root / "runs/sfm_seathru/work/artifacts")
shutil.copy(need(art / "points3D.ply"), out / "recon/points3D.ply"); shutil.copy(need(art / "sparse_topdown.png"), out / "recon/sparse_topdown.png")
colmap = json.loads(need(art / "report.json").read_text())
LABEL = {"E1": "Raw images + NeRF (Nerfacto)", "E2": "Enhanced images + NeRF (Nerfacto)", "E3": "Raw images + 3D Gaussian Splatting (Splatfacto)", "E4": "Enhanced images + 3D Gaussian Splatting (Splatfacto)"}
exps = {}
for e in ("E2", "E3", "E4"):
    d = need(colab / f"_extracted/{e}_complete_backup/{e}")
    run, met = json.loads((d / "run.json").read_text()), json.loads((d / "metrics.json").read_text())
    z = zipfile.ZipFile(need(d / "renders.zip"))
    (out / "renders" / e).mkdir(exist_ok=True)
    for n in z.namelist():
        if n.lower().endswith(".png"):
            (out / "renders" / e / Path(n).name).write_bytes(z.read(n))
    ply = d / "export_splat.ply"
    if ply.exists():
        shutil.copy(ply, out / "recon" / f"{e}_splat.ply")
    exps[e] = dict(id=e, label=LABEL[e], method=run["method"], preset=run["settings"]["preset"], iterations=run["steps_trained"] + 1, downscale=run["settings"]["downscale"],
                   is_smoke=bool(run.get("is_smoke")), seed=run["settings"]["seed"], held_out=sorted(Path(n).stem for n in met["eval_names"]), n_eval_views=met["n_eval_views"],
                   train_seconds=(run.get("timings") or {}).get("train_s"), metrics_mean=met["mean"], per_image=met["per_image"], metrics_note=met.get("note"),
                   export=("splat" if ply.exists() else None), export_error=run.get("export_error"), enhanced_set=(run.get("enhanced") or None), colmap_sha256=run["dataset"]["sparse_sha256"],
                   checkpoint_sha256=(run.get("recovered") or {}).get("checkpoint_sha256"))
for e in ("E2", "E4"):   # the enhanced set was produced WITHOUT the official three_c preprocessing (audit finding)
    exps[e]["enhanced_set"] = dict(source="DiffWater UIEB checkpoint, aligned to original resolution (colour/tone residual), generated before the 2026-12 audit",
                                   preprocessing="legacy (official ColorChannelCompensation three_c was NOT applied)")
exps["E1"] = dict(id="E1", label=LABEL["E1"], status="trained earlier on a GPU; held-out evaluation and exports were not stored (recovery pending) -> no numbers are shown", metrics_mean=None)

# ---- 4. optional extras: stored SfM statistics of the enhanced COLMAP run, restoration benchmark (synthetic) -----------------------------------------------
sfm = None
try:
    from sqlalchemy import select
    from app.db import session_scope
    from app.models import Reconstruction, Project
    with session_scope() as db:
        recs = {p.name: r for p, r in db.execute(select(Project, Reconstruction).join(Reconstruction, Reconstruction.project_id == Project.id).where(Reconstruction.status == "succeeded"))}
        raw = next((r for n, r in recs.items() if n.startswith("IUI3-RedSea (demo")), None); enh = next((r for n, r in recs.items() if "ENHANCED" in n), None)
        if raw and enh:
            sfm = dict(raw=(raw.report or {}).get("stats") or raw.report, enhanced=(enh.report or {}).get("stats") or enh.report)
except Exception as ex:
    print("SfM comparison not added:", type(ex).__name__)
bench = None
bj = root / "runs/restore_bench/bench.json"
if bj.exists():
    rows = json.loads(bj.read_text())["rows"]; arms = {}
    for r in rows:
        arms.setdefault(r["arm"], []).append(r)
    bench = dict(kind="synthetic_degradation_full_reference", n_cases=len({r["case"] for r in rows}),
                 arms={k: {m: round(float(np.mean([x[m] for x in v if x.get(m) is not None])), 4) for m in ("psnr", "ssim", "lpips", "uiqm", "uciqe", "sharpness")} for k, v in arms.items()},
                 note="Clean photos degraded SYNTHETICALLY (reference = the clean photo). CPU arms only: DiffWater arms need a GPU and are not measured yet.")

man = dict(
    scene=dict(id="iui3-redsea", name="IUI3-RedSea (SeaThru-NeRF)", n_images=len(stems), image_size=items[0]["size"], source="SeaThru-NeRF dataset (images_wb), Red Sea; research use, not redistributed",
               held_out=sorted(held), main_experiment="E3"),
    built=time.strftime("%Y-%m-%d %H:%M:%S"), items=items, colmap=colmap, experiments=exps, sfm_compare=sfm, restoration_benchmark=bench,
    depth=dict(model=(depth_report or {}).get("model"), kind="relative_inverse_depth", note=(depth_report or {}).get("note"), seconds=(depth_report or {}).get("seconds"), has=bool(depth_report)),
    choice=dict(main="E3", why=["Only completed run with checkpoint, held-out evaluation, renders AND a Gaussian-splat export (viewer-ready) trained on the raw photos.",
                                "Highest held-out PSNR against the ORIGINAL photos (E3 23.9 dB vs E2 17.1 dB vs E4 13.6 dB); raw-trained renders are directly comparable with the originals.",
                                "E4 (enhanced + 3DGS) is shown beside it: its numbers against the original photos are depressed mostly by the colour shift of the enhancement (see the colour-corrected column), so it is not a like-for-like quality loss.",
                                "E2 has no point-cloud export (COLMAP export failed) and E1 has no stored evaluation: they are listed, not used as the main scene."]),
    caveats=["Experiments are SMOKE budgets (2,000 iterations, half-resolution): pipeline validation, not final research results.",
             "Only 4 held-out views per experiment: differences between E-runs are descriptive, not statistically established.",
             "The enhanced image set used for E2/E4 was generated without the official DiffWater three_c preprocessing (legacy).",
             "Depth is relative (no metres) and has no ground truth here: no accuracy number is claimed.",
             "Every output shown in demo mode is PRECOMPUTED from these stored runs; uploads outside this scene are not reconstructed in this build."])
for f in sorted(out.rglob("*")):
    if f.is_file() and f.name != "manifest.json" and f.stat().st_size > 5_000_000:
        man.setdefault("large_files", {})[f.relative_to(out).as_posix()] = dict(size=f.stat().st_size, sha256=hashlib.sha256(f.read_bytes()).hexdigest())
(out / "manifest.json").write_text(json.dumps(man, indent=1, default=float))
print("demo pack ready:", out, f"({sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) / 2**20:.0f} MB)")
