"""research helpers (pure; no DB/HTTP). Everything reported comes from stored run artifacts; anything missing stays None / 'not available'."""
import csv, io, math

SFM_ROWS = [("registration_rate", "Registration rate", "higher"), ("images_registered", "Registered images", "higher"), ("points3d", "Sparse points", "higher"),
            ("mean_reprojection_error_px", "Mean reprojection error (px)", "lower"), ("mean_track_length", "Mean track length", "higher")]
SFM_NOTE = ("Raw and enhanced images were each run through COLMAP separately, so camera poses differ between the two models. Sparse-point count and reprojection "
            "error are not directly comparable across different point sets; treat deltas as descriptive, not as proof that enhancement helps.")
RAW_ONLY = "Training experiments E1-E4 use ONE shared COLMAP model (raw images) for all configurations; this separate COLMAP comparison is the secondary study."


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def sfm_compare(raw, enh):
    """raw/enh: dict(id, names, params, stats). Returns comparability checks + rows. Never computes a verdict."""
    checks = []
    def chk(name, ok, detail):
        checks.append(dict(check=name, passed=bool(ok), detail=detail))
    rn, en = sorted(raw["names"]), sorted(enh["names"])
    chk("same image file names", [n.rsplit(".", 1)[0] for n in rn] == [n.rsplit(".", 1)[0] for n in en], f"{len(rn)} vs {len(en)} images")
    chk("identical COLMAP parameters", (raw["params"] or {}) == (enh["params"] or {}), "params compared key by key")
    chk("both succeeded with stored statistics", bool(raw["stats"]) and bool(enh["stats"]), "")
    ok = all(c["passed"] for c in checks)
    rows = []
    for k, label, better in SFM_ROWS:
        a, b = (raw["stats"] or {}).get(k), (enh["stats"] or {}).get(k)
        rows.append(dict(key=k, label=label, better=better, raw=a if _num(a) else None, enhanced=b if _num(b) else None,
                         delta=(b - a) if _num(a) and _num(b) else None))
    return dict(raw_id=raw["id"], enhanced_id=enh["id"], comparable=ok, checks=checks, rows=rows, notes=[SFM_NOTE])


def pair_checks(raw, enh):
    """Training-pair protocol checks from stored run reports."""
    out = []
    def chk(name, ok, detail):
        out.append(dict(check=name, passed=bool(ok), detail=detail))
    chk("same reconstruction (camera poses)", raw["reconstruction_id"] == enh["reconstruction_id"], "")
    chk("same preset", raw["preset"] == enh["preset"], f"{raw['preset']} vs {enh['preset']}")
    chk("same iterations", raw.get("steps_trained") == enh.get("steps_trained"), f"{raw.get('steps_trained')} vs {enh.get('steps_trained')}")
    sa, sb = (raw.get("settings") or {}), (enh.get("settings") or {})
    # only the controlled settings must match; images/exp/label differ by design between a raw and an enhanced run
    keys = [k for k in ("seed", "iters", "downscale", "eval_interval", "steps_per_save", "preset", "method") if k in sa or k in sb]
    diff = [k for k in keys if sa.get(k) != sb.get(k)]
    chk("same settings (seed, downscale, method)", bool(keys) and not diff, "differs: " + ", ".join(diff) if diff else ("settings recorded" if keys else "settings not stored"))
    ea, eb = raw.get("eval_names"), enh.get("eval_names")
    chk("same held-out views", bool(ea) and sorted(ea) == sorted(eb or []), f"{len(ea or [])} vs {len(eb or [])} views" if ea and eb else "eval names not stored")
    return out


def kind_label(run):
    return "smoke test (not a research result)" if run["preset"] == "smoke" else "full run"


def build_report(recon_id, runs, sfm=None, enh_evals=None, depth_runs=None):
    """runs: list of dict(experiment, preset, source, status, steps_trained, settings, eval_names, metrics{original_gt,own_gt}, reconstruction_id)."""
    rows = []
    for r in runs:
        if r["status"] != "succeeded":
            continue
        rows.append(dict(experiment=r["experiment"], label=r.get("label"), preset=r["preset"], kind=kind_label(r), source=r["source"], steps_trained=r.get("steps_trained"),
                         n_eval_views=len(r.get("eval_names") or []) or None, **{f"{ref}_{k}": ((r.get("metrics") or {}).get(ref) or {}).get(k) for ref in ("original_gt", "own_gt") for k in ("psnr", "ssim", "lpips")}))
    by = {}
    for r in runs:
        if r["status"] == "succeeded":
            cur = by.get(r["experiment"])
            if not cur or (r["preset"] == "full") > (cur["preset"] == "full"):
                by[r["experiment"]] = r
    pairs = []
    for method, a, b in (("Nerfacto", "E1", "E2"), ("Splatfacto", "E3", "E4")):
        if a in by and b in by:
            c = pair_checks(by[a], by[b])
            pairs.append(dict(method=method, raw=a, enhanced=b, comparable=all(x["passed"] for x in c), checks=c))
        else:
            pairs.append(dict(method=method, raw=a, enhanced=b, comparable=None, checks=[], pending=[x for x in (a, b) if x not in by]))
    return dict(reconstruction_id=recon_id, experiments=rows, pairs=pairs, sfm_comparison=sfm, enhancement_evaluations=enh_evals or [], depth_runs=depth_runs or [],
                labels=dict(smoke="smoke = pipeline validation (2,000 iterations, reduced resolution); not a research result",
                            depth="monocular depth is RELATIVE inverse depth; accuracy numbers exist only where genuine ground truth was supplied",
                            enhancement="UIQM/UCIQE are no-reference proxies; PSNR/SSIM only against a supplied paired reference (pseudo-ground-truth for UIEB-type data)",
                            sfm=RAW_ONLY, unverified="rendered depth from NeRF/3DGS and the GPU paths in worker/render_depth.py are not yet verified on a real checkpoint"))


def report_csv(rep):
    buf = io.StringIO(); w = csv.writer(buf)
    w.writerow(["section", "id", "variant", "metric", "value", "note"])
    for e in rep["experiments"]:
        for k, v in e.items():
            if k.startswith(("original_gt_", "own_gt_")):
                w.writerow(["training", e["experiment"], e["preset"], k, "" if v is None else v, f"{e['kind']}; source={e['source']}; steps={e['steps_trained']}"])
    for p in rep["pairs"]:
        w.writerow(["pair_protocol", f"{p['raw']}_vs_{p['enhanced']}", p["method"], "comparable", "" if p["comparable"] is None else p["comparable"], "; ".join(c["check"] for c in p["checks"] if not c["passed"]) or ("pending: " + ",".join(p.get("pending", [])) if p["comparable"] is None else "all checks passed")])
    s = rep.get("sfm_comparison")
    if s:
        for r in s["rows"]:
            for tag in ("raw", "enhanced"):
                w.writerow(["colmap", s[f"{tag}_id"], tag, r["key"], "" if r[tag] is None else r[tag], "comparable" if s["comparable"] else "NOT comparable"])
    for ev in rep["enhancement_evaluations"]:
        for tag in ("raw", "enhanced"):
            for k, v in ev["summary"][tag].items():
                w.writerow(["enhancement_eval", ev["id"], tag, k, "" if v is None else v, "full-reference vs " + ev["dataset"]["name"] if ev.get("full_reference") else "no-reference proxy"])
    for d in rep["depth_runs"]:
        for k, v in (d.get("mean_metrics") or {}).items():
            w.writerow(["depth_gt", d["id"], "", k, v, "after affine alignment; relative depth vs supplied ground truth"])
    return buf.getvalue()
