"""enhancement metrics, provenance gating, enhanced-ZIP validation, COLMAP comparison, research report. All images are SYNTHETIC test data."""
import io, json, math, zipfile

import numpy as np
import pytest
from PIL import Image

from app import research
from conftest import register
from test_training_api import env  # noqa: F401
from worker import enhance_eval as EE
from worker import render_depth

MAN = dict(name="synthetic-test", licence="test only", source_url="n/a", reference_kind="pseudo-ground-truth", split="test")


def _img(seed=0, size=(96, 80), gain=1.0):
    a = np.random.default_rng(seed).random((size[1], size[0], 3)).astype(np.float32) * 0.6 + 0.2
    return np.clip(a * gain, 0, 1)


def _png(a):
    b = io.BytesIO(); Image.fromarray((a * 255).round().astype(np.uint8)).save(b, "PNG"); return b.getvalue()


def test_full_reference_values_exact():
    a = _img()
    assert EE.full_ref(a, a) == dict(psnr=float("inf"), ssim=pytest.approx(1.0))
    b = np.clip(a + 0.1, 0, 1)
    assert EE.full_ref(a, b)["psnr"] == pytest.approx(-10 * math.log10(np.mean((a - b) ** 2)))
    with pytest.raises(ValueError, match="size mismatch"):
        EE.full_ref(a, _img(size=(50, 50)))


def test_no_reference_metrics_finite_and_sensitive():
    flat = np.full((64, 64, 3), 0.5, np.float32)
    rich = _img(1, (64, 64))
    for im in (flat, rich):
        assert all(math.isfinite(v) for v in EE.uiqm(im).values()) and math.isfinite(EE.uciqe(im))
    assert EE.uciqe(rich) > EE.uciqe(flat) and EE.uiqm(rich)["uiqm"] > EE.uiqm(flat)["uiqm"]


def test_evaluate_requires_manifest_for_reference_and_never_invents(tmp_path):
    for d in ("raw", "enh", "ref"):
        (tmp_path / d).mkdir()
    for n in ("a", "b"):
        Image.fromarray((_img(3) * 255).astype(np.uint8)).save(tmp_path / "raw" / f"{n}.png")
        Image.fromarray((_img(3, gain=1.2) * 255).astype(np.uint8)).save(tmp_path / "enh" / f"{n}.png")
        Image.fromarray((_img(3, gain=1.1) * 255).astype(np.uint8)).save(tmp_path / "ref" / f"{n}.png")
    nr = EE.evaluate(tmp_path / "raw", tmp_path / "enh")
    assert not nr["full_reference"] and "psnr" not in nr["summary"]["enhanced"] and any("not computed" in n for n in nr["notes"])
    with pytest.raises(ValueError, match="manifest"):
        EE.evaluate(tmp_path / "raw", tmp_path / "enh", tmp_path / "ref", {"name": "x"})
    fr = EE.evaluate(tmp_path / "raw", tmp_path / "enh", tmp_path / "ref", MAN)
    assert fr["summary"]["enhanced"]["psnr"] > fr["summary"]["raw"]["psnr"] > 0  # enhanced is closer to the (synthetic) reference by construction
    EE.to_csv(fr, tmp_path / "r.csv")
    assert "psnr" in (tmp_path / "r.csv").read_text()


def test_depth_gt_manifest_rejects_estimated_gt():
    from worker import depth_gt_eval as G
    with pytest.raises(ValueError, match="not ground truth"):
        G.validate_manifest(dict(name="x", licence="y", source_url="z", gt_kind="monocular estimated"))
    with pytest.raises(ValueError, match="missing"):
        G.validate_manifest({})
    assert G.validate_manifest(dict(name="x", licence="y", source_url="z", gt_kind="stereo range maps"))


def test_render_depth_helper(tmp_path):
    d = np.linspace(1, 5, 40 * 30, dtype=np.float32).reshape(30, 40)
    r = render_depth.save_depth(tmp_path, "v1", d[..., None])
    assert np.load(tmp_path / "v1__rendered_depth.npy").shape == (30, 40) and (tmp_path / "v1__rendered_depth_color.png").exists() and r["min"] == 1.0
    with pytest.raises(ValueError):
        render_depth.save_depth(tmp_path, "bad", np.full((4, 4), np.nan))


def _side(i, names, stats, params=None):
    return dict(id=i, names=names, params=params or {"a": 1}, stats=stats)


def test_sfm_compare_checks():
    s1 = dict(registration_rate=0.9, images_registered=26, points3d=1000, mean_reprojection_error_px=0.8, mean_track_length=4.0)
    s2 = dict(s1, registration_rate=0.8, points3d=900)
    c = research.sfm_compare(_side("r", ["a.jpg", "b.jpg"], s1), _side("e", ["a.png", "b.png"], s2))
    assert c["comparable"] and next(r for r in c["rows"] if r["key"] == "points3d")["delta"] == -100
    bad = research.sfm_compare(_side("r", ["a.jpg"], s1), _side("e", ["a.png", "b.png"], s2, {"a": 2}))
    assert not bad["comparable"]
    none = research.sfm_compare(_side("r", ["a.jpg"], s1), _side("e", ["a.jpg"], None))
    assert not none["comparable"] and all(r["enhanced"] is None for r in none["rows"])


def _run(exp, preset="smoke", steps=2000, names=("v1", "v2"), settings=None, psnr=20.0):
    return dict(experiment=exp, preset=preset, source="imported", status="succeeded", steps_trained=steps, settings=settings if settings is not None else {"seed": 1},
                eval_names=list(names), reconstruction_id="R", metrics=dict(original_gt=dict(psnr=psnr, ssim=0.5, lpips=None), own_gt=dict(psnr=1, ssim=1, lpips=1)))


def test_report_pairs_and_csv_do_not_invent():
    rep = research.build_report("R", [_run("E1"), _run("E3"), _run("E4", steps=3000)])
    p = {x["method"]: x for x in rep["pairs"]}
    assert p["Nerfacto"]["comparable"] is None and p["Nerfacto"]["pending"] == ["E2"]
    assert p["Splatfacto"]["comparable"] is False and not next(c for c in p["Splatfacto"]["checks"] if c["check"] == "same iterations")["passed"]
    assert all("smoke" in e["kind"] for e in rep["experiments"])
    csv_text = research.report_csv(rep)
    assert "original_gt_lpips,,smoke" in csv_text.replace("\r", "") or ",original_gt_lpips,," in csv_text.replace("\r", "")
    ok = research.build_report("R", [_run("E1"), _run("E2")])
    assert ok["pairs"][0]["comparable"] is True
    assert research.build_report("R", [_run("E1"), _run("E2", names=("v1", "v3"))])["pairs"][0]["comparable"] is False


def test_api_enhancement_eval_and_report(env):
    c, h, ft, mk = env
    files = lambda tag, g: [(tag, (f"{n}.png", _png(_img(5, gain=g)), "image/png")) for n in ("a", "b")]
    r = c.post("/api/research/enhancement-eval", headers=h, files=files("raw", 1.0) + files("enhanced", 1.2))
    assert r.status_code == 201 and not r.json()["full_reference"] and r.json()["summary"]["enhanced"]["uiqm"] is not None
    r2 = c.post("/api/research/enhancement-eval", headers=h, files=files("raw", 1.0) + files("enhanced", 1.2) + files("reference", 1.1))
    assert r2.status_code == 400 and "manifest" in r2.text
    r3 = c.post("/api/research/enhancement-eval", headers=h, data=dict(manifest=json.dumps(MAN)), files=files("raw", 1.0) + files("enhanced", 1.2) + files("reference", 1.1))
    assert r3.status_code == 201 and r3.json()["summary"]["enhanced"]["psnr"] is not None
    other = register(c)
    assert c.get(f"/api/research/enhancement-evals/{r3.json()['id']}", headers=other).status_code == 404
    rid, _ = mk()
    rep = c.get(f"/api/research/report?reconstruction={rid}", headers=h)
    assert rep.status_code == 200 and rep.json()["experiments"] == [] and len(rep.json()["enhancement_evaluations"]) == 2
    assert all(p["comparable"] is None for p in rep.json()["pairs"])
    assert c.get(f"/api/research/report?reconstruction={rid}&format=csv", headers=h).headers["content-type"].startswith("text/csv")
    assert c.get(f"/api/research/report?reconstruction={rid}", headers=other).status_code == 404


def test_api_validate_enhanced_zip(env):
    c, h, ft, mk = env
    from app.db import session_scope
    from app.models import Reconstruction
    from app.storage import get_storage
    rid, _ = mk()
    orig = _png(_img(7))
    def zipped(items):
        b = io.BytesIO()
        with zipfile.ZipFile(b, "w") as z:
            for n, d in items.items():
                z.writestr(n, d)
        return b.getvalue()
    get_storage().put("recon/x/input.zip", zipped({"a.png": orig}))
    good = c.post(f"/api/research/reconstructions/{rid}/validate-enhanced", headers=h, files=dict(enhanced_zip=("e.zip", zipped({"a.png": _png(_img(7, gain=1.3))}))))
    assert good.json()["valid"] is True
    for items in ({"a.png": orig}, {"a.png": _png(_img(7, size=(40, 40)))}, {}, {"a.png": _png(_img(7, gain=1.3)), "extra.png": orig}):
        assert c.post(f"/api/research/reconstructions/{rid}/validate-enhanced", headers=h, files=dict(enhanced_zip=("e.zip", zipped(items)))).json()["valid"] is False
    assert c.post(f"/api/research/reconstructions/{rid}/validate-enhanced", headers=h, files=dict(enhanced_zip=("e.zip", b"nope"))).status_code == 400


# ---------------------------------------------------------------- multi-view consistency (SYNTHETIC scene)
def _consistency_scene(tmp_path, gains=(1.0, 1.0, 1.0)):
    from worker import consistency as CO
    tmp_path.mkdir(parents=True, exist_ok=True); m = tmp_path / "model"; m.mkdir()
    (m / "cameras.txt").write_text("1 PINHOLE 80 60 50 50 40 30\n")
    pts = [(10 + 5 * i, 12 + 3 * i) for i in range(12)]
    rows = []
    for k in range(3):
        rows.append(f"{k + 1} 1 0 0 0 0 0 0 1 v{k}.png")
        rows.append(" ".join(f"{x} {y} {i}" for i, (x, y) in enumerate(pts)))
    (m / "images.txt").write_text("# header\n" + "\n".join(rows) + "\n")
    base = np.random.default_rng(1).random((60, 80, 3)).astype(np.float32) * 0.5 + 0.25
    base = np.kron(base[::5, ::5], np.ones((5, 5, 1), np.float32))  # smooth patches so 5x5 sampling is stable
    d = tmp_path / "img"; d.mkdir()
    for k, g in enumerate(gains):
        Image.fromarray((np.clip(base * np.array([g, 1.0, 1.0 / g]), 0, 1) * 255).round().astype(np.uint8)).save(d / f"v{k}.png")
    return CO, m, d


def test_consistency_identical_sets_and_colour_cast(tmp_path):
    CO, m, raw = _consistency_scene(tmp_path / "a")
    same = CO.evaluate(m, raw, raw)
    assert same["raw"]["mean_dE"] < 0.5 and same["paired"]["dE"]["mean_diff_enh_minus_raw"] == 0 and "proxy" in same["kind"] and len(same["limitations"]) >= 4
    _, _, cast = _consistency_scene(tmp_path / "b", gains=(0.8, 1.0, 1.25))   # per-view colour cast = the inconsistency this metric must detect
    rep = CO.evaluate(m, raw, cast)
    assert rep["paired"]["dE"]["mean_diff_enh_minus_raw"] > 3 and rep["paired"]["ab"]["frac_points_enhanced_lower"] == 0.0
    lo, hi = rep["paired"]["dE"]["ci95_bootstrap"]; assert lo <= rep["paired"]["dE"]["mean_diff_enh_minus_raw"] <= hi
    with pytest.raises(ValueError, match="identical observations"):
        import shutil; (cast / "v2.png").unlink(); CO.evaluate(m, raw, cast)


def test_duplicate_registration_is_409_not_500(make_client):
    c = make_client("", EXECUTOR="none")
    body = dict(email="dup@example.com", password="correct horse battery")
    assert c.post("/api/auth/register", json=body).status_code == 200
    assert c.post("/api/auth/register", json=body).status_code == 409


# ---------------------------------------------------------------- dense depth-warp (SYNTHETIC textured plane, known geometry)
def _plane_scene(tmp_path, k=0.0):
    """World plane Z=Z0 with a smooth texture; camera A = identity, camera B = translated+rotated. Images are rendered by ray/plane intersection."""
    from worker import depth_warp as DW
    W, H, f, Z0 = 160, 120, 150.0, 5.0
    cam = dict(fx=f, fy=f, cx=W / 2, cy=H / 2, k=k)
    def tex(X, Y):
        return np.stack([0.5 + 0.4 * np.sin(1.3 * X + 0.4 * Y), 0.5 + 0.4 * np.cos(0.9 * Y - 0.3 * X), 0.5 + 0.3 * np.sin(0.7 * X * Y * 0.2 + 1)], -1).astype(np.float32)
    def render(M):   # M = world->cam
        v, u = np.mgrid[0:H, 0:W].astype(np.float64); u += .5; v += .5
        xn, yn = DW.undistort((u - cam["cx"]) / f, (v - cam["cy"]) / f, k)
        d = np.stack([xn, yn, np.ones_like(xn)], -1) @ M[:3, :3]           # ray dirs in world (R^T applied to cam rays)
        C = -M[:3, :3].T @ M[:3, 3]
        t = (Z0 - C[2]) / d[..., 2]; P = C + d * t[..., None]
        return tex(P[..., 0], P[..., 1]), (t[..., None] * np.stack([xn, yn, np.ones_like(xn)], -1))[..., 2]
    MA = np.eye(4)
    ang = 0.08; R = np.array([[np.cos(ang), 0, np.sin(ang)], [0, 1, 0], [-np.sin(ang), 0, np.cos(ang)]]); MB = np.eye(4); MB[:3, :3] = R; MB[:3, 3] = [-0.8, 0.1, 0.05]
    imA, zA = render(MA); imB, _ = render(MB)
    return DW, cam, MA, MB, imA, imB, zA, (W, H)


@pytest.mark.parametrize("k", [0.0, -0.05])
def test_depth_warp_synthetic_plane(tmp_path, k):
    DW, cam, MA, MB, imA, imB, zA, (W, H) = _plane_scene(tmp_path, k)
    warped, ok = DW.warp_pair(imB, zA, cam, cam, MA, MB, "z")
    assert ok.mean() > 0.6 and np.abs(warped[ok] - imA[ok]).mean() < 0.02          # true depth -> near-zero photometric error
    bad, okb = DW.warp_pair(imB, zA * 1.4, cam, cam, MA, MB, "z")
    assert np.abs(bad[okb] - imA[okb]).mean() > 5 * np.abs(warped[ok] - imA[ok]).mean()  # wrong depth must be detected (control)
    v, u = np.mgrid[0:H, 0:W].astype(np.float64); xn, yn = DW.undistort((u + .5 - cam["cx"]) / cam["fx"], (v + .5 - cam["cy"]) / cam["fy"], k)
    ray = zA * np.sqrt(xn * xn + yn * yn + 1)                                          # same geometry expressed as ray distance
    w2, ok2 = DW.warp_pair(imB, ray, cam, cam, MA, MB, "ray")
    assert np.allclose(w2[ok & ok2], warped[ok & ok2], atol=1e-4)
    xd, yd = DW.distort(xn, yn, k); xr, yr = DW.undistort(xd, yd, k, 30); assert np.abs(xr - xn).max() < 1e-6   # distortion round trip


def test_pair_protocol_ignores_by_design_differences_but_catches_real_ones():
    base = dict(seed=42, iters=2000, downscale=2, eval_interval=8, preset="smoke", method="splatfacto")
    a = _run("E3", settings=dict(base, images="original", exp="E3", label="x")); b = _run("E4", settings=dict(base, images="enhanced", exp="E4", label="y"))
    assert research.build_report("R", [a, b])["pairs"][1]["comparable"] is True
    c = _run("E4", settings=dict(base, seed=7, images="enhanced", exp="E4"))
    r = research.build_report("R", [a, c])["pairs"][1]
    assert r["comparable"] is False and "seed" in next(x for x in r["checks"] if x["check"].startswith("same settings"))["detail"]
