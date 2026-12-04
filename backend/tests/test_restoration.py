"""Restoration modes through the real API. Colour/geometry products are checked on the FakeEngine DiffWater result (test-only engine); the detail
stage uses the REAL Real-ESRGAN x4plus checkpoint on a tiny image (skipped if the checkpoint is absent)."""
import io, time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from conftest import TOKEN, png_bytes, register, wait_job

ROOT = Path(__file__).resolve().parents[2]


def _up(c, h, size, mode=None, scale=None, name="a.png"):
    data = {"name": "r", "mode": "aligned"}
    if mode: data["mode"] = mode
    if scale: data["scale"] = str(scale)
    return c.post("/api/projects", files=[("files", (name, png_bytes(size, (30, 90, 120)), "image/png"))], data=data, headers=h)


def _img(c, h, jid, kind):
    r = c.get(f"/api/jobs/{jid}/image/{kind}", headers=h); assert r.status_code == 200, (kind, r.status_code)
    return Image.open(io.BytesIO(r.content))


def test_aligned_keeps_resolution_and_aspect_standard_is_256(make_client, worker):
    c = make_client(worker_url=worker["url"], token=TOKEN); h = register(c)
    j = wait_job(c, h, _up(c, h, (203, 133)).json()["jobs"][0]["id"])           # default = aligned
    assert j["status"] == "succeeded" and j["meta"]["restoration"]["mode"] == "aligned" and j["meta"]["restoration"]["aspect_preserved"] is True
    assert _img(c, h, j["id"], "restored").size == (203, 133) and _img(c, h, j["id"], "original").size == (203, 133) and _img(c, h, j["id"], "output").size == (256, 256)
    pm = j["meta"]["restoration"]["proxy_metrics"]
    assert pm["kind"] == "no_reference_proxy" and {"uiqm", "uciqe", "sharpness"} <= set(pm["before"])
    s = wait_job(c, h, _up(c, h, (203, 133), "standard").json()["jobs"][0]["id"])
    assert s["meta"]["restoration"]["aspect_preserved"] is False and c.get(f"/api/jobs/{s['id']}/image/restored", headers=h).status_code == 404


def test_bad_options_rejected(make_client, worker):
    c = make_client(worker_url=worker["url"], token=TOKEN); h = register(c)
    assert _up(c, h, (40, 30), "turbo").status_code == 400
    assert _up(c, h, (40, 30), "aligned", 4).status_code == 400
    assert _up(c, h, (40, 30), "advanced", 3).status_code == 400


@pytest.mark.skipif(not (ROOT / "models/realesrgan/RealESRGAN_x4plus.pth").exists(), reason="Real-ESRGAN checkpoint not present")
def test_detail_only_runs_on_cpu_without_any_gpu_and_advanced_scales(make_client, worker):
    c = make_client(worker_url="", token="", executor="none"); h = register(c)          # NO GPU configured at all
    j = wait_job(c, h, _up(c, h, (36, 24), "detail", 2).json()["jobs"][0]["id"], t=180)
    assert j["status"] == "succeeded" and j["meta"]["source"] == "local_cpu" and j["meta"]["restoration"]["detail"]["checkpoint_sha256"].startswith("4fa0d389")
    assert _img(c, h, j["id"], "restored").size == (72, 48) and j["meta"]["restoration"]["disclosure"]
    # advanced = detail + DiffWater colour residual (needs a diffusion result: connect the test worker)
    c2 = make_client(worker_url=worker["url"], token=TOKEN); h2 = register(c2)
    a = wait_job(c2, h2, _up(c2, h2, (36, 24), "advanced", 2).json()["jobs"][0]["id"], t=180)
    assert a["status"] == "succeeded" and _img(c2, h2, a["id"], "restored").size == (72, 48) and a["meta"]["restoration"]["mode"] == "advanced"


def test_oversized_advanced_falls_back_to_aligned_with_warning(make_client, worker, monkeypatch):
    from worker import restore
    monkeypatch.setattr(restore, "MAX_DETAIL_PX_CPU", 100)
    c = make_client(worker_url=worker["url"], token=TOKEN); h = register(c)
    j = wait_job(c, h, _up(c, h, (60, 40), "advanced", 1).json()["jobs"][0]["id"])
    assert j["status"] == "succeeded", j["meta"]
    assert "restoration" in j["meta"], str(j["meta"].get("restoration_error")) + str(sorted(j["meta"]))
    assert j["meta"]["restoration"]["mode"] == "aligned" and "skipped" in j["meta"]["restoration"]["warning"]


def test_every_product_downloads_with_correct_headers_and_size(make_client, worker):
    c = make_client(worker_url=worker["url"], token=TOKEN); h = register(c)
    j = wait_job(c, h, _up(c, h, (61, 41), "aligned").json()["jobs"][0]["id"])
    for kind, size in (("original", (61, 41)), ("restored", (61, 41)), ("output", (256, 256))):
        r = c.get(f"/api/jobs/{j['id']}/image/{kind}?download=1", headers=h)
        assert r.status_code == 200 and "attachment" in r.headers.get("content-disposition", "").lower() and r.content[:4] == b"\x89PNG", kind
        assert Image.open(io.BytesIO(r.content)).size == size, kind
    other = register(c)    # another user can never download them
    for kind in ("original", "restored", "output"):
        assert c.get(f"/api/jobs/{j['id']}/image/{kind}?download=1", headers=other).status_code in (403, 404)
