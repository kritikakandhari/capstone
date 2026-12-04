"""Sample reconstructed scene (research): public read-only API, whitelist, matching helper. Uploads are NEVER substituted by stored results."""
import io
import pytest
from PIL import Image

from app import demo
from test_api import png_bytes

pytestmark = pytest.mark.skipif(not (demo.available() and (demo.pack_dir() / "images").exists()), reason="sample scene assets not built (backend/scripts/build_demo_assets.py)")


def test_match_helper():
    stem = demo.manifest()["items"][0]["stem"]
    raw = (demo.pack_dir() / "images" / f"{stem}.png").read_bytes()
    assert demo.match(raw, "whatever.png")["how"] == "identical-file"
    assert demo.match(png_bytes((50, 50)), "other.png") is None


def test_file_api_is_whitelisted(make_client):
    c = make_client("")
    stem = demo.manifest()["items"][0]["stem"]
    assert c.get(f"/api/demo/file/enhanced/{stem}").status_code == 200
    for bad in ("..%2f..%2f.env", "nope", "../manifest"):
        assert c.get(f"/api/demo/file/image/{bad}").status_code == 404
    assert c.get("/api/demo/file/secret/x").status_code == 404
    assert c.get("/api/demo").json()["available"] is True
    assert c.get("/api/demo/report").status_code == 200
