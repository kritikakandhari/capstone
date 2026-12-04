"""Public, read-only DEMO API (no login, no GPU): serves the precomputed curated scene. See app/demo.py."""
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from . import demo
from .config import get_settings
from .security import rate_limit

dm = APIRouter(prefix="/api/demo", dependencies=[Depends(rate_limit("api", "rl_api_per_min", 120))])
NOT_BUILT = "The sample reconstruction is not installed on this server. Build it locally with backend/scripts/build_demo_assets.py (see the README)."


@dm.get("")
def demo_info():
    m = demo.manifest()
    if not m:
        return dict(available=False, message=NOT_BUILT)
    return dict(available=True, assets_present=demo.assets_present(), scene=m["scene"], built=m["built"], items=[dict(stem=i["stem"], size=i["size"], held_out_in_3d=i["held_out_in_3d"], proxy=i["proxy"], depth_agreement=i.get("depth_agreement")) for i in m["items"]],
                experiments={k: {a: b for a, b in v.items() if a not in ("per_image",)} for k, v in m["experiments"].items()}, choice=m["choice"], caveats=m["caveats"], depth=m["depth"],
                colmap=m["colmap"].get("stats") or m["colmap"], assets=dict(splat_E3=demo.file_for("splat_E3") is not None, splat_E4=demo.file_for("splat_E4") is not None,
                                                                        points=demo.file_for("points") is not None, topdown=demo.file_for("topdown") is not None))


@dm.get("/report")
def demo_report():
    r = demo.report()
    if not r:
        raise HTTPException(404, NOT_BUILT)
    return r


@dm.get("/file/{kind}")
@dm.get("/file/{kind}/{name}")
def demo_file(kind: str, name: str = ""):
    r = demo.file_for(kind, name)
    if not r:
        raise HTTPException(404, "Not available in the demo pack")
    p, mt = r
    return FileResponse(p, media_type=mt, headers={"Cache-Control": "public, max-age=3600", "X-Content-Type-Options": "nosniff"})


@dm.post("/match", dependencies=[Depends(rate_limit("upload", "rl_upload_per_hour", 3600))])
async def demo_match(file: UploadFile = File(...)):
    """Does this image belong to the curated demo scene? (identical file, identical pixels, or same name + size)."""
    from .routes import validate_image
    s = get_settings()
    raw = await file.read(int(s.max_upload_mb * 2**20) + 1)
    validate_image(raw, file.filename or "image", s)
    r = demo.match(raw, file.filename or "")
    return dict(matched=bool(r), **(r or {}), message=("Part of the curated demo scene: precomputed results are available." if r else
            "Not part of the curated demo scene. Full 3D reconstruction is only available for the demo scene in this build; enhancement runs through the GPU or the CPU detail-only mode."))
