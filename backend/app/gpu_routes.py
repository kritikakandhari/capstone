"""GPU worker connection API. Reading the status needs a login; testing/connecting/warming up/disconnecting is ADMIN-only (and disabled in
production unless ALLOW_WORKER_CONFIG=true). Credentials go in, never come out."""
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from . import gpu_link
from .gpu_link import LinkError
from sqlalchemy.orm import Session

from .db import get_db
from .models import User
from .security import admin_user, current_user, is_admin, rate_limit

gpu = APIRouter(prefix="/api/gpu", dependencies=[Depends(rate_limit("api", "rl_api_per_min", 60))])


class Link(BaseModel):
    url: str
    token: str
    force: bool = False


def _guard():
    if gpu_link.kaggle_mode():
        raise HTTPException(409, "This server runs in Kaggle mode (EXECUTOR=kaggle): the remote tunnel worker is disabled. Restart without --gpu kaggle to use a tunnel.")
    if not gpu_link.allowed():
        raise HTTPException(403, "Runtime worker configuration is disabled on this deployment (set WORKER_URL/WORKER_TOKEN in the host environment, or ALLOW_WORKER_CONFIG=true).")


def _err(e: LinkError):
    raise HTTPException(e.code, str(e))


@gpu.get("/status")
def gpu_status(refresh: bool = False, user: User = Depends(current_user), db: Session = Depends(get_db)):
    adm = is_admin(db, user)
    st = gpu_link.status(refresh=bool(refresh and adm))   # only an admin can force a fresh round of Kaggle API calls
    st["is_admin"] = adm
    if not st["is_admin"]:   # ordinary users see capability only, not where the worker is or how it was configured
        for k in ("host", "last_error", "source", "train_message"):
            st.pop(k, None)
        st["can_configure"] = False
        if st.get("kaggle"):   # users see the layer states, not account names, dataset names or file lists
            k = st["kaggle"]; st["kaggle"] = dict(credentials=dict(ok=k["credentials"]["ok"]), auth=dict(ok=k["auth"]["ok"]), assets=dict(ok=k["assets"].get("ok", False)),
                                                    submit_ready=k["submit_ready"], gpu_verified=k["gpu_verified"], accelerator=k["accelerator"], next=k.get("next"))
    return st


@gpu.post("/test")
def gpu_test(body: Link, admin: User = Depends(admin_user)):
    """Test credentials without saving them (admin only: this makes the server open a connection to a given host)."""
    _guard()
    try:
        return gpu_link.probe(gpu_link.clean_url(body.url), body.token)
    except LinkError as e:
        _err(e)


@gpu.post("/connect")
def gpu_connect(body: Link, admin: User = Depends(admin_user)):
    _guard()
    try:
        return gpu_link.connect(body.url, body.token, force=body.force)
    except LinkError as e:
        _err(e)


@gpu.post("/warmup")
def gpu_warmup(admin: User = Depends(admin_user)):
    _guard()
    try:
        return gpu_link.warmup()
    except LinkError as e:
        _err(e)


@gpu.delete("/connect")
def gpu_disconnect(force: bool = False, admin: User = Depends(admin_user)):
    _guard()
    try:
        return gpu_link.disconnect(force=force)
    except LinkError as e:
        _err(e)
