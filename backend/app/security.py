"""Argon2 password hashing, JWT bearer auth, in-memory sliding-window rate limiter."""
import time
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from .config import get_settings
from .db import get_db
from .models import User

_ph = PasswordHasher()
_bearer = HTTPBearer(auto_error=False)


def hash_password(pw: str) -> str:
    return _ph.hash(pw)


def verify_password(pw: str, hashed: str) -> bool:
    try:
        return _ph.verify(hashed, pw)
    except (VerifyMismatchError, Exception):
        return False


def make_token(user_id: str) -> str:
    s = get_settings()
    exp = datetime.now(timezone.utc) + timedelta(minutes=s.access_token_minutes)
    return jwt.encode({"sub": user_id, "exp": exp}, s.secret_key, algorithm="HS256")


def current_user(cred: HTTPAuthorizationCredentials | None = Depends(_bearer), db: Session = Depends(get_db)) -> User:
    if not cred:
        raise HTTPException(401, "Not authenticated")
    try:
        data = jwt.decode(cred.credentials, get_settings().secret_key, algorithms=["HS256"])
    except jwt.PyJWTError:
        raise HTTPException(401, "Invalid or expired token")
    user = db.get(User, data.get("sub"))
    if not user:
        raise HTTPException(401, "Unknown user")
    return user


# ---- rate limiting (per process; use a shared store such as Redis if you scale to several replicas) ----
_hits: dict = defaultdict(deque)


def client_ip(request: Request) -> str:
    if get_settings().trust_proxy:
        xff = request.headers.get("x-forwarded-for")
        if xff:
            return xff.split(",")[-1].strip()   # rightmost = the address our own trusted proxy appended (the leftmost entries are client-controlled and spoofable)
    return request.client.host if request.client else "unknown"


def rate_limit(bucket: str, limit_attr: str, window_s: int):
    def dep(request: Request):
        limit = getattr(get_settings(), limit_attr)
        key = (bucket, client_ip(request))
        q = _hits[key]
        t = time.monotonic()
        while q and q[0] < t - window_s:
            q.popleft()
        if len(q) >= limit:
            raise HTTPException(429, f"Rate limit exceeded; retry in {int(window_s - (t - q[0])) + 1}s",
                                headers={"Retry-After": str(window_s)})
        q.append(t)
    return dep


def reset_rate_limits():
    _hits.clear()


def is_admin(db: Session, user: User) -> bool:
    """Admin = flagged in the DB, listed in ADMIN_EMAILS, or (non-production, ADMIN_EMAILS empty) the oldest account = the owner of a local install."""
    s = get_settings()
    if user.is_admin or user.email.lower() in {e.strip().lower() for e in s.admin_emails.split(",") if e.strip()}:
        return True
    if not s.is_prod and not s.admin_emails.strip():
        from sqlalchemy import select
        first = db.scalar(select(User).order_by(User.created_at, User.id).limit(1))
        return bool(first and first.id == user.id)
    return False


def admin_user(user: User = Depends(current_user), db: Session = Depends(get_db)) -> User:
    if not is_admin(db, user):
        raise HTTPException(403, "Only the site administrator can change the shared GPU worker")
    return user
