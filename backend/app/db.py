from contextlib import contextmanager
from pathlib import Path
from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from .config import get_settings


class Base(DeclarativeBase):
    pass


_engine = None
_Session = None


def init_db(url: str | None = None):
    """Create engine + tables. (Alembic migrations are a later hardening step; create_all is idempotent.)"""
    global _engine, _Session
    url = url or get_settings().database_url
    kw = {}
    if url.startswith("sqlite"):
        p = url.replace("sqlite:///", "", 1)
        if p and p != ":memory:":
            Path(p).parent.mkdir(parents=True, exist_ok=True)
        kw["connect_args"] = {"check_same_thread": False}
    else:
        kw["pool_pre_ping"] = True
    _engine = create_engine(url, **kw)
    _Session = sessionmaker(_engine, expire_on_commit=False)
    from . import models  # noqa: F401
    Base.metadata.create_all(_engine)
    _add_missing_columns(_engine)
    return _engine


def get_db():
    s = _Session()
    try:
        yield s
    finally:
        s.close()


@contextmanager
def session_scope():
    s = _Session()
    try:
        yield s
        s.commit()
    except Exception:
        s.rollback()
        raise
    finally:
        s.close()


def _add_missing_columns(engine):
    """Additive-only schema upgrade for existing databases (create_all never alters tables): add nullable/defaulted columns that models
    gained later. No data is dropped or rewritten."""
    from sqlalchemy import inspect, text
    insp = inspect(engine)
    for table in Base.metadata.sorted_tables:
        if not insp.has_table(table.name):
            continue
        have = {c["name"] for c in insp.get_columns(table.name)}
        for col in table.columns:
            if col.name not in have:
                ddl = f'ALTER TABLE {table.name} ADD COLUMN {col.name} {col.type.compile(engine.dialect)}'
                if col.default is not None and getattr(col.default, "is_scalar", False):
                    ddl += f" DEFAULT '{col.default.arg}'"
                with engine.begin() as c:
                    c.execute(text(ddl))
