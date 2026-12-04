"""Seed a LOCAL demo account with the REAL COLMAP reconstruction already computed from the IUI3-RedSea images (runs/sfm_seathru).
No COLMAP re-run and nothing invented: the stored report/artifacts are loaded as-is. No training results are created: E1-E4 stay
'pending' until you train on a GPU or import real results.
  cd backend && python scripts/seed_demo.py [--src ../runs/sfm_seathru] [--email demo@example.com --password ...]
Uses the same DATABASE_URL / LOCAL_STORAGE_DIR as the API (backend/.env or environment)."""
import argparse, json, sys, zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ap = argparse.ArgumentParser()
ap.add_argument("--src", default=str(Path(__file__).resolve().parents[2] / "runs/sfm_seathru"))
ap.add_argument("--name", default="IUI3-RedSea (demo, real COLMAP run)"); ap.add_argument("--email", default="demo@example.com"); ap.add_argument("--password", default="aquarecon-demo-2026")
a = ap.parse_args()
src = Path(a.src); art = src / "work/artifacts"
if not (src / "input.zip").exists() or not (art / "report.json").exists():
    sys.exit(f"Real reconstruction files not found under {src}. Run backend/scripts/e2e_recon.py first (or upload images on the website).")

from sqlalchemy import select
from app.db import init_db, session_scope
from app.models import Project, Reconstruction, User
from app.security import hash_password
from app.storage import get_storage

init_db()
st = get_storage()
with session_scope() as db:
    u = db.scalars(select(User).where(User.email == a.email)).first()
    if not u:
        u = User(email=a.email, password_hash=hash_password(a.password)); db.add(u); db.flush()
    if db.scalars(select(Project).where(Project.user_id == u.id, Project.name == a.name)).first():
        print("demo reconstruction already seeded for", a.email); sys.exit(0)
    names = sorted(n for n in zipfile.ZipFile(src / "input.zip").namelist() if not n.endswith("/"))
    p = Project(user_id=u.id, name=a.name, kind="reconstruct"); db.add(p); db.flush()
    r = Reconstruction(project_id=p.id, user_id=u.id, input_kind="image", input_names=[Path(n).name for n in names], input_key="", status="succeeded",
                       stage="done", pct=100.0, message="Seeded from a real COLMAP run", report=json.loads((art / "report.json").read_text()))
    db.add(r); db.flush()
    r.input_key = f"recon/{r.id}/input.zip"
    st.put(r.input_key, (src / "input.zip").read_bytes(), "application/zip")
    arts = []
    for f in sorted(art.iterdir()):
        if f.is_file():
            st.put(f"recon/{r.id}/{f.name}", f.read_bytes()); arts.append(dict(name=f.name, key=f"recon/{r.id}/{f.name}", size=f.stat().st_size))
    r.artifacts = arts
    print(f"seeded reconstruction {r.id}: {len(names)} images, {len(arts)} artifacts, readiness {r.report['readiness']['level']}")
print(f"login: {a.email} / {a.password}")
