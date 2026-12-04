"""Training API/runner plumbing with a FAKE trainer (test-only; produces no research numbers). Real training needs a CUDA worker."""
import time

import pytest

from conftest import register


class FakeTrain:
    kind = "fake"

    def __init__(self):
        self.ready, self.subs, self.mode = True, [], "ok"
        self.n = 0

    def health(self):
        return dict(ready=self.ready, message="ready" if self.ready else "no gpu", gpu="Fake T4")

    def submit(self, exp, preset, images, sparse, enhanced=None, overrides=None):
        self.subs.append(dict(exp=exp, preset=preset, images=images, sparse=sparse, enhanced=enhanced))
        return f"r{len(self.subs)}"

    def state(self, rid):
        self.n += 1
        if self.mode == "fail":
            return dict(status="failed", error="CUDA out of memory", log_tail="...OOM...")
        if self.mode == "slow" or self.n < 3:
            return dict(status="running", stage="training", pct=50.0, step=1000, total=2000, message="Step 1000/2000")
        arts = ["run.json", "metrics.json", "train.log"] + (["enhanced_aligned.zip"] if self.subs[-1]["exp"] in ("E2", "E4") and not self.subs[-1]["enhanced"] else [])
        return dict(status="succeeded", artifacts=arts, step=2000, total=2000, report=dict(metrics={"own_gt": {"psnr": 1.0}}, is_smoke=True))

    def artifact(self, rid, name):
        return b"PK-fake-" + name.encode()

    def cancel(self, rid):
        pass

    discard = cancel


@pytest.fixture()
def env(make_client):
    from app import train_exec
    from app.db import session_scope
    from app.models import Project, Reconstruction
    c = make_client("", EXECUTOR="none", SFM_EXECUTOR="none", TRAIN_EXECUTOR="remote")
    h = register(c)
    ft = FakeTrain()
    train_exec.set_train(ft)

    def mk_recon(level="ready", status="succeeded"):
        uid = c.get("/api/auth/me", headers=h).json()["id"]
        with session_scope() as db:
            p = Project(user_id=uid, name="scene", kind="reconstruct"); db.add(p); db.flush()
            r = Reconstruction(project_id=p.id, user_id=uid, input_kind="image", input_names=["a.png"], input_key="recon/x/input.zip", status=status,
                               report=dict(readiness=dict(level=level), stats={}),
                               artifacts=[dict(name="sparse_model.zip", key="recon/x/sparse_model.zip", size=3)])
            db.add(r); db.flush()
            from app.storage import get_storage
            get_storage().put("recon/x/input.zip", b"IMG"); get_storage().put("recon/x/sparse_model.zip", b"SPARSE")
            return r.id, p.id
    return c, h, ft, mk_recon


def wait(c, h, tid, want=("succeeded", "failed", "cancelled"), t=15):
    end = time.time() + t
    while time.time() < end:
        j = c.get(f"/api/training/{tid}", headers=h).json()
        if j["status"] in want:
            return j
        time.sleep(0.05)
    raise AssertionError(j)


def test_gates(env):
    c, h, ft, mk = env
    rid, _ = mk(level="not_ready")
    assert c.post(f"/api/reconstructions/{rid}/training", json=dict(experiment="E1"), headers=h).status_code == 409
    rid, _ = mk()
    assert c.post(f"/api/reconstructions/{rid}/training", json=dict(experiment="E9"), headers=h).status_code == 400
    ft.ready = False
    r = c.post(f"/api/reconstructions/{rid}/training", json=dict(experiment="E1"), headers=h)
    assert r.status_code == 503 and "no gpu" in r.text
    h2 = register(c)
    ft.ready = True
    assert c.post(f"/api/reconstructions/{rid}/training", json=dict(experiment="E1"), headers=h2).status_code == 404
    st = c.get("/api/training/status").json()
    assert [e["id"] for e in st["experiments"]] == ["E1", "E2", "E3", "E4"]


def test_flow_artifacts_history_and_enhanced_reuse(env):
    c, h, ft, mk = env
    rid, pid = mk()
    t1 = c.post(f"/api/reconstructions/{rid}/training", json=dict(experiment="E2", preset="smoke"), headers=h).json()
    assert c.post(f"/api/reconstructions/{rid}/training", json=dict(experiment="E1"), headers=h).status_code == 429  # one active run
    j = wait(c, h, t1["id"])
    assert j["status"] == "succeeded" and j["is_smoke"] and {a["name"] for a in j["artifacts"]} >= {"run.json", "enhanced_aligned.zip"}
    assert ft.subs[0]["images"] == b"IMG" and ft.subs[0]["sparse"] == b"SPARSE" and ft.subs[0]["enhanced"] is None
    d = c.get(f"/api/training/{t1['id']}/artifact/run.json", headers=h)
    assert d.status_code == 200 and "attachment" in d.headers["content-disposition"] and d.content == b"PK-fake-run.json"
    # the generated aligned set is stored on the reconstruction and reused (not regenerated) by the next enhanced run
    rec = c.get(f"/api/reconstructions/{rid}", headers=h).json()
    assert "enhanced_aligned.zip" in [a["name"] for a in rec["artifacts"]] and len(rec["training"]) == 1
    t2 = c.post(f"/api/reconstructions/{rid}/training", json=dict(experiment="E4"), headers=h).json()
    wait(c, h, t2["id"])
    assert ft.subs[1]["enhanced"] == b"PK-fake-enhanced_aligned.zip"
    p = c.get(f"/api/projects/{pid}", headers=h).json()
    assert [t["experiment"] for t in p["training"]] == ["E2", "E4"]
    assert c.delete(f"/api/projects/{pid}", headers=h).status_code == 204


def test_failure_and_cancel(env):
    c, h, ft, mk = env
    rid, pid = mk()
    ft.mode = "fail"
    t = c.post(f"/api/reconstructions/{rid}/training", json=dict(experiment="E1"), headers=h).json()
    j = wait(c, h, t["id"])
    assert j["status"] == "failed" and "out of memory" in j["error"] and "OOM" in j["log_tail"] and not j["artifacts"] and j["metrics"] is None
    ft.mode = "slow"
    t = c.post(f"/api/reconstructions/{rid}/training", json=dict(experiment="E3"), headers=h).json()
    wait(c, h, t["id"], want=("running",))
    assert c.post(f"/api/training/{t['id']}/cancel", headers=h).json()["status"] == "cancelled"
    assert c.get(f"/api/training/{t['id']}/artifact/run.json", headers=h).status_code == 404
