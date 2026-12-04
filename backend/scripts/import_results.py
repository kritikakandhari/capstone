"""Upload a recovered bundle (worker.recover output) to the local website as an IMPORTED training run.
  python backend/scripts/import_results.py --bundle recovered/E1_import_bundle.zip --reconstruction <id> --email you@x --password ...
Results are stored with source='imported' and shown as such; nothing is retrained."""
import argparse, json, sys, urllib.request, uuid
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--bundle", required=True); ap.add_argument("--reconstruction", required=True)
ap.add_argument("--email", required=True); ap.add_argument("--password", required=True)
ap.add_argument("--api", default="http://127.0.0.1:8000"); ap.add_argument("--experiment"); ap.add_argument("--preset")
a = ap.parse_args()


def call(path, data=None, headers=None):
    req = urllib.request.Request(a.api + path, data=data, headers=headers or {})
    try:
        return json.load(urllib.request.urlopen(req))
    except urllib.error.HTTPError as e:
        sys.exit(f"{e.code}: {e.read().decode()[:400]}")


tok = call("/api/auth/login", json.dumps(dict(email=a.email, password=a.password)).encode(), {"Content-Type": "application/json"})["token"]
b = uuid.uuid4().hex
parts = []
for k, v in (("experiment", a.experiment), ("preset", a.preset)):
    if v:
        parts.append(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
parts.append(f'--{b}\r\nContent-Disposition: form-data; name="bundle"; filename="{Path(a.bundle).name}"\r\nContent-Type: application/zip\r\n\r\n'.encode() + Path(a.bundle).read_bytes() + b"\r\n")
parts.append(f"--{b}--\r\n".encode())
r = call(f"/api/reconstructions/{a.reconstruction}/training/import", b"".join(parts),
         {"Authorization": f"Bearer {tok}", "Content-Type": f"multipart/form-data; boundary={b}"})
print("imported:", r["experiment"], r["preset"], r["source"], json.dumps(r["metrics"]))
