"""List or extract ONE scene from the official SeaThru-NeRF dataset zip (Google Drive, ~594 MB) using HTTP range
requests, so the whole archive is never downloaded.  Dataset: github.com/deborahLevy130/seathru_NeRF (Apache-2.0 code).
Usage:  python fetch_seathru_scene.py --list
        python fetch_seathru_scene.py --scene <top-level-folder> --out data/seathru"""
import argparse, io, re, zipfile
from collections import defaultdict
from pathlib import Path
import httpx

DRIVE_ID = "1RzojBFvBWjUUhuJb95xJPSNP3nJwZWaT"


def resolve_url():
    r = httpx.get(f"https://drive.google.com/uc?export=download&id={DRIVE_ID}", follow_redirects=True, timeout=60)
    t = r.text
    act = re.search(r'action="([^"]+)"', t).group(1)
    return httpx.URL(act, params=dict(re.findall(r'name="([^"]+)" value="([^"]*)"', t)))


class RangeFile(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos = url, 0
        h = httpx.get(url, headers={"Range": "bytes=0-0"}, follow_redirects=True, timeout=60)
        self.size = int(h.headers["content-range"].split("/")[1])

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def read(self, n=-1):
        if n < 0 or self.pos + n > self.size: n = self.size - self.pos
        if n <= 0: return b""
        r = httpx.get(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"}, follow_redirects=True, timeout=300)
        r.raise_for_status(); self.pos += len(r.content); return r.content

    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d; return len(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true"); ap.add_argument("--scene"); ap.add_argument("--out", default="data/seathru")
    ap.add_argument("--sub", default="", help="only entries whose path contains this substring (e.g. images_wb)")
    a = ap.parse_args()
    z = zipfile.ZipFile(RangeFile(resolve_url()))
    scenes = defaultdict(lambda: [0, 0])
    for i in z.infolist():
        if i.is_dir(): continue
        top = "/".join(i.filename.split("/")[:2])
        scenes[top][0] += 1; scenes[top][1] += i.compress_size
    if a.list or not a.scene:
        for k, (n, s) in sorted(scenes.items()): print(f"{k}: {n} files, {s / 2**20:.1f} MB compressed")
        return
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    todo = [i for i in z.infolist() if not i.is_dir() and i.filename.startswith(a.scene.rstrip("/") + "/") and a.sub in i.filename]
    print(f"extracting {len(todo)} files, {sum(i.compress_size for i in todo) / 2**20:.1f} MB")
    for i in todo:
        z.extract(i, out)
    print("done ->", out / a.scene)


if __name__ == "__main__":
    main()
