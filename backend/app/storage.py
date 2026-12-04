"""Object storage abstraction: local filesystem (dev) or S3-compatible (AWS S3, Cloudflare R2, MinIO, B2)."""
from pathlib import Path

from .config import get_settings


class LocalStorage:
    kind = "local"

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _p(self, key):
        p = (self.root / key).resolve()
        if self.root not in p.parents:
            raise ValueError("bad key")
        return p

    def put(self, key, data: bytes, content_type="application/octet-stream"):
        p = self._p(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)

    def get(self, key) -> bytes:
        return self._p(key).read_bytes()

    def delete(self, key):
        self._p(key).unlink(missing_ok=True)

    def check(self):
        t = self._p(".healthcheck")
        t.write_bytes(b"ok")
        return True


class S3Storage:
    kind = "s3"

    def __init__(self, s):
        import boto3  # imported lazily: only needed in production
        self.bucket = s.s3_bucket
        self.c = boto3.client("s3", endpoint_url=s.s3_endpoint_url or None, region_name=s.s3_region,
                              aws_access_key_id=s.s3_access_key_id or None,
                              aws_secret_access_key=s.s3_secret_access_key or None)

    def put(self, key, data: bytes, content_type="application/octet-stream"):
        self.c.put_object(Bucket=self.bucket, Key=key, Body=data, ContentType=content_type)

    def get(self, key) -> bytes:
        return self.c.get_object(Bucket=self.bucket, Key=key)["Body"].read()

    def delete(self, key):
        self.c.delete_object(Bucket=self.bucket, Key=key)

    def check(self):
        self.c.head_bucket(Bucket=self.bucket)
        return True


_storage = None


def get_storage():
    global _storage
    if _storage is None:
        s = get_settings()
        _storage = S3Storage(s) if s.storage_backend == "s3" else LocalStorage(s.local_storage_dir)
    return _storage


def reset_storage():
    global _storage
    _storage = None
