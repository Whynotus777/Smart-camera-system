"""Resumable, checksum-verified upload of clips and manifests (never raw segments) to central storage, so
training data leaves the store box without a network cut costing a re-send or a clip ever being lost.

One small interface, two backends: an S3-compatible bucket (multipart upload; each part carries
Content-MD5, the finished object's ETag must equal the locally computed multipart ETag) and a local
directory (append to a .partial file, sha256 before the rename). An interrupted upload resumes from the
bytes the backend already holds, found from the backend itself, so no local state can go stale. A local
clip is deleted only after the stored object verifies, and not while it still waits for human review
(Label Studio serves it from disk). Manifests are re-uploaded whenever they change and stay local until
retention, because labeling appends to them.
"""

from __future__ import annotations

import base64
import hashlib
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from scs.site.clips import read_manifest
from scs.site.config import StoreConfig


class Storage(Protocol):
    part_size: int

    def resume(self, key: str) -> tuple[str, int]:
        """(upload token, bytes already stored) for key, starting a new upload when none is in progress."""

    def put(self, key: str, token: str, offset: int, data: bytes) -> None: ...

    def finish(self, key: str, token: str) -> None: ...

    def verify(self, key: str, path: Path) -> bool:
        """True when the stored object at key is byte-identical to path."""


def _part_md5s(path: Path, part_size: int) -> list[bytes]:
    out = []
    with path.open("rb") as f:
        while chunk := f.read(part_size):
            out.append(hashlib.md5(chunk, usedforsecurity=False).digest())
    return out


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class LocalDirStorage:
    """A directory as the bucket (NAS mount, test target); partial uploads live under <root>/.partial."""

    def __init__(self, root: str | Path, part_size: int = 8 << 20):
        self.root, self.part_size = Path(root), part_size

    def _partial(self, key: str) -> Path:
        return self.root / ".partial" / key

    def resume(self, key: str) -> tuple[str, int]:
        p = self._partial(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
        return key, p.stat().st_size

    def put(self, key: str, token: str, offset: int, data: bytes) -> None:
        with self._partial(key).open("r+b") as f:
            f.truncate(offset)  # drop a torn tail from a cut mid-write
            f.seek(offset)
            f.write(data)
            f.flush()
            os.fsync(f.fileno())

    def finish(self, key: str, token: str) -> None:
        dst = self.root / key
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.replace(self._partial(key), dst)

    def verify(self, key: str, path: Path) -> bool:
        dst = self.root / key
        return dst.is_file() and _sha256(dst) == _sha256(path)


class S3Storage:
    """Any S3-compatible bucket (AWS, MinIO, R2, B2) through a boto3 client; credentials from the env file."""

    def __init__(self, bucket: str, client: Any = None, endpoint_url: str | None = None,
                 part_size: int = 8 << 20):
        if client is None:
            import boto3  # only stores that upload to S3 need it

            client = boto3.client("s3", endpoint_url=endpoint_url)
        self.s3, self.bucket, self.part_size = client, bucket, part_size

    def _parts(self, key: str, token: str) -> list[dict]:
        return self.s3.list_parts(Bucket=self.bucket, Key=key, UploadId=token).get("Parts", [])

    def resume(self, key: str) -> tuple[str, int]:
        ups = self.s3.list_multipart_uploads(Bucket=self.bucket, Prefix=key).get("Uploads", [])
        token = next((u["UploadId"] for u in ups if u["Key"] == key), None)
        if token is None:
            return self.s3.create_multipart_upload(Bucket=self.bucket, Key=key)["UploadId"], 0
        done = 0
        for i, p in enumerate(sorted(self._parts(key, token), key=lambda p: p["PartNumber"]), 1):
            if p["PartNumber"] != i or p["Size"] != self.part_size:
                break  # resume after the last full contiguous part; a short or missing one is re-sent
            done += p["Size"]
        return token, done

    def put(self, key: str, token: str, offset: int, data: bytes) -> None:
        md5 = base64.b64encode(hashlib.md5(data, usedforsecurity=False).digest()).decode()
        self.s3.upload_part(Bucket=self.bucket, Key=key, UploadId=token,
                            PartNumber=offset // self.part_size + 1, Body=data, ContentMD5=md5)

    def finish(self, key: str, token: str) -> None:
        parts = [{"PartNumber": p["PartNumber"], "ETag": p["ETag"]}
                 for p in sorted(self._parts(key, token), key=lambda p: p["PartNumber"])]
        self.s3.complete_multipart_upload(Bucket=self.bucket, Key=key, UploadId=token,
                                          MultipartUpload={"Parts": parts})

    def verify(self, key: str, path: Path) -> bool:
        try:
            etag = self.s3.head_object(Bucket=self.bucket, Key=key)["ETag"].strip('"')
        except Exception:  # noqa: BLE001 (missing object or unreachable: not verified)
            return False
        md5s = _part_md5s(path, self.part_size)  # S3's multipart ETag: md5 of the part md5s, dash, part count
        return etag == f"{hashlib.md5(b''.join(md5s), usedforsecurity=False).hexdigest()}-{len(md5s)}"


def upload_file(store: Storage, key: str, path: Path) -> None:
    """Send path to key, resuming wherever the backend left off; raises unless the result verifies."""
    if store.verify(key, path):
        return  # finished before a crash, local copy not yet removed
    token, done = store.resume(key)
    with path.open("rb") as f:
        f.seek(done)
        while data := f.read(store.part_size):
            store.put(key, token, done, data)
            done += len(data)
    store.finish(key, token)
    if not store.verify(key, path):
        raise OSError(f"{key}: stored object does not match the local checksum")


@dataclass
class UploadResult:
    uploaded: int = 0
    deleted: int = 0
    failed: int = 0


def upload_pending(cfg: StoreConfig, store: Storage, say: Callable[[str], None] = print) -> UploadResult:
    """One pass: every local clip and manifest file to the backend; verified clips are then deleted here."""
    root, res = cfg.store_dir, UploadResult()
    pending_review = {r["clip"] for r in read_manifest(root.glob("manifests/*.jsonl"))
                      if r.get("label", {}).get("status") == "pending_review"}
    for path in sorted([*root.glob("clips/*/*.mp4"), *root.glob("manifests/*.jsonl")]):
        rel = path.relative_to(root).as_posix()
        key = "/".join(p for p in (cfg.upload.prefix, cfg.site_id, rel) if p)
        try:
            upload_file(store, key, path)
        except Exception as ex:  # noqa: BLE001 (a cut network fails this pass; the next one resumes)
            res.failed += 1
            say(f"[upload] {rel} will resume: {type(ex).__name__}: {ex}")
            continue
        res.uploaded += 1
        if path.suffix == ".mp4" and rel not in pending_review:
            path.unlink()
            res.deleted += 1
    return res


def make_storage(cfg: StoreConfig) -> Storage:
    u = cfg.upload
    part = u.part_mb << 20
    if u.backend == "local":
        return LocalDirStorage(u.target, part)
    return S3Storage(u.target, endpoint_url=u.endpoint_url, part_size=part)


def run(cfg: StoreConfig, stop: threading.Event, say: Callable[[str], None] = print) -> None:
    """The `upload` role: a pass every `upload.poll_s` until `stop`; idle when the store has no backend."""
    if cfg.upload.backend == "off":
        say("[upload] upload.backend is off; nothing leaves this box")
        stop.wait()
        return
    store = make_storage(cfg)
    while not stop.is_set():
        r = upload_pending(cfg, store, say)
        if r.uploaded or r.failed:
            say(f"[upload] {r}")
        stop.wait(cfg.upload.poll_s)
