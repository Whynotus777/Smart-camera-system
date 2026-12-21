"""Upload: clips and manifests (never segments) reach the local-directory and S3 backends, a network cut
mid-upload resumes without re-sending stored parts, and nothing is deleted locally before it verifies."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from site_helpers import store_dict

from scs.site.config import StoreConfig
from scs.site.upload import LocalDirStorage, S3Storage, Storage, upload_file, upload_pending

PART = 5 << 20


class FakeS3:
    """In-memory S3 multipart API with real Content-MD5 checks and real multipart ETags."""

    def __init__(self) -> None:
        self.uploads: dict[str, tuple[str, dict[int, bytes]]] = {}
        self.objects: dict[str, tuple[bytes, str]] = {}

    def create_multipart_upload(self, Bucket: str, Key: str) -> dict:  # noqa: N803 (boto3 names)
        uid = f"u{len(self.uploads) + len(self.objects)}"
        self.uploads[uid] = (Key, {})
        return {"UploadId": uid}

    def list_multipart_uploads(self, Bucket: str, Prefix: str) -> dict:  # noqa: N803
        ups = [{"Key": k, "UploadId": u} for u, (k, _) in self.uploads.items() if k.startswith(Prefix)]
        return {"Uploads": ups}

    def upload_part(self, Bucket: str, Key: str, UploadId: str, PartNumber: int, Body: bytes,  # noqa: N803
                    ContentMD5: str) -> dict:
        assert base64.b64decode(ContentMD5) == hashlib.md5(Body).digest()  # noqa: S324
        self.uploads[UploadId][1][PartNumber] = Body
        return {}

    def list_parts(self, Bucket: str, Key: str, UploadId: str) -> dict:  # noqa: N803
        parts = self.uploads[UploadId][1]
        return {"Parts": [{"PartNumber": n, "Size": len(b), "ETag": hashlib.md5(b).hexdigest()}  # noqa: S324
                          for n, b in parts.items()]}

    def complete_multipart_upload(self, Bucket: str, Key: str, UploadId: str,  # noqa: N803
                                  MultipartUpload: dict) -> dict:
        _, parts = self.uploads.pop(UploadId)
        bodies = [parts[p["PartNumber"]] for p in MultipartUpload["Parts"]]
        md5s = b"".join(hashlib.md5(b).digest() for b in bodies)  # noqa: S324
        self.objects[Key] = (b"".join(bodies), f'"{hashlib.md5(md5s).hexdigest()}-{len(bodies)}"')  # noqa: S324
        return {}

    def head_object(self, Bucket: str, Key: str) -> dict:  # noqa: N803
        if Key not in self.objects:
            raise KeyError(Key)
        return {"ETag": self.objects[Key][1]}


class CutAfter:
    """Wraps a backend; the network drops after n successful parts."""

    def __init__(self, inner: Storage, n: int):
        self.inner, self.n, self.part_size, self.offsets = inner, n, inner.part_size, []

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def put(self, key: str, token: str, offset: int, data: bytes) -> None:
        if self.n == 0:
            raise ConnectionError("network unreachable")
        self.n -= 1
        self.offsets.append(offset)
        self.inner.put(key, token, offset, data)


def clip_bytes(n: int = 3 * PART + 12345) -> bytes:
    return bytes(i % 251 for i in range(n))


@pytest.mark.parametrize("backend", ["local", "s3"])
def test_network_cut_mid_upload_resumes_and_verifies(tmp_path: Path, backend: str):
    src = tmp_path / "clip.mp4"
    src.write_bytes(clip_bytes())
    s3 = FakeS3()
    store: Storage = (LocalDirStorage(tmp_path / "bucket", PART) if backend == "local"
                      else S3Storage("b", s3, part_size=PART))
    cut = CutAfter(store, 2)
    with pytest.raises(ConnectionError):
        upload_file(cut, "s/clips/clip.mp4", src)
    assert not store.verify("s/clips/clip.mp4", src)
    again = CutAfter(store, 99)
    upload_file(again, "s/clips/clip.mp4", src)
    assert again.offsets == [2 * PART, 3 * PART]  # only the parts the cut lost
    assert store.verify("s/clips/clip.mp4", src)
    stored = (tmp_path / "bucket/s/clips/clip.mp4").read_bytes() if backend == "local" else s3.objects[
        "s/clips/clip.mp4"][0]
    assert stored == src.read_bytes()


def test_corrupt_object_never_verifies(tmp_path: Path):
    src = tmp_path / "clip.mp4"
    src.write_bytes(clip_bytes(PART + 7))
    s3 = FakeS3()
    store = S3Storage("b", s3, part_size=PART)
    upload_file(store, "k", src)
    data, etag = s3.objects["k"]
    s3.objects["k"] = (data[:-1] + b"x", '"0' + etag[2:])
    assert not store.verify("k", src)


def store_with_files(tmp_path: Path) -> StoreConfig:
    cfg = StoreConfig.model_validate(store_dict(tmp_path, upload={"backend": "local",
                                                                   "target": str(tmp_path / "bucket")}))
    root = cfg.store_dir
    for rel in ("clips/20261213/cam01_a.mp4", "clips/20261213/cam01_b.mp4", "segments/cam01/cam01_x.ts"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(clip_bytes(PART + 99))
    lines = [{"clip_id": c, "clip": f"clips/20261213/cam01_{c}.mp4", "label": {"status": s}}
             for c, s in (("a", "accepted"), ("b", "pending_review"))]
    (root / "manifests").mkdir()
    (root / "manifests/2026-12-13.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines))
    return cfg


def test_pass_uploads_clips_and_manifests_never_segments(tmp_path: Path):
    cfg = store_with_files(tmp_path)
    store = LocalDirStorage(cfg.upload.target, PART)
    assert upload_pending(cfg, CutAfter(store, 1), say=lambda _: None).failed == 3  # cut after one part
    assert (cfg.store_dir / "clips/20261213/cam01_a.mp4").exists()
    r = upload_pending(cfg, store, say=lambda _: None)
    assert (r.uploaded, r.deleted, r.failed) == (3, 1, 0)
    bucket = Path(cfg.upload.target) / "store-test"
    assert sorted(p.relative_to(bucket).as_posix() for p in bucket.rglob("*") if p.is_file()) == [
        "clips/20261213/cam01_a.mp4", "clips/20261213/cam01_b.mp4", "manifests/2026-12-13.jsonl"]
    assert not (cfg.store_dir / "clips/20261213/cam01_a.mp4").exists()  # verified, so removed
    assert (cfg.store_dir / "clips/20261213/cam01_b.mp4").exists()  # Label Studio still needs it
    assert (cfg.store_dir / "segments/cam01/cam01_x.ts").exists() and not (bucket / "segments").exists()
    with (cfg.store_dir / "manifests/2026-12-13.jsonl").open("a") as fh:
        fh.write(json.dumps({"clip_id": "b", "clip": "clips/20261213/cam01_b.mp4",
                             "label": {"status": "accepted"}}) + "\n")
    r = upload_pending(cfg, store, say=lambda _: None)
    assert r.deleted == 1 and store.verify("store-test/manifests/2026-12-13.jsonl",
                                           cfg.store_dir / "manifests/2026-12-13.jsonl")


def test_only_clips_a_manifest_vouches_for_as_blurred_leave_the_box(tmp_path: Path):
    up = {"backend": "local", "target": str(tmp_path / "b")}
    cfg = StoreConfig.model_validate(store_dict(tmp_path, upload=up, privacy={"blur_faces_on_export": True}))
    day = cfg.store_dir / "clips/20261213"
    day.mkdir(parents=True)
    for name in ("cam01_a.mp4", "cam01_b.mp4", "cam01_c.mp4", ".cam01_d.123.blur.mp4", ".cam01_e.cut"):
        (day / name).write_bytes(b"x")
    (cfg.store_dir / "manifests").mkdir()
    lines = [{"clip_id": c, "clip": f"clips/20261213/cam01_{c}.mp4", "face_blurred": c == "a"} for c in "ab"]
    (cfg.store_dir / "manifests/2026-12-13.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines))
    r = upload_pending(cfg, LocalDirStorage(cfg.upload.target), say=lambda _: None)
    assert (r.uploaded, r.held, r.failed) == (2, 2, 0)  # a + manifest; b unblurred, c unvouched; d mid-cut
    sent = sorted(p.name for p in (tmp_path / "b").rglob("*") if p.is_file())
    assert sent == ["2026-12-13.jsonl", "cam01_a.mp4"]


def test_upload_config_needs_a_target(tmp_path: Path):
    with pytest.raises(ValidationError, match="upload.target"):
        StoreConfig.model_validate(store_dict(tmp_path, upload={"backend": "s3"}))
