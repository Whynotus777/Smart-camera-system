"""Tests the RTMPose backends: SimCC decoding and COCO17 keypoint order, the shape _wrists takes, the pinned
download failing closed on a hash mismatch, and the real model (when on disk) on a generated person."""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np
import pytest

from scs.contracts import FrameRef, Track
from scs.perception.pose import TopDownPoseEstimator
from scs.perception.pose_rtmpose import MODEL_PATH, RTMPoseOnnx, RTMPoseTRT, decode, fetch_model, normalise
from scs.site.wrists import wrists_from_poses

MEMBER = "a/end2end.onnx"


def heads(points: dict[int, tuple[float, float, float]], n: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """SimCC heads with keypoint k peaking at input pixel (x, y) with height conf; others flat and weak."""
    sx, sy = np.full((n, 17, 384), 0.01, np.float32), np.full((n, 17, 512), 0.01, np.float32)
    for k, (x, y, c) in points.items():
        sx[:, k, round(x * 2)], sy[:, k, round(y * 2)] = c, c
    return sx, sy


class FakeSession:
    def __init__(self, points: dict[int, tuple[float, float, float]]) -> None:
        self.points, self.fed = points, []

    def run(self, names, feed):
        assert names == ["simcc_x", "simcc_y"] and list(feed) == ["input"]
        self.fed.append(feed["input"])
        return heads(self.points, len(feed["input"]))


def test_decode_reads_each_keypoint_from_its_own_row_in_coco_order():
    pts = {k: (10.0 + 5 * k, 20.0 + 7 * k, 0.5 + k / 40) for k in range(17)}
    out = decode(*heads(pts, n=2))
    assert out.shape == (2, 17, 3) and out.dtype == np.float32
    for k, (x, y, c) in pts.items():
        assert out[0, k] == pytest.approx([x, y, c], abs=0.5 / 40 + 1e-6)


def test_confidence_is_the_weaker_axis_peak():
    sx, sy = heads({9: (50.0, 60.0, 0.9)})
    sy[0, 9, 120] = 0.4  # the y peak weakens
    assert decode(sx, sy)[0, 9, 2] == pytest.approx(0.4)
    sx[0, 9, 100] = 0.3  # now the x peak does
    assert decode(sx, sy)[0, 9, 2] == pytest.approx(0.3)


def test_normalise_is_mean_std_on_rgb_crops():
    x = np.stack([np.full((256, 192), v, np.float32) for v in (123.675, 116.28, 103.53)])[None]
    assert np.abs(normalise(x)).max() < 1e-5
    assert normalise(np.full((2, 3, 256, 192), 255.0)).shape == (2, 3, 256, 192)


def test_onnx_backend_feeds_a_batch_and_wrists_come_out_where_the_arm_is():
    arm = {
        6: (96.0, 100.0, 0.9),
        8: (140.0, 100.0, 0.9),
        10: (190.0, 100.0, 0.95),
    }  # right arm held out sideways
    session = FakeSession(arm)
    backend = RTMPoseOnnx(session=session)
    assert (backend.input_wh, backend.max_batch, backend.runtime) == ((192, 256), 8, "onnxruntime")
    ref = FrameRef(camera_id="c", epoch=0, seq=0, frame_idx=0, ts=0.0, width=1920, height=1080)
    track = Track(frame=ref, track_id=7, bbox=(900, 300, 1100, 700), score=0.9)
    (pose,) = TopDownPoseEstimator(backend).estimate(ref, np.zeros((1080, 1920, 3), np.uint8), [track])
    assert session.fed[0].shape == (1, 3, 256, 192) and len(pose.keypoints) == 17
    (wx, wy) = wrists_from_poses([pose], 1920, 1080, 0.3)[7]  # type: ignore[misc]
    assert (wx, wy) == pytest.approx(
        (0.6165, 0.4123), abs=0.002
    )  # input (190, 100) mapped through the 500 px crop


def zipped(tmp_path: Path, data: bytes) -> tuple[str, str]:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(MEMBER, data)
    zp = tmp_path / "release.zip"
    zp.write_bytes(buf.getvalue())
    return zp.as_uri(), hashlib.sha256(buf.getvalue()).hexdigest()


def test_fetch_extracts_the_onnx_only_when_both_hashes_match(tmp_path):
    data = b"onnx bytes"
    url, zsha = zipped(tmp_path, data)
    good = {"url": url, "zip_sha256": zsha, "member": MEMBER, "onnx_sha256": hashlib.sha256(data).hexdigest()}
    out = tmp_path / "m" / "model.onnx"
    assert fetch_model(out, **good) == out and out.read_bytes() == data
    out.write_bytes(b"tampered")  # a damaged copy is replaced, not used
    assert fetch_model(out, **good).read_bytes() == data


@pytest.mark.parametrize("bad", ["zip_sha256", "onnx_sha256"])
def test_fetch_fails_closed_on_a_hash_mismatch_and_writes_nothing(tmp_path, bad):
    data = b"onnx bytes"
    url, zsha = zipped(tmp_path, data)
    pins = {"url": url, "zip_sha256": zsha, "member": MEMBER, "onnx_sha256": hashlib.sha256(data).hexdigest()}
    pins[bad] = "0" * 64
    out = tmp_path / "m" / "model.onnx"
    with pytest.raises(OSError, match="sha256"):
        fetch_model(out, **pins)
    assert not out.exists() and not out.with_suffix(".part").exists()


def test_trt_backend_normalises_on_the_runner_device_and_decodes_its_heads():
    torch = pytest.importorskip("torch")

    class Runner:
        max_batch = 32

        def __call__(self, x):
            assert x.shape == (3, 3, 256, 192) and x.dtype == torch.float32
            sx, sy = heads({10: (30.0, 40.0, 0.8)}, n=3)
            return {"simcc_x": torch.from_numpy(sx).half(), "simcc_y": torch.from_numpy(sy).half()}

    backend = RTMPoseTRT("unused.engine", runner=Runner())
    out = backend.infer(np.zeros((3, 3, 256, 192), np.float32))
    assert backend.max_batch == 32 and backend.runtime == "tensorrt" and out.shape == (3, 17, 3)
    assert out[2, 10] == pytest.approx([30.0, 40.0, 0.8], abs=1e-2)


@pytest.mark.skipif(not MODEL_PATH.is_file(), reason="run python -m scs.perception.pose_rtmpose fetch")
def test_real_model_finds_a_generated_person_in_coco_order():
    cv2 = pytest.importorskip("cv2")
    from scs.site.commission import FIGURE

    img = cv2.cvtColor(cv2.imread(str(FIGURE)), cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    ref = FrameRef(camera_id="c", epoch=0, seq=0, frame_idx=0, ts=0.0, width=w, height=h)
    track = Track(frame=ref, track_id=1, bbox=(0, 0, w - 1, h - 1), score=0.9)
    (pose,) = TopDownPoseEstimator(RTMPoseOnnx(fetch_model())).estimate(ref, img, [track])
    k = np.array(pose.keypoints)
    assert k.shape == (17, 3) and (k[:, 2] > 0.3).all()
    assert k[5, 0] > k[6, 0] and k[11, 0] > k[12, 0]  # the person's left side is the image's right
    assert k[0, 1] < k[5, 1] < k[11, 1] < k[13, 1] < k[15, 1]  # nose, shoulder, hip, knee, ankle from the top
    assert k[7, 1] > k[5, 1] and k[9, 1] > k[7, 1]  # arms hang down
