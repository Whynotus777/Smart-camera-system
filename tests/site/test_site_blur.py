"""Face blur primitives: pixelation is local and irreversible, boxes persist across missed frames, a failing
detector fails closed (whole frame blurred, clip dropped when it keeps failing), YuNet loads."""

from __future__ import annotations

import numpy as np
import pytest
from site_helpers import make_video

from scs.site import blur
from scs.site.blur import FaceBlurrer, YuNetFaces, blur_video, pixelate


def noise(h: int = 120, w: int = 160) -> np.ndarray:
    return np.random.default_rng(0).integers(0, 255, (h, w, 3), dtype=np.uint8)


def test_pixelate_only_touches_the_padded_box():
    img = noise()
    before = img.copy()
    pixelate(img, (40, 40, 40, 40), pad=0.25, cells=4)
    assert np.array_equal(img[:30], before[:30]) and np.array_equal(img[:, :30], before[:, :30])
    roi = img[30:90, 30:90]
    assert len(np.unique(roi.reshape(-1, 3), axis=0)) <= 16  # 4 x 4 mosaic


def test_boxes_are_held_through_missed_detections():
    hits = iter([[(40, 40, 40, 40)], [], [], []])
    b = FaceBlurrer(lambda _: next(hits), hold_frames=2, pad=0.0)
    blurred = [not np.array_equal(b(noise()), noise()) for _ in range(4)]
    assert blurred == [True, True, True, False] and b.faces_seen == 1


def test_yunet_loads_and_finds_nothing_in_noise():
    if not blur.MODEL_PATH.is_file():
        pytest.skip("run python -m scs.site fetch-models")
    assert YuNetFaces()(noise(360, 640)) == []


def test_a_detector_error_blurs_the_whole_frame():
    def broken(_: np.ndarray) -> list[blur.Box]:
        raise RuntimeError("model crashed")

    b = FaceBlurrer(broken)
    out = b(noise())
    assert b.blanked == 1
    assert len(np.unique(out.reshape(-1, 3), axis=0)) <= 8 * 6  # an 8 x 6 mosaic, nothing else


def clip(tmp_path):
    return make_video(tmp_path / "c.mp4", 2.0)


def test_clip_is_dropped_when_the_detector_keeps_failing(tmp_path):
    calls = iter(range(10**6))

    def flaky(_: np.ndarray) -> list[blur.Box]:
        if next(calls) % 2:  # every other frame fails: 50 % > MAX_BLANK_FRAC
            raise RuntimeError("model crashed")
        return []

    src, dst = clip(tmp_path), tmp_path / "out.mp4"
    with pytest.raises(RuntimeError, match="face detector failed"):
        blur_video(src, dst, FaceBlurrer(flaky))
    assert not dst.exists()


def test_an_occasional_detector_error_is_blurred_through(tmp_path):
    calls = iter(range(10**6))

    def rare(_: np.ndarray) -> list[blur.Box]:
        if next(calls) == 3:
            raise RuntimeError("one bad frame")
        return []

    b = FaceBlurrer(rare)
    assert blur_video(clip(tmp_path), tmp_path / "out.mp4", b) == 20 and b.blanked == 1


def test_clip_is_dropped_when_the_decoder_skips_frames(tmp_path, monkeypatch: pytest.MonkeyPatch):
    real = blur.video_stream
    monkeypatch.setattr(blur, "video_stream", lambda p: {**real(p), "duration": 10.0})  # claims 100 frames
    with pytest.raises(RuntimeError, match="dropped frames"):
        blur_video(clip(tmp_path), tmp_path / "out.mp4", FaceBlurrer(lambda _: []))


def test_a_face_seen_every_frame_is_not_held_over_itself():
    b = FaceBlurrer(lambda _: [(10, 10, 20, 20)], hold_frames=6, pad=0.0)
    for _ in range(5):
        b(np.zeros((64, 64, 3), np.uint8))
    assert len(b.active) == 1
