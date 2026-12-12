"""Face blur primitives: pixelation is local and irreversible, boxes persist across missed frames, Haar
runs."""

from __future__ import annotations

import numpy as np

from scs.site.blur import FaceBlurrer, HaarFaces, pixelate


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
    b = FaceBlurrer(lambda _: next(hits), hold_frames=3, pad=0.0)
    blurred = [not np.array_equal(b(noise()), noise()) for _ in range(4)]
    assert blurred == [True, True, True, False] and b.faces_seen == 1


def test_haar_detector_loads_and_finds_nothing_in_noise():
    assert HaarFaces()(noise(360, 640)) == []
