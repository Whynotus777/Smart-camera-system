"""Video blur eval: label windows and per-frame boxes are built from AVA rows, scoring counts hidden faces
and false blur, the three modes behave as described, and the store's hold meets its per-variant gates."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from site_helpers import STORE_ZERO

from scs.site import blur_video_eval as V
from scs.site.blur import MODEL_PATH, YuNetFaces
from scs.site.config import StoreConfig

P = SimpleNamespace(blur_min_conf=0.2, blur_dark_conf=0.1, blur_hold_frames=2)
FACE = (50, 50, 40, 40)


def clip(faces: list[list[tuple[int, int, int, int]]]) -> V.Clip:
    return V.Clip(Path("x.mp4"), faces)


def test_labeled_finds_a_label_within_the_tolerance_on_either_side():
    times = [10.0, 10.04, 10.5]
    assert V.labeled(times, 10.02) and V.labeled(times, 10.52) and not V.labeled(times, 10.3)
    assert not V.labeled([], 1.0)


def test_window_starts_need_labels_on_nine_tenths_of_the_frames():
    rows = [(900 + i / V.FPS, "a", (0.1, 0.1, 0.2, 0.2)) for i in range(int(40 * V.FPS))]
    starts = V.window_starts(rows)
    assert starts and min(starts) == V.LABELED_FROM and max(starts) < 940 and 905 in starts


def test_faces_per_frame_scales_to_pixels_and_skips_a_track_with_no_nearby_label():
    box = (0.5, 0.5, 0.6, 0.6)
    rows = [(10.0, "a", (0.1, 0.2, 0.3, 0.6)), (10.0, "b", box), (12.0, "b", box)]
    per = V.faces_per_frame(rows, start=10, count=3, w=100, h=200)
    assert per[0] == [[10, 40, 20, 80], [50, 100, 10, 20]]
    assert per[1] == [] and per[2] == []


def test_score_counts_hidden_faces_whole_box_frames_and_false_blur_outside_the_face():
    shape = (200, 200)
    boxes = iter([[FACE], [(55, 55, 20, 20)], []])
    r = V.score(boxes, clip([[FACE], [FACE], [FACE]]), shape, V.VideoRecall(), pad=0.0)
    assert (r.faces, r.covered, r.whole, r.frames, r.clean_frames) == (3, 1, 1, 3, 1)
    assert r.recall == pytest.approx(1 / 3) and r.recall_whole == pytest.approx(1 / 3)
    stray = V.score(iter([[(150, 150, 40, 40)]]), clip([[FACE]]), shape, V.VideoRecall(), pad=0.0)
    assert stray.false_blur_pct == pytest.approx(100 * 1600 / 40000) and stray.covered == 0


def test_faces_under_the_gate_size_are_not_scored():
    r = V.score(iter([[]]), clip([[(10, 10, 20, 20)]]), (100, 100), V.VideoRecall())
    assert (r.faces, r.frames) == (0, 0) and r.recall == 0.0


def test_modes_frame_alone_versus_hold_versus_track():
    strong, weak = [(FACE, 0.9)], [(FACE, 0.15)]
    dets = [(strong, False), ([], False), ([], False), ([], False), (weak, True), (weak, False)]
    alone = list(V.blurred_boxes("frame", dets, P))
    assert [bool(b) for b in alone] == [True, False, False, False, True, False]  # 0.15 passes dark 0.1 only
    held = list(V.blurred_boxes("hold", dets, P))
    assert [bool(b) for b in held] == [True, True, True, False, True, True]
    tracked = list(V.blurred_boxes("track", dets, P))
    assert [bool(b) for b in tracked[:4]] == [True, True, True, False]


def test_gates_must_cover_every_video_variant():
    p = StoreConfig.load(STORE_ZERO).privacy
    assert V.gates(p).keys() == set(V.VIDEO_VARIANTS) and all(g >= 0.95 for g in V.gates(p).values())
    with pytest.raises(ValueError, match="cover exactly"):
        V.gates(p.model_copy(update={"blur_min_video_recall_by_variant": {"ir": 0.9}}))


def test_stores_hold_meets_the_video_gates_and_beats_a_frame_on_its_own():
    if not ((V.DATA_DIR / "index.json").is_file() and MODEL_PATH.is_file()):
        if os.environ.get("SCS_REQUIRE_FACE_EVAL"):
            pytest.fail("face video set or model missing: blur_video_eval fetch, then scs.site fetch-models")
        pytest.skip("not fetched: python -m scs.site.blur_video_eval fetch; python -m scs.site fetch-models")
    p = StoreConfig.load(STORE_ZERO).privacy
    floors = V.gates(p)
    results = V.score_all(YuNetFaces(p.blur_min_conf, p.blur_work_side, p.blur_dark_conf), V.load(), p)
    assert results["clean"]["hold"].faces >= 1000, "the video set is too small to gate on"
    short = {v: f"{m['hold'].recall:.3f} < {floors[v]}" for v, m in results.items()
             if m["hold"].recall < floors[v]}
    assert not short, f"video blur recall below its gate: {short}"
    assert np.mean([m["hold"].recall - m["frame"].recall for m in results.values()]) > 0.01
