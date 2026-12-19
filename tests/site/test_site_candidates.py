"""Tests the never_cleared labelling queue: features, head-pixelated thumbnail, caps, fault isolation."""

import json
from collections import deque

import cv2
import numpy as np

from scs.contracts import Event, EventType
from scs.site import candidates as cand
from scs.site.config import StoreZone
from scs.site.shelf import MARGIN, ShelfChange, crop

ZONE = StoreZone(id="s1", type="shelf", polygon=[(0.2, 0.3), (0.8, 0.3), (0.8, 0.6), (0.2, 0.6)])


def reach(ts: float = 1.0, t_end: float = 3.5, track: int = 4) -> Event:
    return Event(
        event_id="e1",
        camera_id="cam01",
        ts=ts,
        type=EventType.SHELF_INTERACTION,
        zone_id="s1",
        track_id=track,
        confidence=0.5,
        source="motion",
        data={"t_end": t_end},
    )


def test_median_wrist_speed_is_the_median_step_over_time_inside_the_window_only():
    log = deque(
        [(0.0, {4: (0.0, 0.0)}), (0.5, {4: (0.1, 0.0)}), (1.0, {4: (0.4, 0.0)}), (9.0, {4: (0.0, 0.0)})]
    )
    assert cand.median_wrist_speed(log, 4, 0.0, 1.0) == 0.4  # steps 0.2 and 0.6 per second
    assert cand.median_wrist_speed(log, 7, 0.0, 1.0) is None
    assert cand.median_wrist_speed(deque([(0.0, {4: None})]), 4, 0.0, 1.0) is None


def test_peak_zone_motion_is_the_busiest_step_between_crops():
    still, moved = np.zeros((10, 10, 3), np.uint8), np.zeros((10, 10, 3), np.uint8)
    moved[:5] = 200
    assert cand.peak_zone_motion([still, still, moved]) == 0.5
    assert cand.peak_zone_motion([still]) == 0.0


def test_a_candidate_gets_a_line_and_a_thumbnail_with_the_head_pixelated(tmp_path):
    img = np.zeros((200, 200, 3), np.uint8)
    img[:, ::2] = 255  # stripes a pixelated head cannot keep
    q = cand.CandidateQueue(tmp_path, thumbnails=True)
    q.add(reach(), img, [(0.3, 0.3, 0.5, 0.9)], ZONE, [img, img], 0.12345)
    row = json.loads((tmp_path / "queue.jsonl").read_text())
    assert row["duration_s"] == 2.5 and row["median_wrist_speed"] == 0.1235 and row["label"] is None
    thumb = cv2.imread(str(tmp_path / "thumbs" / row["thumbnail"]))
    assert thumb is not None and not list((tmp_path / "thumbs").glob(".*"))
    assert (
        np.abs(thumb.astype(int) - crop(img, ZONE, MARGIN).astype(int)).mean() > 5
    )  # the head is a mosaic now


def test_without_people_boxes_or_blur_there_is_no_thumbnail_only_features(tmp_path):
    img = np.zeros((100, 100, 3), np.uint8)
    for people, thumbs in (([], True), ([(0.3, 0.3, 0.5, 0.9)], False)):
        q = cand.CandidateQueue(tmp_path / str(thumbs), thumbnails=thumbs)
        q.add(reach(), img, people, ZONE, [], None)
        assert json.loads((tmp_path / str(thumbs) / "queue.jsonl").read_text())["thumbnail"] is None


def test_the_queue_stops_at_its_cap(tmp_path):
    q = cand.CandidateQueue(tmp_path, thumbnails=False, cap=2)
    for _ in range(5):
        q.add(reach(), np.zeros((20, 20, 3), np.uint8), [], ZONE, [], None)
    assert len((tmp_path / "queue.jsonl").read_text().splitlines()) == 2


def test_a_failing_observer_is_switched_off_and_the_change_detector_carries_on():
    def boom(*_args):
        raise RuntimeError("disk full")

    change = ShelfChange("s", "cam01", [ZONE], on_never_cleared=boom)
    change._offer(reach(), np.zeros((20, 20, 3), np.uint8), [], ZONE)
    assert change.on_never_cleared is None
    assert crop(np.zeros((20, 20, 3), np.uint8), ZONE).size
